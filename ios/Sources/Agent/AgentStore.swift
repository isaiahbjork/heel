import Foundation
import SwiftUI
import UIKit

/// The app side of "Memory + agent (contract v1)": agent state + event feed, tagged places, memory search hits,
/// coverage grid, frame photos. Owned by HubClient (`hub.agent`), fed from its socket; HTTP for places,
/// coverage and photos. Never moves the dog itself: "Go here" goes through `hub.sendGoal`.
@MainActor @Observable
final class AgentStore {
    // MARK: state

    /// state.agent; nil on hubs without the agent (then the Ask screen says so).
    private(set) var agent: AgentState?
    /// state.memory; nil on hubs without memory.
    private(set) var memory: MemoryState?
    /// Feeds by chat id, oldest first, capped (chats touched this session; the rest live in `archive`).
    private(set) var feeds: [String: [AgentEvent]] = [:]
    /// The chat shown on Ask; nil = a new, empty chat (the next ask starts one).
    /// The shown chat. Remembered across app relaunches (12-11: an app reinstall started a new chat mid-conversation).
    private(set) var chatID: String? = UserDefaults.standard.string(forKey: "go2.chatID") {
        didSet { UserDefaults.standard.set(chatID, forKey: "go2.chatID") }
    }
    /// The chat whose task is running (or ran last).
    private(set) var runningChat: String?
    /// The person opened another chat while a task runs: new events don't pull the view back.
    @ObservationIgnored private var browsing = false
    /// Merged history (this phone's archive + the hub's `agent_chats`), newest first, deleted ones hidden.
    private(set) var chats: [ChatSummary] = []
    @ObservationIgnored private var hubChats: [ChatSummary] = []
    /// Waiting for `agent_chats` / `agent_chat` (spinner in the history sheet).
    private(set) var chatsLoading = false
    @ObservationIgnored let archive = ChatArchive()
    /// Task id -> chat id for tasks this phone sent (older hubs don't echo `chat`).
    @ObservationIgnored private var taskChat: [String: String] = [:]

    /// The shown chat's feed.
    var events: [AgentEvent] { chatID.flatMap { feeds[$0] } ?? [] }
    /// Title of the shown chat (its first message's first words); nil for a new chat.
    var chatTitle: String? {
        guard let c = chatID else { return nil }
        if let s = chats.first(where: { $0.chat == c }), !s.title.isEmpty { return s.title }
        return events.first(where: { $0.kind == .user })?.text.map(ChatSummary.title(from:))
    }
    /// A task runs in a chat other than the shown one.
    var workingElsewhere: Bool { working && runningChat != nil && runningChat != chatID }
    /// Task id of the last task this phone sent (or the one the hub reports).
    private(set) var taskID: String?
    /// The task text as typed.
    private(set) var taskText: String?
    /// Latest viewpoints (event or state).
    private(set) var viewpoints: [Viewpoint] = []
    /// The target the agent reported found, with its photo.
    private(set) var found: AgentEvent.Found?
    private(set) var places: [Place] = []
    private(set) var placesError: String?
    /// Latest memory_result hits (agent or this phone).
    private(set) var hits: [MemoryHit] = []
    private(set) var hitsQuery: String?
    /// Our own pending memory_query id + text.
    @ObservationIgnored private var pendingQuery: (id: String, text: String)?
    private(set) var searching = false
    private(set) var coverage: Coverage?
    /// Bumped when `coverage` changes (the 3D view rebuilds its texture only then).
    private(set) var coverageVersion = 0
    /// Inline chat images by event seq: a decoded `thumb`, or a camera snapshot taken when the agent looked.
    private(set) var inlineImages: [Int: UIImage] = [:]
    /// The hub has sent `frames` on an event this connection: the exact images exist, so no snapshot fallback.
    private(set) var hubSendsFrames = false
    /// Last thing sent and when (tag / task), shown as a one-line confirmation.
    private(set) var note: (text: String, at: Date)?

    /// Coverage layer on the Map (persisted per phone).
    var showCoverage: Bool = UserDefaults.standard.object(forKey: "go2.showCoverage") as? Bool ?? true {
        didSet { UserDefaults.standard.set(showCoverage, forKey: "go2.showCoverage") }
    }

    @ObservationIgnored var send: ([String: Any]) -> Void = { _ in }
    @ObservationIgnored private(set) var address: HubAddress?
    @ObservationIgnored private var seq = 0
    @ObservationIgnored private var placesFetchedFor = -1
    @ObservationIgnored private var placesTask: Task<Void, Never>?
    @ObservationIgnored private var coverageFetchedAt = Date.distantPast
    @ObservationIgnored private var coverageTask: Task<Void, Never>?
    @ObservationIgnored private var lastAgentRaw: AgentState?
    let photos = FramePhotoCache()

    static let feedCap = 80

    // MARK: lifecycle

    func attach(_ a: HubAddress) {
        address = a
        photos.base = a
        placesFetchedFor = -1
        coverageFetchedAt = .distantPast
    }

    func reset() {
        address = nil
        photos.base = nil
        photos.clear()
        archive.flush()
        // Chats stay (they're this phone's history); hub-side state goes.
        agent = nil; memory = nil; taskID = nil; inlineImages = [:]; hubSendsFrames = false; hubChats = []
        places = []; hits = []; hitsQuery = nil; coverage = nil; chatsLoading = false
        pendingQuery = nil; searching = false; placesError = nil
        placesTask?.cancel(); coverageTask?.cancel()
    }

    // MARK: inbound

    /// Every state message (10 Hz): pulls `agent` / `memory` out of the raw JSON.
    func apply(state d: Data) {
        guard let f = try? JSONDecoder().decode(AgentMemoryStateFields.self, from: d) else { return }
        if f.agent != lastAgentRaw {
            let wasWorking = working
            lastAgentRaw = f.agent
            agent = f.agent
            if wasWorking, !working, let c = runningChat { expireQueued(chat: c) }
            if f.agent?.working == true, let c = f.agent?.chat, c != runningChat {
                runningChat = c
                if !browsing, c != chatID { show(c) }
            }
            if f.agent?.working == true, chatID != nil, runningChat == chatID {
                if let v = f.agent?.viewpoints, !v.isEmpty, v != viewpoints { viewpoints = v }
                if let t = f.agent?.task, taskText == nil { taskText = t }
            }
        }
        if f.memory != memory {
            memory = f.memory
        }
        // Places changed on the hub (another phone tagged, the agent tagged): refetch.
        if let n = f.memory?.places, n != placesFetchedFor { refreshPlaces() }
    }

    func apply(event d: Data) {
        guard var e = try? JSONDecoder().decode(AgentEvent.self, from: d) else { return }
        seq += 1
        e.seq = seq
        // Which chat: the hub's `chat`, else the chat this phone sent the task from, else (an older hub, a task
        // started on the Mac cockpit / another phone) a chat of its own per task id.
        let chat = e.chat ?? e.task.map { taskChat[$0] ?? "task-\($0)" } ?? runningChat ?? chatID ?? "task-unknown"
        e.chat = chat
        if let t = e.task, taskChat[t] == nil { taskChat[t] = chat }
        if let t = e.task, t != taskID { taskID = t }
        if chat != runningChat {
            runningChat = chat
            if feeds[chat] == nil { feeds[chat] = archive.load(chat).map(resequence) ?? [] }
        }
        if e.kind == .user {
            // The hub's echo of an agent_task: ours -> the queued bubble is taken; another client's -> a new user row.
            // Hub (go2agent2): `id` = the running task, `msg` = the id this phone sent.
            if settle(chat: chat, id: e.msg ?? e.task, text: e.text, to: nil) { return }
            e.hubEcho = false
        }
        if e.kind == .failed, e.text?.lowercased().contains("busy") == true, let t = e.task, let i = feeds[chat]?.lastIndex(where: { $0.kind == .user && $0.task == t }),
           feeds[chat]?[i].delivery == .queued {
            // A follow-up the hub refused (a hub without follow-ups answers "busy"): mark the bubble, the running task
            // goes on, so no end line.
            settle(chat: chat, id: t, text: nil, to: .notSent(e.text))
            UINotificationFeedbackGenerator().notificationOccurred(.warning)
            return
        }
        if e.kind == .tool, e.phase != "start" { settleQueued(chat: chat) }
        // A follow-up that arrived after the report runs as the next task with its own id: any event of it = taken.
        if e.kind != .user, let t = e.task, feeds[chat]?.contains(where: { $0.task == t && $0.delivery == .queued }) == true {
            settle(chat: chat, id: t, text: nil, to: nil)
        }  // the follow-up rides in with a tool result
        if chat != chatID {
            if browsing { append(e, to: chat); return }
            show(chat)  // a task started elsewhere: follow it
        }
        if feeds[chat]?.isEmpty != false, e.kind != .user, let t = agent?.task {
            // Joined mid-task (started elsewhere): its text as the user row.
            var u = AgentEvent(kind: .user, text: t); seq += 1; u.seq = seq; u.task = e.task; u.chat = chat
            u.at = e.at.addingTimeInterval(-0.01)
            feeds[chat, default: []].append(u)
        }
        switch e.kind {
        case .viewpoints: if let v = e.viewpoints { viewpoints = v }
        case .found: if let f = e.found { found = f }
        default: break
        }
        append(e, to: chat)
        attachImage(e)
        if e.kind == .found { UINotificationFeedbackGenerator().notificationOccurred(.success) }
        if e.kind == .failed { UINotificationFeedbackGenerator().notificationOccurred(.error) }
    }

    func apply(memoryResult d: Data) {
        guard let r = try? JSONDecoder().decode(MemoryResult.self, from: d) else { return }
        if let p = pendingQuery, r.id == p.id {
            pendingQuery = nil
            searching = false
            hitsQuery = p.text
        } else {
            hitsQuery = nil  // the agent's search
        }
        hits = r.hits
    }

    // MARK: outbound (contract messages; pilot only on the hub side)

    var working: Bool { agent?.working == true }

    /// `{"t":"agent_task","text":...,"id":...,"chat":...}`: a new chat gets a fresh UUID, a follow-up sends the
    /// shown chat's id so the agent continues with its context. While the agent works on this chat the same message
    /// is a mid-task follow-up (the hub hands it to Claude after its next tool call): the bubble shows "queued"
    /// until the hub echoes it (`kind:"user"`) or the next tool step lands.
    func ask(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        let chat = chatID ?? UUID().uuidString.lowercased()
        if chatID == nil {
            chatID = chat
            if feeds[chat] == nil { feeds[chat] = [] }
        }
        let followUp = working && runningChat == chat
        browsing = false
        runningChat = chat
        let id = "a\(Int(Date().timeIntervalSince1970 * 1000) % 100_000_000)"
        if !followUp {
            taskID = id
            taskText = t
            found = nil
            viewpoints = []
        }
        taskChat[id] = chat
        seq += 1
        var u = AgentEvent(kind: .user, text: t)
        u.seq = seq
        u.task = id
        u.chat = chat
        if followUp { u.delivery = .queued }
        append(u, to: chat)
        send(["t": "agent_task", "text": t, "id": id, "msg": id, "chat": chat])  // hub echoes `msg` on mid-task messages
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    /// Send a refused follow-up again (tap on its "Not sent" line).
    func resend(_ e: AgentEvent) {
        guard e.kind == .user, case .notSent = e.delivery, let chat = e.chat, let t = e.text else { return }
        feeds[chat]?.removeAll { $0.seq == e.seq }
        if chat != chatID { show(chat) }
        ask(t)
    }

    /// Marks this phone's user row for message/task `id` (or, failing that, the oldest queued row with this text) as
    /// taken (`nil`) or refused. Returns false when no such row exists.
    @discardableResult
    private func settle(chat: String, id: String?, text: String?, to d: AgentEvent.Delivery?) -> Bool {
        guard var ev = feeds[chat] else { return false }
        let i = ev.lastIndex { $0.kind == .user && id != nil && $0.task == id }
            ?? ev.firstIndex { $0.kind == .user && $0.delivery != nil && text != nil && $0.text == text }
        guard let i else { return false }
        if ev[i].delivery != d { ev[i].delivery = d; feeds[chat] = ev }
        return true
    }

    /// The task ended with a follow-up still queued: if neither an echo nor a step takes it within a few seconds,
    /// it didn't reach Claude (tap resends).
    private func expireQueued(chat: String) {
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(4))
            guard let self, !self.working, var ev = self.feeds[chat], ev.contains(where: { $0.delivery == .queued }) else { return }
            for i in ev.indices where ev[i].delivery == .queued { ev[i].delivery = .notSent(nil) }
            self.feeds[chat] = ev
        }
    }

    /// The next tool step after a follow-up was sent: Claude has it (the hub injects it after a tool call).
    private func settleQueued(chat: String) {
        guard var ev = feeds[chat], ev.contains(where: { $0.delivery == .queued }) else { return }
        for i in ev.indices where ev[i].delivery == .queued { ev[i].delivery = nil }
        feeds[chat] = ev
    }

    // MARK: chats

    /// Start a new, empty chat (history keeps the old one).
    func newChat() {
        chatID = nil
        browsing = working
        taskText = nil; found = nil; viewpoints = []
    }

    /// Show a past chat: this phone's copy at once, then the hub's (`agent_chat_get`) when it has more.
    func open(_ chat: String) {
        show(chat)
        browsing = working && chat != runningChat
        send(["t": "agent_chat_get", "chat": chat])
    }

    /// `{"t":"agent_chats"}`; the history sheet shows this phone's list meanwhile.
    func requestChats() {
        mergeChats()
        guard address != nil else { return }
        chatsLoading = true
        send(["t": "agent_chats"])
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(4))
            self?.chatsLoading = false  // hubs without chats never answer
        }
    }

    /// Swipe to delete: this phone only (the hub keeps its copy, hidden here).
    func deleteChat(_ chat: String) {
        guard !(working && chat == runningChat) else { return }
        archive.delete(chat)
        feeds[chat] = nil
        if chatID == chat { newChat() }
        mergeChats()
    }

    func apply(chats d: Data) {
        chatsLoading = false
        guard let l = ChatSummary.parseList(d) else { return }
        hubChats = l
        mergeChats()
    }

    func apply(chatHistory d: Data) {
        guard let h = ChatHistory.parse(d), let chat = h.chat else { return }
        var hub = h.events
        guard !hub.isEmpty else { return }
        for i in hub.indices { hub[i].chat = chat }
        let local = feeds[chat] ?? archive.load(chat) ?? []
        // The hub's copy wins when it holds at least as much; a running chat keeps the live feed.
        guard !(working && chat == runningChat), hub.count >= local.count else { return }
        if !hub.contains(where: { $0.kind == .user }) {
            // A hub that doesn't store the asks: put this phone's user turns back in by time.
            hub = (hub + local.filter { $0.kind == .user }).sorted { $0.at < $1.at }
        }
        feeds[chat] = resequence(hub)
        archive.save(chat, events: hub, title: hubChats.first(where: { $0.chat == chat })?.title)
        if chat == chatID { deriveShown() }
        mergeChats()
    }

    private func show(_ chat: String) {
        chatID = chat
        if feeds[chat] == nil { feeds[chat] = archive.load(chat).map(resequence) ?? [] }
        deriveShown()
    }

    /// found / viewpoints / task text of the shown chat, from its feed.
    private func deriveShown() {
        let ev = events
        found = ev.last(where: { $0.kind == .found })?.found
        viewpoints = ev.last(where: { $0.kind == .viewpoints })?.viewpoints ?? []
        taskText = ev.last(where: { $0.kind == .user })?.text
    }

    private func resequence(_ ev: [AgentEvent]) -> [AgentEvent] {
        ev.map { var e = $0; seq += 1; e.seq = seq; return e }
    }

    private func append(_ e: AgentEvent, to chat: String) {
        var ev = feeds[chat] ?? archive.load(chat).map(resequence) ?? []
        if e.kind == .thinking, let last = ev.last, last.kind == .thinking {
            ev[ev.count - 1] = e  // one live thinking line, not a wall of them
        } else {
            ev.append(e)
        }
        if ev.count > Self.feedCap {
            let gone = ev.prefix(ev.count - Self.feedCap).map(\.seq)
            // keep the chat's first user turn (its title)
            let firstUser = ev.first(where: { $0.kind == .user })
            ev.removeFirst(ev.count - Self.feedCap)
            if let u = firstUser, !ev.contains(where: { $0.seq == u.seq }) { ev.insert(u, at: 0) }
            for s in gone { inlineImages[s] = nil }
        }
        feeds[chat] = ev
        archive.save(chat, events: ev, title: nil)
        mergeChats()
    }

    private func mergeChats() {
        var by: [String: ChatSummary] = [:]
        for s in hubChats { by[s.chat] = s }
        for s in archive.index {
            if var h = by[s.chat] {
                if h.title.isEmpty { h.title = s.title }
                h.updated = max(h.updated, s.updated)
                h.n = max(h.n, s.n)
                by[s.chat] = h
            } else { by[s.chat] = s }
        }
        let out = by.values.filter { !archive.deleted.contains($0.chat) }.sorted { $0.updated > $1.updated }
        if out != chats { chats = out }
    }

    /// `{"t":"agent_cancel"}`. Any time; the hub also cancels on stick touch / Stop / Kill.
    func cancel() {
        send(["t": "agent_cancel"])
        UIImpactFeedbackGenerator(style: .heavy).impactOccurred()
    }

    /// `{"t":"memory_query","text":...,"k":8,"id":...}`
    func search(_ text: String, k: Int = 8) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        let id = "q\(Int(Date().timeIntervalSince1970 * 1000) % 100_000_000)"
        pendingQuery = (id, t)
        searching = true
        send(["t": "memory_query", "text": t, "k": k, "id": id])
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(8))
            guard let self, self.pendingQuery?.id == id else { return }
            self.pendingQuery = nil
            self.searching = false
            self.flash("No answer from memory search (hub without memory?)")
        }
    }

    func clearHits() { hits = []; hitsQuery = nil }

    /// `{"t":"tag_place","name":...}`: the dog's current pose.
    func tag(_ name: String) {
        let n = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !n.isEmpty else { return }
        send(["t": "tag_place", "name": n])
        flash("Tagged \(n)")
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        Task { [weak self] in try? await Task.sleep(for: .seconds(1)); self?.refreshPlaces(force: true) }
    }

    func untag(_ name: String) {
        send(["t": "untag_place", "name": name])
        places.removeAll { $0.name == name }
        flash("Removed \(name)")
        Task { [weak self] in try? await Task.sleep(for: .seconds(1)); self?.refreshPlaces(force: true) }
    }

    func flash(_ s: String) { note = (s, Date()) }

    // MARK: coverage image (chat mini map)

    @ObservationIgnored private var covImage: (version: Int, image: CGImage)?

    /// Coverage as a tinted CGImage (seen cells only), rebuilt when the grid changes.
    func coverageImage() -> CGImage? {
        guard let c = coverage else { return nil }
        if let k = covImage, k.version == coverageVersion { return k.image }
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, al: CGFloat = 0
        UIColor(Tok.successFg).resolvedColor(with: UITraitCollection(userInterfaceStyle: .dark)).getRed(&r, green: &g, blue: &b, alpha: &al)
        let A = 0.22  // premultiplied
        let px = c.rgba(seen: (UInt8(r * A * 255), UInt8(g * A * 255), UInt8(b * A * 255), UInt8(A * 255)))
        let data = Data(px) as CFData
        guard let prov = CGDataProvider(data: data),
              let img = CGImage(width: c.w, height: c.h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: c.w * 4,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        covImage = (coverageVersion, img)
        return img
    }

    // MARK: inline images

    /// Tools that look through the camera: the chat shows what the camera saw at that moment.
    static let cameraTools: Set<String> = ["camera_frames", "look_around", "detect"]

    private func attachImage(_ e: AgentEvent) {
        if !e.frames.isEmpty {
            // The exact images Claude got: preload them, and drop any snapshot stand-ins still in this step run
            // (the hub may send the frames on a later event than the tool call).
            hubSendsFrames = true
            e.frames.forEach { photos.load($0) }
            for prev in events.reversed() where prev.seq != e.seq {
                if prev.kind != .tool && prev.kind != .thinking && prev.kind != .other { break }
                if prev.frames.isEmpty, prev.thumb == nil { inlineImages[prev.seq] = nil }
            }
            return
        }
        if let b = e.thumb, let d = Data(base64Encoded: b), let img = UIImage(data: d) {
            inlineImages[e.seq] = img
            return
        }
        if let f = e.frame { photos.load(f) }
        // Fallback for hubs without `frames`: the hub's latest frame a beat after the tool event.
        guard !hubSendsFrames, e.kind == .tool, let t = e.tool, Self.cameraTools.contains(t),
              let url = address?.url("http", "/camera/latest.jpg?w=640") else { return }
        let s = e.seq
        Task { [weak self] in
            // The tool event goes out before the tool runs; a beat later the frame is what Claude gets.
            try? await Task.sleep(for: .milliseconds(400))
            guard let (d, r) = try? await URLSession.shared.data(from: url),
                  (r as? HTTPURLResponse)?.statusCode == 200, let img = UIImage(data: d),
                  let self, !self.hubSendsFrames, self.events.contains(where: { $0.seq == s }) else { return }
            self.inlineImages[s] = img
        }
    }

    /// Events of a step run that should show a snapshot placeholder: camera tools without exact frames,
    /// only while the hub hasn't shown it sends `frames`.
    func wantsSnapshot(_ e: AgentEvent) -> Bool {
        guard !hubSendsFrames, e.kind == .tool, e.frames.isEmpty else { return false }
        return (e.tool ?? StepLabel.toolName(e.text)).map { Self.cameraTools.contains($0) } ?? false
    }

    // MARK: HTTP

    /// GET /memory/places, when the count in state changes (or forced).
    func refreshPlaces(force: Bool = false) {
        guard let a = address, let url = a.url("http", "/memory/places") else { return }
        if !force, placesTask != nil { return }
        placesFetchedFor = memory?.places ?? -1
        placesTask?.cancel()
        placesTask = Task { [weak self] in
            defer { self?.placesTask = nil }
            do {
                let (data, resp) = try await URLSession.shared.data(from: url)
                guard let self, !Task.isCancelled else { return }
                guard (resp as? HTTPURLResponse)?.statusCode == 200 else { self.placesError = "This hub has no places yet (update the hub)"; return }
                if let p = Place.parseList(data) { self.places = p; self.placesError = nil } else { self.placesError = "Places unreadable" }
            } catch {
                self?.placesError = "Places: \(error.localizedDescription)"
            }
        }
    }

    /// GET /memory/coverage, at most every `every` seconds, while the Map shows the layer.
    func refreshCoverage(every: TimeInterval = 8) {
        guard showCoverage, let a = address, coverageTask == nil,
              Date().timeIntervalSince(coverageFetchedAt) > every,
              let url = a.url("http", "/memory/coverage") else { return }
        coverageFetchedAt = Date()
        coverageTask = Task { [weak self] in
            defer { self?.coverageTask = nil }
            guard let (data, resp) = try? await URLSession.shared.data(from: url),
                  (resp as? HTTPURLResponse)?.statusCode == 200 else { return }
            let parsed = await Task.detached(priority: .utility) { Coverage.parse(data) }.value
            guard let self, let parsed, parsed != self.coverage else { return }
            self.coverage = parsed
            self.coverageVersion += 1
        }
    }
}

/// `GET /memory/frame/<id>.jpg`, cached in memory (small JPEGs, capped count).
@MainActor @Observable
final class FramePhotoCache {
    @ObservationIgnored var base: HubAddress?
    private(set) var images: [FrameID: UIImage] = [:]
    @ObservationIgnored private var loading: Set<FrameID> = []
    @ObservationIgnored private var order: [FrameID] = []
    static let cap = 60

    func clear() { images = [:]; loading = []; order = [] }

    func image(_ id: FrameID?) -> UIImage? {
        guard let id else { return nil }
        if let i = images[id] { return i }
        load(id)
        return nil
    }

    func load(_ id: FrameID) {
        guard images[id] == nil, !loading.contains(id), let url = base?.url("http", id.path) else { return }
        loading.insert(id)
        Task { [weak self] in
            let data = try? await URLSession.shared.data(from: url)
            guard let self else { return }
            self.loading.remove(id)
            guard let (d, r) = data, (r as? HTTPURLResponse)?.statusCode == 200, let img = UIImage(data: d) else { return }
            self.images[id] = img
            self.order.append(id)
            if self.order.count > Self.cap { self.images[self.order.removeFirst()] = nil }
        }
    }
}
