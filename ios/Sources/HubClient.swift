import Foundation
import UIKit

/// Robot state as the hub sends it at 10 Hz (contract: docs/PROTOCOL.md).
/// Decoding is lenient: a missing or odd-typed field never drops the whole message.
struct RobotState: Decodable, Equatable {
    struct Pose: Decodable, Equatable {
        var x = 0.0, y = 0.0, z = 0.0, yaw = 0.0
        init() {}
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            x = c.num(.x) ?? 0; y = c.num(.y) ?? 0; z = c.num(.z) ?? 0; yaw = c.num(.yaw) ?? 0
        }
        enum K: String, CodingKey { case x, y, z, yaw }
    }
    /// Hub-to-dog link numbers (contract: state.dog_link). Any field may be null.
    struct DogLink: Decodable, Equatable {
        var rtt_ms: Double?, loss_pct: Double?, video_fps: Double?, rssi_dbm: Double?
        init() {}
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            rtt_ms = c.num(.rtt_ms); loss_pct = c.num(.loss_pct); video_fps = c.num(.video_fps); rssi_dbm = c.num(.rssi_dbm)
        }
        enum K: String, CodingKey { case rtt_ms, loss_pct, video_fps, rssi_dbm }
    }
    var pose = Pose()
    var mode: String?
    var battery_pct: Double?
    /// Contract: `link` is a bool (false when the dog transport is down). Older mocks sent "ok".
    var linkUp: Bool?
    var controller: String?
    var estop = false
    var dogLink: DogLink?
    /// Obstacle avoidance on the dog (contract: state.avoid), nil when the hub doesn't know.
    var avoid: Bool?
    /// Tight mode (state.tight, hallways): hub brake 3 cm / stop 0.15 m, DimOS stick guard bypassed,
    /// the dog's own avoidance off. Nil on hubs without it.
    var tight: Bool?
    /// Standing height of the body above the feet, m (state.body_height). Floor z = pose.z - body_height.
    var bodyHeight: Double?
    /// The 12 joint angles, rad, Unitree LowState motor order (FR hip/thigh/calf, FL, RR, RL) (state.joints);
    /// nil when the hub has none or the list is not 12 finite numbers. `jointsAge` = seconds since the hub got them.
    /// On the dog they come from rt/lf/lowstate at ~1 Hz (contract "Go2 3D model + joint angles").
    var joints: [Double]?
    var jointsAge: Double?
    /// Body roll / pitch, rad, from state.rpy (sportmodestate imu_state.rpy); nil when missing.
    var roll: Double?, pitch: Double?
    /// DimOS planner summary (contract: state.dimos), nil when no planner is connected.
    var dimos: DimosSummary?
    struct DimosSummary: Decodable, Equatable {
        var status: String?
        var dry_run: Bool?
        var guard_: Bool?
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            status = try? c.decodeIfPresent(String.self, forKey: .status)
            dry_run = try? c.decodeIfPresent(Bool.self, forKey: .dry_run)
            guard_ = try? c.decodeIfPresent(Bool.self, forKey: .guard)
        }
        enum K: String, CodingKey { case status, dry_run, `guard` }
    }

    /// Stop latched (contract: state.stop): the dog stands, no move is accepted until clear_estop.
    var stop = false
    /// Fall auto-kill latched (contract: state.fallen): motors off, only `recovery` is accepted.
    var fallen = false
    var fall: Fall?
    /// Posture at link-up (contract: state.stance); `warning` is set when the dog was not upright.
    var stance: Stance?
    struct Fall: Decodable, Equatable {
        var reason: String?
        var roll_deg: Double?, pitch_deg: Double?, body_height: Double?
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            reason = try? c.decodeIfPresent(String.self, forKey: .reason)
            roll_deg = c.num(.roll_deg); pitch_deg = c.num(.pitch_deg); body_height = c.num(.body_height)
        }
        enum K: String, CodingKey { case reason, roll_deg, pitch_deg, body_height }
    }
    struct Stance: Decodable, Equatable {
        var warning: String?
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            warning = try? c.decodeIfPresent(String.self, forKey: .warning)
        }
        enum K: String, CodingKey { case warning }
    }

    /// The DimOS process the hub runs (contract "DimOS lifecycle": state.dimos_proc); nil on older hubs.
    var dimosProc: DimosProc?
    struct DimosProc: Decodable, Equatable {
        /// "off" | "dry" | "drive"
        var mode = "off"
        /// "stopped" | "starting" | "running" | "restarting" | "blocked" | "failed"
        var state = "stopped"
        var restarts = 0
        var lastError: String?
        var canDrive = false
        init() {}
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            mode = (try? c.decodeIfPresent(String.self, forKey: .mode)) ?? "off"
            state = (try? c.decodeIfPresent(String.self, forKey: .state)) ?? "stopped"
            restarts = (try? c.decodeIfPresent(Int.self, forKey: .restarts)) ?? 0
            lastError = try? c.decodeIfPresent(String.self, forKey: .last_error)
            canDrive = (try? c.decodeIfPresent(Bool.self, forKey: .can_drive)) ?? false
        }
        enum K: String, CodingKey { case mode, state, restarts, last_error, can_drive }
    }

    /// Phone scan summary (contract "Phone scan": state.phone), nil when no phone data in the last 10 s.
    var phone: PhoneSummary?
    struct PhoneSummary: Decodable, Equatable {
        var aligned = false
        var scanPoints = 0
        init() {}
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            aligned = (try? c.decodeIfPresent(Bool.self, forKey: .aligned)) ?? false
            scanPoints = (try? c.decodeIfPresent(Int.self, forKey: .scan_points)) ?? 0
        }
        enum K: String, CodingKey { case aligned, scan_points }
    }

    /// Merged site map summary (contract "Merged site map": state.map, + T_M_odom / version from go2view3d).
    var map: MapSummary?
    struct MapSummary: Decodable, Equatable {
        var name: String?
        var localized = false
        var method: String?
        var points = 0
        var version = 0
        var hasPhoneFrame = false
        /// odom -> M: M = Rz(yaw) * odom + (x, y, z). nil when the dog is not placed in the map.
        var tMOdom: Pose?
        init() {}
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            name = try? c.decodeIfPresent(String.self, forKey: .name)
            localized = (try? c.decodeIfPresent(Bool.self, forKey: .localized)) ?? false
            method = try? c.decodeIfPresent(String.self, forKey: .method)
            points = (try? c.decodeIfPresent(Int.self, forKey: .points)) ?? 0
            version = (try? c.decodeIfPresent(Int.self, forKey: .version)) ?? 0
            hasPhoneFrame = (try? c.decodeIfPresent(Bool.self, forKey: .has_phone_frame)) ?? false
            tMOdom = try? c.decodeIfPresent(Pose.self, forKey: .T_M_odom)
        }
        enum K: String, CodingKey { case name, localized, method, points, version, has_phone_frame, T_M_odom }
    }

    /// External cameras (contract "External cameras (contract v1)": state.cameras); [] when none or on older hubs.
    var cameras: [ExternalCamera] = []
    /// Dog audio (PROTOCOL.md "Dog audio (v1)"): the dog's mics / speakers (the rider phone now); [] when none.
    var audioSources: [AudioDevice] = []
    var audioSinks: [AudioDevice] = []

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        pose = (try? c.decodeIfPresent(Pose.self, forKey: .pose)) ?? Pose()
        cameras = (try? c.decodeIfPresent(LossyList<ExternalCamera>.self, forKey: .cameras))?.items ?? []
        audioSources = (try? c.decodeIfPresent(LossyList<AudioDevice>.self, forKey: .audio_sources))?.items ?? []
        audioSinks = (try? c.decodeIfPresent(LossyList<AudioDevice>.self, forKey: .audio_sinks))?.items ?? []
        dimosProc = try? c.decodeIfPresent(DimosProc.self, forKey: .dimos_proc)
        map = try? c.decodeIfPresent(MapSummary.self, forKey: .map)
        phone = try? c.decodeIfPresent(PhoneSummary.self, forKey: .phone)
        stop = (try? c.decodeIfPresent(Bool.self, forKey: .stop)) ?? false
        fallen = (try? c.decodeIfPresent(Bool.self, forKey: .fallen)) ?? false
        fall = try? c.decodeIfPresent(Fall.self, forKey: .fall)
        stance = try? c.decodeIfPresent(Stance.self, forKey: .stance)
        mode = try? c.decodeIfPresent(String.self, forKey: .mode)
        battery_pct = c.num(.battery_pct)
        if let b = try? c.decodeIfPresent(Bool.self, forKey: .link) { linkUp = b }
        else if let s = try? c.decodeIfPresent(String.self, forKey: .link) { linkUp = s.lowercased() == "ok" }
        controller = try? c.decodeIfPresent(String.self, forKey: .controller)
        estop = (try? c.decodeIfPresent(Bool.self, forKey: .estop)) ?? false
        dogLink = try? c.decodeIfPresent(DogLink.self, forKey: .dog_link)
        avoid = try? c.decodeIfPresent(Bool.self, forKey: .avoid)
        tight = try? c.decodeIfPresent(Bool.self, forKey: .tight)
        bodyHeight = c.num(.body_height)
        if let q = try? c.decodeIfPresent([Double].self, forKey: .joints), q.count == 12, q.allSatisfy(\.isFinite) { joints = q }
        jointsAge = c.num(.joints_age)
        if let r = try? c.decodeIfPresent([Double].self, forKey: .rpy), r.count == 3, r[0].isFinite, r[1].isFinite {
            roll = r[0]; pitch = r[1]
        }
        dimos = try? c.decodeIfPresent(DimosSummary.self, forKey: .dimos)
    }
    enum K: String, CodingKey { case pose, mode, battery_pct, link, controller, estop, dog_link, avoid, tight, body_height, dimos, stop, fallen, fall, stance, dimos_proc, map, phone, joints, joints_age, rpy, cameras, audio_sources, audio_sinks }
}

/// Planner status as DimOS sends it through the hub (contract: `{"t":"dimos", ...}`).
struct DimosStatus: Decodable, Equatable {
    var status = "offline"
    var goal: SIMD2<Double>?
    /// Odom-frame [x, y] points, empty when there is no plan.
    var path: [SIMD2<Double>] = []
    var dryRun = false
    var reason: String?

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        status = (try? c.decodeIfPresent(String.self, forKey: .status)) ?? "offline"
        if let g = try? c.nestedContainer(keyedBy: K.self, forKey: .goal), let x = g.num(.x), let y = g.num(.y) {
            goal = SIMD2(x, y)
        }
        let raw = (try? c.decodeIfPresent([[Double]].self, forKey: .path)) ?? []
        path = raw.compactMap { $0.count >= 2 && $0[0].isFinite && $0[1].isFinite ? SIMD2($0[0], $0[1]) : nil }
        dryRun = (try? c.decodeIfPresent(Bool.self, forKey: .dry_run)) ?? false
        reason = try? c.decodeIfPresent(String.self, forKey: .reason)
    }
    enum K: String, CodingKey { case status, goal, path, dry_run, reason, x, y }

    /// A goal is in progress: the cancel button shows.
    var goalActive: Bool { ["planning", "driving", "blocked"].contains(status) }
}

extension KeyedDecodingContainer {
    /// Number that may arrive as int, float, or null.
    func num(_ k: Key) -> Double? {
        if let d = try? decodeIfPresent(Double.self, forKey: k) { return d }
        if let i = try? decodeIfPresent(Int.self, forKey: k) { return Double(i) }
        return nil
    }
}

/// One WebSocket + one MJPEG stream to a go2hub. Never talks to the dog itself.
@Observable
final class HubClient {
    enum Phase: Equatable { case idle, connecting, connected, failed(String) }

    // Speed caps sent at full stick deflection. The hub clamps again (contract caps).
    static let maxVx = 0.5, maxVy = 0.3, maxWz = 1.0
    static let moveHz = 15.0

    private(set) var address: HubAddress?
    private(set) var phase: Phase = .idle
    private(set) var state = RobotState()
    private(set) var lastStateAt: Date?
    private(set) var video: UIImage?
    private(set) var videoFps = 0.0
    private(set) var videoError: String?
    private(set) var lidarPoints = 0
    private(set) var lidarHz = 0.0
    private(set) var sentMoves = 0
    private(set) var lastSent: String?
    /// Latest planner status (path, goal, reason). Only meaningful while `dimosOn`.
    private(set) var dimosStatus = DimosStatus()
    /// Last goal this phone sent (odom x, y), drawn until the planner reports its own goal.
    private(set) var sentGoal: SIMD2<Double>?

    let clientName: String
    /// Sport-command catalog + results (contract: "Actions catalog").
    let actions = ActionStore()
    /// Top-down LiDAR map for the Navigate screen, fed from every frame.
    let navMap = NavMap()
    /// Memory + agent (contract v1): agent state + feed, places, memory hits, coverage, frame photos.
    let agent = AgentStore()
    let dogAudio = DogAudio()
    /// External camera detections (contract `camera_event`), newest last, at most 50. Not drawn yet.
    private(set) var cameraEvents: [CameraEvent] = []
    /// Bumped on every `report_ready` (a finished agent task's report, go2hub/reports.py).
    private(set) var reportsVersion = 0
    /// One MJPEG reader per external camera, created on first use; each streams only while a view holds it.
    @ObservationIgnored private var cameraFeeds: [String: CameraFeed] = [:]
    @ObservationIgnored private var h264Feeds: [String: H264Feed] = [:]
    /// Extra handlers for message types this client doesn't know, keyed by `t` (other lanes, e.g. go2scan).
    /// Called on the main actor with the raw JSON.
    @ObservationIgnored var onMessage: [String: @MainActor (Data) -> Void] = [:]

    /// Send any JSON message (other lanes' additive contract messages). Not for motion: use the typed calls.
    func sendRaw(_ obj: [String: Any]) { send(obj) }

    /// Latest LiDAR frame; the 3D view pulls it (kept out of observation so SwiftUI doesn't redraw per frame).
    @ObservationIgnored private(set) var lidar: LidarFrame?
    @ObservationIgnored var onLidar: (@MainActor (LidarFrame) -> Void)?

    // Stick inputs, -1...1. Set by the sticks; read by the move loop.
    @ObservationIgnored private var left = CGPoint.zero
    @ObservationIgnored private var right = CGPoint.zero
    private(set) var leftHeld = false
    private(set) var rightHeld = false

    @ObservationIgnored private var ws: URLSessionWebSocketTask?
    @ObservationIgnored private var wsSession: URLSession?
    @ObservationIgnored private var receiveTask: Task<Void, Never>?
    @ObservationIgnored private var moveTask: Task<Void, Never>?
    @ObservationIgnored private var watchdog: Task<Void, Never>?
    @ObservationIgnored private var lidarTimes: [Date] = []
    @ObservationIgnored private lazy var mjpeg = MJPEGStream(
        onFrame: { [weak self] img, fps in
            guard let self, self.address != nil else { return }
            self.video = img
            self.videoFps = fps
            self.videoError = nil
        },
        onState: { [weak self] streaming, err in
            guard let self, self.address != nil else { return }
            if !streaming {
                self.videoError = err
                self.videoFps = 0
                self.retryVideo()
            }
        })

    init() {
        let key = "go2.clientSuffix"
        let suffix = UserDefaults.standard.string(forKey: key) ?? String(UUID().uuidString.prefix(4))
        UserDefaults.standard.set(suffix, forKey: key)
        clientName = "\(UIDevice.current.model) \(suffix)"
    }

    // MARK: derived

    var isConnected: Bool { phase == .connected }
    var linkFresh: Bool { lastStateAt.map { Date().timeIntervalSince($0) < 1.5 } ?? false }
    var isController: Bool { state.controller == clientName }
    var anotherController: String? {
        guard let c = state.controller, c != clientName else { return nil }
        return c
    }
    var canDrive: Bool {
        isConnected && linkFresh && isController && !state.estop && !state.stop && !state.fallen && state.linkUp != false
    }
    /// Control rules v2 R1: a stick touch takes control when nobody or DimOS holds it (paired pilot, no latch).
    var canTakeOver: Bool {
        isConnected && linkFresh && !needsPairing && role != "viewer" && !state.estop && !state.stop && !state.fallen
            && state.linkUp != false && (state.controller == nil || state.controller == "DimOS" || isController)
    }
    /// Sticks are live when touching them would drive: we hold control, or a touch takes it (R1).
    var sticksEnabled: Bool { canDrive || canTakeOver }
    /// Short notice over the Drive screen ("You took over. DimOS stopped."), cleared after ~2.5 s by the view.
    /// Top-centre alert on Drive: what just happened (takeover, rule fired, report ready, link lost / back,
    /// controller changed, zoom level). Fades after `dur` s; nothing there when idle.
    @ObservationIgnored private var wasFresh = false
    private(set) var toast: (text: String, at: Date, icon: String, tone: Tone, dur: Double)?
    func showToast(_ text: String, icon: String = "hand.raised.fill", tone: Tone = .warning, for dur: Double = 2.5) {
        toast = (text, Date(), icon, tone, dur)
    }
    /// When a stick touch sent take_control; moves may go out for 1 s before the state shows us as controller.
    @ObservationIgnored private var takeoverAt: Date?
    private var takeoverPending: Bool {
        guard let t = takeoverAt else { return false }
        return Date().timeIntervalSince(t) < 1.0 && canTakeOver
    }

    // MARK: connection

    /// remember = false for test/launch-env connections, so they never become the saved hub.
    func connect(_ addr: HubAddress, remember: Bool = true) {
        disconnect()
        address = addr
        if remember { UserDefaults.standard.set(try? JSONEncoder().encode(addr), forKey: "go2.lastHub.v2") }
        startPings()
        actions.load(from: addr)
        agent.send = { [weak self] m in self?.send(m) }
        agent.attach(addr)
        openSocket()
        startVideo()
        watchdog = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                guard let self else { return }
                // Link lost: stop sending moves. The hub's 300 ms lease stops the dog.
                if !self.linkFresh, self.moveTask != nil { self.stopMoveLoop() }
                let fresh = self.linkFresh
                if fresh != self.wasFresh, self.lastStateAt != nil {
                    self.showToast(fresh ? "Link back" : "Link lost", icon: fresh ? "wifi" : "wifi.slash",
                                   tone: fresh ? .success : .critical, for: fresh ? 2 : 4)
                }
                self.wasFresh = fresh
            }
        }
    }

    /// Set when the person taps Disconnect: auto-connect waits until they pick a hub.
    var autoConnectPaused = false

    /// Disconnect on purpose: forget the saved hub and stop auto-connect.
    func userDisconnect() {
        disconnect()
        autoConnectPaused = true
        UserDefaults.standard.removeObject(forKey: "go2.lastHub.v2")
    }

    static func lastHub() -> HubAddress? {
        guard let d = UserDefaults.standard.data(forKey: "go2.lastHub.v2") else { return nil }
        return try? JSONDecoder().decode(HubAddress.self, from: d)
    }

    func disconnect() {
        dogAudio.stopAll()
        stopMoveLoop()
        pingTask?.cancel()
        pings.removeAll()
        rttSamples.removeAll()
        phoneRttMs = nil
        phoneLossPct = nil
        role = nil
        codeRequired = false
        codeRejected = false
        watchdog?.cancel()
        receiveTask?.cancel()
        ws?.cancel(with: .goingAway, reason: nil)
        wsSession?.invalidateAndCancel()
        ws = nil
        wsSession = nil
        mjpeg.stop()
        for f in cameraFeeds.values { f.shutdown() }
        cameraFeeds.removeAll()
        for f in h264Feeds.values { f.shutdown() }
        h264Feeds.removeAll()
        cameraEvents.removeAll()
        address = nil
        phase = .idle
        state = RobotState()
        lastStateAt = nil
        video = nil
        videoFps = 0
        videoError = nil
        lidar = nil
        lidarPoints = 0
        lidarHz = 0
        dimosStatus = DimosStatus()
        dimosModeResult = nil
        sentGoal = nil
        actions.reset()
        navMap.reset()
        agent.reset()
        endKillHold()
        recoverSentAt = nil
        stanceWarningDismissed = false
    }

    private func openSocket() {
        guard let addr = address, let url = addr.url("ws", "/ws") else {
            phase = .failed("Bad address")
            return
        }
        phase = .connecting
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 5
        let session = URLSession(configuration: cfg)
        let task = session.webSocketTask(with: url)
        task.maximumMessageSize = 1 << 20
        wsSession = session
        ws = task
        task.resume()
        sendHello()
        receiveTask = Task { [weak self] in await self?.receiveLoop(task) }
    }

    private func receiveLoop(_ task: URLSessionWebSocketTask) async {
        while !Task.isCancelled {
            do {
                let msg = try await task.receive()
                guard task === ws else { return }
                if phase != .connected { phase = .connected }
                switch msg {
                case .string(let s): handleText(Data(s.utf8))
                case .data(let d): handleBinary(d)
                @unknown default: break
                }
            } catch {
                guard task === ws, !Task.isCancelled else { return }
                phase = .failed(Self.describe(error))
                stopMoveLoop()
                try? await Task.sleep(for: .seconds(2))
                guard task === ws, !Task.isCancelled else { return }
                openSocket() // reconnect while an address is set
                return
            }
        }
    }

    private static func describe(_ e: Error) -> String {
        let ns = e as NSError
        switch ns.code {
        case NSURLErrorCannotConnectToHost: return "Hub isn't answering. Is it running?"
        case NSURLErrorTimedOut: return "Hub timed out"
        case NSURLErrorNotConnectedToInternet, NSURLErrorNetworkConnectionLost: return "No network. Same Wi-Fi as the Mac?"
        default: return e.localizedDescription
        }
    }

    private func handleText(_ d: Data) {
        struct Tag: Decodable { let t: String }
        guard let tag = try? JSONDecoder().decode(Tag.self, from: d) else { return }
        if tag.t == "hello_ack" {
            struct Ack: Decodable { let role: String?; let code_ok: Bool?; let code_required: Bool? }
            if let a = try? JSONDecoder().decode(Ack.self, from: d) {
                role = a.role
                codeRequired = a.code_required ?? false
                if a.code_ok == false, sentCode {
                    codeRejected = true
                    if let addr = address { PairingStore.remove(for: addr) }
                }
            }
            return
        }
        if tag.t == "pong" {
            struct Pong: Decodable { let id: Int }
            if let p = try? JSONDecoder().decode(Pong.self, from: d), let sent = pings[p.id] {
                pings[p.id] = nil
                rttSamples.append(Date().timeIntervalSince(sent) * 1000)
                if rttSamples.count > 5 { rttSamples.removeFirst() }
                phoneRttMs = rttSamples.sorted()[rttSamples.count / 2]
            }
            return
        }
        if tag.t == "action_result" { actions.apply(result: d); return }
        if tag.t == "report_ready" {
            // hub (go2hub/reports.py): a finished task's report bundle is on disk -> the Watch screen reloads its list
            struct R: Decodable { let id: String; let kind: String?; let title: String?; let status: String? }
            if let r = try? JSONDecoder().decode(R.self, from: d) {
                reportsVersion += 1
                if r.kind == "watch" { WatchNotify.reportReady(id: r.id, title: r.title, status: r.status) }
                showToast("Report ready\(r.title.map { ": \($0)" } ?? "")", icon: "doc.text.image", tone: .success, for: 3)
            }
            onMessage[tag.t]?(d)
            return
        }
        if tag.t == "agent_event" { agent.apply(event: d); onMessage[tag.t]?(d); return }
        if tag.t == "agent_chats" { agent.apply(chats: d); return }
        if tag.t == "agent_chat" { agent.apply(chatHistory: d); return }
        if tag.t == "memory_result" { agent.apply(memoryResult: d); onMessage[tag.t]?(d); return }
        if tag.t == "dimos_mode_result" {
            struct R: Decodable { let ok: Bool; let mode: String?; let reason: String? }
            if let r = try? JSONDecoder().decode(R.self, from: d) {
                dimosModeResult = (r.ok, r.mode, r.reason, Date())
                if !r.ok { UINotificationFeedbackGenerator().notificationOccurred(.error) }
            }
            return
        }
        if tag.t == "dimos", let st = try? JSONDecoder().decode(DimosStatus.self, from: d) {
            if st != dimosStatus { dimosStatus = st }
            if st.goal != nil || ["offline", "idle", "arrived", "failed"].contains(st.status) { sentGoal = nil }
            return
        }
        if tag.t == "audio_talk_result" {
            struct R: Decodable { let ok: Bool; let on: Bool?; let reason: String? }
            if let r = try? JSONDecoder().decode(R.self, from: d) { dogAudio.onTalkResult(ok: r.ok, on: r.on, reason: r.reason) }
            return
        }
        if tag.t == "camera_event" {
            if let e = try? JSONDecoder().decode(CameraEvent.self, from: d) {
                cameraEvents.append(e)
                if cameraEvents.count > 50 { cameraEvents.removeFirst(cameraEvents.count - 50) }
                if e.rule != nil {
                    WatchNotify.ruleFired(e)
                    showToast("Watch: \(e.description ?? e.label ?? "rule fired")", icon: "eye.fill", tone: .warning, for: 4)
                }
            }
            onMessage[tag.t]?(d)
            return
        }
        if tag.t == "state", let s = try? JSONDecoder().decode(RobotState.self, from: d) {
            if s.dimos == nil, dimosStatus.status != "offline" { dimosStatus = DimosStatus(); sentGoal = nil }
            let wasFallen = state.fallen
            let hadState = lastStateAt != nil, oldCtl = state.controller
            state = s
            lastStateAt = Date()
            if hadState, s.controller != oldCtl {  // controller changed
                let who = s.controller == clientName ? "You drive" : s.controller.map { "\($0) drives" } ?? "Nobody drives"
                showToast(who, icon: s.controller == clientName ? "person.fill" : "person.fill.questionmark",
                          tone: s.controller == clientName ? .success : .neutral, for: 2)
            }
            agent.apply(state: d)
            if s.estop || s.stop || s.fallen || s.controller != clientName { stopMoveLoop() }
            if s.fallen && !wasFallen { fallAlarm() }
            return
        }
        onMessage[tag.t]?(d)
    }

    private func handleBinary(_ d: Data) {
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let frame = LidarFrame.parse(d) else { return }
            await MainActor.run {
                guard let self, self.address != nil else { return }
                let now = Date()
                self.lidarTimes.append(now)
                self.lidarTimes.removeAll { now.timeIntervalSince($0) > 3 }
                self.lidarHz = Double(self.lidarTimes.count) / 3
                self.lidar = frame
                self.lidarPoints = frame.count
                self.navMap.ingest(frame, pose: self.state.pose, ground: self.groundZ(frame))
                self.onLidar?(frame)
            }
        }
    }

    /// Rider mode: this phone rides on the dog and never shows the dog's video, so it stops pulling it.
    var videoPaused = false {
        didSet {
            guard videoPaused != oldValue else { return }
            if videoPaused {
                videoRetry?.cancel(); videoRetry = nil
                mjpeg.stop()
            } else if address != nil {
                startVideo()
            }
        }
    }

    private func startVideo() {
        guard !videoPaused, let url = address?.url("http", "/video.mjpeg") else { return }
        mjpeg.start(url: url)
    }

    // MARK: external cameras (contract "External cameras (contract v1)")

    func camera(_ id: String) -> ExternalCamera? { state.cameras.first { $0.id == id } }

    /// The reader for one external camera. It streams only while a view holds it (`.streamsCamera`), so the
    /// phone pulls a camera over WiFi only while it is on screen.
    /// A rider camera's H.264 (hub `/cameras/{id}/h264`), streamed while a view holds it.
    func h264Feed(_ id: String) -> H264Feed {
        if let f = h264Feeds[id] { return f }
        let f = H264Feed(id: id) { [weak self] in self?.address?.url("ws", "/cameras/\(CameraPaths.seg(id))/h264") }
        h264Feeds[id] = f
        return f
    }

    func cameraFeed(_ id: String, pip: Bool = false) -> CameraFeed {
        let key = pip ? "\(id)|pip" : id
        if let f = cameraFeeds[key] { return f }
        let f = CameraFeed(id: id) { [weak self] in self?.address?.url("http", CameraPaths.video(id, pip: pip)) }
        cameraFeeds[key] = f
        return f
    }

    @ObservationIgnored private var videoRetry: Task<Void, Never>?
    private func retryVideo() {
        guard videoRetry == nil else { return }
        videoRetry = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard let self else { return }
            self.videoRetry = nil
            if self.address != nil { self.startVideo() }
        }
    }

    // MARK: pairing (contract: hello code, hello_ack)

    /// Role the hub gave us in hello_ack; nil until it answers (or for hubs without pairing).
    private(set) var role: String?
    private(set) var codeRequired = false
    /// The last code we sent was wrong (or pairing is locked); it was removed from the Keychain.
    private(set) var codeRejected = false
    /// Pairing is on and we are only a viewer: the person needs to enter the hub's code to drive.
    var needsPairing: Bool { codeRequired && role == "viewer" }
    var isPairedPilot: Bool { codeRequired && role == "pilot" }

    @ObservationIgnored private var sentCode = false

    private func sendHello() {
        var hello: [String: Any] = ["t": "hello", "name": clientName, "role": "pilot"]
        sentCode = false
        if let a = address, let code = PairingStore.code(for: a) ?? Self.testCode { hello["code"] = code; sentCode = true }
        send(hello, log: false) // carries the code: keep it out of "Last sent"
        lastSent = #"{"t":"hello"}"#
    }

    /// GO2PAIRCODE in the launch environment (Simulator tests against a test hub), used when the Keychain has none.
    private static var testCode: String? { ProcessInfo.processInfo.environment["GO2PAIRCODE"] }

    /// Store the 6-digit code for this hub and say hello again (the hub answers every hello).
    func pair(code: String) {
        guard let a = address else { return }
        PairingStore.save(code, for: a)
        codeRejected = false
        sendHello()
    }

    func setAvoid(_ on: Bool) { send(["t": "set_avoid", "enable": on]) }

    /// Why this phone can't switch Tight mode now, or nil. The hub takes `tight` from the controller only;
    /// with nobody driving we take control first (same as a stick touch), never from DimOS or another pilot.
    var tightBlocker: String? {
        if !isConnected { return "Not connected" }
        if state.tight == nil { return "This hub has no Tight mode (update the hub)" }
        if needsPairing { return "Pair with the hub first" }
        if isController { return nil }
        if let c = anotherController { return c == "DimOS" ? "DimOS is driving. Take control first" : "\(c) is driving" }
        return nil
    }

    /// `{"t":"tight","on":...}` (taking control first when nobody drives).
    func setTight(_ on: Bool) {
        guard tightBlocker == nil else { return }
        if !isController { takeControl() }
        send(["t": "tight", "on": on])
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }

    // MARK: link quality (phone to hub)

    /// Median of the last 5 ping RTTs, ms.
    private(set) var phoneRttMs: Double?
    /// Pings with no pong after 3 s, out of the last 10 sent, percent.
    private(set) var phoneLossPct: Double?
    @ObservationIgnored private var pingTask: Task<Void, Never>?
    @ObservationIgnored private var pings: [Int: Date] = [:]
    @ObservationIgnored private var pingLog: [(id: Int, at: Date)] = []
    @ObservationIgnored private var rttSamples: [Double] = []
    @ObservationIgnored private var pingID = 0

    private func startPings() {
        pingTask?.cancel()
        pingTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard let self else { return }
                guard self.isConnected else { continue }
                self.pingID += 1
                let now = Date()
                self.pings[self.pingID] = now
                self.pingLog.append((self.pingID, now))
                if self.pingLog.count > 13 { self.pingLog.removeFirst() }
                self.send(["t": "ping", "id": self.pingID], log: false)
                // Loss over the 10 pings that are old enough (> 3 s) to have been answered.
                let judged = self.pingLog.filter { now.timeIntervalSince($0.at) > 3 }.suffix(10)
                if !judged.isEmpty {
                    let lost = judged.filter { self.pings[$0.id] != nil }.count
                    self.phoneLossPct = Double(lost) * 100 / Double(judged.count)
                }
                self.pings = self.pings.filter { now.timeIntervalSince($0.value) < 10 }
            }
        }
    }

    // MARK: commands

    private func send(_ obj: [String: Any], log: Bool = true) {
        guard let ws, let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
              let text = String(data: data, encoding: .utf8) else { return }
        if log { lastSent = text }
        ws.send(.string(text)) { _ in }
    }

    func takeControl() { send(["t": "take_control"]) }

    /// Dog audio: talk on / off, and the mic chunks (binary `[n][tag][body]`).
    func sendAudioTalk(_ on: Bool) { send(["t": "audio_talk", "on": on]) }
    /// Rider phone forward lens: wide / ultrawide / tele (pilot; the phone answers with its new lens in state).
    func sendRiderLens(_ lens: String) { send(["t": "rider_lens", "lens": lens]) }
    /// Rider flashlight on / off (level 0.1..1).
    func sendRiderTorch(_ on: Bool, level: Double = 1) { send(on ? ["t": "rider_torch", "on": true, "level": level] : ["t": "rider_torch", "on": false]) }
    /// The Go2's own front LEDs 0..10 (hub dog_light; UNVERIFIED on the Air).
    func sendDogLight(_ level: Int) { send(["t": "dog_light", "level": level]) }
    /// Rider phone forward camera zoom (sensor zoom, 1 = none); x, y = focus point (0..1 of the frame).
    func sendRiderZoom(_ factor: Double, x: Double? = nil, y: Double? = nil) {
        var m: [String: Any] = ["t": "rider_zoom", "factor": (factor * 100).rounded() / 100]
        if let x, let y { m["x"] = x; m["y"] = y }
        send(m, log: false)
    }
    func sendBinary(_ d: Data) { ws?.send(.data(d)) { _ in } }

    /// Give joystick control back (leaving Drive, app to background). The hub stops any move; controller -> null.
    /// Goals still work without control: a paired pilot's goal with no controller goes to DimOS.
    func releaseControl() {
        stopMoveLoop()
        guard isController else { return }
        send(["t": "release_control"])
    }
    func action(_ name: String) { send(["t": "action", "name": name]) }

    /// Any catalog command. `confirm` only for danger commands, after the hold + clear-area sheet.
    func sendAction(_ name: String, params: [String: Any]? = nil, confirm: Bool = false) {
        var m: [String: Any] = ["t": "action", "name": name]
        if let params, !params.isEmpty { m["params"] = params }
        if confirm { m["confirm"] = true }
        actions.willSend(name, toggleOn: params?["on"] as? Bool)
        if actions.item(name)?.isDanger != true { UIImpactFeedbackGenerator(style: .light).impactOccurred() }
        send(m)
    }

    /// Commands are accepted by the hub only from the controller with no latch (stop, kill, fallen).
    var canAct: Bool {
        isConnected && isController && !state.estop && !state.stop && !state.fallen && state.linkUp != false
    }

    /// Stand, Lie down and Sit stay allowed while Stop is latched (repositioning; hub rule STOP_OK).
    static let stopOK: Set<String> = ["stand", "lie_down", "sit_down", "sit"]
    func canSend(_ name: String) -> Bool {
        canAct || (state.stop && Self.stopOK.contains(name)
                   && isConnected && isController && !state.estop && !state.fallen && state.linkUp != false)
    }

    // MARK: stop, kill, fall (contract: "Stop vs kill, and fall auto-kill" in docs/PROTOCOL.md)

    /// Stop (tap): StopMove, the dog stays standing; latched until the controller clears it. Any client.
    func stop() {
        stopMoveLoop()
        send(["t": "stop"])
        UIImpactFeedbackGenerator(style: .heavy).impactOccurred()
    }

    /// Kill: StopMove + Damp, motors limp. Only reachable through a completed 1.0 s hold
    /// (`beginKillHold` / `endKillHold`); a tap never sends it. Wire message unchanged: `estop`.
    private func kill() {
        stopMoveLoop()
        send(["t": "estop"])
        UINotificationFeedbackGenerator().notificationOccurred(.warning)
    }

    static let killHoldSeconds = 1.0
    /// When the current Kill hold started; nil when nobody is holding. The button draws its ring from this.
    private(set) var killHoldStart: Date?
    @ObservationIgnored private var killHoldTask: Task<Void, Never>?

    /// Finger down on Kill. Sends `estop` only if the hold is still on after `killHoldSeconds`.
    func beginKillHold() {
        guard killHoldStart == nil else { return }
        let start = Date()
        killHoldStart = start
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        killHoldTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(Int(Self.killHoldSeconds * 1000)))
            guard let self, !Task.isCancelled, self.killHoldStart == start else { return }
            self.killHoldStart = nil
            self.killHoldTask = nil
            self.kill()
        }
    }

    /// Finger up (or the gesture was cancelled). Early release sends nothing.
    func endKillHold() {
        killHoldTask?.cancel()
        killHoldTask = nil
        killHoldStart = nil
    }

    /// Clears stop and e-stop (kill). Only the controller may; the hub ignores anyone else.
    func clearEstop() { send(["t": "clear_estop"]) }

    /// RecoveryStand: clears `fallen` on the hub. Needs control (and no e-stop latched).
    func recover() {
        recoverSentAt = Date()
        action("recovery")
    }

    /// Set when Recover was sent; "recovering" lasts the hub's 6 s fall-check grace after it.
    private(set) var recoverSentAt: Date?
    func isRecovering(at now: Date = Date()) -> Bool {
        if let t = recoverSentAt, now.timeIntervalSince(t) < 6 { return true }
        return state.mode.map { $0.localizedCaseInsensitiveContains("recover") } ?? false
    }

    /// The stance warning from link-up was dismissed for this connection.
    var stanceWarningDismissed = false
    var stanceWarning: String? {
        guard isConnected, !stanceWarningDismissed, let w = state.stance?.warning, !w.isEmpty else { return nil }
        return w
    }

    /// Loud, repeated haptic when the hub reports a fall. Stops early if the fall clears.
    private func fallAlarm() {
        let note = UINotificationFeedbackGenerator()
        let thump = UIImpactFeedbackGenerator(style: .heavy)
        note.prepare(); thump.prepare()
        Task { [weak self] in
            for _ in 0..<4 {
                guard let self, self.state.fallen else { return }
                note.notificationOccurred(.error)
                try? await Task.sleep(for: .milliseconds(180))
                thump.impactOccurred(intensity: 1)
                try? await Task.sleep(for: .milliseconds(420))
            }
        }
    }

    /// Floor height in odom z: pose z minus the standing body height when the hub sends it,
    /// else the low end of the frame's height range.
    func groundZ(_ f: LidarFrame?) -> Double {
        if let h = state.bodyHeight, h > 0.05, h < 0.8 { return state.pose.z - h }
        if let f, f.count > 100 { return Double(f.zMin) }
        return state.pose.z - 0.3
    }

    // MARK: DimOS navigation (contract: goal, cancel_goal, dimos)

    /// A planner is connected (state.dimos present).
    var dimosOn: Bool { isConnected && state.dimos != nil }
    /// Planner status word: the planner's own message wins, the state summary fills in before the first one.
    var dimosStatusWord: String {
        guard dimosOn else { return "offline" }
        return dimosStatus.status != "offline" ? dimosStatus.status : (state.dimos?.status ?? "idle")
    }
    var dimosDryRun: Bool { dimosStatus.dryRun || state.dimos?.dry_run == true }
    var goalActive: Bool { ["planning", "driving", "blocked"].contains(dimosStatusWord) }
    /// Goal to draw: the planner's, else the one we just sent.
    var shownGoal: SIMD2<Double>? { dimosStatus.goal ?? sentGoal }

    /// Odom-frame ground point. The hub drops it unless we hold control (or nobody does and we're a pilot).
    func sendGoal(x: Double, y: Double) {
        sentGoal = SIMD2(x, y)
        send(["t": "goal", "x": Self.round3(x), "y": Self.round3(y)])
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }

    // MARK: DimOS lifecycle (contract "DimOS lifecycle": dimos_mode, state.dimos_proc)

    /// The hub runs DimOS itself (newer hubs). False on older hubs: then DimOS is started by hand on the Mac.
    var hubRunsDimos: Bool { isConnected && state.dimosProc != nil }
    /// "off" | "dry" | "drive" as the hub runs it, nil on older hubs.
    var dimosMode: String? { state.dimosProc?.mode }
    /// DimOS is off, blocked or failed: the app offers one-tap Start.
    var dimosNeedsStart: Bool {
        guard let p = state.dimosProc else { return false }
        return p.mode == "off" || ["blocked", "failed"].contains(p.state)
    }
    /// Last answer to a dimos_mode (ok, mode, reason, when).
    private(set) var dimosModeResult: (ok: Bool, mode: String?, reason: String?, at: Date)?

    /// "dry" = plan only, "off". Any paired pilot. "drive" only through `setDimosDrive` (confirm sheet).
    func setDimosMode(_ mode: String) {
        precondition(mode != "drive", "drive goes through setDimosDrive")
        dimosModeResult = nil
        send(["t": "dimos_mode", "mode": mode])
    }

    /// Drive gate on (instant, no DimOS restart; PROTOCOL.md "Control rules v2"). Needs the confirm sheet, not control:
    /// DimOS gets control only when a goal is sent.
    func setDimosDrive() async {
        dimosModeResult = nil
        send(["t": "dimos_mode", "mode": "drive", "confirm": true])
    }

    /// odom -> map frame M (contract "Merged site map"), nil when the dog is not placed in the loaded map.
    /// Hubs without T_M_odom in state: identity for a new, unsaved map (M = odom there), else unknown.
    var mapFromOdom: RobotState.Pose? {
        guard let m = state.map else { return isConnected ? RobotState.Pose() : nil }
        if let t = m.tMOdom { return t }
        return m.localized && m.method == "new" ? RobotState.Pose() : nil
    }

    /// Relocalize in the loaded map with the dog's LiDAR (contract "Merged site map": relocalize icp).
    func relocalizeByLidar() { send(["t": "relocalize", "method": "icp"]) }

    /// Allowed from any client, like e-stop.
    func cancelGoal() {
        sentGoal = nil
        send(["t": "cancel_goal"])
    }

    // MARK: sticks

    /// Left stick: x = turn, y = forward. Right stick: x = strafe.
    func setStick(left isLeft: Bool, _ p: CGPoint?) {
        let wasHeld = leftHeld || rightHeld
        if isLeft { left = p ?? .zero; leftHeld = p != nil } else { right = p ?? .zero; rightHeld = p != nil }
        if leftHeld || rightHeld {
            if !wasHeld, !isController, canTakeOver {
                // R1: touch = takeover. The hub also takes control on our first move; take_control makes it explicit.
                if state.controller == "DimOS" {
                    showToast(goalActive ? "You took over. DimOS stopped." : "You took over from DimOS.")
                    UINotificationFeedbackGenerator().notificationOccurred(.warning)
                }
                takeoverAt = Date()
                takeControl()
            }
            if moveTask == nil, canDrive || takeoverPending { startMoveLoop() }
        } else {
            // Released: send nothing. The hub's move lease (300 ms) stops the dog.
            stopMoveLoop()
        }
    }

    @ObservationIgnored private var moveLoopID = 0

    private func startMoveLoop() {
        moveLoopID += 1
        let id = moveLoopID
        moveTask = Task { [weak self] in
            let period = Duration.milliseconds(Int(1000 / HubClient.moveHz))
            while !Task.isCancelled {
                guard let self, self.canDrive || self.takeoverPending, self.leftHeld || self.rightHeld else { break }
                let vx = Self.curve(Double(self.left.y)) * Self.maxVx
                let wz = -Self.curve(Double(self.left.x)) * Self.maxWz
                let vy = -Self.curve(Double(self.right.x)) * Self.maxVy
                self.send(["t": "move", "vx": Self.round3(vx), "vy": Self.round3(vy), "wz": Self.round3(wz)])
                self.sentMoves += 1
                try? await Task.sleep(for: period)
            }
            if self?.moveLoopID == id { self?.moveTask = nil }
        }
    }

    private func stopMoveLoop() {
        moveTask?.cancel()
        moveTask = nil
    }

    /// Dead zone 8 %, then a 1.6 power curve for fine control near centre.
    static func curve(_ v: Double) -> Double {
        let a = abs(v)
        guard a > 0.08 else { return 0 }
        let t = min((a - 0.08) / 0.92, 1)
        return pow(t, 1.6) * (v < 0 ? -1 : 1)
    }

    private static func round3(_ v: Double) -> Double { (v * 1000).rounded() / 1000 }
}
