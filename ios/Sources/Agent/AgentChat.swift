import SwiftUI
import UIKit

// The Ask screen's chat (meant to feel like an agent chat app):
// what you asked as your bubble, Claude's `say` as its bubbles, every run of thinking / tool steps folded into one
// quiet line ("Looking at the map · searching memory · 3 steps", tap to expand), what the agent looked at as
// tappable thumbnails, planned viewpoints as a small top-down map card.

// MARK: - model

/// One row of the chat, built from the event feed.
enum ChatItem: Identifiable {
    case user(seq: Int, text: String, delivery: AgentEvent.Delivery?)
    case say(AgentEvent)
    case steps(StepGroup)
    case viewpoints(AgentEvent)
    case found(AgentEvent)
    /// done / failed / cancelled
    case end(AgentEvent)

    var id: Int {
        switch self {
        case .user(let s, _, _): s
        case .say(let e), .viewpoints(let e), .found(let e), .end(let e): e.seq
        case .steps(let g): g.id
        }
    }

    /// Consecutive thinking / tool / goal / seen events become one group; images attach to their group.
    /// The same words never show twice: the agent often repeats its `found` / `say` text as the `done` text,
    /// so a repeat becomes a bare "Done" line, and found's text shows only when nothing later says it.
    static func build(_ events: [AgentEvent], taskText: String?) -> [ChatItem] {
        var out: [ChatItem] = []
        if let t = taskText, events.first?.kind != .user { out.append(.user(seq: -1, text: t, delivery: nil)) }
        var group: StepGroup?
        var shown: Set<String> = []
        func norm(_ t: String?) -> String? {
            let n = t?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            return n.isEmpty ? nil : n
        }
        func flush() { if let g = group { out.append(.steps(g)); group = nil } }
        for (i, e) in events.enumerated() {
            switch e.kind {
            case .user: flush(); shown = []; out.append(.user(seq: e.seq, text: e.text ?? "", delivery: e.delivery))  // each turn dedupes its own text
            case .say:
                flush()
                guard let n = norm(e.text), !shown.contains(n) else { continue }
                shown.insert(n); out.append(.say(e))
            case .viewpoints: flush(); out.append(.viewpoints(e))
            case .found:
                flush()
                if let n = norm(e.text), !shown.contains(n) {
                    let saidLater = events[(i + 1)...].contains { [.say, .done, .failed].contains($0.kind) && norm($0.text) == n }
                    if !saidLater { shown.insert(n); out.append(.say(e)) }
                }
                out.append(.found(e))
            case .done, .failed, .cancelled:
                flush()
                var end = e
                if let n = norm(e.text) { if shown.contains(n) { end.text = nil } else { shown.insert(n) } }
                out.append(.end(end))
            case .thinking, .tool, .goal, .seen, .other:
                if group == nil { group = StepGroup(id: e.seq) }
                group?.events.append(e)
            }
        }
        flush()
        return out
    }
}

struct StepGroup {
    let id: Int
    var events: [AgentEvent] = []

    /// Things the agent did (thinking is not a step).
    /// A tool's "result" event repeats its "start" (same call), so only starts count as steps.
    var steps: [AgentEvent] { events.filter { $0.kind != .thinking && $0.phase != "result" } }

    /// "Looking at the map · searching memory · 3 steps"
    var summary: String {
        var labels: [String] = []
        for e in steps {
            let l = StepLabel.text(e)
            if labels.last != l { labels.append(l) }
        }
        if labels.isEmpty { return "Thought it over" }
        let shown = labels.suffix(2).enumerated().map { $0.offset == 0 ? $0.element : $0.element.lowercasedFirst }
        let n = steps.count
        return (shown + (n > 1 ? ["\(n) steps"] : [])).joined(separator: " · ")
    }

    /// The live line: what's happening right now.
    var current: String {
        guard let last = events.last else { return "Working" }
        return last.kind == .thinking ? "Thinking" : StepLabel.text(last)
    }

    /// Latest thinking text, for the dim collapsed line.
    var lastThought: String? {
        events.last(where: { $0.kind == .thinking && !($0.text ?? "").isEmpty })?.text
    }
}

enum StepLabel {
    static func text(_ e: AgentEvent) -> String {
        switch e.kind {
        case .thinking: return "Thinking"
        case .goal: return "Driving to a viewpoint"
        case .seen: return "Spotted something"
        case .tool:
            switch e.tool ?? toolName(e.text) {
            case "map_image": return "Looking at the map"
            case "camera_frames": return "Looking through the camera"
            case "look_around": return "Looking around"
            case "go_to": return "Driving"
            case "memory_search": return "Searching memory"
            case "tag_place": return "Tagging a place"
            case "places": return "Checking places"
            case "detect": return "Checking the camera"
            case "stop": return "Stopping"
            case "report": return "Reporting"
            case let t?: return DriveView.modeText(t)
            case nil: return "Working"
            }
        default: return e.text.map { String($0.prefix(40)) } ?? "Working"
        }
    }

    static func icon(_ e: AgentEvent) -> String {
        switch e.kind {
        case .thinking: return "brain"
        case .goal: return "location.north"
        case .seen: return "eye"
        case .tool:
            switch e.tool ?? toolName(e.text) {
            case "map_image": return "map"
            case "camera_frames", "detect": return "camera"
            case "look_around": return "arrow.triangle.2.circlepath.camera"
            case "go_to": return "location.north"
            case "memory_search": return "photo.on.rectangle.angled"
            case "tag_place", "places": return "mappin"
            case "stop": return "stop.circle"
            default: return "wrench.and.screwdriver"
            }
        default: return "circle"
        }
    }

    /// "memory_search(text='ball')" -> "memory_search" (events from hubs that don't send `tool`).
    static func toolName(_ text: String?) -> String? {
        guard let t = text, let i = t.firstIndex(of: "(") else { return nil }
        return String(t[..<i])
    }
}

private extension String {
    var lowercasedFirst: String { prefix(1).lowercased() + dropFirst() }
}

/// An image the full-screen viewer shows.
struct ViewerImage: Identifiable {
    let id = UUID()
    let image: UIImage
    var caption: String?
}

// MARK: - feed

struct AgentChatFeed: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    @Binding var viewer: ViewerImage?
    @State private var expanded: Set<Int> = []

    var body: some View {
        let a = hub.agent
        let items = ChatItem.build(a.events, taskText: a.taskText)
        let live = a.working
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: DS.Space.s3) {
                    if items.isEmpty { emptyState }
                    ForEach(Array(items.enumerated()), id: \.element.id) { i, item in
                        row(item, isLast: i == items.count - 1, live: live).id(item.id)
                    }
                    if live, !(items.last.map(isSteps) ?? false) {
                        WorkingLine(text: a.agent?.step.map { StepLabel.text(AgentEvent.toolStub($0)) } ?? "Working")
                    }
                    Color.clear.frame(height: 1).id(Self.bottom)
                }
                .padding(.horizontal, DS.Space.s1)
                .padding(.vertical, DS.Space.s2)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .scrollIndicators(.hidden)
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: a.events.last?.seq) { _, _ in
                withAnimation(.easeOut(duration: DS.Motion.base)) { proxy.scrollTo(Self.bottom, anchor: .bottom) }
            }
            .onAppear { proxy.scrollTo(Self.bottom, anchor: .bottom) }
        }
    }

    private static let bottom = Int.min

    private func isSteps(_ i: ChatItem) -> Bool { if case .steps = i { true } else { false } }

    @ViewBuilder private func row(_ item: ChatItem, isLast: Bool, live: Bool) -> some View {
        switch item {
        case .user(let s, let t, let d):
            UserBubble(text: t, delivery: d) {
                if let e = hub.agent.events.first(where: { $0.seq == s }) { hub.agent.resend(e) }
            }
        case .say(let e):
            AssistantBubble(text: e.text ?? "")
        case .steps(let g):
            StepGroupRow(group: g, live: live && isLast, expanded: expanded.contains(g.id), viewer: $viewer) {
                withAnimation(.easeOut(duration: DS.Motion.fast)) {
                    if expanded.contains(g.id) { expanded.remove(g.id) } else { expanded.insert(g.id) }
                }
            }
        case .viewpoints(let e):
            ViewpointsMapCard(viewpoints: e.viewpoints ?? []) { ui.go(.space) }
        case .found(let e):
            FoundBubble(e: e, viewer: $viewer)
        case .end(let e):
            EndLine(e: e)
        }
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: DS.Space.s2) {
            Text("Ask for a place or a thing").font(TypeScale.heading).foregroundStyle(Tok.textPrimary)
            Text("\"Go to the front door\", \"find the orange ball, it's in the backyard near the fence\". "
                 + "The photo button searches what the dog has seen without moving it.")
                .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(DS.Space.s3)
    }
}

extension AgentEvent {
    /// A tool event made from `state.agent.step` (the tool name), for the live line.
    static func toolStub(_ step: String) -> AgentEvent {
        var e = AgentEvent(kind: .tool, text: nil)
        e.tool = step
        return e
    }
}

// MARK: - bubbles

struct UserBubble: View {
    let text: String
    /// Queued (sent while the agent works, not taken yet) or refused; nil = delivered.
    var delivery: AgentEvent.Delivery?
    var onResend: () -> Void = {}

    var body: some View {
        VStack(alignment: .trailing, spacing: DS.Space.s1) {
            HStack {
                Spacer(minLength: DS.Space.s10)
                Text(text)
                    .font(TypeScale.body)
                    .foregroundStyle(Tok.textOnInverse)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, DS.Space.s3 + 2)
                    .padding(.vertical, DS.Space.s2 + 2)
                    .background(Tok.bgInverse, in: RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
                    .opacity(delivery == nil ? 1 : 0.55)
                    .textSelection(.enabled)
            }
            switch delivery {
            case .queued:
                Label("Queued", systemImage: "clock")
                    .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    .labelStyle(.titleAndIcon)
                    .padding(.trailing, DS.Space.s1)
            case .notSent(let why):
                Button(action: onResend) {
                    Label(why.map { "Not sent (\($0)). Tap to resend" } ?? "Not sent. Tap to resend",
                          systemImage: "exclamationmark.circle")
                        .font(TypeScale.caption).foregroundStyle(Tok.warningFg)
                        .padding(.trailing, DS.Space.s1)
                        .frame(minHeight: DS.Layout.touchTarget)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            case nil:
                EmptyView()
            }
        }
        .animation(.easeOut(duration: DS.Motion.fast), value: delivery)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(accessibility)
    }

    private var accessibility: String {
        switch delivery {
        case .queued: "You, queued: \(text)"
        case .notSent: "You, not sent: \(text)"
        case nil: "You: \(text)"
        }
    }
}

struct AssistantBubble: View {
    let text: String
    var tone: Tone = .neutral
    var label: String?

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: DS.Space.s1) {
                if let label {
                    HStack(spacing: DS.Space.s1 + 2) {
                        AgentStatusDot(tone: tone)
                        Text(label).font(TypeScale.label).foregroundStyle(tone == .neutral ? Tok.textSecondary : tone.fg)
                    }
                }
                Text(text)
                    .font(TypeScale.body)
                    .foregroundStyle(Tok.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            .padding(.horizontal, DS.Space.s3 + 2)
            .padding(.vertical, DS.Space.s2 + 2)
            .background(Tok.bgRaised, in: RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous).strokeBorder(Tok.borderHairline, lineWidth: 1))
            Spacer(minLength: DS.Space.s8)
        }
        .accessibilityElement(children: .combine)
    }
}

/// done / failed / cancelled: done and failed read as Claude's last bubble; cancelled, or a done / failed whose
/// words were already said above, is a quiet status line.
struct EndLine: View {
    let e: AgentEvent
    var body: some View {
        switch (e.kind, e.text) {
        case (.done, let t?):
            AssistantBubble(text: t, tone: .success, label: "Done")
        case (.failed, let t?):
            AssistantBubble(text: t, tone: .critical, label: "Failed")
        case (.done, nil), (.failed, nil):
            let tone: Tone = e.kind == .done ? .success : .critical
            HStack(spacing: DS.Space.s1 + 2) {
                AgentStatusDot(tone: tone)
                Text(e.kind == .done ? "Done" : "Failed").font(TypeScale.label).foregroundStyle(tone.fg)
            }
            .padding(.leading, DS.Space.s2)
            .frame(minHeight: 28)
        default:
            HStack(spacing: DS.Space.s1 + 2) {
                Image(systemName: "xmark.circle").font(.system(size: 12))
                Text(e.text ?? "Cancelled").font(TypeScale.caption).lineLimit(2)
            }
            .foregroundStyle(Tok.textSecondary)
            .padding(.leading, DS.Space.s2)
        }
    }
}

/// Found: one Claude bubble with the photo inside, one line (distance or why Go here can't send), Go here + Map.
/// Lives in the feed (a bubble in the chat, not a card pinned on top).
struct FoundBubble: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    let e: AgentEvent
    @Binding var viewer: ViewerImage?
    @State private var result: String?

    private var target: FloorPoint? {
        if let p = e.found?.p { return p }
        if let x = e.x, let y = e.y { return FloorPoint(x: x, y: y) }
        return nil
    }

    /// The dog is already at the spot: the hub says so (`here`, or found within 1.5 m), unless the live distance
    /// shows it has since walked > 3 m away.
    private var isHere: Bool {
        if let t = target, let d = hub.distance(to: t), d > 3 { return false }
        return e.found?.here == true || (e.found?.distM).map { $0 < 1.5 } == true
    }

    var body: some View {
        let img = hub.agent.photos.image(e.found?.frame ?? e.frame) ?? hub.agent.inlineImages[e.seq]
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: DS.Space.s2) {
                Button {
                    if let img { viewer = ViewerImage(image: img, caption: e.text) }
                } label: {
                    FillPhoto(image: img, waiting: (e.found?.frame ?? e.frame) != nil, corner: DS.Radius.md)
                        .frame(maxWidth: .infinity)
                        .frame(height: 150)
                }
                .buttonStyle(.plain)
                .disabled(img == nil)
                .accessibilityLabel("Photo of what the agent found")
                .accessibilityHint("Opens it full screen")

                HStack(spacing: DS.Space.s1 + 2) {
                    AgentStatusDot(tone: .success)
                    Text("Found").font(TypeScale.label).foregroundStyle(Tone.success.fg)
                    Text(line).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1)
                }
                .padding(.horizontal, DS.Space.s1)

                HStack(spacing: DS.Space.s2) {
                    if isHere {
                        Label("You're here", systemImage: "checkmark.circle.fill")
                            .font(TypeScale.label).foregroundStyle(Tone.success.fg)
                            .frame(maxWidth: .infinity, minHeight: DS.Layout.touchTarget)
                    } else if let target {
                        Button { result = hub.goHere(target, approach: 1.0) } label: {
                            Label("Go here", systemImage: "location.north.fill").frame(maxWidth: .infinity)
                        }
                        .buttonStyle(PillButtonStyle(kind: .primary, height: DS.Layout.touchTarget))
                    }
                    Button("Map") { ui.go(.space) }
                        .buttonStyle(PillButtonStyle(kind: .secondary, height: DS.Layout.touchTarget))
                }
            }
            .padding(DS.Space.s2)
            .background(Tok.bgRaised, in: RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous).strokeBorder(Tok.borderHairline, lineWidth: 1))
            Spacer(minLength: DS.Space.s8)
        }
        .onChange(of: target) { result = nil }
    }

    private var line: String {
        if let result { return result }
        if isHere { return target.flatMap { Dist.text(hub.distance(to: $0)) } ?? "" }
        let parts = [target.flatMap { Dist.text(hub.distance(to: $0)) }, hub.goHereBlocker].compactMap { $0 }
        return parts.isEmpty ? "Go here walks the dog over" : parts.joined(separator: " · ")
    }
}

// MARK: - steps

/// One quiet line for a run of tool steps. Live: shimmer + dots. Collapsed thinking as a dim line under it.
/// Images the steps produced sit underneath as thumbnails, visible even while collapsed.
struct StepGroupRow: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    let group: StepGroup
    let live: Bool
    let expanded: Bool
    @Binding var viewer: ViewerImage?
    let toggle: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s1 + 2) {
            Button(action: toggle) {
                HStack(spacing: DS.Space.s1 + 2) {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(Tok.textTertiary)
                        .frame(width: 12)
                    if live {
                        Text(group.current + (group.steps.count > 1 ? " · \(group.steps.count) steps" : ""))
                            .font(TypeScale.caption)
                            .foregroundStyle(Tok.textSecondary)
                            .lineLimit(1)
                            .shimmer()
                        WorkingDots()
                    } else {
                        Text(group.summary)
                            .font(TypeScale.caption)
                            .foregroundStyle(Tok.textSecondary)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 0)
                }
                .frame(minHeight: 28)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(live ? "Working: \(group.current)" : group.summary)
            .accessibilityHint(expanded ? "Hides the steps" : "Shows each step")

            if expanded {
                VStack(alignment: .leading, spacing: DS.Space.s2) {
                    ForEach(group.events) { StepDetailRow(e: $0) }
                }
                .padding(.leading, DS.Space.s5)
                .transition(.opacity)
            } else if live, group.events.last?.kind == .thinking, let t = group.lastThought {
                Text(t)
                    .font(TypeScale.caption)
                    .italic()
                    .foregroundStyle(Tok.textTertiary)
                    .lineLimit(1)
                    .padding(.leading, DS.Space.s5)
            }

            let shots = images
            if !shots.isEmpty {
                ScrollView(.horizontal) {
                    HStack(spacing: DS.Space.s2) {
                        ForEach(shots) { s in
                            if s.map {
                                MapThumb(viewer: $viewer)
                            } else {
                                ChatThumb(seq: s.seq, frame: s.frame, size: 96, viewer: $viewer, caption: s.caption)
                            }
                        }
                    }
                    .padding(.leading, DS.Space.s5)
                }
                .scrollIndicators(.hidden)
            }
        }
    }

    struct Shot: Identifiable {
        let id: String
        let seq: Int
        var frame: FrameID?
        var map = false
        var caption: String?
    }

    /// The exact images Claude got (`frames`, map image included) first; then seen / found photos; then, on hubs
    /// without `frames`, a camera snapshot per camera tool and one phone-drawn map per group.
    private var images: [Shot] {
        var out: [Shot] = []
        var seenIDs: Set<FrameID> = []
        var mapShown = false
        for e in group.events {
            let t = e.tool ?? StepLabel.toolName(e.text)
            if !e.frames.isEmpty {
                for f in e.frames where seenIDs.insert(f).inserted {
                    out.append(Shot(id: "f\(f.raw)", seq: e.seq, frame: f, caption: t == "map_image" ? "Map the agent looked at" : e.text))
                }
                if t == "map_image" { mapShown = true }
            } else if e.kind == .tool, t == "map_image" {
                if !mapShown, !hub.agent.hubSendsFrames { out.append(Shot(id: "m\(e.seq)", seq: e.seq, map: true)); mapShown = true }
            } else if let f = e.frame {
                if seenIDs.insert(f).inserted { out.append(Shot(id: "f\(f.raw)", seq: e.seq, frame: f, caption: e.text)) }
            } else if hub.agent.inlineImages[e.seq] != nil || hub.agent.wantsSnapshot(e) {
                out.append(Shot(id: "s\(e.seq)", seq: e.seq, caption: e.text))
            }
        }
        return out
    }
}

struct StepDetailRow: View {
    let e: AgentEvent
    var body: some View {
        HStack(alignment: .top, spacing: DS.Space.s2) {
            Image(systemName: StepLabel.icon(e))
                .font(.system(size: 11))
                .foregroundStyle(Tok.textTertiary)
                .frame(width: 14, height: 16)
            if e.kind == .thinking {
                Text(e.text ?? "Thinking")
                    .font(TypeScale.caption).italic()
                    .foregroundStyle(Tok.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(alignment: .leading, spacing: 2) {
                    Text(StepLabel.text(e)).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    if let t = e.text, e.kind != .other {
                        Text(t)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(Tok.textTertiary)
                            .lineLimit(3)
                    }
                }
            }
        }
    }
}

/// Live "working" line when the last row is a bubble (e.g. right after Claude speaks).
struct WorkingLine: View {
    let text: String
    var body: some View {
        HStack(spacing: DS.Space.s1 + 2) {
            Text(text).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1).shimmer()
            WorkingDots()
        }
        .padding(.leading, DS.Space.s2)
        .frame(minHeight: 28)
        .accessibilityLabel("Working: \(text)")
    }
}

/// Three dots pulsing in turn.
struct WorkingDots: View {
    @Environment(\.accessibilityReduceMotion) private var reduce
    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 20, paused: reduce)) { ctx in
            let t = ctx.date.timeIntervalSinceReferenceDate
            HStack(spacing: 3) {
                ForEach(0..<3, id: \.self) { i in
                    let phase = (sin((t * 2 * .pi / 1.2) - Double(i) * 0.9) + 1) / 2
                    Circle().fill(Tok.textSecondary).frame(width: 4, height: 4).opacity(reduce ? 0.6 : 0.25 + 0.75 * phase)
                }
            }
        }
        .accessibilityHidden(true)
    }
}

private struct Shimmer: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduce
    func body(content: Content) -> some View {
        if reduce {
            content
        } else {
            content.overlay {
                TimelineView(.animation(minimumInterval: 1 / 30)) { ctx in
                    let p = ctx.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.6) / 1.6
                    GeometryReader { g in
                        LinearGradient(colors: [Tok.textPrimary.opacity(0), Tok.textPrimary, Tok.textPrimary.opacity(0)],
                                       startPoint: .leading, endPoint: .trailing)
                            .frame(width: max(40, g.size.width * 0.45))
                            .offset(x: -g.size.width * 0.45 + p * g.size.width * 1.45)
                    }
                }
                .mask(content)
                .allowsHitTesting(false)
            }
        }
    }
}

extension View {
    /// A highlight sweeping over text: the step that's running now.
    func shimmer() -> some View { modifier(Shimmer()) }
}

// MARK: - thumbnails + viewer

/// What the agent looked at: the event's own photo (memory frame / inline thumb / camera snapshot). Tap: full screen.
struct ChatThumb: View {
    @Environment(HubClient.self) private var hub
    let seq: Int
    let frame: FrameID?
    var size: CGFloat = 96
    @Binding var viewer: ViewerImage?
    var caption: String?

    var body: some View {
        let img = hub.agent.photos.image(frame) ?? hub.agent.inlineImages[seq]
        Button {
            if let img { viewer = ViewerImage(image: img, caption: caption) }
        } label: {
            FillPhoto(image: img, waiting: true, corner: DS.Radius.sm)
                .frame(width: size, height: size * 0.75)
                .frame(minHeight: DS.Layout.touchTarget)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(img == nil)
        .accessibilityLabel("Camera photo the agent looked at")
        .accessibilityHint("Opens it full screen")
    }
}

/// The agent looked at the map (the hub doesn't send its map PNG): a mini top-down map drawn here. Tap: full screen.
struct MapThumb: View {
    @Environment(HubClient.self) private var hub
    @Binding var viewer: ViewerImage?

    var body: some View {
        Button {
            let snap = MiniMapSnap(hub: hub, viewpoints: hub.agent.viewpoints)
            let r = ImageRenderer(content: MiniMapCanvas(snap: snap, labels: true).frame(width: 720, height: 720))
            r.scale = 2
            if let img = r.uiImage { viewer = ViewerImage(image: img, caption: "Map the agent looked at (drawn on this phone)") }
        } label: {
            MiniMapCanvas(snap: MiniMapSnap(hub: hub, viewpoints: hub.agent.viewpoints), labels: false)
                .frame(width: 96, height: 72)
                .clipShape(RoundedRectangle(cornerRadius: DS.Radius.sm, style: .continuous))
                .overlay(alignment: .bottomLeading) {
                    Image(systemName: "map").font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(Tok.textOnScrim).padding(DS.Space.s1)
                }
                .overlay(RoundedRectangle(cornerRadius: DS.Radius.sm, style: .continuous).strokeBorder(Tok.borderHairline, lineWidth: 1))
                .frame(minHeight: DS.Layout.touchTarget)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Map the agent looked at")
        .accessibilityHint("Opens it full screen")
    }
}

/// Full screen, pinch to zoom, drag to pan, double tap to reset / zoom in.
struct ImageViewer: View {
    let item: ViewerImage
    @Environment(\.dismiss) private var dismiss
    @State private var scale: CGFloat = 1
    @State private var base: CGFloat = 1
    @State private var offset: CGSize = .zero
    @State private var baseOffset: CGSize = .zero

    var body: some View {
        ZStack {
            Tok.bgScrim.ignoresSafeArea()
            Image(uiImage: item.image)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .scaleEffect(scale)
                .offset(offset)
                .gesture(
                    MagnifyGesture()
                        .onChanged { scale = min(8, max(1, base * $0.magnification)) }
                        .onEnded { _ in base = scale; if scale <= 1 { reset() } }
                        .simultaneously(with: DragGesture()
                            .onChanged { v in
                                guard scale > 1 else { return }
                                offset = CGSize(width: baseOffset.width + v.translation.width, height: baseOffset.height + v.translation.height)
                            }
                            .onEnded { _ in baseOffset = offset })
                )
                .onTapGesture(count: 2) {
                    withAnimation(.easeOut(duration: DS.Motion.base)) {
                        if scale > 1 { reset() } else { scale = 2.5; base = 2.5 }
                    }
                }
                .accessibilityLabel(item.caption ?? "Photo")
            VStack {
                HStack {
                    Spacer()
                    Button { dismiss() } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(Tok.textOnScrim)
                            .frame(width: 36, height: 36)
                            .background(Tok.bgScrim.opacity(0.6), in: Circle())
                            .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Close")
                }
                Spacer()
                if let c = item.caption {
                    Text(c).font(TypeScale.caption).foregroundStyle(Tok.textOnScrim.opacity(0.8))
                        .multilineTextAlignment(.center).lineLimit(3)
                }
            }
            .padding(DS.Space.s4)
        }
        .environment(\.colorScheme, .dark)
    }

    private func reset() { scale = 1; base = 1; offset = .zero; baseOffset = .zero }
}
