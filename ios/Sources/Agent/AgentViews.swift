import simd
import SwiftUI
import UIKit

// Shared pieces of the Ask screen, the Map's Ask bar and the Map / Drive "Tag this spot" row.

// MARK: - goals to agent / memory points

extension HubClient {
    /// Why "Go here" can't send now, or nil. Same rules as the Map's tap-to-go.
    var goHereBlocker: String? {
        if !isConnected { return "Not connected" }
        if !dimosOn { return dimosNeedsStart ? "Start DimOS first" : "DimOS isn't connected yet" }
        if needsPairing { return "Pair with the hub to send goals" }
        if let c = anotherController, c != "DimOS", c != "agent" { return "\(c) is driving. Take control first" }
        if state.fallen || state.estop { return "Clear the kill or fall first" }
        return nil
    }

    /// Cancel the agent's task, and the DimOS goal it was driving to (cancel_goal is allowed from any client).
    func cancelAgent() {
        agent.cancel()
        if goalActive { cancelGoal() }
    }

    /// The point in odom (the goal frame); nil when it is in M and the dog isn't placed.
    func odom(_ p: FloorPoint) -> SIMD2<Double>? {
        guard p.inMapFrame else { return SIMD2(p.x, p.y) }
        guard let T = mapFromOdom else { return nil }
        return SpaceMath.odomFromM(SIMD2(p.x, p.y), T)
    }

    func distance(to p: FloorPoint) -> Double? {
        guard let o = odom(p) else { return nil }
        return hypot(o.x - state.pose.x, o.y - state.pose.y)
    }

    /// Sends a goal at `p`, stopping `approach` m short of it on the line from the dog (found targets: 1 m).
    /// Returns what to show.
    @discardableResult
    func goHere(_ p: FloorPoint, approach: Double = 0) -> String {
        if let b = goHereBlocker { UINotificationFeedbackGenerator().notificationOccurred(.error); return b }
        guard var o = odom(p) else { return "Place the dog in the map first" }
        let d = SIMD2(state.pose.x, state.pose.y)
        let len = simd_distance(o, d)
        if approach > 0, len > approach { o = o + (d - o) / len * approach }
        sendGoal(x: o.x, y: o.y)
        return dimosDryRun ? "Goal sent. Plan only: DimOS plans, the dog stays" : "Goal sent"
    }
}

enum Dist {
    static func text(_ d: Double?) -> String? {
        guard let d else { return nil }
        return "\(d.formatted(.number.precision(.fractionLength(1)))) m away"
    }
}

// MARK: - agent status

extension AgentStore {
    /// One line: what the agent is doing.
    var statusText: String {
        guard let a = agent else { return "This hub has no agent yet" }
        switch a.status {
        case "working":
            var s = "Working"
            if let n = a.step { s += Int(n) != nil ? " · step \(n)" : " · " + StepLabel.text(.toolStub(n)).lowercased() }
            if let c = a.calls { s += " · \(c) call\(c == 1 ? "" : "s")" }
            return s
        case "idle": return "Ready"
        case "no_key": return "No API key on the Mac"
        case "off": return "Agent is off"
        default: return DriveView.modeText(a.status)
        }
    }

    var statusTone: Tone {
        switch agent?.status {
        case "working": .success
        case "no_key": .warning
        default: .neutral
        }
    }

    /// The agent takes tasks now.
    var canAsk: Bool { agent?.status == "idle" }

    /// Why Ask is disabled, or nil.
    func askBlocker(_ hub: HubClient) -> String? {
        if !hub.isConnected { return "Not connected" }
        if hub.needsPairing { return "Pair with the hub to ask" }
        guard let a = agent else { return "This hub has no agent yet (update the hub)" }
        switch a.status {
        case "idle": return nil
        case "working": return workingElsewhere ? "A task is running in another chat. Open it to add to it" : nil
        case "no_key": return "Put an Anthropic API key in ~/.anthropic_api_key on the Mac (chmod 600)"
        default: return "The agent is off on the hub (start the hub with --agent on)"
        }
    }

    /// Latest short line for the compact bar: last say, else last thinking/tool.
    var latestLine: String? {
        events.last(where: { [.say, .found, .done, .failed, .cancelled].contains($0.kind) && $0.text != nil })?.text
            ?? events.last(where: { $0.text != nil })?.text
    }
}

struct AgentStatusDot: View {
    let tone: Tone
    var body: some View {
        Circle().fill(tone == .neutral ? Tok.textTertiary : tone.fg).frame(width: 8, height: 8)
    }
}

// MARK: - photo

/// A memory frame photo (GET /memory/frame/<id>.jpg), placeholder until it loads.
struct FramePhoto: View {
    @Environment(HubClient.self) private var hub
    let id: FrameID?
    var corner: CGFloat = DS.Radius.sm

    var body: some View {
        FillPhoto(image: hub.agent.photos.image(id), waiting: id != nil, corner: corner)
            .accessibilityLabel("Photo from memory")
    }
}

/// A photo that fills exactly the frame it is given (aspect fill, cropped, clipped to the rounded rect).
/// The base is a Color so the size comes from the caller's frame, never from the image: a bare
/// `Image.aspectRatio(.fill)` in a ZStack grows past its frame and spills over the card's edge.
struct FillPhoto: View {
    let image: UIImage?
    /// Spinner while loading; a photo glyph when there is nothing to load.
    var waiting = true
    var corner: CGFloat = DS.Radius.sm

    var body: some View {
        Tok.bgScrim
            .overlay {
                if let image {
                    Image(uiImage: image).resizable().scaledToFill()
                } else if waiting {
                    ProgressView().tint(Tok.textOnScrim)
                } else {
                    Image(systemName: "photo").font(.system(size: 14)).foregroundStyle(Tok.textOnScrim.opacity(0.6))
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: corner, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: corner, style: .continuous).strokeBorder(Tok.borderHairline, lineWidth: 1))
    }
}

/// Photo + title + Go here. Used for the found target, a place pin, a memory hit, a viewpoint.
struct PhotoGoCard: View {
    @Environment(HubClient.self) private var hub
    let title: String
    var subtitle: String?
    var photo: FrameID?
    var showPhoto = true
    let target: FloorPoint
    var approach: Double = 0
    var tone: Tone = .neutral
    var photoSize: CGFloat = 88
    var extra: (label: String, action: () -> Void)?
    var onClose: (() -> Void)?
    @State private var result: String?

    var body: some View {
        HStack(alignment: .top, spacing: DS.Space.s3) {
            if showPhoto { FramePhoto(id: photo).frame(width: photoSize, height: photoSize * 0.75) }
            VStack(alignment: .leading, spacing: DS.Space.s1) {
                HStack(spacing: DS.Space.s2) {
                    if tone != .neutral { AgentStatusDot(tone: tone) }
                    Text(title).font(TypeScale.heading).foregroundStyle(Tok.textPrimary).lineLimit(1)
                    Spacer(minLength: 0)
                    if let onClose {
                        Button(action: onClose) {
                            Image(systemName: "xmark").font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(Tok.textSecondary)
                                .frame(width: DS.Layout.touchTarget, height: 28)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Close")
                    }
                }
                Text(result ?? subtitleLine)
                    .font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(2)
                HStack(spacing: DS.Space.s2) {
                    Button { result = hub.goHere(target, approach: approach) } label: {
                        Label("Go here", systemImage: "location.north.fill").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(PillButtonStyle(kind: .primary, height: DS.Layout.touchTarget))
                    if let extra {
                        Button(extra.label, action: extra.action)
                            .buttonStyle(PillButtonStyle(kind: .secondary, height: DS.Layout.touchTarget))
                    }
                }
                .padding(.top, DS.Space.s1)
            }
        }
        .padding(DS.Space.s3)
        .glassCard()
        .onChange(of: target) { result = nil }
    }

    private var subtitleLine: String {
        [subtitle, Dist.text(hub.distance(to: target)), hub.goHereBlocker].compactMap { $0 }.joined(separator: " · ")
    }
}

// MARK: - input

/// Text field + send (+ optional memory search). Disabled with the reason underneath when the agent can't take tasks.
struct AskInput: View {
    @Environment(HubClient.self) private var hub
    @Binding var text: String
    var withSearch = false
    var placeholder = "Find the orange ball, go to the front door…"
    private var workingPlaceholder: String { "Add to the task…" }
    @FocusState private var focused: Bool

    var body: some View {
        let blocker = hub.agent.askBlocker(hub)
        HStack(spacing: DS.Space.s2) {
            TextField(hub.agent.working ? workingPlaceholder
                      : (withSearch && hub.agent.chatID != nil ? "Follow up…" : placeholder), text: $text, axis: .horizontal)
                .font(TypeScale.body)
                .foregroundStyle(Tok.textPrimary)
                .submitLabel(.send)
                .focused($focused)
                .onSubmit { send() }
                .padding(.leading, DS.Space.s4)
                .frame(minHeight: DS.Layout.touchTarget)
                .accessibilityLabel("Ask the dog")
            if withSearch {
                Button { hub.agent.search(text); focused = false } label: {
                    Image(systemName: hub.agent.searching ? "hourglass" : "photo.on.rectangle.angled")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(Tok.textPrimary)
                        .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(empty || !hub.isConnected)
                .opacity(empty ? 0.4 : 1)
                .accessibilityLabel("Search the photo memory")
            }
            if hub.agent.working {
                // Stop sits next to Send while the agent works (Send stays: a message mid-task goes to Claude
                // after its next tool call). The red Stop / Kill safety bar is separate.
                Button { hub.cancelAgent() } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Tok.criticalFg)
                        .frame(width: 30, height: 30)
                        .overlay(Circle().strokeBorder(Tok.criticalFg, lineWidth: 1.5))
                        .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Stop the task")
                .accessibilityHint("Ends the agent's task and cancels its goal")
            }
            Button { send() } label: {
                Image(systemName: "arrow.up")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(Tok.textOnInverse)
                    .frame(width: 36, height: 36)
                    .background(Tok.bgInverse, in: Circle())
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(empty || blocker != nil)
            .opacity(empty || blocker != nil ? 0.35 : 1)
            .accessibilityLabel(hub.agent.working ? "Send to the agent while it works" : "Send to the agent")
        }
        .padding(.trailing, DS.Space.s1)
        .glassPanel(Capsule())
    }

    private var empty: Bool { text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    private func send() {
        guard !empty, hub.agent.askBlocker(hub) == nil else { return }
        hub.agent.ask(text)
        text = ""
        focused = false
    }
}

// MARK: - tag this spot

/// "Tag this spot": a pill that opens an inline name field (no sheet). Tags the dog's current pose.
struct TagSpotControl: View {
    @Environment(HubClient.self) private var hub
    /// Drive (dark glass over video).
    var onMedia = false
    /// The parent's open flag (the Map gives the open field its own row); nil = local.
    var openBinding: Binding<Bool>?
    @State private var localOpen = false
    @State private var name = ""
    @FocusState private var focused: Bool

    var body: some View {
        Group {
            if open {
                HStack(spacing: DS.Space.s1) {
                    TextField("Name this spot", text: $name)
                        .font(TypeScale.body)
                        .foregroundStyle(Tok.textPrimary)
                        .submitLabel(.done)
                        .focused($focused)
                        .onSubmit { save() }
                        .padding(.leading, DS.Space.s3)
                        .frame(minWidth: 120, maxWidth: .infinity, minHeight: 40)
                    Button("Save") { save() }
                        .buttonStyle(PillButtonStyle(kind: .primary, height: 36))
                        .disabled(trimmed.isEmpty || blocker != nil)
                    Button { close() } label: {
                        Image(systemName: "xmark").font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(Tok.textSecondary)
                            .frame(width: 36, height: 40).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Cancel tagging")
                }
                .padding(.trailing, DS.Space.s1)
                .frame(height: DS.Layout.touchTarget)
                .glassPanel(Capsule())
                .onAppear { focused = true }
            } else {
                Button { open = true } label: {
                    Label("Tag this spot", systemImage: "mappin.and.ellipse")
                        .font(TypeScale.label)
                        .foregroundStyle(Tok.textPrimary)
                        .lineLimit(1)
                        .fixedSize()
                        .padding(.horizontal, DS.Space.s3)
                        .frame(height: 32)
                        .glassPanel(Capsule(), interactive: true)
                        .frame(minHeight: DS.Layout.touchTarget)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(blocker != nil)
                .opacity(blocker != nil ? 0.5 : 1)
                .accessibilityHint(blocker ?? "Saves the dog's current position under a name")
            }
        }
    }

    private var trimmed: String { name.trimmingCharacters(in: .whitespacesAndNewlines) }

    private var open: Bool {
        get { openBinding?.wrappedValue ?? localOpen }
        nonmutating set { if let b = openBinding { b.wrappedValue = newValue } else { localOpen = newValue } }
    }

    private var blocker: String? {
        if !hub.isConnected { return "Not connected" }
        if hub.needsPairing { return "Pair with the hub first" }
        return nil
    }

    private func save() {
        guard !trimmed.isEmpty, blocker == nil else { return }
        hub.agent.tag(trimmed)
        hub.showToast("Tagged \(trimmed)")
        close()
    }

    private func close() { name = ""; open = false; focused = false }
}
