import SwiftUI

/// Sport commands (contract: "Actions catalog"). Small pills: Stand, Lie down and Sit pinned, a More pill that
/// opens a centered glass card with every other command by category. Caution pills carry a warning mark;
/// danger pills need a 1 s hold and the clear-area sheet before the hub gets `confirm: true`.
enum CommandMetrics {
    static let pillHeight: CGFloat = 34
    static let holdSeconds = 1.0
}

/// One command as a small glass pill. `now` drives the result marks (spinner, check, cross) and the hold ring.
struct CommandPill: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    let item: ActionItem
    let now: Date
    var stretch = false
    /// Icon only (narrow screens); the name stays in the accessibility label.
    var iconOnly = false
    @State private var holdStart: Date?

    var body: some View {
        let result = hub.actions.results[item.name]
        let unsupported = item.supported == false || (hub.actions.legacyHub && item.name == "sit_down")
        let enabled = hub.canSend(item.name) && !unsupported
        let on = item.toggle && (item.state ?? false)
        let holdP = holdStart.map { min(1, now.timeIntervalSince($0) / CommandMetrics.holdSeconds) } ?? 0
        let holdable = item.isDanger && !(item.toggle && on)
        let tint: Color? = on ? Tok.successFg.opacity(0.3) : (item.isDanger ? Tok.criticalFg.opacity(0.14) : nil)

        let label = HStack(spacing: DS.Space.s1 + 2) {
            ZStack {
                icon(result: result, unsupported: unsupported)
                if holdable {
                    Circle().trim(from: 0, to: holdP)
                        .stroke(Tok.criticalFg, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .frame(width: 20, height: 20)
                }
            }
            .font(.system(size: 13, weight: .medium))
            .frame(width: 20, height: 20)
            if !iconOnly {
                Text(item.label)
                    .font(TypeScale.label)
                    .foregroundStyle(unsupported ? Tok.textSecondary : Tok.textPrimary)
                    .lineLimit(1)
                    .fixedSize()
            }
            if item.isCaution && !iconOnly {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 10))
                    .foregroundStyle(Tok.warningFg)
                    .accessibilityHidden(true)
            }
            if item.toggle && !iconOnly {
                Text(on ? "On" : "Off")
                    .font(TypeScale.caption)
                    .foregroundStyle(on ? Tok.successFg : Tok.textSecondary)
                    .fixedSize()
            }
        }
        .padding(.leading, iconOnly ? DS.Space.s3 : DS.Space.s2)
        .padding(.trailing, DS.Space.s3)
        .frame(maxWidth: stretch ? .infinity : nil)
        .frame(height: CommandMetrics.pillHeight)
        .glassPanel(Capsule(), tint: tint, interactive: enabled)
        .overlay {
            if item.isDanger {
                Capsule().strokeBorder(Tok.criticalFg.opacity(holdStart != nil ? 0.9 : 0.45), lineWidth: holdStart != nil ? 2 : 1)
            }
        }
        .opacity(enabled ? 1 : (unsupported ? 0.4 : 0.5))
        // 44 pt touch target around the 34 pt pill.
        .padding(.vertical, (DS.Layout.touchTarget - CommandMetrics.pillHeight) / 2)
        .contentShape(Rectangle())

        return Group {
            if holdable {
                label
                    .onTapGesture { if enabled { ui.showHint("Hold \(item.label) for 1 second") } }
                    .onLongPressGesture(minimumDuration: CommandMetrics.holdSeconds, maximumDistance: 16) {
                        holdStart = nil
                        guard enabled else { return }
                        UINotificationFeedbackGenerator().notificationOccurred(.warning)
                        ui.confirmItem = item
                    } onPressingChanged: { pressing in
                        guard enabled else { return }
                        holdStart = pressing ? Date() : nil
                        if pressing { UIImpactFeedbackGenerator(style: .light).impactOccurred() }
                    }
            } else {
                Button { CommandPill.tap(item, hub: hub, ui: ui) } label: { label }
                    .buttonStyle(.plain)
                    .disabled(!enabled)
            }
        }
        .contextMenu {
            if unsupported && hub.canAct && !hub.actions.legacyHub {
                Button("Try anyway") { CommandPill.tap(item, hub: hub, ui: ui) }
            }
            if let n = item.note, !n.isEmpty { Text(n) }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(accessibilityText(on: on, unsupported: unsupported, result: result))
        .accessibilityAddTraits(.isButton)
        .accessibilityAction(named: item.isDanger ? "Confirm" : "Send") {
            if enabled { item.isDanger ? (ui.confirmItem = item) : CommandPill.tap(item, hub: hub, ui: ui) }
        }
    }

    @ViewBuilder private func icon(result: ActionResult?, unsupported: Bool) -> some View {
        let age = result.map { now.timeIntervalSince($0.at) } ?? .infinity
        if let r = result, r.isRunning, age < 20 {
            ProgressView().controlSize(.mini).tint(Tok.textPrimary)
        } else if let r = result, r.status == "done" || r.status == "sent", age < 2.5 {
            Image(systemName: "checkmark.circle.fill").foregroundStyle(Tok.successFg)
        } else if let r = result, r.isFailure, age < 4 {
            Image(systemName: "xmark.circle.fill").foregroundStyle(r.status == "rejected" ? Tok.criticalFg : Tok.warningFg)
        } else if unsupported {
            Image(systemName: "nosign").foregroundStyle(Tok.textSecondary)
        } else {
            Image(systemName: item.icon).foregroundStyle(item.isDanger ? Tok.criticalFg : Tok.textPrimary)
        }
    }

    static func tap(_ item: ActionItem, hub: HubClient, ui: AppUI) {
        guard hub.canSend(item.name) else { return }
        if item.toggle {
            let on = !(item.state ?? false)
            if item.isDanger && on { ui.confirmItem = item; return }
            hub.sendAction(item.name, params: ["on": on])
        } else if item.needsSheet {
            ui.paramItem = item
        } else if item.isDanger {
            ui.confirmItem = item
        } else {
            hub.sendAction(item.name)
        }
    }

    private func accessibilityText(on: Bool, unsupported: Bool, result: ActionResult?) -> String {
        var parts = [item.label]
        if item.toggle { parts.append(on ? "on" : "off") }
        if item.isDanger { parts.append("dangerous. Press and hold one second, then confirm") }
        if item.isCaution { parts.append("caution") }
        if unsupported { parts.append("not supported on this dog") }
        if let r = result, r.isRunning { parts.append("running") }
        return parts.joined(separator: ", ")
    }
}

/// Stand, Lie down, Sit and a More pill that opens the command card.
struct PinnedCommandBar: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    var stretch = false
    var showMore = true
    enum Labels { case all, noMoreLabel, none }
    var labels: Labels = .all

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
            GlassGroup {
                HStack(spacing: DS.Space.s2) {
                    ForEach(hub.actions.pinnedItems) {
                        CommandPill(item: $0, now: ctx.date, stretch: stretch, iconOnly: labels == .none)
                    }
                    if showMore { more }
                }
                .fixedSize(horizontal: !stretch, vertical: false)
            }
        }
    }

    private var more: some View {
        Button {
            withAnimation(.easeOut(duration: DS.Motion.base)) { ui.commandCard = true }
        } label: {
            HStack(spacing: DS.Space.s1 + 2) {
                Image(systemName: "square.grid.2x2").font(.system(size: 13, weight: .medium))
                if labels == .all { Text("More").font(TypeScale.label).fixedSize() }
            }
            .foregroundStyle(Tok.textPrimary)
            .padding(.horizontal, DS.Space.s3)
            .frame(height: CommandMetrics.pillHeight)
            .glassPanel(Capsule(), interactive: true)
            .padding(.vertical, (DS.Layout.touchTarget - CommandMetrics.pillHeight) / 2)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("More commands")
    }
}

/// Every non-pinned command, one wrapped row of pills per category.
struct CommandGrid: View {
    @Environment(HubClient.self) private var hub
    let now: Date
    /// Put Stand / Lie down / Sit at the head of Basics (the More card; the Actions page pins them above).
    var includePinned = false

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s3) {
            if hub.actions.groups.isEmpty {
                Text(hub.actions.legacyHub ? "This hub has no command catalog. Update go2hub."
                     : (hub.isConnected ? "Loading commands" : "Not connected"))
                    .font(TypeScale.body)
                    .foregroundStyle(Tok.textSecondary)
            }
            ForEach(groups, id: \.category) { g in
                VStack(alignment: .leading, spacing: 0) {
                    Text(ActionStore.categoryLabels[g.category] ?? g.category)
                        .font(TypeScale.caption)
                        .foregroundStyle(Tok.textSecondary)
                    FlowLayout(spacing: DS.Space.s2, lineSpacing: 0) {
                        ForEach(g.items) { CommandPill(item: $0, now: now) }
                    }
                }
                .id(g.category)
            }
        }
    }
}

extension CommandGrid {
    var groups: [(category: String, items: [ActionItem])] {
        var gs = hub.actions.groups
        guard includePinned, !hub.actions.pinnedItems.isEmpty else { return gs }
        if let i = gs.firstIndex(where: { $0.category == "basic" }) {
            gs[i].items = hub.actions.pinnedItems + gs[i].items
        } else {
            gs.insert(("basic", hub.actions.pinnedItems), at: 0)
        }
        return gs
    }
}

/// The More card: centered glass over a dim backdrop, scrollable, closes on the backdrop or the close button.
struct CommandCardOverlay: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        GeometryReader { geo in
            let landscape = geo.size.width > geo.size.height
            ZStack {
                Tok.bgScrim.opacity(0.35)
                    .ignoresSafeArea()
                    .onTapGesture { close() }
                    .accessibilityLabel("Close commands")
                    .accessibilityAddTraits(.isButton)
                VStack(spacing: DS.Space.s2) {
                TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
                    VStack(alignment: .leading, spacing: DS.Space.s2) {
                        HStack(spacing: DS.Space.s2) {
                            Text("Commands").font(TypeScale.heading).foregroundStyle(Tok.textPrimary)
                            Spacer(minLength: 0)
                            CommandResultLine(now: ctx.date)
                            Button { close() } label: {
                                Image(systemName: "xmark")
                                    .font(TypeScale.label)
                                    .foregroundStyle(Tok.textPrimary)
                                    .frame(width: 32, height: 32)
                                    .glassPanel(Circle(), interactive: true)
                                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Close")
                        }
                        if !hub.canAct && hub.isConnected {
                            Text(blockedReason).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                        }
                        ScrollView {
                            CommandGrid(now: ctx.date, includePinned: true)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.bottom, DS.Space.s2)
                        }
                        .scrollIndicators(.visible)
                    }
                    .padding(.leading, DS.Space.s4)
                    .padding(.trailing, DS.Space.s2)
                    .padding(.top, DS.Space.s2)
                    .frame(maxWidth: landscape ? 620 : 520)
                    .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg + 4, style: .continuous))
                    .shadow(color: Tok.bgScrim.opacity(0.3), radius: 30, y: 10)
                    .padding(.horizontal, DS.Space.s4)
                    .frame(maxHeight: .infinity)
                }
                // Stop / Hold to kill stay reachable over the dim, where the screen has them.
                if landscape {
                    SafetyBar(height: 48).frame(maxWidth: 330).padding(.bottom, DS.Space.s1)
                } else {
                    SafetyBar().padding(.horizontal, DS.Space.s4).padding(.bottom, DS.Space.s2)
                }
                }
                .padding(.top, landscape ? DS.Space.s2 : DS.Space.s8)
            }
        }
        .environment(\.colorScheme, ui.screen == .drive ? .dark : scheme)
        .transition(.opacity.combined(with: .scale(scale: 0.97)))
    }

    private var blockedReason: String {
        if hub.state.fallen { return "Fell: only Recover works until it's up." }
        if hub.state.estop { return "Killed: clear it first." }
        if hub.state.stop { return "Stopped: only Stand, Lie down and Sit work until you clear it." }
        if !hub.isController { return "Take control to send commands." }
        return "The hub lost the dog."
    }

    private func close() { withAnimation(.easeOut(duration: DS.Motion.fast)) { ui.commandCard = false } }
}

/// Transient result line ("Dance 2: refused by the dog (3205)") and hints.
struct CommandResultLine: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    let now: Date

    var body: some View {
        if let t = text {
            HStack(spacing: DS.Space.s2) {
                Circle().fill(t.tone.fg).frame(width: 6, height: 6).accessibilityHidden(true)
                Text(t.text).font(TypeScale.caption).foregroundStyle(Tok.textPrimary).lineLimit(1)
            }
            .padding(.horizontal, DS.Space.s3)
            .frame(height: 26)
            .glassPanel(Capsule())
            .transition(.opacity)
            .allowsHitTesting(false)
        }
    }

    private var text: (text: String, tone: Tone)? {
        if let h = ui.hint, now.timeIntervalSince(h.at) < 2.5 { return (h.text, .neutral) }
        guard let r = hub.actions.lastResult else { return nil }
        let age = now.timeIntervalSince(r.at)
        let label = hub.actions.item(r.name)?.label ?? r.name
        if r.isRunning, age < 20 { return ("\(label): running", .neutral) }
        if r.isFailure, age < 6 {
            let code = r.code.map { " (\($0))" } ?? ""
            return ("\(label): \(r.reason ?? r.status)\(code)", r.status == "rejected" ? .critical : .warning)
        }
        if r.status == "done" || r.status == "sent", age < 3 { return ("\(label): done", .success) }
        return nil
    }
}

/// Left-to-right wrapping layout for pills.
struct FlowLayout: Layout {
    var spacing: CGFloat = 8
    var lineSpacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(width: proposal.width ?? .infinity, subviews: subviews)
        let h = rows.last.map { $0.y + $0.height } ?? 0
        let w = rows.map(\.width).max() ?? 0
        return CGSize(width: proposal.width ?? w, height: h)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for row in arrange(width: bounds.width, subviews: subviews) {
            var x = bounds.minX
            for i in row.items {
                let s = subviews[i].sizeThatFits(.unspecified)
                subviews[i].place(at: CGPoint(x: x, y: bounds.minY + row.y), proposal: ProposedViewSize(s))
                x += s.width + spacing
            }
        }
    }

    private struct Row { var items: [Int] = []; var y: CGFloat = 0; var width: CGFloat = 0; var height: CGFloat = 0 }

    private func arrange(width: CGFloat, subviews: Subviews) -> [Row] {
        var rows: [Row] = []
        var cur = Row()
        for (i, v) in subviews.enumerated() {
            let s = v.sizeThatFits(.unspecified)
            let add = cur.items.isEmpty ? s.width : cur.width + spacing + s.width
            if !cur.items.isEmpty && add > width {
                rows.append(cur)
                cur = Row(y: cur.y + cur.height + lineSpacing)
                cur.items = [i]; cur.width = s.width; cur.height = s.height
            } else {
                cur.items.append(i); cur.width = add; cur.height = max(cur.height, s.height)
            }
        }
        if !cur.items.isEmpty { rows.append(cur) }
        return rows
    }
}
