import SwiftUI

/// Stop (tap, big) and Kill (hold 1 s). On every screen; both work from any client
/// (the hub takes stop and estop from anyone). Contract: "Stop vs kill, and fall auto-kill".
struct SafetyBar: View {
    @Environment(HubClient.self) private var hub
    var height: CGFloat = 52

    var body: some View {
        HStack(spacing: DS.Space.s2) {
            Button { hub.stop() } label: {
                Text(hub.state.stop ? "Stopped" : "Stop")
                    .font(TypeScale.heading)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PillButtonStyle(kind: .critical, height: height))
            .accessibilityLabel("Stop")
            .accessibilityHint("Stops walking. The dog stays standing. Latched until cleared.")
            // Fixed width: Stop is the big target, Kill stays readable.
            KillButton(height: height)
                .frame(width: height * 2.5)
        }
    }
}

/// Kill: press and hold 1.0 s, a ring fills while held, early release sends nothing.
/// The timing lives in HubClient (beginKillHold / endKillHold) so the self-test drives the same path.
struct KillButton: View {
    @Environment(HubClient.self) private var hub
    var height: CGFloat
    /// True while a finger is down; resets on lift and on a cancelled gesture.
    @GestureState private var pressing = false

    var body: some View {
        let killed = hub.state.estop
        HStack(spacing: DS.Space.s2) {
            TimelineView(.animation(paused: hub.killHoldStart == nil)) { ctx in
                let p = hub.killHoldStart.map { min(1, ctx.date.timeIntervalSince($0) / HubClient.killHoldSeconds) } ?? 0
                ZStack {
                    Circle().strokeBorder(Tok.criticalBorder, lineWidth: 3)
                    Circle().trim(from: 0, to: p)
                        .stroke(Tok.criticalFg, style: StrokeStyle(lineWidth: 3, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .padding(1.5)
                }
                .frame(width: 22, height: 22)
            }
            Text(killed ? "Killed" : (pressing ? "Hold…" : "Hold to kill"))
                .font(TypeScale.label)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .padding(.horizontal, DS.Space.s3)
        .frame(maxWidth: .infinity, minHeight: height)
        .foregroundStyle(Tok.criticalFg)
        .background(Tok.criticalBg, in: Capsule())
        .overlay(Capsule().strokeBorder(pressing ? Tok.criticalFg : Tok.criticalBorder, lineWidth: pressing ? 2 : 1))
        .contentShape(Capsule())
        .gesture(DragGesture(minimumDistance: 0).updating($pressing) { _, down, _ in down = true })
        // One hold per touch: after the kill fires, finger movement must not start a second hold.
        .onChange(of: pressing) { _, down in if down { hub.beginKillHold() } else { hub.endKillHold() } }
        .onDisappear { hub.endKillHold() }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(killed ? "Killed" : "Kill")
        .accessibilityHint("Press and hold one second. Motors go limp and the dog drops. A tap does nothing.")
        .accessibilityAddTraits(.isButton)
    }
}

/// Latched safety states (fall, kill, stop) and the notes under them (recovering, stance warning).
/// Only what needs a decision shows; nothing when all is clear.
struct LatchBanners: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    /// Landscape: the fall banner is two lines so Stop / Kill never leave the screen.
    var compact = false

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { ctx in
            VStack(spacing: DS.Space.s2) {
                if hub.state.fallen {
                    if compact { fallCompact } else { fallFull }
                } else if hub.state.estop {
                    latch(tone: .critical, title: "Killed, motors off",
                          detail: hub.isController ? "Clear it when the dog is safe." : "Only the controller can clear it.")
                } else if hub.state.stop {
                    latch(tone: .warning, title: "Stopped, standing",
                          detail: hub.isController ? "Moves are blocked until you clear it." : "Only the controller can clear it.")
                }
                if !hub.state.fallen && hub.isRecovering(at: ctx.date) {
                    note(tone: .critical, icon: "hand.raised.fill", text: "Recovering. Before handling: hold Kill", dismiss: nil)
                }
                if let w = hub.stanceWarning {
                    note(tone: .warning, icon: "exclamationmark.triangle", text: w) { hub.stanceWarningDismissed = true }
                }
            }
        }
    }

    // MARK: kill / stop

    private func latch(tone: Tone, title: String, detail: String) -> some View {
        HStack(spacing: DS.Space.s3) {
            Circle().fill(tone.fg).frame(width: 8, height: 8).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 0) {
                Text(title).font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                Text(detail).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
            }
            .lineLimit(1)
            Spacer(minLength: 0)
            if hub.isController {
                Button("Clear") { hub.clearEstop() }.buttonStyle(PillButtonStyle(kind: .secondary, height: 36))
            }
        }
        .padding(.leading, DS.Space.s4)
        .padding(.trailing, DS.Space.s1 + 2)
        .frame(minHeight: 48)
        .modifier(BannerSurface(critical: tone == .critical))
        .accessibilityElement(children: .contain)
    }

    // MARK: fall

    @ViewBuilder private var fallAction: some View {
        if hub.needsPairing {
            Button("Pair") { ui.showPairing = true }.buttonStyle(PillButtonStyle(kind: .primary, height: 36))
        } else if !hub.isController {
            Button("Take control") { hub.takeControl() }.buttonStyle(PillButtonStyle(kind: .primary, height: 36))
        } else if hub.state.estop {
            Button("Clear kill") { hub.clearEstop() }.buttonStyle(PillButtonStyle(kind: .secondary, height: 36))
        } else {
            Button("Recover") { hub.recover() }.buttonStyle(PillButtonStyle(kind: .primary, height: 36))
        }
    }

    private var fallCompact: some View {
        HStack(spacing: DS.Space.s3) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Tok.criticalFg).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text("Fell, motors off. Lay it on its belly, legs folded, then tap Recover.")
                    .font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                    .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                Text("Before handling: hold Kill" + (hub.state.fall?.reason.map { " · \(Self.fallDetail(hub.state.fall, reason: $0))" } ?? ""))
                    .font(TypeScale.caption).foregroundStyle(Tok.criticalFg)
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
            fallAction
        }
        .padding(.leading, DS.Space.s3)
        .padding(.trailing, DS.Space.s1 + 2)
        .padding(.vertical, DS.Space.s1)
        .modifier(BannerSurface(critical: true))
        .accessibilityElement(children: .contain)
    }

    private var fallFull: some View {
        VStack(alignment: .leading, spacing: DS.Space.s2) {
            HStack(alignment: .top, spacing: DS.Space.s3) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Tok.criticalFg).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Fell, motors off.").font(TypeScale.heading).foregroundStyle(Tok.textPrimary)
                    Text("Lay it on its belly, legs folded, then tap Recover.")
                        .font(TypeScale.body).foregroundStyle(Tok.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let r = hub.state.fall?.reason, !r.isEmpty {
                        Text(Self.fallDetail(hub.state.fall, reason: r))
                            .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    }
                }
            }
            HStack(spacing: DS.Space.s2) {
                Text("Before handling: hold Kill").font(TypeScale.label).foregroundStyle(Tok.criticalFg)
                Spacer(minLength: 0)
                fallAction
            }
        }
        .padding(DS.Space.s3)
        .frame(maxWidth: .infinity, alignment: .leading)
        .modifier(BannerSurface(critical: true))
        .accessibilityElement(children: .contain)
    }

    static func fallDetail(_ f: RobotState.Fall?, reason: String) -> String {
        var parts = [reason]
        if let r = f?.roll_deg { parts.append("roll \(Int(r.rounded()))°") }
        if let p = f?.pitch_deg { parts.append("pitch \(Int(p.rounded()))°") }
        return parts.joined(separator: " · ")
    }

    // MARK: notes

    private func note(tone: Tone, icon: String, text: String, dismiss: (() -> Void)?) -> some View {
        HStack(spacing: DS.Space.s2) {
            Image(systemName: icon).foregroundStyle(tone.fg).accessibilityHidden(true)
            Text(text).font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                .lineLimit(2).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            if let dismiss {
                Button(action: dismiss) {
                    Image(systemName: "xmark").font(TypeScale.label)
                        .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                }
                .buttonStyle(.plain)
                .foregroundStyle(Tok.textSecondary)
                .accessibilityLabel("Dismiss")
            }
        }
        .padding(.leading, DS.Space.s3)
        .padding(.trailing, dismiss == nil ? DS.Space.s3 : 0)
        .frame(minHeight: 40)
        .background(tone == .critical ? Tok.criticalBg : Tok.warningBg,
                    in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous)
            .strokeBorder(tone == .critical ? Tok.criticalBorder : Tok.warningBorder, lineWidth: 1))
    }
}

/// Glass, except the critical states (kill, fall), which stay a solid critical card so they read over any video.
struct BannerSurface: ViewModifier {
    var critical: Bool
    func body(content: Content) -> some View {
        if critical {
            content
                .background(Tok.criticalBg, in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous)
                    .strokeBorder(Tok.criticalBorder, lineWidth: 1))
        } else {
            content.glassCard()
        }
    }
}

/// DimOS planner line: connected or not, status (+ dry run / Drive), reason, Cancel goal while a goal is active.
/// With a hub that runs DimOS itself (contract "DimOS lifecycle"): starting / blocked / off states and one-tap Start.
struct DimosLine: View {
    @Environment(HubClient.self) private var hub
    /// Show "DimOS not connected" instead of hiding when no planner is connected.
    var showOffline = false
    /// Drive: only while a goal is in play (planning, driving, blocked, just arrived or failed); idle lives in the status card.
    var activeOnly = false
    /// Show the Plan only / Drive switch (3D map, Navigate).
    var modeSwitch = false
    @State private var confirmDrive = false

    var body: some View {
        if (hub.dimosOn || showOffline) && (!activeOnly || hub.goalActive || ["arrived", "failed"].contains(hub.dimosStatusWord)) {
            let word = hub.dimosStatusWord
            let tone = hub.dimosOn ? Self.tone(word) : (hub.dimosNeedsStart ? .critical : .neutral)
            let reason = hub.dimosStatus.reason.flatMap { ["blocked", "failed", "idle"].contains(word) && !$0.isEmpty ? $0 : nil }
            VStack(alignment: .leading, spacing: DS.Space.s2) {
                HStack(spacing: DS.Space.s3) {
                    Circle().fill(tone.fg).frame(width: 8, height: 8).accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(title(word)).font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                        if let d = detail {
                            Text(d).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(2)
                        } else if hub.dimosOn && (hub.dimosDryRun || reason != nil || hub.dimosMode == "drive") {
                            HStack(spacing: DS.Space.s2) {
                                if hub.dimosDryRun { DryRunTag() } else if hub.dimosMode == "drive" { DriveTag() }
                                if let reason { Text(reason).font(TypeScale.caption).foregroundStyle(Tok.textSecondary) }
                            }
                        }
                    }
                    .lineLimit(1)
                    if !activeOnly { Spacer(minLength: 0) }
                    if hub.goalActive {
                        Button("Cancel goal") { hub.cancelGoal() }
                            .buttonStyle(PillButtonStyle(kind: .criticalQuiet, height: 36))
                    } else if hub.dimosNeedsStart {
                        Button("Start DimOS") { hub.setDimosMode("dry") }
                            .buttonStyle(PillButtonStyle(kind: .primary, height: 36))
                            .disabled(hub.needsPairing)
                    }
                }
                if modeSwitch, hub.hubRunsDimos, !hub.dimosNeedsStart {
                    DimosModeSwitch(confirmDrive: $confirmDrive)
                }
                if let r = hub.dimosModeResult, !r.ok, Date().timeIntervalSince(r.at) < 8, let why = r.reason {
                    Text("DimOS: \(why)").font(TypeScale.caption).foregroundStyle(Tok.criticalFg)
                }
            }
            .padding(.leading, DS.Space.s4)
            .padding(.trailing, DS.Space.s1 + 2)
            .padding(.vertical, modeSwitch ? DS.Space.s2 : 0)
            .frame(minHeight: 48)
            .glassCard()
            .accessibilityElement(children: .contain)
            .sheet(isPresented: $confirmDrive) { DimosDriveSheet().presentationDetents([.medium]) }
            .task {
                // GO2SPACETEST=drive: open the Drive confirm sheet, then confirm it (Simulator tests)
                guard modeSwitch, ProcessInfo.processInfo.environment["GO2SPACETEST"] == "drive" else { return }
                try? await Task.sleep(for: .seconds(3))
                confirmDrive = true
                try? await Task.sleep(for: .seconds(12))
                await hub.setDimosDrive()
            }
        }
    }

    private func title(_ word: String) -> String {
        if hub.dimosOn { return "DimOS · \(DriveView.dimosText(word))" }
        guard let p = hub.state.dimosProc, hub.isConnected else { return "DimOS not connected" }
        if p.mode == "off" { return "DimOS is off" }
        switch p.state {
        case "starting", "running": return "DimOS starting"
        case "restarting": return "DimOS restarting"
        case "blocked": return "DimOS blocked"
        case "failed": return "DimOS failed"
        default: return "DimOS not connected"
        }
    }

    /// One line under the title when DimOS is not connected.
    private var detail: String? {
        guard !hub.dimosOn else { return nil }
        guard let p = hub.state.dimosProc, hub.isConnected else {
            return hub.isConnected ? "Start go2dimos on the Mac to plan routes." : nil
        }
        if p.mode == "off" { return hub.needsPairing ? "Pair this phone to start it." : "Start it to plan routes." }
        switch p.state {
        case "starting", "running": return "The hub is starting it, about 10 s."
        case "restarting", "blocked", "failed": return p.lastError ?? "See go2hub/captures/dimos.log on the Mac."
        default: return nil
        }
    }

    static func tone(_ word: String) -> Tone {
        switch word {
        case "driving", "arrived": .success
        case "planning", "blocked": .warning
        case "failed": .critical
        default: .neutral
        }
    }
}

/// "Drive" tag: DimOS moves the dog by itself.
struct DriveTag: View {
    var body: some View {
        Text("Drives the dog")
            .font(TypeScale.caption.weight(.medium))
            .foregroundStyle(Tok.criticalFg)
            .padding(.horizontal, DS.Space.s1 + 2)
            .background(Tok.criticalBg, in: Capsule())
            .overlay(Capsule().strokeBorder(Tok.criticalBorder, lineWidth: 1))
            .accessibilityLabel("Drive: DimOS moves the dog")
    }
}

/// Plan only | Drive. Plan only switches at once; Drive opens the confirm sheet.
struct DimosModeSwitch: View {
    @Environment(HubClient.self) private var hub
    @Binding var confirmDrive: Bool

    var body: some View {
        let drive = hub.dimosMode == "drive"
        HStack(spacing: DS.Space.s1) {
            seg("Plan only", on: !drive) { if drive { hub.setDimosMode("dry") } }
            seg("Drive", on: drive) { if !drive { confirmDrive = true } }
        }
        .padding(3)
        .background(Tok.bgRaised.opacity(0.6), in: Capsule())
        .disabled(hub.needsPairing)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("DimOS mode")
    }

    private func seg(_ t: String, on: Bool, _ act: @escaping () -> Void) -> some View {
        Button(action: act) {
            Text(t).font(TypeScale.label)
                .foregroundStyle(on ? Tok.textOnInverse : Tok.textPrimary)
                .frame(maxWidth: .infinity, minHeight: 36)
                .background(on ? Tok.bgInverse : .clear, in: Capsule())
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}

/// Confirm before DimOS may drive the dog. Instant (the hub's gate, no restart); DimOS gets control only with a goal.
struct DimosDriveSheet: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss
    @State private var sent = false

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s4) {
            Image(systemName: "figure.walk.motion").font(.system(size: 28)).foregroundStyle(Tok.criticalFg)
            Text("Let DimOS drive?").font(TypeScale.title).foregroundStyle(Tok.textPrimary)
            Text("The dog will walk by itself. Keep Stop ready.")
                .font(TypeScale.body).foregroundStyle(Tok.textPrimary)
            Text(note).font(TypeScale.caption).foregroundStyle(blocker == nil ? Tok.textSecondary : Tok.criticalFg)
            Spacer(minLength: 0)
            HStack(spacing: DS.Space.s3) {
                Button("Cancel") { dismiss() }.buttonStyle(PillButtonStyle(kind: .secondary, height: 52))
                Button {
                    sent = true
                    Task { await hub.setDimosDrive() }
                } label: {
                    Text(sent ? "Switching" : "Let DimOS drive").frame(maxWidth: .infinity)
                }
                .buttonStyle(PillButtonStyle(kind: .critical, height: 52))
                .disabled(blocker != nil || sent)
            }
        }
        .padding(DS.Space.s5)
        .frame(maxWidth: .infinity, alignment: .leading)
        .onChange(of: hub.dimosMode) { _, m in if m == "drive" { dismiss() } }
        .onChange(of: hub.dimosModeResult?.at) { _, _ in if hub.dimosModeResult?.ok == false { sent = false } }
    }

    private var blocker: String? {
        if hub.needsPairing { return "Pair this phone with the hub first." }
        if hub.state.dimosProc?.canDrive == false { return "The hub runs without --allow-motion: DimOS can only plan." }
        if hub.state.estop || hub.state.fallen { return "Clear the kill or fall first." }
        return nil
    }

    private var note: String {
        if let b = blocker { return b }
        if let r = hub.dimosModeResult, !r.ok { return r.reason ?? "Refused" }
        return "Switches at once. DimOS drives only after Go here, then control goes back to nobody. Touch a stick to take over any time."
    }
}

struct DryRunTag: View {
    var body: some View {
        Text("Dry run")
            .font(TypeScale.caption.weight(.medium))
            .foregroundStyle(Tok.warningFg)
            .padding(.horizontal, DS.Space.s1 + 2)
            .background(Tok.warningBg, in: Capsule())
            .overlay(Capsule().strokeBorder(Tok.warningBorder, lineWidth: 1))
            .accessibilityLabel("Dry run: plans only, no moves")
    }
}

/// Drive: a compact chip while a goal is active (planning / driving / blocked), with Cancel. Idle lives in the cluster.
struct DimosChip: View {
    @Environment(HubClient.self) private var hub

    var body: some View {
        if hub.dimosOn && hub.goalActive {
            let word = hub.dimosStatusWord
            HStack(spacing: DS.Space.s2) {
                Circle().fill(DimosLine.tone(word).fg).frame(width: 7, height: 7).accessibilityHidden(true)
                Text(DriveView.dimosText(word)).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1).fixedSize()
                if hub.dimosDryRun { DryRunTag() }
                Button { hub.cancelGoal() } label: {
                    Text("Cancel").font(TypeScale.label).foregroundStyle(Tok.criticalFg)
                        .padding(.horizontal, DS.Space.s3)
                        .frame(height: 28)
                        .background(Tok.criticalBg, in: Capsule())
                        .frame(minHeight: DS.Layout.touchTarget)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Cancel goal")
            }
            .padding(.leading, DS.Space.s3)
            .padding(.trailing, DS.Space.s1)
            .frame(height: 36)
            .glassPanel(Capsule())
            .accessibilityElement(children: .contain)
            .accessibilityLabel("DimOS \(DriveView.dimosText(word))")
        }
    }
}
