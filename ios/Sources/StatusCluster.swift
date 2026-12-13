import SwiftUI

/// Everything about "can I drive right now" in one compact glass capsule, top-left on every screen:
/// hub-to-dog link, who controls, battery, dog Wi-Fi, avoidance. Tap for the details card.
struct StatusCluster: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    /// Drive: also the dog's mode as a word and a DimOS mark (tinted by its state; idle = neutral).
    var extended = false

    var body: some View {
        let s = StatusModel(hub)
        Button {
            withAnimation(.easeOut(duration: DS.Motion.fast)) { ui.statusExpanded.toggle() }
        } label: {
            HStack(spacing: DS.Space.s2 + 2) {
                Circle().fill(s.linkTone.fg).frame(width: 8, height: 8)
                Image(systemName: s.controllerIcon)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(s.controllerTone == .neutral ? Tok.textSecondary : s.controllerTone.fg)
                HStack(spacing: 3) {
                    Image(systemName: DriveView.batterySymbol(hub.state.battery_pct))
                        .font(.system(size: 13))
                        .foregroundStyle(s.batteryTone == .neutral ? Tok.textSecondary : s.batteryTone.fg)
                    Text(hub.state.battery_pct.map { "\(Int($0.rounded()))" } ?? "–")
                        .font(TypeScale.numeral)
                        .foregroundStyle(s.batteryTone == .neutral ? Tok.textPrimary : s.batteryTone.fg)
                }
                SignalBars(bars: s.link?.bars ?? 0, tone: s.link?.tone ?? .neutral, small: true)
                if let avoid = hub.state.avoid, hub.isConnected {
                    Image(systemName: avoid ? "shield.lefthalf.filled" : "shield.slash")
                        .font(.system(size: 13))
                        .foregroundStyle(avoid ? Tok.successFg : Tok.textSecondary)
                }
                if hub.state.tight == true, hub.isConnected {
                    Text("Tight")
                        .font(TypeScale.label)
                        .foregroundStyle(Tok.warningFg)
                        .lineLimit(1)
                        .fixedSize()
                        .accessibilityLabel("Tight mode on")
                }
                if extended && hub.dimosOn {
                    let t = DimosLine.tone(hub.dimosStatusWord)
                    Image(systemName: "point.topleft.down.to.point.bottomright.curvepath")
                        .font(.system(size: 13))
                        .foregroundStyle(t == .neutral ? Tok.textSecondary : t.fg)
                        .accessibilityLabel("DimOS \(DriveView.dimosText(hub.dimosStatusWord))")
                }
                if extended, let m = hub.state.mode, hub.isConnected {
                    Text(DriveView.modeText(m))
                        .font(TypeScale.label)
                        .foregroundStyle(Tok.textPrimary)
                        .lineLimit(1)
                        .fixedSize()
                }
            }
            .padding(.horizontal, DS.Space.s3)
            .frame(height: 36)
            .glassPanel(Capsule(), interactive: true)
            .frame(minHeight: DS.Layout.touchTarget)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(s.accessibilitySummary)
        .accessibilityHint("Shows status details")
    }
}

/// Small take-control control next to the status cluster. Shown only when it would do something.
struct TakeControlPill: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    var body: some View {
        // While fallen, the fall banner carries Take control / Pair itself.
        if hub.isConnected && !hub.isController && !hub.state.fallen {
            if hub.needsPairing {
                small("Pair to drive", icon: "key.fill") { ui.showPairing = true }
            } else if hub.linkFresh {
                small(hub.anotherController == "DimOS" ? "Take over" : "Take control", icon: "hand.raised.fill") { hub.takeControl() }
                    .accessibilityHint(hub.anotherController == "DimOS" ? "Cancels DimOS's goal" : "")
            }
        }
    }

    private func small(_ title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: DS.Space.s1 + 2) {
                Image(systemName: icon).font(.system(size: 12, weight: .medium))
                Text(title).font(TypeScale.label).lineLimit(1).minimumScaleFactor(0.75)
            }
            .foregroundStyle(Tok.textOnInverse)
            .padding(.horizontal, DS.Space.s3)
            .frame(height: 32)
            .background(Tok.bgInverse, in: Capsule())
            .frame(minHeight: DS.Layout.touchTarget)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

/// Drive: who drives, always on screen (PROTOCOL.md "Control rules v2" R5). You / DimOS (touch a stick to take over) /
/// nobody (touch a stick to drive) / another pilot (+ Take control). Tapping the DimOS chip also takes over.
struct DriverChip: View {
    @Environment(HubClient.self) private var hub
    /// Drive screen: the chip says what a stick touch does. Elsewhere just who drives.
    var sticks = true
    /// Drive: nothing when idle; only when someone else / DimOS drives or pairing is needed.
    var quiet = false

    var body: some View {
        if hub.isConnected && !hub.state.fallen {
            if hub.needsPairing {
                if sticks { TakeControlPill() }  // elsewhere the header carries it
            } else if let c = hub.anotherController, c != "DimOS" {
                HStack(spacing: DS.Space.s2) {
                    chip(icon: "person.fill.questionmark", text: "\(c) is driving", tone: .warning)
                    if sticks { TakeControlPill() }
                }
            } else {
                Button { if hub.anotherController == "DimOS" { hub.takeControl() } } label: { label }
                    .buttonStyle(.plain)
                    .disabled(hub.anotherController != "DimOS")
                    .accessibilityHint(hub.anotherController == "DimOS" ? "Takes control and cancels DimOS's goal" : "")
            }
        }
    }

    @ViewBuilder private var label: some View {
        if quiet && hub.anotherController != "DimOS" {
            EmptyView()
        } else if hub.isController {
            chip(icon: "person.fill", text: "You drive", tone: .success)
        } else if hub.anotherController == "DimOS" {
            chip(icon: "point.topleft.down.to.point.bottomright.curvepath", text: sticks ? "DimOS drives · touch a stick to take over" : "DimOS drives", tone: .warning)
        } else {
            chip(icon: "person", text: sticks && hub.sticksEnabled ? "Nobody drives · touch a stick" : "Nobody drives", tone: .neutral)
        }
    }

    private func chip(icon: String, text: String, tone: Tone) -> some View {
        HStack(spacing: DS.Space.s1 + 2) {
            Image(systemName: icon).font(.system(size: 12, weight: .medium))
                .foregroundStyle(tone == .neutral ? Tok.textSecondary : tone.fg)
            Text(text).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1).fixedSize()
        }
        .padding(.horizontal, DS.Space.s3)
        .frame(height: 32)
        .glassPanel(Capsule())
        .frame(minHeight: DS.Layout.touchTarget)
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
    }
}

/// Tight mode on Drive: a pill that toggles `{"t":"tight"}`; on = warning tint + the hallway hint underneath.
struct TightToggle: View {
    @Environment(HubClient.self) private var hub
    static let hint = "Hallways: closer stops, dog's own avoidance off. Go slow."

    var body: some View {
        if hub.state.tight != nil, hub.isConnected {
            let on = hub.state.tight == true
            let blocker = hub.tightBlocker
            VStack(alignment: .leading, spacing: DS.Space.s1) {
                Button { hub.setTight(!on) } label: {
                    HStack(spacing: DS.Space.s1 + 2) {
                        Image(systemName: on ? "arrow.left.and.right.square.fill" : "arrow.left.and.right.square")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(on ? Tok.warningFg : Tok.textSecondary)
                        Text(on ? "Tight on" : "Tight").font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                            .lineLimit(1).fixedSize()
                    }
                    .padding(.horizontal, DS.Space.s3)
                    .frame(height: 32)
                    .glassPanel(Capsule(), tint: on ? Tok.warningBg : nil, interactive: true)
                    .overlay(Capsule().strokeBorder(on ? Tok.warningBorder : .clear, lineWidth: 1))
                    .frame(minHeight: DS.Layout.touchTarget)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(blocker != nil)
                .opacity(blocker != nil ? 0.5 : 1)
                .accessibilityLabel(on ? "Tight mode on" : "Tight mode off")
                .accessibilityHint(blocker ?? Self.hint)
                if on {
                    ScrimChip(tone: .warning, text: Self.hint)
                }
            }
        }
    }
}

/// Short alert from the hub client (takeover, rule fired, report ready, link, controller, zoom), top centre; fades.
struct ToastOverlay: View {
    @Environment(HubClient.self) private var hub

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
            VStack {
                if let t = hub.toast, ctx.date.timeIntervalSince(t.at) < t.dur {
                    // Hugs its text (short alerts stay small); long text truncates at 240 pt.
                    HStack(spacing: DS.Space.s1 + 2) {
                        Image(systemName: t.icon).font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(t.tone == .neutral ? Tok.textSecondary : t.tone.fg)
                        Text(t.text).font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                            .lineLimit(1).truncationMode(.tail)
                            .frame(maxWidth: 240)
                    }
                    .padding(.horizontal, DS.Space.s3)
                    .frame(height: 30)
                    .fixedSize()
                    .glassPanel(Capsule())
                    .transition(.opacity)
                    .accessibilityAddTraits(.isStaticText)
                }
                Spacer(minLength: 0)
            }
            .padding(.top, DS.Space.s2)
            .animation(.easeOut(duration: DS.Motion.fast), value: hub.toast?.at)
            .allowsHitTesting(false)
        }
    }
}

/// Derived status words and tones, shared by the cluster and the details card.
@MainActor struct StatusModel {
    let hub: HubClient
    init(_ hub: HubClient) { self.hub = hub }

    var link: LinkQuality? { LinkQuality.of(hub) }

    var linkTone: Tone {
        switch hub.phase {
        case .connected: hub.linkFresh && hub.state.linkUp != false ? .success : .warning
        case .connecting: .warning
        case .failed: .critical
        case .idle: .neutral
        }
    }

    var linkText: String {
        switch hub.phase {
        case .idle: return "Not connected"
        case .connecting: return "Connecting to the hub"
        case .failed(let why): return why
        case .connected:
            if !hub.linkFresh { return "Hub not sending" }
            if hub.state.linkUp == false { return "Hub lost the dog" }
            return "Linked"
        }
    }

    var controllerText: String {
        if hub.isController { return "You" }
        return hub.state.controller ?? "Nobody"
    }

    var controllerTone: Tone {
        if hub.isController { return .success }
        return hub.state.controller == nil ? .neutral : .warning
    }

    var controllerIcon: String {
        if hub.state.controller == "DimOS" { return "point.topleft.down.to.point.bottomright.curvepath" }
        if hub.isController { return "person.fill" }
        return hub.state.controller == nil ? "person" : "person.fill.questionmark"
    }

    var batteryTone: Tone {
        guard let p = hub.state.battery_pct else { return .neutral }
        return p < 15 ? .critical : (p < 30 ? .warning : .neutral)
    }

    var accessibilitySummary: String {
        var parts = [linkText, "controller \(controllerText)"]
        if let b = hub.state.battery_pct { parts.append("battery \(Int(b)) percent") }
        if let l = link { parts.append("signal \(l.bars) of 4") }
        if let a = hub.state.avoid { parts.append(a ? "avoidance on" : "avoidance off") }
        return parts.joined(separator: ", ")
    }
}

/// The expanded status card. Lives at the root so it is never clipped; tap outside to close.
struct StatusExpandedOverlay: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    var body: some View {
        if ui.statusExpanded {
            ZStack(alignment: .topLeading) {
                // Tap outside closes the card. The bottom strip stays open so Stop / Kill are never blocked.
                Color.clear
                    .contentShape(Rectangle())
                    .padding(.bottom, 96)
                    .ignoresSafeArea(edges: .top)
                    .onTapGesture { withAnimation(.easeOut(duration: DS.Motion.fast)) { ui.statusExpanded = false } }
                StatusCard()
                    .padding(.leading, ui.screen == .home ? DS.Space.s4 : DS.Space.s4 + DS.Layout.touchTarget + DS.Space.s2)
                    .padding(.top, DS.Layout.touchTarget + DS.Space.s3)
                    .padding(.bottom, 96)
                    .transition(.opacity.combined(with: .scale(scale: 0.96, anchor: .topLeading)))
            }
            .environment(\.colorScheme, ui.screen == .drive ? .dark : colorScheme)
        }
    }

    @Environment(\.colorScheme) private var colorScheme
}

struct StatusCard: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    var body: some View {
        // Landscape (Drive) is too short for every row: scroll only when it doesn't fit.
        ViewThatFits(in: .vertical) {
            rows
            ScrollView { rows }.scrollIndicators(.visible)
        }
        .padding(.horizontal, DS.Space.s4)
        .padding(.vertical, DS.Space.s3)
        .frame(width: 320)
        .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
        .shadow(color: Tok.bgScrim.opacity(0.25), radius: 24, y: 8)
    }

    private var rows: some View {
        let s = StatusModel(hub)
        return VStack(alignment: .leading, spacing: 0) {
            row("Dog link", tone: s.linkTone, value: s.linkText, detail: hub.address?.label)
            divider
            HStack(spacing: DS.Space.s3) {
                rowText("Controller", tone: s.controllerTone, value: s.controllerText,
                        detail: hub.isController ? (hub.leftHeld || hub.rightHeld ? "Sending moves" : "Hold a stick to move") : nil)
                Spacer(minLength: 0)
                TakeControlPill()
            }
            .padding(.vertical, DS.Space.s2)
            divider
            row("Battery", tone: s.batteryTone, value: hub.state.battery_pct.map { "\(Int($0.rounded())) %" } ?? "Not reported", detail: nil)
            divider
            Button { ui.statusExpanded = false; ui.showLink = true } label: {
                HStack(spacing: DS.Space.s3) {
                    rowText("Dog Wi-Fi", tone: s.link?.tone ?? .neutral, value: s.link?.headline ?? "–",
                            detail: s.link.map { $0.fromRSSI ? "Signal from the dog" : "Round trip, phone to dog" })
                    Spacer(minLength: 0)
                    SignalBars(bars: s.link?.bars ?? 0, tone: s.link?.tone ?? .neutral)
                    Image(systemName: "chevron.right").font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                }
                .padding(.vertical, DS.Space.s2)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            divider
            if hub.state.avoid != nil {
                let allowed = hub.isController && hub.isPairedPilot
                Toggle(isOn: Binding(get: { hub.state.avoid ?? false }, set: { hub.setAvoid($0) })) {
                    rowText("Avoidance", tone: hub.state.avoid == true ? .success : .neutral,
                            value: hub.state.avoid == true ? "On" : "Off",
                            detail: allowed ? "Dog's own obstacle avoidance" : "Only the paired pilot who is driving can change it")
                }
                .disabled(!allowed)
                .padding(.vertical, DS.Space.s2)
            } else {
                row("Avoidance", tone: .neutral, value: "Not reported", detail: nil)
            }
            if hub.state.tight != nil {
                divider
                let blocker = hub.tightBlocker
                Toggle(isOn: Binding(get: { hub.state.tight ?? false }, set: { hub.setTight($0) })) {
                    rowText("Tight", tone: hub.state.tight == true ? .warning : .neutral,
                            value: hub.state.tight == true ? "On" : "Off",
                            detail: blocker ?? TightToggle.hint)
                }
                .disabled(blocker != nil)
                .padding(.vertical, DS.Space.s2)
            }
            divider
            row("DimOS", tone: hub.dimosOn ? .success : .neutral,
                value: hub.dimosOn ? DriveView.dimosText(hub.dimosStatusWord) + (hub.dimosDryRun ? " · dry run" : "") : "Not connected",
                detail: nil)
            if let m = hub.state.mode, hub.isConnected {
                divider
                row("Mode", tone: .neutral, value: DriveView.modeText(m), detail: nil)
            }
            divider
            row("Video", tone: hub.videoFps >= 8 ? .success : (hub.videoFps > 0 ? .warning : .critical),
                value: hub.video == nil ? (hub.videoError ?? "No video") : "\(Int(hub.videoFps.rounded())) fps on this phone",
                detail: nil)
            Button { ui.statusExpanded = false; ui.showHub = true } label: {
                Label("Hub settings", systemImage: "gearshape")
                    .font(TypeScale.label)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PillButtonStyle(kind: .secondary, height: 40))
            .padding(.top, DS.Space.s3)
        }
    }

    private var divider: some View { Rectangle().fill(Tok.borderStrong.opacity(0.45)).frame(height: 1) }

    private func row(_ k: String, tone: Tone, value: String, detail: String?) -> some View {
        rowText(k, tone: tone, value: value, detail: detail)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.vertical, DS.Space.s2)
    }

    private func rowText(_ k: String, tone: Tone, value: String, detail: String?) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: DS.Space.s2) {
            Circle().fill(tone.fg).frame(width: 7, height: 7).alignmentGuide(.firstTextBaseline) { $0[.bottom] - 1 }
            VStack(alignment: .leading, spacing: 2) {
                Text(k).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                Text(value).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(2)
                if let detail { Text(detail).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(2) }
            }
        }
    }
}
