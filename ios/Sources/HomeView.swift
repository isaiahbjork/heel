import SwiftUI

/// Home: the live picture and the modes as big glass tiles. Drive is the primary tile.
struct HomeView: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    var body: some View {
        ModeScaffold(title: nil, showBack: false) {
            Button { ui.showHub = true } label: {
                Image(systemName: "gearshape")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(Tok.textPrimary)
                    .frame(width: 36, height: 36)
                    .glassPanel(Circle(), interactive: true)
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Hub settings")
        } content: {
            ScrollView {
                VStack(spacing: DS.Space.s3) {
                    preview
                    tiles
                }
                .padding(.bottom, DS.Space.s3)
            }
            .scrollIndicators(.hidden)
            .scrollClipDisabled()  // the glass tiles' edge light was cut off at the scroll view's sides (hard vertical edges)
        }
    }

    // MARK: live preview

    private var preview: some View {
        ZStack(alignment: .bottomLeading) {
            Tok.bgScrim
            if let img = hub.video {
                Image(uiImage: img).resizable().aspectRatio(contentMode: .fill)
            } else {
                Text(hub.videoError ?? (hub.isConnected ? "Waiting for video" : "No video"))
                    .font(TypeScale.caption)
                    .foregroundStyle(Tok.textOnScrim.opacity(0.8))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            HStack(spacing: DS.Space.s1 + 2) {
                ScrimChip(dot: false, text: hub.address?.label ?? "Hub")
                if let mode = hub.state.mode, hub.isConnected { ScrimChip(dot: false, text: DriveView.modeText(mode)) }
            }
            .padding(DS.Space.s2)
        }
        .aspectRatio(16 / 9, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous).strokeBorder(Tok.borderHairline.opacity(0.5), lineWidth: 1))
        .accessibilityLabel("Live camera")
    }

    // MARK: tiles

    private var tiles: some View {
        GlassGroup(spacing: DS.Space.s3) {
            VStack(spacing: DS.Space.s3) {
                CameraRows()
                ModeTile(icon: "gamecontroller", title: "Drive", detail: driveDetail, tone: driveTone, wide: true) { ui.go(.drive) }
                ModeTile(icon: "cube.transparent", title: "Map", detail: mapDetail, tone: mapTone, wide: true) { ui.go(.space) }
                ModeTile(icon: "text.bubble", title: "Ask", detail: hub.isConnected ? askDetail : "Not connected",
                         tone: hub.isConnected ? hub.agent.statusTone : .neutral, wide: true) { ui.go(.ask) }
                if !hub.state.cameras.isEmpty {
                    ModeTile(icon: "eye", title: "Watch", detail: "Camera rules: on / off, add", tone: .neutral, wide: true) { ui.go(.watch) }
                }
                if hub.isConnected && (hub.dimosNeedsStart || (!hub.dimosOn && hub.hubRunsDimos)) { DimosLine(showOffline: true) }
                HStack(spacing: DS.Space.s3) {
                    ModeTile(icon: "map", title: "Navigate", detail: navDetail, tone: navTone) { ui.go(.navigate) }
                    ModeTile(icon: "viewfinder", title: "Scan", detail: "Align, scan, save", tone: .neutral) { ui.go(.scan) }
                }
                HStack(spacing: DS.Space.s3) {
                    ModeTile(icon: "figure.dance", title: "Actions", detail: actionsDetail, tone: .neutral) { ui.go(.actions) }
                    ModeTile(icon: "magnifyingglass", title: "Inspect", detail: "Camera and zoom", tone: .neutral) { ui.go(.inspect) }
                }
                ModeTile(icon: "iphone.rear.camera", title: "Rider", detail: "This phone on the dog: camera, mic, speaker",
                         tone: .neutral, wide: true) { ui.go(.rider) }
            }
        }
    }

    private var driveDetail: String {
        if hub.isController { return "You have control" }
        if let c = hub.anotherController { return "\(c) is driving" }
        if hub.needsPairing { return "Pair to drive" }
        return hub.isConnected ? "Nobody is driving" : "Not connected"
    }

    private var driveTone: Tone {
        if hub.isController { return .success }
        return hub.anotherController != nil ? .warning : .neutral
    }

    private var mapDetail: String {
        guard hub.isConnected else { return "Not connected" }
        guard let m = hub.state.map else { return "3D map, tap to send the dog" }
        if hub.mapFromOdom == nil { return "\(m.name ?? "Map") · dog not placed" }
        let pts = m.points >= 1000 ? "\(m.points / 1000)k points" : "\(m.points) points"
        let dim = hub.dimosOn ? (hub.dimosMode == "drive" ? "DimOS drives" : "DimOS plans") : "DimOS off"
        return "\(m.name ?? "Unsaved") · \(pts) · \(dim)"
    }

    private var mapTone: Tone {
        guard hub.isConnected, hub.state.map != nil else { return .neutral }
        return hub.mapFromOdom == nil ? .warning : (hub.dimosOn ? .success : .neutral)
    }

    private var askDetail: String {
        let a = hub.agent
        if a.working { return a.latestLine ?? a.statusText }
        if a.agent?.status == "idle" { return "Find a thing or go to a place" }
        return a.statusText
    }

    private var navDetail: String {
        if hub.dimosOn { return "DimOS · \(DriveView.dimosText(hub.dimosStatusWord))" }
        if let p = hub.state.dimosProc, hub.isConnected {
            return p.mode == "off" ? "DimOS off" : (["starting", "running"].contains(p.state) ? "DimOS starting" : "DimOS \(p.state)")
        }
        return "DimOS not connected"
    }

    private var navTone: Tone { hub.dimosOn ? DimosLine.tone(hub.dimosStatusWord) : .neutral }

    private var actionsDetail: String {
        let n = hub.actions.items.filter(\.ui).count
        return n > 0 ? "\(n) commands" : (hub.actions.legacyHub ? "Stand and lie down" : "Loading")
    }
}

/// A mode as a big glass tile: icon, name, one live status line.
struct ModeTile: View {
    let icon: String
    let title: String
    let detail: String
    var tone: Tone = .neutral
    var wide = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Image(systemName: icon)
                        .font(.system(size: wide ? 26 : 22, weight: .regular))
                        .foregroundStyle(Tok.textPrimary)
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right")
                        .font(TypeScale.caption.weight(.semibold))
                        .foregroundStyle(Tok.textSecondary)
                }
                Spacer(minLength: DS.Space.s4)
                Text(title).font(wide ? TypeScale.title : TypeScale.heading).foregroundStyle(Tok.textPrimary)
                HStack(spacing: DS.Space.s1 + 2) {
                    if tone != .neutral { Circle().fill(tone.fg).frame(width: 6, height: 6) }
                    Text(detail).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1)
                }
                .padding(.top, 2)
            }
            .padding(DS.Space.s4)
            .frame(maxWidth: .infinity, minHeight: wide ? 128 : 116, alignment: .leading)
            .contentShape(RoundedRectangle(cornerRadius: DS.Radius.xl, style: .continuous))
            .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.xl, style: .continuous), interactive: true)
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(title), \(detail)")
    }
}
