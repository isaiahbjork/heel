import SwiftUI

/// Drive: landscape only. Video (or LiDAR) full screen, the other as picture-in-picture inside the safe area,
/// two sticks, the pinned commands with More, Stop and Hold to kill. Controls sit on the video in dark glass.
struct DriveView: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    /// View layout (the view button cycles it; kept across launches). GO2VIEW=lidar opens on the LiDAR view (tests).
    @AppStorage("go2.driveLayout") private var layoutRaw =
        ProcessInfo.processInfo.environment["GO2VIEW"] == "lidar" ? DriveLayout.lidarCam.rawValue : DriveLayout.camLidar.rawValue
    /// Second camera for "camera + camera PiP" and split: "auto" = the rider's front (rear-facing) camera if any.
    @AppStorage("go2.driveSecond") private var secondRaw = "auto"
    private var layout: DriveLayout { DriveLayout(rawValue: layoutRaw) ?? .camLidar }
    private var lidarMain: Bool { layout == .lidarCam }
    private var second: String {
        if secondRaw != "auto" { return secondRaw }
        return hub.state.cameras.first { $0.kind == "phone" && $0.position == "front" }?.id ?? ""
    }
    @State private var recenter = 0
    /// Video source for the video panel (main or picture-in-picture): "" = the dog camera, else an external
    /// camera id (contract "External cameras"). Kept across launches. GO2DRIVEVIDEO=<id> sets it (tests).
    @AppStorage("go2.driveVideoSource") private var videoSource = ProcessInfo.processInfo.environment["GO2DRIVEVIDEO"] ?? ""

    var body: some View {
        GeometryReader { geo in
            let pipW = min(max(geo.size.width * 0.24, 150), 230)
            ZStack {
                Tok.bgScrim.ignoresSafeArea()
                mainMedia.ignoresSafeArea()
                controls(pipW: pipW, width: geo.size.width - 2 * DS.Space.s2)
                    .padding(.horizontal, DS.Space.s2)
                    .padding(.top, DS.Space.s2)
                    .padding(.bottom, DS.Space.s1)
                ToastOverlay()
            }
        }
        .environment(\.colorScheme, .dark)
        .onDisappear { hub.setStick(left: true, nil); hub.setStick(left: false, nil); hub.releaseControl() }
    }

    // MARK: layout (inside the safe area)

    static let stickSize: CGFloat = 140
    /// Clear space between a stick's touch zone and the centre column.
    static let stickGap: CGFloat = DS.Space.s4

    /// Top-left: back + one status cluster. Under it only what needs a decision: latched safety, take control,
    /// the DimOS goal chip while a goal is active, the LiDAR goal hint. Bottom: stick | commands + Stop/Kill | stick,
    /// the centre column sized so it never reaches into either stick's touch zone.
    private func controls(pipW: CGFloat, width: CGFloat) -> some View {
        let centreW = max(0, width - 2 * Self.stickSize - 2 * Self.stickGap)
        return VStack(spacing: 0) {
            HStack(alignment: .top, spacing: DS.Space.s2) {
                VStack(alignment: .leading, spacing: DS.Space.s2) {
                    HStack(spacing: DS.Space.s2) {
                        BackButton()
                        StatusCluster(extended: true).fixedSize()
                    }
                    Group {
                        LatchBanners(compact: true)
                        HStack(spacing: DS.Space.s2) {
                            DriverChip(quiet: true)  // "You drive" is gone: changes come as top-centre alerts
                            DimosChip()
                        }
                        HStack(spacing: DS.Space.s2) {
                            TightToggle()
                            TagSpotControl(onMedia: true)
                        }
                        if lidarMain { lidarHint }
                    }
                    .frame(maxWidth: 420, alignment: .leading)
                }
                Spacer(minLength: 0)
                VStack(alignment: .trailing, spacing: 0) {
                    if layout != .split { pip(width: pipW) }
                    HStack(spacing: DS.Space.s1) {
                        viewButton
                        CameraSourceMenu(selection: $videoSource)
                    }
                    HStack(spacing: DS.Space.s2) { RiderLensButton(); RiderLightButton(); DogAudioButtons() }.padding(.top, DS.Space.s1)
                }
            }
            Spacer(minLength: DS.Space.s2)
            HStack(alignment: .bottom, spacing: Self.stickGap) {
                Stick(diameter: Self.stickSize, enabled: hub.sticksEnabled, onMedia: true, title: "Walk and turn") { hub.setStick(left: true, $0) }
                    .padding(.bottom, DS.Space.s5)
                TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
                    VStack(spacing: DS.Space.s1) {
                        CommandResultLine(now: ctx.date)
                        ViewThatFits(in: .horizontal) {
                            PinnedCommandBar(labels: .all)
                            PinnedCommandBar(labels: .noMoreLabel)
                            PinnedCommandBar(labels: .none)
                        }
                        SafetyBar(height: 48).frame(maxWidth: min(330, centreW))
                    }
                }
                .frame(width: centreW)
                .clipped(antialiased: false) // nothing from the centre column can spill over a stick
                Stick(diameter: Self.stickSize, horizontalOnly: true, enabled: hub.sticksEnabled, onMedia: true, title: "Strafe") { hub.setStick(left: false, $0) }
                    .padding(.bottom, DS.Space.s5)
            }
            .layoutPriority(1) // sticks + Stop / Kill keep their size; the banners give way
        }
    }

    // MARK: media

    @ViewBuilder private var mainMedia: some View {
        switch layout {
        case .lidarCam: lidarPanel(compact: false)
        case .split:
            HStack(spacing: 2) {
                panel(videoSource).modifier(RiderPinchZoom(id: videoSource))
                panel(second).modifier(RiderPinchZoom(id: second))
            }
        case .camLidar, .camCam: panel(videoSource).modifier(RiderPinchZoom(id: videoSource))
        }
    }

    /// Cycles: camera + LiDAR PiP -> camera + second camera PiP -> split -> LiDAR + camera PiP.
    private var viewButton: some View {
        Button {
            withAnimation(.easeInOut(duration: DS.Motion.base)) { layoutRaw = layout.next.rawValue }
            hub.showToast(layout.label, icon: layout.icon, tone: .neutral, for: 1.2)
        } label: {
            Image(systemName: layout.icon)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(Tok.textPrimary)
                .frame(width: 32, height: 32)
                .glassPanel(Circle(), interactive: true)
                .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("View: \(layout.label). Tap for the next layout")
    }

    /// Tap the PiP: it swaps with the main view.
    private func swapPip() {
        withAnimation(.easeInOut(duration: DS.Motion.base)) {
            switch layout {
            case .camLidar: layoutRaw = DriveLayout.lidarCam.rawValue
            case .lidarCam: layoutRaw = DriveLayout.camLidar.rawValue
            case .camCam:
                let main = videoSource
                videoSource = second
                secondRaw = main
            case .split: break
            }
        }
    }

    /// Picture-in-picture, top-right inside the safe area (clear of the Dynamic Island and the home indicator).
    private func pip(width: CGFloat) -> some View {
        Group {
            switch layout {
            case .camLidar: lidarPanel(compact: true)
            case .camCam: panel(second, pip: true)
            case .lidarCam, .split: panel(videoSource, pip: true)
            }
        }
        .frame(width: width, height: width * 0.62)
        .clipShape(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous)
            .strokeBorder(Tok.textOnScrim.opacity(0.35), lineWidth: 1))
        .contentShape(Rectangle())
        .onTapGesture { swapPip() }
        .accessibilityLabel(layout == .camLidar ? "LiDAR, tap to make it large" : "\(pipName), tap to make it large")
        .accessibilityAddTraits(.isButton)
    }

    private var pipName: String {
        let id = layout == .camCam ? second : videoSource
        return id.isEmpty ? "Dog camera" : (hub.camera(id)?.title ?? "Camera")
    }

    /// A source: "" = the dog camera, else an external camera (streams only while its panel is on screen).
    @ViewBuilder private func panel(_ id: String, pip: Bool = false) -> some View {
        if id.isEmpty { dogVideoPanel } else { CameraPanel(id: id, pip: pip) }
    }

    private var dogVideoPanel: some View {
        ZStack {
            Tok.bgScrim
            if let img = hub.video {
                Image(uiImage: img).resizable().aspectRatio(contentMode: .fit)
            } else {
                Text(hub.videoError ?? (hub.isConnected ? "Waiting for video" : "No video"))
                    .font(TypeScale.caption)
                    .foregroundStyle(Tok.textOnScrim.opacity(0.8))
                    .multilineTextAlignment(.center)
                    .padding(DS.Space.s2)
            }
        }
    }

    private func lidarPanel(compact: Bool) -> some View {
        ZStack {
            LidarView(hub: hub, recenterToken: recenter, compact: compact)
            if hub.lidarPoints == 0 {
                Text("Waiting for LiDAR")
                    .font(TypeScale.caption)
                    .foregroundStyle(Tok.textOnScrim.opacity(0.8))
                    .allowsHitTesting(false)
            }
        }
    }

    /// LiDAR as the main view: how to set a goal, and recenter. (Video fps and mode live in the status cluster / card.)
    private var lidarHint: some View {
        HStack(spacing: DS.Space.s1 + 2) {
            ScrimChip(dot: false, text: hub.dimosOn ? "Hold the floor to set a goal" : "DimOS off: no goals")
            Button("Recenter") { recenter += 1 }
                .buttonStyle(PillButtonStyle(kind: .secondary, height: 28))
        }
    }

    // MARK: helpers

    static func dimosText(_ s: String) -> String {
        switch s {
        case "idle": "Idle"
        case "planning": "Planning"
        case "driving": "Driving to goal"
        case "blocked": "Blocked, replanning"
        case "arrived": "Arrived"
        case "failed": "Failed"
        case "offline": "Off"
        default: modeText(s)
        }
    }

    static func modeText(_ m: String) -> String {
        let s = m.replacingOccurrences(of: "_", with: " ")
        return s.prefix(1).uppercased() + s.dropFirst()
    }

    static func batterySymbol(_ pct: Double?) -> String {
        guard let p = pct else { return "battery.0percent" }
        switch p {
        case ..<13: return "battery.0percent"
        case ..<38: return "battery.25percent"
        case ..<63: return "battery.50percent"
        case ..<88: return "battery.75percent"
        default: return "battery.100percent"
        }
    }
}

/// Drive view layouts. The dog camera and the rider's back camera face forward; the rider's front
/// camera looks backward, so it is the default second camera.
enum DriveLayout: String, CaseIterable {
    case camLidar, camCam, split, lidarCam

    var next: DriveLayout {
        let all = Self.allCases
        return all[(all.firstIndex(of: self)! + 1) % all.count]
    }
    var icon: String {
        switch self {
        case .camLidar: "cube.transparent"
        case .camCam: "pip"
        case .split: "rectangle.split.2x1"
        case .lidarCam: "video"
        }
    }
    var label: String {
        switch self {
        case .camLidar: "Camera + LiDAR"
        case .camCam: "Camera + rear camera"
        case .split: "Split: two cameras"
        case .lidarCam: "LiDAR + camera"
        }
    }
}
