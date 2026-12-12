import ARKit
import RealityKit
import SwiftUI

/// Scan / Go to (contract "Phone scan, alignment, go-to"). Full screen; go2ui presents it.
/// 1. Point the phone at the tag on the dog's back: the hub aligns phone and dog.
/// 2. Walk the route with the phone: the LiDAR mesh goes to the hub (prior map for DimOS).
/// 3. Tap the ground, then Go here; or Come to me. Stop / Kill: the host's safety bar (or `showsSafety`).
/// Map (contract "Merged site map"): save the merged map + this AR world under a name; on a later day load it,
/// look around until ARKit recognises the place, then one tag sighting places the dog in the saved map.
struct ScanModeView: View {
    let hub: HubClient
    /// The app's host (ScanHost) puts its own Stop / Hold-to-kill bar under this view; true only when presented
    /// without that bar.
    var showsSafety = false
    /// "Place dog" mode (3D map, go2view3d): the hub has this map loaded but the dog isn't placed. The AR session runs
    /// in the map's saved AR world; one tag sighting places the dog, then `onDone` (or dismiss) closes this.
    var placeMap: String? = nil
    var onDone: (() -> Void)? = nil
    /// Step 4 "Go": opens the 3D map (the host closes this cover and switches screens).
    var onOpenMap: (() -> Void)? = nil
    @Environment(\.dismiss) private var dismiss
    @State private var placedAt: Date?
    @State private var scan = ScanController()
    @State private var showSettings = false
    @State private var showMaps = false
    @State private var note: String?
    @State private var scanDone = false
    @State private var saveName = "Yard " + Date().formatted(.dateTime.month(.twoDigits).day(.twoDigits))
    @State private var saving = false
    @FocusState private var nameFocused: Bool

    var body: some View {
        ZStack {
            Group {
                if scan.mode == .ar {
                    ARScanView(scan: scan).ignoresSafeArea()
                } else {
                    FakeScanMap(scan: scan, hub: hub).ignoresSafeArea()
                }
            }
            VStack(spacing: DS.Space.s2) {
                topBar
                if placeMap == nil { ScanSteps(step: step, aligned: scan.link.align.ok, onAlign: { scan.link.alignTag() },
                                               onSave: { scanDone = true; nameFocused = true }, onGo: openMap) }
                else { placeBanner }
                hint
                Spacer(minLength: 0)
                if placeMap == nil { stepCard }
                HStack(alignment: .bottom, spacing: DS.Space.s2) {
                    panel
                    if showsSafety { stopColumn }
                }
            }
            .padding(.horizontal, DS.Layout.contentPadMobile)
            .padding(.vertical, DS.Space.s2)
        }
        .background(DS.ColorToken.bgCanvas)
        .preferredColorScheme(.dark)
        .onAppear {
            scan.start(hub: hub.address, name: hub.clientName)
            if let n = placeMap, !n.isEmpty { scan.enterSavedWorld(n) }
            switch ProcessInfo.processInfo.environment["GO2SCANTEST"] {
            case "tag": Task.detached { TagSelfTest.run() }
            case "flow": Task { await selfTestFlow() }
            case "map": Task { await selfTestMap() }
            default: break
            }
        }
        .onDisappear { scan.stop() }
        .onChange(of: placedNow) { _, placed in
            guard placed, placeMap != nil, placedAt == nil else { return }
            placedAt = Date()
            UINotificationFeedbackGenerator().notificationOccurred(.success)
            Task {
                try? await Task.sleep(for: .milliseconds(1200))
                if let onDone { onDone() } else { dismiss() }
            }
        }
        .sheet(isPresented: $showSettings) { ScanSettings(scan: scan).presentationDetents([.medium]) }
        .sheet(isPresented: $showMaps) { ScanMapsSheet(scan: scan, onStop: { hub.stop() }).presentationDetents([.medium, .large]) }
    }

    // MARK: steps (1 Align -> 2 Scan -> 3 Save -> 4 Go)

    /// Current step: 1 until aligned, 2 until the hub holds a real scan, 3 until saved, then 4.
    private var step: Int {
        if !scan.link.align.ok { return 1 }
        if !scanDone { return 2 }
        if !skipSave && scan.link.map.saved == nil && scan.link.mapResult?.ok != true { return 3 }
        return 4
    }

    // MARK: step card: one big always-visible action per step (no sheet, no scrolling)

    private var stepCard: some View {
        VStack(alignment: .leading, spacing: DS.Space.s2) {
            switch step {
            case 1:
                stepText("Step 1 of 4: Align", "Dog standing still. Point the phone at the tag on its back from 1-1.5 m.")
                bigButton(scan.tagVisible ? "Aligning… hold still" : "Align with tag", icon: "viewfinder") { scan.link.alignTag() }
            case 2:
                stepText("Step 2 of 4: Scan", "Walk the area slowly. Aim at the ground 1-3 m ahead, walls and corners. \(scan.link.scanPointsHub) pts so far.")
                bigButton("Done scanning", icon: "checkmark") { scanDone = true; nameFocused = true }
            case 3:
                stepText("Step 3 of 4: Save", saveStatus)
                HStack(spacing: DS.Space.s2) {
                    TextField("Map name", text: $saveName)
                        .focused($nameFocused)
                        .submitLabel(.done)
                        .onSubmit(save)
                        .font(.system(size: 17, weight: .medium))
                        .foregroundStyle(DS.ColorToken.textOnScrim)
                        .padding(.horizontal, DS.Space.s3)
                        .frame(height: 52)
                        .background(DS.ColorToken.bgScrim.opacity(0.9), in: RoundedRectangle(cornerRadius: DS.Radius.md))
                    bigButton(saving ? "Saving…" : "Save", icon: "square.and.arrow.down", fill: false, action: save)
                        .frame(width: 130)
                        .disabled(saving || !ARWorldStore.valid(saveName))
                }
                Button("Skip saving") { skipSave = true }
                    .font(.system(size: 13)).foregroundStyle(DS.ColorToken.textOnScrim.opacity(0.75))
            default:
                stepText("Step 4 of 4: Go", scan.link.map.name.map { "Saved as \($0). Open the map and tap where the dog should go." }
                         ?? "Open the map and tap where the dog should go.")
                bigButton("Open map", icon: "map.fill", action: openMap)
            }
        }
        .padding(DS.Space.s3)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(DS.ColorToken.bgScrim.opacity(0.85), in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
    }

    @State private var skipSave = false

    private var saveStatus: String {
        if let r = scan.link.mapResult, r.op == "save", !r.ok { return "Save failed: \(r.reason ?? "unknown"). Try again." }
        if !ARWorldStore.valid(saveName) { return "Name: letters, numbers, spaces, - _ . only." }
        return "Name it, then Save. The phone also saves its AR view for next time."
    }

    private func save() {
        guard ARWorldStore.valid(saveName), !saving else { return }
        nameFocused = false
        saving = true
        scan.saveMap(saveName)
        Task {
            for _ in 0..<80 where scan.link.mapResult?.op != "save" { try? await Task.sleep(for: .milliseconds(100)) }
            saving = false
            if scan.link.mapResult?.ok == true { UINotificationFeedbackGenerator().notificationOccurred(.success) }
            else if scan.link.mapResult == nil { flash("No answer from the hub. Check the connection, then Save again.") }
        }
    }

    private func stepText(_ title: String, _ body: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.system(size: 17, weight: .bold)).foregroundStyle(DS.ColorToken.textOnScrim)
            Text(body).font(.system(size: 13)).foregroundStyle(DS.ColorToken.textOnScrim.opacity(0.8))
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func bigButton(_ text: String, icon: String, fill: Bool = true, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(text, systemImage: icon)
                .font(.system(size: 17, weight: .semibold))
                .frame(maxWidth: fill ? .infinity : nil)
                .frame(maxWidth: .infinity, minHeight: 52)
                .foregroundStyle(DS.ColorToken.textOnInverse)
                .background(DS.ColorToken.bgInverse, in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func openMap() {
        if let onOpenMap { onOpenMap() } else { dismiss() }
    }

    /// The dog is placed in the map this view was opened for.
    private var placedNow: Bool {
        guard let n = placeMap else { return false }
        return scan.link.map.localized && (n.isEmpty || scan.link.map.name == n)
    }

    private var placeBanner: some View {
        let ok = placedNow
        return HStack(spacing: DS.Space.s2) {
            Image(systemName: ok ? "checkmark.circle.fill" : "viewfinder")
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(ok ? DS.ColorToken.successFg : DS.ColorToken.textOnScrim)
            VStack(alignment: .leading, spacing: 2) {
                Text(ok ? "Dog placed" : "Place dog in \(placeMap ?? "")")
                    .font(.system(size: 15, weight: .semibold)).foregroundStyle(DS.ColorToken.textOnScrim)
                Text(ok ? "Back to the map" : "Point at the tag on its back and hold still for 2 s")
                    .font(.system(size: 12)).foregroundStyle(DS.ColorToken.textOnScrim.opacity(0.75))
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, DS.Space.s3).padding(.vertical, DS.Space.s2)
        .background((ok ? DS.ColorToken.successBg : DS.ColorToken.bgScrim).opacity(ok ? 0.95 : 0.78),
                    in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
        .animation(.easeOut(duration: DS.Motion.base), value: ok)
    }

    // MARK: top

    private var topBar: some View {
        HStack(spacing: DS.Space.s2) {
            Button { dismiss() } label: {
                Image(systemName: "xmark").font(.system(size: 15, weight: .semibold))
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
            }
            .foregroundStyle(DS.ColorToken.textOnScrim)
            .background(DS.ColorToken.bgScrim.opacity(0.72), in: Circle())
            .accessibilityLabel("Close scan")
            ScanChip(tone: scan.link.connected ? .success : .critical, text: scan.link.connected ? "Hub" : "No hub")
            ScanChip(tone: alignTone, text: alignText)
            Spacer(minLength: 0)
            Button { showMaps = true } label: {
                Image(systemName: "map").font(.system(size: 15, weight: .medium))
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
            }
            .foregroundStyle(DS.ColorToken.textOnScrim)
            .background(DS.ColorToken.bgScrim.opacity(0.72), in: Circle())
            .accessibilityLabel("Maps: save, load")
            Button { showSettings = true } label: {
                Image(systemName: "slider.horizontal.3").font(.system(size: 15, weight: .medium))
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
            }
            .foregroundStyle(DS.ColorToken.textOnScrim)
            .background(DS.ColorToken.bgScrim.opacity(0.72), in: Circle())
            .accessibilityLabel("Scan settings")
        }
    }

    private var alignTone: ScanChip.Tone {
        switch scan.link.align.quality {
        case .good: .success
        case .fair: .warning
        case .poor: .critical
        case .none: .neutral
        }
    }

    private var alignText: String {
        let a = scan.link.align
        guard a.ok, let e = a.errorM else { return "Not aligned" }
        let m = a.method == "icp" ? "scan" : "tag"
        return "Aligned (\(m)) \(Int((e * 100).rounded())) cm"
    }

    private var hint: some View {
        Group {
            if let t = currentHint {
                Text(t).font(.system(size: 13, weight: .medium)).foregroundStyle(DS.ColorToken.textOnScrim)
                    .multilineTextAlignment(.leading)
                    .padding(.horizontal, DS.Space.s3).padding(.vertical, DS.Space.s2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(DS.ColorToken.bgScrim.opacity(0.72), in: RoundedRectangle(cornerRadius: DS.Radius.sm))
            }
        }
    }

    private var currentHint: String? {
        if let n = note { return n }
        if case .relocalizing(let name) = scan.world {
            return "Look around to recognise the place (\(name)): point at what you scanned on day 1, move slowly."
        }
        if let t = scan.trackingNote, scan.mode == .ar { return t }
        let mp = scan.link.map
        if mp.name != nil, !mp.localized {
            if case .relocalized = scan.world { return "Place recognised. Point at the tag on the dog's back to put the dog in the map." }
            return mp.reason ?? "Dog not placed in the map yet."
        }
        let a = scan.link.align
        if !a.ok {
            if scan.tagVisible { return "Tag found. Hold still, dog standing still: aligning." }
            // New area: the scan only lands in the map (and DimOS can only plan there) once the dog is placed.
            let lead = scan.link.scanPointsHub > 0 ? "Scan not in the map yet: place the dog. " : ""
            return lead + (a.reason ?? "Point the phone at the tag on the dog's back, 1-2 m away.")
        }
        if a.quality == .poor { return "Alignment is off by more than 15 cm. Point at the tag again, then Re-align." }
        if let r = a.reason { return r }
        if scan.pendingAR != nil { return "Check the marker, then Go here." }
        return nil
    }

    // MARK: panel

    private var panel: some View {
        VStack(alignment: .leading, spacing: DS.Space.s2) {
            HStack(spacing: DS.Space.s3) {
                stat("Map", mapText)
                stat("Tag", scan.tagVisible ? (scan.tagDistance.map { String(format: "%.1f m", $0) } ?? "seen") : "not in view")
                stat("Scan", scan.mode == .ar && !scan.hasMesh ? "no LiDAR" : "\(scan.link.scanPointsHub) pts")
                stat("DimOS", dimosWord)
            }
            HStack(spacing: DS.Space.s2) {
                Button("Re-align") { scan.link.alignTag() }.buttonStyle(ScanButtonStyle())
                Button("Align by scan") { scan.link.alignICP() }.buttonStyle(ScanButtonStyle())
                    .disabled(scan.link.scanPointsHub < 500)
            }
            HStack(spacing: DS.Space.s2) {
                Button("Go here") { Task { await goHere() } }.buttonStyle(ScanButtonStyle(kind: .primary))
                    .disabled(scan.pendingAR == nil || !scan.link.align.ok)
                Button("Come to me") { Task { await comeToMe() } }.buttonStyle(ScanButtonStyle(kind: .primary))
                    .disabled(!scan.link.align.ok || scan.phoneAR == nil)
                if hub.goalActive {
                    Button("Cancel") { hub.cancelGoal(); scan.pendingAR = nil }.buttonStyle(ScanButtonStyle())
                } else if hub.dimosNeedsStart {
                    Button("Start DimOS") { hub.setDimosMode("dry") }.buttonStyle(ScanButtonStyle())
                }
            }
        }
        .padding(DS.Space.s3)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(DS.ColorToken.bgScrim.opacity(0.78), in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
    }

    private var dimosWord: String {
        if hub.dimosOn { return hub.dimosStatusWord + (hub.dimosMode == "drive" ? " (drives)" : "") }
        guard let p = hub.state.dimosProc else { return "offline" }
        return p.mode == "off" ? "off" : (["starting", "running"].contains(p.state) ? "starting" : p.state)
    }

    private var mapText: String {
        let m = scan.link.map
        let n = m.name ?? "unsaved"
        return m.localized ? n : "\(n) (not placed)"
    }

    private func stat(_ k: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(k).font(.system(size: 12)).foregroundStyle(DS.ColorToken.textOnScrim.opacity(0.7))
            Text(v).font(.system(size: 13, weight: .semibold).monospacedDigit()).foregroundStyle(DS.ColorToken.textOnScrim)
                .lineLimit(1)
        }
    }

    // MARK: stop / kill (always on screen: the AR view covers the drive screen)

    private var stopColumn: some View {
        VStack(spacing: DS.Space.s2) {
            Button { hub.stop() } label: {
                Text("Stop").font(.system(size: 15, weight: .semibold))
                    .frame(width: 72, height: 72)
                    .foregroundStyle(DS.ColorToken.bgSurface)
                    .background(DS.ColorToken.criticalFg, in: Circle())
            }
            .accessibilityLabel("Stop, dog stays standing")
            KillHold(hub: hub)
        }
    }

    // MARK: goals (odom goals on the pilot socket, permission rules of the hub's goal path)

    private func ensureControl() async -> Bool {
        if hub.isController { return true }
        if hub.needsPairing { flash("Pair this phone as pilot first (code)"); return false }
        // Control rules v2: a goal goes straight to DimOS when nobody or DimOS drives (no take_control, no flapping).
        // Only another pilot holding the sticks has to be taken over first.
        if let c = hub.anotherController, c != "DimOS" {
            hub.takeControl()
            try? await Task.sleep(for: .milliseconds(300))
        }
        return true
    }

    private func goHere() async {
        guard let g = scan.pendingOdom() else { return }
        guard await ensureControl() else { return }
        hub.sendGoal(x: g.x, y: g.y)
        flash(String(format: "Goal sent: %.1f m from the dog", distFromDog(g)))
    }

    private func comeToMe() async {
        guard let me = scan.phoneOdom(), let d = scan.link.dogPose else { return }
        guard let g = ComeToMe.goal(phone: me, dog: SIMD2(d.x, d.y)) else { flash("The dog is already within 1.2 m"); return }
        guard await ensureControl() else { return }
        scan.pendingAR = nil
        hub.sendGoal(x: g.x, y: g.y)
        flash(String(format: "Coming: stops 1 m short of you (%.1f m)", distFromDog(g)))
    }

    /// GO2SCANTEST=flow (Simulator, fake phone): wait for the hub's alignment, tap 2.5 m ahead-left of the dog,
    /// Go here, then Come to me. Prints SCANTEST lines; the hub log shows the goals.
    private func selfTestFlow() async {
        for _ in 0..<150 where !scan.link.align.ok { try? await Task.sleep(for: .milliseconds(100)) }
        print("SCANTEST align", scan.link.align.ok, scan.link.align.method ?? "-", scan.link.align.residual_m ?? -1, scan.link.align.reason ?? "")
        guard let d = scan.link.dogPose, scan.link.align.ok else { return }
        let g = SIMD2(d.x + 2.5 * cos(d.w) - 1.0 * sin(d.w), d.y + 2.5 * sin(d.w) + 1.0 * cos(d.w))
        scan.fakeTap(odom: g)
        try? await Task.sleep(for: .seconds(1))
        let back = scan.pendingOdom() ?? .zero
        print("SCANTEST tap odom", g, "-> AR -> odom", back, "err", simd_distance(g, back))
        await goHere()
        try? await Task.sleep(for: .seconds(4))
        print("SCANTEST dimos", hub.dimosStatusWord, "goal", hub.shownGoal.map { "\($0)" } ?? "-")
        await comeToMe()
        try? await Task.sleep(for: .seconds(2))
        print("SCANTEST come-to-me goal", hub.shownGoal.map { "\($0)" } ?? "-", "phone", scan.phoneOdom().map { "\($0)" } ?? "-")
    }

    /// GO2SCANTEST=map (Simulator, fake phone): align, save "simapp", start a new empty map, load "simapp",
    /// wait until the hub has placed the dog by tag. Prints SCANTEST lines.
    private func selfTestMap() async {
        for _ in 0..<150 where !scan.link.align.ok { try? await Task.sleep(for: .milliseconds(100)) }
        print("SCANTEST map align", scan.link.align.ok)
        try? await Task.sleep(for: .seconds(1))
        scan.saveMap("simapp")
        for _ in 0..<50 where scan.link.mapResult == nil { try? await Task.sleep(for: .milliseconds(100)) }
        let r = scan.link.mapResult
        print("SCANTEST map save", r?.ok ?? false, r?.reason ?? "", "world", ARWorldStore.has("simapp"), "base", scan.link.map.base_points)
        showMaps = true
        try? await Task.sleep(for: .seconds(2))
        showMaps = false
        scan.newMap()
        try? await Task.sleep(for: .seconds(1))
        print("SCANTEST map new", scan.link.map.name ?? "nil", scan.link.map.base_points)
        scan.loadMap("simapp")
        for _ in 0..<100 where !(scan.link.map.name == "simapp" && scan.link.map.localized) {
            try? await Task.sleep(for: .milliseconds(100))
        }
        let m = scan.link.map
        let t = m.T_M_odom
        print("SCANTEST map load", m.name ?? "nil", "localized", m.localized, m.method ?? "-", "phone_in_map", m.phone_in_map,
              String(format: "T x %.3f y %.3f yaw %.4f", t?.x ?? .nan, t?.y ?? .nan, t?.yaw ?? .nan), "base", m.base_points)
        try? await Task.sleep(for: .seconds(1))
        showMaps = true
    }

    private func distFromDog(_ g: SIMD2<Double>) -> Double {
        guard let d = scan.link.dogPose else { return 0 }
        return simd_distance(g, SIMD2(d.x, d.y))
    }

    private func flash(_ s: String) {
        note = s
        Task { try? await Task.sleep(for: .seconds(3)); if note == s { note = nil } }
    }
}

/// Kill = hold 1 s (HubClient's hold logic); a tap sends nothing.
private struct KillHold: View {
    let hub: HubClient
    @State private var pressing = false

    var body: some View {
        TimelineView(.animation(paused: hub.killHoldStart == nil)) { ctx in
            let f = hub.killHoldStart.map { min(1, ctx.date.timeIntervalSince($0) / HubClient.killHoldSeconds) } ?? 0
            Text("Kill").font(.system(size: 13, weight: .semibold))
                .foregroundStyle(DS.ColorToken.criticalFg)
                .frame(width: 72, height: 44)
                .background(DS.ColorToken.criticalBg, in: Capsule())
                .overlay(Capsule().trim(from: 0, to: f).stroke(DS.ColorToken.criticalFg, lineWidth: 3))
        }
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { _ in if !pressing { pressing = true; hub.beginKillHold() } }
            .onEnded { _ in pressing = false; hub.endKillHold() })
        .accessibilityLabel("Kill, hold one second, motors off")
    }
}

struct ScanChip: View {
    enum Tone { case neutral, success, warning, critical }
    var tone: Tone = .neutral
    let text: String

    var body: some View {
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(text).font(.system(size: 13, weight: .medium)).foregroundStyle(DS.ColorToken.textOnScrim).lineLimit(1)
        }
        .padding(.horizontal, 10)
        .frame(height: 28)
        .background(DS.ColorToken.bgScrim.opacity(0.72), in: Capsule())
    }

    private var color: Color {
        switch tone {
        case .neutral: DS.ColorToken.textOnScrim.opacity(0.7)
        case .success: DS.ColorToken.successFg
        case .warning: DS.ColorToken.warningFg
        case .critical: DS.ColorToken.criticalFg
        }
    }
}

struct ScanButtonStyle: ButtonStyle {
    enum Kind { case primary, secondary }
    var kind: Kind = .secondary
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .medium))
            .lineLimit(1)
            .padding(.horizontal, DS.Space.s3)
            .frame(minHeight: DS.Layout.touchTarget)
            .foregroundStyle(kind == .primary ? DS.ColorToken.textOnInverse : DS.ColorToken.textPrimary)
            .background(kind == .primary ? DS.ColorToken.bgInverse : DS.ColorToken.bgRaised, in: Capsule())
            .opacity(enabled ? (configuration.isPressed ? 0.7 : 1) : 0.4)
    }
}

private struct ScanSettings: View {
    @Bindable var scan: ScanController
    @State private var mm = ""

    var body: some View {
        NavigationStack {
            Form {
                Section("Tag") {
                    HStack {
                        Text("Black square, mm")
                        TextField("120", text: $mm).keyboardType(.decimalPad).multilineTextAlignment(.trailing)
                            .onSubmit(apply)
                    }
                    Text("Measure the printed black square edge. Print at 100 % (no fit to page).")
                        .font(.system(size: 12)).foregroundStyle(DS.ColorToken.textSecondary)
                }
                Section("Alignment") {
                    LabeledContent("Method", value: scan.link.align.method ?? "none")
                    LabeledContent("Solve residual", value: cm(scan.link.align.residual_m))
                    LabeledContent("Live residual", value: cm(scan.link.align.live_residual_m))
                    if let i = scan.link.align.icp {
                        LabeledContent("Scan match", value: String(format: "rms %.0f cm, %.0f %% inliers", (i.rms_m ?? 0) * 100, (i.inlier_frac ?? 0) * 100))
                    }
                    Button("Forget alignment", role: .destructive) { scan.link.alignReset() }
                }
                Section("Scan") {
                    LabeledContent("Sent to hub", value: "\(scan.link.sentPoints) pts")
                    LabeledContent("Prior to DimOS", value: "\(scan.link.priorPoints) pts")
                    Button("Clear scan", role: .destructive) { scan.resetScan() }
                }
            }
            .navigationTitle("Scan settings")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear { mm = String(format: "%.0f", scan.tagSize * 1000) }
            .onDisappear(perform: apply)
        }
    }

    private func apply() {
        if let v = Float(mm.replacingOccurrences(of: ",", with: ".")), v >= 40, v <= 300 { scan.tagSize = v / 1000 }
    }

    private func cm(_ v: Double?) -> String { v.map { String(format: "%.1f cm", $0 * 100) } ?? "-" }
}

/// The RealityKit AR view; taps place the pending goal.
private struct ARScanView: UIViewRepresentable {
    let scan: ScanController

    func makeUIView(context: Context) -> ARView {
        let v = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        scan.configure(v)
        v.addGestureRecognizer(UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.tap(_:))))
        return v
    }

    func updateUIView(_ v: ARView, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(scan: scan) }

    final class Coordinator: NSObject {
        let scan: ScanController
        init(scan: ScanController) { self.scan = scan }
        @objc func tap(_ g: UITapGestureRecognizer) { scan.tap(at: g.location(in: g.view)) }
    }
}

/// 1 Align (tag) -> 2 Scan -> 3 Save -> 4 Go. Done steps show a check; the current one is filled.
/// Align is always one tap (re-align); Save opens the map sheet; Go opens the 3D map.
struct ScanSteps: View {
    let step: Int
    let aligned: Bool
    var onAlign: () -> Void
    var onSave: () -> Void
    var onGo: () -> Void

    var body: some View {
        HStack(spacing: DS.Space.s1) {
            pill(1, aligned ? "Re-align" : "Align", act: onAlign)
            chevron
            pill(2, "Scan", act: nil)
            chevron
            pill(3, "Save", act: onSave)
            chevron
            pill(4, "Go", act: aligned ? onGo : nil)
        }
        .padding(3)
        .background(DS.ColorToken.bgScrim.opacity(0.78), in: Capsule())
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Steps, now step \(step) of 4")
    }

    private var chevron: some View {
        Image(systemName: "chevron.compact.right").font(.system(size: 11, weight: .semibold))
            .foregroundStyle(DS.ColorToken.textOnScrim.opacity(0.4)).accessibilityHidden(true)
    }

    @ViewBuilder private func pill(_ n: Int, _ text: String, act: (() -> Void)?) -> some View {
        let done = n < step || (n == 1 && aligned)
        let cur = n == step
        Button { act?() } label: {
            HStack(spacing: 4) {
                if done && !cur {
                    Image(systemName: "checkmark").font(.system(size: 10, weight: .bold))
                } else {
                    Text("\(n)").font(.system(size: 11, weight: .bold).monospacedDigit())
                }
                Text(text).font(.system(size: 13, weight: .semibold)).lineLimit(1).fixedSize()
            }
            .foregroundStyle(cur ? DS.ColorToken.textOnInverse
                             : done ? DS.ColorToken.successFg : DS.ColorToken.textOnScrim.opacity(0.75))
            .padding(.horizontal, 10)
            .frame(maxWidth: .infinity, minHeight: 36)
            .background(cur ? DS.ColorToken.bgInverse : .clear, in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(act == nil)
        .accessibilityLabel("Step \(n), \(text)\(done ? ", done" : "")\(cur ? ", current" : "")")
    }
}
