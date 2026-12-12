import SceneKit
import SwiftUI
import UIKit

/// Map (3D): the merged site map as a 3D model you can orbit, with the dog's live LiDAR, the dog, DimOS's path
/// and goal. Tap the ground anywhere to drop a pin, then Go here; hold to send at once. No camera needed: it works
/// wherever the dog is, as long as the dog is placed in the map.
/// Contracts: "Merged site map" (state.map, GET /map/cloud, relocalize) and "DimOS lifecycle" in docs/PROTOCOL.md.
struct SpaceView: View {
    @Environment(HubClient.self) private var hub
    @State private var cloud = MapCloudStore()
    @State private var placing = false
    @State private var tagOpen = false

    var body: some View {
        ModeScaffold(title: "Map") {
            VStack(spacing: DS.Space.s3) {
                DimosLine(showOffline: true, modeSwitch: true)
                if hub.isConnected {
                    if tagOpen {
                        TagSpotControl(openBinding: $tagOpen).frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        HStack(spacing: DS.Space.s2) { DriverChip(sticks: false); Spacer(minLength: 0); TagSpotControl(openBinding: $tagOpen) }
                    }
                    AskBar()
                }
                if hub.isConnected, let m = hub.state.map, !m.localized {
                    PlaceDogCard(map: m, cloud: cloud, placing: $placing)
                }
                SpacePanel(cloud: cloud)
            }
        }
        .task(id: hub.address) { await cloud.run(hub) }
        .task(id: hub.address) {
            // Memory layer: places once (then on state.memory.places changes), coverage every ~8 s while shown.
            hub.agent.refreshPlaces(force: true)
            while !Task.isCancelled {
                if hub.isConnected, hub.agent.memory != nil { hub.agent.refreshCoverage() }
                try? await Task.sleep(for: .seconds(2))
            }
        }
        .onAppear {
            hub.onMessage["map_status"] = { [weak cloud] d in cloud?.apply(status: d) }
            if ProcessInfo.processInfo.environment["GO2SPACETEST"] == "place" { placing = true }
        }
        #if GO2SCAN
        .fullScreenCover(isPresented: $placing) {
            ScanModeView(hub: hub, placeMap: hub.state.map?.name ?? "", onDone: { placing = false })
                .bottomBar { SafetyBar().padding(.horizontal, DS.Space.s4).padding(.bottom, DS.Space.s2) }
                .environment(hub)
        }
        #endif
    }
}

/// The dog is not placed in the loaded map: tag (primary) or dog LiDAR.
private struct PlaceDogCard: View {
    @Environment(HubClient.self) private var hub
    let map: RobotState.MapSummary
    let cloud: MapCloudStore
    @Binding var placing: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s3) {
            HStack(spacing: DS.Space.s2) {
                Circle().fill(Tok.warningFg).frame(width: 8, height: 8)
                Text("Dog not placed in \(map.name ?? "this map")").font(TypeScale.label).foregroundStyle(Tok.textPrimary)
            }
            Text(cloud.reason ?? "The map is loaded, but the dog's position in it is unknown. Goals wait until it is placed.")
                .font(TypeScale.caption).foregroundStyle(Tok.textSecondary).fixedSize(horizontal: false, vertical: true)
            Button { placing = true } label: {
                Label("Place dog: point at the tag for 2 s", systemImage: "viewfinder")
                    .font(TypeScale.heading).frame(maxWidth: .infinity)
            }
            .buttonStyle(PillButtonStyle(kind: .primary, height: 52))
            .disabled(tagBlocker != nil)
            if let b = tagBlocker { Text(b).font(TypeScale.caption).foregroundStyle(Tok.textSecondary) }
            Button {
                cloud.reason = "Matching the dog's LiDAR against the map…"
                hub.relocalizeByLidar()
            } label: {
                Text("Place by dog LiDAR").frame(maxWidth: .infinity)
            }
            .buttonStyle(PillButtonStyle(kind: .secondary, height: 44))
        }
        .padding(DS.Space.s4)
        .glassCard()
    }

    /// Why the tag route can't work for this map on this phone, or nil.
    private var tagBlocker: String? {
        #if GO2SCAN
        guard let n = map.name else { return "No saved map loaded." }
        if !map.hasPhoneFrame { return "This map was saved without the phone aligned: use the dog's LiDAR." }
        if !ARWorldStore.has(n) { return "This phone has no AR world for \(n): use the dog's LiDAR." }
        return nil
        #else
        return "Scan isn't in this build."
        #endif
    }
}

// MARK: - map cloud from the hub

/// GET /map/cloud, refetched when the hub's map version or name changes (at most every 2 s) and every 10 s for the
/// dog's growing live layer.
@MainActor @Observable
final class MapCloudStore {
    private(set) var geometry: SCNGeometry?
    private(set) var count = 0
    private(set) var layers = (base: 0, past: 0, live: 0)
    /// Floor height in M (from the hub; else the low end of the map points).
    private(set) var groundZ: Double?
    /// Map centre in M (xy) and radius, to frame the camera when the dog is not placed.
    private(set) var centre = SIMD2<Double>(0, 0)
    private(set) var radius = 5.0
    private(set) var version = -1
    /// Ramp height span of the map (the live LiDAR overlay uses the same, so colours agree).
    private(set) var span: Float = 1.5
    private(set) var error: String?
    /// The hub's latest relocalization reason (map_status), shown on the place card.
    var reason: String?

    @ObservationIgnored private var fetchedKey = ""
    @ObservationIgnored private var fetchedAt = Date.distantPast

    func apply(status d: Data) {
        struct S: Decodable { var localized: Bool?; var reason: String?; var method: String? }
        guard let s = try? JSONDecoder().decode(S.self, from: d) else { return }
        reason = s.localized == true ? nil : s.reason
    }

    func run(_ hub: HubClient) async {
        while !Task.isCancelled {
            if let a = hub.address, hub.isConnected {
                let m = hub.state.map
                let key = "\(m?.name ?? "-")/\(m?.version ?? -1)/\(m?.localized ?? false)"
                let age = Date().timeIntervalSince(fetchedAt)
                if (key != fetchedKey && age > 2) || age > 10 {
                    fetchedKey = key
                    fetchedAt = Date()
                    await fetch(a)
                }
            }
            try? await Task.sleep(for: .milliseconds(500))
        }
    }

    private func fetch(_ a: HubAddress) async {
        guard let url = a.url("http", "/map/cloud?max=80000") else { return }
        do {
            let (data, resp) = try await URLSession.shared.data(from: url)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { error = "This hub has no 3D map endpoint (update the hub)"; return }
            guard let parsed = await Task.detached(priority: .userInitiated, operation: { MapCloud.parse(data) }).value else {
                error = "Map data unreadable"; return
            }
            geometry = parsed.geometry()
            count = parsed.count
            layers = parsed.layers
            groundZ = parsed.groundZ
            centre = parsed.centre
            radius = parsed.radius
            version = parsed.version
            span = parsed.span
            error = nil
        } catch {
            self.error = "Map: \(error.localizedDescription)"
        }
    }
}

/// One `GET /map/cloud` answer, parsed off the main thread. Points stay in M; SceneKit gets (x, z, -y).
nonisolated struct MapCloud: Sendable {
    var vertices: [SCNVector3]
    var colors: [SIMD4<Float>]
    var layers: (base: Int, past: Int, live: Int)
    var groundZ: Double?
    var centre: SIMD2<Double>
    var radius: Double
    var version: Int
    /// Height range (m over the floor) the ramp spans; the live LiDAR overlay uses the same.
    var span: Float
    var count: Int { vertices.count }

    static func parse(_ data: Data) -> MapCloud? {
        struct J: Decodable {
            struct L: Decodable { var base = 0, past = 0, live = 0 }
            var version: Int?
            var count: Int
            var layers: L?
            var ground_z: Double?
            var data: String
            var layer: String
        }
        guard let j = try? JSONDecoder().decode(J.self, from: data),
              let raw = Data(base64Encoded: j.data), let lay = Data(base64Encoded: j.layer),
              raw.count >= j.count * 6, lay.count >= j.count else { return nil }
        var xyz = [SIMD3<Float>]()
        xyz.reserveCapacity(j.count)
        raw.withUnsafeBytes { b in
            for i in 0..<j.count {
                let o = i * 6
                xyz.append(SIMD3(LidarFrame.half(b.loadUnaligned(fromByteOffset: o, as: UInt16.self)),
                                 LidarFrame.half(b.loadUnaligned(fromByteOffset: o + 2, as: UInt16.self)),
                                 LidarFrame.half(b.loadUnaligned(fromByteOffset: o + 4, as: UInt16.self))))
            }
        }
        // Same look as the Drive LiDAR view: one point per 10 cm voxel (live > past > phone scan), isolated voxels
        // dropped (speckle), fixed-size screen points, viridis by height over the floor.
        let kept = MapCloud.thin(xyz, lay, voxel: 0.10)
        let zs = kept.map { xyz[$0].z }.sorted()
        let lo = zs.isEmpty ? 0 : zs[Int(Double(zs.count - 1) * 0.03)]
        let hi = zs.isEmpty ? 1 : zs[Int(Double(zs.count - 1) * 0.98)]
        let ground = j.ground_z ?? Double(lo)
        let span = max(hi - Float(ground), 0.6)
        var verts = [SCNVector3](), cols = [SIMD4<Float>]()
        verts.reserveCapacity(kept.count); cols.reserveCapacity(kept.count)
        var sx = 0.0, sy = 0.0
        for i in kept {
            let p = xyz[i]
            verts.append(SCNVector3(p.x, p.z, -p.y))
            cols.append(MapLook.color(above: p.z - Float(ground), span: span, phone: lay[i] == 0))
            sx += Double(p.x); sy += Double(p.y)
        }
        let n = Double(max(verts.count, 1))
        let c = SIMD2(sx / n, sy / n)
        let r = verts.isEmpty ? 5 : verts.map { hypot(Double($0.x) - c.x, Double(-$0.z) - c.y) }.sorted()[Int(Double(verts.count - 1) * 0.9)]
        let L = j.layers ?? J.L()
        return MapCloud(vertices: verts, colors: cols, layers: (L.base, L.past, L.live), groundZ: ground,
                        centre: c, radius: max(r, 2), version: j.version ?? 0, span: span)
    }

    /// Indices kept: one point per `voxel` cube (the dog's layers win over the phone scan), and only voxels with at
    /// least 2 occupied neighbours among their 26 (single stray returns are what reads as speckle).
    static func thin(_ xyz: [SIMD3<Float>], _ lay: Data, voxel: Float) -> [Int] {
        func key(_ x: Int, _ y: Int, _ z: Int) -> Int64 {
            (Int64(x + 1 << 20) << 42) | (Int64(y + 1 << 20) << 21) | Int64(z + 1 << 20)
        }
        var cell = [Int64: Int]()
        cell.reserveCapacity(xyz.count)
        var cells = [(Int, Int, Int)]()
        for (i, p) in xyz.enumerated() where p.x.isFinite && p.y.isFinite && p.z.isFinite {
            let v = (Int((p.x / voxel).rounded(.down)), Int((p.y / voxel).rounded(.down)), Int((p.z / voxel).rounded(.down)))
            let k = key(v.0, v.1, v.2)
            if let j = cell[k] {
                if lay[i] > lay[j] { cell[k] = i }  // 2 dog now > 1 dog earlier > 0 phone scan
            } else {
                cell[k] = i
                cells.append(v)
            }
        }
        var out = [Int]()
        out.reserveCapacity(cells.count)
        for v in cells {
            var nb = 0
            search: for dx in -1...1 { for dy in -1...1 { for dz in -1...1 where dx != 0 || dy != 0 || dz != 0 {
                if cell[key(v.0 + dx, v.1 + dy, v.2 + dz)] != nil { nb += 1; if nb >= 2 { break search } }
            } } }
            if nb >= 2, let i = cell[key(v.0, v.1, v.2)] { out.append(i) }
        }
        return out
    }

    /// Fixed screen-size points, as the Drive LiDAR view draws them.
    func geometry() -> SCNGeometry {
        let vsrc = SCNGeometrySource(vertices: vertices)
        let cdata = colors.withUnsafeBufferPointer { Data(buffer: $0) }
        let csrc = SCNGeometrySource(data: cdata, semantic: .color, vectorCount: colors.count,
                                     usesFloatComponents: true, componentsPerVector: 4,
                                     bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                     dataStride: MemoryLayout<SIMD4<Float>>.stride)
        let el = SCNGeometryElement(indices: (0..<Int32(vertices.count)).map { $0 }, primitiveType: .point)
        el.pointSize = MapLook.pointSize
        el.minimumPointScreenSpaceRadius = 1
        el.maximumPointScreenSpaceRadius = MapLook.pointSize
        let g = SCNGeometry(sources: [vsrc, csrc], elements: [el])
        let m = SCNMaterial()
        m.lightingModel = .constant
        g.materials = [m]
        return g
    }
}

/// The Map's colours: the Drive LiDAR view's viridis height ramp (HeightRamp) for the dog's LiDAR, the same ramp
/// pulled toward sand for the phone scan, so the layers stay apart but read the same way (low dark, high bright).
nonisolated enum MapLook {
    static let pointSize: CGFloat = 3.5
    // design-ok: 3D scene color (sand tint for the phone-scan layer)
    static let sand = SIMD4<Float>(0.80, 0.55, 0.30, 1)

    static func color(above: Float, span: Float, phone: Bool) -> SIMD4<Float> {
        let c = HeightRamp.color(max(above, 0) / span)
        return phone ? c + (sand - c) * 0.5 : c
    }
}

// MARK: - 3D panel

struct SpacePanel: View {
    @Environment(HubClient.self) private var hub
    let cloud: MapCloudStore
    /// Unconfirmed goal in M.
    @State private var pin: SIMD2<Double>?
    @State private var note: (text: String, at: Date)?
    @State private var recenter = 0
    /// Tapped memory / agent pin (place, photo hit, viewpoint, found).
    @State private var picked: MapPick?

    var body: some View {
        ZStack {
            Tok.bgScrim
            SpaceScene(hub: hub, cloud: cloud, pin: pin, recenterToken: recenter,
                       onTap: { p in picked = nil; drop(p) }, onHold: { p in Task { await send(p) } },
                       selected: picked?.key, onPick: { p in pin = nil; picked = p; UISelectionFeedbackGenerator().selectionChanged() })
            overlays
        }
        .clipShape(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous)
            .strokeBorder(Tok.borderHairline.opacity(0.5), lineWidth: 1))
        .environment(\.colorScheme, .dark)  // the scene sits on a scrim in both themes
        .onChange(of: hub.dimosStatus.goal) { _, g in if g != nil { pin = nil } }
        // Found: highlight it and show its photo + Go here.
        .onChange(of: hub.agent.found) { _, f in if let f { pin = nil; picked = .found(f) } }
        .onChange(of: hub.agent.places) { _, ps in
            if case .place(let p) = picked { picked = ps.first { $0.name == p.name }.map { .place($0) } }
        }
        .task {
            // GO2SPACETEST=pin: drop a pin 5 m ahead, 1.5 m left of the dog; =go: then Go here (Simulator tests)
            let t = ProcessInfo.processInfo.environment["GO2SPACETEST"]
            guard t == "pin" || t == "go" else { return }
            try? await Task.sleep(for: .seconds(4))
            let p = hub.state.pose
            guard let T = hub.mapFromOdom else { print("SPACETEST not placed"); return }
            pin = SpaceMath.mFromOdom(SIMD2(p.x + 5 * cos(p.yaw) - 1.5 * sin(p.yaw), p.y + 5 * sin(p.yaw) + 1.5 * cos(p.yaw)), T)
            print("SPACETEST pin M", pin.map { "\($0)" } ?? "-")
            guard t == "go" else { return }
            try? await Task.sleep(for: .seconds(2))
            await send(pin)
            try? await Task.sleep(for: .seconds(2))
            print("SPACETEST goal", hub.shownGoal.map { "\($0)" } ?? "-", "dimos", hub.dimosStatusWord, "path", hub.dimosStatus.path.count)
        }
    }

    private var overlays: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { ctx in
            VStack(spacing: DS.Space.s2) {
                HStack(alignment: .top) {
                    ScrimChip(dot: false, text: hint(now: ctx.date))
                    Spacer(minLength: 0)
                    legend
                }
                Spacer(minLength: 0)
                if let picked { pickCard(picked) }
                if let pin {
                    HStack(spacing: DS.Space.s2) {
                        Text(distanceText(pin)).font(TypeScale.label).foregroundStyle(Tok.textOnScrim)
                        Spacer(minLength: 0)
                        Button("Clear") { self.pin = nil }.buttonStyle(PillButtonStyle(kind: .secondary, height: 36))
                        Button("Go here") { Task { await send(pin); self.pin = nil } }
                            .buttonStyle(PillButtonStyle(kind: .primary, height: 36))
                    }
                    .padding(.leading, DS.Space.s4)
                    .padding(.trailing, DS.Space.s1 + 2)
                    .frame(minHeight: 48)
                    .glassPanel(Capsule())
                }
                HStack(spacing: DS.Space.s1) {
                    Spacer(minLength: 0)
                    if hub.agent.memory != nil || hub.agent.coverage != nil {
                        Button { hub.agent.showCoverage.toggle(); hub.agent.refreshCoverage(every: 0) } label: {
                            Image(systemName: hub.agent.showCoverage ? "eye.square.fill" : "eye.square")
                                .font(.system(size: 17, weight: .medium))
                                .foregroundStyle(Tok.textPrimary)
                                .frame(width: 40, height: 40)
                                .glassPanel(Circle(), interactive: true)
                                .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(hub.agent.showCoverage ? "Hide the seen area" : "Show the seen area")
                    }
                    Button { recenter += 1 } label: {
                        Image(systemName: "location.viewfinder")
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(Tok.textPrimary)
                            .frame(width: 40, height: 40)
                            .glassPanel(Circle(), interactive: true)
                            .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Recentre on the dog")
                }
            }
            .padding(DS.Space.s2)
        }
    }

    private var legend: some View {
        VStack(alignment: .trailing, spacing: 2) {
            if cloud.layers.base > 0 { key("Phone scan", Color(red: 0.62, green: 0.56, blue: 0.42)) }  // design-ok: matches MapLook sand
            key("Dog LiDAR", Color(red: 0.13, green: 0.57, blue: 0.55))  // design-ok: matches HeightRamp mid
            if hub.dimosOn { key("Path", Tok.thermalMark) }
            if !hub.agent.places.isEmpty { key("Places", Tok.textOnScrim) }
            if !hub.agent.viewpoints.isEmpty { key("Agent viewpoints", Tok.thermalMark) }
            if hub.agent.found != nil { key("Found", Tok.successFg) }
            if hub.agent.showCoverage, hub.agent.coverage != nil { key("Seen", Tok.textOnScrim.opacity(0.35)) }
        }
        .padding(.horizontal, DS.Space.s2).padding(.vertical, DS.Space.s1 + 2)
        .background(Tok.bgScrim.opacity(0.72), in: RoundedRectangle(cornerRadius: DS.Radius.sm, style: .continuous))
        .accessibilityHidden(true)
    }

    @ViewBuilder private func pickCard(_ p: MapPick) -> some View {
        let close = { picked = nil }
        switch p {
        case .place(let pl):
            PhotoGoCard(title: pl.name, subtitle: "Tagged place", photo: pl.photo, target: pl.p, photoSize: 76,
                        extra: ("Untag", { hub.agent.untag(pl.name); picked = nil }), onClose: close)
        case .hit(let h):
            PhotoGoCard(title: hub.agent.hitsQuery ?? "Seen here", subtitle: "Where the dog took this photo", photo: h.frame,
                        target: h.p, photoSize: 76, extra: ("Clear hits", { hub.agent.clearHits(); picked = nil }), onClose: close)
        case .viewpoint(let v):
            PhotoGoCard(title: "Viewpoint \(v.n)", subtitle: "Planned by the agent", showPhoto: false, target: v.p, onClose: close)
        case .found(let f):
            PhotoGoCard(title: "Found", subtitle: hub.agent.taskText, photo: f.frame, target: f.p, approach: 1.0,
                        tone: .success, photoSize: 96, onClose: close)
        }
    }

    private func key(_ t: String, _ c: Color) -> some View {
        HStack(spacing: DS.Space.s1 + 2) {
            Text(t).font(TypeScale.caption).foregroundStyle(Tok.textOnScrim.opacity(0.85))
            Circle().fill(c).frame(width: 7, height: 7)
        }
    }

    private func hint(now: Date) -> String {
        if let n = note, now.timeIntervalSince(n.at) < 3 { return n.text }
        if let e = cloud.error { return e }
        if !hub.isConnected { return "Not connected" }
        if hub.mapFromOdom == nil { return "Place the dog to send goals" }
        if let ph = hub.state.phone, ph.scanPoints > 0, !ph.aligned {
            return "Your phone scan is not in the map: place the dog (Scan, 1 Align: tag on its back)"
        }
        if cloud.count == 0 && hub.lidarPoints == 0 { return "No map yet: scan, or drive the dog" }
        if !hub.dimosOn { return "Map only: DimOS isn't running" }
        if !hub.agent.places.isEmpty || !hub.agent.hits.isEmpty { return "Tap a pin for its photo, the ground for a goal" }
        return "Tap the ground for a pin, hold to send"
    }

    private func distanceText(_ pinM: SIMD2<Double>) -> String {
        guard let T = hub.mapFromOdom else { return "Goal" }
        let o = SpaceMath.odomFromM(pinM, T)
        let d = hypot(o.x - hub.state.pose.x, o.y - hub.state.pose.y)
        return "Goal \(d.formatted(.number.precision(.fractionLength(1)))) m from the dog"
    }

    private func drop(_ m: SIMD2<Double>?) {
        guard let m else { flash("Tap the ground, below the horizon"); return }
        guard hub.mapFromOdom != nil else { flash("Place the dog in the map first"); return }
        pin = m
        UISelectionFeedbackGenerator().selectionChanged()
    }

    /// Why a goal can't go now, or nil.
    private func why() -> String? {
        if hub.mapFromOdom == nil { return "Place the dog in the map first" }
        if !hub.dimosOn { return hub.dimosNeedsStart ? "Start DimOS first" : "DimOS isn't connected yet" }
        if hub.needsPairing { return "Pair with the hub to send goals" }
        if let c = hub.anotherController, c != "DimOS" { return "\(c) is driving. Take control first" }
        if hub.state.fallen || hub.state.estop { return "Clear the kill or fall first" }
        return nil
    }

    private func send(_ m: SIMD2<Double>?) async {
        guard let m else { flash("Hold on the ground, below the horizon"); return }
        if let w = why() { flash(w); UINotificationFeedbackGenerator().notificationOccurred(.error); return }
        guard let T = hub.mapFromOdom else { return }
        // Control rules v2 R2: the goal itself hands control to DimOS (Drive) or just plans (Plan only).
        // No take_control first: that cancelled DimOS's goal and flapped control on every goal.
        let o = SpaceMath.odomFromM(m, T)
        pin = nil
        hub.sendGoal(x: o.x, y: o.y)
        flash(hub.dimosDryRun ? "Goal sent. Dry run: DimOS plans, the dog stays" : "Goal sent")
    }

    private func flash(_ s: String) { note = (s, Date()) }
}

/// odom <-> M (contract "Merged site map": M = Rz(yaw) * odom + t).
enum SpaceMath {
    static func mFromOdom(_ o: SIMD2<Double>, _ T: RobotState.Pose) -> SIMD2<Double> {
        let c = cos(T.yaw), s = sin(T.yaw)
        return SIMD2(c * o.x - s * o.y + T.x, s * o.x + c * o.y + T.y)
    }

    static func odomFromM(_ m: SIMD2<Double>, _ T: RobotState.Pose) -> SIMD2<Double> {
        let c = cos(T.yaw), s = sin(T.yaw), dx = m.x - T.x, dy = m.y - T.y
        return SIMD2(c * dx + s * dy, -s * dx + c * dy)
    }
}

// MARK: - SceneKit

/// Root = M (z up -> SceneKit y up: (x, z, -y)). `odom` child carries T_M_odom, so the dog, its live LiDAR, the
/// path and the goal are drawn in odom coordinates exactly as the Drive LiDAR view does.
struct SpaceScene: UIViewRepresentable {
    let hub: HubClient
    let cloud: MapCloudStore
    var pin: SIMD2<Double>?
    var recenterToken: Int
    var onTap: (SIMD2<Double>?) -> Void
    var onHold: (SIMD2<Double>?) -> Void
    /// Memory / agent pins (AgentMapLayer): selected pin key, tap on a pin.
    var selected: String? = nil
    var onPick: ((MapPick) -> Void)? = nil

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let c = context.coordinator
        let v = SCNView(frame: .zero)
        v.scene = c.scene
        v.backgroundColor = UIColor(DS.ColorToken.bgScrim)
        v.allowsCameraControl = true
        v.defaultCameraController.interactionMode = .orbitTurntable
        v.defaultCameraController.inertiaEnabled = true
        v.defaultCameraController.maximumVerticalAngle = 89
        v.pointOfView = c.cameraNode
        v.antialiasingMode = .multisampling2X
        v.preferredFramesPerSecond = 30
        let tap = UITapGestureRecognizer(target: c, action: #selector(Coordinator.tap(_:)))
        let hold = UILongPressGestureRecognizer(target: c, action: #selector(Coordinator.hold(_:)))
        hold.minimumPressDuration = 0.45
        hold.allowableMovement = 12
        tap.require(toFail: hold)
        v.addGestureRecognizer(tap)
        v.addGestureRecognizer(hold)
        v.isAccessibilityElement = true
        v.accessibilityLabel = "3D map. Drag to orbit, pinch to zoom. Tap the ground to drop a pin, hold to send a goal."
        c.view = v
        c.hub = hub
        hub.onLidar = { [weak c] f in c?.showLive(f) }
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {
        let c = context.coordinator
        c.parent = self
        hub.onLidar = { [weak c] f in c?.showLive(f) }
        c.update(hub: hub, cloud: cloud, pin: pin)
        if c.recenterToken != recenterToken || !c.framed {
            c.recenterToken = recenterToken
            c.frame(hub: hub, cloud: cloud)
        }
    }

    @MainActor final class Coordinator: NSObject {
        let scene = SCNScene()
        let mapNode = SCNNode()
        let odomNode = SCNNode()
        let liveNode = SCNNode()
        let robotNode = SCNNode()
        let pathNode = SCNNode()
        let goalNode = SCNNode()
        let pinNode = SCNNode()
        let gridNode = SCNNode()
        let cameraNode = SCNNode()
        let agentLayer = AgentMapLayer()
        weak var view: SCNView?
        weak var hub: HubClient?
        var parent: SpaceScene?
        var recenterToken = 0
        var framed = false
        private var cloudVersion: ObjectIdentifier?
        private var drawnPath: [SIMD2<Double>] = []
        private var drawnGround = Double.nan
        private var groundM = 0.0

        override init() {
            super.init()
            let root = scene.rootNode
            [gridNode, mapNode, odomNode, pinNode].forEach(root.addChildNode)
            [liveNode, pathNode, goalNode, robotNode].forEach(odomNode.addChildNode)
            root.addChildNode(agentLayer.mNode)
            odomNode.addChildNode(agentLayer.odomNode)

            let mark = UIColor(DS.ColorToken.thermalMark)
            goalNode.addChildNode(Self.marker(color: mark, solid: true))
            goalNode.isHidden = true
            pinNode.addChildNode(Self.marker(color: UIColor(DS.ColorToken.textOnScrim), solid: false))
            pinNode.isHidden = true

            // The dog: body box, nose cone along +x, a 1 m ring at the feet for scale.
            let body = SCNBox(width: 0.7, height: 0.2, length: 0.31, chamferRadius: 0.05)
            body.firstMaterial?.diffuse.contents = UIColor(DS.ColorToken.textOnScrim)
            body.firstMaterial?.lightingModel = .constant
            let cone = SCNCone(topRadius: 0, bottomRadius: 0.12, height: 0.3)
            cone.firstMaterial?.diffuse.contents = UIColor(DS.ColorToken.criticalFg)
            cone.firstMaterial?.lightingModel = .constant
            let coneNode = SCNNode(geometry: cone)
            coneNode.eulerAngles.z = -.pi / 2
            coneNode.position = SCNVector3(0.5, 0, 0)
            let ring = SCNTorus(ringRadius: 0.5, pipeRadius: 0.012)
            ring.firstMaterial?.diffuse.contents = UIColor(DS.ColorToken.textOnScrim).withAlphaComponent(0.7)
            ring.firstMaterial?.lightingModel = .constant
            let ringNode = SCNNode(geometry: ring)
            ringNode.name = "feet"
            robotNode.addChildNode(SCNNode(geometry: body))
            robotNode.addChildNode(coneNode)
            robotNode.addChildNode(ringNode)

            let cam = SCNCamera()
            cam.zNear = 0.05
            cam.zFar = 300
            cam.fieldOfView = 55
            cameraNode.camera = cam
            root.addChildNode(cameraNode)
        }

        static func marker(color: UIColor, solid: Bool) -> SCNNode {
            let n = SCNNode()
            let ring = SCNTorus(ringRadius: 0.25, pipeRadius: solid ? 0.03 : 0.018)
            ring.firstMaterial?.diffuse.contents = color
            ring.firstMaterial?.lightingModel = .constant
            let pole = SCNCylinder(radius: solid ? 0.025 : 0.015, height: 0.9)
            pole.firstMaterial?.diffuse.contents = color
            pole.firstMaterial?.lightingModel = .constant
            let poleNode = SCNNode(geometry: pole)
            poleNode.position = SCNVector3(0, 0.45, 0)
            let head = SCNSphere(radius: solid ? 0.08 : 0.06)
            head.firstMaterial?.diffuse.contents = color
            head.firstMaterial?.lightingModel = .constant
            let headNode = SCNNode(geometry: head)
            headNode.position = SCNVector3(0, 0.92, 0)
            for c in [SCNNode(geometry: ring), poleNode, headNode] {
                c.geometry?.firstMaterial?.readsFromDepthBuffer = false  // markers stay visible behind walls
                c.renderingOrder = 11
                n.addChildNode(c)
            }
            return n
        }

        func showLive(_ f: LidarFrame) {
            guard let hub, hub.mapFromOdom != nil else { liveNode.geometry = nil; return }
            let ground = Float(hub.groundZ(f))
            let span = parent?.cloud.span ?? 1.5
            let colors = f.vertices.map { MapLook.color(above: Float($0.y) - ground, span: span, phone: false) }  // SceneKit y = odom z
            let lf = LidarFrame(ts: f.ts, vertices: f.vertices, colors: colors, zMin: f.zMin, zMax: f.zMax)
            liveNode.geometry = lf.geometry(pointSize: MapLook.pointSize)
        }

        func update(hub: HubClient, cloud: MapCloudStore, pin: SIMD2<Double>?) {
            if let g = cloud.geometry, cloudVersion != ObjectIdentifier(g) {
                cloudVersion = ObjectIdentifier(g)
                mapNode.geometry = g
            }
            let T = hub.mapFromOdom
            let placed = T != nil
            odomNode.isHidden = !placed
            if let T {
                odomNode.position = SCNVector3(Float(T.x), Float(T.z), Float(-T.y))
                odomNode.eulerAngles.y = Float(T.yaw)
            }
            let p = hub.state.pose
            robotNode.position = SCNVector3(Float(p.x), Float(p.z), Float(-p.y))
            robotNode.eulerAngles.y = Float(p.yaw)
            let groundOdom = hub.groundZ(hub.lidar)
            robotNode.childNode(withName: "feet", recursively: false)?.position = SCNVector3(0, Float(groundOdom - p.z + 0.01), 0)
            groundM = cloud.groundZ ?? (groundOdom + (T?.z ?? 0))
            if !placed, cloud.groundZ == nil { groundM = 0 }
            if gridNode.geometry == nil || abs(Double(gridNode.position.y) - groundM) > 0.02 {
                gridNode.geometry = gridNode.geometry ?? Self.grid(half: 30)
                gridNode.position = SCNVector3(0, Float(groundM), 0)
            }

            let path = hub.dimosOn ? hub.dimosStatus.path : []
            if path != drawnPath || abs(groundOdom - drawnGround) > 0.02 {
                drawnPath = path
                drawnGround = groundOdom
                pathNode.geometry = LidarView.Coordinator.ribbon(path, y: Float(groundOdom + 0.08), width: 0.12)
                if let m = pathNode.geometry?.firstMaterial {
                    m.diffuse.contents = UIColor(DS.ColorToken.thermalMark)
                    m.readsFromDepthBuffer = false  // the route stays visible through floor points and walls
                }
                pathNode.renderingOrder = 10
            }
            if hub.dimosOn, let g = hub.shownGoal {
                goalNode.isHidden = false
                goalNode.position = SCNVector3(Float(g.x), Float(groundOdom + 0.01), Float(-g.y))
            } else {
                goalNode.isHidden = true
            }
            agentLayer.update(hub: hub, groundOdom: groundOdom, groundM: groundM, selected: parent?.selected)
            if let pin {
                pinNode.isHidden = false
                pinNode.position = SCNVector3(Float(pin.x), Float(groundM + 0.01), Float(-pin.y))
            } else {
                pinNode.isHidden = true
            }
        }

        /// Camera high and behind the dog (placed), else over the map's centre.
        func frame(hub: HubClient, cloud: MapCloudStore) {
            let target: SCNVector3
            let eye: SCNVector3
            if let T = hub.mapFromOdom, hub.isConnected {
                let p = hub.state.pose
                let d = SpaceMath.mFromOdom(SIMD2(p.x, p.y), T)
                let yaw = p.yaw + T.yaw
                let back = 7.0, up = 6.0
                target = SCNVector3(Float(d.x + 1.5 * cos(yaw)), Float(groundM), Float(-(d.y + 1.5 * sin(yaw))))
                eye = SCNVector3(Float(d.x - back * cos(yaw)), Float(groundM + up), Float(-(d.y - back * sin(yaw))))
            } else if cloud.count > 0 {
                let c = cloud.centre, r = cloud.radius
                target = SCNVector3(Float(c.x), Float(groundM), Float(-c.y))
                eye = SCNVector3(Float(c.x - r * 1.1), Float(groundM + r * 1.2), Float(-(c.y - r * 0.6)))
            } else {
                return
            }
            framed = true
            cameraNode.position = eye
            cameraNode.look(at: target, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
            view?.pointOfView = cameraNode
            view?.defaultCameraController.target = target
        }

        /// Faint 1 m grid on the floor.
        static func grid(half: Int) -> SCNGeometry {
            var v: [SCNVector3] = []
            for i in -half...half {
                let f = Float(i), h = Float(half)
                v += [SCNVector3(f, 0, -h), SCNVector3(f, 0, h), SCNVector3(-h, 0, f), SCNVector3(h, 0, f)]
            }
            let el = SCNGeometryElement(indices: (0..<Int32(v.count)).map { $0 }, primitiveType: .line)
            let g = SCNGeometry(sources: [SCNGeometrySource(vertices: v)], elements: [el])
            let m = SCNMaterial()
            m.diffuse.contents = UIColor(DS.ColorToken.textOnScrim).withAlphaComponent(0.07)
            m.lightingModel = .constant
            g.materials = [m]
            return g
        }

        /// Screen point -> M (x, y) on the floor plane; nil above the horizon or > 60 m away.
        func groundPoint(_ s: CGPoint) -> SIMD2<Double>? {
            guard let v = view else { return nil }
            let near = v.unprojectPoint(SCNVector3(Float(s.x), Float(s.y), 0))
            let far = v.unprojectPoint(SCNVector3(Float(s.x), Float(s.y), 1))
            let dy = Double(far.y - near.y)
            guard dy < -1e-6 else { return nil }
            let t = (groundM - Double(near.y)) / dy
            guard t > 0 else { return nil }
            let x = Double(near.x) + t * Double(far.x - near.x)
            let z = Double(near.z) + t * Double(far.z - near.z)
            let g = SIMD2(x, -z)
            let cam = SIMD2(Double(near.x), -Double(near.z))
            return simd_distance(g, cam) < 60 ? g : nil
        }

        @objc func tap(_ r: UITapGestureRecognizer) {
            guard let v = view else { return }
            let s = r.location(in: v)
            if let p = agentLayer.pick(at: s, in: v), let onPick = parent?.onPick { onPick(p); return }
            parent?.onTap(groundPoint(s))
        }

        @objc func hold(_ r: UILongPressGestureRecognizer) {
            guard r.state == .began, let v = view else { return }
            parent?.onHold(groundPoint(r.location(in: v)))
        }
    }
}
