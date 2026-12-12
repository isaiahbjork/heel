import ARKit
import Foundation
import RealityKit
import simd
import UIKit

/// Runs the AR session (world tracking + LiDAR scene mesh + scene depth), finds the tag, streams pose / tag /
/// mesh points through `ScanLink`, and keeps the AR overlay (dog, planned path, goal) in place with the hub's
/// alignment. Without world tracking (Simulator, phones without LiDAR) it runs a fake phone instead: synthetic
/// pose + tag sightings from the hub's dog pose, so the whole hub path can be exercised with fake data.
@Observable
final class ScanController: NSObject, ARSessionDelegate {
    enum Mode: Equatable { case ar, fake }
    /// Which AR world the session runs in: a new one, a saved one ARKit is still looking for, or a saved one
    /// it has recognised (then the hub may use the map's saved phone frame: tag relocalization).
    enum World: Equatable { case fresh, relocalizing(String), relocalized(String) }

    let link = ScanLink()
    let mode: Mode
    private(set) var tracking = "not_available"
    private(set) var trackingNote: String?
    private(set) var tagDistance: Float?
    private(set) var lastTagSeen: Date?
    /// Tap in the AR view (or the fake map) places this; "Go here" sends it.
    var pendingAR: SIMD3<Float>?
    private(set) var meshVoxels = 0
    private(set) var hasMesh = false
    private(set) var world: World = .fresh
    /// ARFrame.worldMappingStatus: "not_available" | "limited" | "extending" | "mapped".
    private(set) var mappingStatus = "not_available"
    private(set) var worldNote: String?
    var tagSize: Float = UserDefaults.standard.object(forKey: "go2.scan.tagSize") as? Float ?? 0.12 {
        didSet { UserDefaults.standard.set(tagSize, forKey: "go2.scan.tagSize") }
    }
    /// Phone position in AR (latest camera transform).
    private(set) var phoneAR: SIMD3<Float>?
    private(set) var phoneYawAR: Float = 0

    @ObservationIgnored weak var arView: ARView?
    @ObservationIgnored private var tagBusy = false
    @ObservationIgnored private var lastTagRun = Date.distantPast
    @ObservationIgnored private var dirtyMesh: [UUID: ARMeshAnchor] = [:]
    @ObservationIgnored private var voxels = Set<Int64>()
    @ObservationIgnored private var pending: [SIMD3<Float>] = []
    @ObservationIgnored private var loop: Task<Void, Never>?
    @ObservationIgnored private let overlay = Overlay()

    override init() {
        let fakeEnv = ProcessInfo.processInfo.environment["GO2SCANFAKE"] != nil
        mode = (ARWorldTrackingConfiguration.isSupported && !fakeEnv) ? .ar : .fake
        super.init()
    }

    static var hasLiDAR: Bool { ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) }

    func start(hub: HubAddress?, name: String) {
        if let hub {
            link.connect(hub, name: "\(name) scan")
            // a new AR session is a new AR world: an old alignment or scan would put goals in the wrong place
            link.alignReset()
            link.resetScan()
            link.phoneWorld("", relocalized: false)  // not in any saved AR world (yet)
            link.mapList()
        }
        loop?.cancel()
        loop = Task { [weak self] in
            var k = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(100))
                guard let self else { return }
                k += 1
                self.tick(k)
            }
        }
    }

    func stop() {
        loop?.cancel()
        loop = nil
        arView?.session.pause()
        link.disconnect()
    }

    var tagVisible: Bool { lastTagSeen.map { Date().timeIntervalSince($0) < 0.6 } ?? false }

    private func tick(_ k: Int) {
        if mode == .fake { fakeStream(k) }
        if k % 10 == 0 { harvestMesh() }
        flushScan()
        if let v = arView { overlay.update(in: v, link: link, pendingAR: pendingAR) }
    }

    // MARK: AR session

    func configure(_ v: ARView) {
        arView = v
        v.session.delegate = self
        v.automaticallyConfigureSession = false
        runSession(v, worldMap: nil)
    }

    private func runSession(_ v: ARView, worldMap: ARWorldMap?) {
        let c = ARWorldTrackingConfiguration()
        c.initialWorldMap = worldMap
        c.worldAlignment = .gravity
        c.planeDetection = [.horizontal]
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            c.sceneReconstruction = .mesh
            v.debugOptions.insert(.showSceneUnderstanding)  // the scanned mesh, so he sees what is covered
            hasMesh = true
        }
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) { c.frameSemantics.insert(.sceneDepth) }
        v.environment.sceneUnderstanding.options.insert(.occlusion)
        v.session.run(c, options: [.resetTracking, .removeExistingAnchors])
    }

    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        MainActor.assumeIsolated { self.onFrame(frame) }  // ARSession calls its delegate on the main queue
    }

    nonisolated func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        MainActor.assumeIsolated { self.onAnchors(anchors) }
    }

    nonisolated func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        MainActor.assumeIsolated { self.onAnchors(anchors) }
    }

    private func onAnchors(_ anchors: [ARAnchor]) {
        for case let m as ARMeshAnchor in anchors { dirtyMesh[m.identifier] = m }
    }

    private func onFrame(_ f: ARFrame) {
        switch f.worldMappingStatus {
        case .mapped: mappingStatus = "mapped"
        case .extending: mappingStatus = "extending"
        case .limited: mappingStatus = "limited"
        default: mappingStatus = "not_available"
        }
        let cam = f.camera
        switch cam.trackingState {
        case .normal: tracking = "normal"; trackingNote = nil
        case .notAvailable: tracking = "not_available"; trackingNote = "Tracking not available"
        case .limited(let r):
            tracking = "limited"
            switch r {
            case .excessiveMotion: trackingNote = "Move the phone slower"
            case .insufficientFeatures: trackingNote = "Point at textured ground or walls"
            case .initializing: trackingNote = "Starting AR: move the phone slowly"
            case .relocalizing: trackingNote = "Look around to recognise the place"
            @unknown default: trackingNote = "Tracking limited"
            }
        }
        if case .relocalizing(let n) = world, tracking == "normal" { relocalized(n) }
        let m = cam.transform
        phoneAR = SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z)
        phoneYawAR = atan2(-m.columns.2.x, -m.columns.2.z)  // camera looks down -z
        if tracking != "not_available" { link.sendPose(m, tracking: tracking) }
        guard tracking == "normal", !tagBusy, Date().timeIntervalSince(lastTagRun) >= 0.2 else { return }
        lastTagRun = Date()
        tagBusy = true
        let box = FrameBox(pb: f.capturedImage, depth: f.sceneDepth?.depthMap, K: cam.intrinsics, camera: m)
        let size = tagSize
        Task.detached(priority: .userInitiated) {
            let s = TagDetector.detect(pixelBuffer: box.pb, intrinsics: box.K, camera: box.camera, depth: box.depth, tagSize: size)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.tagBusy = false
                guard let s else { return }
                self.lastTagSeen = Date()
                self.tagDistance = s.distance
                self.link.sendTag(s, size: size)
            }
        }
    }

    // MARK: mesh -> points

    /// Mesh vertices of up to 8 changed anchors, 5 cm voxel filter, new voxels queued for the hub.
    private func harvestMesh() {
        // mesh made before ARKit recognised a saved world is in a throwaway frame
        if case .relocalizing = world { return }
        guard !dirtyMesh.isEmpty, voxels.count < 400_000 else { return }
        let batch = Array(dirtyMesh.prefix(8))
        for (id, a) in batch {
            dirtyMesh[id] = nil
            let g = a.geometry.vertices
            guard g.format == .float3 else { continue }
            let base = g.buffer.contents().advanced(by: g.offset)
            let step = max(1, g.count / 6000)
            let T = a.transform
            for i in Swift.stride(from: 0, to: g.count, by: step) {
                let v = base.advanced(by: i * g.stride).assumingMemoryBound(to: Float.self)
                let w = T * SIMD4(v[0], v[1], v[2], 1)
                let key = Self.voxelKey(SIMD3(w.x, w.y, w.z))
                if voxels.insert(key).inserted { pending.append(SIMD3(w.x, w.y, w.z)) }
            }
        }
        meshVoxels = voxels.count
    }

    static func voxelKey(_ p: SIMD3<Float>) -> Int64 {
        let q = (p / 0.05).rounded(.down)
        let x = Int64(q.x) & 0x1FFFFF, y = Int64(q.y) & 0x1FFFFF, z = Int64(q.z) & 0x1FFFFF
        return (x << 42) | (y << 21) | z
    }

    private func flushScan() {
        while !pending.isEmpty {
            let n = min(3000, pending.count)
            guard link.sendScan(Array(pending.prefix(n))) else { return }
            pending.removeFirst(n)
        }
    }

    func resetScan() {
        voxels.removeAll()
        pending.removeAll()
        meshVoxels = 0
        link.resetScan()
    }

    // MARK: saved maps (hub map + this phone's ARWorldMap under the same name)

    /// Saves the hub's merged map (with the current phone<->map frame) and this AR session's ARWorldMap.
    func saveMap(_ name: String) {
        guard ARWorldStore.valid(name) else { return }
        worldNote = nil
        link.mapSave(name)
        guard mode == .ar, let session = arView?.session else {
            try? ARWorldStore.write(Data(), name: name)  // fake phone: its AR frame is fixed
            world = .relocalized(name)
            link.phoneWorld(name, relocalized: true)
            return
        }
        session.getCurrentWorldMap { @Sendable map, err in
            let data = map.flatMap { try? NSKeyedArchiver.archivedData(withRootObject: $0, requiringSecureCoding: true) }
            let why = err?.localizedDescription
            Task { @MainActor [weak self] in
                guard let self else { return }
                guard let data else {
                    self.worldNote = "AR world not saved (\(why ?? "no map yet")). Day 2 then needs Place by dog LiDAR."
                    return
                }
                do {
                    try ARWorldStore.write(data, name: name)
                    self.world = .relocalized(name)  // this session IS that AR world
                    self.link.phoneWorld(name, relocalized: true)
                } catch {
                    self.worldNote = "AR world not saved: \(error.localizedDescription)"
                }
            }
        }
    }

    /// Loads the map on the hub and runs the AR session on its saved ARWorldMap; once ARKit recognises the
    /// place, the hub is told (phone_world) and the next tag sighting places the dog in the map.
    func loadMap(_ name: String) {
        link.mapLoad(name)
        enterSavedWorld(name)
    }

    /// Runs the AR session on the ARWorldMap saved under `name` without reloading the hub's map (the hub already
    /// has it loaded: the 3D map's "Place dog" flow). Once ARKit recognises the place, the next tag sighting places
    /// the dog.
    func enterSavedWorld(_ name: String) {
        worldNote = nil
        pendingAR = nil
        guard mode == .ar, let v = arView else {
            world = ARWorldStore.has(name) ? .relocalized(name) : .fresh
            link.alignReset()
            link.phoneWorld(name, relocalized: ARWorldStore.has(name))
            return
        }
        guard let wm = ARWorldStore.load(name) else {
            world = .fresh
            link.phoneWorld(name, relocalized: false)
            worldNote = "No AR world for \(name) on this phone: use Place by dog LiDAR."
            return
        }
        // a new AR session in the saved world: old alignment and mesh points are in the old frame
        voxels.removeAll()
        pending.removeAll()
        dirtyMesh.removeAll()
        meshVoxels = 0
        link.alignReset()
        link.resetScan()
        link.phoneWorld(name, relocalized: false)
        world = .relocalizing(name)
        runSession(v, worldMap: wm)
    }

    /// Starts an empty map on the hub (M = the dog's odom now).
    func newMap() {
        link.mapNew()
        world = .fresh
        link.phoneWorld("", relocalized: false)
    }

    private func relocalized(_ name: String) {
        world = .relocalized(name)
        // sightings from before relocalization were in a throwaway frame
        link.alignReset()
        link.phoneWorld(name, relocalized: true)
        UINotificationFeedbackGenerator().notificationOccurred(.success)
    }

    // MARK: taps and goals

    func tap(at p: CGPoint) {
        guard let v = arView else { return }
        let hits = v.raycast(from: p, allowing: .estimatedPlane, alignment: .horizontal)
            + v.raycast(from: p, allowing: .estimatedPlane, alignment: .any)
        guard let h = hits.first else { return }
        let t = h.worldTransform.columns.3
        pendingAR = SIMD3(t.x, t.y, t.z)
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    /// Odom goal for the pending tap, or nil without alignment.
    func pendingOdom() -> SIMD2<Double>? {
        guard let p = pendingAR, let a = link.align.align else { return nil }
        let o = a.odom(fromAR: p)
        return SIMD2(o.x, o.y)
    }

    /// Phone position in odom, or nil.
    func phoneOdom() -> SIMD2<Double>? {
        guard let p = phoneAR, let a = link.align.align else { return nil }
        let o = a.odom(fromAR: p)
        return SIMD2(o.x, o.y)
    }

    // MARK: fake phone (Simulator / no LiDAR)

    /// Fixed fake AR <-> odom relation the hub has to recover from the tag.
    static let fakeTruth = Align4(x: 1.5, y: -0.7, z: 0.2, yaw: 0.9)

    private func fakeStream(_ k: Int) {
        tracking = "normal"
        trackingNote = "Simulator: fake phone, tag sightings from the hub's dog pose"
        guard let d = link.dogPose else { return }
        let A = Self.fakeTruth
        // the phone stands 2.5 m behind and 0.8 m left of the dog, 1.4 m up
        let c = cos(d.w), s = sin(d.w)
        let phone = SIMD3(d.x - 2.5 * c - 0.8 * s, d.y - 2.5 * s + 0.8 * c, d.z + 1.1)
        let par = A.ar(fromOdom: phone)
        phoneAR = par
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4(par.x, par.y, par.z, 1)
        link.sendPose(m, tracking: "normal")
        guard k % 2 == 0 else { return }
        let h = Double(tagSize / 2)
        let centre = SIMD3(d.x, d.y, d.z + 0.075)
        let head = SIMD3(c, s, 0) * h, right = SIMD3(s, -c, 0) * h
        let corners = [centre + head - right, centre + head + right, centre - head + right, centre - head - right].map { A.ar(fromOdom: $0) }
        let sight = TagDetector.Sighting(corners: corners, depthErr: 0, pixelCorners: [], distance: 2.6)
        lastTagSeen = Date()
        tagDistance = 2.6
        link.sendTag(sight, size: tagSize)
    }

    /// Fake map tap: an odom ground point -> the same AR pending point the real view would make.
    func fakeTap(odom: SIMD2<Double>) {
        let z = (link.dogPose?.z ?? 0.31) - 0.31
        pendingAR = Self.fakeTruth.ar(fromOdom: SIMD3(odom.x, odom.y, z))
    }
}

/// What the detached tag task needs from an ARFrame (the frame itself must not be retained).
nonisolated private struct FrameBox: @unchecked Sendable {
    let pb: CVPixelBuffer
    let depth: CVPixelBuffer?
    let K: simd_float3x3
    let camera: simd_float4x4
}

/// AR overlay entities: the dog (ring + heading tick), DimOS's path, the pending tap.
@MainActor
final class Overlay {
    private let root = AnchorEntity(world: .zero)
    private let dog = Entity()
    private let pathRoot = Entity()
    private let pending: ModelEntity
    private var attached = false
    private var lastPath: [SIMD2<Double>] = []
    private var lastAlign: Align4?

    init() {
        let ring = ModelEntity(mesh: .generatePlane(width: 0.8, depth: 0.8, cornerRadius: 0.4),
                               materials: [UnlitMaterial(color: UIColor(DS.ColorToken.successFg).withAlphaComponent(0.45))])
        let tick = ModelEntity(mesh: .generateBox(size: SIMD3(0.45, 0.02, 0.06)),
                               materials: [UnlitMaterial(color: UIColor(DS.ColorToken.successFg))])
        tick.position = SIMD3(0.25, 0.01, 0)
        dog.addChild(ring)
        dog.addChild(tick)
        pending = ModelEntity(mesh: .generatePlane(width: 0.36, depth: 0.36, cornerRadius: 0.18),
                              materials: [UnlitMaterial(color: UIColor(DS.ColorToken.warningFg).withAlphaComponent(0.85))])
        root.addChild(dog)
        root.addChild(pathRoot)
        root.addChild(pending)
    }

    func update(in v: ARView, link: ScanLink, pendingAR: SIMD3<Float>?) {
        if !attached { v.scene.addAnchor(root); attached = true }
        pending.isEnabled = pendingAR != nil
        if let p = pendingAR { pending.position = p }
        guard let a = link.align.align, let d = link.dogPose else {
            dog.isEnabled = false
            pathRoot.isEnabled = false
            return
        }
        let ground = d.z - 0.31
        dog.isEnabled = true
        dog.position = a.ar(fromOdom: SIMD3(d.x, d.y, ground + 0.02))
        dog.orientation = simd_quatf(angle: a.arYaw(fromOdomYaw: d.w), axis: SIMD3(0, 1, 0))
        pathRoot.isEnabled = !link.path.isEmpty
        guard link.path != lastPath || a != lastAlign else { return }
        lastPath = link.path
        lastAlign = a
        pathRoot.children.removeAll()
        var last: SIMD2<Double>?
        let mat = UnlitMaterial(color: UIColor(DS.ColorToken.thermalMark).withAlphaComponent(0.9))
        let mesh = MeshResource.generateSphere(radius: 0.05)
        for p in link.path where last.map({ simd_distance($0, p) >= 0.25 }) ?? true {
            last = p
            let e = ModelEntity(mesh: mesh, materials: [mat])
            e.position = a.ar(fromOdom: SIMD3(p.x, p.y, ground + 0.05))
            pathRoot.addChild(e)
        }
    }
}
