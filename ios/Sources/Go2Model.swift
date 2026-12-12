import Foundation
import SceneKit
import SceneKit.ModelIO
import simd

/// The Go2 as a jointed 3D model for the SceneKit views (Drive LiDAR, Map 3D).
///
/// Assets: `Resources/Go2Model/` (copied from `go2hub/web/models/go2/`): one OBJ per body in its own body
/// frame + `go2.mtl`, and `rig.json` = bodies [{name, parent, pos, quat (w,x,y,z), joint, axis}], `joint_order`
/// (Unitree LowState motor order: FR_hip, FR_thigh, FR_calf, FL_.., RR_.., RL_..) and `poses.stand.q` / `poses.lie.q`
/// (rad). Rig frames are MuJoCo: z up, x forward, y left; the hip turns about x, thigh and calf about y.
///
/// Loaded once, off the main thread (`Go2Model.preload()` at launch). Each view's `Go2Dog` gets a `clone()`
/// (geometry and materials shared, nodes per view). `Go2Dog.node` is y-up with its origin at the base (trunk) origin
/// = the hub's `pose` point, facing +x, so it drops into a node placed the way the views place the robot:
/// position (x, z, -y), eulerAngles.y = yaw.
nonisolated struct Go2Rig: Decodable, Sendable {
    struct Body: Decodable, Sendable {
        var name: String
        var parent: String?
        var pos: SIMD3<Float> = .zero
        /// w, x, y, z in the file
        var quat = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var joint: String?
        var axis: SIMD3<Float>?
        var mesh: String?

        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            name = try c.decode(String.self, forKey: .name)
            parent = try? c.decodeIfPresent(String.self, forKey: .parent)
            if let p = try? c.decodeIfPresent([Float].self, forKey: .pos), p.count == 3 { pos = SIMD3(p[0], p[1], p[2]) }
            if let q = try? c.decodeIfPresent([Float].self, forKey: .quat), q.count == 4 {
                quat = simd_normalize(simd_quatf(ix: q[1], iy: q[2], iz: q[3], r: q[0]))
            }
            joint = try? c.decodeIfPresent(String.self, forKey: .joint)
            if let a = try? c.decodeIfPresent([Float].self, forKey: .axis), a.count == 3 { axis = SIMD3(a[0], a[1], a[2]) }
            mesh = try? c.decodeIfPresent(String.self, forKey: .mesh)
        }
        enum K: String, CodingKey { case name, parent, pos, quat, joint, axis, mesh }
    }
    var bodies: [Body]
    var jointOrder: [String]
    var stand: [Double]
    var lie: [Double]

    static let lowStateOrder = ["FR", "FL", "RR", "RL"].flatMap { l in ["hip", "thigh", "calf"].map { "\(l)_\($0)" } }
    /// Unitree's stand / lie targets (unitree_sdk2 go2_stand_example), used only if rig.json lacks them.
    static let fallbackStand = Array(repeating: [0.0, 0.67, -1.3], count: 4).flatMap { $0 }
    static let fallbackLie = Array(repeating: [0.0, 1.36, -2.65], count: 4).flatMap { $0 }

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        bodies = try c.decode([Body].self, forKey: .bodies)
        jointOrder = (try? c.decode([String].self, forKey: .joint_order)) ?? Self.lowStateOrder
        let poses = try? c.decode([String: Pose].self, forKey: .poses)
        stand = poses?["stand"]?.q ?? Self.fallbackStand
        lie = poses?["lie"]?.q ?? Self.fallbackLie
        if jointOrder.count != 12 { jointOrder = Self.lowStateOrder }
        if stand.count != 12 { stand = Self.fallbackStand }
        if lie.count != 12 { lie = Self.fallbackLie }
    }
    struct Pose: Decodable, Sendable { var q: [Double]? }
    enum K: String, CodingKey { case bodies, joint_order, poses }
}

/// The loaded model: y-up root node + its rig. Immutable after load; only ever cloned.
nonisolated final class Go2Template: @unchecked Sendable {
    let node: SCNNode
    let rig: Go2Rig
    init(node: SCNNode, rig: Go2Rig) { self.node = node; self.rig = rig }
}

@MainActor
enum Go2Model {
    private(set) static var template: Go2Template?
    private static var loading = false
    private static var waiting: [() -> Void] = []

    /// Starts the one-time load in the background (call at launch). Safe to call repeatedly.
    static func preload() {
        guard template == nil, !loading else { return }
        loading = true
        let dir = Bundle.main.url(forResource: "rig", withExtension: "json", subdirectory: "Go2Model")?
            .deletingLastPathComponent()
        Task.detached(priority: .utility) {
            let t = Go2Model.load(from: dir)
            await MainActor.run {
                template = t
                loading = false
                let w = waiting
                waiting = []
                w.forEach { $0() }
            }
        }
    }

    /// Runs `f` once the model is loaded (now if it is). Not called if the bundle has no model.
    static func whenLoaded(_ f: @escaping () -> Void) {
        if template != nil { f(); return }
        waiting.append(f)
        preload()
    }

    /// Builds the y-up template: root "go2" -> "zUp" (MuJoCo z-up -> SceneKit y-up) -> base -> legs.
    nonisolated static func load(from dir: URL?) -> Go2Template? {
        guard let dir, let data = try? Data(contentsOf: dir.appendingPathComponent("rig.json")),
              let rig = try? JSONDecoder().decode(Go2Rig.self, from: data) else { return nil }
        let root = SCNNode()
        root.name = "go2"
        let zUp = SCNNode()
        zUp.name = "zUp"
        // MuJoCo (x, y, z) -> SceneKit (x, z, -y): -90 deg about x, the same map the views use for odom points.
        zUp.eulerAngles.x = -.pi / 2
        root.addChildNode(zUp)
        var nodes: [String: SCNNode] = [:]
        for b in rig.bodies {
            let n = SCNNode()
            n.name = b.name
            // The base sits at the pose point (the view places it); children at their rig offsets.
            n.simdPosition = b.parent == nil ? .zero : b.pos
            n.simdOrientation = b.parent == nil ? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) : b.quat
            let file = dir.appendingPathComponent(b.mesh ?? "\(b.name).obj")
            if FileManager.default.fileExists(atPath: file.path) {
                SCNScene(mdlAsset: MDLAsset(url: file)).rootNode.enumerateHierarchy { c, _ in
                    guard let g = c.geometry else { return }
                    let m = SCNNode(geometry: g)
                    m.simdTransform = c.simdWorldTransform
                    g.materials.forEach(tune)
                    n.addChildNode(m)
                }
            }
            nodes[b.name] = n
        }
        for b in rig.bodies {
            guard let n = nodes[b.name] else { continue }
            if let p = b.parent, let pn = nodes[p] { pn.addChildNode(n) } else { zUp.addChildNode(n) }
        }
        return Go2Template(node: root, rig: rig)
    }

    nonisolated static func tune(_ m: SCNMaterial) {
        // Decimated meshes can carry flipped triangles: draw both sides so they never show as holes.
        m.isDoubleSided = true
        m.lightingModel = .blinn
        m.specular.contents = PlatformColor(white: 0.25, alpha: 1)
        m.shininess = 0.25
    }

    /// Key + fill + ambient for a view's scene. Only the dog uses lit materials; points and markers are constant.
    static func addLights(to scene: SCNScene) {
        func light(_ type: SCNLight.LightType, _ intensity: CGFloat, _ euler: SCNVector3 = SCNVector3(0, 0, 0)) {
            let n = SCNNode()
            n.light = SCNLight()
            n.light?.type = type
            n.light?.intensity = intensity
            n.eulerAngles = euler
            scene.rootNode.addChildNode(n)
        }
        light(.ambient, 450)
        light(.directional, 1100, SCNVector3(-1.0, 0.6, 0))
        light(.directional, 450, SCNVector3(-0.5, 0.6 + .pi, 0))
    }
}

#if canImport(UIKit)
import UIKit
typealias PlatformColor = UIColor
#else
import AppKit
typealias PlatformColor = NSColor
#endif

/// One view's dog: a clone of the template plus its joint nodes in LowState order.
/// Until the model has loaded (a fraction of a second after launch) `node` is empty; the legs attach when it arrives.
@MainActor
final class Go2Dog {
    let node = SCNNode()
    private var rig: Go2Rig?
    private var base: SCNNode?
    /// LowState index -> (joint body node, rest orientation, axis)
    private var joints: [(node: SCNNode, rest: simd_quatf, axis: SIMD3<Float>)?] = []
    private var shown: [Double] = []
    private var shownTilt = SIMD2<Double>(0, 0)
    /// Last live pose asked for before the model arrived.
    private var wanted: [Double]?
    /// When the shown joint target last changed: the next move is spread over that gap (dog lowstate ~1 Hz, sims 10 Hz).
    private var lastChange = Date.distantPast

    init() {
        Go2Model.whenLoaded { [weak self] in
            guard let self, let t = Go2Model.template else { return }
            self.attach(t)
        }
    }

    init(template t: Go2Template) { attach(t) }

    var hasModel: Bool { rig != nil }

    private func attach(_ t: Go2Template) {
        guard rig == nil else { return }
        let clone = t.node.clone()
        node.addChildNode(clone)
        rig = t.rig
        base = clone.childNode(withName: "zUp", recursively: false)?.childNodes.first
        joints = t.rig.jointOrder.map { name in
            let bare = name.hasSuffix("_joint") ? String(name.dropLast(6)) : name
            guard let b = t.rig.bodies.first(where: { $0.joint == name || $0.name == name || $0.name == bare }),
                  let n = clone.childNode(withName: b.name, recursively: true) else { return nil }
            let axis = b.axis ?? (b.name.hasSuffix("_hip") ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0))
            return (n, b.quat, simd_normalize(axis))
        }
        apply(wanted ?? t.rig.stand, animated: false)
    }

    /// The hub's state: live joints when fresh, else the stand pose (lie pose when the body is down on the floor).
    func update(joints q: [Double]?, age: Double?, bodyHeight: Double?, roll: Double? = nil, pitch: Double? = nil) {
        let live = q.flatMap { $0.count == 12 && (age ?? 0) < 5 ? $0 : nil }
        guard let rig else { wanted = live; return }
        let down = bodyHeight.map { $0 < 0.15 } ?? false
        apply(live ?? (down ? rig.lie : rig.stand), animated: true)
        tilt(roll: roll ?? 0, pitch: pitch ?? 0)
    }

    /// Joint angles (rad) in LowState order. Animated over the time since the previous change (0.1-1.1 s), so legs
    /// glide between ~1 Hz dog readings and track 10 Hz sims closely.
    func apply(_ q: [Double], animated: Bool) {
        guard q.count == joints.count, q.allSatisfy(\.isFinite) else { return }
        if q.count == shown.count, zip(q, shown).allSatisfy({ abs($0 - $1) < 0.002 }) { return }
        shown = q
        let now = Date()
        let gap = min(max(now.timeIntervalSince(lastChange), 0.1), 1.1)
        lastChange = now
        SCNTransaction.begin()
        SCNTransaction.animationDuration = animated ? gap : 0
        SCNTransaction.animationTimingFunction = CAMediaTimingFunction(name: .linear)
        for (i, j) in joints.enumerated() {
            guard let j else { continue }
            j.node.simdOrientation = j.rest * simd_quatf(angle: Float(q[i]), axis: j.axis)
        }
        SCNTransaction.commit()
    }

    /// Body roll / pitch (rad, state.rpy) about the body's x / y axes.
    func tilt(roll: Double, pitch: Double) {
        guard let base, SIMD2(roll, pitch) != shownTilt, roll.isFinite, pitch.isFinite else { return }
        shownTilt = SIMD2(roll, pitch)
        SCNTransaction.begin()
        SCNTransaction.animationDuration = 0.15
        base.simdOrientation = simd_quatf(angle: Float(pitch), axis: SIMD3(0, 1, 0))
            * simd_quatf(angle: Float(roll), axis: SIMD3(1, 0, 0))
        SCNTransaction.commit()
    }
}
