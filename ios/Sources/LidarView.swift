import SceneKit
import SwiftUI

/// 3D LiDAR view: points coloured by height, the robot as a heading marker.
/// One finger orbits, two fingers pan, pinch zooms (SceneKit's camera control). Double-tap recentres.
/// Long-press on the floor (large view, DimOS running) sends a navigation goal there; the planner's path
/// is drawn as a ribbon just above the floor, the goal as a ring and pole.
struct LidarView: UIViewRepresentable {
    let hub: HubClient
    /// Bumped by the parent to recentre the camera on the robot.
    var recenterToken: Int
    /// Smaller points in the picture-in-picture.
    var compact: Bool

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView(frame: .zero)
        v.scene = context.coordinator.scene
        // Scrim behind the cloud in both themes: the height ramp needs a dark ground to read.
        v.backgroundColor = UIColor(DS.ColorToken.bgScrim)
        v.allowsCameraControl = !compact
        v.defaultCameraController.interactionMode = .orbitTurntable
        v.defaultCameraController.inertiaEnabled = true
        v.pointOfView = context.coordinator.cameraNode
        v.antialiasingMode = .multisampling2X
        v.preferredFramesPerSecond = 30
        v.isUserInteractionEnabled = !compact
        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.doubleTap))
        tap.numberOfTapsRequired = 2
        v.addGestureRecognizer(tap)
        // Long-press, not tap: a tap is too easy to make while orbiting, and a goal can start the dog walking.
        let hold = UILongPressGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.hold(_:)))
        hold.minimumPressDuration = 0.45
        hold.allowableMovement = 12
        v.addGestureRecognizer(hold)
        context.coordinator.view = v
        context.coordinator.compact = compact
        context.coordinator.hub = hub
        hub.onLidar = { [weak c = context.coordinator] f in c?.show(f) }
        if let f = hub.lidar { context.coordinator.show(f) }
        context.coordinator.recenter(hub.state.pose)
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {
        let c = context.coordinator
        c.setPose(hub.state.pose)
        c.updateNav(hub)
        if c.compact != compact {
            c.compact = compact
            v.allowsCameraControl = !compact
            v.isUserInteractionEnabled = !compact
            if let f = hub.lidar { c.show(f) }
        }
        // The other instance (PiP vs full) may have taken the callback; reclaim it.
        hub.onLidar = { [weak c] f in c?.show(f) }
        if c.recenterToken != recenterToken {
            c.recenterToken = recenterToken
            c.recenter(hub.state.pose)
        }
        if compact { c.recenter(hub.state.pose) } // PiP follows the robot
    }

    final class Coordinator: NSObject {
        let scene = SCNScene()
        let cloudNode = SCNNode()
        let robotNode = SCNNode()
        let cameraNode = SCNNode()
        weak var view: SCNView?
        weak var hub: HubClient?
        var compact = false
        var recenterToken = 0
        private var pose = RobotState.Pose()

        let pathNode = SCNNode()
        let goalNode = SCNNode()
        private var drawnPath: [SIMD2<Double>] = []
        private var drawnGround = Double.nan

        override init() {
            super.init()
            scene.rootNode.addChildNode(cloudNode)
            scene.rootNode.addChildNode(pathNode)

            // Goal: a ring on the floor and a short pole, so it reads from any camera angle.
            let mark = UIColor(DS.ColorToken.thermalMark)
            let gring = SCNTorus(ringRadius: 0.22, pipeRadius: 0.025)
            gring.firstMaterial?.diffuse.contents = mark
            gring.firstMaterial?.lightingModel = .constant
            let pole = SCNCylinder(radius: 0.02, height: 0.6)
            pole.firstMaterial?.diffuse.contents = mark
            pole.firstMaterial?.lightingModel = .constant
            let poleNode = SCNNode(geometry: pole)
            poleNode.position = SCNVector3(0, 0.3, 0)
            goalNode.addChildNode(SCNNode(geometry: gring))
            goalNode.addChildNode(poleNode)
            goalNode.isHidden = true
            scene.rootNode.addChildNode(goalNode)

            // Robot: a body box plus a cone pointing along its heading (+x of the robot).
            let ink = UIColor(DS.ColorToken.textOnScrim)
            let body = SCNBox(width: 0.6, height: 0.18, length: 0.3, chamferRadius: 0.04)
            body.firstMaterial?.diffuse.contents = ink
            body.firstMaterial?.lightingModel = .constant
            let bodyNode = SCNNode(geometry: body)
            bodyNode.position = SCNVector3(0, 0, 0)
            let cone = SCNCone(topRadius: 0, bottomRadius: 0.12, height: 0.3)
            cone.firstMaterial?.diffuse.contents = UIColor(DS.ColorToken.criticalFg)
            cone.firstMaterial?.lightingModel = .constant
            let coneNode = SCNNode(geometry: cone)
            coneNode.eulerAngles.z = -.pi / 2
            coneNode.position = SCNVector3(0.45, 0, 0)
            // Footprint ring, 1 m across, under the body, for scale.
            // Odom z of the floor vs the pose is UNVERIFIED on the real dog (pose z drawn as-is).
            let ring = SCNTorus(ringRadius: 0.5, pipeRadius: 0.008)
            ring.firstMaterial?.diffuse.contents = UIColor(DS.ColorToken.textOnScrim).withAlphaComponent(0.6)
            ring.firstMaterial?.lightingModel = .constant
            robotNode.addChildNode(bodyNode)
            robotNode.addChildNode(coneNode)
            let ringNode = SCNNode(geometry: ring)
            ringNode.position = SCNVector3(0, -0.25, 0)
            robotNode.addChildNode(ringNode)
            scene.rootNode.addChildNode(robotNode)

            let cam = SCNCamera()
            cam.zNear = 0.05
            cam.zFar = 200
            cam.fieldOfView = 60
            cameraNode.camera = cam
            scene.rootNode.addChildNode(cameraNode)
        }

        @MainActor func show(_ f: LidarFrame) {
            cloudNode.geometry = f.geometry(pointSize: compact ? 2 : 4)
        }

        @MainActor func setPose(_ p: RobotState.Pose) {
            pose = p
            robotNode.position = SCNVector3(Float(p.x), Float(p.z), Float(-p.y))
            robotNode.eulerAngles.y = Float(p.yaw)
        }

        /// Camera behind and above the robot, looking past it.
        @MainActor func recenter(_ p: RobotState.Pose) {
            pose = p
            let back = compact ? 4.5 : 6.0, up = compact ? 4.0 : 4.5
            let cx = p.x - back * cos(p.yaw), cy = p.y - back * sin(p.yaw)
            cameraNode.position = SCNVector3(Float(cx), Float(p.z + up), Float(-cy))
            let target = SCNVector3(Float(p.x + 1.5 * cos(p.yaw)), Float(p.z), Float(-(p.y + 1.5 * sin(p.yaw))))
            cameraNode.look(at: target, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
            view?.pointOfView = cameraNode
            view?.defaultCameraController.target = target
        }

        @MainActor @objc func doubleTap() { recenter(pose) }

        /// Floor height in odom z: pose z minus the standing body height when the hub sends it,
        /// else the low end of the LiDAR height range, else 0.3 m under the body.
        @MainActor func groundZ() -> Double {
            if let h = hub?.state.bodyHeight, h > 0.05, h < 0.8 { return pose.z - h }
            if let f = hub?.lidar, f.count > 100 { return Double(f.zMin) }
            return pose.z - 0.3
        }

        /// Screen point to the odom (x, y) where the camera ray meets the floor plane; nil above the horizon or > 30 m.
        @MainActor func groundPoint(_ p: CGPoint) -> SIMD2<Double>? {
            guard let v = view else { return nil }
            let near = v.unprojectPoint(SCNVector3(Float(p.x), Float(p.y), 0))
            let far = v.unprojectPoint(SCNVector3(Float(p.x), Float(p.y), 1))
            let dy = Double(far.y - near.y)
            guard dy < -1e-6 else { return nil }
            let t = (groundZ() - Double(near.y)) / dy
            guard t > 0 else { return nil }
            let sx = Double(near.x) + t * Double(far.x - near.x)
            let sz = Double(near.z) + t * Double(far.z - near.z)
            let g = SIMD2(sx, -sz) // SceneKit (x, z) = odom (x, -y)
            guard hypot(g.x - pose.x, g.y - pose.y) < 30 else { return nil }
            return g
        }

        @MainActor @objc func hold(_ r: UILongPressGestureRecognizer) {
            guard r.state == .began, !compact, let hub, let v = view else { return }
            guard hub.dimosOn, let g = groundPoint(r.location(in: v)) else {
                UINotificationFeedbackGenerator().notificationOccurred(.error)
                return
            }
            hub.sendGoal(x: g.x, y: g.y)
            updateNav(hub)
        }

        /// Path ribbon and goal marker from the hub's latest planner status. Rebuilt only when they change.
        @MainActor func updateNav(_ hub: HubClient) {
            let ground = groundZ()
            let path = hub.dimosOn ? hub.dimosStatus.path : []
            if path != drawnPath || abs(ground - drawnGround) > 0.02 {
                drawnPath = path
                drawnGround = ground
                pathNode.geometry = Self.ribbon(path, y: Float(ground + 0.03), width: compact ? 0.08 : 0.06)
            }
            if hub.dimosOn, let g = hub.shownGoal {
                goalNode.isHidden = false
                goalNode.position = SCNVector3(Float(g.x), Float(ground + 0.01), Float(-g.y))
            } else {
                goalNode.isHidden = true
            }
        }

        /// Flat strip along an odom polyline at SceneKit height y. nil for fewer than 2 points.
        static func ribbon(_ pts: [SIMD2<Double>], y: Float, width: Float) -> SCNGeometry? {
            guard pts.count >= 2 else { return nil }
            var verts: [SCNVector3] = []
            var idx: [UInt32] = []
            let hw = width / 2
            for i in 0..<pts.count {
                let a = pts[max(i - 1, 0)], b = pts[min(i + 1, pts.count - 1)]
                var d = SIMD2<Float>(Float(b.x - a.x), Float(-(b.y - a.y))) // SceneKit (x, z)
                let n = (d.x * d.x + d.y * d.y).squareRoot()
                d = n > 1e-6 ? d / n : SIMD2(1, 0)
                let side = SIMD2<Float>(-d.y, d.x) * hw
                let px = Float(pts[i].x), pz = Float(-pts[i].y)
                verts.append(SCNVector3(px + side.x, y, pz + side.y))
                verts.append(SCNVector3(px - side.x, y, pz - side.y))
                if i > 0 {
                    let k = UInt32(i * 2)
                    idx += [k - 2, k - 1, k, k - 1, k + 1, k]
                }
            }
            let geo = SCNGeometry(sources: [SCNGeometrySource(vertices: verts)],
                                  elements: [SCNGeometryElement(indices: idx, primitiveType: .triangles)])
            let m = SCNMaterial()
            m.diffuse.contents = UIColor(DS.ColorToken.textOnScrim)
            m.lightingModel = .constant
            m.isDoubleSided = true
            geo.firstMaterial = m
            return geo
        }
    }
}
