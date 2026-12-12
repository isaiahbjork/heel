// Offscreen render of the Go2 model (Sources/Go2Model.swift) on the Mac, no Simulator: tests/go2model_render.sh
// Places the dog the way LidarView/SpaceView do: node at odom (x, z, -y), eulerAngles.y = yaw, floor at z - base_z.
import AppKit
import SceneKit

let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[1]), out = URL(fileURLWithPath: args[2])
let t0 = Date()
guard let t = Go2Model.load(from: dir) else { print("FAIL load"); exit(1) }
print(String(format: "load %.0f ms, %d bodies", Date().timeIntervalSince(t0) * 1000, t.rig.bodies.count))
// Template is static-loaded from the app bundle in the app; here inject by loading directly.
let dog = Go2Dog(template: t)
print("model:", dog.hasModel)

let scene = SCNScene()
Go2Model.addLights(to: scene)
let robot = SCNNode()
scene.rootNode.addChildNode(robot)
robot.addChildNode(dog.node)
let floor = SCNNode(geometry: SCNPlane(width: 3, height: 3))
floor.geometry?.firstMaterial?.diffuse.contents = NSColor(white: 0.18, alpha: 1)
floor.eulerAngles.x = -.pi / 2
scene.rootNode.addChildNode(floor)
let grid = SCNNode()
for i in -6...6 {
    for horiz in [true, false] {
        let b = SCNBox(width: horiz ? 3 : 0.004, height: 0.001, length: horiz ? 0.004 : 3, chamferRadius: 0)
        b.firstMaterial?.diffuse.contents = NSColor(white: 0.4, alpha: 1); b.firstMaterial?.lightingModel = .constant
        let n = SCNNode(geometry: b); n.position = horiz ? SCNVector3(0, 0.001, CGFloat(i) * 0.25) : SCNVector3(CGFloat(i) * 0.25, 0.001, 0)
        grid.addChildNode(n)
    }
}
scene.rootNode.addChildNode(grid)
// +x marker (odom forward) and +y marker (odom left = SceneKit -z)
for (p, c) in [(SCNVector3(1.2, 0.01, 0), NSColor.red), (SCNVector3(0, 0.01, -1.2), NSColor.green)] {
    let s = SCNNode(geometry: SCNSphere(radius: 0.04)); s.geometry?.firstMaterial?.diffuse.contents = c
    s.geometry?.firstMaterial?.lightingModel = .constant; s.position = p; scene.rootNode.addChildNode(s)
}
let cam = SCNNode(); cam.camera = SCNCamera(); cam.camera?.fieldOfView = 40; cam.camera?.zNear = 0.01
scene.rootNode.addChildNode(cam)
scene.background.contents = NSColor(red: 0.07, green: 0.08, blue: 0.09, alpha: 1)

let r = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
r.scene = scene
r.pointOfView = cam
func shot(_ name: String, q: [Double], baseZ: Double, yaw: Double, eye: SCNVector3) {
    dog.apply(q, animated: false)
    robot.position = SCNVector3(0, CGFloat(baseZ), 0)  // pose z = base origin above the floor (floor at 0)
    robot.eulerAngles.y = CGFloat(yaw)
    cam.position = eye
    cam.look(at: SCNVector3(0, 0.15, 0), up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
    let img = r.snapshot(atTime: 0, with: CGSize(width: 900, height: 600), antialiasingMode: .multisampling4X)
    let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
    try! rep.representation(using: .png, properties: [:])!.write(to: out.appendingPathComponent(name + ".png"))
    print("wrote", name)
}
let stand = t.rig.stand, lie = t.rig.lie
let poses = ((try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("rig.json")))) as? [String: Any])?["poses"] as? [String: [String: Any]]
let standZ = poses?["stand"]?["base_z"] as? Double ?? 0.27, lieZ = poses?["lie"]?["base_z"] as? Double ?? 0.08
print("base_z stand", standZ, "lie", lieZ)
// Bent knees / crouch: thigh 1.0, calf -2.0; left legs only lifted hip to show abduction sign.
let bent = [0.0, 1.0, -2.0, 0.0, 1.0, -2.0, 0.0, 1.0, -2.0, 0.0, 1.0, -2.0]
let hips = [-0.4, 0.67, -1.3, 0.4, 0.67, -1.3, 0.0, 0.67, -1.3, 0.0, 0.67, -1.3]
let side = SCNVector3(0.3, 0.35, 1.6)   // looking from odom -y (right side), dog facing +x (screen right)
let q34 = SCNVector3(1.2, 0.7, 1.2)
let front = SCNVector3(1.6, 0.25, 0)
shot("stand_side", q: stand, baseZ: standZ, yaw: 0, eye: side)
shot("stand_34", q: stand, baseZ: standZ, yaw: 0, eye: q34)
shot("bent_side", q: bent, baseZ: 0.2, yaw: 0, eye: side)
shot("lie_side", q: lie, baseZ: lieZ, yaw: 0, eye: side)
shot("hips_front", q: hips, baseZ: standZ, yaw: 0, eye: front)
shot("stand_yaw90_34", q: stand, baseZ: standZ, yaw: .pi / 2, eye: q34)
