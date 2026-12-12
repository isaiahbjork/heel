import SceneKit
import SwiftUI
import UIKit

/// What a tap on the Map picked.
enum MapPick: Equatable {
    case place(Place), hit(MemoryHit), viewpoint(Viewpoint), found(AgentEvent.Found)

    var key: String {
        switch self {
        case .place(let p): "place:\(p.name)"
        case .hit(let h): "hit:\(h.frame.raw)"
        case .viewpoint(let v): "vp:\(v.n)"
        case .found: "found"
        }
    }
}

/// The Map's memory + agent layer (SceneKit): tagged places as labelled pins, memory hits as photo pins, agent
/// viewpoints as numbered pins, the found target highlighted with its photo, coverage as a faint floor layer.
/// Pins live in odom (contract positions; M points are converted), coverage in M (same grid frame as the map cloud).
@MainActor final class AgentMapLayer {
    /// Child of the scene root (frame M).
    let mNode = SCNNode()
    /// Child of the scene's odom node.
    let odomNode = SCNNode()
    private let pinsNode = SCNNode()
    private let coverageNode = SCNNode()
    private var pins: [(pick: MapPick, node: SCNNode)] = []
    private var drawnKey = ""
    private var coverageDrawn = -1
    private var coverageGround = Double.nan

    init() {
        mNode.addChildNode(coverageNode)
        odomNode.addChildNode(pinsNode)
        coverageNode.renderingOrder = -1
    }

    // MARK: update

    func update(hub: HubClient, groundOdom: Double, groundM: Double, selected: String?) {
        let a = hub.agent
        updateCoverage(a, groundOdom: groundOdom, groundM: groundM)

        var items: [(MapPick, SIMD2<Double>)] = []
        for p in a.places { if let o = hub.odom(p.p) { items.append((.place(p), o)) } }
        for h in a.hits { if let o = hub.odom(h.p) { items.append((.hit(h), o)) } }
        for v in a.viewpoints { if let o = hub.odom(v.p) { items.append((.viewpoint(v), o)) } }
        if let f = a.found, let o = hub.odom(f.p) { items.append((.found(f), o)) }

        let photos = a.photos
        let key = items.map { pick, o -> String in
            var s = "\(pick.key)@\(Int(o.x * 100)),\(Int(o.y * 100))"
            switch pick {
            case .hit(let h): s += photos.images[h.frame] != nil ? "+" : "-"
            case .found(let f): s += f.frame.map { photos.images[$0] != nil ? "+" : "-" } ?? ""
            case .place(let p): s += ":" + p.name
            default: break
            }
            return s
        }.joined(separator: "|") + "#\(selected ?? "")#\(Int(groundOdom * 100))"
        guard key != drawnKey else { return }
        drawnKey = key

        pinsNode.childNodes.forEach { $0.removeFromParentNode() }
        pins = []
        let y = Float(groundOdom + 0.01)
        for (pick, o) in items {
            let n: SCNNode
            switch pick {
            case .place(let p): n = Self.placePin(p.name)
            case .hit(let h): n = Self.photoPin(photos.image(h.frame), border: Self.ui(Tok.textOnScrim), width: 0.55, pole: 0.7)
            case .viewpoint(let v): n = Self.numberPin(v.n)
            case .found(let f): n = Self.foundPin(photos.image(f.frame))
            }
            n.position = SCNVector3(Float(o.x), y, Float(-o.y))
            if pick.key == selected { n.scale = SCNVector3(1.35, 1.35, 1.35) }
            pinsNode.addChildNode(n)
            pins.append((pick, n))
        }
    }

    private func updateCoverage(_ a: AgentStore, groundOdom: Double, groundM: Double) {
        guard a.showCoverage, let c = a.coverage else {
            coverageNode.isHidden = true
            return
        }
        coverageNode.isHidden = false
        let parent = c.inOdomFrame ? odomNode : mNode
        if coverageNode.parent !== parent { parent.addChildNode(coverageNode) }
        let ground = c.inOdomFrame ? groundOdom : groundM
        if coverageDrawn != a.coverageVersion {
            coverageDrawn = a.coverageVersion
            coverageNode.geometry = Self.coveragePlane(c)
            coverageNode.eulerAngles.x = -.pi / 2
            coverageGround = .nan
        }
        if coverageNode.geometry != nil, !(abs(coverageGround - ground) < 0.01) {
            coverageGround = ground
            let wm = Double(c.w) * c.res, hm = Double(c.h) * c.res
            coverageNode.position = SCNVector3(Float(c.originX + wm / 2), Float(ground + 0.004), Float(-(c.originY + hm / 2)))
        }
    }

    // MARK: picking

    /// Nearest pin to a screen point (within 40 pt of its base or its head), else nil.
    func pick(at s: CGPoint, in v: SCNView) -> MapPick? {
        var best: (MapPick, CGFloat)?
        for (pick, node) in pins {
            var pts = [node.worldPosition]
            if let h = node.childNode(withName: "head", recursively: true) { pts.append(h.worldPosition) }
            for w in pts {
                let p = v.projectPoint(w)
                guard p.z > 0, p.z < 1 else { continue }
                let d = hypot(CGFloat(p.x) - s.x, CGFloat(p.y) - s.y)
                if d < 40, d < (best?.1 ?? .infinity) { best = (pick, d) }
            }
        }
        return best?.0
    }

    // MARK: pins

    static func ui(_ c: Color) -> UIColor {
        UIColor(c).resolvedColor(with: UITraitCollection(userInterfaceStyle: .dark))
    }

    private static func onTop(_ n: SCNNode, order: Int = 12) {
        n.enumerateHierarchy { c, _ in
            c.geometry?.materials.forEach { $0.readsFromDepthBuffer = false; $0.lightingModel = .constant }
            c.renderingOrder = order
        }
    }

    private static func pole(_ h: Float, _ color: UIColor, r: CGFloat = 0.015) -> SCNNode {
        let g = SCNCylinder(radius: r, height: CGFloat(h))
        g.firstMaterial?.diffuse.contents = color
        let n = SCNNode(geometry: g)
        n.position = SCNVector3(0, h / 2, 0)
        return n
    }

    private static func ring(_ r: CGFloat, _ color: UIColor, pipe: CGFloat = 0.02) -> SCNNode {
        let g = SCNTorus(ringRadius: r, pipeRadius: pipe)
        g.firstMaterial?.diffuse.contents = color
        return SCNNode(geometry: g)
    }

    /// A camera-facing image `height` m tall, its bottom at `y`.
    private static func billboard(_ img: UIImage, height: CGFloat, y: Float) -> SCNNode {
        let w = height * img.size.width / max(img.size.height, 1)
        let plane = SCNPlane(width: w, height: height)
        let m = plane.firstMaterial!
        m.diffuse.contents = img
        m.isDoubleSided = true
        m.lightingModel = .constant
        let n = SCNNode(geometry: plane)
        n.name = "head"
        n.position = SCNVector3(0, y + Float(height / 2), 0)
        let c = SCNBillboardConstraint()
        c.freeAxes = .all
        n.constraints = [c]
        return n
    }

    static func placePin(_ name: String) -> SCNNode {
        let fg = ui(Tok.textOnScrim)
        let n = SCNNode()
        n.addChildNode(ring(0.22, fg))
        n.addChildNode(pole(0.9, fg, r: 0.02))
        n.addChildNode(billboard(labelImage(name, fg: fg, bg: ui(Tok.bgScrim).withAlphaComponent(0.82)), height: 0.32, y: 0.92))
        onTop(n)
        return n
    }

    static func numberPin(_ k: Int) -> SCNNode {
        let c = ui(Tok.thermalMark)
        let n = SCNNode()
        n.addChildNode(ring(0.18, c, pipe: 0.015))
        n.addChildNode(pole(0.5, c))
        n.addChildNode(billboard(numberImage(k, fill: c, fg: ui(Tok.bgScrim)), height: 0.34, y: 0.5))
        onTop(n)
        return n
    }

    static func photoPin(_ img: UIImage?, border: UIColor, width: CGFloat, pole h: Float) -> SCNNode {
        let n = SCNNode()
        n.addChildNode(ring(0.15, border, pipe: 0.012))
        n.addChildNode(pole(h, border))
        let pic = photoImage(img, border: border)
        n.addChildNode(billboard(pic, height: width * 0.75, y: h))
        onTop(n)
        return n
    }

    /// The found target: success colour, bigger photo, a pulsing ring.
    static func foundPin(_ img: UIImage?) -> SCNNode {
        let c = ui(Tok.successFg)
        let n = photoPin(img, border: c, width: 0.9, pole: 1.1)
        let pulse = ring(0.4, c, pipe: 0.03)
        onTop(pulse, order: 13)
        pulse.runAction(.repeatForever(.sequence([
            .scale(to: 1.5, duration: 0.7), .scale(to: 1.0, duration: 0.7),
        ])))
        n.addChildNode(pulse)
        return n
    }

    // MARK: images

    static func labelImage(_ text: String, fg: UIColor, bg: UIColor) -> UIImage {
        let font = UIFont.systemFont(ofSize: 40, weight: .medium)
        let t = text as NSString
        let size = t.size(withAttributes: [.font: font])
        let pad: CGFloat = 22
        let box = CGSize(width: ceil(size.width) + 2 * pad, height: ceil(size.height) + 18)
        return UIGraphicsImageRenderer(size: box).image { _ in
            bg.setFill()
            UIBezierPath(roundedRect: CGRect(origin: .zero, size: box), cornerRadius: box.height / 2).fill()
            t.draw(at: CGPoint(x: pad, y: 9), withAttributes: [.font: font, .foregroundColor: fg])
        }
    }

    static func numberImage(_ k: Int, fill: UIColor, fg: UIColor) -> UIImage {
        let d: CGFloat = 96
        let font = UIFont.monospacedDigitSystemFont(ofSize: 54, weight: .semibold)
        let t = "\(k)" as NSString
        let s = t.size(withAttributes: [.font: font])
        return UIGraphicsImageRenderer(size: CGSize(width: d, height: d)).image { _ in
            fill.setFill()
            UIBezierPath(ovalIn: CGRect(x: 0, y: 0, width: d, height: d)).fill()
            t.draw(at: CGPoint(x: (d - s.width) / 2, y: (d - s.height) / 2), withAttributes: [.font: font, .foregroundColor: fg])
        }
    }

    static func photoImage(_ img: UIImage?, border: UIColor) -> UIImage {
        let box = CGSize(width: 320, height: 240)
        let r = CGRect(origin: .zero, size: box)
        return UIGraphicsImageRenderer(size: box).image { ctx in
            let path = UIBezierPath(roundedRect: r.insetBy(dx: 3, dy: 3), cornerRadius: 22)
            ui(Tok.bgScrim).setFill()
            path.fill()
            if let img {
                ctx.cgContext.saveGState()
                path.addClip()
                let s = max(box.width / img.size.width, box.height / img.size.height)
                let w = img.size.width * s, h = img.size.height * s
                img.draw(in: CGRect(x: (box.width - w) / 2, y: (box.height - h) / 2, width: w, height: h))
                ctx.cgContext.restoreGState()
            }
            border.setStroke()
            path.lineWidth = 6
            path.stroke()
        }
    }

    /// Seen cells as a faint light wash on the floor (unseen clear).
    static func coveragePlane(_ c: Coverage) -> SCNGeometry? {
        var (r, g, b, al): (CGFloat, CGFloat, CGFloat, CGFloat) = (1, 1, 1, 1)
        ui(Tok.textOnScrim).getRed(&r, green: &g, blue: &b, alpha: &al)
        let alpha: CGFloat = 0.16
        // premultiplied RGBA
        let px = c.rgba(seen: (UInt8(r * alpha * 255), UInt8(g * alpha * 255), UInt8(b * alpha * 255), UInt8(alpha * 255)))
        guard let provider = CGDataProvider(data: Data(px) as CFData),
              let cg = CGImage(width: c.w, height: c.h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: c.w * 4,
                               space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        let plane = SCNPlane(width: CGFloat(Double(c.w) * c.res), height: CGFloat(Double(c.h) * c.res))
        let m = plane.firstMaterial!
        m.diffuse.contents = cg
        m.diffuse.magnificationFilter = .nearest
        m.isDoubleSided = true
        m.lightingModel = .constant
        m.writesToDepthBuffer = false
        return plane
    }
}
