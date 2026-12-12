import CoreVideo
import Vision
import SwiftUI
import simd

/// Simulator / no-LiDAR stand-in for the AR view: top-down map around the dog (odom), DimOS's path, the fake
/// phone, the pending goal. A tap places the pending goal exactly like a tap on the AR ground would.
struct FakeScanMap: View {
    let scan: ScanController
    let hub: HubClient
    private let ppm: Double = 48  // points per metre

    var body: some View {
        GeometryReader { geo in
            let size = geo.size
            let centre = scan.link.dogPose.map { SIMD2($0.x, $0.y) } ?? .zero
            Canvas { ctx, _ in
                func pt(_ p: SIMD2<Double>) -> CGPoint {
                    CGPoint(x: size.width / 2 + (p.x - centre.x) * ppm, y: size.height * 0.45 - (p.y - centre.y) * ppm)
                }
                // 1 m grid
                var grid = Path()
                for i in -12...12 {
                    let gx = (centre.x).rounded() + Double(i), gy = (centre.y).rounded() + Double(i)
                    grid.move(to: pt(SIMD2(gx, centre.y - 12))); grid.addLine(to: pt(SIMD2(gx, centre.y + 12)))
                    grid.move(to: pt(SIMD2(centre.x - 12, gy))); grid.addLine(to: pt(SIMD2(centre.x + 12, gy)))
                }
                ctx.stroke(grid, with: .color(DS.ColorToken.borderHairline), lineWidth: 1)
                if scan.link.path.count > 1 {
                    var p = Path()
                    p.addLines(scan.link.path.map(pt))
                    ctx.stroke(p, with: .color(DS.ColorToken.thermalMark), lineWidth: 3)
                }
                if let d = scan.link.dogPose {
                    let c = pt(SIMD2(d.x, d.y))
                    let r = 0.4 * ppm
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)),
                             with: .color(DS.ColorToken.successFg.opacity(0.35)))
                    var h = Path()
                    h.move(to: c)
                    h.addLine(to: pt(SIMD2(d.x + 0.5 * cos(d.w), d.y + 0.5 * sin(d.w))))
                    ctx.stroke(h, with: .color(DS.ColorToken.successFg), lineWidth: 3)
                }
                if let me = scan.phoneOdom() {
                    let c = pt(me)
                    ctx.fill(Path(roundedRect: CGRect(x: c.x - 7, y: c.y - 11, width: 14, height: 22), cornerRadius: 3),
                             with: .color(DS.ColorToken.textPrimary))
                }
                if let g = scan.pendingOdom() {
                    let c = pt(g)
                    ctx.stroke(Path(ellipseIn: CGRect(x: c.x - 10, y: c.y - 10, width: 20, height: 20)),
                               with: .color(DS.ColorToken.warningFg), lineWidth: 3)
                }
                if let g = hub.shownGoal {
                    let c = pt(g)
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - 6, y: c.y - 6, width: 12, height: 12)), with: .color(DS.ColorToken.thermalMark))
                }
            }
            .background(DS.ColorToken.bgCanvas)
            .contentShape(Rectangle())
            .onTapGesture { p in
                guard scan.link.align.ok else { return }
                scan.fakeTap(odom: SIMD2(centre.x + (p.x - size.width / 2) / ppm, centre.y - (p.y - size.height * 0.45) / ppm))
            }
            .overlay(alignment: .center) {
                if scan.link.dogPose == nil {
                    Text("Simulator: no camera. Waiting for the hub's dog pose.")
                        .font(.system(size: 13)).foregroundStyle(DS.ColorToken.textSecondary)
                }
            }
        }
    }
}

/// GO2SCANTEST=tag: renders tag36h11 id 0 into a synthetic camera frame at a known pose, runs the detector,
/// prints the corner error. Runs in the Simulator (Vision works there).
nonisolated enum TagSelfTest {
    static func run() {
        let W = 1920, H = 1440
        let K = simd_float3x3(rows: [SIMD3(1400, 0, 960), SIMD3(0, 1400, 720), SIMD3(0, 0, 1)])
        var results: [String] = []
        for (tilt, yaw, dist) in [(Float(0.7), Float(0.4), Float(1.4)), (0.35, -2.2, 2.2), (1.0, 3.0, 1.0)] {
            // tag pose in the CV camera: tilted toward the camera, rotated in plane by yaw
            let Rx = simd_float3x3(rows: [SIMD3(1, 0, 0), SIMD3(0, cos(tilt), -sin(tilt)), SIMD3(0, sin(tilt), cos(tilt))])
            let Rz = simd_float3x3(rows: [SIMD3(cos(yaw), -sin(yaw), 0), SIMD3(sin(yaw), cos(yaw), 0), SIMD3(0, 0, 1)])
            let flip = simd_float3x3(diagonal: SIMD3(1, -1, -1))  // printed face toward the camera, top up in the image
            let R = flip * Rx * Rz
            let t = SIMD3<Float>(0.08, -0.05, dist)
            let size: Float = 0.12
            guard let pb = render(W: W, H: H, K: K, R: R, t: t, size: size) else { results.append("render failed"); continue }
            let depthBuf = depthBuffer(K: K, R: R, t: t, W: W, H: H)
            if let s2 = TagDetector.detect(pixelBuffer: pb, intrinsics: K, camera: matrix_identity_float4x4, depth: depthBuf, tagSize: size) {
                results.append(String(format: "  with LiDAR depth: %@", report(s2, R: R, t: t, size: size)))
            }
            guard let s = TagDetector.detect(pixelBuffer: pb, intrinsics: K, camera: matrix_identity_float4x4, depth: nil, tagSize: size) else {
                results.append(String(format: "tilt %.2f yaw %.2f d %.1f: NOT FOUND", tilt, yaw, dist) + " " + diagnose(pb, K: K, R: R, t: t, size: size))
                continue
            }
            results.append(String(format: "tilt %.2f yaw %.2f d %.1f: ", tilt, yaw, dist) + report(s, R: R, t: t, size: size))
        }
        for r in results { print("TAGTEST", r) }
    }

    /// Corner / centre / heading error of a sighting against the rendered truth (what the hub uses).
    static func report(_ s: TagDetector.Sighting, R: simd_float3x3, t: SIMD3<Float>, size: Float) -> String {
        let h = size / 2
        let truth = [SIMD2(-h, h), SIMD2(h, h), SIMD2(h, -h), SIMD2(-h, -h)].map { p -> SIMD3<Float> in
            let c = R * SIMD3(p.x, p.y, 0) + t
            return SIMD3(c.x, -c.y, -c.z)  // ARKit camera = world here
        }
        let err = zip(s.corners, truth).map { simd_distance($0, $1) }.max() ?? 1
        func centre(_ c: [SIMD3<Float>]) -> SIMD3<Float> { (c[0] + c[1] + c[2] + c[3]) / 4 }
        func head(_ c: [SIMD3<Float>]) -> SIMD3<Float> { simd_normalize((c[0] + c[1]) / 2 - (c[2] + c[3]) / 2) }
        let ang = acos(max(-1, min(1, simd_dot(head(s.corners), head(truth))))) * 180 / .pi
        let K = simd_float3x3(rows: [SIMD3(1400, 0, 960), SIMD3(0, 1400, 720), SIMD3(0, 0, 1)])
        let tpx = [SIMD2(-h, h), SIMD2(h, h), SIMD2(h, -h), SIMD2(-h, -h)].map { p -> SIMD2<Float> in
            let c = K * (R * SIMD3(p.x, p.y, 0) + t); return SIMD2(c.x / c.z, c.y / c.z)
        }
        let pxe = zip(s.pixelCorners, tpx).map { String(format: "%.1f", simd_distance($0, $1)) }.joined(separator: "/")
        return String(format: "corner err %.1f mm, centre err %.1f mm, HEAD axis err %.2f deg, px err %@",
                      err * 1000, simd_distance(centre(s.corners), centre(truth)) * 1000, ang, pxe)
    }

    /// 256 x 192 depth (z, metres) of the tag's plane, like ARKit's sceneDepth.
    static func depthBuffer(K: simd_float3x3, R: simd_float3x3, t: SIMD3<Float>, W: Int, H: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, 256, 192, kCVPixelFormatType_DepthFloat32, nil, &pb) == kCVReturnSuccess, let pb else { return nil }
        let n = R.columns.2, Ki = K.inverse
        CVPixelBufferLockBaseAddress(pb, [])
        let b = CVPixelBufferGetBaseAddress(pb)!
        let rb = CVPixelBufferGetBytesPerRow(pb)
        for y in 0..<192 {
            let row = b.advanced(by: y * rb).assumingMemoryBound(to: Float32.self)
            for x in 0..<256 {
                let r = Ki * SIMD3((Float(x) + 0.5) * Float(W) / 256, (Float(y) + 0.5) * Float(H) / 192, 1)
                row[x] = simd_dot(n, t) / simd_dot(n, r)  // r.z == 1, so the ray scale is the depth
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        return pb
    }

    /// Why a render was not found: Vision quads vs the truth, and decode on the true quad.
    static func diagnose(_ pb: CVPixelBuffer, K: simd_float3x3, R: simd_float3x3, t: SIMD3<Float>, size: Float) -> String {
        let req = VNDetectRectanglesRequest()
        req.minimumAspectRatio = 0.3; req.maximumAspectRatio = 1.0; req.minimumSize = 0.03
        req.maximumObservations = 8; req.quadratureTolerance = 40; req.minimumConfidence = 0.4
        try? VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up, options: [:]).perform([req])
        let W = Float(CVPixelBufferGetWidth(pb)), H = Float(CVPixelBufferGetHeight(pb))
        let quads = (req.results ?? []).map { o in
            [o.topLeft, o.topRight, o.bottomRight, o.bottomLeft].map { SIMD2(Float($0.x) * W, (1 - Float($0.y)) * H) }
        }
        let h = size / 2
        let truth = [SIMD2(-h, h), SIMD2(h, h), SIMD2(h, -h), SIMD2(-h, -h)].map { p -> SIMD2<Float> in
            let c = K * (R * SIMD3(p.x, p.y, 0) + t)
            return SIMD2(c.x / c.z, c.y / c.z)
        }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let luma = Luma(pb)!
        let dec = TagDetector.decode(quad: truth, inset: 0, luma: luma) != nil
        var ins: [String] = []
        for q in quads {
            for inset in stride(from: Float(0), through: 0.2, by: 0.02) {
                if let (pr, sq) = TagDetector.decode(quad: q, inset: inset, luma: luma) {
                    let ps = TagDetector.pose(corners: pr, square: sq, K: K, camera: matrix_identity_float4x4, depth: nil, W: W, H: H, size: size)
                    ins.append(String(format: "inset %.2f pose %@ c0 (%.0f,%.0f)", inset, ps == nil ? "nil" : "ok", pr[0].x, pr[0].y))
                }
            }
        }
        let q = quads.map { $0.map { "(\(Int($0.x)),\(Int($0.y)))" }.joined() }.joined(separator: " | ")
        return "vision \(quads.count): \(q); truth \(truth.map { "(\(Int($0.x)),\(Int($0.y)))" }.joined()); decode(truth) \(dec); \(ins.joined(separator: ", "))"
    }

    /// 420f buffer; luma = the tag (10 x 10 cells incl. white margin) where it projects, mid grey elsewhere.
    static func render(W: Int, H: Int, K: simd_float3x3, R: simd_float3x3, t: SIMD3<Float>, size: Float) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
        guard CVPixelBufferCreate(nil, W, H, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, attrs, &pb) == kCVReturnSuccess,
              let pb else { return nil }
        // plane (tag metres) -> pixel homography: K [r1 r2 t]
        let Hm = K * simd_float3x3(R.columns.0, R.columns.1, t)
        let Hi = Hm.inverse
        let cell = size / 8
        var bits = [[Bool]](repeating: [Bool](repeating: false, count: 10), count: 10)  // true = black
        for r in 0..<10 { for c in 0..<10 {
            if r == 0 || c == 0 || r == 9 || c == 9 { bits[r][c] = false }
            else if r == 1 || c == 1 || r == 8 || c == 8 { bits[r][c] = true }
            else { bits[r][c] = TagDetector.pattern[r - 2][c - 2] }
        } }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let y = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!.assumingMemoryBound(to: UInt8.self)
        let ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for v in 0..<H { for u in 0..<W {
            let q = Hi * SIMD3(Float(u) + 0.5, Float(v) + 0.5, 1)
            let px = q.x / q.z, py = q.y / q.z  // tag plane, y toward the printed top
            let c = Int(((px + 5 * cell) / cell).rounded(.down)), r = Int(((5 * cell - py) / cell).rounded(.down))
            var val: UInt8 = 128
            if r >= 0, c >= 0, r < 10, c < 10 { val = bits[r][c] ? 25 : 230 }
            y[v * ys + u] = val
        } }
        let uv = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!.assumingMemoryBound(to: UInt8.self)
        memset(uv, 128, CVPixelBufferGetBytesPerRowOfPlane(pb, 1) * CVPixelBufferGetHeightOfPlane(pb, 1))
        return pb
    }
}
