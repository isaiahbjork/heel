import CoreVideo
import Foundation
import simd
import Vision

/// Finds the AprilTag tag36h11 id 0 (the one printed for the dog's back) in an ARKit camera frame and returns
/// its four corners in the AR world. No AprilTag library: Vision finds quads, we sample the 8 x 8 cell grid,
/// match id 0's bit pattern in 4 rotations (<= 2 bits off), refine the edges to sub-pixel lines, then get the
/// pose from the homography + intrinsics.
/// Corners come back as printed: top-left, top-right, bottom-right, bottom-left (top = the HEAD edge).
nonisolated enum TagDetector {
    static let unit: [SIMD2<Float>] = [SIMD2(0, 0), SIMD2(1, 0), SIMD2(1, 1), SIMD2(0, 1)]
    struct Sighting: Sendable {
        var corners: [SIMD3<Float>]  // AR world, TL TR BR BL of the black square
        var depthErr: Float?  // LiDAR depth at the centre minus the tag-pose depth (m), before the scale fix
        var pixelCorners: [SIMD2<Float>]  // captured-image pixels, for the overlay
        var distance: Float
    }

    /// tag36h11 id 0, the 6 x 6 data cells, true = black. From AprilRobotics/apriltag-imgs tag36_11_00000.png.
    static let pattern: [[Bool]] = [
        "..#.#.", "#...#.", "#..###", ".#.###", "#.#..#", "###.##",
    ].map { $0.map { $0 == "#" } }

    static func detect(pixelBuffer pb: CVPixelBuffer, intrinsics K: simd_float3x3, camera: simd_float4x4,
                       depth: CVPixelBuffer?, tagSize: Float) -> Sighting? {
        let req = VNDetectRectanglesRequest()
        req.minimumAspectRatio = 0.3  // a square seen at an angle
        req.maximumAspectRatio = 1.0
        req.minimumSize = 0.03
        req.maximumObservations = 8
        req.quadratureTolerance = 40
        req.minimumConfidence = 0.4
        let handler = VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up, options: [:])
        guard (try? handler.perform([req])) != nil, let obs = req.results, !obs.isEmpty else { return nil }
        let W = Float(CVPixelBufferGetWidth(pb)), H = Float(CVPixelBufferGetHeight(pb))
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let luma = Luma(pb) else { return nil }
        for o in obs {
            // Vision: normalised, origin bottom-left -> pixels, origin top-left
            let q = [o.topLeft, o.topRight, o.bottomRight, o.bottomLeft].map { SIMD2(Float($0.x) * W, (1 - Float($0.y)) * H) }
            // Vision's quad is the black square, the white margin / paper edge, or a bit off: from each guessed
            // inset, snap the 4 edges to the white->black border first, then decode on the snapped square.
            var tried: [[SIMD2<Float>]] = []
            for inset in stride(from: Float(0), through: 0.27, by: 0.03) {
                guard let G = Homography.solve(from: unit, to: q) else { break }
                let guess = [SIMD2(inset, inset), SIMD2(1 - inset, inset), SIMD2(1 - inset, 1 - inset), SIMD2(inset, 1 - inset)]
                    .map { Homography.apply(G, $0) }
                guard let Hg = Homography.solve(from: unit, to: guess), let snapped = refine(Hg, luma: luma, band: 0.15) else { continue }
                if tried.contains(where: { zip($0, snapped).allSatisfy { simd_distance($0, $1) < 1.5 } }) { continue }
                tried.append(snapped)
                guard let (printed, square) = decode(quad: snapped, inset: 0, luma: luma) else { continue }
                if let s = pose(corners: printed, square: square, K: K, camera: camera, depth: depth, W: W, H: H, size: tagSize) {
                    return s
                }
            }
        }
        return nil
    }

    // MARK: decode

    /// Returns the black-square corners in printed order (pixels, edge-refined) when the quad holds id 0.
    /// `inset` = where the black square sits inside the quad, in quad units (0 = the quad is the black square).
    static func decode(quad q: [SIMD2<Float>], inset a: Float, luma: Luma) -> ([SIMD2<Float>], [SIMD2<Float>])? {
        guard let G = Homography.solve(from: [SIMD2(0, 0), SIMD2(1, 0), SIMD2(1, 1), SIMD2(0, 1)], to: q) else { return nil }
        let black0 = [SIMD2(a, a), SIMD2(1 - a, a), SIMD2(1 - a, 1 - a), SIMD2(a, 1 - a)].map { Homography.apply(G, $0) }
        guard let Hb = Homography.solve(from: [SIMD2(0, 0), SIMD2(1, 0), SIMD2(1, 1), SIMD2(0, 1)], to: black0) else { return nil }
        func sample(_ c: Float, _ r: Float) -> Float { luma.mean(at: Homography.apply(Hb, SIMD2((c + 0.5) / 8, (r + 0.5) / 8))) }
        var ring: [Float] = []
        for i in 0..<8 {
            ring += [sample(Float(i), 0), sample(Float(i), 7)]
            if i > 0 && i < 7 { ring += [sample(0, Float(i)), sample(7, Float(i))] }
        }
        var white: [Float] = []  // half a cell outside the black square
        for i in 0..<8 {
            let c = Float(i)
            white += [sample(c, -0.75), sample(c, 7.75), sample(-0.75, c), sample(7.75, c)]
        }
        let black = ring.reduce(0, +) / Float(ring.count)
        let whiteRef = white.sorted()[white.count / 2]
        guard whiteRef - black > 25 else { return nil }
        let thr = (black + whiteRef) / 2
        guard ring.filter({ $0 < thr }).count >= 25 else { return nil }
        var grid = [[Bool]](repeating: [Bool](repeating: false, count: 6), count: 6)
        for r in 0..<6 { for c in 0..<6 { grid[r][c] = sample(Float(1 + c), Float(1 + r)) < thr } }
        // observed == rotCW^k(pattern): printed corner i sits at observed corner (i + k) % 4
        var p = pattern
        for k in 0..<4 {
            var diff = 0
            for r in 0..<6 { for c in 0..<6 where grid[r][c] != p[r][c] { diff += 1 } }
            if diff <= 2 {
                let sq = refine(Hb, luma: luma, band: 0.08) ?? black0
                return ((0..<4).map { sq[($0 + k) % 4] }, sq)
            }
            p = rotCW(p)
        }
        return nil
    }

    /// Sub-pixel black-square corners: find the white->black crossing across each edge at 9 places, fit a line
    /// per edge, intersect neighbours. Order as Hb's unit square (TL, TR, BR, BL as observed).
    static func refine(_ Hb: simd_float3x3, luma: Luma, band: Float) -> [SIMD2<Float>]? {
        // edge k: point on edge at s, inward normal in unit coords
        let edges: [(SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)] = [
            (SIMD2(0, 0), SIMD2(1, 0), SIMD2(0, 1)),  // top: v = 0, inward +v
            (SIMD2(1, 0), SIMD2(0, 1), SIMD2(-1, 0)),  // right: u = 1, inward -u
            (SIMD2(1, 1), SIMD2(-1, 0), SIMD2(0, -1)),  // bottom
            (SIMD2(0, 1), SIMD2(0, -1), SIMD2(1, 0)),  // left
        ]
        let steps = 48
        var lines: [(SIMD2<Float>, SIMD2<Float>)] = []  // point, direction (pixels)
        for (o, d, n) in edges {
            var pts: [SIMD2<Float>] = []
            // stay inside the outer black ring (1/8 of the side) so data cells don't make false edges
            for s in stride(from: Float(0.2), through: 0.8, by: 0.075) {
                let base = o + d * s
                let offs = (0...steps).map { -band + Float($0) * (band + 0.06) / Float(steps) }
                let vals = offs.map { luma.bilinear(at: Homography.apply(Hb, base + n * $0)) }
                guard let mx = vals.max(), let mn = vals.min(), mx - mn > 40 else { continue }
                let thr = (mx + mn) / 2
                // the LAST white -> black crossing going inward: the tag border (a paper edge, if any, comes first)
                var hit: Float?
                for j in 1..<vals.count where vals[j - 1] >= thr && vals[j] < thr {
                    let f = (vals[j - 1] - thr) / max(1e-3, vals[j - 1] - vals[j])
                    hit = offs[j - 1] + f * (offs[j] - offs[j - 1])
                }
                if let h = hit { pts.append(Homography.apply(Hb, base + n * h)) }
            }
            guard pts.count >= 4 else { return nil }
            let m = pts.reduce(.zero, +) / Float(pts.count)
            var sxx: Float = 0, sxy: Float = 0, syy: Float = 0
            for p in pts { let q = p - m; sxx += q.x * q.x; sxy += q.x * q.y; syy += q.y * q.y }
            let ang = 0.5 * atan2(2 * sxy, sxx - syy)
            lines.append((m, SIMD2(cos(ang), sin(ang))))
        }
        func meet(_ a: (SIMD2<Float>, SIMD2<Float>), _ b: (SIMD2<Float>, SIMD2<Float>)) -> SIMD2<Float>? {
            let den = a.1.x * b.1.y - a.1.y * b.1.x
            guard abs(den) > 1e-4 else { return nil }
            let w = b.0 - a.0
            let t = (w.x * b.1.y - w.y * b.1.x) / den
            return a.0 + a.1 * t
        }
        guard let tl = meet(lines[3], lines[0]), let tr = meet(lines[0], lines[1]),
              let br = meet(lines[1], lines[2]), let bl = meet(lines[2], lines[3]) else { return nil }
        return [tl, tr, br, bl]
    }

    static func rotCW(_ m: [[Bool]]) -> [[Bool]] {
        let n = m.count
        return (0..<n).map { r in (0..<n).map { c in m[n - 1 - c][r] } }
    }

    // MARK: pose

    static func pose(corners px: [SIMD2<Float>], square: [SIMD2<Float>], K: simd_float3x3, camera: simd_float4x4,
                     depth: CVPixelBuffer?, W: Float, H: Float, size s: Float) -> Sighting? {
        let h = s / 2
        let plane = [SIMD2(-h, h), SIMD2(h, h), SIMD2(h, -h), SIMD2(-h, -h)]  // TL TR BR BL, y toward HEAD
        guard let Hm = Homography.solve(from: plane, to: px) else { return nil }
        let Ki = K.inverse
        let h1 = Ki * Hm.columns.0, h2 = Ki * Hm.columns.1, h3 = Ki * Hm.columns.2
        var lam = 2 / (simd_length(h1) + simd_length(h2))
        if (lam * h3).z < 0 { lam = -lam }
        var r1 = simd_normalize(lam * h1)
        var r2 = lam * h2
        r2 = simd_normalize(r2 - simd_dot(r2, r1) * r1)
        let r3 = simd_cross(r1, r2)
        r1 = simd_cross(r2, r3)
        let t = lam * h3  // CV camera: x right, y down, z forward
        guard t.z > 0.15, t.z < 6 else { return nil }
        let R = simd_float3x3(r1, r2, r3)
        // LiDAR depth at the tag centre fixes the scale (corner error of a pixel is a few % of range on a
        // 12 cm tag); only when it roughly agrees, so a depth hole or the dog's edge can't throw it off.
        var derr: Float?
        if let d = depth {
            let centre = (px[0] + px[1] + px[2] + px[3]) / 4
            if let z = depthAt(d, u: centre.x / W, v: centre.y / H) { derr = z - t.z }
        }
        let scale: Float = derr.map { abs($0) < 0.25 * t.z ? (t.z + $0) / t.z : 1 } ?? 1
        var cam: [SIMD3<Float>] = plane.map { p in (R * SIMD3(p.x, p.y, 0) + t) * scale }
        // Better with depth: the tag plane from LiDAR points inside the tag, corners = pixel rays hitting that
        // plane. Pixel rays are exact, so the HEAD axis no longer depends on the homography's tilt estimate.
        if let d = depth, let viaDepth = depthCorners(px, Ki: Ki, depth: d, W: W, H: H),
           abs(simd_dot(simd_normalize(simd_cross(viaDepth[1] - viaDepth[0], viaDepth[3] - viaDepth[0])), r3)) > 0.9,
           abs(simd_distance(viaDepth[0], viaDepth[1]) - s) < 0.25 * s {
            cam = viaDepth
        }
        let world: [SIMD3<Float>] = cam.map { c in
            let ar = SIMD4(c.x, -c.y, -c.z, 1)  // ARKit camera: y up, z back
            let w = camera * ar
            return SIMD3(w.x, w.y, w.z)
        }
        return Sighting(corners: world, depthErr: derr, pixelCorners: px, distance: simd_length(t) * scale)
    }

    /// Corners (CV camera) from the LiDAR plane: depth at the centre and 4 points 35 % of the way to the corners.
    static func depthCorners(_ px: [SIMD2<Float>], Ki: simd_float3x3, depth d: CVPixelBuffer, W: Float, H: Float) -> [SIMD3<Float>]? {
        let c = (px[0] + px[1] + px[2] + px[3]) / 4
        var pts: [SIMD3<Float>] = []
        for q in [c] + px.map({ c + ($0 - c) * 0.35 }) {
            guard let z = depthAt(d, u: q.x / W, v: q.y / H) else { continue }
            let r = Ki * SIMD3(q.x, q.y, 1)
            pts.append(r / r.z * z)
        }
        guard pts.count == 5 else { return nil }
        var n = simd_cross(pts[3] - pts[1], pts[4] - pts[2])  // diagonals TL->BR x TR->BL
        guard simd_length(n) > 1e-6 else { return nil }
        n = simd_normalize(n)
        if simd_dot(n, pts[0]) > 0 { n = -n }  // face the camera
        let p0 = pts.reduce(.zero, +) / 5
        return px.map { q in
            let r = Ki * SIMD3(q.x, q.y, 1)
            return r * (simd_dot(n, p0) / simd_dot(n, r))
        }
    }

    static func depthAt(_ d: CVPixelBuffer, u: Float, v: Float) -> Float? {
        guard CVPixelBufferGetPixelFormatType(d) == kCVPixelFormatType_DepthFloat32 else { return nil }
        CVPixelBufferLockBaseAddress(d, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(d, .readOnly) }
        let w = CVPixelBufferGetWidth(d), h = CVPixelBufferGetHeight(d)
        let x = Int(u * Float(w)), y = Int(v * Float(h))
        guard x >= 0, y >= 0, x < w, y < h, let base = CVPixelBufferGetBaseAddress(d) else { return nil }
        let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(d)).assumingMemoryBound(to: Float32.self)
        let z = row[x]
        return z.isFinite && z > 0 ? z : nil
    }
}

/// Luminance plane (plane 0 of ARKit's 420f buffer). The caller holds the base-address lock.
nonisolated struct Luma {
    let base: UnsafePointer<UInt8>
    let stride: Int, w: Int, h: Int

    init?(_ pb: CVPixelBuffer) {
        guard CVPixelBufferGetPlaneCount(pb) >= 1, let b = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        base = UnsafePointer(b.assumingMemoryBound(to: UInt8.self))
        stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        w = CVPixelBufferGetWidthOfPlane(pb, 0)
        h = CVPixelBufferGetHeightOfPlane(pb, 0)
    }

    /// Bilinear luminance (edge refinement).
    func bilinear(at p: SIMD2<Float>) -> Float {
        let x0 = Int(p.x.rounded(.down)), y0 = Int(p.y.rounded(.down))
        guard x0 >= 0, y0 >= 0, x0 < w - 1, y0 < h - 1 else { return 0 }
        let fx = p.x - Float(x0), fy = p.y - Float(y0)
        func at(_ x: Int, _ y: Int) -> Float { Float(base[y * stride + x]) }
        return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
    }

    /// 3 x 3 mean around a pixel; 0 outside the image (counts as dark, so the ring test fails there).
    func mean(at p: SIMD2<Float>) -> Float {
        let x = Int(p.x), y = Int(p.y)
        guard x >= 1, y >= 1, x < w - 1, y < h - 1 else { return 0 }
        var s = 0
        for dy in -1...1 { for dx in -1...1 { s += Int(base[(y + dy) * stride + x + dx]) } }
        return Float(s) / 9
    }
}

/// 4-point homography (DLT, h33 = 1), plane -> image.
nonisolated enum Homography {
    static func solve(from a: [SIMD2<Float>], to b: [SIMD2<Float>]) -> simd_float3x3? {
        var A = [[Double]](repeating: [Double](repeating: 0, count: 9), count: 8)
        for i in 0..<4 {
            let x = Double(a[i].x), y = Double(a[i].y), u = Double(b[i].x), v = Double(b[i].y)
            A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y, u]
            A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, v]
        }
        // Gaussian elimination with partial pivoting on the 8 x 8 system
        for c in 0..<8 {
            guard let p = (c..<8).max(by: { abs(A[$0][c]) < abs(A[$1][c]) }), abs(A[p][c]) > 1e-12 else { return nil }
            A.swapAt(c, p)
            for r in 0..<8 where r != c {
                let f = A[r][c] / A[c][c]
                if f != 0 { for k in c..<9 { A[r][k] -= f * A[c][k] } }
            }
        }
        let h = (0..<8).map { Float(A[$0][8] / A[$0][$0]) }
        // rows (h0 h1 h2 / h3 h4 h5 / h6 h7 1) -> simd column-major
        return simd_float3x3(rows: [SIMD3(h[0], h[1], h[2]), SIMD3(h[3], h[4], h[5]), SIMD3(h[6], h[7], 1)])
    }

    static func apply(_ m: simd_float3x3, _ p: SIMD2<Float>) -> SIMD2<Float> {
        let q = m * SIMD3(p.x, p.y, 1)
        return SIMD2(q.x / q.z, q.y / q.z)
    }
}
