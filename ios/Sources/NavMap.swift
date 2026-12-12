import CoreGraphics
import Foundation
import SwiftUI

/// Top-down map for the Navigate screen, built on the phone from the hub's LiDAR frames (odom frame).
/// 0.1 m cells over a 50 x 50 m window that re-centres on the dog when it nears an edge.
/// Points 0.12-0.7 m above the floor are obstacles (DimOS's obstacle band is 0.15-0.7 m); points at the
/// floor mark the cell seen free. Later frames overwrite earlier ones, so moved things clear.
/// It is a view aid only: DimOS plans on its own costmap, not on this.
@Observable
final class NavMap {
    static let res = 0.1
    static let size = 500
    static var span: Double { Double(size) * res }

    /// Odom (x, y) of the low corner of cell (0, 0).
    private(set) var origin = SIMD2<Double>(0, 0)
    /// Rendered map, already in screen orientation (odom +x up, +y left). Nil until the first frame.
    private(set) var image: CGImage?
    private(set) var frames = 0

    @ObservationIgnored private var cells = [UInt8](repeating: 0, count: size * size)   // 0 unknown, 1 free, 2 obstacle
    @ObservationIgnored private var stamp = [UInt32](repeating: 0, count: size * size)
    @ObservationIgnored private var frameNo: UInt32 = 0
    @ObservationIgnored private var hasOrigin = false
    @ObservationIgnored private var lastRender = Date.distantPast

    func reset() {
        cells = [UInt8](repeating: 0, count: Self.size * Self.size)
        stamp = [UInt32](repeating: 0, count: Self.size * Self.size)
        hasOrigin = false
        image = nil
        frames = 0
    }

    /// Add one LiDAR frame. `ground` = floor height in odom z.
    func ingest(_ f: LidarFrame, pose: RobotState.Pose, ground: Double) {
        let n = Self.size
        let half = Self.span / 2
        if !hasOrigin {
            origin = SIMD2(pose.x - half, pose.y - half)
            hasOrigin = true
        } else if pose.x - origin.x < 8 || origin.x + Self.span - pose.x < 8
                    || pose.y - origin.y < 8 || origin.y + Self.span - pose.y < 8 {
            recentre(on: pose)
        }
        frameNo &+= 1
        let ox = origin.x, oy = origin.y, r = Self.res
        for v in f.vertices {
            // SceneKit (x, y, z) = odom (x, z, -y)
            let x = Double(v.x), y = -Double(v.z), h = Double(v.y) - ground
            let i = Int((x - ox) / r), j = Int((y - oy) / r)
            guard i >= 0, i < n, j >= 0, j < n else { continue }
            let k = j * n + i
            if h >= 0.12 && h <= 0.7 {
                cells[k] = 2
                stamp[k] = frameNo
            } else if h < 0.06 && stamp[k] != frameNo {
                cells[k] = 1
            }
        }
        frames += 1
        if Date().timeIntervalSince(lastRender) > 0.25 { render() }
    }

    private func recentre(on pose: RobotState.Pose) {
        let n = Self.size
        let newOrigin = SIMD2(pose.x - Self.span / 2, pose.y - Self.span / 2)
        let di = Int(((newOrigin.x - origin.x) / Self.res).rounded()), dj = Int(((newOrigin.y - origin.y) / Self.res).rounded())
        var c2 = [UInt8](repeating: 0, count: n * n)
        for j in 0..<n {
            let sj = j + dj
            guard sj >= 0, sj < n else { continue }
            for i in 0..<n {
                let si = i + di
                guard si >= 0, si < n else { continue }
                c2[j * n + i] = cells[sj * n + si]
            }
        }
        cells = c2
        stamp = [UInt32](repeating: 0, count: n * n)
        origin = SIMD2(origin.x + Double(di) * Self.res, origin.y + Double(dj) * Self.res)
    }

    /// RGBA image: row 0 = highest x, column 0 = highest y (odom +x up, +y left on screen).
    private func render() {
        lastRender = Date()
        let n = Self.size
        let free = Self.rgba(UIColor(Tok.textOnScrim), alpha: 0.10)
        let occ = Self.rgba(UIColor(Tok.textOnScrim), alpha: 0.92)
        var px = [UInt32](repeating: 0, count: n * n)
        for j in 0..<n {
            let col = n - 1 - j
            for i in 0..<n {
                let c = cells[j * n + i]
                guard c != 0 else { continue }
                px[(n - 1 - i) * n + col] = c == 2 ? occ : free
            }
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        image = px.withUnsafeMutableBytes { buf -> CGImage? in
            guard let ctx = CGContext(data: buf.baseAddress, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n * 4,
                                      space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
            else { return nil }
            return ctx.makeImage()
        }
    }

    /// Premultiplied RGBA packed for a big-endian 32-bit pixel (bytes R, G, B, A).
    private static func rgba(_ c: UIColor, alpha: CGFloat) -> UInt32 {
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        c.resolvedColor(with: UITraitCollection(userInterfaceStyle: .dark)).getRed(&r, green: &g, blue: &b, alpha: &a)
        let A = alpha * a
        let bytes = [r * A, g * A, b * A, A].map { UInt32(max(0, min(255, ($0 * 255).rounded()))) }
        return (bytes[0]) | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24)
    }
}
