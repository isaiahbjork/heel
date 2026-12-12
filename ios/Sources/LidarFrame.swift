import Foundation
import SceneKit

/// One LiDAR frame from the hub's binary WS message (contract: docs/PROTOCOL.md).
/// Layout, little-endian: "GO2LIDR1" (8) | uint32 count | float64 ts | count x (f16 x, f16 y, f16 z).
nonisolated struct LidarFrame: Sendable {
    static let magic = Array("GO2LIDR1".utf8)
    static let headerSize = 20
    static let maxPoints = 30_000

    let ts: Double
    /// SceneKit coordinates (y up): (x, z, -y) of the odom frame.
    let vertices: [SCNVector3]
    let colors: [SIMD4<Float>]
    let zMin: Float
    let zMax: Float

    var count: Int { vertices.count }

    /// Returns nil for anything that is not a well-formed frame.
    static func parse(_ data: Data) -> LidarFrame? {
        guard data.count >= headerSize, Array(data.prefix(8)) == magic else { return nil }
        return data.withUnsafeBytes { raw -> LidarFrame? in
            let count = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self)))
            let tsBits = UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 12, as: UInt64.self))
            guard count <= maxPoints, data.count >= headerSize + count * 6 else { return nil }
            var verts = [SCNVector3]()
            verts.reserveCapacity(count)
            var zs = [Float]()
            zs.reserveCapacity(count)
            for i in 0..<count {
                let o = headerSize + i * 6
                let x = half(raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))
                let y = half(raw.loadUnaligned(fromByteOffset: o + 2, as: UInt16.self))
                let z = half(raw.loadUnaligned(fromByteOffset: o + 4, as: UInt16.self))
                guard x.isFinite, y.isFinite, z.isFinite else { continue }
                verts.append(SCNVector3(x, z, -y))
                zs.append(z)
            }
            // Height range from the 2nd..98th percentile so a few stray points don't flatten the ramp.
            let sorted = zs.sorted()
            let lo = sorted.isEmpty ? 0 : sorted[Int(Double(sorted.count - 1) * 0.02)]
            let hi = sorted.isEmpty ? 1 : sorted[Int(Double(sorted.count - 1) * 0.98)]
            let span = max(hi - lo, 0.2)
            let colors = zs.map { HeightRamp.color(($0 - lo) / span) }
            return LidarFrame(ts: Double(bitPattern: tsBits), vertices: verts, colors: colors, zMin: lo, zMax: lo + span)
        }
    }

    /// IEEE 754 half (little-endian bits) to Float, without relying on Float16 (not on every arch).
    static func half(_ le: UInt16) -> Float {
        let h = UInt16(littleEndian: le)
        let sign = UInt32(h & 0x8000) << 16
        let exp = Int((h >> 10) & 0x1F)
        let frac = UInt32(h & 0x03FF)
        let bits: UInt32
        if exp == 0 {
            if frac == 0 { bits = sign } else {
                // subnormal: normalise
                var e = -1
                var f = frac
                repeat { e += 1; f <<= 1 } while f & 0x0400 == 0
                bits = sign | UInt32(127 - 15 - e) << 23 | (f & 0x03FF) << 13
            }
        } else if exp == 31 {
            bits = sign | 0x7F80_0000 | frac << 13
        } else {
            bits = sign | UInt32(exp - 15 + 127) << 23 | frac << 13
        }
        return Float(bitPattern: bits)
    }

    func geometry(pointSize: CGFloat) -> SCNGeometry {
        let vsrc = SCNGeometrySource(vertices: vertices)
        let cdata = colors.withUnsafeBufferPointer { Data(buffer: $0) }
        let csrc = SCNGeometrySource(data: cdata, semantic: .color, vectorCount: colors.count,
                                     usesFloatComponents: true, componentsPerVector: 4,
                                     bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                     dataStride: MemoryLayout<SIMD4<Float>>.stride)
        let idx = (0..<Int32(vertices.count)).map { $0 }
        let el = SCNGeometryElement(indices: idx, primitiveType: .point)
        el.pointSize = pointSize
        el.minimumPointScreenSpaceRadius = 1
        el.maximumPointScreenSpaceRadius = pointSize
        let g = SCNGeometry(sources: [vsrc, csrc], elements: [el])
        let m = SCNMaterial()
        m.lightingModel = .constant
        g.materials = [m]
        return g
    }
}

/// Height colour ramp for the point cloud (low = deep blue, mid = teal/green, high = yellow).
/// 3D scene colours are data, not UI chrome: DESIGN.md allows literal scene colours with a design-ok note.
nonisolated enum HeightRamp {
    // design-ok: 3D scene color (viridis stops, perceptually even, readable in dark and light)
    static let stops: [SIMD4<Float>] = [
        [0.267, 0.005, 0.329, 1], [0.229, 0.322, 0.546, 1], [0.128, 0.567, 0.551, 1],
        [0.369, 0.789, 0.383, 1], [0.993, 0.906, 0.144, 1],
    ]

    static func color(_ t: Float) -> SIMD4<Float> {
        let c = min(max(t, 0), 1) * Float(stops.count - 1)
        let i = min(Int(c), stops.count - 2)
        let f = c - Float(i)
        return stops[i] + (stops[i + 1] - stops[i]) * f
    }
}
