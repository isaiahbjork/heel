import Foundation
import simd

// Contract: docs/PROTOCOL.md "Phone scan, alignment, go-to".
// AR = ARKit world (y up). P = AR made z-up: (AR.x, -AR.z, AR.y). odom = Rz(yaw) * P + (x, y, z).

/// The hub's alignment of this phone's AR world to the dog's odom.
struct PhoneAlign: Decodable, Equatable, Sendable {
    struct T4: Decodable, Equatable, Sendable { var x = 0.0, y = 0.0, z = 0.0, yaw = 0.0 }
    struct ICP: Decodable, Equatable, Sendable {
        var rms_m: Double?
        var inlier_frac: Double?
        var cover: Double?
        var ambiguity: Double?
    }
    var ok = false
    var method: String?
    var T: T4?
    var residual_m: Double?
    var yaw_res_deg: Double?
    var n: Int?
    var live_residual_m: Double?
    var icp: ICP?
    var reason: String?

    var align: Align4? { ok ? T.map { Align4(x: $0.x, y: $0.y, z: $0.z, yaw: $0.yaw) } : nil }

    /// Worst of the solve residual and the live one (the tag seen again after the solve).
    var errorM: Double? {
        guard ok else { return nil }
        let v = [residual_m, live_residual_m].compactMap { $0 }
        return v.max()
    }

    enum Quality: Equatable { case none, good, fair, poor }
    /// App rule from the contract: good <= 5 cm, fair <= 15 cm, else re-align.
    var quality: Quality {
        guard let e = errorM else { return .none }
        return e <= 0.05 ? .good : e <= 0.15 ? .fair : .poor
    }
}

/// odom = Rz(yaw) * P + t, with P the z-up AR frame.
struct Align4: Equatable, Sendable {
    var x: Double, y: Double, z: Double, yaw: Double

    static func pFromAR(_ a: SIMD3<Float>) -> SIMD3<Double> { SIMD3(Double(a.x), -Double(a.z), Double(a.y)) }
    static func arFromP(_ p: SIMD3<Double>) -> SIMD3<Float> { SIMD3(Float(p.x), Float(p.z), Float(-p.y)) }

    func odom(fromAR a: SIMD3<Float>) -> SIMD3<Double> {
        let p = Self.pFromAR(a)
        let c = cos(yaw), s = sin(yaw)
        return SIMD3(c * p.x - s * p.y + x, s * p.x + c * p.y + y, p.z + z)
    }

    func ar(fromOdom o: SIMD3<Double>) -> SIMD3<Float> {
        let d = o - SIMD3(x, y, z)
        let c = cos(yaw), s = sin(yaw)
        return Self.arFromP(SIMD3(c * d.x + s * d.y, -s * d.x + c * d.y, d.z))
    }

    /// A heading in odom (rad) as a yaw about AR's +y (SceneKit eulerAngles.y).
    func arYaw(fromOdomYaw h: Double) -> Float {
        // odom heading h -> P heading h - yaw -> AR direction (cos, 0, -sin): angle about +y = P heading
        Float(h - yaw)
    }
}

enum ComeToMe {
    /// Goal = the phone position pulled `stopM` back toward the dog. nil when already that close.
    static func goal(phone: SIMD2<Double>, dog: SIMD2<Double>, stopM: Double = 1.0) -> SIMD2<Double>? {
        let d = phone - dog
        let dist = simd_length(d)
        guard dist > stopM + 0.2 else { return nil }
        return dog + d * ((dist - stopM) / dist)
    }
}
