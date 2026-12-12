import Foundation
import simd

/// The scan screen's own socket to the hub (contract "Phone scan, alignment, go-to"): hello as a lite viewer,
/// streams phone pose / tag sightings / mesh points, receives phone_align, state (dog pose) and dimos (path).
/// The pilot socket in HubClient stays untouched; goals still go through it (`hub.sendGoal`).
@Observable
final class ScanLink {
    private(set) var connected = false
    private(set) var align = PhoneAlign()
    private(set) var dogPose: SIMD4<Double>?  // x, y, z, yaw in odom
    private(set) var path: [SIMD2<Double>] = []
    private(set) var dimosStatus = "offline"
    private(set) var scanPointsHub = 0
    private(set) var priorPoints = 0
    private(set) var sentPoints = 0
    private(set) var lastTagAt: Date?
    private(set) var tagCount = 0
    private(set) var lastError: String?
    /// Merged site map (contract "Merged site map"): the hub's current map and the saved ones.
    private(set) var map = SiteMapStatus()
    private(set) var maps: [SiteMapEntry] = []
    private(set) var mapResult: SiteMapResult?

    @ObservationIgnored private var ws: URLSessionWebSocketTask?
    @ObservationIgnored private var session: URLSession?
    @ObservationIgnored private var rx: Task<Void, Never>?
    @ObservationIgnored private var lastPoseSent = Date.distantPast
    @ObservationIgnored private var scanSeq = 0
    @ObservationIgnored private var inflight = 0

    func connect(_ addr: HubAddress, name: String) {
        disconnect()
        guard let url = addr.url("ws", "/ws") else { lastError = "bad hub address"; return }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 10
        let s = URLSession(configuration: cfg)
        let t = s.webSocketTask(with: url)
        t.maximumMessageSize = 1 << 22
        session = s
        ws = t
        t.resume()
        send(["t": "hello", "name": name, "role": "viewer", "lite": true])
        connected = true
        rx = Task { [weak self] in await self?.receive(t) }
    }

    func disconnect() {
        rx?.cancel()
        rx = nil
        ws?.cancel(with: .goingAway, reason: nil)
        ws = nil
        session?.invalidateAndCancel()
        session = nil
        connected = false
    }

    private func receive(_ t: URLSessionWebSocketTask) async {
        while !Task.isCancelled {
            do {
                let m = try await t.receive()
                if case .string(let s) = m { handle(Data(s.utf8)) }
            } catch {
                if Task.isCancelled { return }
                lastError = error.localizedDescription
                connected = false
                return
            }
        }
    }

    private func handle(_ d: Data) {
        struct Tag: Decodable { let t: String }
        guard let tag = try? JSONDecoder().decode(Tag.self, from: d) else { return }
        switch tag.t {
        case "phone_align":
            if let a = try? JSONDecoder().decode(PhoneAlign.self, from: d), a != align { align = a }
        case "state":
            struct P: Decodable { var x = 0.0, y = 0.0, z = 0.0, yaw = 0.0 }
            struct Ph: Decodable { var scan_points: Int?; var prior_points: Int? }
            struct S: Decodable { var pose: P?; var phone: Ph? }
            if let s = try? JSONDecoder().decode(S.self, from: d) {
                if let p = s.pose { dogPose = SIMD4(p.x, p.y, p.z, p.yaw) }
                scanPointsHub = s.phone?.scan_points ?? 0
                priorPoints = s.phone?.prior_points ?? 0
            }
        case "dimos":
            struct D: Decodable { var status: String?; var path: [[Double]]? }
            if let m = try? JSONDecoder().decode(D.self, from: d) {
                dimosStatus = m.status ?? "offline"
                path = (m.path ?? []).compactMap { $0.count >= 2 ? SIMD2($0[0], $0[1]) : nil }
            }
        case "map_status":
            if let m = try? JSONDecoder().decode(SiteMapStatus.self, from: d), m != map { map = m }
        case "map_list":
            struct L: Decodable { var maps: [SiteMapEntry] }
            if let l = try? JSONDecoder().decode(L.self, from: d) { maps = l.maps }
        case "map_result":
            if let r = try? JSONDecoder().decode(SiteMapResult.self, from: d) { mapResult = r }
        default: break
        }
    }

    // MARK: outgoing (contract messages)

    /// ARKit camera transform, throttled to 10 Hz.
    func sendPose(_ m: simd_float4x4, tracking: String) {
        guard Date().timeIntervalSince(lastPoseSent) >= 0.1 else { return }
        lastPoseSent = Date()
        let p = m.columns.3
        let q = simd_quatf(m)
        send(["t": "phone_pose", "ts": Date().timeIntervalSince1970, "p": [p.x, p.y, p.z].map(r4),
              "q": [q.imag.x, q.imag.y, q.imag.z, q.real].map(r4), "tracking": tracking])
    }

    func sendTag(_ s: TagDetector.Sighting, size: Float) {
        lastTagAt = Date()
        tagCount += 1
        var m: [String: Any] = ["t": "phone_tag", "id": 0, "size_m": size, "ts": Date().timeIntervalSince1970,
                                "corners": s.corners.map { [r4($0.x), r4($0.y), r4($0.z)] }]
        if let e = s.depthErr { m["depth_err_m"] = r4(e) }
        send(m)
    }

    /// New mesh points (AR), at most 3000 per message (hub WS limit 64 KB). Drops when 4 are already in flight.
    func sendScan(_ pts: [SIMD3<Float>]) -> Bool {
        guard !pts.isEmpty, inflight < 4 else { return false }
        var raw = [Float]()
        raw.reserveCapacity(pts.count * 3)
        for p in pts { raw += [p.x, p.y, p.z] }
        let data = raw.withUnsafeBufferPointer { Data(buffer: $0) }  // little-endian on every iPhone
        scanSeq += 1
        inflight += 1
        sentPoints += pts.count
        send(["t": "phone_scan", "seq": scanSeq, "n": pts.count, "enc": "f32-b64", "data": data.base64EncodedString()]) { [weak self] in
            self?.inflight -= 1
        }
        return true
    }

    func resetScan() { sentPoints = 0; send(["t": "phone_scan", "reset": true]) }
    func alignTag() { send(["t": "align", "method": "tag"]) }
    func alignICP() { send(["t": "align", "method": "icp"]) }
    func alignReset() { send(["t": "align_reset"]) }

    func mapList() { send(["t": "map_list"]) }
    func mapSave(_ name: String) { mapResult = nil; send(["t": "map_save", "name": name]) }
    func mapLoad(_ name: String) { mapResult = nil; send(["t": "map_load", "name": name]) }
    func mapNew() { mapResult = nil; send(["t": "map_new"]) }
    func relocalize(_ method: String) { send(["t": "relocalize", "method": method]) }
    /// The AR session runs on the ARWorldMap saved under `map` and ARKit has (or has not) relocalized in it.
    func phoneWorld(_ map: String, relocalized: Bool) { send(["t": "phone_world", "map": map, "relocalized": relocalized]) }

    private func r4(_ v: Float) -> Double { (Double(v) * 10000).rounded() / 10000 }

    private func send(_ obj: [String: Any], done: (@MainActor () -> Void)? = nil) {
        guard let ws, let d = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: d, encoding: .utf8) else {
            done?()
            return
        }
        ws.send(.string(s)) { [weak self] err in
            Task { @MainActor in
                if let err { self?.lastError = err.localizedDescription }
                done?()
            }
        }
    }
}
