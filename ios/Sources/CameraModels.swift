import CoreGraphics
import Foundation

/// External fixed cameras the hub relays (contract "External cameras (contract v1)", docs/PROTOCOL.md).
/// First one: Watch's Razer Kiyo on the side yard. Foundation only, so tests/cameras decodes it on the Mac.
/// Decoding is lenient like RobotState: an odd field never drops the camera or the state message.
nonisolated struct ExternalCamera: Decodable, Equatable, Identifiable, Sendable {
    var id: String
    var name: String
    var kind: String?
    /// False when the hub has had no frame from the source for 5 s.
    var live = false
    var fps: Double?
    var w: Int?, h: Int?
    var calibrated = false
    var lastEvent: CameraEvent?
    /// Rider phone cameras (meta): "back" (forward view, lens wide/ultrawide/tele) or "front" (backward view).
    var position: String?
    var lens: String?
    /// Rider back camera zoom (1 = none, 0.5 = ultrawide) and the part of the full frame it streams (0..1).
    var zoom: Double?
    var crop: CGRect?
    /// Rider flashlight (back camera torch), from meta.torch.
    var torchOn = false
    var torchLevel = 1.0

    init(id: String, name: String, live: Bool) { self.id = id; self.name = name; self.live = live }

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        guard let id = c.idString(.id), !id.isEmpty else {
            throw DecodingError.dataCorruptedError(forKey: .id, in: c, debugDescription: "camera without id")
        }
        self.id = id
        let n = (try? c.decodeIfPresent(String.self, forKey: .name))?.trimmingCharacters(in: .whitespaces)
        name = (n?.isEmpty == false ? n : nil) ?? id
        kind = try? c.decodeIfPresent(String.self, forKey: .kind)
        live = (try? c.decodeIfPresent(Bool.self, forKey: .live)) ?? false
        fps = c.cnum(.fps)
        w = c.cnum(.w).map { Int($0) }
        h = c.cnum(.h).map { Int($0) }
        calibrated = (try? c.decodeIfPresent(Bool.self, forKey: .calibrated)) ?? false
        lastEvent = try? c.decodeIfPresent(CameraEvent.self, forKey: .last_event)
        if let m = try? c.decodeIfPresent(Meta.self, forKey: .meta) { position = m.position; lens = m.lens; zoom = m.zoom
            if let c = m.crop { crop = CGRect(x: c.x, y: c.y, width: c.w, height: c.h) }
            if let t = m.torch { torchOn = t.on ?? false; torchLevel = t.level ?? 1 } }
    }
    enum K: String, CodingKey { case id, name, kind, live, fps, w, h, calibrated, last_event, meta }
    private struct Meta: Decodable {
        var position: String?, lens: String?, zoom: Double?, crop: Crop?, torch: Torch?
        struct Crop: Decodable { var x, y, w, h: Double }
        struct Torch: Decodable { var on: Bool?; var level: Double? }
    }

    /// A rider phone's forward camera: its lens can be switched remotely.
    var isRiderBack: Bool { kind == "phone" && position == "back" }

    /// The name as a tile title: "Side yard" -> "Side yard camera" (no double "camera").
    var title: String { name.localizedCaseInsensitiveContains("camera") ? name : "\(name) camera" }
}

/// One detection from a camera, relayed by the hub over the WS (`{"t":"camera_event", ...}`).
/// Not drawn yet; a later step draws `box` on the camera view and `ground` as a pin on the map.
/// A dog mic or speaker (state.audio_sources / audio_sinks, PROTOCOL.md "Dog audio (v1)").
nonisolated struct AudioDevice: Decodable, Equatable, Identifiable, Sendable {
    let id: String
    var name: String?
}

nonisolated struct CameraEvent: Decodable, Equatable, Identifiable, Sendable {
    struct Ground: Equatable, Sendable {
        var x: Double, y: Double
        /// "M" (the merged site map frame) per contract.
        var frame: String
    }
    var camera: String
    var id: String
    var ts: Double?
    var label: String
    var description: String?
    /// [x, y, w, h], 0...1 of the frame, origin top-left; nil when missing or not 4 finite numbers.
    var box: [Double]?
    var ground: Ground?
    /// Hub path of the event still ("/cameras/{id}/events/{event_id}.jpg").
    var snapshot: String?
    /// The Watch rule this event fired (contract v1.1): {id, text, verdict, action}.
    struct Rule: Equatable, Sendable {
        let id: String?
        let text: String
        let verdict: String?
        let action: String?
    }
    var rule: Rule? = nil
    /// Dispatch of the dog for a "dispatch" rule: {status, task_id}.
    struct Dispatch: Equatable, Sendable {
        let status: String?
        let taskID: String?
    }
    var dispatch: Dispatch? = nil

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        camera = c.idString(.camera) ?? ""
        guard let id = c.idString(.id) else {
            throw DecodingError.dataCorruptedError(forKey: .id, in: c, debugDescription: "event without id")
        }
        self.id = id
        ts = c.cnum(.ts)
        label = (try? c.decodeIfPresent(String.self, forKey: .label)) ?? ""
        description = try? c.decodeIfPresent(String.self, forKey: .description)
        if let b = try? c.decodeIfPresent([Double].self, forKey: .box), b.count == 4, b.allSatisfy(\.isFinite) { box = b }
        if let g = try? c.nestedContainer(keyedBy: K.self, forKey: .ground), let x = g.cnum(.x), let y = g.cnum(.y) {
            ground = Ground(x: x, y: y, frame: (try? g.decodeIfPresent(String.self, forKey: .frame)) ?? "M")
        }
        snapshot = try? c.decodeIfPresent(String.self, forKey: .snapshot)
        if let r = try? c.nestedContainer(keyedBy: K.self, forKey: .rule),
           let text = (try? r.decodeIfPresent(String.self, forKey: .text)) ?? nil {
            let v: String? = ((try? r.decodeIfPresent(String.self, forKey: .verdict)) ?? nil)
                ?? ((try? r.decodeIfPresent(Bool.self, forKey: .verdict)) ?? nil).map { $0 ? "yes" : "no" }
            rule = Rule(id: r.idString(.id), text: text, verdict: v, action: (try? r.decodeIfPresent(String.self, forKey: .action)) ?? nil)
        }
        if let x = try? c.nestedContainer(keyedBy: K.self, forKey: .dispatch) {
            dispatch = Dispatch(status: (try? x.decodeIfPresent(String.self, forKey: .status)) ?? nil, taskID: x.idString(.task_id))
        }
    }
    enum K: String, CodingKey {
        case t, camera, id, ts, label, description, box, ground, snapshot, x, y, frame
        case rule, text, verdict, action, dispatch, status, task_id
    }
}

/// Decodes a list element by element; bad elements are skipped, not fatal.
nonisolated struct LossyList<T: Decodable & Sendable>: Decodable, Sendable {
    var items: [T] = []
    init(from d: Decoder) throws {
        var c = try d.unkeyedContainer()
        while !c.isAtEnd {
            if let v = try? c.decode(T.self) { items.append(v) } else { _ = try? c.decode(Skip.self) }
        }
    }
    private struct Skip: Decodable {}
}

nonisolated extension KeyedDecodingContainer {
    /// Number as Double from a JSON int or float (camera models; RobotState has its own `num`).
    func cnum(_ k: Key) -> Double? {
        if let d = try? decodeIfPresent(Double.self, forKey: k), d.isFinite { return d }
        if let i = try? decodeIfPresent(Int.self, forKey: k) { return Double(i) }
        return nil
    }
    /// Id as String from a JSON string or int.
    func idString(_ k: Key) -> String? {
        if let s = try? decodeIfPresent(String.self, forKey: k) { return s }
        if let i = try? decodeIfPresent(Int.self, forKey: k) { return String(i) }
        return nil
    }
}

/// Hub paths for one camera (contract v1). Ids are percent-escaped as one path segment.
nonisolated enum CameraPaths {
    static func seg(_ id: String) -> String {
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove(charactersIn: "/?#%")
        return id.addingPercentEncoding(withAllowedCharacters: allowed) ?? id
    }
    /// Full size, every frame (no caps). pip: a small, 10 fps copy for picture-in-picture / thumbnails.
    static func video(_ id: String, pip: Bool = false) -> String {
        "/cameras/\(seg(id))/video.mjpeg" + (pip ? "?max_w=640&fps=10" : "")
    }
    static func snapshot(_ id: String) -> String { "/cameras/\(seg(id))/snapshot.jpg" }
}
