import Foundation

// Wire models for "Memory + agent (contract v1, 2026-12-11)" in docs/PROTOCOL.md.
// Foundation only (no UIKit / SwiftUI) so `Agent/selftest.sh` can compile and check them on the Mac.
// Decoding is lenient like RobotState: a missing or odd-typed field never drops the message.
// Positions are odom (the frame goals and the path use) unless a payload says `frame: "M"`.

/// A frame id may arrive as an int or a string; kept as a string (it only goes back into a URL).
nonisolated struct FrameID: Hashable, Sendable, CustomStringConvertible {
    let raw: String
    var description: String { raw }

    init(_ raw: String) { self.raw = raw }

    static func decode<K: CodingKey>(_ c: KeyedDecodingContainer<K>, _ k: K) -> FrameID? {
        if let s = try? c.decodeIfPresent(String.self, forKey: k), !s.isEmpty { return FrameID(s) }
        if let i = try? c.decodeIfPresent(Int.self, forKey: k) { return FrameID(String(i)) }
        if let d = try? c.decodeIfPresent(Double.self, forKey: k), d.isFinite { return FrameID(String(Int(d))) }
        return nil
    }

    /// A list of ids (ints or strings mixed); bad entries skipped. Empty when absent.
    static func decodeList<K: CodingKey>(_ c: KeyedDecodingContainer<K>, _ k: K) -> [FrameID] {
        guard var u = try? c.nestedUnkeyedContainer(forKey: k) else { return [] }
        var out: [FrameID] = []
        while !u.isAtEnd {
            if let s = try? u.decode(String.self) { if !s.isEmpty { out.append(FrameID(s)) } }
            else if let i = try? u.decode(Int.self) { out.append(FrameID(String(i))) }
            else if let d = try? u.decode(Double.self), d.isFinite { out.append(FrameID(String(Int(d)))) }
            else { _ = try? u.decode(Skip.self) }
        }
        return out
    }

    /// Path for `GET /memory/frame/<id>.jpg` (id percent-escaped).
    var path: String {
        "/memory/frame/\(raw.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? raw).jpg"
    }
}

nonisolated private func dnum<K: CodingKey>(_ c: KeyedDecodingContainer<K>, _ k: K) -> Double? {
    if let d = try? c.decodeIfPresent(Double.self, forKey: k), d.isFinite { return d }
    if let i = try? c.decodeIfPresent(Int.self, forKey: k) { return Double(i) }
    return nil
}

/// A point on the floor with an optional heading and frame (odom unless "M").
nonisolated struct FloorPoint: Equatable, Sendable {
    var x: Double, y: Double
    var yaw: Double?
    var inMapFrame = false
}

/// state.agent = {status:"idle|working|no_key|off", task, step, calls, viewpoints}
nonisolated struct AgentState: Decodable, Equatable, Sendable {
    var status = "off"
    var task: String?
    /// The running tool's name ("map_image", …) on the real agent; a number on older drafts.
    var step: String?
    var calls: Int?
    var viewpoints: [Viewpoint]?
    /// Chat id of the running task (hubs with chats).
    var chat: String?

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        status = (try? c.decodeIfPresent(String.self, forKey: .status)) ?? "off"
        // task may be the text or {text, id}
        if let s = try? c.decodeIfPresent(String.self, forKey: .task) { task = s }
        else if let t = try? c.nestedContainer(keyedBy: K.self, forKey: .task) { task = try? t.decodeIfPresent(String.self, forKey: .text) }
        if let s = try? c.decodeIfPresent(String.self, forKey: .step), !s.isEmpty { step = s }
        else { step = dnum(c, .step).map { String(Int($0)) } }
        calls = dnum(c, .calls).map { Int($0) }
        viewpoints = try? c.decodeIfPresent([Viewpoint].self, forKey: .viewpoints)
        if let s = try? c.decodeIfPresent(String.self, forKey: .chat), !s.isEmpty { chat = s }
        else if let t = try? c.nestedContainer(keyedBy: K.self, forKey: .task),
                let s = try? t.decodeIfPresent(String.self, forKey: .chat), !s.isEmpty { chat = s }
    }
    enum K: String, CodingKey { case status, task, step, calls, viewpoints, text, chat }

    var working: Bool { status == "working" }
}

/// state.memory = {frames, places, coverage_pct}
nonisolated struct MemoryState: Decodable, Equatable, Sendable {
    var frames = 0
    var places = 0
    var coveragePct: Double?

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        frames = dnum(c, .frames).map { Int($0) } ?? 0
        // places may be a count or the list itself
        if let n = dnum(c, .places) { places = Int(n) }
        else if let a = try? c.decodeIfPresent([Place].self, forKey: .places) { places = a.count }
        coveragePct = dnum(c, .coverage_pct)
    }
    enum K: String, CodingKey { case frames, places, coverage_pct }
}

/// Just the two new state fields, decoded from the raw state message (the rest is RobotState's job).
nonisolated struct AgentMemoryStateFields: Decodable, Sendable {
    var agent: AgentState?
    var memory: MemoryState?
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        agent = try? c.decodeIfPresent(AgentState.self, forKey: .agent)
        memory = try? c.decodeIfPresent(MemoryState.self, forKey: .memory)
    }
    enum K: String, CodingKey { case agent, memory }
}

/// One agent viewpoint {x, y, yaw, n} (odom).
nonisolated struct Viewpoint: Codable, Equatable, Sendable, Identifiable {
    var n: Int
    var p: FloorPoint
    var id: Int { n }

    init(n: Int, p: FloorPoint) { self.n = n; self.p = p }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        guard let x = dnum(c, .x), let y = dnum(c, .y) else { throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "viewpoint without x/y")) }
        n = dnum(c, .n).map { Int($0) } ?? 0
        p = FloorPoint(x: x, y: y, yaw: dnum(c, .yaw), inMapFrame: (try? c.decodeIfPresent(String.self, forKey: .frame)) == "M")
    }
    func encode(to e: Encoder) throws {
        var c = e.container(keyedBy: K.self)
        try c.encode(p.x, forKey: .x); try c.encode(p.y, forKey: .y); try c.encode(n, forKey: .n)
        try c.encodeIfPresent(p.yaw, forKey: .yaw)
        if p.inMapFrame { try c.encode("M", forKey: .frame) }
    }
    enum K: String, CodingKey { case x, y, yaw, n, frame }
}

/// Tagged place `{name, x, y, yaw, frame}` (GET /memory/places; `frame` here is the photo id, `thumb` on older drafts).
nonisolated struct Place: Decodable, Equatable, Sendable, Identifiable {
    var name: String
    var p: FloorPoint
    var photo: FrameID?
    var id: String { name }

    init(name: String, p: FloorPoint, photo: FrameID?) { self.name = name; self.p = p; self.photo = photo }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        guard let name = try? c.decodeIfPresent(String.self, forKey: .name), let x = dnum(c, .x), let y = dnum(c, .y) else {
            throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "place without name/x/y"))
        }
        self.name = name
        p = FloorPoint(x: x, y: y, yaw: dnum(c, .yaw), inMapFrame: (try? c.decodeIfPresent(String.self, forKey: .pose_frame)) == "M")
        photo = FrameID.decode(c, .frame) ?? FrameID.decode(c, .thumb)
    }
    enum K: String, CodingKey { case name, x, y, yaw, frame, thumb, pose_frame }

    /// GET /memory/places: a bare list, or {places:[...]}. Bad rows are skipped.
    static func parseList(_ data: Data) -> [Place]? {
        struct Lossy: Decodable {
            var items: [Place]
            init(from d: Decoder) throws {
                var u = try d.unkeyedContainer()
                var out: [Place] = []
                while !u.isAtEnd {
                    if let p = try? u.decode(Place.self) { out.append(p) } else { _ = try? u.decode(Skip.self) }
                }
                items = out
            }
        }
        struct Wrapped: Decodable { var places: Lossy }
        if let l = try? JSONDecoder().decode(Lossy.self, from: data) { return l.items }
        if let w = try? JSONDecoder().decode(Wrapped.self, from: data) { return w.places.items }
        return nil
    }
}

/// Swallows one element of any shape.
nonisolated private struct Skip: Decodable { init(from d: Decoder) throws {} }

/// memory_result hit {frame, x, y, yaw, score, t}.
nonisolated struct MemoryHit: Decodable, Equatable, Sendable, Identifiable {
    var frame: FrameID
    var p: FloorPoint
    var score: Double?
    var t: Double?
    var id: String { frame.raw }

    init(frame: FrameID, p: FloorPoint, score: Double? = nil, t: Double? = nil) { self.frame = frame; self.p = p; self.score = score; self.t = t }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        guard let f = FrameID.decode(c, .frame), let x = dnum(c, .x), let y = dnum(c, .y) else {
            throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "hit without frame/x/y"))
        }
        frame = f
        // pose_frame "M": a frame from an earlier hub run (map not relocalized yet), position is in the map frame.
        p = FloorPoint(x: x, y: y, yaw: dnum(c, .yaw), inMapFrame: (try? c.decodeIfPresent(String.self, forKey: .pose_frame)) == "M")
        score = dnum(c, .score)
        t = dnum(c, .t)
    }
    enum K: String, CodingKey { case frame, x, y, yaw, score, t, pose_frame }
}

/// `{"t":"memory_result","id":"q1","hits":[...]}`
nonisolated struct MemoryResult: Decodable, Sendable {
    var id: String?
    var hits: [MemoryHit]
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        id = try? c.decodeIfPresent(String.self, forKey: .id)
        var out: [MemoryHit] = []
        if var u = try? c.nestedUnkeyedContainer(forKey: .hits) {
            while !u.isAtEnd {
                if let h = try? u.decode(MemoryHit.self) { out.append(h) } else { _ = try? u.decode(Skip.self) }
            }
        }
        hits = out
    }
    enum K: String, CodingKey { case id, hits }
}

/// `{"t":"agent_event","id":"a1","kind":"thinking|say|tool|viewpoints|goal|seen|found|done|failed|cancelled",
///   "text":..., "viewpoints":[{x,y,yaw,n}], "found":{x,y,frame}, "frame":id, "frames":[id]}`
nonisolated struct AgentEvent: Codable, Equatable, Sendable, Identifiable {
    enum Kind: String, Sendable {
        case thinking, say, tool, viewpoints, goal, seen, found, done, failed, cancelled, other
        /// What the person asked (the user's chat bubble): this phone's own rows, stored chats, and (hubs with
        /// mid-task follow-ups) the hub's live echo of a pilot's `agent_task` (`hubEcho`).
        case user
        /// The task is over after this event.
        var terminal: Bool { [.done, .failed, .cancelled].contains(self) }
    }
    /// Local sequence number (feed order, SwiftUI identity).
    var seq = 0
    var task: String?
    /// Mid-task message id (`msg`) on the hub's `kind:"user"` echo: the `id` this phone sent (`id` = the running task).
    var msg: String?
    /// Chat this event belongs to (hubs with chats; nil on older hubs).
    var chat: String?
    var kind: Kind = .other
    var kindRaw = ""
    var text: String?
    var viewpoints: [Viewpoint]?
    var found: Found?
    var frame: FrameID?
    /// Every image Claude actually received for this step (camera, look-around, detector hits, the map image),
    /// each at `GET /memory/frame/<id>.jpg`. Empty on hubs that don't send it (then the app falls back to a snapshot).
    var frames: [FrameID] = []
    /// Tool name on `tool` events (map_image, camera_frames, look_around, go_to, memory_search, …).
    var tool: String?
    /// Tool events come twice: phase "start", then "result" (frames on the result; same call).
    var phase: String?
    /// Inline base64 JPEG (seen / found), ~320 px.
    var thumb: String?
    /// Goal / detection point (goal, seen), odom.
    var x: Double?, y: Double?
    var at = Date()
    var id: Int { seq }
    /// Local only (never stored): a user row this phone sent that the hub hasn't taken yet.
    var delivery: Delivery?
    /// A live `kind:"user"` from the hub (its echo of an `agent_task`), not a stored row.
    var hubEcho = false

    enum Delivery: Sendable, Equatable {
        /// Sent while the agent works; waiting for the hub's echo or the next tool step.
        case queued
        /// The hub refused it (e.g. `failed` "busy" from a hub without follow-ups). Tap resends.
        case notSent(String?)
    }

    struct Found: Codable, Equatable, Sendable {
        var p: FloorPoint
        var frame: FrameID?
        /// The hub's word that the dog is already at the spot (`here`), and the distance from the dog when found.
        var here: Bool?
        var distM: Double?
        init(p: FloorPoint, frame: FrameID?) { self.p = p; self.frame = frame }
        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            guard let x = dnum(c, .x), let y = dnum(c, .y) else {
                throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "found without x/y"))
            }
            p = FloorPoint(x: x, y: y, yaw: dnum(c, .yaw), inMapFrame: (try? c.decodeIfPresent(String.self, forKey: .pose_frame)) == "M")
            frame = FrameID.decode(c, .frame)
            here = try? c.decodeIfPresent(Bool.self, forKey: .here)
            distM = dnum(c, .dist_m)
        }
        func encode(to e: Encoder) throws {
            var c = e.container(keyedBy: K.self)
            try c.encode(p.x, forKey: .x); try c.encode(p.y, forKey: .y)
            try c.encodeIfPresent(p.yaw, forKey: .yaw)
            try c.encodeIfPresent(frame?.raw, forKey: .frame)
            if p.inMapFrame { try c.encode("M", forKey: .pose_frame) }
            try c.encodeIfPresent(here, forKey: .here)
            try c.encodeIfPresent(distM, forKey: .dist_m)
        }
        enum K: String, CodingKey { case x, y, yaw, frame, pose_frame, here, dist_m }
    }

    init(kind: Kind, text: String?) { self.kind = kind; self.kindRaw = kind.rawValue; self.text = text }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        task = try? c.decodeIfPresent(String.self, forKey: .id)
        chat = try? c.decodeIfPresent(String.self, forKey: .chat)
        if chat?.isEmpty == true { chat = nil }
        msg = try? c.decodeIfPresent(String.self, forKey: .msg)
        kindRaw = (try? c.decodeIfPresent(String.self, forKey: .kind)) ?? ""
        kind = Kind(rawValue: kindRaw) ?? .other
        text = try? c.decodeIfPresent(String.self, forKey: .text)
        viewpoints = try? c.decodeIfPresent([Viewpoint].self, forKey: .viewpoints)
        found = try? c.decodeIfPresent(Found.self, forKey: .found)
        frame = FrameID.decode(c, .frame) ?? found?.frame
        frames = FrameID.decodeList(c, .frames)
        tool = try? c.decodeIfPresent(String.self, forKey: .tool)
        phase = try? c.decodeIfPresent(String.self, forKey: .phase)
        thumb = try? c.decodeIfPresent(String.self, forKey: .thumb)
        x = dnum(c, .x); y = dnum(c, .y)
        if let t = dnum(c, .at) ?? dnum(c, .ts), t > 1e9 { at = Date(timeIntervalSince1970: t) }  // hub stamps `ts`
        // Stored chats (this phone's archive, the hub's agent_chat history) carry the user's turns: `_local` on ours,
        // decoder userInfo `.chatHistory` for the hub's. A live `kind:"user"` is the hub echoing an agent_task.
        let history = d.userInfo[.chatHistory] as? Bool == true
        if kindRaw == "task", history { kind = .user }
        if kind == .user, !(history || (try? c.decodeIfPresent(Bool.self, forKey: ._local)) == true) { hubEcho = true }
    }
    /// Wire-shaped JSON (what the hub sends, plus `at` and `_local` on user rows) for the phone's chat archive.
    func encode(to e: Encoder) throws {
        var c = e.container(keyedBy: K.self)
        try c.encodeIfPresent(task, forKey: .id)
        try c.encodeIfPresent(chat, forKey: .chat)
        try c.encodeIfPresent(msg, forKey: .msg)
        try c.encode(kind == .other ? kindRaw : kind.rawValue, forKey: .kind)
        try c.encodeIfPresent(text, forKey: .text)
        try c.encodeIfPresent(viewpoints, forKey: .viewpoints)
        try c.encodeIfPresent(found, forKey: .found)
        try c.encodeIfPresent(frame?.raw, forKey: .frame)
        if !frames.isEmpty { try c.encode(frames.map(\.raw), forKey: .frames) }
        try c.encodeIfPresent(tool, forKey: .tool)
        try c.encodeIfPresent(thumb, forKey: .thumb)
        try c.encodeIfPresent(x, forKey: .x)
        try c.encodeIfPresent(y, forKey: .y)
        try c.encode(at.timeIntervalSince1970, forKey: .at)
        if kind == .user { try c.encode(true, forKey: ._local) }
    }
    enum K: String, CodingKey { case id, msg, chat, kind, text, viewpoints, found, frame, frames, tool, phase, thumb, x, y, at, ts, _local }
}

extension CodingUserInfoKey {
    /// Decoding a stored chat (hub `agent_chat` or this phone's archive): user turns are real rows.
    nonisolated static let chatHistory = CodingUserInfoKey(rawValue: "go2.chatHistory")!
}

/// One past chat `{chat, title, updated, n}` (hub `agent_chats` list, or this phone's archive index).
nonisolated struct ChatSummary: Codable, Equatable, Sendable, Identifiable {
    var chat: String
    var title: String
    var updated: Date
    var n: Int
    var id: String { chat }

    init(chat: String, title: String, updated: Date, n: Int) { self.chat = chat; self.title = title; self.updated = updated; self.n = n }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        guard let id = (try? c.decodeIfPresent(String.self, forKey: .chat)) ?? (try? c.decodeIfPresent(String.self, forKey: .id)),
              !id.isEmpty else { throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "chat without id")) }
        chat = id
        title = ((try? c.decodeIfPresent(String.self, forKey: .title)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        // unix seconds (ms if huge), or an ISO-8601 string
        if let t = dnum(c, .updated) { updated = Date(timeIntervalSince1970: t > 1e11 ? t / 1000 : t) }
        else if let s = try? c.decodeIfPresent(String.self, forKey: .updated), let dt = ISO8601DateFormatter().date(from: s) { updated = dt }
        else { updated = .distantPast }
        n = dnum(c, .n).map { Int($0) } ?? 0
    }
    func encode(to e: Encoder) throws {
        var c = e.container(keyedBy: K.self)
        try c.encode(chat, forKey: .chat); try c.encode(title, forKey: .title)
        try c.encode(updated.timeIntervalSince1970, forKey: .updated); try c.encode(n, forKey: .n)
    }
    enum K: String, CodingKey { case chat, id, title, updated, n }

    /// Title from the first message: its first words, at most ~40 characters.
    static func title(from text: String) -> String {
        let words = text.split(whereSeparator: { $0.isWhitespace })
        var out = ""
        for w in words {
            let next = out.isEmpty ? String(w) : out + " " + w
            if next.count > 40 { return out.isEmpty ? String(next.prefix(40)) + "…" : out + "…" }
            out = next
        }
        return out
    }

    /// `{"t":"agent_chats","chats":[...]}` (or `list` / a bare array). Bad rows skipped; nil if unreadable.
    static func parseList(_ data: Data) -> [ChatSummary]? {
        struct Lossy: Decodable {
            var items: [ChatSummary]
            init(from d: Decoder) throws {
                var u = try d.unkeyedContainer()
                var out: [ChatSummary] = []
                while !u.isAtEnd { if let s = try? u.decode(ChatSummary.self) { out.append(s) } else { _ = try? u.decode(Skip.self) } }
                items = out
            }
        }
        struct Wrapped: Decodable { var chats: Lossy?; var list: Lossy? }
        if let w = try? JSONDecoder().decode(Wrapped.self, from: data), let l = w.chats ?? w.list { return l.items }
        if let l = try? JSONDecoder().decode(Lossy.self, from: data) { return l.items }
        return nil
    }
}

/// `{"t":"agent_chat","chat":...,"events":[...]}`: a past chat's feed (user turns included), bad rows skipped.
nonisolated struct ChatHistory: Decodable, Sendable {
    var chat: String?
    var events: [AgentEvent]
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        chat = try? c.decodeIfPresent(String.self, forKey: .chat)
        var out: [AgentEvent] = []
        if var u = try? c.nestedUnkeyedContainer(forKey: .events) {
            while !u.isAtEnd { if let e = try? u.decode(AgentEvent.self) { out.append(e) } else { _ = try? u.decode(Skip.self) } }
        }
        events = out
    }
    enum K: String, CodingKey { case chat, events }

    static func parse(_ data: Data) -> ChatHistory? {
        let dec = JSONDecoder()
        dec.userInfo[.chatHistory] = true
        return try? dec.decode(ChatHistory.self, from: data)
    }
}

/// GET /memory/coverage → {res, origin:[x,y], w, h, b64} (uint8 per cell: 0 unseen, 1 seen; row-major, row 0 = lowest y).
/// Same grid frame/extent as the map cloud (frame M) unless the payload says `frame: "odom"`.
nonisolated struct Coverage: Sendable, Equatable {
    var res: Double
    var originX: Double, originY: Double
    var w: Int, h: Int
    var cells: Data
    var inOdomFrame = false

    var seenCount: Int { cells.reduce(0) { $0 + ($1 > 0 ? 1 : 0) } }

    static func parse(_ data: Data) -> Coverage? {
        struct J: Decodable {
            var res: Double
            var origin: [Double]
            var w: Int
            var h: Int
            var b64: String
            var frame: String?
        }
        guard let j = try? JSONDecoder().decode(J.self, from: data), j.res > 0, j.origin.count >= 2,
              j.w > 0, j.h > 0, j.w * j.h <= 16_000_000,
              let cells = Data(base64Encoded: j.b64), cells.count >= j.w * j.h else { return nil }
        return Coverage(res: j.res, originX: j.origin[0], originY: j.origin[1], w: j.w, h: j.h,
                        cells: cells.prefix(j.w * j.h), inOdomFrame: j.frame?.lowercased() == "odom")
    }

    /// RGBA8 pixels, image row 0 = the grid's highest y (so the image reads north-up when laid on the floor).
    /// Seen cells get `seen`, unseen stay clear.
    func rgba(seen: (UInt8, UInt8, UInt8, UInt8)) -> [UInt8] {
        var px = [UInt8](repeating: 0, count: w * h * 4)
        cells.withUnsafeBytes { b in
            for gy in 0..<h {
                let row = (h - 1 - gy) * w * 4
                for gx in 0..<w where b[gy * w + gx] > 0 {
                    let o = row + gx * 4
                    px[o] = seen.0; px[o + 1] = seen.1; px[o + 2] = seen.2; px[o + 3] = seen.3
                }
            }
        }
        return px
    }
}
