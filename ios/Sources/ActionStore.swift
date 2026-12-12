import Foundation

/// One sport command from the hub's catalog (contract: "Actions catalog" in docs/PROTOCOL.md, `GET /actions`).
struct ActionItem: Decodable, Identifiable, Equatable {
    struct Param: Decodable, Equatable {
        struct Option: Decodable, Equatable { var value: Double; var label: String }
        var key: String
        var kind: String  // bool | enum | float
        var label: String
        var defaultNumber: Double?
        var defaultBool: Bool?
        var min: Double?, max: Double?
        var options: [Option] = []

        init(from d: Decoder) throws {
            let c = try d.container(keyedBy: K.self)
            key = try c.decode(String.self, forKey: .key)
            kind = (try? c.decode(String.self, forKey: .kind)) ?? "float"
            label = (try? c.decode(String.self, forKey: .label)) ?? key
            defaultBool = try? c.decode(Bool.self, forKey: .default)
            defaultNumber = defaultBool == nil ? c.num(.default) : nil
            min = c.num(.min); max = c.num(.max)
            options = (try? c.decode([Option].self, forKey: .options)) ?? []
        }
        enum K: String, CodingKey { case key, kind, label, `default`, min, max, options }
    }

    var name: String
    var label: String
    var category: String
    var risk: String  // safe | caution | danger
    var icon: String
    var params: [Param] = []
    var toggle = false
    var state: Bool?
    var ui = true
    var supported: Bool?
    var note: String?
    var id: String { name }

    init(name: String, label: String, category: String, icon: String, risk: String = "safe") {
        self.name = name; self.label = label; self.category = category; self.icon = icon; self.risk = risk
    }

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        name = try c.decode(String.self, forKey: .name)
        label = (try? c.decode(String.self, forKey: .label)) ?? name
        category = (try? c.decode(String.self, forKey: .category)) ?? "basic"
        risk = (try? c.decode(String.self, forKey: .risk)) ?? "safe"
        icon = (try? c.decode(String.self, forKey: .icon)) ?? "circle"
        params = (try? c.decode([Param].self, forKey: .params)) ?? []
        toggle = (try? c.decode(Bool.self, forKey: .toggle)) ?? false
        state = try? c.decodeIfPresent(Bool.self, forKey: .state)
        ui = (try? c.decode(Bool.self, forKey: .ui)) ?? true
        supported = try? c.decodeIfPresent(Bool.self, forKey: .supported)
        note = try? c.decodeIfPresent(String.self, forKey: .note)
    }
    enum K: String, CodingKey { case name, label, category, risk, icon, params, toggle, state, ui, supported, note }

    var isDanger: Bool { risk == "danger" }
    var isCaution: Bool { risk == "caution" }
    /// Opens the parameter sheet on tap (settings with a value). Toggles flip on tap instead.
    var needsSheet: Bool { !toggle && !params.isEmpty }
}

/// `{"t":"action_result"}` from the hub.
struct ActionResult: Decodable, Equatable {
    var name: String
    var status: String  // running | done | sent | rejected | timeout | blocked | refused
    var code: Int?
    var reason: String?
    var at = Date()

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: K.self)
        name = try c.decode(String.self, forKey: .name)
        status = (try? c.decode(String.self, forKey: .status)) ?? "refused"
        code = try? c.decodeIfPresent(Int.self, forKey: .code)
        reason = try? c.decodeIfPresent(String.self, forKey: .reason)
    }
    enum K: String, CodingKey { case name, status, code, reason }

    var isFailure: Bool { ["rejected", "timeout", "blocked", "refused"].contains(status) }
    var isRunning: Bool { status == "running" }
}

/// The catalog the hub serves, plus the latest result per command. Owned by HubClient.
@Observable
final class ActionStore {
    static let categories = ["basic", "social", "dance", "pose", "gait", "setting", "acrobatic"]
    static let categoryLabels = ["basic": "Basics", "social": "Social", "dance": "Dance", "pose": "Pose",
                                 "gait": "Gaits", "setting": "Settings", "acrobatic": "Tricks"]

    private(set) var items: [ActionItem] = []
    private(set) var pinned: [String] = ["stand", "lie_down", "sit_down"]
    private(set) var results: [String: ActionResult] = [:]
    /// Last result line for the status strip (newest first).
    private(set) var lastResult: ActionResult?
    /// The hub has no `/actions` (older hub): only Stand and Lie down, on their legacy names.
    private(set) var legacyHub = false
    private(set) var table: String?

    @ObservationIgnored private var loadTask: Task<Void, Never>?
    /// Toggle value sent and not answered yet; becomes `state` on a code 0.
    @ObservationIgnored private var pendingToggle: [String: Bool] = [:]

    func willSend(_ name: String, toggleOn: Bool?) {
        if let toggleOn { pendingToggle[name] = toggleOn }
    }

    func item(_ name: String) -> ActionItem? { items.first { $0.name == name } }

    var pinnedItems: [ActionItem] {
        if legacyHub || items.isEmpty {
            return [ActionItem(name: "stand", label: "Stand", category: "basic", icon: "figure.stand"),
                    ActionItem(name: "sit", label: "Lie down", category: "basic", icon: "arrow.down.to.line"),
                    ActionItem(name: "sit_down", label: "Sit", category: "basic", icon: "chair.fill")]
        }
        return pinned.compactMap(item)
    }

    /// Everything after the pinned three, grouped in catalog category order.
    var groups: [(category: String, items: [ActionItem])] {
        let rest = items.filter { $0.ui && !pinned.contains($0.name) }
        return Self.categories.compactMap { cat in
            let g = rest.filter { $0.category == cat }
            return g.isEmpty ? nil : (cat, g)
        }
    }

    func load(from addr: HubAddress) {
        loadTask?.cancel()
        loadTask = Task { [weak self] in
            guard let url = addr.url("http", "/actions") else { return }
            for attempt in 0..<20 {
                if Task.isCancelled { return }
                if let (data, resp) = try? await URLSession.shared.data(from: url),
                   let http = resp as? HTTPURLResponse {
                    if http.statusCode == 404 { self?.legacyHub = true; return }
                    if http.statusCode == 200, let self, self.apply(listing: data) { return }
                }
                try? await Task.sleep(for: .seconds(min(5, 1 + attempt)))
            }
        }
    }

    @discardableResult
    func apply(listing data: Data) -> Bool {
        struct Listing: Decodable { var items: [ActionItem]; var pinned: [String]?; var table: String? }
        guard let l = try? JSONDecoder().decode(Listing.self, from: data) else { return false }
        items = l.items
        if let p = l.pinned, !p.isEmpty { pinned = p }
        table = l.table
        legacyHub = false
        return true
    }

    func apply(result data: Data) {
        guard var r = try? JSONDecoder().decode(ActionResult.self, from: data) else { return }
        r.at = Date()
        results[r.name] = r
        lastResult = r
        // Mirror what the hub records, so the chip greys out / flips without a refetch.
        if let i = items.firstIndex(where: { $0.name == r.name }), r.status == "done" || r.status == "rejected" {
            if r.code == 3203 { items[i].supported = false }
            if r.code == 0 { items[i].supported = true }
            if r.status == "done", let on = pendingToggle[r.name] { items[i].state = on }
        }
        if !r.isRunning { pendingToggle[r.name] = nil }
    }

    /// Toggle state as the app should show it: the last value the dog accepted.
    func toggleOn(_ name: String) -> Bool { item(name)?.state ?? false }

    func reset() {
        loadTask?.cancel()
        items = []
        results = [:]
        pendingToggle = [:]
        lastResult = nil
        legacyHub = false
        table = nil
    }
}
