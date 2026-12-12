import Foundation

/// This phone's copy of every Ask chat, so history works even when the hub's copy is gone.
/// One JSON file per chat (wire-shaped events, user turns included) + an index of summaries + deleted ids,
/// in Application Support/go2chats. Small files, written on the main actor after a short debounce.
@MainActor
final class ChatArchive {
    static let cap = 100

    private let dir: URL?
    private(set) var index: [ChatSummary] = []
    /// Chats deleted on this phone: hidden even when the hub still lists them.
    private(set) var deleted: Set<String> = []
    private var pending: [String: [AgentEvent]] = [:]
    private var saveTask: Task<Void, Never>?

    init() {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        dir = base?.appendingPathComponent("go2chats", isDirectory: true)
        if let dir { try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        if let d = read("index.json"), let i = try? JSONDecoder().decode([ChatSummary].self, from: d) { index = i }
        if let d = read("deleted.json"), let s = try? JSONDecoder().decode([String].self, from: d) { deleted = Set(s) }
    }

    /// The stored feed of a chat (user turns as user rows), or nil.
    func load(_ chat: String) -> [AgentEvent]? {
        if let p = pending[chat] { return p }
        guard let d = read(file(chat)) else { return nil }
        let dec = JSONDecoder()
        return try? dec.decode([AgentEvent].self, from: d)
    }

    /// Store a chat's feed (debounced) and refresh its summary.
    func save(_ chat: String, events: [AgentEvent], title: String?) {
        guard !events.isEmpty else { return }
        pending[chat] = events
        let firstUser = events.first(where: { $0.kind == .user })?.text
        let old = index.first(where: { $0.chat == chat })
        let t = (old?.title.isEmpty == false ? old?.title : nil) ?? title ?? firstUser.map(ChatSummary.title(from:)) ?? "Chat"
        let s = ChatSummary(chat: chat, title: t, updated: events.last?.at ?? Date(),
                            n: events.filter { $0.kind == .user }.count)
        index.removeAll { $0.chat == chat }
        index.insert(s, at: 0)
        index.sort { $0.updated > $1.updated }
        deleted.remove(chat)
        scheduleWrite()
    }

    func delete(_ chat: String) {
        index.removeAll { $0.chat == chat }
        pending[chat] = nil
        deleted.insert(chat)
        if let dir { try? FileManager.default.removeItem(at: dir.appendingPathComponent(file(chat))) }
        scheduleWrite()
    }

    /// Write pending chats now (app going to background).
    func flush() {
        saveTask?.cancel(); saveTask = nil
        writeNow()
    }

    private func scheduleWrite() {
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(800))
            guard !Task.isCancelled else { return }
            self?.writeNow()
        }
    }

    private func writeNow() {
        let enc = JSONEncoder()
        for (chat, ev) in pending {
            if let d = try? enc.encode(ev) { write(file(chat), d) }
        }
        pending = [:]
        if index.count > Self.cap {
            for s in index[Self.cap...] { if let dir { try? FileManager.default.removeItem(at: dir.appendingPathComponent(file(s.chat))) } }
            index = Array(index.prefix(Self.cap))
        }
        if let d = try? enc.encode(index) { write("index.json", d) }
        if let d = try? enc.encode(Array(deleted.suffix(500))) { write("deleted.json", d) }
    }

    private func file(_ chat: String) -> String {
        "c_" + (chat.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? chat) + ".json"
    }

    private func read(_ name: String) -> Data? {
        guard let dir else { return nil }
        return try? Data(contentsOf: dir.appendingPathComponent(name))
    }

    private func write(_ name: String, _ d: Data) {
        guard let dir else { return }
        try? d.write(to: dir.appendingPathComponent(name), options: .atomic)
    }
}
