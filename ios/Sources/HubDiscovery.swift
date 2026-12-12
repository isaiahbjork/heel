import Foundation
import Network

/// A hub address the app can open (from Bonjour or typed by hand).
struct HubAddress: Hashable, Codable, Sendable {
    var host: String
    var port: Int
    var name: String?

    var label: String { name ?? "\(host):\(port)" }

    /// host for a URL: IPv6 literals in brackets, interface scope percent-escaped.
    var urlHost: String {
        if host.contains(":") {
            return "[" + host.replacingOccurrences(of: "%", with: "%25") + "]"
        }
        return host
    }

    func url(_ scheme: String, _ path: String) -> URL? {
        URL(string: "\(scheme)://\(urlHost):\(port)\(path)")
    }

    /// Parses "host", "host:port", "[v6]:port". Default port 8765 (contract).
    static func parse(_ text: String) -> HubAddress? {
        var t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for p in ["http://", "ws://"] where t.lowercased().hasPrefix(p) { t = String(t.dropFirst(p.count)) }
        if let slash = t.firstIndex(of: "/") { t = String(t[..<slash]) }
        guard !t.isEmpty else { return nil }
        if t.hasPrefix("["), let close = t.firstIndex(of: "]") {
            let h = String(t[t.index(after: t.startIndex)..<close])
            let rest = t[t.index(after: close)...]
            let port = rest.hasPrefix(":") ? Int(rest.dropFirst()) : 8765
            guard let port, (1...65535).contains(port) else { return nil }
            return HubAddress(host: h, port: port)
        }
        let parts = t.split(separator: ":", omittingEmptySubsequences: false)
        if parts.count == 2 {
            guard let port = Int(parts[1]), (1...65535).contains(port), !parts[0].isEmpty else { return nil }
            return HubAddress(host: String(parts[0]), port: port)
        }
        guard parts.count == 1 else { return nil }
        return HubAddress(host: t, port: 8765)
    }
}

/// Browses `_go2hub._tcp` and resolves each service to an IPv4 host:port.
@Observable
final class HubDiscovery {
    struct Found: Identifiable, Hashable {
        let id: String // service name
        var address: HubAddress?
    }

    private(set) var found: [Found] = []
    private(set) var browsing = false
    private(set) var error: String?

    private var browser: NWBrowser?
    private var resolvers: [String: NWConnection] = [:]

    func start() {
        guard browser == nil else { return }
        let b = NWBrowser(for: .bonjour(type: "_go2hub._tcp", domain: nil), using: .tcp)
        b.stateUpdateHandler = { [weak self] state in
            Task { @MainActor in self?.browserState(state) }
        }
        b.browseResultsChangedHandler = { [weak self] results, _ in
            let names = results.compactMap { r -> (String, NWEndpoint)? in
                if case let .service(name, _, _, _) = r.endpoint { return (name, r.endpoint) }
                return nil
            }
            Task { @MainActor in self?.update(names) }
        }
        b.start(queue: .main)
        browser = b
        browsing = true
    }

    func stop() {
        browser?.cancel()
        browser = nil
        browsing = false
        resolvers.values.forEach { $0.cancel() }
        resolvers.removeAll()
    }

    private func browserState(_ state: NWBrowser.State) {
        switch state {
        case .failed(let e), .waiting(let e):
            // -65555 NoAuth = local network permission denied.
            error = "\(e)".contains("-65555")
                ? "Local network access is off. Turn it on in Settings, Go2."
                : "Can't browse the network: \(e.localizedDescription)"
        case .ready:
            error = nil
        default: break
        }
    }

    private func update(_ services: [(String, NWEndpoint)]) {
        let names = Set(services.map(\.0))
        found.removeAll { !names.contains($0.id) }
        for (name, endpoint) in services where !found.contains(where: { $0.id == name }) {
            found.append(Found(id: name, address: nil))
            resolve(name, endpoint)
        }
        found.sort { $0.id < $1.id }
    }

    /// Opens a throwaway TCP connection to the service to learn its address (prefer IPv4).
    private func resolve(_ name: String, _ endpoint: NWEndpoint) {
        let params = NWParameters.tcp
        if let ip = params.defaultProtocolStack.internetProtocol as? NWProtocolIP.Options {
            ip.version = .v4
        }
        let c = NWConnection(to: endpoint, using: params)
        resolvers[name] = c
        c.stateUpdateHandler = { [weak self] state in
            guard case .ready = state, let remote = c.currentPath?.remoteEndpoint,
                  case let .hostPort(host, port) = remote else { return }
            var h = "\(host)"
            if let pct = h.firstIndex(of: "%"), !h.contains(":") { h = String(h[..<pct]) }
            let addr = HubAddress(host: h, port: Int(port.rawValue), name: name)
            c.cancel()
            Task { @MainActor in
                guard let self else { return }
                self.resolvers[name] = nil
                if let i = self.found.firstIndex(where: { $0.id == name }) { self.found[i].address = addr }
            }
        }
        c.start(queue: .main)
    }
}
