import SwiftUI

/// Watch: standing orders for the fixed cameras (Watch rules, contract v1.1 via the hub's /watch/rules).
/// See what's running, switch a rule on / off, add one in plain words, delete. The camera itself sits on top.
struct WatchRule: Decodable, Identifiable, Hashable {
    let id: String
    let text: String
    var action: String?
    var labels: [String]?
    var active: Bool?
    var enabled: Bool?
    var fires: Int?
    var activeUntil: String?

    enum CodingKeys: String, CodingKey {
        case id, text, action, labels, active, enabled, fires
        case activeUntil = "active_until"
    }
}

@MainActor
@Observable
final class WatchRulesModel {
    var rules: [WatchRule]? = nil
    var error: String?
    var busy = false

    private func request(_ hub: HubClient, _ path: String, method: String = "GET", body: [String: Any]? = nil) -> URLRequest? {
        guard let a = hub.address, let url = a.url("http", path) else { return nil }
        var r = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: method == "POST" ? 60 : 6)
        r.httpMethod = method
        if let code = PairingStore.code(for: a) { r.setValue(code, forHTTPHeaderField: "X-Pair-Code") }
        if let body {
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
            r.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        return r
    }

    func load(_ hub: HubClient) async {
        guard let req = request(hub, "/watch/rules") else { return }
        guard let (data, resp) = try? await URLSession.shared.data(for: req), let http = resp as? HTTPURLResponse else {
            error = "Hub not reachable"; return
        }
        switch http.statusCode {
        case 200:
            struct L: Decodable { let rules: [WatchRule] }
            rules = (try? JSONDecoder().decode(L.self, from: data))?.rules ?? []
            error = nil
        case 403: rules = rules ?? []; error = "Pair as pilot to see and change rules"
        case 404: rules = nil; error = "Watch is not running on this hub"
        default: error = "Watch not reachable (\(http.statusCode))"
        }
    }

    func toggle(_ hub: HubClient, _ r: WatchRule) async {
        guard let req = request(hub, "/watch/rules", method: "POST", body: ["id": r.id, "enabled": r.enabled == false]) else { return }
        _ = try? await URLSession.shared.data(for: req)
        await load(hub)
    }

    func delete(_ hub: HubClient, _ r: WatchRule) async {
        guard let req = request(hub, "/watch/rules/\(r.id)", method: "DELETE") else { return }
        _ = try? await URLSession.shared.data(for: req)
        await load(hub)
    }

    func add(_ hub: HubClient, _ text: String) async -> Bool {
        guard let req = request(hub, "/watch/rules", method: "POST", body: ["text": text, "created_by": "app"]) else { return false }
        busy = true; defer { busy = false }
        guard let (_, resp) = try? await URLSession.shared.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200 else {
            error = "Not added"; return false
        }
        await load(hub)
        return true
    }
}

struct WatchView: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    @State private var model = WatchRulesModel()
    @State private var text = ""

    var body: some View {
        ModeScaffold(title: "Watch", showTakeControl: false) {
            ScrollView {
                VStack(alignment: .leading, spacing: DS.Space.s3) {
                    CameraRows()
                    if let e = model.error {
                        Text(e).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    }
                    if let rules = model.rules {
                        if rules.isEmpty {
                            Text("No rules yet. Add one in plain words. The camera checks all day; Claude only looks when something matches.")
                                .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                        }
                        ForEach(rules) { r in row(r) }
                    }
                    addRow
                    ReportsSection()
                }
                .padding(.bottom, DS.Space.s3)
            }
            .scrollIndicators(.hidden)
            .scrollClipDisabled()
        }
        .task {
            WatchNotify.ask()
            while !Task.isCancelled {
                await model.load(hub)
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    private func row(_ r: WatchRule) -> some View {
        let off = r.enabled == false
        let on = !off && (r.active ?? false)
        return HStack(alignment: .center, spacing: DS.Space.s3) {
            VStack(alignment: .leading, spacing: 3) {
                Text(r.text).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(3)
                HStack(spacing: DS.Space.s1 + 2) {
                    Circle().fill(on ? Tone.success.fg : Tok.textSecondary.opacity(0.5)).frame(width: 7, height: 7)
                    Text(status(r, on: on, off: off)).font(TypeScale.caption).foregroundStyle(on ? Tone.success.fg : Tok.textSecondary)
                        .lineLimit(2)
                }
            }
            Spacer(minLength: 0)
            Toggle("", isOn: Binding(get: { !off }, set: { _ in Task { await model.toggle(hub, r) } }))
                .labelsHidden()
                .accessibilityLabel(off ? "Turn rule on" : "Turn rule off")
        }
        .padding(DS.Space.s3)
        .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
        .contextMenu {
            Button(role: .destructive) { Task { await model.delete(hub, r) } } label: { Label("Delete rule", systemImage: "trash") }
        }
    }

    private func status(_ r: WatchRule, on: Bool, off: Bool) -> String {
        var parts = [off ? "Off" : on ? "Watching now" : "Not active right now"]
        parts.append(r.action == "dispatch" ? "sends the dog" : "notifies")
        if let l = r.labels, !l.isEmpty { parts.append(l.joined(separator: ", ")) }
        if let f = r.fires, f > 0 { parts.append("fired \(f)×") }
        return parts.joined(separator: " · ")
    }

    private var addRow: some View {
        HStack(spacing: DS.Space.s2) {
            TextField("e.g. nobody in the yard today, send the dog", text: $text, axis: .vertical)
                .font(TypeScale.label)
                .lineLimit(1...3)
                .padding(.horizontal, DS.Space.s3).padding(.vertical, DS.Space.s2)
                .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
            Button(model.busy ? "Adding…" : "Add") {
                let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !t.isEmpty else { return }
                Task { if await model.add(hub, t) { text = "" } }
            }
            .buttonStyle(PillButtonStyle(kind: .primary, height: 40))
            .disabled(model.busy || text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
    }
}
