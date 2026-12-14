import SwiftUI
import UIKit
import UserNotifications

// Dog trip reports (hub go2hub/reports.py): one bundle per finished agent task, Watch-triggered or Ask.
// GET /reports (list), /reports/<id> (JSON), /reports/<id>/<n>.jpg, /reports/<id>.pdf. Pilot paired (X-Pair-Code).

// MARK: - notifications

/// Local notifications for Watch: a rule fired (camera_event with `rule`), the dog's report is ready (report_ready).
/// App in the foreground or background only; real APNs push with the app closed is a later step.
enum WatchNotify {
    private static var posted = Set<String>()
    private static let presenter = NotifyPresenter()

    /// Asks once (the system remembers the answer); called when the Watch screen opens.
    static func ask() {
        let c = UNUserNotificationCenter.current()
        c.delegate = presenter
        c.requestAuthorization(options: [.alert, .sound, .badge]) { _, _ in }
    }

    static func ruleFired(_ e: CameraEvent) {
        guard let r = e.rule else { return }
        var body = r.verdict ?? e.description ?? e.label
        if r.action == "dispatch" || e.dispatch != nil {
            body += e.dispatch?.status == "refused" ? " · dog not sent" : " · sending the dog"
        }
        post(id: "rule-\(e.id)", title: "Watch: \(r.text)", body: body)
    }

    static func reportReady(id: String, title: String?, status: String?) {
        let body = status == "done" ? (title ?? "The dog is back with photos") : (title ?? "The trip ended")
        post(id: "report-\(id)", title: "Dog report ready", body: body)
    }

    private static func post(id: String, title: String, body: String) {
        guard !posted.contains(id) else { return }
        posted.insert(id)
        let c = UNUserNotificationCenter.current()
        if c.delegate == nil { c.delegate = presenter }
        let n = UNMutableNotificationContent()
        n.title = title
        n.body = body
        n.sound = .default
        n.threadIdentifier = "watch"
        c.add(UNNotificationRequest(identifier: id, content: n, trigger: nil))
    }
}

/// Shows Watch notifications as banners while the app is open too.
nonisolated final class NotifyPresenter: NSObject, UNUserNotificationCenterDelegate, Sendable {
    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        [.banner, .list, .sound]
    }
}

// MARK: - models

struct ReportRow: Decodable, Identifiable, Hashable {
    let id: String
    var kind: String?
    var title: String?
    var rule: String?
    var camera: String?
    var status: String?
    var started: Double?
    var thumb: String?
    var line: String?
}

struct Report: Decodable, Identifiable {
    struct Img: Decodable, Hashable { let n: Int; let role: String; var caption: String?; let url: String }
    struct Step: Decodable, Hashable { var ts: Double?; var kind: String?; var text: String? }
    struct Found: Decodable, Hashable { var x: Double?; var y: Double?; var dist_m: Double? }
    let id: String
    var kind: String?
    var title: String?
    var kicker: String?
    var rule: String?
    var request: String?
    var status: String?
    var status_text: String?
    var result: String?
    var found: Found?
    var started: Double?
    var duration_s: Double?
    var legs: Int?
    var calls: Int?
    var images: [Img]?
    var timeline: [Step]?
}

enum ReportsAPI {
    static func request(_ hub: HubClient, _ path: String, timeout: TimeInterval = 8) -> URLRequest? {
        guard let a = hub.address, let url = a.url("http", path) else { return nil }
        var r = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
        if let code = PairingStore.code(for: a) { r.setValue(code, forHTTPHeaderField: "X-Pair-Code") }
        return r
    }

    static func data(_ hub: HubClient, _ path: String, timeout: TimeInterval = 8) async -> (Data, Int)? {
        guard let req = request(hub, path, timeout: timeout),
              let (d, resp) = try? await URLSession.shared.data(for: req), let h = resp as? HTTPURLResponse else { return nil }
        return (d, h.statusCode)
    }

    private static var images: [String: UIImage] = [:]

    static func image(_ hub: HubClient, _ path: String) async -> UIImage? {
        if let i = images[path] { return i }
        guard let (d, code) = await data(hub, path), code == 200, let i = UIImage(data: d) else { return nil }
        if images.count > 80 { images.removeAll() }
        images[path] = i
        return i
    }

    static func url(_ path: String) -> String {
        path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? path
    }
}

@MainActor
@Observable
final class ReportsModel {
    var rows: [ReportRow]? = nil
    var error: String?

    func load(_ hub: HubClient) async {
        guard let (d, code) = await ReportsAPI.data(hub, "/reports") else { error = "Hub not reachable"; return }
        switch code {
        case 200:
            struct L: Decodable { let reports: [ReportRow] }
            rows = (try? JSONDecoder().decode(L.self, from: d))?.reports ?? []
            error = nil
        case 403: rows = rows ?? []; error = "Pair as pilot to see the dog's reports"
        case 404: rows = []; error = nil  // an older hub without reports
        default: error = "Reports not reachable (\(code))"
        }
    }
}

// MARK: - list

/// "Reports" on the Watch screen: newest first, glass rows.
struct ReportsSection: View {
    @Environment(HubClient.self) private var hub
    @State private var model = ReportsModel()
    @State private var open: ReportRow?

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s2) {
            Text("Reports").font(TypeScale.heading).foregroundStyle(Tok.textPrimary)
                .padding(.top, DS.Space.s3)
            if let e = model.error {
                Text(e).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
            }
            if let rows = model.rows {
                if rows.isEmpty {
                    Text("No reports yet. Each time the dog goes out for a rule or a question, its photos and findings land here.")
                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                }
                ForEach(rows.prefix(30)) { r in
                    Button { open = r } label: { row(r) }.buttonStyle(.plain)
                }
            }
        }
        .task(id: hub.reportsVersion) {
            await model.load(hub)
        }
        .sheet(item: $open) { r in ReportView(id: r.id).environment(hub) }
    }

    private func row(_ r: ReportRow) -> some View {
        HStack(alignment: .center, spacing: DS.Space.s3) {
            ZStack {
                if let t = r.thumb { HubImage(path: t) } else {
                    Image(systemName: "doc.text.image").foregroundStyle(Tok.textSecondary)
                }
            }
            .frame(width: 64, height: 48)
            .clipShape(RoundedRectangle(cornerRadius: DS.Radius.md - 4, style: .continuous))
            VStack(alignment: .leading, spacing: 2) {
                Text(r.title ?? "Dog report").font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1)
                HStack(spacing: DS.Space.s1 + 2) {
                    Circle().fill(statusColor(r.status)).frame(width: 7, height: 7)
                    Text(when(r.started) + (r.kind == "watch" ? " · Watch" : " · Ask"))
                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1)
                }
                if let l = r.line, !l.isEmpty {
                    Text(l).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1)
                }
            }
            Spacer(minLength: 0)
            Image(systemName: "chevron.right").font(.system(size: 12, weight: .semibold)).foregroundStyle(Tok.textSecondary)
        }
        .padding(DS.Space.s3)
        .contentShape(Rectangle())
        .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous), interactive: true)
        .accessibilityElement(children: .combine)
    }
}

private func statusColor(_ s: String?) -> Color {
    switch s {
    case "done": Tone.success.fg
    case "failed": Tone.critical.fg
    default: Tone.warning.fg
    }
}

private func when(_ ts: Double?) -> String {
    guard let ts else { return "" }
    let d = Date(timeIntervalSince1970: ts)
    return Calendar.current.isDateInToday(d)
        ? d.formatted(date: .omitted, time: .shortened)
        : d.formatted(.dateTime.month(.abbreviated).day().hour().minute())
}

/// A hub image fetched with the pair code (AsyncImage can't send headers).
struct HubImage: View {
    @Environment(HubClient.self) private var hub
    let path: String
    var fit = false
    var onLoad: ((UIImage) -> Void)? = nil
    @State private var img: UIImage?

    var body: some View {
        Group {
            if let img {
                Image(uiImage: img).resizable().aspectRatio(contentMode: fit ? .fit : .fill)
            } else {
                Rectangle().fill(Tok.textSecondary.opacity(0.12))
            }
        }
        .task(id: path) {
            img = await ReportsAPI.image(hub, ReportsAPI.url(path))
            if let img { onLoad?(img) }
        }
    }
}

// MARK: - one report

struct ReportView: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss
    let id: String
    @State private var rep: Report?
    @State private var error: String?
    @State private var viewer: ViewerImage?
    @State private var pdf: PDFFile?
    @State private var exporting = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.s3) {
                HStack {
                    Spacer()
                    Button { dismiss() } label: {
                        Image(systemName: "xmark").font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(Tok.textPrimary).frame(width: 36, height: 36)
                    }
                    .glassPanel(Circle(), interactive: true)
                    .accessibilityLabel("Close")
                }
                if let rep { content(rep) } else {
                    Text(error ?? "Loading…").font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                }
            }
            .padding(DS.Space.s4)
        }
        .scrollIndicators(.hidden)
        .task { await load() }
        .fullScreenCover(item: $viewer) { ImageViewer(item: $0) }
        .sheet(item: $pdf) { ShareSheet(items: [$0.url]) }
    }

    private func load() async {
        guard let (d, code) = await ReportsAPI.data(hub, "/reports/\(ReportsAPI.url(id))") else { error = "Hub not reachable"; return }
        if code == 200, let r = try? JSONDecoder().decode(Report.self, from: d) { rep = r } else { error = "Report not found (\(code))" }
    }

    @ViewBuilder
    private func content(_ r: Report) -> some View {
        card {
            Text((r.kicker ?? "Dog report").uppercased()).font(TypeScale.caption).tracking(0.8).foregroundStyle(Tok.textSecondary)
            Text(r.title ?? "Dog report").font(TypeScale.title).foregroundStyle(Tok.textPrimary)
            HStack(spacing: DS.Space.s1 + 2) {
                Circle().fill(statusColor(r.status)).frame(width: 7, height: 7)
                Text([r.status_text, when(r.started)].compactMap { $0 }.joined(separator: " · "))
                    .font(TypeScale.caption).foregroundStyle(statusColor(r.status))
            }
        }
        card {
            label(r.rule != nil ? "Rule" : "Request")
            Text(r.rule ?? r.request ?? "").font(TypeScale.body.weight(.medium)).foregroundStyle(Tok.textPrimary).lineLimit(6)
            label("Trip").padding(.top, DS.Space.s1)
            Text(trip(r)).font(TypeScale.numeral).foregroundStyle(Tok.textPrimary)
            if let f = r.found, let x = f.x, let y = f.y {
                label("Found at").padding(.top, DS.Space.s1)
                Text(String(format: "(%.1f, %.1f)", x, y) + (f.dist_m.map { String(format: " · %.1f m from the dog", $0) } ?? ""))
                    .font(TypeScale.numeral).foregroundStyle(Tok.textPrimary)
            }
        }
        let imgs = r.images ?? []
        if let t = imgs.first(where: { $0.role == "trigger" }) {
            card {
                label("What the camera saw (the trigger)")
                photo(t, height: 200)
            }
        }
        if let res = r.result, !res.isEmpty {
            card {
                label("Result")
                Text(res).font(TypeScale.body).foregroundStyle(Tok.textPrimary)
            }
        }
        let dog = imgs.filter { $0.role != "trigger" }
        if !dog.isEmpty {
            card {
                label("What the dog saw")
                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.s2), GridItem(.flexible())], spacing: DS.Space.s2) {
                    ForEach(dog, id: \.n) { photo($0, height: 110) }
                }
            }
        }
        if let tl = r.timeline, !tl.isEmpty {
            card {
                label("Steps")
                ForEach(Array(tl.enumerated()), id: \.offset) { _, s in
                    HStack(alignment: .firstTextBaseline, spacing: DS.Space.s3) {
                        Text(s.ts.map { Date(timeIntervalSince1970: $0).formatted(date: .omitted, time: .standard) } ?? "")
                            .font(TypeScale.caption.monospacedDigit()).foregroundStyle(Tok.textSecondary)
                            .frame(width: 84, alignment: .leading)
                        Text(s.text ?? "").font(TypeScale.caption).foregroundStyle(Tok.textPrimary)
                        Spacer(minLength: 0)
                    }
                    .padding(.vertical, 3)
                }
            }
        }
        Button { Task { await exportPDF() } } label: {
            Label(exporting ? "Making PDF…" : "Export PDF", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity)
        }
        .buttonStyle(PillButtonStyle(kind: .primary))
        .disabled(exporting)
        if let error, rep != nil {
            Text(error).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
        }
    }

    private func trip(_ r: Report) -> String {
        var p = [String(format: "%.0f s", r.duration_s ?? 0), "\(r.legs ?? 0) legs"]
        if let c = r.calls { p.append("\(c) agent steps") }
        return p.joined(separator: " · ")
    }

    private func label(_ s: String) -> some View {
        Text(s).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
    }

    private func card<C: View>(@ViewBuilder _ c: () -> C) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s2) { c() }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(DS.Space.s4)
            .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
    }

    private func photo(_ i: Report.Img, height: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s1) {
            // fill images sized by an empty box + overlay: a .fill image's own size never widens the grid cell or
            // the card (they overlapped and pushed the cards to the screen edges)
            Color.clear
                .frame(maxWidth: .infinity).frame(height: height)
                .overlay { HubImage(path: i.url) }
                .clipShape(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
                .contentShape(Rectangle())
                .onTapGesture {
                    Task { if let img = await ReportsAPI.image(hub, ReportsAPI.url(i.url)) { viewer = ViewerImage(image: img, caption: i.caption) } }
                }
                .accessibilityAddTraits(.isButton)
                .accessibilityLabel(i.caption ?? "Photo")
            if let c = i.caption {
                Text(c).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(2)
            }
        }
    }

    private func exportPDF() async {
        exporting = true
        defer { exporting = false }
        guard let (d, code) = await ReportsAPI.data(hub, "/reports/\(ReportsAPI.url(id)).pdf", timeout: 90) else {
            error = "Hub not reachable"; return
        }
        guard code == 200, d.starts(with: Array("%PDF".utf8)) else { error = "PDF not made (\(code))"; return }
        let name = (rep?.title ?? "Dog report").replacingOccurrences(of: "/", with: "-").prefix(60)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name).pdf")
        do {
            try d.write(to: url, options: .atomic)
            error = nil
            pdf = PDFFile(url: url)
        } catch {
            self.error = "Could not save the PDF"
        }
    }
}

struct PDFFile: Identifiable { let id = UUID(); let url: URL }

/// The system share sheet (Save to Files, Mail, AirDrop...).
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
