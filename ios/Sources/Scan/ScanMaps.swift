import ARKit
import Foundation
import SwiftUI

// Merged site map on the phone (contract "Merged site map"): name / save / load, and the ARWorldMap saved
// next to each map so that on a later day the phone's AR frame is the saved one again (tag relocalization).

/// hub -> client `map_status`.
struct SiteMapStatus: Decodable, Equatable, Sendable {
    struct T4: Decodable, Equatable, Sendable { var x = 0.0, y = 0.0, z = 0.0, yaw = 0.0 }
    var name: String?
    var saved: Double?
    var localized = false
    var method: String?
    var T_M_odom: T4?
    var residual_m: Double?
    var base_points = 0
    var past_points = 0
    var live_points = 0
    var phone_in_map = false
    var has_phone_frame = false
    var reason: String?

    var points: Int { base_points + past_points + live_points }
}

/// One saved map (`map_list`).
struct SiteMapEntry: Decodable, Equatable, Sendable, Identifiable {
    var name: String
    var saved: Double?
    var base_points: Int?
    var past_points: Int?
    var has_phone_frame = false
    var id: String { name }
}

/// hub -> sender `map_result`.
struct SiteMapResult: Decodable, Equatable, Sendable {
    var op: String
    var ok: Bool
    var name: String?
    var reason: String?
}

/// ARWorldMaps on this phone: Application Support/go2maps/<name>.arworldmap (NSKeyedArchiver, secure coding).
/// The Simulator's fake phone writes an empty marker instead (its fake AR frame is fixed, so it always matches).
enum ARWorldStore {
    static let nameRule = /^[A-Za-z0-9 _.\-]{1,48}$/  // same rule as the hub (sitemap.NAME_RE)

    static func valid(_ name: String) -> Bool { name.wholeMatch(of: nameRule) != nil }

    private static var dir: URL {
        let d = URL.applicationSupportDirectory.appending(path: "go2maps", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    static func url(_ name: String) -> URL { dir.appending(path: "\(name).arworldmap") }

    static func has(_ name: String) -> Bool { FileManager.default.fileExists(atPath: url(name).path) }

    static func write(_ data: Data, name: String) throws {
        try data.write(to: url(name), options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }

    static func load(_ name: String) -> ARWorldMap? {
        guard let d = try? Data(contentsOf: url(name)) else { return nil }
        return try? NSKeyedUnarchiver.unarchivedObject(ofClass: ARWorldMap.self, from: d)
    }
}

/// Map sheet: what map the hub has, save it under a name, load a saved one, place the dog in it.
struct ScanMapsSheet: View {
    @Bindable var scan: ScanController
    /// The sheet covers the host's Stop / Kill bar: Stop stays in its toolbar.
    var onStop: () -> Void = {}
    @State private var name = ""
    @Environment(\.dismiss) private var dismiss

    private var map: SiteMapStatus { scan.link.map }

    var body: some View {
        NavigationStack {
            Form {
                Section("This map") {
                    LabeledContent("Name", value: map.name ?? "Not saved")
                    LabeledContent("Dog placed", value: placedText)
                    LabeledContent("Points", value: "phone \(map.base_points), dog \(map.past_points + map.live_points)")
                    LabeledContent("AR world", value: worldText)
                    if let r = map.reason, !map.localized {
                        Text(r).font(.system(size: 12)).foregroundStyle(DS.ColorToken.textSecondary)
                    }
                }
                Section {
                    TextField("garage", text: $name).textInputAutocapitalization(.never).autocorrectionDisabled()
                    Button("Save map") { scan.saveMap(name.trimmingCharacters(in: .whitespaces)) }
                        .disabled(!ARWorldStore.valid(name.trimmingCharacters(in: .whitespaces)) || !map.localized)
                    if let r = scan.link.mapResult, r.op == "save" {
                        Text(r.ok ? "Saved on the hub as \(r.name ?? "")" : "Not saved: \(r.reason ?? "")")
                            .font(.system(size: 12)).foregroundStyle(r.ok ? DS.ColorToken.successFg : DS.ColorToken.criticalFg)
                    }
                    if let w = scan.worldNote {
                        Text(w).font(.system(size: 12)).foregroundStyle(DS.ColorToken.warningFg)
                    }
                } header: {
                    Text("Save")
                } footer: {
                    Text(saveFooter)
                }
                Section("Saved maps") {
                    if scan.link.maps.isEmpty {
                        Text("None on the hub yet").foregroundStyle(DS.ColorToken.textSecondary)
                    }
                    ForEach(scan.link.maps) { m in
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(m.name).font(.system(size: 15, weight: .medium))
                                Text(entryDetail(m)).font(.system(size: 12)).foregroundStyle(DS.ColorToken.textSecondary)
                            }
                            Spacer(minLength: DS.Space.s2)
                            Button("Load") { scan.loadMap(m.name); dismiss() }.buttonStyle(.bordered)
                        }
                    }
                    if let r = scan.link.mapResult, r.op == "load", !r.ok {
                        Text("Not loaded: \(r.reason ?? "")").font(.system(size: 12)).foregroundStyle(DS.ColorToken.criticalFg)
                    }
                }
                Section {
                    Button("Place by tag") { scan.link.relocalize("tag") }
                    Button("Place by dog LiDAR (no phone)") { scan.link.relocalize("icp") }
                    Button("New empty map", role: .destructive) { scan.newMap() }
                } header: {
                    Text("Place the dog")
                } footer: {
                    Text("Tag: the phone is in the saved AR world and sees the tag. Dog LiDAR: matches what the dog sees now against the map; needs walls or objects within 3 m.")
                }
            }
            .navigationTitle("Map")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Stop") { onStop() }.foregroundStyle(DS.ColorToken.criticalFg).fontWeight(.semibold)
                        .accessibilityLabel("Stop, dog stays standing")
                }
            }
            .onAppear {
                scan.link.mapList()
                if name.isEmpty { name = map.name ?? "" }
            }
        }
    }

    private var placedText: String {
        guard map.localized else { return "No" }
        let how = switch map.method {
        case "tag": "by tag"
        case "tag+icp": "by tag + LiDAR"
        case "icp": "by LiDAR"
        default: "this session"
        }
        if let r = map.residual_m { return String(format: "Yes, %@ (%.0f cm)", how, r * 100) }
        return "Yes, \(how)"
    }

    private var worldText: String {
        switch scan.world {
        case .fresh: "New (this session)"
        case .relocalizing(let n): "Looking for \(n)"
        case .relocalized(let n): "In \(n)"
        }
    }

    private var saveFooter: String {
        let m = scan.mappingStatus
        let state = m == "mapped" ? "AR map ready." : m == "extending" ? "AR map ready (still growing)."
            : "AR map thin: walk the area and look around before saving."
        return "\(state) Saves the merged map on the hub and the AR world on this phone. Align to the tag first: the tag is what ties the two together."
    }

    private func entryDetail(_ m: SiteMapEntry) -> String {
        var s: [String] = []
        if let t = m.saved { s.append(Date(timeIntervalSince1970: t).formatted(date: .abbreviated, time: .shortened)) }
        s.append("\((m.base_points ?? 0) + (m.past_points ?? 0)) pts")
        s.append(ARWorldStore.has(m.name) ? "AR world on phone" : "no AR world on phone")
        if !m.has_phone_frame { s.append("no tag frame") }
        return s.joined(separator: " · ")
    }
}
