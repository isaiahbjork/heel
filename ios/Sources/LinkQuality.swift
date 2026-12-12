import SwiftUI

/// Signal bars for "am I too far away". iOS gives apps no Wi-Fi RSSI for the phone, so:
/// 1. the dog's Wi-Fi RSSI from the hub (state.dog_link.rssi_dbm) when it is reported, else
/// 2. the worse of phone-to-hub (ping RTT/loss) and hub-to-dog (dog_link rtt_ms/loss_pct).
///
/// Thresholds (bars 4 = best):
/// - RSSI dBm: >= -55 -> 4, >= -65 -> 3, >= -72 -> 2, >= -80 -> 1, else 0.
///   Typical 2.4/5 GHz Wi-Fi: below about -72 throughput and latency degrade, below -80 links drop.
/// - RTT ms:   <= 60 -> 4, <= 120 -> 3, <= 250 -> 2, <= 500 -> 1, else 0 (driving at 15 Hz with a
///   300 ms move lease: past 250 ms the lease can expire between moves).
/// - Loss %:   <= 1 -> 4, <= 5 -> 3, <= 15 -> 2, <= 30 -> 1, else 0.
/// Colour: 3-4 bars success, 2 warning, 0-1 critical.
struct LinkQuality: Equatable {
    var bars: Int
    var headline: String        // shown next to the bars, e.g. "-62 dBm" or "38 ms"
    var fromRSSI: Bool

    var tone: Tone { bars >= 3 ? .success : (bars == 2 ? .warning : .critical) }

    static func rssiBars(_ dbm: Double) -> Int {
        step(dbm, [-55, -65, -72, -80], higherIsBetter: true)
    }
    static func rttBars(_ ms: Double) -> Int {
        step(ms, [60, 120, 250, 500], higherIsBetter: false)
    }
    static func lossBars(_ pct: Double) -> Int {
        step(pct, [1, 5, 15, 30], higherIsBetter: false)
    }

    /// 4 bars if v passes limits[0], 3 if limits[1], ... 0 if it passes none.
    private static func step(_ v: Double, _ limits: [Double], higherIsBetter: Bool) -> Int {
        for (i, l) in limits.enumerated() where higherIsBetter ? v >= l : v <= l { return 4 - i }
        return 0
    }

    @MainActor static func of(_ hub: HubClient) -> LinkQuality? {
        guard hub.isConnected else { return nil }
        let dog = hub.state.dogLink
        if let rssi = dog?.rssi_dbm {
            return LinkQuality(bars: rssiBars(rssi), headline: "\(Int(rssi.rounded())) dBm", fromRSSI: true)
        }
        var bars = [Int]()
        if let r = hub.phoneRttMs { bars.append(rttBars(r)) }
        if let l = hub.phoneLossPct { bars.append(lossBars(l)) }
        if let r = dog?.rtt_ms { bars.append(rttBars(r)) }
        if let l = dog?.loss_pct { bars.append(lossBars(l)) }
        if hub.state.linkUp == false || !hub.linkFresh { bars.append(0) }
        guard let worst = bars.min() else { return nil }
        let rtt = (hub.phoneRttMs ?? 0) + (dog?.rtt_ms ?? 0)
        return LinkQuality(bars: worst, headline: rtt > 0 ? "\(Int(rtt.rounded())) ms" : "–", fromRSSI: false)
    }
}

struct SignalBars: View {
    let bars: Int
    let tone: Tone
    var small = false

    var body: some View {
        HStack(alignment: .bottom, spacing: small ? 1.5 : 2) {
            ForEach(0..<4, id: \.self) { i in
                RoundedRectangle(cornerRadius: 1)
                    .fill(i < bars ? tone.fg : Tok.borderStrong)
                    .frame(width: small ? 3 : 4, height: CGFloat(small ? 4 + i * 3 : 5 + i * 4))
            }
        }
        .frame(height: small ? 13 : 17, alignment: .bottom)
        .accessibilityHidden(true)
    }
}

struct LinkDetails: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let dog = hub.state.dogLink
        NavigationStack {
            List {
                Section {
                    row("Wi-Fi signal", dog?.rssi_dbm.map { "\(Int($0.rounded())) dBm" } ?? "Not reported by the hub")
                    row("Round trip", dog?.rtt_ms.map(Self.ms) ?? "–")
                    row("Loss", dog?.loss_pct.map(Self.pct) ?? "–")
                    row("Video from the dog", dog?.video_fps.map { "\(Int($0.rounded())) fps" } ?? "–")
                } header: { Text("Dog to hub") } footer: {
                    Text("Wi-Fi signal: -55 dBm or better is strong, below -72 dBm the dog is getting far from the router, below -80 dBm it will drop.")
                }
                Section {
                    row("Round trip", hub.phoneRttMs.map(Self.ms) ?? "–")
                    row("Loss", hub.phoneLossPct.map(Self.pct) ?? "–")
                    row("Video on this phone", "\(Int(hub.videoFps.rounded())) fps")
                } header: { Text("Phone to hub") } footer: {
                    Text("iOS doesn't let apps read the phone's own Wi-Fi signal, so this is measured with pings.")
                }
            }
            .navigationTitle("Link")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }

    private func row(_ k: String, _ v: String) -> some View {
        LabeledContent(k) { Text(verbatim: v).font(TypeScale.numeral).foregroundStyle(Tok.textPrimary) }
    }

    static func ms(_ v: Double) -> String { "\(Int(v.rounded())) ms" }
    static func pct(_ v: Double) -> String { "\(Int(v.rounded())) %" }
}
