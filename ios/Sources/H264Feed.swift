import AVFoundation
import SwiftUI
import VideoToolbox

/// Rider cameras as H.264 straight from the phone on the dog (hub `GET /cameras/{id}/h264`, a WebSocket of
/// Annex-B access units, no re-encode): 30 fps at ~6 Mbit/s for 1080p instead of MJPEG, decoded in hardware by
/// AVSampleBufferDisplayLayer and shown at once (no buffering: always the newest frame).

nonisolated final class H264Depacketizer: @unchecked Sendable {
    private var sps: Data?
    private var pps: Data?
    private(set) var format: CMVideoFormatDescription?

    /// One Annex-B access unit -> a sample buffer ready to display (nil until SPS + PPS were seen).
    func sample(_ au: Data) -> (CMSampleBuffer, CMVideoDimensions)? {
        var vcl = Data()
        var changed = false
        for nal in Self.nals(au) {
            guard let first = nal.first else { continue }
            switch first & 0x1F {
            case 7: if nal != sps { sps = nal; changed = true }
            case 8: if nal != pps { pps = nal; changed = true }
            case 1, 5:
                var len = UInt32(nal.count).bigEndian
                vcl.append(Data(bytes: &len, count: 4))
                vcl.append(nal)
            default: break
            }
        }
        if changed || format == nil, let sps, let pps { format = Self.makeFormat(sps, pps) }
        guard let format, !vcl.isEmpty else { return nil }
        var block: CMBlockBuffer?
        let n = vcl.count
        guard CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: n, blockAllocator: nil,
                                                 customBlockSource: nil, offsetToData: 0, dataLength: n, flags: 0,
                                                 blockBufferOut: &block) == noErr, let block else { return nil }
        let ok = vcl.withUnsafeBytes { CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: n) }
        guard ok == noErr else { return nil }
        var sb: CMSampleBuffer?
        var size = n
        guard CMSampleBufferCreateReady(allocator: nil, dataBuffer: block, formatDescription: format, sampleCount: 1,
                                        sampleTimingEntryCount: 0, sampleTimingArray: nil, sampleSizeEntryCount: 1,
                                        sampleSizeArray: &size, sampleBufferOut: &sb) == noErr, let sb else { return nil }
        if let att = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: true) as? [NSMutableDictionary], let a = att.first {
            a[kCMSampleAttachmentKey_DisplayImmediately] = true
        }
        return (sb, CMVideoFormatDescriptionGetDimensions(format))
    }

    private static func makeFormat(_ sps: Data, _ pps: Data) -> CMVideoFormatDescription? {
        var fd: CMVideoFormatDescription?
        let status = sps.withUnsafeBytes { s in
            pps.withUnsafeBytes { p in
                let ptrs = [s.bindMemory(to: UInt8.self).baseAddress!, p.bindMemory(to: UInt8.self).baseAddress!]
                let sizes = [sps.count, pps.count]
                return CMVideoFormatDescriptionCreateFromH264ParameterSets(allocator: nil, parameterSetCount: 2,
                                                                           parameterSetPointers: ptrs, parameterSetSizes: sizes,
                                                                           nalUnitHeaderLength: 4, formatDescriptionOut: &fd)
            }
        }
        return status == noErr ? fd : nil
    }

    /// Split on 00 00 01 / 00 00 00 01 start codes.
    static func nals(_ d: Data) -> [Data] {
        let b = [UInt8](d)
        var starts: [(Int, Int)] = []  // (start code index, payload index)
        var i = 0
        while i + 3 <= b.count {
            if b[i] == 0, b[i + 1] == 0 {
                if b[i + 2] == 1 { starts.append((i, i + 3)); i += 3; continue }
                if i + 4 <= b.count, b[i + 2] == 0, b[i + 3] == 1 { starts.append((i, i + 4)); i += 4; continue }
            }
            i += 1
        }
        var out: [Data] = []
        for (k, s) in starts.enumerated() {
            let end = k + 1 < starts.count ? starts[k + 1].0 : b.count
            if end > s.1 { out.append(Data(b[s.1..<end])) }
        }
        return out
    }
}

/// One camera's H.264 WebSocket, shared by the views showing it (streams only while held, like CameraFeed).
@Observable
final class H264Feed {
    let id: String
    private(set) var fps = 0.0
    private(set) var size = CGSize.zero
    private(set) var live = false
    @ObservationIgnored let layer = AVSampleBufferDisplayLayer()
    @ObservationIgnored private let url: () -> URL?
    @ObservationIgnored private var holders = 0
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var times: [CFAbsoluteTime] = []

    init(id: String, url: @escaping () -> URL?) {
        self.id = id
        self.url = url
        layer.videoGravity = .resizeAspect
    }

    func hold() {
        holders += 1
        if holders == 1 { start() }
    }

    func release() {
        holders = max(0, holders - 1)
        if holders == 0 { shutdown() }
    }

    func shutdown() {
        holders = 0
        task?.cancel(); task = nil
        live = false; fps = 0
        layer.sampleBufferRenderer.flush(removingDisplayedImage: true, completionHandler: nil)
    }

    private func start() {
        task = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, let u = self.url() else { return }
                await self.run(u)
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private func run(_ u: URL) async {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 10
        let s = URLSession(configuration: cfg)
        let ws = s.webSocketTask(with: u)
        ws.maximumMessageSize = 8 << 20
        ws.resume()
        let dep = H264Depacketizer()
        defer { ws.cancel(with: .goingAway, reason: nil); s.invalidateAndCancel(); live = false }
        while !Task.isCancelled {
            guard let m = try? await ws.receive() else { return }
            guard case .data(let au) = m, let (sb, dims) = dep.sample(au) else { continue }
            let r = layer.sampleBufferRenderer
            if r.status == .failed { r.flush() }
            r.enqueue(sb)
            let now = CFAbsoluteTimeGetCurrent()
            times.append(now)
            times.removeAll { now - $0 > 2 }
            fps = Double(times.count) / 2
            let sz = CGSize(width: Int(dims.width), height: Int(dims.height))
            if sz != size { size = sz }
            live = true
        }
    }
}

/// Shows an H264Feed's layer.
struct H264View: UIViewRepresentable {
    let feed: H264Feed

    final class V: UIView {
        var shown: AVSampleBufferDisplayLayer?
        override func layoutSubviews() {
            super.layoutSubviews()
            shown?.frame = bounds
        }
    }

    func makeUIView(context: Context) -> V {
        let v = V()
        v.backgroundColor = .clear
        attach(v)
        return v
    }

    func updateUIView(_ v: V, context: Context) { attach(v) }

    private func attach(_ v: V) {
        guard v.shown !== feed.layer else { return }
        v.shown?.removeFromSuperlayer()
        feed.layer.removeFromSuperlayer()
        v.layer.addSublayer(feed.layer)
        feed.layer.frame = v.bounds
        v.shown = feed.layer
    }
}
