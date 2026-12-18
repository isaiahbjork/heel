import AVFoundation
import CoreImage
import VideoToolbox

/// Rider mode camera (PROTOCOL.md "Rider phone (v1.1)"): one lens captured at 4K, streamed as hardware H.264 at the
/// current step (720p..4K), full 4K stills on demand. Everything here runs off the main actor.

nonisolated enum RiderLens: String, CaseIterable, Identifiable, Sendable {
    case wide, ultrawide, tele
    var id: String { rawValue }
    var label: String { switch self { case .wide: "Wide"; case .ultrawide: "Ultra wide"; case .tele: "Telephoto" } }
    var deviceType: AVCaptureDevice.DeviceType {
        switch self {
        case .wide: .builtInWideAngleCamera
        case .ultrawide: .builtInUltraWideCamera
        case .tele: .builtInTelephotoCamera
        }
    }
    static var available: [RiderLens] {
        allCases.filter { AVCaptureDevice.default($0.deviceType, for: .video, position: .back) != nil }
    }
}

/// Stream steps (the bitrate comes from the pixel count at 30 fps, RiderEncoder.kbps).
nonisolated enum RiderRes: String, CaseIterable, Identifiable, Comparable, Sendable {
    case r720 = "720p", r1080 = "1080p", r1440 = "1440p", r4k = "4k"
    var id: String { rawValue }
    var label: String { self == .r4k ? "4K" : rawValue }
    var size: (w: Int, h: Int) {
        switch self {
        case .r720: (1280, 720)
        case .r1080: (1920, 1080)
        case .r1440: (2560, 1440)
        case .r4k: (3840, 2160)
        }
    }
    private var rank: Int { Self.allCases.firstIndex(of: self)! }
    static func < (a: Self, b: Self) -> Bool { a.rank < b.rank }
    var down: Self? { rank > 0 ? Self.allCases[rank - 1] : nil }
    var up: Self? { rank < Self.allCases.count - 1 ? Self.allCases[rank + 1] : nil }
}

/// Resumes a continuation exactly once (whoever is first: the result or a timeout).
nonisolated final class OnceBox<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var c: CheckedContinuation<T, Never>?
    init(_ c: CheckedContinuation<T, Never>) { self.c = c }
    @discardableResult func resume(_ v: T) -> Bool {
        lock.lock(); let c = self.c; self.c = nil; lock.unlock()
        c?.resume(returning: v)
        return c != nil
    }
}

// MARK: - link (WS to the hub; sends from any thread)

nonisolated final class RiderLink: @unchecked Sendable {
    struct Counts { var frames = 0, dropped = 0, bytes = 0 }
    private let lock = NSLock()
    private var task: URLSessionWebSocketTask?
    private var inflight: [String: Int] = [:]
    private var counts = Counts()

    func attach(_ t: URLSessionWebSocketTask?) {
        lock.lock(); task = t; inflight = [:]; lock.unlock()
    }

    private static func frame(_ tag: String, _ body: Data) -> Data {
        var d = Data([UInt8(tag.utf8.count)])
        d.append(contentsOf: Array(tag.utf8))
        d.append(body)
        return d
    }

    /// A stream frame. false = dropped (no link, or 4 frames still on the wire: a slow link never builds a queue).
    func sendFrame(_ tag: String, _ body: Data) -> Bool {
        lock.lock()
        guard let t = task, inflight[tag, default: 0] < 6 else {  // measured backpressure: 6 frames (200 ms) on the wire
            counts.dropped += 1
            lock.unlock()
            return false
        }
        inflight[tag, default: 0] += 1
        lock.unlock()
        let n = body.count
        t.send(.data(Self.frame(tag, body))) { [weak self] err in
            guard let self else { return }
            self.lock.lock()
            self.inflight[tag, default: 1] -= 1
            if err == nil { self.counts.frames += 1; self.counts.bytes += n } else { self.counts.dropped += 1 }
            self.lock.unlock()
        }
        return true
    }

    /// A still: always sent (no drop).
    func sendTagged(_ tag: String, _ body: Data) {
        lock.lock(); let t = task; lock.unlock()
        t?.send(.data(Self.frame(tag, body))) { _ in }
    }

    func sendJSON(_ obj: [String: Any]) {
        lock.lock(); let t = task; lock.unlock()
        guard let t, let d = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: d, encoding: .utf8) else { return }
        t.send(.string(s)) { _ in }
    }

    func takeCounts() -> Counts {
        lock.lock(); defer { lock.unlock() }
        let c = counts
        counts = Counts()
        return c
    }
}

// MARK: - H.264 encoder (VideoToolbox, hardware)

nonisolated final class RiderEncoder: @unchecked Sendable {
    private var session: VTCompressionSession?
    private var transfer: VTPixelTransferSession?
    private var pool: CVPixelBufferPool?
    private var dims: (Int, Int)?
    private let ci = CIContext()
    private let lock = NSLock()
    private var forceKey = true
    /// Annex-B access unit, keyframe? (called on VideoToolbox's thread)
    var onAU: (@Sendable (Data, Bool) -> Void)?

    func requestKeyframe() { lock.lock(); forceKey = true; lock.unlock() }

    func reset() {
        if let s = session { VTCompressionSessionInvalidate(s) }
        session = nil; transfer = nil; pool = nil; dims = nil
    }

    /// H.264 average bitrate for a size at 30 fps: 0.1 bit per pixel (1080p 6.2, 720p 2.8, 4K 24.9 Mbit/s).
    static func kbps(_ w: Int, _ h: Int) -> Int { w * h * 30 / 10_000 }

    private func setup(_ w: Int, _ h: Int) {
        reset()
        let kbps = Self.kbps(w, h)
        var s: VTCompressionSession?
        guard VTCompressionSessionCreate(allocator: nil, width: Int32(w), height: Int32(h), codecType: kCMVideoCodecType_H264,
                                         encoderSpecification: nil, imageBufferAttributes: nil, compressedDataAllocator: nil,
                                         outputCallback: nil, refcon: nil, compressionSessionOut: &s) == noErr, let s else { return }
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_ProfileLevel, value: kVTProfileLevel_H264_High_AutoLevel)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AverageBitRate, value: NSNumber(value: kbps * 1000))
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_DataRateLimits,
                             value: [NSNumber(value: kbps * 1000 / 8 * 3 / 2), NSNumber(value: 1)] as CFArray)
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_MaxKeyFrameInterval, value: NSNumber(value: 60))
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, value: NSNumber(value: 2))
        VTSessionSetProperty(s, key: kVTCompressionPropertyKey_ExpectedFrameRate, value: NSNumber(value: 30))
        VTCompressionSessionPrepareToEncodeFrames(s)
        session = s
        var t: VTPixelTransferSession?
        VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &t)
        transfer = t
        let attrs: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                    kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
                                    kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        var p: CVPixelBufferPool?
        CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &p)
        pool = p
        dims = (w, h)
        lock.lock(); forceKey = true; lock.unlock()
    }

    /// Call on one queue (the capture queue).
    /// crop: the part of the frame to stream (0..1, top-left origin; digital zoom / pan of the 4K capture).
    /// r = stream step; nil = the frame's own size (front camera).
    func encode(_ src: CVPixelBuffer, _ r: RiderRes?, pts: CMTime, crop: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1)) {
        let W = CVPixelBufferGetWidth(src), H = CVPixelBufferGetHeight(src)
        let tall = H > W  // rotated to portrait upstream
        var want = r.map { tall ? ($0.size.h, $0.size.w) : $0.size } ?? (W, H)
        if want.0 > W { want = (W, H) }  // never upscale: the step is a maximum
        if dims == nil || dims! != want || session == nil { setup(want.0, want.1) }
        guard let session else { return }
        var buf = src
        if crop.width < 0.999 {
            guard let pool else { return }
            var dst: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dst) == kCVReturnSuccess, let dst else { return }
            let tw = CGFloat(CVPixelBufferGetWidth(dst)), th = CGFloat(CVPixelBufferGetHeight(dst))
            let rect = CGRect(x: crop.minX * CGFloat(W), y: (1 - crop.maxY) * CGFloat(H),
                              width: crop.width * CGFloat(W), height: crop.height * CGFloat(H))  // CI: bottom-left origin
            let img = CIImage(cvPixelBuffer: src).cropped(to: rect)
                .transformed(by: CGAffineTransform(translationX: -rect.minX, y: -rect.minY)
                    .concatenating(CGAffineTransform(scaleX: tw / rect.width, y: th / rect.height)))
            ci.render(img, to: dst)
            buf = dst
        } else if W != want.0 {
            guard let pool, let transfer else { return }
            var dst: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dst) == kCVReturnSuccess, let dst,
                  VTPixelTransferSessionTransferImage(transfer, from: src, to: dst) == noErr else { return }
            buf = dst
        }
        lock.lock(); let key = forceKey; forceKey = false; lock.unlock()
        let props: CFDictionary? = key ? [kVTEncodeFrameOptionKey_ForceKeyFrame: kCFBooleanTrue!] as CFDictionary : nil
        let out = onAU
        VTCompressionSessionEncodeFrame(session, imageBuffer: buf, presentationTimeStamp: pts, duration: .invalid,
                                        frameProperties: props, infoFlagsOut: nil) { status, _, sb in
            guard status == noErr, let sb, let au = Self.annexB(sb) else { return }
            out?(au.0, au.1)
        }
    }

    /// AVCC sample -> Annex-B bytes (SPS + PPS in front of keyframes), keyframe?
    private static func annexB(_ sb: CMSampleBuffer) -> (Data, Bool)? {
        let att = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: false) as? [[CFString: Any]]
        let key = !((att?.first?[kCMSampleAttachmentKey_NotSync] as? Bool) ?? false)
        let start: [UInt8] = [0, 0, 0, 1]
        var out = Data()
        if key, let fd = CMSampleBufferGetFormatDescription(sb) {
            var count = 0
            CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fd, parameterSetIndex: 0, parameterSetPointerOut: nil,
                                                               parameterSetSizeOut: nil, parameterSetCountOut: &count,
                                                               nalUnitHeaderLengthOut: nil)
            for i in 0..<count {
                var p: UnsafePointer<UInt8>?
                var n = 0
                if CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fd, parameterSetIndex: i, parameterSetPointerOut: &p,
                                                                      parameterSetSizeOut: &n, parameterSetCountOut: nil,
                                                                      nalUnitHeaderLengthOut: nil) == noErr, let p {
                    out.append(contentsOf: start)
                    out.append(p, count: n)
                }
            }
        }
        guard let bb = CMSampleBufferGetDataBuffer(sb) else { return nil }
        let total = CMBlockBufferGetDataLength(bb)
        var raw = Data(count: total)
        let ok = raw.withUnsafeMutableBytes { CMBlockBufferCopyDataBytes(bb, atOffset: 0, dataLength: total, destination: $0.baseAddress!) }
        guard ok == kCMBlockBufferNoErr else { return nil }
        var off = 0
        while off + 4 <= total {
            let len = Int(raw[off]) << 24 | Int(raw[off + 1]) << 16 | Int(raw[off + 2]) << 8 | Int(raw[off + 3])
            off += 4
            guard len > 0, off + len <= total else { break }
            out.append(contentsOf: start)
            out.append(raw[off..<off + len])
            off += len
        }
        return (out, key)
    }
}

// MARK: - capture (back = forward view with the chosen lens, front = backward view; multi-cam when supported)

nonisolated enum RiderPos: String, Sendable { case back, front }

nonisolated final class RiderCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let queue = DispatchQueue(label: "go2.rider.capture")
    private let session: AVCaptureSession
    let multi: Bool
    private let backOut = AVCaptureVideoDataOutput()
    private let frontOut = AVCaptureVideoDataOutput()
    private var backIn: AVCaptureDeviceInput?
    private var frontIn: AVCaptureDeviceInput?
    private let backEnc = RiderEncoder()
    private let frontEnc = RiderEncoder()
    private let ci = CIContext()
    private let link: RiderLink
    private let lock = NSLock()
    private var res: RiderRes = .r1080
    private var lens: RiderLens = .wide
    private var rotation = 90
    private var paused = false
    private var waitKey: [RiderPos: Bool] = [.back: true, .front: true]
    private var lastSent: [RiderPos: CFAbsoluteTime] = [:]
    private var photoDone: [RiderPos: @Sendable (Data?, Int, Int) -> Void] = [:]
    private var backSize = (w: 0, h: 0)
    private var frontSize = (w: 0, h: 0)
    private var coords: [RiderPos: AVCaptureDevice.RotationCoordinator] = [:]
    // Camera-app zoom: Z = UI factor (0.5 = ultrawide ... 15). Lens + sensor zoom from the device, then a digital
    // crop of the (up to 4K) capture of at most 4x at the crop centre (full detail to 2x, upscaled beyond), so a
    // zoomed 1080p stream pans over the whole frame.
    private var zoom = 1.0
    private var torch: (on: Bool, level: Float) = (false, 1)
    private var crop = CGRect(x: 0, y: 0, width: 1, height: 1)
    private var virtual = false  // back = builtInTripleCamera / builtInDualWideCamera (the device switches lenses)
    private var k = 1.0  // virtual: device videoZoomFactor per UI 1x (2 when the ultrawide is in it)
    private var bases: [(RiderLens, Double)] = [(.wide, 1)]  // UI factor where each lens starts
    private let fps: Double = 30  // 30 fps everywhere; only thermal CRITICAL drops to 15

    /// front: also stream the front camera (needs multi-cam; the 13 Pro has it).
    init(link: RiderLink, front: Bool) {
        self.link = link
        multi = front && AVCaptureMultiCamSession.isMultiCamSupported
        session = multi ? AVCaptureMultiCamSession() : AVCaptureSession()
        super.init()
        backEnc.onAU = { [weak self] au, key in self?.sendAU(.back, au, key) }
        frontEnc.onAU = { [weak self] au, key in self?.sendAU(.front, au, key) }
        for o in [backOut, frontOut] {
            o.alwaysDiscardsLateVideoFrames = true
            o.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
            o.setSampleBufferDelegate(self, queue: queue)
        }
    }

    var current: (lens: RiderLens, res: RiderRes, w: Int, h: Int, front: Bool, fw: Int, fh: Int, rotation: Int) {
        lock.lock(); defer { lock.unlock() }
        var l = lens
        if virtual, let t = backIn?.device.activePrimaryConstituent?.deviceType {
            l = RiderLens.allCases.first { $0.deviceType == t } ?? lens
        }
        return (l, res, backSize.w, backSize.h, frontIn != nil, frontSize.w, frontSize.h, rotation)
    }

    var isVirtual: Bool { lock.lock(); defer { lock.unlock() }; return virtual }
    var zoomState: (zoom: Double, crop: CGRect) { lock.lock(); defer { lock.unlock() }; return (zoom, crop) }
    func base(of l: RiderLens) -> Double? { lock.lock(); defer { lock.unlock() }; return bases.first { $0.0 == l }?.1 }

    /// The back camera: the virtual multi-lens device when this session allows it (with the front camera in
    /// multi-cam only if a supported device set has both), else one physical lens switched at the zoom thresholds.
    private func virtualBack() -> AVCaptureDevice? {
        for t in [AVCaptureDevice.DeviceType.builtInTripleCamera, .builtInDualWideCamera] {
            guard let d = AVCaptureDevice.default(t, for: .video, position: .back) else { continue }
            if !multi { return d }
            let sets = AVCaptureDevice.DiscoverySession(deviceTypes: [t, .builtInWideAngleCamera], mediaType: .video,
                                                        position: .unspecified).supportedMultiCamDeviceSets
            if sets.contains(where: { $0.contains(d) && $0.contains { $0.position == .front } }) { return d }
        }
        return nil
    }

    private static func fov(_ t: AVCaptureDevice.DeviceType) -> Double? {
        AVCaptureDevice.default(t, for: .video, position: .back).map { Double($0.activeFormat.videoFieldOfView) }
    }

    /// UI factor of a lens vs the wide one, from the fields of view (13 Pro: ultrawide 0.5, tele 3).
    private static func lensBases() -> [(RiderLens, Double)] {
        guard let w = fov(.builtInWideAngleCamera) else { return [(.wide, 1)] }
        let tw = tan(w * .pi / 360)
        var out: [(RiderLens, Double)] = []
        for l in [RiderLens.ultrawide, .wide, .tele] {
            guard let f = fov(l.deviceType) else { continue }
            let b = l == .wide ? 1.0 : tw / tan(f * .pi / 360)
            out.append((l, (b * 10).rounded() / 10))
        }
        return out.sorted { $0.1 < $1.1 }
    }

    func start(lens: RiderLens, res: RiderRes, rotation: Int) -> Bool {
        lock.lock(); self.res = res; self.rotation = rotation; lock.unlock()
        let lb = Self.lensBases()
        let ok = queue.sync { () -> Bool in
            if let v = virtualBack(), configure(device: v, lens: .wide) {
                let types = Set(v.constituentDevices.map(\.deviceType))
                let sw = v.virtualDeviceSwitchOverVideoZoomFactors.map { $0.doubleValue }
                lock.lock()
                virtual = true
                k = types.contains(.builtInUltraWideCamera) ? (sw.first ?? 2) : 1
                bases = lb.filter { types.contains($0.0.deviceType) }
                lock.unlock()
                return true
            }
            lock.lock(); virtual = false; bases = lb; lock.unlock()
            return configure(lens)
        }
        if ok, let b = base(of: lens) { _ = setZoom(b, x: 0.5, y: 0.5) }
        queue.async { [session] in session.startRunning() }
        startWatchdog()
        return ok
    }

    // 12-16: the rider camera dropped mid-run (low-battery alert / interruption). iOS pauses the capture
    // session on interruptions and does not always resume it: while Rider mode is on, restart it every 2 s if it
    // is not running, and ask for a keyframe so the hub's decoder picks the stream up again.
    private var wanted = false
    private var watchdog: DispatchSourceTimer?

    private func startWatchdog() {
        queue.async { [weak self] in
            guard let self else { return }
            self.wanted = true
            self.watchdog?.cancel()
            let t = DispatchSource.makeTimerSource(queue: self.queue)
            t.schedule(deadline: .now() + 2, repeating: 2)
            t.setEventHandler { [weak self] in
                guard let self, self.wanted, !self.session.isRunning else { return }
                self.session.startRunning()
                if self.session.isRunning { self.requestKeyframe() }
            }
            t.resume()
            self.watchdog = t
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self else { return }
            self.wanted = false
            self.watchdog?.cancel(); self.watchdog = nil
            self.lock.lock(); self.torch.on = false; self.lock.unlock()
            self.applyTorch()  // never leave the light on after Rider mode
            self.session.stopRunning()
            self.backEnc.reset()
            self.frontEnc.reset()
        }
    }

    func setRes(_ r: RiderRes) { lock.lock(); res = r; lock.unlock() }
    func setPaused(_ p: Bool) {
        lock.lock(); paused = p; waitKey[.back] = true; lock.unlock()
        backEnc.requestKeyframe()
    }
    func requestKeyframe() {
        lock.lock(); waitKey = [.back: true, .front: true]; lock.unlock()
        backEnc.requestKeyframe(); frontEnc.requestKeyframe()
    }

    /// Frames come out upright: rotation in degrees (AVCaptureConnection.videoRotationAngle: 0 = phone landscape with
    /// the home side right, 90 = portrait, 180 = landscape home side left, 270 = upside down).
    func setRotation(_ deg: Int) {
        queue.async { [weak self] in
            guard let self else { return }
            self.lock.lock(); self.rotation = deg; self.lock.unlock()
            self.applyRotation()
        }
    }

    /// Back angle = gravity (rotation lock safe). Front: its sensor sits 180 deg turned in landscape, so 0 <-> 180
    /// (portrait / upside down equal). When the system's RotationCoordinator for the back camera agrees with gravity
    /// (orientation not locked), the front camera's own coordinator angle is used instead. Front never mirrored.
    private func applyRotation() {
        lock.lock(); let back = rotation; lock.unlock()
        var front = (540 - back) % 360
        if let cb = coords[.back], let cf = coords[.front],
           Int(cb.videoRotationAngleForHorizonLevelCapture.rounded()) % 360 == back {
            front = Int(cf.videoRotationAngleForHorizonLevelCapture.rounded()) % 360
        }
        for (o, deg) in [(backOut, back), (frontOut, front)] {
            guard let c = o.connection(with: .video) else { continue }
            if c.isVideoRotationAngleSupported(CGFloat(deg)) { c.videoRotationAngle = CGFloat(deg) }
            if c.isVideoMirroringSupported {
                c.automaticallyAdjustsVideoMirroring = false
                c.isVideoMirrored = false
            }
        }
        requestKeyframe()
    }

    var torchState: (on: Bool, level: Float) { lock.lock(); defer { lock.unlock() }; return torch }

    /// Flashlight = the back camera's torch (works while capturing, also in multi-cam). level 0.1..1.
    func setTorch(_ on: Bool, level: Float) -> (Bool, Float) {
        queue.sync {
            lock.lock(); torch = (on, max(0.1, min(level, 1))); lock.unlock()
            applyTorch()
            return torchState
        }
    }

    /// (capture queue) the wanted torch state on the current back device; again after a lens switch.
    private func applyTorch() {
        lock.lock(); let t = torch; lock.unlock()
        guard let dev = backIn?.device, dev.hasTorch, (try? dev.lockForConfiguration()) != nil else { return }
        if t.on, dev.isTorchModeSupported(.on) {
            try? dev.setTorchModeOn(level: min(t.level, AVCaptureDevice.maxAvailableTorchLevel))
        } else if dev.isTorchModeSupported(.off) {
            dev.torchMode = .off
        }
        dev.unlockForConfiguration()
    }

    var zoomFactor: Double { lock.lock(); defer { lock.unlock() }; return zoom }

    /// Camera-app zoom. z = UI factor (0.5 ultrawide .. 15); x, y = centre of the view in the frame as captured
    /// (0..1, upright; nil = keep). Lens: the largest whose start <= z (the virtual device switches by itself);
    /// then a digital crop of up to 4x at (x, y) (from the 4K capture: full detail to 2x, pannable over the whole
    /// frame); the rest is sensor zoom. Focus + exposure follow the centre. -> (z applied, crop).
    func setZoom(_ z: Double, x: Double?, y: Double?) -> (Double, CGRect) {
        queue.sync {
            lock.lock(); let bs = bases, isVirtual = virtual, kk = k, old = crop, curLens = lens; lock.unlock()
            let zmin = bs.first?.1 ?? 1
            let zz = max(zmin, min(z, 15))
            var (bl, b) = bs.last { $0.1 <= zz + 1e-6 } ?? bs.first ?? (.wide, 1)
            // a longer lens only sees the middle 1/b of the wide frame: when the point to zoom on lies outside it
            // (a lock at the top of a gate), stay on the wide lens and crop so the zoom can reach it
            if b > 1, let w = bs.first(where: { $0.1 == 1 }) {
                let px = x ?? old.midX, py = y ?? old.midY, half = 0.5 / b - 0.5 / zz
                if abs(px - 0.5) > half || abs(py - 0.5) > half { (bl, b) = w }
            }
            // digital crop first, up to 4x, so a zoomed view still pans over the WHOLE frame (sensor zoom always
            // zooms the centre: past 2x a lock at the top of a gate was out of reach, heelbench 12-14); sensor zoom
            // only beyond 4x
            let d = max(1, min(4, zz / b))
            let sensorUI = zz / d
            if !isVirtual, bl != curLens { _ = configure(bl) }
            guard let dev = backIn?.device, (try? dev.lockForConfiguration()) != nil else { return (zoomFactor, old) }
            let want = isVirtual ? sensorUI * kk : sensorUI / b
            let f = max(dev.minAvailableVideoZoomFactor, min(CGFloat(want), dev.maxAvailableVideoZoomFactor))
            let w = 1 / d
            let cx = max(w / 2, min(1 - w / 2, x ?? old.midX)), cy = max(w / 2, min(1 - w / 2, y ?? old.midY))
            let c = CGRect(x: cx - w / 2, y: cy - w / 2, width: w, height: w)
            // focus / exposure at the centre: upright frame -> sensor (landscape, home side right), undo sensor zoom
            lock.lock(); let rot = rotation; lock.unlock()
            let s: (Double, Double) = switch rot {
            case 90: (cy, 1 - cx)
            case 180: (1 - cx, 1 - cy)
            case 270: (1 - cy, cx)
            default: (cx, cy)
            }
            let poi = CGPoint(x: s.0, y: s.1)
            if dev.isFocusPointOfInterestSupported {
                dev.focusPointOfInterest = poi
                if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
            }
            if dev.isExposurePointOfInterestSupported {
                dev.exposurePointOfInterest = poi
                if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
            }
            dev.ramp(toVideoZoomFactor: f, withRate: 8)
            dev.unlockForConfiguration()
            lock.lock(); zoom = zz; crop = c; lock.unlock()
            return (zz, c)
        }
    }


    /// The next frame of that camera as a full-resolution JPEG. nil after 5 s.
    func photo(_ pos: RiderPos = .back) async -> (Data, Int, Int)? {
        await withCheckedContinuation { (c: CheckedContinuation<(Data, Int, Int)?, Never>) in
            let once = OnceBox(c)
            lock.lock()
            photoDone[pos] = { d, w, h in once.resume(d.map { ($0, w, h) }) }
            lock.unlock()
            DispatchQueue.global().asyncAfter(deadline: .now() + 5) { once.resume(nil) }
        }
    }

    // MARK: configuration (capture queue)

    private static func dims(_ f: AVCaptureDevice.Format) -> (Int, Int) {
        let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        return (Int(d.width), Int(d.height))
    }

    /// Multi-cam formats of a device, 16:9, at most maxW wide, largest first.
    private static func multiFormats(_ dev: AVCaptureDevice, maxW: Int) -> [AVCaptureDevice.Format] {
        dev.formats.filter {
            let (w, h) = dims($0)
            return $0.isMultiCamSupported && w <= maxW && w * 9 == h * 16
                && $0.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 }
        }.sorted { dims($0).0 > dims($1).0 }
    }

    /// 30 fps (or the most this format can do).
    private static func rate30(_ dev: AVCaptureDevice) {
        let top = dev.activeFormat.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 30
        let fps = Int32(min(30, top))
        guard fps > 0, (try? dev.lockForConfiguration()) != nil else { return }
        dev.activeVideoMinFrameDuration = CMTime(value: 1, timescale: fps)
        dev.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: fps)
        dev.unlockForConfiguration()
    }

    private func connect(_ inp: AVCaptureDeviceInput, _ dev: AVCaptureDevice, _ out: AVCaptureVideoDataOutput,
                         _ pos: AVCaptureDevice.Position) -> Bool {
        guard session.canAddInput(inp) else { return false }
        session.addInputWithNoConnections(inp)
        if !session.outputs.contains(out) {
            guard session.canAddOutput(out) else { return false }
            session.addOutputWithNoConnections(out)
        }
        guard let port = inp.ports(for: .video, sourceDeviceType: dev.deviceType, sourceDevicePosition: pos).first else { return false }
        let conn = AVCaptureConnection(inputPorts: [port], output: out)
        guard session.canAddConnection(conn) else { return false }
        session.addConnection(conn)
        return true
    }

    private func configure(_ l: RiderLens) -> Bool {
        guard let dev = AVCaptureDevice.default(l.deviceType, for: .video, position: .back) else { return false }
        return configure(device: dev, lens: l)
    }

    private func configure(device dev: AVCaptureDevice, lens l: RiderLens) -> Bool {
        guard let inp = try? AVCaptureDeviceInput(device: dev) else { return false }
        session.beginConfiguration()
        let old = backIn
        if let old { session.removeInput(old) }
        var ok: Bool
        if multi {
            ok = connect(inp, dev, backOut, .back)
            if ok, frontIn == nil, let fdev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
               let fin = try? AVCaptureDeviceInput(device: fdev) {
                if connect(fin, fdev, frontOut, .front) {
                    frontIn = fin
                }
            }
            if ok, let mc = session as? AVCaptureMultiCamSession {
                // Both cameras at 30 fps, as large as the multi-cam budget (hardwareCost <= 1) allows: the back camera
                // first (largest), the front 1080p, else 720p.
                let fdev = frontIn?.device
                search: for frontMax in [1920, 1280] {
                    if let fdev, let ff = Self.multiFormats(fdev, maxW: frontMax).first, (try? fdev.lockForConfiguration()) != nil {
                        fdev.activeFormat = ff
                        fdev.unlockForConfiguration()
                        Self.rate30(fdev)
                    }
                    for f in Self.multiFormats(dev, maxW: 3840) {
                        guard (try? dev.lockForConfiguration()) != nil else { break search }
                        dev.activeFormat = f
                        dev.unlockForConfiguration()
                        Self.rate30(dev)
                        if mc.hardwareCost <= 1.0 { break search }
                    }
                }
            }
        } else {
            ok = session.canAddInput(inp)
            if ok {
                session.addInput(inp)
                if !session.outputs.contains(backOut), session.canAddOutput(backOut) { session.addOutput(backOut) }
                if session.canSetSessionPreset(.hd4K3840x2160) {
                    session.sessionPreset = .hd4K3840x2160
                } else if session.canSetSessionPreset(.hd1920x1080) {
                    session.sessionPreset = .hd1920x1080
                }
            }
        }
        if !ok {  // put the old lens back
            if let old, session.canAddInput(old) {
                if multi { _ = connect(old, old.device, backOut, .back) } else { session.addInput(old) }
            }
            session.commitConfiguration()
            return false
        }
        session.commitConfiguration()
        backIn = inp
        coords[.back] = AVCaptureDevice.RotationCoordinator(device: dev, previewLayer: nil)
        if let f = frontIn?.device, coords[.front] == nil {
            coords[.front] = AVCaptureDevice.RotationCoordinator(device: f, previewLayer: nil)
        }
        Self.rate30(dev)
        if let f = frontIn?.device { Self.rate30(f) }
        lock.lock()
        lens = l
        backSize = Self.dims(dev.activeFormat)
        if let f = frontIn?.device { frontSize = Self.dims(f.activeFormat) }
        lock.unlock()
        applyRotation()
        applyTorch()
        return true
    }

    // MARK: frames (capture queue)

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
        let pos: RiderPos = output === frontOut ? .front : .back
        lock.lock()
        let done = photoDone.removeValue(forKey: pos)
        let r = res, p = paused, cr = crop
        lock.unlock()
        if let done {
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
            let jpg = CGColorSpace(name: CGColorSpace.sRGB).flatMap {
                ci.jpegRepresentation(of: CIImage(cvPixelBuffer: pb), colorSpace: $0,
                                      options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.85])
            }
            done(jpg, w, h)
        }
        if p && pos == .back { return }
        let hot = ProcessInfo.processInfo.thermalState == .critical
        let now = CFAbsoluteTimeGetCurrent()
        if now - (lastSent[pos] ?? 0) < (1.0 / (hot ? 15 : fps)) * 0.85 { return }
        lastSent[pos] = now
        let pts = CMSampleBufferGetPresentationTimeStamp(sb)
        if pos == .back { backEnc.encode(pb, r, pts: pts, crop: cr) } else { frontEnc.encode(pb, nil, pts: pts) }
    }

    private func sendAU(_ pos: RiderPos, _ au: Data, _ key: Bool) {
        lock.lock()
        let wait = waitKey[pos] ?? true, p = paused && pos == .back
        lock.unlock()
        if p || (wait && !key) { return }  // a P-frame after a lost frame cannot be decoded: wait for a keyframe
        if link.sendFrame(pos.rawValue, au) {
            if key { lock.lock(); waitKey[pos] = false; lock.unlock() }
        } else {
            lock.lock(); waitKey[pos] = true; lock.unlock()
            (pos == .back ? backEnc : frontEnc).requestKeyframe()
        }
    }
}
