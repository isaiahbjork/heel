import AVFoundation
import CoreMotion
import Speech
import SwiftUI
import UIKit

/// Rider mode (PROTOCOL.md "Rider phone (v1.1)"): this iPhone is mounted on the dog's back and becomes extra sensors for it.
/// Its own WS to the hub as role "rider": one lens captured at 4K, streamed as H.264 at 720p..4K (default 1080p,
/// steps down on lag and back up when healthy; the agent sets the top step), 4K stills on request (`rider_photo`),
/// on-device speech transcripts up (`rider_heard`), `rider_say` spoken with the Kokoro voice. In Rider mode the
/// phone stops pulling the dog's video.

// MARK: - microphone (on-device speech recognition, cut into utterances at pauses)

nonisolated final class RiderEars: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let rec = SFSpeechRecognizer(locale: Locale(identifier: "en-US")) ?? SFSpeechRecognizer()
    private let q = DispatchQueue(label: "go2.rider.ears")
    private let lock = NSLock()
    private var req: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var running = false
    private var muted = false
    private var talkMuted = false  // a pilot talks through this phone: no recognition, no audio_in (no echo)
    private var streamOn = false  // someone listens (audio_in_ctl)
    private let pcm = PCM16Converter()
    var onPCM: (@Sendable (Data) -> Void)?
    private var pause: DispatchWorkItem?
    private var lastText = ""
    private var lastPartialAt: CFAbsoluteTime = 0
    var onText: (@Sendable (String, Bool) -> Void)?

    var onDevice: Bool { rec?.supportsOnDeviceRecognition ?? false }

    func start() throws {
        let node = engine.inputNode
        let fmt = node.outputFormat(forBus: 0)
        node.installTap(onBus: 0, bufferSize: 1024, format: fmt) { [weak self] buf, _ in
            guard let self else { return }
            self.lock.lock()
            let r = self.muted || self.talkMuted ? nil : self.req
            let stream = self.streamOn && !self.talkMuted
            self.lock.unlock()
            r?.append(buf)
            if stream, let d = self.pcm.convert(buf) { self.onPCM?(d) }
        }
        engine.prepare()
        try engine.start()
        running = true
        q.async { self.newTask() }
    }

    func stop() {
        running = false
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        lock.lock(); req?.endAudio(); req = nil; lock.unlock()
        task?.cancel()
        task = nil
    }

    /// While the phone speaks, the mic hears nothing (it would transcribe its own voice).
    func setMuted(_ m: Bool) {
        lock.lock(); muted = m; lock.unlock()
    }

    func setTalkMuted(_ m: Bool) { lock.lock(); talkMuted = m; lock.unlock() }
    func setStreaming(_ on: Bool) { lock.lock(); streamOn = on; lock.unlock() }

    private func newTask() {
        guard running, let rec, rec.isAvailable else {
            if running { q.asyncAfter(deadline: .now() + 2) { self.newTask() } }
            return
        }
        let r = SFSpeechAudioBufferRecognitionRequest()
        r.shouldReportPartialResults = true
        if rec.supportsOnDeviceRecognition { r.requiresOnDeviceRecognition = true }
        r.taskHint = .dictation
        lock.lock(); req = r; lock.unlock()
        lastText = ""
        task = rec.recognitionTask(with: r) { [weak self] res, err in
            guard let self else { return }
            self.q.async { self.result(r, res?.bestTranscription.formattedString, final: res?.isFinal ?? false, failed: err != nil) }
        }
    }

    private func result(_ r: SFSpeechAudioBufferRecognitionRequest, _ text: String?, final: Bool, failed: Bool) {
        lock.lock(); let current = req === r; lock.unlock()
        guard current else { return }
        if let text, !text.isEmpty, text != lastText {
            lastText = text
            let now = CFAbsoluteTimeGetCurrent()
            if !final, now - lastPartialAt > 0.5 {  // partials at most 2 per second
                lastPartialAt = now
                onText?(text, false)
            }
            // a 1.2 s pause ends the utterance: endAudio -> the recognizer gives its final result
            pause?.cancel()
            let w = DispatchWorkItem { [weak self] in self?.lock.lock(); self?.req?.endAudio(); self?.lock.unlock() }
            pause = w
            q.asyncAfter(deadline: .now() + 1.2, execute: w)
        }
        if final || failed {
            pause?.cancel()
            if final, !lastText.isEmpty { onText?(lastText, true) }
            lock.lock(); if req === r { req = nil }; lock.unlock()
            task = nil
            q.asyncAfter(deadline: .now() + 0.2) { self.newTask() }
        }
    }
}

// MARK: - session

@Observable
final class RiderSession {
    var running = false
    var status = "Off"
    var statusTone: Tone = .neutral
    var lens: RiderLens = .wide
    var res: RiderRes = .r1080
    var maxRes: RiderRes = .r1080
    var capture = (w: 0, h: 0)
    var front: (w: Int, h: Int)?
    var rotation = 90
    var zoom = 1.0
    var torch: (on: Bool, level: Float) = (false, 1)
    var crop = CGRect(x: 0, y: 0, width: 1, height: 1)
    var fps = 0
    var kbps = 0
    var autoNote: String?
    var cameras: [String] = []
    var heard = ""
    var said = ""
    var lastPhoto: String?
    var micNote: String?
    var battery: Float = -1
    var thermal: ProcessInfo.ThermalState = .nominal
    let speaker = RiderSpeaker()
    var listeners = false
    var talkFrom: String?

    @ObservationIgnored private let link = RiderLink()
    @ObservationIgnored private var cap: RiderCapture?
    @ObservationIgnored private var ears: RiderEars?
    @ObservationIgnored private let talkPlayer = PCMPlayer()
    @ObservationIgnored private var wsSession: URLSession?
    @ObservationIgnored private var loop: Task<Void, Never>?
    @ObservationIgnored private var ticker: Task<Void, Never>?
    @ObservationIgnored private var brightness: CGFloat = 0.5
    @ObservationIgnored private var name = "rider"
    // adaptive stream: bad = >10 % frames dropped in a second or the hub asked for a keyframe (its decoder lagged)
    @ObservationIgnored private var lagEvents = 0
    @ObservationIgnored private var badStreak = 0
    @ObservationIgnored private var goodStreak = 0
    @ObservationIgnored private var holdUntil = Date.distantPast
    @ObservationIgnored private let motion = CMMotionManager()
    @ObservationIgnored private var rotCandidate = 90
    @ObservationIgnored private var rotCount = 0

    func start(addr: HubAddress, name: String, lens: RiderLens, maxRes: RiderRes, mic: Bool, front: Bool) async {
        guard !running else { return }
        running = true
        self.name = name
        status = "Asking for permissions"
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            status = "Camera access is off (Settings > Go2)"; statusTone = .critical; running = false; return
        }
        configureAudio()
        UIApplication.shared.isIdleTimerDisabled = true
        UIDevice.current.isBatteryMonitoringEnabled = true
        brightness = UIScreen.main.brightness
        UIScreen.main.brightness = 0.15
        self.maxRes = maxRes
        res = maxRes
        let c = RiderCapture(link: link, front: front)
        startMotion()
        if !c.start(lens: lens, res: res, rotation: rotation) {
            status = "Could not open the \(lens.label) camera"; statusTone = .critical
        }
        cap = c
        syncCapture()
        speaker.onSpeaking = { [weak self] on in self?.ears?.setMuted(on) }
        speaker.load()
        if mic { await startEars() }
        loop = Task { [weak self] in await self?.connectLoop(addr: addr) }
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                self?.tick()
            }
        }
    }

    func stop() {
        guard running else { return }
        running = false
        loop?.cancel(); ticker?.cancel()
        motion.stopDeviceMotionUpdates()
        cap?.stop(); cap = nil
        ears?.stop(); ears = nil
        speaker.stop()
        talkPlayer.stop()
        listeners = false; talkFrom = nil
        link.attach(nil)
        wsSession?.invalidateAndCancel(); wsSession = nil
        UIApplication.shared.isIdleTimerDisabled = false
        UIScreen.main.brightness = brightness
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        status = "Off"; statusTone = .neutral; fps = 0; kbps = 0; cameras = []
    }

    private func syncCapture() {
        guard let c = cap?.current else { return }
        lens = c.lens
        capture = (c.w, c.h)
        front = c.front ? (c.fw, c.fh) : nil
    }

    /// Which edge of the phone points down (gravity; works with the screen rotation lock on). Frames are rotated
    /// upright in the capture connection; a new mount holds 3 samples (0.6 s) before it switches.
    private func startMotion() {
        guard motion.isDeviceMotionAvailable else { return }
        motion.deviceMotionUpdateInterval = 0.2
        motion.startDeviceMotionUpdates(to: .main) { [weak self] dm, _ in
            guard let self, let g = dm?.gravity else { return }
            var cand: Int?
            if abs(g.y) > 0.6, abs(g.y) >= abs(g.x) { cand = g.y < 0 ? 90 : 270 }  // portrait / upside down
            else if abs(g.x) > 0.6 { cand = g.x < 0 ? 0 : 180 }  // home side right / home side left
            guard let cand else { return }  // lying flat: keep the last
            if cand == self.rotation { self.rotCount = 0; return }
            if cand == self.rotCandidate { self.rotCount += 1 } else { self.rotCandidate = cand; self.rotCount = 1 }
            if self.rotCount >= 3 {
                self.rotation = cand
                self.rotCount = 0
                self.cap?.setRotation(cand)
                self.announce()
            }
        }
    }

    private var camTags: [String] { cap?.multi == true ? ["back", "front"] : ["back"] }

    /// rider_hello with the current cameras, back lens and rotation (the hub updates its cameras live).
    private func announce() {
        link.sendJSON(["t": "rider_hello", "name": name, "cams": camTags, "lens": lens.rawValue, "rotation": rotation])
    }

    private func configureAudio() {
        let a = AVAudioSession.sharedInstance()
        try? a.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .duckOthers])
        try? a.setActive(true)
    }

    private func startEars() async {
        let micOK = await AVAudioApplication.requestRecordPermission()
        let speechOK = await Self.speechAuth()
        guard micOK, speechOK else { micNote = "Microphone or speech recognition is off (Settings > Go2)"; return }
        let e = RiderEars()
        let link = self.link
        e.onPCM = { d in link.sendTagged("ai", d) }
        e.onText = { [weak self] text, final in
            Task { @MainActor in
                guard let self else { return }
                if final { self.heard = text }
                self.link.sendJSON(["t": "rider_heard", "text": text, "final": final])
            }
        }
        do {
            try e.start()
            ears = e
            micNote = e.onDevice ? nil : "Speech recognition is not on-device on this phone (uses Apple's servers)"
        } catch {
            micNote = "Microphone did not start: \(error.localizedDescription)"
        }
    }

    nonisolated private static func speechAuth() async -> Bool {
        await withCheckedContinuation { c in
            SFSpeechRecognizer.requestAuthorization { c.resume(returning: $0 == .authorized) }
        }
    }

    // MARK: adaptive stream + status (1 Hz)

    private func tick() {
        let c = link.takeCounts()
        fps = c.frames
        kbps = c.bytes * 8 / 1000
        battery = UIDevice.current.batteryLevel
        thermal = ProcessInfo.processInfo.thermalState
        let bad = lagEvents > 0 || (c.dropped > 0 && Double(c.dropped) / Double(c.frames + c.dropped) > 0.1)
        lagEvents = 0
        if bad { badStreak += 1; goodStreak = 0 } else { goodStreak += 1; badStreak = 0 }
        if badStreak >= 2, Date() > holdUntil, let d = res.down {
            setStep(d, note: "stepped down to \(d.label): frames lagging")
            badStreak = 0
            holdUntil = Date().addingTimeInterval(5)
        } else if goodStreak >= 20, res < maxRes, let u = res.up {
            setStep(u, note: u == maxRes ? nil : "stepping back up: \(u.label)")
            goodStreak = 0
        }
        link.sendJSON(["t": "rider_status", "battery": Double(battery), "thermal": thermalLabel, "fps": fps,
                       "res": res.rawValue, "max_res": maxRes.rawValue, "lens": lens.rawValue, "codec": "h264",
                       "kbps": kbps, "auto": autoNote ?? "", "zoom": zoom,
                       "crop": ["x": crop.minX, "y": crop.minY, "w": crop.width, "h": crop.height],
                       "torch": ["on": torch.on, "level": Double(torch.level)]])
    }

    private func setStep(_ r: RiderRes, note: String?) {
        res = r
        autoNote = note
        cap?.setRes(r)
    }

    var thermalLabel: String {
        switch thermal {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    // MARK: hub link

    private func connectLoop(addr: HubAddress) async {
        while running, !Task.isCancelled {
            guard let url = addr.url("ws", "/ws") else { status = "Bad hub address"; statusTone = .critical; return }
            status = "Connecting to \(addr.label)"; statusTone = .warning
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 10
            let s = URLSession(configuration: cfg)
            let t = s.webSocketTask(with: url)
            t.maximumMessageSize = 1 << 20
            wsSession = s
            t.resume()
            link.attach(t)
            var hello: [String: Any] = ["t": "hello", "role": "rider", "name": name, "lite": true, "cams": camTags,
                                        "lens": lens.rawValue, "rotation": rotation]
            if let code = PairingStore.code(for: addr) { hello["code"] = code }
            link.sendJSON(hello)
            cap?.requestKeyframe()
            await receive(t)
            link.attach(nil)
            s.invalidateAndCancel()
            cameras = []
            if running, !Task.isCancelled {
                if statusTone != .critical { status = "Hub lost, reconnecting"; statusTone = .warning }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private func receive(_ t: URLSessionWebSocketTask) async {
        while running, !Task.isCancelled {
            guard let m = try? await t.receive() else { return }
            if case .data(let b) = m {  // dog audio: [2]"ao"[pcm16] while a pilot talks
                if b.count > 3, b[b.startIndex] == 2, b[b.startIndex + 1] == 0x61, b[b.startIndex + 2] == 0x6F, talkFrom != nil {
                    talkPlayer.enqueue(b.dropFirst(3))
                }
                continue
            }
            guard case .string(let s) = m, let d = s.data(using: .utf8),
                  let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let kind = o["t"] as? String
            else { continue }
            switch kind {
            case "hello_ack":
                if o["role"] as? String != "rider" {
                    status = "The hub made this phone a viewer: pair it first (Home > pairing code)"
                    statusTone = .critical
                }
            case "rider_ack":
                cameras = o["cameras"] as? [String] ?? []
                status = "Riding: streaming to \(t.currentRequest?.url?.host ?? "hub")"
                statusTone = .success
                // dog audio: this phone is the dog's speaker, and its mic when the microphone is on
                var reg: [String: Any] = ["t": "audio_register", "name": name, "sink": ["rate": 16000, "format": "pcm16"]]
                if ears != nil { reg["source"] = ["rate": 16000, "format": "pcm16"] }
                link.sendJSON(reg)
            case "audio_in_ctl":
                listeners = o["on"] as? Bool == true
                ears?.setStreaming(listeners)
            case "audio_out_ctl":
                if o["on"] as? Bool == true {
                    talkFrom = o["from"] as? String ?? "pilot"
                    ears?.setTalkMuted(true)
                    talkPlayer.start()
                } else {
                    talkFrom = nil
                    talkPlayer.stop()
                    ears?.setTalkMuted(false)
                }
            case "rider_say":
                if let text = o["text"] as? String, !text.isEmpty {
                    said = text
                    speaker.say(text)
                }
            case "rider_keyframe":
                lagEvents += 1
                cap?.requestKeyframe()
            case "rider_stream":
                if let r = (o["resolution"] as? String).flatMap(RiderRes.init(rawValue:)) {
                    maxRes = r
                    setStep(r, note: nil)
                    goodStreak = 0; badStreak = 0
                    holdUntil = Date().addingTimeInterval(5)
                }
                if let l = (o["lens"] as? String).flatMap(RiderLens.init(rawValue:)), let c = cap, let b = c.base(of: l) {
                    await applyZoom(c, b, 0.5, 0.5)
                }
            case "rider_torch":
                if let c = cap {
                    let on = o["on"] as? Bool == true
                    let level = (o["level"] as? NSNumber)?.floatValue ?? 1
                    let r = await Task.detached { c.setTorch(on, level: level) }.value
                    torch = (r.0, r.1)
                }
            case "rider_zoom":
                if let f = (o["factor"] as? NSNumber)?.doubleValue, let c = cap {
                    let x = (o["x"] as? NSNumber)?.doubleValue, y = (o["y"] as? NSNumber)?.doubleValue
                    await applyZoom(c, f, x, y)
                }
            case "rider_lens":
                if let l = (o["lens"] as? String).flatMap(RiderLens.init(rawValue:)) {
                    if let c = cap, let b = c.base(of: l) { await applyZoom(c, b, 0.5, 0.5) } else { announce() }
                }
            case "rider_photo":
                let req = o["req"] as? String ?? ""
                if o["lens"] as? String == "front" {
                    await frontPhoto(req: req)
                } else {
                    let want = (o["lens"] as? String).flatMap(RiderLens.init(rawValue:))
                    await takePhoto(req: req, lens: want)
                }
            default: break
            }
        }
    }

    /// rider_zoom / rider_lens: camera-app zoom; announce when the lens in use changes (hub renames the camera).
    private func applyZoom(_ c: RiderCapture, _ f: Double, _ x: Double?, _ y: Double?) async {
        let before = lens
        let r = await Task.detached { c.setZoom(f, x: x, y: y) }.value
        zoom = r.0
        crop = r.1
        try? await Task.sleep(for: .milliseconds(400))  // virtual device: lens switch follows the ramp
        syncCapture()
        if lens != before { announce() }
    }

    private func frontPhoto(req: String) async {
        guard let c = cap, c.multi, let (jpg, w, h) = await c.photo(.front) else {
            link.sendJSON(["t": "rider_photo_result", "req": req, "ok": false, "error": "the front camera is off on the rider phone"])
            return
        }
        link.sendTagged("p:" + req, jpg)
        link.sendJSON(["t": "rider_photo_result", "req": req, "ok": true, "w": w, "h": h, "lens": "front"])
        lastPhoto = "\(w)x\(h) front, \(jpg.count / 1024) kB"
    }

    /// A full-resolution still of the whole captured frame (no digital crop). Another lens: zoom to that lens's
    /// start, let exposure settle, shoot, zoom back.
    private func takePhoto(req: String, lens want: RiderLens?) async {
        guard let c = cap else { return }
        let saved = c.zoomState
        var shotLens = lens
        if let want, want != lens {
            guard let b = c.base(of: want) else {
                link.sendJSON(["t": "rider_photo_result", "req": req, "ok": false, "error": "this phone has no \(want.rawValue) lens"])
                return
            }
            _ = await Task.detached { c.setZoom(b, x: 0.5, y: 0.5) }.value
            try? await Task.sleep(for: .milliseconds(900))
            shotLens = want
        }
        let shot = await c.photo()
        if shotLens != lens {
            _ = await Task.detached { c.setZoom(saved.zoom, x: saved.crop.midX, y: saved.crop.midY) }.value
        }
        guard let (jpg, w, h) = shot else {
            link.sendJSON(["t": "rider_photo_result", "req": req, "ok": false, "error": "no frame from the camera"])
            return
        }
        link.sendTagged("p:" + req, jpg)
        link.sendJSON(["t": "rider_photo_result", "req": req, "ok": true, "w": w, "h": h, "lens": shotLens.rawValue])
        lastPhoto = "\(w)x\(h) \(shotLens.label), \(jpg.count / 1024) kB"
    }
}

// MARK: - screen

struct RiderView: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    @State private var rider = RiderSession()
    @AppStorage("go2.rider.name") private var name = "rider"
    @AppStorage("go2.rider.lens") private var lensRaw = "wide"
    @AppStorage("go2.rider.res") private var resRaw = "1080p"
    @AppStorage("go2.rider.mic") private var mic = true
    @AppStorage("go2.rider.front") private var front = true

    var body: some View {
        Group {
            if rider.running { live } else { setup }
        }
        .onChange(of: rider.running) { _, on in hub.videoPaused = on }
        .onDisappear {
            rider.stop()
            hub.videoPaused = false
        }
    }

    private var setup: some View {
        ModeScaffold(title: "Rider", showTakeControl: false) {
            ScrollView {
                VStack(alignment: .leading, spacing: DS.Space.s3) {
                    Text("Mount this phone on the dog's back, back camera facing forward, any orientation (frames are turned upright), and start. It streams its camera to the hub, takes 4K stills when asked, listens, and speaks what the agent says.")
                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    VStack(alignment: .leading, spacing: DS.Space.s2) {
                        Text("Name").font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                        TextField("rider", text: $name)
                            .foregroundStyle(Tok.textPrimary)
                            .textInputAutocapitalization(.never).autocorrectionDisabled()
                            .font(TypeScale.body)
                        Text("Lens").font(TypeScale.label).foregroundStyle(Tok.textPrimary).padding(.top, DS.Space.s2)
                        Picker("Lens", selection: $lensRaw) {
                            ForEach(RiderLens.available) { Text($0.label).tag($0.rawValue) }
                        }.pickerStyle(.segmented)
                        Text("Stream (top step; it steps down on weak WiFi)").font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                            .padding(.top, DS.Space.s2)
                        Picker("Stream", selection: $resRaw) {
                            ForEach(RiderRes.allCases) { Text($0.label).tag($0.rawValue) }
                        }.pickerStyle(.segmented)
                        Toggle(isOn: $front) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Front camera too (backward view)").font(TypeScale.body).foregroundStyle(Tok.textPrimary)
                                Text(AVCaptureMultiCamSession.isMultiCamSupported
                                     ? "Both cameras at once limits the back camera and stills to what multi-cam allows (often 1080p-1440p). Off = 4K."
                                     : "This phone can't run two cameras at once.")
                                    .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                            }
                        }
                        .tint(Tok.successFg)
                        .disabled(!AVCaptureMultiCamSession.isMultiCamSupported)
                        .padding(.top, DS.Space.s2)
                        Toggle(isOn: $mic) {
                            Text("Microphone and speaker").font(TypeScale.body).foregroundStyle(Tok.textPrimary)
                        }
                        .tint(Tok.successFg)
                        .padding(.top, DS.Space.s2)
                    }
                    .padding(DS.Space.s3)
                    .glassPanel(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
                    Button {
                        guard let a = hub.address else { return }
                        let l = RiderLens(rawValue: lensRaw).flatMap { RiderLens.available.contains($0) ? $0 : nil } ?? .wide
                        let r = RiderRes(rawValue: resRaw) ?? .r1080
                        Task { await rider.start(addr: a, name: name.isEmpty ? "rider" : name, lens: l, maxRes: r, mic: mic, front: front) }
                    } label: {
                        Text("Start Rider mode").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(PillButtonStyle(kind: .primary, height: 52))
                    .disabled(hub.address == nil)
                    if rider.statusTone == .critical {
                        Text(rider.status).font(TypeScale.caption).foregroundStyle(Tone.critical.fg)
                    }
                }
            }
            .scrollIndicators(.hidden)
        }
    }

    private var live: some View {
        ZStack {
            Tok.bgScrim.ignoresSafeArea()
            VStack(alignment: .leading, spacing: DS.Space.s3) {
                HStack(spacing: DS.Space.s2) {
                    Circle().fill(rider.statusTone == .neutral ? Tok.textTertiary : rider.statusTone.fg).frame(width: 10, height: 10)
                    Text(rider.status).font(TypeScale.heading).foregroundStyle(Tok.textOnScrim)
                }
                Text("Stream \(rider.res.label) H.264 · \(rider.fps) fps · \(String(format: "%.1f", Double(rider.kbps) / 1000)) Mbit/s")
                    .font(TypeScale.numeral).foregroundStyle(Tok.textOnScrim)
                Text("Top step \(rider.maxRes.label) · back \(rider.capture.w)x\(rider.capture.h) \(rider.lens.label)")
                    .font(TypeScale.numeral).foregroundStyle(Tok.textOnScrim)
                Text("\(rider.front.map { "Front \($0.w)x\($0.h)" } ?? "Front off") · rotation \(rider.rotation)° · zoom \(String(format: "%.1f", rider.zoom))x")
                    .font(TypeScale.numeral).foregroundStyle(Tok.textOnScrim)
                if let n = rider.autoNote { Text(n).font(TypeScale.caption).foregroundStyle(Tone.warning.fg) }
                Text("Battery \(rider.battery < 0 ? "--" : "\(Int(rider.battery * 100)) %")   Thermal \(rider.thermalLabel)\(rider.thermal == .critical ? " · 15 fps" : "")")
                    .font(TypeScale.numeral)
                    .foregroundStyle(rider.thermal == .critical ? Tone.critical.fg : rider.thermal == .serious ? Tone.warning.fg : Tok.textOnScrim)
                Text(rider.speaker.label).font(TypeScale.caption).foregroundStyle(Tok.textTertiary)
                if rider.torch.on { Text("Light on \(Int(rider.torch.level * 100)) %").font(TypeScale.caption).foregroundStyle(Tone.warning.fg) }
                if let n = rider.micNote { Text(n).font(TypeScale.caption).foregroundStyle(Tone.warning.fg) }
                if rider.listeners { Text("Someone is listening").font(TypeScale.caption).foregroundStyle(Tone.success.fg) }
                if let f = rider.talkFrom { Text("\(f) is talking").font(TypeScale.caption).foregroundStyle(Tone.success.fg) }
                if let p = rider.lastPhoto { Text("Last still: \(p)").font(TypeScale.caption).foregroundStyle(Tok.textTertiary) }
                if !rider.heard.isEmpty { Text("Heard: \(rider.heard)").font(TypeScale.caption).foregroundStyle(Tok.textTertiary).lineLimit(2) }
                if !rider.said.isEmpty { Text("Said: \(rider.said)").font(TypeScale.caption).foregroundStyle(Tok.textTertiary).lineLimit(2) }
                Spacer()
                Button("Stop Rider mode") { rider.stop() }
                    .font(TypeScale.label)
                    .foregroundStyle(Tok.textOnScrim)
                    .padding(DS.Space.s3)
                    .overlay(Capsule().strokeBorder(Tok.textTertiary, lineWidth: 1))
            }
            .padding(DS.Space.s5)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
    }
}
