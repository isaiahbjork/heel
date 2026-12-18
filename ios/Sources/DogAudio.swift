import AVFoundation
import SwiftUI

/// Dog audio (PROTOCOL.md "Dog audio (v1)"): two-way audio like a security camera. Listen = the hub's
/// `GET /audio/listen` raw 16 kHz PCM16 stream into a player; Talk = this phone's mic as 16 kHz PCM16, binary
/// `[2]"ao"[pcm]` on the hub WS after `audio_talk on`. The hub routes it to whatever mic / speaker the dog has
/// (the rider phone now, hardware later): nothing here names the device.

nonisolated enum DogPCM {
    static let rate: Double = 16000
    static let int16 = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: rate, channels: 1, interleaved: true)!
    static let float = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false)!

    static func frame(_ tag: String, _ pcm: Data) -> Data {
        var d = Data([UInt8(tag.utf8.count)])
        d.append(contentsOf: Array(tag.utf8))
        d.append(pcm)
        return d
    }
}

/// Mic buffers (any format) -> 16 kHz mono PCM16 little-endian. One per tap (not thread safe).
nonisolated final class PCM16Converter: @unchecked Sendable {
    private var conv: AVAudioConverter?

    func convert(_ buf: AVAudioPCMBuffer) -> Data? {
        if conv == nil || conv?.inputFormat != buf.format { conv = AVAudioConverter(from: buf.format, to: DogPCM.int16) }
        guard let conv else { return nil }
        let cap = AVAudioFrameCount(Double(buf.frameLength) * DogPCM.rate / buf.format.sampleRate) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: DogPCM.int16, frameCapacity: cap) else { return nil }
        let fed = FedFlag()
        var err: NSError?
        conv.convert(to: out, error: &err) { _, status in
            if fed.take() { status.pointee = .haveData; return buf }
            status.pointee = .noDataNow
            return nil
        }
        guard err == nil, out.frameLength > 0, let p = out.int16ChannelData else { return nil }
        return Data(bytes: p[0], count: Int(out.frameLength) * 2)
    }
}

nonisolated final class FedFlag: @unchecked Sendable {
    private var used = false
    /// true the first time only
    func take() -> Bool { defer { used = true }; return !used }
}

/// Plays 16 kHz PCM16 chunks as they arrive. Backlog over 0.5 s is dropped (latency stays low).
nonisolated final class PCMPlayer: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let lock = NSLock()
    private var queued = 0

    init() {
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: DogPCM.float)
    }

    func start() {
        if !engine.isRunning {
            engine.prepare()
            try? engine.start()
        }
        node.play()
    }

    func stop() {
        node.stop()
        if engine.isRunning { engine.stop() }
        lock.lock(); queued = 0; lock.unlock()
    }

    func enqueue(_ pcm: Data) {
        let n = pcm.count / 2
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: DogPCM.float, frameCapacity: AVAudioFrameCount(n)) else { return }
        lock.lock()
        if queued > Int(DogPCM.rate / 2) { lock.unlock(); return }
        queued += n
        lock.unlock()
        buf.frameLength = AVAudioFrameCount(n)
        let d = buf.floatChannelData![0]
        pcm.withUnsafeBytes { raw in
            for i in 0..<n { d[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self))) / 32768 }
        }
        if !engine.isRunning { start() }
        node.scheduleBuffer(buf) { @Sendable [weak self] in
            guard let self else { return }
            self.lock.lock(); self.queued -= n; self.lock.unlock()
        }
        if !node.isPlaying { node.play() }
    }
}

/// GET /audio/listen as a byte stream -> PCMPlayer.
nonisolated final class PCMStream: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let player: PCMPlayer
    private var session: URLSession?
    private var carry = Data()
    private let onEnd: @Sendable (String?) -> Void

    init(player: PCMPlayer, onEnd: @escaping @Sendable (String?) -> Void) {
        self.player = player
        self.onEnd = onEnd
    }

    func start(_ req: URLRequest) {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 15
        let s = URLSession(configuration: cfg, delegate: self, delegateQueue: q)
        session = s
        player.start()
        s.dataTask(with: req).resume()
    }

    func stop() {
        session?.invalidateAndCancel()
        session = nil
    }

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code == 200 { completionHandler(.allow); return }
        completionHandler(.cancel)
        onEnd(code == 403 ? "Pair as pilot to listen" : code == 404 ? "No microphone on the dog" : "Listen failed (\(code))")
    }

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        carry.append(data)
        let n = carry.count & ~1
        guard n > 0 else { return }
        player.enqueue(carry.prefix(n))
        carry = Data(carry.dropFirst(n))
    }

    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if (error as? URLError)?.code == .cancelled { return }
        onEnd(error == nil ? "The dog's microphone went away" : "Listen stopped: \(error!.localizedDescription)")
    }
}

/// This phone's mic -> 16 kHz PCM16 chunks (~40 ms).
nonisolated final class TalkMic: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let conv = PCM16Converter()
    var onChunk: (@Sendable (Data) -> Void)?

    func start() throws {
        let node = engine.inputNode
        node.installTap(onBus: 0, bufferSize: 2048, format: node.outputFormat(forBus: 0)) { [weak self] buf, _ in
            guard let self, let d = self.conv.convert(buf) else { return }
            self.onChunk?(d)
        }
        engine.prepare()
        try engine.start()
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }
}

/// Controller side: listen / talk state for the buttons.
@Observable
final class DogAudio {
    var listening = false
    var talking = false
    var note: String?

    @ObservationIgnored private let player = PCMPlayer()
    @ObservationIgnored private var stream: PCMStream?
    @ObservationIgnored private var mic: TalkMic?

    private func session(_ on: Bool) {
        let a = AVAudioSession.sharedInstance()
        if on {
            try? a.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker])
            try? a.setActive(true)
        } else if !listening && !talking {
            try? a.setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    func toggleListen(_ hub: HubClient) {
        if listening { stopListen(); return }
        guard let a = hub.address, let url = a.url("http", "/audio/listen") else { return }
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
        if let code = PairingStore.code(for: a) { req.setValue(code, forHTTPHeaderField: "X-Pair-Code") }
        listening = true
        note = nil
        session(true)
        let s = PCMStream(player: player) { [weak self] why in
            Task { @MainActor in
                guard let self, self.listening else { return }
                self.note = why
                self.stopListen()
            }
        }
        stream = s
        s.start(req)
    }

    func stopListen() {
        stream?.stop(); stream = nil
        player.stop()
        listening = false
        session(false)
    }

    func toggleTalk(_ hub: HubClient) {
        if talking { stopTalk(hub, tell: true); return }
        Task {
            guard await AVAudioApplication.requestRecordPermission() else { note = "Microphone access is off (Settings > Go2)"; return }
            session(true)
            let m = TalkMic()
            m.onChunk = { [weak hub] d in
                Task { @MainActor in hub?.sendBinary(DogPCM.frame("ao", d)) }
            }
            do {
                try m.start()
            } catch {
                note = "Microphone did not start"
                session(false)
                return
            }
            mic = m
            talking = true
            note = nil
            hub.sendAudioTalk(true)
        }
    }

    func stopTalk(_ hub: HubClient?, tell: Bool) {
        mic?.stop(); mic = nil
        if talking, tell { hub?.sendAudioTalk(false) }
        talking = false
        session(false)
    }

    /// `audio_talk_result` from the hub.
    func onTalkResult(ok: Bool, on: Bool?, reason: String?) {
        if !ok { note = reason ?? "Talk refused"; stopTalk(nil, tell: false); return }
        if on == false, talking {
            if let reason, reason != "done" { note = "Talk ended: \(reason)" }
            stopTalk(nil, tell: false)
        }
    }

    func stopAll() {
        stopListen()
        stopTalk(nil, tell: false)
    }
}

/// Speaker + mic buttons (Drive, a rider camera full screen). Hidden when the dog has no mic / speaker.
struct DogAudioButtons: View {
    @Environment(HubClient.self) private var hub

    var body: some View {
        let au = hub.dogAudio
        let hasMic = !hub.state.audioSources.isEmpty, hasSpeaker = !hub.state.audioSinks.isEmpty
        if hasMic || hasSpeaker || au.listening || au.talking {
            VStack(spacing: DS.Space.s1) {
            HStack(spacing: DS.Space.s2) {
                if hasMic || au.listening {
                    button(au.listening ? "speaker.wave.2.fill" : "speaker.slash", on: au.listening, tone: .success,
                           label: au.listening ? "Stop listening" : "Listen to the dog") { au.toggleListen(hub) }
                }
                if hasSpeaker || au.talking {
                    button(au.talking ? "mic.fill" : "mic", on: au.talking, tone: .critical,
                           label: au.talking ? "Stop talking" : "Talk through the dog") { au.toggleTalk(hub) }
                        .disabled(hub.role != "pilot" && !au.talking)
                }
            }
            if let n = au.note { ScrimChip(tone: .warning, text: n) }  // own line: never widens the button row
            }
        }
    }

    private func button(_ icon: String, on: Bool, tone: Tone, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(on ? tone.fg : Tok.textPrimary)
                .frame(width: 40, height: 40)
                .glassPanel(Circle(), interactive: true)
                .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}


/// Rider phone lens: tap toggles wide (1x) <-> ultrawide (0.5x). The label shows the lens it is on now.
struct RiderLensButton: View {
    @Environment(HubClient.self) private var hub

    var body: some View {
        if let cam = hub.state.cameras.first(where: { $0.isRiderBack }) {
            let ultra = cam.lens == "ultrawide"
            Button { hub.sendRiderLens(ultra ? "wide" : "ultrawide") } label: {
                Text(ultra ? "0.5x" : "1x")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(ultra ? Tone.warning.fg : Tok.textPrimary)
                    .frame(width: 40, height: 40)
                    .glassPanel(Circle(), interactive: true)
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(hub.role != "pilot")
            .accessibilityLabel(ultra ? "Rider lens: ultrawide, switch to wide" : "Rider lens: wide, switch to ultrawide")
        }
    }
}

/// Flashlight: tap = rider phone light on / off; long press = brightness and the dog's own LEDs.
struct RiderLightButton: View {
    @Environment(HubClient.self) private var hub

    var body: some View {
        if let cam = hub.state.cameras.first(where: { $0.isRiderBack }) {
            let on = cam.torchOn
            Button { hub.sendRiderTorch(!on) } label: {
                Image(systemName: on ? "flashlight.on.fill" : "flashlight.off.fill")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(on ? Tone.warning.fg : Tok.textPrimary)
                    .frame(width: 40, height: 40)
                    .glassPanel(Circle(), interactive: true)
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(hub.role != "pilot")
            .accessibilityLabel(on ? "Rider light off" : "Rider light on")
            .contextMenu {
                Section("Rider light") {
                    ForEach([0.25, 0.5, 1.0], id: \.self) { l in
                        Button("\(Int(l * 100)) %") { hub.sendRiderTorch(true, level: l) }
                    }
                    Button("Off") { hub.sendRiderTorch(false) }
                }
                Section("Dog LEDs") {
                    ForEach([10, 5, 0], id: \.self) { l in
                        Button(l == 0 ? "Off" : "Brightness \(l)") { hub.sendDogLight(l) }
                    }
                }
            }
        }
    }
}
