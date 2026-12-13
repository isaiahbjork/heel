import AVFoundation
import FluidAudio
import Foundation
import Observation
import os

/// Rider mode speaker: the on-device Kokoro-82M voice (FluidAudio,
/// https://github.com/FluidInference/FluidAudio), voice af_heart, CPU compute (keeps working with the screen locked). Apple's voice speaks
/// until Kokoro is ready (the first launch downloads the model from Hugging Face).

private let voiceLog = Logger(subsystem: "com.example.heel", category: "rider-voice")

@Observable
final class NeuralVoice {
    enum State: Equatable { case idle, loading, ready, failed(String) }

    var state: State = .idle
    var lastRenderMs: Int?

    @ObservationIgnored private var manager: KokoroAneManager?
    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private let player = AVAudioPlayerNode()
    @ObservationIgnored private let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1)!
    @ObservationIgnored private var cache: [String: AVAudioPCMBuffer] = [:]

    init() {
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
    }

    var isReady: Bool { state == .ready }

    func load(voice: String) async {
        guard manager == nil, state != .loading else { return }
        state = .loading
        let began = Date()
        let m = KokoroAneManager(defaultVoice: voice, computeUnits: .cpuOnly)
        do {
            try await m.initialize(preloadVoices: [voice])
            manager = m
            state = .ready
            voiceLog.info("kokoro ready in \(Int(Date().timeIntervalSince(began)))s")
            _ = try? await render("Ready.", voice: voice)  // warm the pipeline
        } catch {
            state = .failed(error.localizedDescription)
            voiceLog.error("kokoro failed: \(error.localizedDescription)")
        }
    }

    func render(_ text: String, voice: String, speed: Float = 1.0) async throws -> AVAudioPCMBuffer {
        let key = "\(voice)|\(speed)|\(text)"
        if let b = cache[key] { return b }
        guard let manager else { throw CancellationError() }
        let started = Date()
        let result = try await manager.synthesizeDetailed(text: text, voice: voice, speed: speed)
        lastRenderMs = Int(Date().timeIntervalSince(started) * 1000)
        var samples = result.samples
        if let first = samples.firstIndex(where: { abs($0) > 0.01 }), let last = samples.lastIndex(where: { abs($0) > 0.01 }) {
            let pad = 600  // 25 ms
            samples = Array(samples[max(0, first - pad)...min(samples.count - 1, last + pad)])
        }
        let n = samples.count
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else {
            throw CancellationError()
        }
        buf.frameLength = AVAudioFrameCount(n)
        samples.withUnsafeBufferPointer { src in
            buf.floatChannelData![0].update(from: src.baseAddress!, count: n)
        }
        if text.count < 40 { cache[key] = buf }
        return buf
    }

    /// Plays to the end. The caller owns the audio session.
    func play(_ buf: AVAudioPCMBuffer) async {
        if !engine.isRunning {
            engine.prepare()
            do { try engine.start() } catch { voiceLog.error("engine start failed: \(error.localizedDescription)"); return }
        }
        let seconds = Double(buf.frameLength) / buf.format.sampleRate
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let once = OnceBox(c)
            player.scheduleBuffer(buf, at: nil, options: [], completionCallbackType: .dataPlayedBack) { @Sendable _ in once.resume(()) }
            player.play()
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(seconds + 2))
                once.resume(())  // iOS stopped the engine mid-line: never wait forever
            }
        }
    }

    func stop() {
        player.stop()
        if engine.isRunning { engine.stop() }
    }
}

/// Apple's voice, used until Kokoro is ready (or if it failed). say() returns when the line is done.
nonisolated final class AppleVoice: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
    private let synth = AVSpeechSynthesizer()
    private let lock = NSLock()
    private var done: OnceBox<Void>?

    override init() {
        super.init()
        synth.delegate = self
    }

    func say(_ text: String) async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let once = OnceBox(c)
            lock.lock(); done = once; lock.unlock()
            let u = AVSpeechUtterance(string: text)
            u.volume = 1.0
            u.voice = AVSpeechSynthesisVoice(language: "en-US")
            synth.speak(u)
            DispatchQueue.global().asyncAfter(deadline: .now() + 30) { once.resume(()) }
        }
    }

    func stop() { synth.stopSpeaking(at: .immediate) }

    private func finish() { lock.lock(); let d = done; done = nil; lock.unlock(); d?.resume(()) }
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) { finish() }
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) { finish() }
}

/// One line at a time, Kokoro when ready, else Apple's voice. onSpeaking(true/false) mutes the mic around it.
@Observable
final class RiderSpeaker {
    static let voiceID = "af_heart"  // Kokoro voice af_heart
    let neural = NeuralVoice()
    @ObservationIgnored private let apple = AppleVoice()
    @ObservationIgnored private var chain: Task<Void, Never>?
    @ObservationIgnored var onSpeaking: ((Bool) -> Void)?

    var label: String {
        switch neural.state {
        case .idle: "Voice: Apple (Kokoro off)"
        case .loading: "Voice loading (Kokoro; Apple voice until ready)"
        case .ready: "Voice: Kokoro \(Self.voiceID)"
        case .failed(let e): "Voice: Apple (Kokoro failed: \(e))"
        }
    }

    func load() { Task { await neural.load(voice: Self.voiceID) } }

    func say(_ text: String) {
        let prev = chain
        chain = Task { [weak self] in
            await prev?.value
            guard let self, !Task.isCancelled else { return }
            self.onSpeaking?(true)
            if self.neural.isReady, let buf = try? await self.neural.render(text, voice: Self.voiceID) {
                await self.neural.play(buf)
            } else {
                await self.apple.say(text)
            }
            try? await Task.sleep(for: .milliseconds(400))  // room echo
            self.onSpeaking?(false)
        }
    }

    func stop() {
        chain?.cancel(); chain = nil
        apple.stop()
        neural.stop()
    }
}
