import Foundation
import UIKit

/// Reads a multipart/x-mixed-replace MJPEG stream (GET /video.mjpeg) with URLSession and hands
/// decoded frames to `onFrame` on the main actor. Each part's Content-Length is used when present,
/// otherwise the part ends at the next boundary. No third-party code.
/// Note: URLSession already splits x-mixed-replace into one response per part; both paths are handled.
nonisolated final class MJPEGStream: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    // Everything below is touched only on `queue` (the session's serial delegate queue).
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.name = "mjpeg"
        return q
    }()
    private var session: URLSession?
    private var buffer = Data()
    private var boundary = Data("--frame".utf8)
    private var decoding = false
    private var pending: Data?  // newest frame that arrived while one was decoding
    private var partMode = false
    private var partLength: Int?
    private var frameTimes: [CFAbsoluteTime] = []

    private let onFrame: @MainActor (UIImage, Double) -> Void
    private let onState: @MainActor (Bool, String?) -> Void

    /// onFrame(image, fps); onState(isStreaming, errorText)
    init(onFrame: @escaping @MainActor (UIImage, Double) -> Void,
         onState: @escaping @MainActor (Bool, String?) -> Void) {
        self.onFrame = onFrame
        self.onState = onState
    }

    func start(url: URL) {
        queue.addOperation { [self] in
            stopLocked()
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 5
            cfg.timeoutIntervalForResource = .infinity
            cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
            let s = URLSession(configuration: cfg, delegate: self, delegateQueue: queue)
            session = s
            s.dataTask(with: url).resume()
        }
    }

    func stop() {
        queue.addOperation { [self] in stopLocked() }
    }

    private func stopLocked() {
        session?.invalidateAndCancel()
        session = nil
        buffer.removeAll(keepingCapacity: false)
        frameTimes.removeAll()
        pending = nil
        partMode = false
    }

    // MARK: URLSessionDataDelegate

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
        guard session === self.session else { completionHandler(.cancel); return }
        // URLSession splits multipart/x-mixed-replace itself (measured: one response per part, mime
        // image/jpeg, expectedContentLength = the part's Content-Length). Then each part's bytes are
        // one JPEG. If a server's stream isn't split, fall back to parsing boundaries ourselves.
        if let mime = response.mimeType, mime.hasPrefix("image/") {
            if partMode, !buffer.isEmpty { deliver(buffer) } // previous part had no length
            partMode = true
            buffer.removeAll(keepingCapacity: true)
            partLength = response.expectedContentLength > 0 ? Int(response.expectedContentLength) : nil
            completionHandler(.allow)
            return
        }
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            report(false, "Video returned HTTP \(code)")
            completionHandler(.cancel)
            return
        }
        let ctype = http.value(forHTTPHeaderField: "Content-Type") ?? ""
        if let r = ctype.range(of: "boundary=") {
            var b = String(ctype[r.upperBound...])
            if let semi = b.firstIndex(of: ";") { b = String(b[..<semi]) }
            b = b.trimmingCharacters(in: CharacterSet(charactersIn: "\" "))
            if !b.hasPrefix("--") { b = "--" + b }
            boundary = Data(b.utf8)
        }
        partMode = false
        report(true, nil)
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard session === self.session else { return }
        buffer.append(data)
        if partMode {
            if let n = partLength, buffer.count >= n {
                deliver(Data(buffer.prefix(n)))
                buffer.removeAll(keepingCapacity: true)
            }
        } else {
            parse()
        }
        if buffer.count > 8_000_000 { buffer.removeAll() } // corrupt stream guard
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard session === self.session else { return }
        let text = error.map { ($0 as NSError).code == NSURLErrorCancelled ? nil : $0.localizedDescription } ?? "Video stream ended"
        report(false, text)
    }

    // MARK: parsing

    private static let headerEnd = Data("\r\n\r\n".utf8)

    private func parse() {
        while true {
            guard let b = buffer.range(of: boundary) else { return }
            guard let h = buffer.range(of: Self.headerEnd, in: b.upperBound..<buffer.endIndex) else { return }
            let headers = String(decoding: buffer[b.upperBound..<h.lowerBound], as: UTF8.self).lowercased()
            let bodyStart = h.upperBound
            var bodyEnd: Data.Index
            if let len = Self.contentLength(headers) {
                bodyEnd = bodyStart + len
                guard buffer.endIndex >= bodyEnd else { return }
            } else {
                guard let next = buffer.range(of: boundary, in: bodyStart..<buffer.endIndex) else { return }
                bodyEnd = next.lowerBound
            }
            let jpeg = Data(buffer[bodyStart..<bodyEnd])
            buffer.removeSubrange(buffer.startIndex..<bodyEnd)
            deliver(jpeg)
        }
    }

    private static func contentLength(_ headers: String) -> Int? {
        for line in headers.split(whereSeparator: \.isNewline) where line.hasPrefix("content-length:") {
            return Int(line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces))
        }
        return nil
    }

    private func deliver(_ jpeg: Data) {
        let now = CFAbsoluteTimeGetCurrent()
        frameTimes.append(now)
        frameTimes.removeAll { now - $0 > 2 }
        let fps = Double(frameTimes.count) / 2
        // One decode at a time; while it runs, keep only the NEWEST frame (older ones are dropped, never queued),
        // so the picture is always the latest one the hub sent.
        guard !decoding else { pending = jpeg; return }
        decode(jpeg, fps)
    }

    private func decode(_ jpeg: Data, _ fps: Double) {
        decoding = true
        let onFrame = self.onFrame
        let q = queue
        Task.detached(priority: .userInitiated) { [weak self] in
            let img = UIImage(data: jpeg)?.preparingForDisplay()
            if let img { await MainActor.run { onFrame(img, fps) } }
            q.addOperation { [weak self] in
                guard let self else { return }
                self.decoding = false
                if let next = self.pending {
                    self.pending = nil
                    self.decode(next, fps)
                }
            }
        }
    }

    private func report(_ streaming: Bool, _ error: String?) {
        let onState = self.onState
        Task { @MainActor in onState(streaming, error) }
    }
}
