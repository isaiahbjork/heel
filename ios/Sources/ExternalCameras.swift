import SwiftUI
import UIKit

/// Live MJPEG from one external camera (`/cameras/{id}/video.mjpeg?max_w=1280&fps=10`), same reader as the dog video.
/// Streams only while at least one view holds it (`.streamsCamera`); the last holder leaving stops the stream
/// and drops the frame, so a camera costs WiFi only while it is on screen.
@Observable
final class CameraFeed {
    let id: String
    private(set) var image: UIImage?
    private(set) var fps = 0.0
    private(set) var error: String?

    @ObservationIgnored private let url: () -> URL?
    @ObservationIgnored private var holders = 0
    @ObservationIgnored private var retry: Task<Void, Never>?
    @ObservationIgnored private lazy var stream = MJPEGStream(
        onFrame: { [weak self] img, fps in
            guard let self, self.holders > 0 else { return }
            self.image = img
            self.fps = fps
            self.error = nil
        },
        onState: { [weak self] streaming, err in
            guard let self, self.holders > 0, !streaming else { return }
            self.error = err
            self.fps = 0
            self.scheduleRetry()
        })

    init(id: String, url: @escaping () -> URL?) {
        self.id = id
        self.url = url
    }

    func hold() {
        holders += 1
        if holders == 1 { start() }
    }

    func release() {
        guard holders > 0 else { return }
        holders -= 1
        if holders == 0 { halt() }
    }

    /// Hub disconnect: stop for good, whoever still holds it.
    func shutdown() {
        holders = 0
        halt()
    }

    private func start() {
        retry?.cancel(); retry = nil
        guard let u = url() else { error = "Not connected"; return }
        stream.start(url: u)
    }

    private func halt() {
        retry?.cancel(); retry = nil
        stream.stop()
        image = nil
        fps = 0
        error = nil
    }

    private func scheduleRetry() {
        guard retry == nil else { return }
        retry = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard let self, !Task.isCancelled else { return }
            self.retry = nil
            if self.holders > 0 { self.start() }
        }
    }
}

extension View {
    /// Holds `feed` while this view is on screen: the stream starts on appear and stops on disappear.
    func streamsCamera(_ feed: CameraFeed) -> some View {
        task(id: ObjectIdentifier(feed)) {
            feed.hold()
            while !Task.isCancelled { try? await Task.sleep(for: .seconds(3600)) }
            feed.release()
        }
    }
}

/// One external camera's live picture, with the not-live / waiting state on top. Used for Drive (main and
/// picture-in-picture) and the full-screen camera.
struct CameraPanel: View {
    @Environment(HubClient.self) private var hub
    let id: String
    /// Small copy (640 px, 10 fps) for picture-in-picture.
    var pip = false

    var body: some View {
        let cam = hub.camera(id)
        if !pip, cam?.kind == "phone" {
            h264Body(cam)  // rider phone: its own H.264, 30 fps, hardware decode
        } else {
            mjpegBody(cam)
        }
    }

    private func h264Body(_ cam: ExternalCamera?) -> some View {
        let feed = hub.h264Feed(id)
        let live = cam?.live == true
        return ZStack {
            Tok.bgScrim
            H264View(feed: feed).opacity(feed.live ? (live ? 1 : 0.4) : 0)
            if !live || !feed.live {
                Text(!hub.isConnected ? "Not connected" : cam.map { $0.live ? "Waiting for \($0.title.lowercased())" : "\($0.title) not live" } ?? "Camera not on the hub")
                    .font(TypeScale.caption)
                    .foregroundStyle(Tok.textOnScrim.opacity(0.8))
                    .multilineTextAlignment(.center)
                    .padding(DS.Space.s2)
            }
        }
        .task(id: ObjectIdentifier(feed)) {
            feed.hold()
            while !Task.isCancelled { try? await Task.sleep(for: .seconds(3600)) }
            feed.release()
        }
        .accessibilityLabel(cam.map { "\($0.title)\(live ? "" : ", not live")" } ?? "External camera")
    }

    private func mjpegBody(_ cam: ExternalCamera?) -> some View {
        let feed = hub.cameraFeed(id, pip: pip)
        let live = cam?.live == true
        return ZStack {
            Tok.bgScrim
            if let img = feed.image {
                Image(uiImage: img).resizable().aspectRatio(contentMode: .fit)
                    .opacity(live ? 1 : 0.4)
            }
            if !live || feed.image == nil {
                Text(status(cam: cam, feed: feed))
                    .font(TypeScale.caption)
                    .foregroundStyle(Tok.textOnScrim.opacity(0.8))
                    .multilineTextAlignment(.center)
                    .padding(DS.Space.s2)
            }
        }
        .streamsCamera(feed)
        .accessibilityLabel(cam.map { "\($0.title)\(live ? "" : ", not live")" } ?? "External camera")
    }

    private func status(cam: ExternalCamera?, feed: CameraFeed) -> String {
        guard hub.isConnected else { return "Not connected" }
        guard let cam else { return "Camera not on the hub" }
        if !cam.live { return "\(cam.title) not live" }
        return feed.error ?? "Waiting for \(cam.title.lowercased())"
    }
}

/// Picks the video source for Drive: the dog camera or one of the hub's external cameras.
/// `selection` is "" for the dog camera, else a camera id. Same chip as Tight (glass capsule, 32 pt, 44 pt touch).
/// Hidden while the hub has no external camera and the dog camera is picked.
struct CameraSourceMenu: View {
    @Environment(HubClient.self) private var hub
    @Binding var selection: String

    var body: some View {
        let cams = hub.state.cameras
        if !cams.isEmpty || !selection.isEmpty {
            Menu {
                Picker("Video", selection: $selection) {
                    Text(hub.video == nil ? "Dog camera · no video" : "Dog camera").tag("")
                    ForEach(cams) { c in
                        Text(c.live ? c.name : "\(c.name) · not live").tag(c.id)
                    }
                    if !selection.isEmpty, !cams.contains(where: { $0.id == selection }) {
                        Text("\(selection) · not on the hub").tag(selection)
                    }
                }
            } label: {
                chip
            }
            .menuOrder(.fixed)
            .accessibilityLabel("Video source, \(label.text)\(label.live ? "" : ", not live")")
        }
    }

    private var label: (text: String, live: Bool) {
        if selection.isEmpty { return ("Dog camera", hub.video != nil) }
        guard let c = hub.camera(selection) else { return ("Camera", false) }
        return (c.name, c.live)
    }

    private var chip: some View {
        let l = label
        return HStack(spacing: DS.Space.s1 + 2) {
            Circle().fill(l.live ? Tok.successFg : Tok.warningFg).frame(width: 6, height: 6)
            Text(l.live ? l.text : "\(l.text) · not live")
                .font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                .lineLimit(1).truncationMode(.middle)
            Image(systemName: "chevron.up.chevron.down")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(Tok.textSecondary)
        }
        .padding(.horizontal, DS.Space.s3)
        .frame(height: 32)
        .glassPanel(Capsule(), interactive: true)
        .frame(minHeight: DS.Layout.touchTarget)
        .contentShape(Rectangle())
    }
}

/// Home: one row per live external camera ("Side yard camera"), a still that refreshes every 2 s
/// (a snapshot, not the stream), tap opens it full screen.
struct CameraRows: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    /// Live cameras as half-width 16:9 picture tiles, two per row (one camera = half a row, the rest left empty),
    /// with one "● name" chip over the corner like the dog preview. Opens full screen.
    var body: some View {
        let cams = hub.state.cameras.filter(\.live)
        if !cams.isEmpty {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.s3), GridItem(.flexible(), spacing: DS.Space.s3)],
                      alignment: .leading, spacing: DS.Space.s3) {
                ForEach(cams) { c in tile(c) }
            }
        }
    }

    private func tile(_ c: ExternalCamera) -> some View {
        Button { ui.cameraFull = CameraRef(id: c.id) } label: {
            VStack(alignment: .leading, spacing: DS.Space.s2) {
                Color.clear
                    .aspectRatio(16 / 9, contentMode: .fit)
                    .overlay { CameraSnapshot(id: c.id) }
                    .clipShape(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous)
                        .strokeBorder(Tok.borderHairline.opacity(0.5), lineWidth: 1))
                // name under the picture: dot + text, no pill
                HStack(spacing: DS.Space.s1 + 2) {
                    Circle().fill(Tone.success.fg).frame(width: 7, height: 7)
                    Text(c.title).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1)
                }
                .padding(.leading, DS.Space.s1)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(c.title) camera, \(detail(c)). Opens full screen")
    }

    private func detail(_ c: ExternalCamera) -> String {
        guard let e = c.lastEvent, !e.label.isEmpty else { return "live" }
        return "live, last seen \(e.label)"
    }
}

/// A still of one camera, refreshed every 2 s while on screen (GET /cameras/{id}/snapshot.jpg).
struct CameraSnapshot: View {
    @Environment(HubClient.self) private var hub
    let id: String
    @State private var image: UIImage?

    var body: some View {
        ZStack {
            Tok.bgScrim
            if let image {
                Image(uiImage: image).resizable().aspectRatio(contentMode: .fill)
                    .frame(maxWidth: .infinity, maxHeight: .infinity).clipped()
            } else {
                Image(systemName: "video").font(.system(size: 17)).foregroundStyle(Tok.textOnScrim.opacity(0.6))
            }
        }
        .task(id: id) {
            while !Task.isCancelled {
                if let url = hub.address?.url("http", CameraPaths.snapshot(id)) {
                    let req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 4)
                    if let (data, resp) = try? await URLSession.shared.data(for: req),
                       (resp as? HTTPURLResponse)?.statusCode == 200,
                       let thumb = await UIImage(data: data)?.byPreparingThumbnail(ofSize: CGSize(width: 336, height: 189)) {
                        image = thumb
                    }
                }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }
}

struct CameraRef: Identifiable, Hashable {
    let id: String
}

/// Rider phone forward camera, like the Camera app: pinch = zoom (0.5x ultrawide .. 15x; the phone picks the lens,
/// crops its 4K capture up to 2x around the pinch point, then sensor zoom), drag while zoomed = pan, double tap =
/// back to 1x. A pill at the top centre shows the factor while it changes.
struct RiderPinchZoom: ViewModifier {
    @Environment(HubClient.self) private var hub
    let id: String
    @State private var pinch: (z0: Double, x: Double, y: Double)?
    @State private var pan0: CGPoint?
    @State private var lastSent = Date.distantPast

    @ViewBuilder func body(content: Content) -> some View {
        if let cam = hub.camera(id), cam.isRiderBack {
            content.overlay {
                GeometryReader { g in
                    Color.clear
                        .contentShape(Rectangle())
                        .gesture(MagnifyGesture()
                            .onChanged { v in
                                let p = pinch ?? {
                                    let f = full(cam, g.size, v.startLocation)
                                    return (cam.zoom ?? 1, f.x, f.y)
                                }()
                                pinch = p
                                send(p.z0 * v.magnification, p.x, p.y, final: false)
                            }
                            .onEnded { v in
                                if let p = pinch { send(p.z0 * v.magnification, p.x, p.y, final: true) }
                                pinch = nil
                            })
                        .simultaneousGesture(DragGesture(minimumDistance: 8)
                            .onChanged { v in
                                let c = cam.crop ?? CGRect(x: 0, y: 0, width: 1, height: 1)
                                guard pinch == nil, c.width < 0.999 else { return }
                                let start = pan0 ?? CGPoint(x: c.midX, y: c.midY)
                                pan0 = start
                                let r = fit(cam, g.size)
                                send(cam.zoom ?? 1, start.x - v.translation.width / r.width * c.width,
                                     start.y - v.translation.height / r.height * c.height, final: false)
                            }
                            .onEnded { _ in pan0 = nil })
                        .simultaneousGesture(TapGesture(count: 2).onEnded { send(1, 0.5, 0.5, final: true) })
                }
            }
        } else {
            content
        }
    }

    private func send(_ z: Double, _ x: Double, _ y: Double, final: Bool) {
        let zz = min(15, max(0.5, z))
        hub.showToast(String(format: "%.1fx", zz), icon: "plus.magnifyingglass", tone: .neutral, for: 1)
        guard final || Date().timeIntervalSince(lastSent) > 0.1 else { return }
        lastSent = Date()
        hub.sendRiderZoom(zz, x: min(1, max(0, x)), y: min(1, max(0, y)))
    }

    /// Where the streamed image sits in the view (aspect fit).
    private func fit(_ cam: ExternalCamera, _ size: CGSize) -> CGRect {
        let hs = hub.h264Feed(id).size
        let img = hs.width > 0 ? hs : (hub.cameraFeed(id).image?.size ?? CGSize(width: 16, height: 9))
        let k = min(size.width / max(img.width, 1), size.height / max(img.height, 1))
        let w = img.width * k, h = img.height * k
        return CGRect(x: (size.width - w) / 2, y: (size.height - h) / 2, width: w, height: h)
    }

    /// A point in the view -> the same point in the full camera frame (0..1), through the current crop.
    private func full(_ cam: ExternalCamera, _ size: CGSize, _ p: CGPoint) -> CGPoint {
        let r = fit(cam, size)
        let u = min(1, max(0, (p.x - r.minX) / r.width)), v = min(1, max(0, (p.y - r.minY) / r.height))
        let c = cam.crop ?? CGRect(x: 0, y: 0, width: 1, height: 1)
        return CGPoint(x: c.minX + u * c.width, y: c.minY + v * c.height)
    }
}

/// One external camera full screen (from Home). Stop / Hold to kill stays at the bottom like every screen.
struct CameraFullView: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss
    let id: String

    var body: some View {
        let cam = hub.camera(id)
        let live = cam?.live == true
        ZStack(alignment: .top) {
            Tok.bgScrim.ignoresSafeArea()
            CameraPanel(id: id).modifier(RiderPinchZoom(id: id))
            ToastOverlay().padding(.top, DS.Layout.touchTarget + DS.Space.s2)
            VStack(spacing: DS.Space.s2) {
                HStack(spacing: DS.Space.s2) {
                    Button { dismiss() } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(Tok.textPrimary)
                            .frame(width: 36, height: 36)
                            .glassPanel(Circle(), interactive: true)
                            .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Close camera")
                    ScrimChip(tone: live ? .success : .warning, text: live ? (cam?.title ?? "Camera") : "\(cam?.title ?? "Camera") · not live")
                    Spacer(minLength: 0)
                    let fps = cam?.kind == "phone" ? hub.h264Feed(id).fps : hub.cameraFeed(id).fps
                    if live, fps > 0 { ScrimChip(dot: false, text: String(format: "%.0f fps", fps)) }
                }
                // rider controls: one centred row when it fits (landscape), else lens over audio (393 pt portrait)
                if id.hasPrefix("rider-") {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: DS.Space.s2) { RiderLensButton(); RiderLightButton(); DogAudioButtons() }
                        VStack(spacing: DS.Space.s2) { RiderLensButton(); RiderLightButton(); DogAudioButtons() }
                    }
                    .frame(maxWidth: .infinity)
                }
            }
            .padding(.horizontal, DS.Space.s4)
            .padding(.top, DS.Space.s1)
        }
        .bottomBar { SafetyBar().padding(.horizontal, DS.Space.s4).padding(.bottom, DS.Space.s2) }
        .environment(\.colorScheme, .dark)
    }
}
