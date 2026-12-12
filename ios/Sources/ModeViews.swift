import SwiftUI

/// Actions: the live picture small on top, the basics, then every command by category.
struct ActionsView: View {
    @Environment(HubClient.self) private var hub

    var body: some View {
        ModeScaffold(title: "Actions") {
            TimelineView(.periodic(from: .now, by: 0.25)) { ctx in
                VStack(alignment: .leading, spacing: DS.Space.s2) {
                    LiveVideo()
                        .aspectRatio(16 / 9, contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
                    HStack {
                        Spacer(minLength: 0)
                        CommandResultLine(now: ctx.date)
                        Spacer(minLength: 0)
                    }
                    .frame(height: 26)
                    PinnedCommandBar(stretch: true, showMore: false)
                    if !hub.canAct && hub.isConnected {
                        Text(blockedReason).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    }
                    ScrollView {
                        CommandGrid(now: ctx.date)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.bottom, DS.Space.s3)
                    }
                    .scrollIndicators(.hidden)
                }
            }
        }
    }

    private var blockedReason: String {
        if hub.state.fallen { return "Fell: only Recover works until it's up." }
        if hub.state.estop { return "Killed: clear it first." }
        if hub.state.stop { return "Stopped: only Stand, Lie down and Sit work until you clear it." }
        if !hub.isController { return "Take control to send commands." }
        return "The hub lost the dog."
    }
}

/// Inspect: the camera with pinch zoom (digital, on the phone). Asking about the picture comes later.
struct InspectView: View {
    @State private var zoom: CGFloat = 1
    @State private var base: CGFloat = 1
    @State private var offset: CGSize = .zero
    @State private var baseOffset: CGSize = .zero

    var body: some View {
        ModeScaffold(title: "Inspect") {
            VStack(alignment: .leading, spacing: DS.Space.s3) {
                GeometryReader { geo in
                    LiveVideo(fill: false)
                        .scaleEffect(zoom)
                        .offset(offset)
                        .frame(width: geo.size.width, height: geo.size.height)
                        .clipped()
                        .contentShape(Rectangle())
                        .gesture(
                            MagnifyGesture()
                                .onChanged { v in zoom = min(8, max(1, base * v.magnification)) }
                                .onEnded { _ in base = zoom; clampOffset(geo.size) }
                                .simultaneously(with: DragGesture()
                                    .onChanged { v in
                                        guard zoom > 1 else { return }
                                        offset = CGSize(width: baseOffset.width + v.translation.width,
                                                        height: baseOffset.height + v.translation.height)
                                    }
                                    .onEnded { _ in clampOffset(geo.size); baseOffset = offset })
                        )
                        .onTapGesture(count: 2) {
                            withAnimation(.easeOut(duration: DS.Motion.base)) {
                                zoom = zoom > 1 ? 1 : 2.5; base = zoom
                                offset = .zero; baseOffset = .zero
                            }
                        }
                        .overlay(alignment: .bottomLeading) {
                            ScrimChip(dot: false, text: "\(Double(zoom).formatted(.number.precision(.fractionLength(1))))×")
                                .padding(DS.Space.s2)
                        }
                }
                .aspectRatio(16 / 9, contentMode: .fit)
                .background(Tok.bgScrim)
                .clipShape(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
                Text("Pinch to zoom, double-tap to reset. Zoom is digital on this phone; the dog's camera stays at 720p.")
                    .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                PlaceholderCard(icon: "text.bubble", title: "Ask about what the dog sees",
                                detail: "Not built yet. It will send a frame to Claude and show the answer here.")
            }
        }
    }

    private func clampOffset(_ size: CGSize) {
        let mx = size.width * (zoom - 1) / 2, my = size.height * (zoom - 1) / 2
        offset = CGSize(width: min(mx, max(-mx, offset.width)), height: min(my, max(-my, offset.height)))
        baseOffset = offset
    }
}

/// The live MJPEG picture, or an honest empty state.
struct LiveVideo: View {
    @Environment(HubClient.self) private var hub
    var fill = true

    var body: some View {
        ZStack {
            Tok.bgScrim
            if let img = hub.video {
                Image(uiImage: img).resizable().aspectRatio(contentMode: fill ? .fill : .fit)
            } else {
                Text(hub.videoError ?? (hub.isConnected ? "Waiting for video" : "No video"))
                    .font(TypeScale.caption)
                    .foregroundStyle(Tok.textOnScrim.opacity(0.8))
                    .multilineTextAlignment(.center)
                    .padding(DS.Space.s2)
            }
        }
        .accessibilityLabel("Live camera")
    }
}

/// Not-yet-built feature, said plainly.
struct PlaceholderCard: View {
    let icon: String
    let title: String
    let detail: String

    var body: some View {
        HStack(alignment: .top, spacing: DS.Space.s3) {
            Image(systemName: icon).font(TypeScale.heading).foregroundStyle(Tok.textSecondary)
            VStack(alignment: .leading, spacing: DS.Layout.cardLineGap) {
                Text(title).font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                Text(detail).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(DS.Layout.cardInset)
        .glassCard()
    }
}
