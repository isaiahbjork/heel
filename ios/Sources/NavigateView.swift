import SwiftUI
import UIKit

/// Navigate (DimOS): a top-down map from the dog's LiDAR, the dog, DimOS's planned path and goal.
/// Tap the map to drop a pin and confirm with "Go here"; hold to send a goal at once. Cancel any time.
/// Contract: goal / cancel_goal / dimos / state.dimos in docs/PROTOCOL.md.
struct NavigateView: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    var body: some View {
        ModeScaffold(title: "Navigate") {
            VStack(spacing: DS.Space.s3) {
                DimosLine(showOffline: true, modeSwitch: true)
                NavMapPanel()
            }
        }
    }
}

struct NavMapPanel: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    /// Pixels per metre.
    @State private var scale: CGFloat = 40
    /// Odom point at the centre of the view when not following the dog.
    @State private var centre: SIMD2<Double>?
    @State private var pin: SIMD2<Double>?
    @State private var note: (text: String, at: Date)?

    private var following: Bool { centre == nil }

    var body: some View {
        GeometryReader { geo in
            let size = geo.size
            let c = centre ?? SIMD2(hub.state.pose.x, hub.state.pose.y)
            ZStack {
                Tok.bgScrim
                TimelineView(.periodic(from: .now, by: 0.2)) { _ in
                    Canvas { ctx, sz in draw(&ctx, size: sz, centre: c) }
                }
                MapGestures(
                    onPan: { d in
                        let cur = centre ?? SIMD2(hub.state.pose.x, hub.state.pose.y)
                        // Screen right = odom -y, screen down = odom -x.
                        centre = SIMD2(cur.x + Double(d.height / scale), cur.y + Double(d.width / scale))
                    },
                    onPinch: { f in scale = min(160, max(8, scale * f)) },
                    onTap: { p in
                        guard canGoal(explain: true) else { return }
                        pin = toOdom(p, size: size, centre: c)
                        UISelectionFeedbackGenerator().selectionChanged()
                    },
                    onHold: { p in
                        guard canGoal(explain: true) else { return }
                        let g = toOdom(p, size: size, centre: c)
                        pin = nil
                        hub.sendGoal(x: g.x, y: g.y)
                    })
                overlays(size: size)
            }
            .clipShape(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: DS.Radius.lg, style: .continuous)
                .strokeBorder(Tok.borderHairline.opacity(0.5), lineWidth: 1))
        }
        .environment(\.colorScheme, .dark) // the map is on a scrim in both themes
        .onChange(of: hub.dimosStatus.goal) { _, g in if g != nil { pin = nil } }
    }

    // MARK: overlays

    private func overlays(size: CGSize) -> some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { ctx in
            VStack(spacing: DS.Space.s2) {
                HStack(alignment: .top) {
                    ScrimChip(dot: false, text: hint(now: ctx.date))
                    Spacer(minLength: 0)
                }
                Spacer(minLength: 0)
                if let pin {
                    HStack(spacing: DS.Space.s2) {
                        Text(distanceText(pin)).font(TypeScale.label).foregroundStyle(Tok.textOnScrim)
                        Spacer(minLength: 0)
                        Button("Clear") { self.pin = nil }.buttonStyle(PillButtonStyle(kind: .secondary, height: 36))
                        Button("Go here") {
                            if canGoal(explain: true) { hub.sendGoal(x: pin.x, y: pin.y); self.pin = nil }
                        }
                        .buttonStyle(PillButtonStyle(kind: .primary, height: 36))
                    }
                    .padding(.leading, DS.Space.s4)
                    .padding(.trailing, DS.Space.s1 + 2)
                    .frame(minHeight: 48)
                    .glassPanel(Capsule())
                }
                HStack(alignment: .bottom) {
                    scaleBar
                    Spacer(minLength: 0)
                    Button {
                        withAnimation(.easeOut(duration: DS.Motion.base)) { centre = nil }
                    } label: {
                        Image(systemName: following ? "location.fill" : "location")
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(Tok.textPrimary)
                            .frame(width: 40, height: 40)
                            .glassPanel(Circle(), interactive: true)
                            .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(following ? "Following the dog" : "Follow the dog")
                }
            }
            .padding(DS.Space.s2)
        }
    }

    private var scaleBar: some View {
        // A round length that is 40-100 px long at the current zoom.
        let metres = [0.5, 1, 2, 5, 10, 20].first { CGFloat($0) * scale >= 40 } ?? 20
        return VStack(alignment: .leading, spacing: 2) {
            Text(metres < 1 ? "50 cm" : "\(Int(metres)) m").font(TypeScale.caption).foregroundStyle(Tok.textOnScrim.opacity(0.8))
            Rectangle().fill(Tok.textOnScrim.opacity(0.8)).frame(width: CGFloat(metres) * scale, height: 2)
        }
        .padding(.leading, DS.Space.s2)
        .padding(.bottom, DS.Space.s2)
        .accessibilityHidden(true)
    }

    private func hint(now: Date) -> String {
        if let n = note, now.timeIntervalSince(n.at) < 3 { return n.text }
        if hub.navMap.frames == 0 { return hub.isConnected ? "Waiting for LiDAR" : "Not connected" }
        if !hub.dimosOn { return "Map only: DimOS isn't connected" }
        return "Tap to drop a pin, hold to send"
    }

    private func distanceText(_ p: SIMD2<Double>) -> String {
        let d = hypot(p.x - hub.state.pose.x, p.y - hub.state.pose.y)
        return "Goal \(d.formatted(.number.precision(.fractionLength(1)))) m away"
    }

    /// Goals go through when DimOS is connected and we hold control, or nobody does and we may take it.
    private func canGoal(explain: Bool) -> Bool {
        let why: String?
        if !hub.dimosOn { why = "DimOS isn't connected" }
        else if hub.needsPairing { why = "Pair with the hub to send goals" }
        else if let c = hub.anotherController { why = "\(c) is driving. Take control first" }
        else if hub.state.fallen || hub.state.estop { why = "Clear the kill or fall first" }
        else { why = nil }
        if let why, explain {
            note = (why, Date())
            UINotificationFeedbackGenerator().notificationOccurred(.error)
        }
        return why == nil
    }

    // MARK: geometry (odom +x up, +y left)

    private func toScreen(_ p: SIMD2<Double>, size: CGSize, centre c: SIMD2<Double>) -> CGPoint {
        CGPoint(x: size.width / 2 - CGFloat(p.y - c.y) * scale, y: size.height / 2 - CGFloat(p.x - c.x) * scale)
    }

    private func toOdom(_ s: CGPoint, size: CGSize, centre c: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2(c.x - Double((s.y - size.height / 2) / scale), c.y - Double((s.x - size.width / 2) / scale))
    }

    // MARK: drawing

    private func draw(_ ctx: inout GraphicsContext, size: CGSize, centre c: SIMD2<Double>) {
        let map = hub.navMap
        // Metre grid, faint.
        let gridStep = scale >= 20 ? 1.0 : 5.0
        var grid = Path()
        let halfW = Double(size.width / scale) / 2 + gridStep, halfH = Double(size.height / scale) / 2 + gridStep
        var y = ((c.y - halfW) / gridStep).rounded(.down) * gridStep
        while y <= c.y + halfW {
            let sx = toScreen(SIMD2(c.x, y), size: size, centre: c).x
            grid.move(to: CGPoint(x: sx, y: 0)); grid.addLine(to: CGPoint(x: sx, y: size.height)); y += gridStep
        }
        var x = ((c.x - halfH) / gridStep).rounded(.down) * gridStep
        while x <= c.x + halfH {
            let sy = toScreen(SIMD2(x, c.y), size: size, centre: c).y
            grid.move(to: CGPoint(x: 0, y: sy)); grid.addLine(to: CGPoint(x: size.width, y: sy)); x += gridStep
        }
        ctx.stroke(grid, with: .color(Tok.textOnScrim.opacity(0.06)), lineWidth: 1)

        // LiDAR map image: its top-left is odom (origin.x + span, origin.y + span).
        if let img = map.image {
            let tl = toScreen(SIMD2(map.origin.x + NavMap.span, map.origin.y + NavMap.span), size: size, centre: c)
            let side = CGFloat(NavMap.span) * scale
            ctx.draw(Image(decorative: img, scale: 1).interpolation(scale > 30 ? .none : .low),
                     in: CGRect(x: tl.x, y: tl.y, width: side, height: side))
        }

        // Planned path.
        let path = hub.dimosOn ? hub.dimosStatus.path : []
        if path.count >= 2 {
            var p = Path()
            p.move(to: toScreen(path[0], size: size, centre: c))
            for q in path.dropFirst() { p.addLine(to: toScreen(q, size: size, centre: c)) }
            ctx.stroke(p, with: .color(Tok.thermalMark.opacity(0.35)), style: StrokeStyle(lineWidth: 9, lineCap: .round, lineJoin: .round))
            ctx.stroke(p, with: .color(Tok.thermalMark), style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round))
        }

        // Goal (planner's, else the one just sent) and the unconfirmed pin.
        if hub.dimosOn, let g = hub.shownGoal { drawMark(&ctx, at: toScreen(g, size: size, centre: c), solid: true) }
        if let pin { drawMark(&ctx, at: toScreen(pin, size: size, centre: c), solid: false) }

        // The dog: footprint 0.70 x 0.31 m, nose triangle along its heading.
        let pose = hub.state.pose
        let at = toScreen(SIMD2(pose.x, pose.y), size: size, centre: c)
        var dog = ctx
        dog.translateBy(x: at.x, y: at.y)
        dog.rotate(by: .radians(-pose.yaw - .pi / 2))  // odom yaw 0 = +x = screen up
        let L = max(0.7 * scale, 14), W = max(0.31 * scale, 8)
        let body = Path(roundedRect: CGRect(x: -L / 2, y: -W / 2, width: L, height: W), cornerRadius: W / 3)
        dog.fill(body, with: .color(Tok.textOnScrim))
        var nose = Path()
        nose.move(to: CGPoint(x: L / 2 + 9, y: 0))
        nose.addLine(to: CGPoint(x: L / 2 - 1, y: -W / 2 + 1))
        nose.addLine(to: CGPoint(x: L / 2 - 1, y: W / 2 - 1))
        nose.closeSubpath()
        dog.fill(nose, with: .color(Tok.criticalFg))
    }

    private func drawMark(_ ctx: inout GraphicsContext, at p: CGPoint, solid: Bool) {
        let r: CGFloat = 11
        let ring = Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r))
        if solid {
            ctx.fill(ring, with: .color(Tok.thermalMark.opacity(0.25)))
            ctx.stroke(ring, with: .color(Tok.thermalMark), lineWidth: 2.5)
            let dot = Path(ellipseIn: CGRect(x: p.x - 3.5, y: p.y - 3.5, width: 7, height: 7))
            ctx.fill(dot, with: .color(Tok.thermalMark))
        } else {
            ctx.stroke(ring, with: .color(Tok.textOnScrim), style: StrokeStyle(lineWidth: 2, dash: [4, 3]))
            let dot = Path(ellipseIn: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6))
            ctx.fill(dot, with: .color(Tok.textOnScrim))
        }
    }
}

/// UIKit gestures with locations: one-finger pan, pinch, tap, long-press (0.45 s, like the LiDAR view).
struct MapGestures: UIViewRepresentable {
    var onPan: (CGSize) -> Void
    var onPinch: (CGFloat) -> Void
    var onTap: (CGPoint) -> Void
    var onHold: (CGPoint) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> UIView {
        let v = UIView()
        v.backgroundColor = .clear
        let c = context.coordinator
        let pan = UIPanGestureRecognizer(target: c, action: #selector(Coordinator.pan(_:)))
        pan.maximumNumberOfTouches = 1
        let pinch = UIPinchGestureRecognizer(target: c, action: #selector(Coordinator.pinch(_:)))
        let tap = UITapGestureRecognizer(target: c, action: #selector(Coordinator.tap(_:)))
        let hold = UILongPressGestureRecognizer(target: c, action: #selector(Coordinator.hold(_:)))
        hold.minimumPressDuration = 0.45
        hold.allowableMovement = 12
        tap.require(toFail: hold)
        pan.delegate = c; pinch.delegate = c
        [pan, pinch, tap, hold].forEach(v.addGestureRecognizer)
        v.isAccessibilityElement = true
        v.accessibilityLabel = "Map. Tap to drop a pin, hold to send a goal."
        return v
    }

    func updateUIView(_ v: UIView, context: Context) { context.coordinator.parent = self }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var parent: MapGestures?

        @objc func pan(_ g: UIPanGestureRecognizer) {
            let t = g.translation(in: g.view)
            g.setTranslation(.zero, in: g.view)
            parent?.onPan(CGSize(width: t.x, height: t.y))
        }
        @objc func pinch(_ g: UIPinchGestureRecognizer) {
            parent?.onPinch(g.scale)
            g.scale = 1
        }
        @objc func tap(_ g: UITapGestureRecognizer) { parent?.onTap(g.location(in: g.view)) }
        @objc func hold(_ g: UILongPressGestureRecognizer) {
            if g.state == .began { parent?.onHold(g.location(in: g.view)) }
        }
        func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith o: UIGestureRecognizer) -> Bool {
            (g is UIPinchGestureRecognizer) || (o is UIPinchGestureRecognizer)
        }
    }
}
