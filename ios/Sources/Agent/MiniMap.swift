import simd
import SwiftUI
import UIKit

// A small top-down map for the Ask chat (2D Canvas, not SceneKit): the phone's LiDAR map (NavMap, odom),
// the camera coverage tint (GET /memory/coverage, M frame, placed with the map's T_M_odom), DimOS's path,
// numbered agent viewpoints and the dog. Same screen convention as Navigate: odom +x up, +y left.

/// Everything one draw needs, taken from the hub at once (so ImageRenderer can draw it off-screen too).
struct MiniMapSnap {
    var map: CGImage?
    var mapOrigin = SIMD2<Double>(0, 0)
    var dog = RobotState.Pose()
    var path: [SIMD2<Double>] = []
    var vps: [(n: Int, p: SIMD2<Double>)] = []
    var coverage: CGImage?
    /// Coverage image pixel (0,0), one pixel right, one pixel down, as odom points.
    var covCorner: (o: SIMD2<Double>, u: SIMD2<Double>, v: SIMD2<Double>)?

    @MainActor init(hub: HubClient, viewpoints: [Viewpoint]) {
        let nav = hub.navMap
        map = nav.image
        mapOrigin = nav.origin
        dog = hub.state.pose
        path = hub.dimosOn ? hub.dimosStatus.path : []
        vps = viewpoints.compactMap { v in hub.odom(v.p).map { (v.n, $0) } }
        if let c = hub.agent.coverage, let img = hub.agent.coverageImage() {
            let toOdom: (SIMD2<Double>) -> SIMD2<Double>? = { m in
                if c.inOdomFrame { return m }
                guard let T = hub.mapFromOdom else { return nil }
                return SpaceMath.odomFromM(m, T)
            }
            // Image row 0 = the grid's highest y (Coverage.rgba).
            let top = c.originY + Double(c.h) * c.res
            if let o = toOdom(SIMD2(c.originX, top)),
               let u = toOdom(SIMD2(c.originX + c.res, top)),
               let v = toOdom(SIMD2(c.originX, top - c.res)) {
                coverage = img
                covCorner = (o, u, v)
            }
        }
    }

    /// Odom box to show: dog + viewpoints + path, padded, at least `minSpan` m.
    func bounds(minSpan: Double = 6) -> (centre: SIMD2<Double>, spanX: Double, spanY: Double) {
        var pts = [SIMD2(dog.x, dog.y)] + vps.map(\.p)
        pts += path
        let lo = pts.reduce(pts[0]) { simd_min($0, $1) }, hi = pts.reduce(pts[0]) { simd_max($0, $1) }
        let c = (lo + hi) / 2
        return (c, max(minSpan, hi.x - lo.x + 3), max(minSpan, hi.y - lo.y + 3))
    }
}

struct MiniMapCanvas: View {
    let snap: MiniMapSnap
    /// Numbers on viewpoints, a scale note.
    var labels = true

    var body: some View {
        Canvas { ctx, size in draw(&ctx, size) }
            .background(Tok.bgScrim)
            .environment(\.colorScheme, .dark)
            .accessibilityHidden(true)
    }

    private func draw(_ ctx: inout GraphicsContext, _ size: CGSize) {
        let b = snap.bounds()
        // Screen x = -odom y, screen y = -odom x.
        let scale = min(Double(size.width) / b.spanY, Double(size.height) / b.spanX)
        func S(_ o: SIMD2<Double>) -> CGPoint {
            CGPoint(x: Double(size.width) / 2 - (o.y - b.centre.y) * scale,
                    y: Double(size.height) / 2 - (o.x - b.centre.x) * scale)
        }
        let s = CGFloat(scale)

        // Coverage tint under the map.
        if let img = snap.coverage, let k = snap.covCorner {
            let p0 = S(k.o), pu = S(k.u), pv = S(k.v)
            var c = ctx
            c.concatenate(CGAffineTransform(a: pu.x - p0.x, b: pu.y - p0.y, c: pv.x - p0.x, d: pv.y - p0.y, tx: p0.x, ty: p0.y))
            c.draw(Image(decorative: img, scale: 1).interpolation(.none),
                   in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
        }

        // LiDAR map: its top-left is odom (origin + span, origin + span).
        if let img = snap.map {
            let tl = S(SIMD2(snap.mapOrigin.x + NavMap.span, snap.mapOrigin.y + NavMap.span))
            let side = CGFloat(NavMap.span) * s
            ctx.draw(Image(decorative: img, scale: 1).interpolation(s > 30 ? .none : .low),
                     in: CGRect(x: tl.x, y: tl.y, width: side, height: side))
        }

        // Path, or straight legs dog -> viewpoints in order when there's no planner path.
        let legs: [SIMD2<Double>] = snap.path.count >= 2 ? snap.path : [SIMD2(snap.dog.x, snap.dog.y)] + snap.vps.sorted { $0.n < $1.n }.map(\.p)
        if legs.count >= 2 {
            var p = Path()
            p.move(to: S(legs[0]))
            for q in legs.dropFirst() { p.addLine(to: S(q)) }
            let solid = snap.path.count >= 2
            ctx.stroke(p, with: .color(Tok.thermalMark.opacity(solid ? 0.9 : 0.55)),
                       style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round, dash: solid ? [] : [4, 4]))
        }

        // Viewpoints, numbered.
        let r: CGFloat = labels ? 10 : 5
        for v in snap.vps {
            let c = S(v.p)
            let dot = Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
            ctx.fill(dot, with: .color(Tok.thermalMark))
            if labels {
                ctx.draw(Text("\(v.n)").font(.system(size: 11, weight: .semibold).monospacedDigit()).foregroundColor(Tok.bgScrim), at: c)
            }
        }

        // The dog: body + nose along its heading.
        let at = S(SIMD2(snap.dog.x, snap.dog.y))
        var dog = ctx
        dog.translateBy(x: at.x, y: at.y)
        dog.rotate(by: .radians(-snap.dog.yaw - .pi / 2))
        let L = max(0.7 * s, labels ? 14 : 9), W = max(0.31 * s, labels ? 8 : 5)
        dog.fill(Path(roundedRect: CGRect(x: -L / 2, y: -W / 2, width: L, height: W), cornerRadius: W / 3), with: .color(Tok.textOnScrim))
        var nose = Path()
        nose.move(to: CGPoint(x: L / 2 + (labels ? 7 : 4), y: 0))
        nose.addLine(to: CGPoint(x: L / 2 - 1, y: -W / 2 + 1))
        nose.addLine(to: CGPoint(x: L / 2 - 1, y: W / 2 - 1))
        nose.closeSubpath()
        dog.fill(nose, with: .color(Tok.criticalFg))

        if labels {
            // 1 m scale bar, bottom-right.
            let len = s
            if len > 8 {
                let y = size.height - 10, x1 = size.width - 10, x0 = x1 - len
                var bar = Path(); bar.move(to: CGPoint(x: x0, y: y)); bar.addLine(to: CGPoint(x: x1, y: y))
                ctx.stroke(bar, with: .color(Tok.textOnScrim.opacity(0.7)), lineWidth: 2)
                ctx.draw(Text("1 m").font(.system(size: 10)).foregroundColor(Tok.textOnScrim.opacity(0.7)),
                         at: CGPoint(x: (x0 + x1) / 2, y: y - 8))
            }
        }
    }
}

/// `viewpoints` event in the chat: a small map card with the plan. Tap opens the full Map screen.
struct ViewpointsMapCard: View {
    @Environment(HubClient.self) private var hub
    let viewpoints: [Viewpoint]
    let openMap: () -> Void

    var body: some View {
        let missing = viewpoints.count - viewpoints.filter { hub.odom($0.p) != nil }.count
        Button(action: openMap) {
            VStack(alignment: .leading, spacing: 0) {
                MiniMapCanvas(snap: MiniMapSnap(hub: hub, viewpoints: viewpoints))
                    .frame(height: 190)
                HStack(spacing: DS.Space.s2) {
                    Image(systemName: "mappin.and.ellipse").font(.system(size: 12)).foregroundStyle(Tok.textSecondary)
                    Text(caption(missing)).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1)
                    Spacer(minLength: 0)
                    Text("Map").font(TypeScale.label).foregroundStyle(Tok.textPrimary)
                    Image(systemName: "chevron.right").font(.system(size: 10, weight: .semibold)).foregroundStyle(Tok.textSecondary)
                }
                .padding(.horizontal, DS.Space.s3)
                .frame(minHeight: DS.Layout.touchTarget)
                .background(Tok.bgRaised)
            }
            .clipShape(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous).strokeBorder(Tok.borderHairline, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onAppear { hub.agent.refreshCoverage(every: 15) }
        .accessibilityLabel("Planned \(viewpoints.count) viewpoints. Opens the map")
    }

    private func caption(_ missing: Int) -> String {
        var s = "Planned \(viewpoints.count) viewpoint\(viewpoints.count == 1 ? "" : "s")"
        if missing > 0 { s += " · \(missing) off map (place the dog)" }
        return s
    }
}
