import SwiftUI

/// Virtual thumbstick. Reports a point in -1...1 (x right, y up) while held, nil on release.
/// `horizontalOnly` locks the knob to the x axis (strafe stick).
struct Stick: View {
    var diameter: CGFloat = 140
    var horizontalOnly = false
    var enabled = true
    /// true when drawn over video (landscape): scrim colours, same in both themes.
    var onMedia = false
    let title: String
    var onChange: (CGPoint?) -> Void

    @State private var knob = CGSize.zero
    @State private var held = false

    private var radius: CGFloat { diameter / 2 }
    private var baseFill: Color { onMedia ? Tok.bgScrim.opacity(0.45) : Tok.bgSunken }
    private var ring: Color { onMedia ? Tok.textOnScrim.opacity(held ? 0.5 : 0.25) : (held ? Tok.borderStrong : Tok.borderHairline) }
    private var knobFill: Color {
        let base = onMedia ? Tok.textOnScrim : Tok.textSecondary
        return base.opacity(enabled ? (held ? 0.95 : 0.8) : 0.3)
    }
    private var labelColor: Color { onMedia ? Tok.textOnScrim.opacity(0.85) : Tok.textSecondary }
    private var knobSize: CGFloat { diameter * 0.42 }

    var body: some View {
        ZStack {
            Group {
                if horizontalOnly {
                    Capsule().fill(baseFill)
                        .frame(width: diameter, height: knobSize + DS.Space.s3)
                } else {
                    Circle().fill(baseFill)
                }
            }
            .overlay {
                if horizontalOnly {
                    Capsule().strokeBorder(ring, lineWidth: 1.5)
                        .frame(width: diameter, height: knobSize + DS.Space.s3)
                } else {
                    Circle().strokeBorder(ring, lineWidth: 1.5)
                }
            }
            Circle()
                .fill(knobFill)
                .frame(width: knobSize, height: knobSize)
                .offset(knob)
            Text(title)
                .font(TypeScale.caption)
                .foregroundStyle(labelColor)
                .offset(y: horizontalOnly ? knobSize / 2 + DS.Space.s5 : radius + DS.Space.s3)
        }
        .frame(width: diameter, height: diameter)
        .contentShape(Rectangle())
        .gesture(
            DragGesture(minimumDistance: 0, coordinateSpace: .local)
                .onChanged { g in
                    guard enabled else { return }
                    var t = CGSize(width: g.location.x - radius, height: horizontalOnly ? 0 : g.location.y - radius)
                    let len = hypot(t.width, t.height)
                    if len > radius { t.width *= radius / len; t.height *= radius / len }
                    knob = t
                    if !held {
                        held = true
                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    }
                    onChange(CGPoint(x: t.width / radius, y: -t.height / radius))
                }
                .onEnded { _ in release() }
        )
        .onChange(of: enabled) { _, on in if !on { release() } }
        .accessibilityLabel(title)
        .accessibilityHint(horizontalOnly ? "Drag left or right to strafe" : "Drag up to walk forward, sideways to turn")
    }

    private func release() {
        guard held || knob != .zero else { return }
        held = false
        withAnimation(.easeOut(duration: DS.Motion.fast)) { knob = .zero }
        onChange(nil)
    }
}
