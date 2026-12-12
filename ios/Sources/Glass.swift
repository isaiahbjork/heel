import SwiftUI

/// Liquid Glass where the SDK has it (iOS 26+), `.ultraThinMaterial` + hairline before that.
/// Tints only from DesignTokens (status meaning), never decorative.
extension View {
    @ViewBuilder
    func glassPanel<S: InsettableShape>(_ shape: S, tint: Color? = nil, interactive: Bool = false) -> some View {
        if #available(iOS 26.0, *) {
            let base: Glass = tint.map { Glass.regular.tint($0) } ?? .regular
            self.glassEffect(interactive ? base.interactive() : base, in: shape)
        } else {
            self
                .background { shape.fill(.ultraThinMaterial) }
                .background { if let tint { shape.fill(tint) } }
                .overlay { shape.strokeBorder(Tok.borderHairline.opacity(0.6), lineWidth: 1) }
        }
    }

    /// Rounded glass card (radius md, the card radius).
    func glassCard(tint: Color? = nil) -> some View {
        glassPanel(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous), tint: tint)
    }
}

/// Groups glass shapes so they blend and morph together on iOS 26+; a plain container before.
struct GlassGroup<Content: View>: View {
    var spacing: CGFloat = DS.Space.s2
    @ViewBuilder var content: Content

    var body: some View {
        if #available(iOS 26.0, *) {
            GlassEffectContainer(spacing: spacing) { content }
        } else {
            content
        }
    }
}

/// The live video, aspect-filled, blurred and dimmed, behind the whole portrait screen so the glass
/// panels pick up the scene. Nothing is cropped from the real view: the sharp video stays in its box.
struct VideoBackdrop: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        // Overlay, not ZStack: an aspect-filled image must never size the screen.
        Tok.bgCanvas
            .overlay {
                if let img = hub.video {
                    Image(uiImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .blur(radius: 48, opaque: true)
                        // Light: a faint wash, so secondary text keeps its contrast on the canvas.
                        .opacity(scheme == .dark ? 0.55 : 0.2)
                        .accessibilityHidden(true)
                }
            }
            .clipped()
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }
}
