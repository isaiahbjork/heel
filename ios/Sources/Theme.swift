import SwiftUI

/// Type scale (SF Pro on iOS). Weights 400/500, 600 only for numerals.
enum TypeScale {
    static let title = Font.system(size: 24, weight: .medium)
    static let heading = Font.system(size: 17, weight: .medium)
    static let body = Font.system(size: 15)
    static let label = Font.system(size: 13, weight: .medium)
    static let caption = Font.system(size: 12)
    static let numeral = Font.system(size: 13, weight: .semibold).monospacedDigit()
}

typealias Tok = DS.ColorToken

enum Tone {
    case neutral, success, warning, critical

    var fg: Color {
        switch self {
        case .neutral: Tok.textSecondary
        case .success: Tok.successFg
        case .warning: Tok.warningFg
        case .critical: Tok.criticalFg
        }
    }
}

/// Status dot + label on a scrim, for use over video.
struct ScrimChip: View {
    var tone: Tone = .neutral
    var dot = true
    let text: String

    var body: some View {
        HStack(spacing: DS.Space.s1 + 2) {
            if dot { Circle().fill(tone == .neutral ? Tok.textOnScrim.opacity(0.7) : tone.fg).frame(width: 8, height: 8) }
            Text(text).font(TypeScale.label).foregroundStyle(Tok.textOnScrim).lineLimit(1).fixedSize()
        }
        .padding(.horizontal, DS.Space.s2 + 2)
        .frame(height: 28)
        .background(Tok.bgScrim.opacity(0.72), in: Capsule())
    }
}

/// Pill button, 44 pt tall (touch rule). Secondary = raised with hairline, critical = filled.
struct PillButtonStyle: ButtonStyle {
    enum Kind { case primary, secondary, critical, criticalQuiet }
    var kind: Kind = .secondary
    var height: CGFloat = DS.Layout.touchTarget

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(TypeScale.label)
            .lineLimit(1)
            .padding(.horizontal, DS.Space.s4)
            .frame(minHeight: height)
            .foregroundStyle(fg)
            .background(bg, in: Capsule())
            .overlay(Capsule().strokeBorder(border, lineWidth: 1))
            .opacity(configuration.isPressed ? 0.7 : 1)
            .contentShape(Capsule())
            .animation(.easeOut(duration: DS.Motion.fast), value: configuration.isPressed)
    }

    private var fg: Color {
        switch kind {
        case .primary: Tok.textOnInverse
        case .secondary: Tok.textPrimary
        case .critical: Tok.bgSurface
        case .criticalQuiet: Tok.criticalFg
        }
    }
    private var bg: Color {
        switch kind {
        case .primary: Tok.bgInverse
        case .secondary: Tok.bgRaised
        case .critical: Tok.criticalFg
        case .criticalQuiet: Tok.criticalBg
        }
    }
    private var border: Color {
        switch kind {
        case .primary, .critical: .clear
        case .secondary: Tok.borderHairline
        case .criticalQuiet: Tok.criticalBorder
        }
    }
}
