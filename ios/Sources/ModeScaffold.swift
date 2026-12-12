import SwiftUI

/// Portrait screen chrome shared by Home and every mode except Drive:
/// blurred live video behind glass, the top bar (back, status cluster, take control unless hidden; `title` is for VoiceOver only),
/// latched safety banners, the content, and Stop / Hold to kill pinned to the bottom.
struct ModeScaffold<Content: View, Trailing: View>: View {
    @Environment(AppUI.self) private var ui
    var title: String?
    var showBack = true
    /// Ask hides it (control lives on Drive; Stop stays in the safety bar).
    var showTakeControl = true
    @ViewBuilder var trailing: Trailing
    @ViewBuilder var content: Content

    init(title: String?, showBack: Bool = true, showTakeControl: Bool = true, @ViewBuilder trailing: () -> Trailing = { EmptyView() },
         @ViewBuilder content: () -> Content) {
        self.title = title
        self.showBack = showBack
        self.showTakeControl = showTakeControl
        self.trailing = trailing()
        self.content = content()
    }

    var body: some View {
        ZStack {
            VideoBackdrop()
            VStack(spacing: DS.Space.s3) {
                HStack(spacing: DS.Space.s2) {
                    if showBack { BackButton(screenTitle: title) }
                    StatusCluster().fixedSize()
                    Spacer(minLength: 0)
                    if showTakeControl { TakeControlPill() }
                    trailing
                }
                LatchBanners()
                content
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .padding(.bottom, DS.Space.s2)
            }
            .padding(.horizontal, DS.Space.s4)
            .padding(.top, DS.Space.s1)
            // Never wider than the screen: an over-wide top row used to push every card off both edges.
            .containerRelativeFrame(.horizontal)
        }
        .bottomBar { SafetyBar().padding(.horizontal, DS.Space.s4).padding(.bottom, DS.Space.s2) }
    }
}

struct BackButton: View {
    @Environment(AppUI.self) private var ui
    var screenTitle: String?

    var body: some View {
        Button { ui.go(.home) } label: {
            Image(systemName: "chevron.left")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(Tok.textPrimary)
                .frame(width: 36, height: 36)
                .glassPanel(Circle(), interactive: true)
                .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(screenTitle.map { "\($0). Back to home" } ?? "Back to home")
    }
}

extension View {
    /// Bottom decisions attached to the safe area: `.safeAreaBar` on iOS 26+ (scroll edge effect), inset before.
    @ViewBuilder func bottomBar<B: View>(@ViewBuilder _ bar: () -> B) -> some View {
        if #available(iOS 26.0, *) {
            safeAreaBar(edge: .bottom) { bar() }
        } else {
            safeAreaInset(edge: .bottom) { bar() }
        }
    }
}
