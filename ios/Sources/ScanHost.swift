import SwiftUI

/// Scan mode. Hosts the phone AR scan + localization view built by the go2scan lane
/// (contract "Phone scan, alignment, go-to" in docs/PROTOCOL.md): files in `Sources/Scan/`,
/// root view `ScanModeView(hub:)`, presented full screen from here.
/// It is compiled in only when project.yml sets the `GO2SCAN` compilation condition (go2scan flips it when
/// its files land), so this app builds with or without them.
/// Stop / Hold to kill stay reachable: the scan view is inset above the same bar every other screen has.
struct ScanHost: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    // GO2SCANOPEN=1 opens the scan cover at once (tests / screenshots).
    @State private var open = ProcessInfo.processInfo.environment["GO2SCANOPEN"] != nil

    var body: some View {
        ModeScaffold(title: "Scan") {
            VStack(alignment: .leading, spacing: DS.Space.s3) {
                PlaceholderCard(icon: "viewfinder", title: Self.available ? "Scan the space with the phone" : "Scan isn't ready yet",
                                detail: Self.available
                                    ? "1 Align: point at the tag on the dog's back. 2 Scan: walk the space. 3 Save the map. 4 Go: tap any spot in the 3D map to send the dog."
                                    : "Walk the space with the phone to build a 3D scan, then line the dog's map up with it. Being built now.")
                if Self.available {
                    Button { open = true } label: {
                        Text("Start scan").font(TypeScale.heading).frame(maxWidth: .infinity)
                    }
                    .buttonStyle(PillButtonStyle(kind: .primary, height: 52))
                }
                Button { ui.go(.space) } label: {
                    Label("Open the 3D map", systemImage: "cube.transparent").frame(maxWidth: .infinity)
                }
                .buttonStyle(PillButtonStyle(kind: .secondary, height: 48))
                Spacer(minLength: 0)
            }
        }
        .fullScreenCover(isPresented: $open) {
            scanView
                .bottomBar { SafetyBar().padding(.horizontal, DS.Space.s4).padding(.bottom, DS.Space.s2) }
                .environment(hub)
        }
    }

    #if GO2SCAN
    static let available = true
    @ViewBuilder private var scanView: some View {
        ScanModeView(hub: hub, onOpenMap: { open = false; ui.go(.space) })
    }
    #else
    static let available = false
    @ViewBuilder private var scanView: some View { EmptyView() }
    #endif
}
