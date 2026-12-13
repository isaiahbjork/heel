import SwiftUI

/// Orientation per screen: Drive is forced landscape, every other screen is portrait.
/// The app delegate answers the window's question; `lock` changes the answer and asks the scene to rotate.
final class AppDelegate: NSObject, UIApplicationDelegate {
    nonisolated(unsafe) static var mask: UIInterfaceOrientationMask = .portrait

    func application(_ application: UIApplication, supportedInterfaceOrientationsFor window: UIWindow?) -> UIInterfaceOrientationMask {
        Self.mask
    }
}

enum Orientation {
    @MainActor static func lock(_ mask: UIInterfaceOrientationMask) {
        AppDelegate.mask = mask
        guard let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first else { return }
        for w in scene.windows { w.rootViewController?.setNeedsUpdateOfSupportedInterfaceOrientations() }
        scene.requestGeometryUpdate(.iOS(interfaceOrientations: mask)) { _ in }
    }
}

@main
struct Go2App: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var hub = HubClient()
    @State private var discovery = HubDiscovery()
    @State private var ui = AppUI()
    @AppStorage("go2.appearance") private var appearance = "dark"
    @AppStorage("go2.preferMock") private var preferMock = false
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            Root()
                .environment(hub)
                .environment(discovery)
                .environment(ui)
                .preferredColorScheme(scheme)
                .tint(Tok.textPrimary)
                .onAppear {
                    Go2Model.preload()  // the jointed dog for the 3D views, parsed off the main thread
                    discovery.start()
                    autoConnect()
                    if let t = ProcessInfo.processInfo.environment["GO2SELFTEST"] { Task { await SelfTest.run(hub, mode: t) } }
                }
                .onChange(of: discovery.found) { autoConnect() }
                .onChange(of: preferMock) { autoConnect() }
                .onChange(of: phase) { _, p in
                    if p == .background { hub.agent.archive.flush() }  // Ask chats on disk
                    // Background: release both sticks so no move is sent; the hub lease stops the dog.
                    if p == .background, hub.address != nil {
                        hub.setStick(left: true, nil); hub.setStick(left: false, nil)
                        hub.releaseControl()  // leaving Drive / backgrounding gives control up
                    }
                }
        }
    }

    /// GO2APPEAR=light|dark in the launch env overrides the saved setting (tests / screenshots).
    private var scheme: ColorScheme? {
        let v = ProcessInfo.processInfo.environment["GO2APPEAR"] ?? appearance
        return v == "light" ? .light : (v == "dark" ? .dark : nil)
    }

    static func isMock(_ name: String?) -> Bool { name?.localizedCaseInsensitiveContains("mock") ?? false }

    /// The address fills itself in. Order:
    /// 1. GO2HUB=host:port in the launch environment (tests; never saved).
    /// 2. "Prefer mock hub" (testing setting): the first mock hub on the network (never saved).
    /// 3. The last hub used: by its Bonjour name when it is on the network (its IP may have changed),
    ///    else its saved host:port.
    /// 4. Exactly one non-mock hub on the network: connect and remember it.
    /// Several hubs and no saved one: the hub list stays up for a pick.
    private func autoConnect() {
        if let env = ProcessInfo.processInfo.environment["GO2HUB"], let a = HubAddress.parse(env) {
            if hub.address == nil { hub.connect(a, remember: false) }
            return
        }
        let resolved = discovery.found.compactMap(\.address)
        if let cur = hub.address {
            // Same named hub came back on a new address while we can't reach the old one: follow it.
            if case .failed = hub.phase, let name = cur.name,
               let moved = resolved.first(where: { $0.name == name && $0 != cur }) {
                hub.connect(moved, remember: !Self.isMock(name))
            }
            return
        }
        guard !hub.autoConnectPaused else { return }
        if preferMock {
            if let mock = resolved.first(where: { Self.isMock($0.name) }) { hub.connect(mock, remember: false) }
            return
        }
        if let last = HubClient.lastHub() {
            if let name = last.name, let now = resolved.first(where: { $0.name == name }) {
                hub.connect(now)
            } else {
                hub.connect(last)
            }
            return
        }
        let real = resolved.filter { !Self.isMock($0.name) }
        if real.count == 1 { hub.connect(real[0]) }
    }
}

/// Screens. Home holds the mode tiles; each mode is a full screen with a back button.
enum Screen: String, CaseIterable {
    case home, drive, navigate, scan, actions, inspect, space, ask, watch, rider
}

/// UI state shared by every screen: which screen, the expanded status card, the command card, sheets.
@Observable
final class AppUI {
    // GO2SCREEN=<screen> opens there (tests / screenshots).
    var screen: Screen = Screen(rawValue: ProcessInfo.processInfo.environment["GO2SCREEN"] ?? "") ?? .home
    // GO2STATUS=expanded opens the status card (tests / screenshots).
    var statusExpanded = ProcessInfo.processInfo.environment["GO2STATUS"] == "expanded"
    // GO2CARD=more opens the command card (tests / screenshots).
    var commandCard = ProcessInfo.processInfo.environment["GO2CARD"] == "more"
    var showHub = false
    var showPairing = false
    var pairingDismissed = false
    var showLink = false
    var paramItem: ActionItem?
    /// External camera open full screen (from Home). GO2CAM=<id> opens it at launch (tests / screenshots).
    var cameraFull: CameraRef? = ProcessInfo.processInfo.environment["GO2CAM"].map(CameraRef.init)
    var confirmItem: ActionItem?
    /// Short-lived hint ("Hold Back flip for 1 second"), shown on the command result line.
    var hint: (text: String, at: Date)?

    func go(_ s: Screen) {
        statusExpanded = false
        commandCard = false
        withAnimation(.easeInOut(duration: DS.Motion.base)) { screen = s }
    }

    func showHint(_ text: String) { hint = (text, Date()) }
}

struct Root: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui

    var body: some View {
        @Bindable var ui = ui
        Group {
            if hub.address == nil {
                ConnectView()
            } else {
                screen
                    .overlay { StatusExpandedOverlay() }
                    .overlay { if ui.commandCard { CommandCardOverlay() } }
            }
        }
        .onAppear { Orientation.lock(ui.screen == .drive && hub.address != nil ? .landscape : .portrait) }
        .onChange(of: ui.screen) { _, s in Orientation.lock(s == .drive ? .landscape : .portrait) }
        .onChange(of: hub.address) { _, a in
            ui.pairingDismissed = false
            if a == nil { ui.cameraFull = nil; Orientation.lock(.portrait) } else if ui.screen == .drive { Orientation.lock(.landscape) }
        }
        // One-time code: ask when the hub needs one and made us a viewer, or when a stored code was refused.
        .onChange(of: hub.needsPairing) { _, need in if need && (!ui.pairingDismissed || hub.codeRejected) { ui.showPairing = true } }
        .sheet(isPresented: $ui.showHub) { ConnectView(asSheet: true) }
        .sheet(isPresented: $ui.showPairing, onDismiss: { ui.pairingDismissed = true }) { PairingView() }
        .sheet(isPresented: $ui.showLink) { LinkDetails().presentationDetents([.medium, .large]) }
        .sheet(item: $ui.paramItem) { ActionParamSheet(item: $0) }
        .sheet(item: $ui.confirmItem) { DangerConfirmSheet(item: $0) }
        .fullScreenCover(item: $ui.cameraFull) { CameraFullView(id: $0.id) }
        // GO2TOUR=drive:4,home:4,navigate:4 walks the screens through ui.go, the path the tiles and back button take
        // (tests: orientation switches without a finger).
        .task {
            guard let tour = ProcessInfo.processInfo.environment["GO2TOUR"] else { return }
            for step in tour.split(separator: ",") {
                let p = step.split(separator: ":")
                guard let s = Screen(rawValue: String(p[0])) else { continue }
                try? await Task.sleep(for: .seconds(Double(p.count > 1 ? String(p[1]) : "3") ?? 3))
                ui.go(s)
            }
        }
        // GO2SHEET=confirm:<name> | params:<name> opens a sheet once the catalog loads (tests / screenshots).
        .task(id: hub.actions.items.count) {
            guard let v = ProcessInfo.processInfo.environment["GO2SHEET"], !hub.actions.items.isEmpty else { return }
            try? await Task.sleep(for: .seconds(1))
            let parts = v.split(separator: ":").map(String.init)
            guard parts.count == 2, let item = hub.actions.item(parts[1]) else { return }
            if parts[0] == "confirm" { ui.confirmItem = item } else { ui.paramItem = item }
        }
    }

    @ViewBuilder private var screen: some View {
        switch ui.screen {
        case .home: HomeView()
        case .drive: DriveView()
        case .navigate: NavigateView()
        case .scan: ScanHost()
        case .actions: ActionsView()
        case .inspect: InspectView()
        case .space: SpaceView()
        case .ask: AskView()
        case .watch: WatchView()
        case .rider: RiderView()
        }
    }
}
