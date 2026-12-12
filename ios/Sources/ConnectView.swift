import SwiftUI

/// Hub picker. Normally never needed: the app connects on its own (see Go2App.autoConnect).
/// Shows up when there are several hubs and none was used before, or after Disconnect.
struct ConnectView: View {
    var asSheet = false
    @Environment(HubClient.self) private var hub
    @Environment(HubDiscovery.self) private var discovery
    @Environment(\.dismiss) private var dismiss
    @State private var manual = ""
    @State private var showManual = false
    @AppStorage("go2.appearance") private var appearance = "dark"
    @AppStorage("go2.preferMock") private var preferMock = false

    var body: some View {
        NavigationStack {
            List {
                if hub.address != nil {
                    Section {
                        LabeledContent("Hub") { Text(verbatim: hub.address?.label ?? "") }
                        LabeledContent("Address") { Text(verbatim: hub.address.map { "\($0.urlHost):\(String($0.port))" } ?? "") }
                        LabeledContent("You") { Text(verbatim: hub.clientName) }
                        LabeledContent("Controller") { Text(verbatim: hub.state.controller ?? "Nobody") }
                        LabeledContent("Mode") { Text(verbatim: hub.state.mode.map(DriveView.modeText) ?? "–") }
                        LabeledContent("Last sent") { Text(verbatim: hub.lastSent ?? "–").font(TypeScale.caption) }
                        if hub.codeRequired {
                            LabeledContent("Pairing") { Text(hub.isPairedPilot ? "Paired" : "Not paired") }
                        }
                        if hub.state.avoid != nil {
                            Toggle("Obstacle avoidance", isOn: Binding(
                                get: { hub.state.avoid ?? false },
                                set: { hub.setAvoid($0) }))
                                .disabled(!(hub.isController && hub.isPairedPilot))
                        }
                        Button("Disconnect", role: .destructive) { hub.userDisconnect() }
                    } header: { Text("Connected") } footer: {
                        if hub.state.avoid != nil && !(hub.isController && hub.isPairedPilot) {
                            Text("Only the paired pilot who is driving can change obstacle avoidance.")
                        }
                    }
                }

                Section {
                    if discovery.found.isEmpty {
                        HStack(spacing: DS.Space.s3) {
                            ProgressView()
                            Text("Looking for a hub on this Wi-Fi").foregroundStyle(Tok.textSecondary)
                        }
                    }
                    ForEach(discovery.found) { f in
                        Button {
                            if let a = f.address { open(a) }
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: DS.Layout.cardLineGap) {
                                    Text(verbatim: f.id).foregroundStyle(Tok.textPrimary)
                                    Text(verbatim: f.address.map { "\($0.urlHost):\(String($0.port))" } ?? "Resolving")
                                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                                }
                                Spacer()
                                if hub.address?.name == f.id {
                                    Text("Connected").font(TypeScale.caption).foregroundStyle(Tok.successFg)
                                }
                            }
                        }
                        .disabled(f.address == nil)
                    }
                    if let e = discovery.error {
                        Text(e).font(TypeScale.caption).foregroundStyle(Tok.warningFg)
                    }
                    if showManual {
                        TextField("Host or host:port", text: $manual)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .keyboardType(.URL)
                            .submitLabel(.go)
                            .onSubmit(openManual)
                        Button("Connect", action: openManual).disabled(HubAddress.parse(manual) == nil)
                    }
                } header: { Text("On this network") } footer: {
                    VStack(alignment: .leading, spacing: DS.Space.s2) {
                        Text("The hub runs on the Mac and holds the dog's one connection. The app never talks to the dog directly.")
                        if !showManual {
                            Button("Enter address") { showManual = true }
                                .font(TypeScale.caption)
                                .foregroundStyle(Tok.textPrimary)
                                .underline()
                        }
                    }
                }

                Section {
                    Picker("Appearance", selection: $appearance) {
                        Text("Dark").tag("dark")
                        Text("Light").tag("light")
                        Text("System").tag("system")
                    }
                    Toggle("Prefer mock hub", isOn: $preferMock)
                } footer: {
                    Text("Prefer mock hub is for testing with mock_hub.py on the Mac. Leave it off to drive the dog.")
                }
            }
            .scrollContentBackground(.hidden)
            .background(Tok.bgCanvas)
            .navigationTitle("Hubs")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if asSheet { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            }
        }
    }

    private func openManual() {
        guard let a = HubAddress.parse(manual) else { return }
        open(a)
    }

    private func open(_ a: HubAddress) {
        hub.autoConnectPaused = false
        hub.connect(a, remember: !Go2App.isMock(a.name))
        if asSheet { dismiss() }
    }
}
