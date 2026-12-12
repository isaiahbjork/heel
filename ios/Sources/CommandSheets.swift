import SwiftUI

/// Value sheet for commands with parameters (speed, body height, gait, tilt).
struct ActionParamSheet: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss
    let item: ActionItem
    @State private var values: [String: Double] = [:]

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s4) {
            HStack(spacing: DS.Space.s2) {
                Image(systemName: item.icon).foregroundStyle(Tok.textSecondary)
                Text(item.label).font(TypeScale.heading).foregroundStyle(Tok.textPrimary)
                if item.isCaution {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Tok.warningFg)
                }
            }
            ForEach(item.params, id: \.key) { p in
                VStack(alignment: .leading, spacing: DS.Space.s2) {
                    if p.kind == "enum" {
                        if p.label != item.label { Text(p.label).font(TypeScale.label).foregroundStyle(Tok.textSecondary) }
                        Picker(p.label, selection: binding(p)) {
                            ForEach(p.options, id: \.value) { o in Text(o.label).tag(o.value) }
                        }
                        .pickerStyle(.segmented)
                    } else if p.kind == "float", let lo = p.min, let hi = p.max {
                        HStack {
                            Text(p.label).font(TypeScale.label).foregroundStyle(Tok.textSecondary)
                            Spacer()
                            Text((values[p.key] ?? 0).formatted(.number.precision(.fractionLength(2))))
                                .font(TypeScale.numeral).foregroundStyle(Tok.textPrimary)
                        }
                        Slider(value: binding(p), in: lo...hi, step: (hi - lo) / 40)
                            .tint(Tok.textPrimary)
                    }
                }
            }
            if let n = item.note, !n.isEmpty {
                Text(n).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            HStack(spacing: DS.Space.s2) {
                Button("Cancel") { dismiss() }.buttonStyle(PillButtonStyle(kind: .secondary))
                Button {
                    var out: [String: Any] = [:]
                    for p in item.params {
                        let v = values[p.key] ?? p.defaultNumber ?? 0
                        out[p.key] = p.kind == "enum" ? Int(v) as Any : (v * 1000).rounded() / 1000
                    }
                    hub.sendAction(item.name, params: out)
                    dismiss()
                } label: { Text("Send").frame(maxWidth: .infinity) }
                    .buttonStyle(PillButtonStyle(kind: .primary))
                    .disabled(!hub.canAct)
                    .opacity(hub.canAct ? 1 : 0.45)
            }
        }
        .padding(DS.Space.s4)
        .padding(.top, DS.Space.s2)
        .presentationDetents([.height(item.params.count > 1 ? 400 : 260)])
        .presentationDragIndicator(.visible)
        .onAppear {
            for p in item.params where values[p.key] == nil { values[p.key] = p.defaultNumber ?? 0 }
        }
    }

    private func binding(_ p: ActionItem.Param) -> Binding<Double> {
        Binding(get: { values[p.key] ?? p.defaultNumber ?? 0 }, set: { values[p.key] = $0 })
    }
}

/// The clear-area check before a danger command goes out with `confirm: true`.
struct DangerConfirmSheet: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss
    let item: ActionItem

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s4) {
            HStack(spacing: DS.Space.s3) {
                Image(systemName: item.icon)
                    .font(TypeScale.title)
                    .foregroundStyle(Tok.criticalFg)
                    .frame(width: DS.Layout.touchTarget, height: DS.Layout.touchTarget)
                    .background(Tok.criticalBg, in: Circle())
                VStack(alignment: .leading, spacing: 2) {
                    Text(item.label).font(TypeScale.title).foregroundStyle(Tok.textPrimary)
                    Text("The dog leaves the ground or tips over on purpose.")
                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                }
            }
            VStack(alignment: .leading, spacing: DS.Space.s2) {
                check("Clear 2 m around the dog: no people, pets or things.")
                check("Flat, dry floor. Nothing overhead.")
                check("Spotter ready, Kill in reach.")
                check("Untested on this Air: it may refuse or fall.")
            }
            if !hub.canAct {
                Text("Take control first. Stop, Kill and a fall block every command.")
                    .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
            }
            Spacer(minLength: 0)
            Button {
                hub.sendAction(item.name, params: item.toggle ? ["on": true] : nil, confirm: true)
                UINotificationFeedbackGenerator().notificationOccurred(.success)
                dismiss()
            } label: {
                Text("Area is clear, do \(item.label.lowercased())").font(TypeScale.heading).frame(maxWidth: .infinity)
            }
            .buttonStyle(PillButtonStyle(kind: .critical, height: 52))
            .disabled(!hub.canAct)
            .opacity(hub.canAct ? 1 : 0.45)
            Button { dismiss() } label: { Text("Cancel").frame(maxWidth: .infinity) }
                .buttonStyle(PillButtonStyle(kind: .secondary))
        }
        .padding(DS.Space.s4)
        .padding(.top, DS.Space.s2)
        .presentationDetents([.height(440)])
        .presentationDragIndicator(.visible)
    }

    private func check(_ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: DS.Space.s2) {
            Image(systemName: "exclamationmark.triangle.fill").font(TypeScale.caption).foregroundStyle(Tok.warningFg)
            Text(text).font(TypeScale.body).foregroundStyle(Tok.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
