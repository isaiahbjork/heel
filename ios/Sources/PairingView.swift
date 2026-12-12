import SwiftUI

/// One-time pairing: the hub prints a 6-digit code on the Mac when it starts with motion allowed.
/// Saved in the Keychain for this hub; asked again only if the hub refuses it.
struct PairingView: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss
    @State private var code = ""
    @FocusState private var focused: Bool

    private var valid: Bool { code.count == 6 && code.allSatisfy(\.isNumber) }

    var body: some View {
        NavigationStack {
            ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.s4) {
                Text("Enter the 6-digit code the hub printed on the Mac when it started. You only do this once per hub.")
                    .font(TypeScale.body)
                    .foregroundStyle(Tok.textSecondary)
                TextField("000000", text: $code)
                    .font(.system(size: 32, weight: .semibold).monospacedDigit())
                    .keyboardType(.numberPad)
                    .textContentType(.oneTimeCode)
                    .multilineTextAlignment(.center)
                    .focused($focused)
                    .padding(.vertical, DS.Space.s3)
                    .background(Tok.bgSunken, in: RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: DS.Radius.md, style: .continuous)
                        .strokeBorder(hub.codeRejected ? Tok.criticalBorder : Tok.borderHairline, lineWidth: 1))
                    .onChange(of: code) { _, v in
                        let digits = String(v.filter(\.isNumber).prefix(6))
                        if digits != v { code = digits }
                        // Sixth digit submits: in landscape the keyboard covers the Pair button.
                        if digits.count == 6 { submit() }
                    }
                    .accessibilityLabel("Pairing code")
                if hub.codeRejected {
                    Text("That code didn't work. Check the code on the Mac and try again. After 5 wrong tries the hub waits a minute.")
                        .font(TypeScale.caption)
                        .foregroundStyle(Tok.criticalFg)
                }
                Button { submit() } label: { Text("Pair").frame(maxWidth: .infinity) }
                    .buttonStyle(PillButtonStyle(kind: .primary))
                    .disabled(!valid)
                    .opacity(valid ? 1 : 0.45)
                Button { dismiss() } label: { Text("Watch only").frame(maxWidth: .infinity) }
                    .buttonStyle(PillButtonStyle(kind: .secondary))
            }
            .padding(DS.Space.s4)
            }
            .scrollDismissesKeyboard(.never)
            .background(Tok.bgCanvas)
            .navigationTitle("Pair with \(hub.address?.label ?? "the hub")")
            .navigationBarTitleDisplayMode(.inline)
        }
        .presentationDetents([.medium, .large])
        .onAppear { focused = true }
        .onChange(of: hub.isPairedPilot) { _, ok in if ok { dismiss() } }
    }

    private func submit() {
        guard valid else { return }
        hub.pair(code: code)
        code = ""
    }
}
