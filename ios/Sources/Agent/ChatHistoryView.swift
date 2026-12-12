import SwiftUI

/// Ask's top-right control: the shown chat's title (first words of its first message) + the chats icon.
/// Tap = chat history. A new chat shows the icon alone.
struct ChatTitleButton: View {
    @Environment(HubClient.self) private var hub
    var action: () -> Void

    var body: some View {
        let title = hub.agent.chatTitle
        Button(action: action) {
            HStack(spacing: DS.Space.s2) {
                if let title {
                    Text(title)
                        .font(TypeScale.label)
                        .foregroundStyle(Tok.textPrimary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                Image(systemName: "bubble.left.and.text.bubble.right")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(Tok.textPrimary)
            }
            .padding(.horizontal, title == nil ? 0 : DS.Space.s3)
            .frame(minWidth: 36, minHeight: 36)
            .glassPanel(Capsule(), interactive: true)
            .frame(minHeight: DS.Layout.touchTarget)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title.map { "Chat: \($0). Chat history" } ?? "Chat history")
    }
}

/// Past chats, newest first: title + relative time; tap opens, swipe deletes (this phone only).
/// "New chat" sits on top. While a task runs you can browse; sending waits until it's done or cancelled.
struct ChatHistorySheet: View {
    @Environment(HubClient.self) private var hub
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let a = hub.agent
        VStack(spacing: 0) {
            HStack {
                Text("Chats").font(TypeScale.heading).foregroundStyle(Tok.textPrimary)
                if a.chatsLoading { ProgressView().controlSize(.small).padding(.leading, DS.Space.s1) }
                Spacer(minLength: 0)
                Button("Done") { dismiss() }
                    .buttonStyle(PillButtonStyle(kind: .secondary, height: 32))
            }
            .padding(.horizontal, DS.Space.s4)
            .padding(.top, DS.Space.s4)
            .padding(.bottom, DS.Space.s2)

            List {
                Button {
                    a.newChat(); dismiss()
                } label: {
                    HStack(spacing: DS.Space.s3) {
                        Image(systemName: "square.and.pencil").font(.system(size: 15, weight: .medium))
                        Text("New chat").font(TypeScale.body.weight(.medium))
                        Spacer(minLength: 0)
                    }
                    .foregroundStyle(Tok.textPrimary)
                    .frame(minHeight: DS.Layout.touchTarget)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .listRowBackground(Tok.bgRaised)

                if a.chats.isEmpty {
                    Text(a.chatsLoading ? "Loading…" : "No chats yet")
                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                        .listRowBackground(Color.clear)
                } else {
                    Section {
                        ForEach(a.chats) { c in row(c) }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .scrollContentBackground(.hidden)
        }
        .background(Tok.bgSurface)
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
        .onAppear { a.requestChats() }
    }

    @ViewBuilder private func row(_ c: ChatSummary) -> some View {
        let a = hub.agent
        let current = c.chat == a.chatID
        let running = a.working && c.chat == a.runningChat
        Button {
            a.open(c.chat); dismiss()
        } label: {
            HStack(spacing: DS.Space.s3) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(c.title.isEmpty ? "Chat" : c.title)
                        .font(TypeScale.body).foregroundStyle(Tok.textPrimary).lineLimit(1)
                    Text(running ? "Working now" : Self.relative(c.updated))
                        .font(TypeScale.caption).foregroundStyle(running ? Tok.successFg : Tok.textSecondary)
                }
                Spacer(minLength: 0)
                if current {
                    Image(systemName: "checkmark").font(TypeScale.label).foregroundStyle(Tok.textSecondary)
                        .accessibilityLabel("Shown")
                }
            }
            .frame(minHeight: DS.Layout.touchTarget)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .listRowBackground(Tok.bgRaised)
        .swipeActions(edge: .trailing, allowsFullSwipe: true) {
            if !running {
                Button(role: .destructive) { a.deleteChat(c.chat) } label: { Label("Delete", systemImage: "trash") }
                    .tint(Tok.criticalFg)
            }
        }
    }

    private static let fmt: RelativeDateTimeFormatter = {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .short
        return f
    }()

    static func relative(_ d: Date) -> String {
        if d == .distantPast { return "Earlier" }
        if Date().timeIntervalSince(d) < 60 { return "Just now" }
        return fmt.localizedString(for: d, relativeTo: Date())
    }
}
