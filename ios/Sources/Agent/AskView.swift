import SwiftUI

/// Ask: type a task ("find the orange ball, it's in the backyard near the fence"), Claude on the Mac reasons over
/// the map + memory and DimOS drives. Status + Cancel and the input stay on screen; only the feed scrolls.
/// Contract: "Memory + agent (contract v1)" in docs/PROTOCOL.md.
struct AskView: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    @State private var text = ProcessInfo.processInfo.environment["GO2ASKTEXT"] ?? ""
    @State private var hit: MemoryHit?
    @State private var viewer: ViewerImage?
    @State private var showChats = false

    var body: some View {
        let a = hub.agent
        // No Take control here (control is on Drive, Stop stays in the safety bar); the chat title +
        // history button sit top right instead.
        ModeScaffold(title: "Ask", showTakeControl: false, trailing: {
            ChatTitleButton { showChats = true }
        }) {
            VStack(spacing: DS.Space.s2) {
                header
                if let hit {
                    PhotoGoCard(title: a.hitsQuery.map { "Memory: \($0)" } ?? "Memory hit",
                                subtitle: hit.score.map { "match \(Int(($0 * 100).rounded()))%" },
                                photo: hit.frame, target: hit.p, photoSize: 96, onClose: { self.hit = nil })
                }
                AgentChatFeed(viewer: $viewer)
                    .frame(maxHeight: .infinity)
                if !a.hits.isEmpty { hitsStrip }
                if let n = a.note, Date().timeIntervalSince(n.at) < 3 {
                    Text(n.text).font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
                }
                AskInput(text: $text, withSearch: true)
            }
        }
        .onChange(of: a.hits) { _, h in if let cur = hit, !h.contains(cur) { hit = nil } }
        .fullScreenCover(item: $viewer) { ImageViewer(item: $0) }
        .sheet(isPresented: $showChats) { ChatHistorySheet() }
    }

    // MARK: header: one line of status (Cancel lives in the input bar)

    private var header: some View {
        let a = hub.agent
        return VStack(alignment: .leading, spacing: DS.Space.s1) {
            HStack(spacing: DS.Space.s2) {
                AgentStatusDot(tone: a.statusTone)
                Text(a.statusText).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1)
                Spacer(minLength: 0)
                if let m = a.memory {
                    Text(memoryLine(m)).font(TypeScale.caption).foregroundStyle(Tok.textSecondary).lineLimit(1)
                }
            }
            if a.workingElsewhere {
                Button { if let c = a.runningChat { a.open(c) } } label: {
                    Text("A task is running in another chat. Open it")
                        .font(TypeScale.caption).foregroundStyle(Tok.textSecondary).underline()
                }
                .buttonStyle(.plain)
            }
            if let b = a.askBlocker(hub), !a.working {
                Text(b).font(TypeScale.caption).foregroundStyle(a.agent?.status == "no_key" ? Tok.warningFg : Tok.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if a.working, hub.dimosDryRun {
                Text("Plan only: the agent plans and shows viewpoints, the dog stays").font(TypeScale.caption).foregroundStyle(Tok.textSecondary)
            }
        }
        .padding(.horizontal, DS.Space.s1)
    }

    private func memoryLine(_ m: MemoryState) -> String {
        var s = "\(m.frames) photos · \(m.places) places"
        if let c = m.coveragePct { s += " · \(Int(c.rounded()))% seen" }
        return s
    }

    private var hitsStrip: some View {
        let a = hub.agent
        return VStack(alignment: .leading, spacing: DS.Space.s1) {
            HStack {
                Text(a.hitsQuery.map { "Seen before: \($0)" } ?? "Seen before").font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1)
                Spacer(minLength: 0)
                Button("Clear") { a.clearHits(); hit = nil }
                    .buttonStyle(PillButtonStyle(kind: .secondary, height: 32))
            }
            ScrollView(.horizontal) {
                HStack(spacing: DS.Space.s2) {
                    ForEach(a.hits) { h in
                        Button { hit = h } label: {
                            FramePhoto(id: h.frame).frame(width: 72, height: 54)
                                .overlay(RoundedRectangle(cornerRadius: DS.Radius.sm, style: .continuous)
                                    .strokeBorder(hit == h ? Tok.textPrimary : .clear, lineWidth: 2))
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Memory photo, \(Dist.text(hub.distance(to: h.p)) ?? "")")
                    }
                }
            }
            .scrollIndicators(.hidden)
        }
    }
}

/// The Map's compact Ask bar: input when idle; status line + Cancel while working (no scrolling, no sheet).
struct AskBar: View {
    @Environment(HubClient.self) private var hub
    @Environment(AppUI.self) private var ui
    @State private var text = ""

    var body: some View {
        let a = hub.agent
        if a.working {
            HStack(spacing: DS.Space.s2) {
                Button { ui.go(.ask) } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: DS.Space.s1 + 2) {
                            AgentStatusDot(tone: .success)
                            Text(a.statusText).font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1)
                        }
                        Text(a.latestLine ?? a.taskText ?? "Working").font(TypeScale.caption)
                            .foregroundStyle(Tok.textSecondary).lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.leading, DS.Space.s4)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityHint("Opens the agent's feed")
                Button { hub.cancelAgent() } label: { Label("Cancel", systemImage: "xmark.circle.fill") }
                    .buttonStyle(PillButtonStyle(kind: .critical, height: DS.Layout.touchTarget))
            }
            .padding(.trailing, DS.Space.s1)
            .frame(minHeight: 52)
            .glassPanel(Capsule())
        } else if a.agent == nil || a.agent?.status == "off" || a.agent?.status == "no_key" {
            Button { ui.go(.ask) } label: {
                HStack(spacing: DS.Space.s2) {
                    AgentStatusDot(tone: a.statusTone)
                    Text("Ask: \(a.statusText)").font(TypeScale.label).foregroundStyle(Tok.textPrimary).lineLimit(1)
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right").font(TypeScale.caption.weight(.semibold)).foregroundStyle(Tok.textSecondary)
                }
                .padding(.horizontal, DS.Space.s4)
                .frame(minHeight: DS.Layout.touchTarget)
                .glassPanel(Capsule(), interactive: true)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
        } else {
            AskInput(text: $text, placeholder: "Ask: go to the front door…")
        }
    }
}
