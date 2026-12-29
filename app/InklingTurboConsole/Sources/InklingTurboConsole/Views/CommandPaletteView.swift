// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct PaletteAction: Identifiable {
    let id: String
    let title: String
    let subtitle: String
    let icon: String
    let tint: Color
    let shortcut: String?
    let keywords: String
    let run: () -> Void
}

/// Spotlight / Raycast-style Cmd+K Command Palette for instant navigation and one-click automation.
struct CommandPaletteOverlay: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore
    @ObservedObject var agent: AgentStore
    @Binding var isPresented: Bool

    @State private var query: String = ""
    @State private var selectedIndex: Int = 0
    @FocusState private var searchFocused: Bool

    private var lang: AppLanguage { store.language }

    private var actions: [PaletteAction] {
        let engineRunning = (store.status?.engine.state ?? "stopped") != "stopped"
        let gwRunning = store.status?.gateway.running ?? false
        let localBase = store.status?.gateway.localBase ?? "http://127.0.0.1:11435"
        let apiKeyVal = (store.status?.gateway.apiKey.isEmpty == false) ? store.status!.gateway.apiKey : "local"

        var items: [PaletteAction] = [
            PaletteAction(
                id: "autopilot",
                title: L10n.s("v02.cmd.autopilot.title", lang: lang),
                subtitle: L10n.s("v02.cmd.autopilot.sub", lang: lang),
                icon: "wand.and.stars",
                tint: InklingTheme.brandSecondary,
                shortcut: "⇧⌘O",
                keywords: "auto optimize hardware v0.2 turbo swa int8 draft",
                run: {
                    store.autoOptimizeForHardware(applyAndRestart: true)
                    store.selectedTab = .engine
                }
            ),
            PaletteAction(
                id: "engine-toggle",
                title: engineRunning
                    ? L10n.s("sidebar.stop", lang: lang) + " Engine"
                    : L10n.s("sidebar.startEngine", lang: lang),
                subtitle: L10n.s("v02.cmd.engineToggle.sub", lang: lang),
                icon: engineRunning ? "stop.circle.fill" : "play.circle.fill",
                tint: engineRunning ? .red : InklingTheme.liveGreen,
                shortcut: nil,
                keywords: "start stop engine mlx launch",
                run: {
                    if engineRunning { store.stopEngine() } else { store.startEngine(applyDraft: true) }
                }
            ),
            PaletteAction(
                id: "engine-restart",
                title: L10n.s("sidebar.restart", lang: lang) + " Engine",
                subtitle: L10n.s("v02.cmd.restart.sub", lang: lang),
                icon: "arrow.clockwise.circle.fill",
                tint: InklingTheme.warmAmber,
                shortcut: nil,
                keywords: "restart reload engine config",
                run: { store.restartEngine(applyDraft: true) }
            ),
            PaletteAction(
                id: "gw-toggle",
                title: L10n.s(gwRunning ? "sidebar.closeGateway" : "sidebar.openGateway", lang: lang),
                subtitle: localBase,
                icon: gwRunning ? "antenna.radiowaves.left.and.right.slash" : "antenna.radiowaves.left.and.right",
                tint: gwRunning ? .orange : InklingTheme.brandPrimary,
                shortcut: nil,
                keywords: "gateway api server openai anthropic ollama",
                run: {
                    if gwRunning { store.stopGateway() } else { store.startGateway() }
                }
            ),
            PaletteAction(
                id: "new-chat",
                title: L10n.s("agent.newChat", lang: lang),
                subtitle: L10n.s("v02.cmd.newChat.sub", lang: lang),
                icon: "square.and.pencil",
                tint: InklingTheme.brandPrimary,
                shortcut: "⌘N",
                keywords: "new chat session agent conversation",
                run: {
                    agent.startNewSession()
                    store.selectedTab = .agent
                }
            ),
            PaletteAction(
                id: "copy-claude",
                title: L10n.s("v02.cmd.copyClaude.title", lang: lang),
                subtitle: "ANTHROPIC_BASE_URL=\(localBase)",
                icon: "terminal.fill",
                tint: InklingTheme.vividPurple,
                shortcut: nil,
                keywords: "claude code anthropic env copy export",
                run: {
                    store.copyText(
                        "export ANTHROPIC_BASE_URL=\(localBase) ANTHROPIC_API_KEY=\(apiKeyVal) ANTHROPIC_MODEL=inkling-2-mini",
                        label: "Claude Code"
                    )
                }
            ),
            PaletteAction(
                id: "clear-kv",
                title: L10n.s("obs.prefix.clear", lang: lang),
                subtitle: L10n.s("v02.cmd.clearKv.sub", lang: lang),
                icon: "trash.circle.fill",
                tint: InklingTheme.crispCyan,
                shortcut: nil,
                keywords: "clear prefix kv cache memory",
                run: { store.clearPrefixCache() }
            ),
        ]

        // Navigation shortcuts
        for (idx, tab) in ConsoleTab.allCases.enumerated() {
            items.append(
                PaletteAction(
                    id: "nav-\(tab.rawValue)",
                    title: tab.title(lang),
                    subtitle: L10n.s("v02.cmd.goTo", lang: lang),
                    icon: tab.icon,
                    tint: .secondary,
                    shortcut: "⌘\(idx + 1)",
                    keywords: "\(tab.rawValue) \(tab.title(.en)) \(tab.title(.zhTW))",
                    run: {
                        store.selectedTab = tab
                        if tab == .observability { Task { await store.refreshRequests() } }
                        if tab == .logs { Task { await store.refreshLogs() } }
                    }
                )
            )
        }
        return items
    }

    private var filtered: [PaletteAction] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return actions }
        return actions.filter {
            $0.title.localizedCaseInsensitiveContains(q)
                || $0.subtitle.localizedCaseInsensitiveContains(q)
                || $0.keywords.localizedCaseInsensitiveContains(q)
        }
    }

    var body: some View {
        ZStack {
            Color.black.opacity(scheme == .dark ? 0.56 : 0.28)
                .ignoresSafeArea()
                .onTapGesture { dismiss() }

            VStack(spacing: 0) {
                HStack(spacing: 10) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(InklingTheme.brandPrimary)
                    TextField(L10n.s("v02.cmd.placeholder", lang: lang), text: $query)
                        .textFieldStyle(.plain)
                        .font(.system(size: 15))
                        .focused($searchFocused)
                        .onSubmit { triggerSelected() }
                        .onChange(of: query) { _, _ in selectedIndex = 0 }

                    if !query.isEmpty {
                        Button {
                            query = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }

                    Text("ESC")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(Color.primary.opacity(0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 5))
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 13)

                Divider()

                ScrollView {
                    LazyVStack(spacing: 3) {
                        if filtered.isEmpty {
                            Text(L10n.s("v02.cmd.empty", lang: lang))
                                .font(.callout)
                                .foregroundStyle(.secondary)
                                .padding(.vertical, 28)
                        } else {
                            ForEach(Array(filtered.enumerated()), id: \.element.id) { idx, item in
                                Button {
                                    execute(item)
                                } label: {
                                    HStack(spacing: 11) {
                                        Image(systemName: item.icon)
                                            .font(.system(size: 14, weight: .semibold))
                                            .foregroundStyle(item.tint)
                                            .frame(width: 28, height: 28)
                                            .background(item.tint.opacity(0.14))
                                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                        VStack(alignment: .leading, spacing: 1) {
                                            Text(item.title)
                                                .font(.system(size: 13, weight: .semibold))
                                                .foregroundStyle(.primary)
                                            Text(item.subtitle)
                                                .font(.caption2)
                                                .foregroundStyle(.secondary)
                                                .lineLimit(1)
                                        }
                                        Spacer()
                                        if let sc = item.shortcut {
                                            Text(sc)
                                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                                .foregroundStyle(.secondary)
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 2.5)
                                                .background(Color.primary.opacity(0.07))
                                                .clipShape(RoundedRectangle(cornerRadius: 5))
                                        }
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 7)
                                    .background(idx == selectedIndex ? InklingTheme.brandPrimary.opacity(0.15) : Color.clear)
                                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .onHover { hovering in
                                    if hovering { selectedIndex = idx }
                                }
                            }
                        }
                    }
                    .padding(8)
                }
                .frame(maxHeight: 360)
            }
            .frame(width: 560)
            .background(.ultraThickMaterial)
            .overlay(
                RoundedRectangle(cornerRadius: 15, style: .continuous)
                    .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 15, style: .continuous))
            .shadow(color: .black.opacity(0.35), radius: 28, y: 12)
            .padding(.bottom, 60)
            .onKeyPress(.upArrow) {
                if !filtered.isEmpty {
                    selectedIndex = (selectedIndex - 1 + filtered.count) % filtered.count
                }
                return .handled
            }
            .onKeyPress(.downArrow) {
                if !filtered.isEmpty {
                    selectedIndex = (selectedIndex + 1) % filtered.count
                }
                return .handled
            }
            .onKeyPress(.escape) {
                dismiss()
                return .handled
            }
            .onAppear {
                query = ""
                selectedIndex = 0
                searchFocused = true
            }
        }
    }

    private func triggerSelected() {
        guard selectedIndex < filtered.count else { return }
        execute(filtered[selectedIndex])
    }

    private func execute(_ action: PaletteAction) {
        dismiss()
        action.run()
    }

    private func dismiss() {
        withAnimation(.easeOut(duration: 0.12)) {
            isPresented = false
        }
    }
}
