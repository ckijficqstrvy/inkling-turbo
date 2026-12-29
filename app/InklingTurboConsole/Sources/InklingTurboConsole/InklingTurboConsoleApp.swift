// SPDX-License-Identifier: Apache-2.0
import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var store: ConsoleStore?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if let store, !store.allowTerminate {
            store.showCloseDialog = true
            return .terminateCancel
        }
        return .terminateNow
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if let store, !store.allowTerminate {
            store.showCloseDialog = true
            return false
        }
        return true
    }

    func windowDidChangeOcclusionState(_ notification: Notification) {
        guard let win = notification.object as? NSWindow, let store else { return }
        store.isWindowVisible = win.occlusionState.contains(.visible) && !win.isMiniaturized
    }

    func attachMainWindowDelegate() {
        if let win = NSApp.windows.first(where: { $0.canBecomeKey }) {
            win.delegate = self
            win.titlebarAppearsTransparent = true
            win.isMovableByWindowBackground = true
        }
    }
}

struct CloseOptionsSheet: View {
    @ObservedObject var store: ConsoleStore

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "power.circle.fill")
                    .font(.system(size: 30))
                    .foregroundStyle(.red)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L10n.s("app.close.title", lang: store.language))
                        .font(.headline)
                    Text(L10n.s("app.close.subtitle", lang: store.language))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            VStack(spacing: 10) {
                Button {
                    store.showCloseDialog = false
                    store.hideConsoleToMenuBar()
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(L10n.s("app.close.keepBg", lang: store.language)).font(.callout.bold())
                        Text(String(format: L10n.s("app.close.keepBgDesc", lang: store.language), store.status?.gateway.port ?? 11435))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                }
                .buttonStyle(.bordered)

                Button {
                    store.showCloseDialog = false
                    store.shutdownConsole(stopServices: true)
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(L10n.s("app.close.stopAll", lang: store.language)).font(.callout.bold())
                        Text(L10n.s("app.close.stopAllDesc", lang: store.language))
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.88))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)

                Button(L10n.s("common.cancel", lang: store.language)) {
                    store.showCloseDialog = false
                }
                .buttonStyle(.bordered)
                .frame(maxWidth: .infinity, alignment: .trailing)
            }
        }
        .padding(22)
        .frame(width: 500)
    }
}

struct RootContentView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore
    @ObservedObject var agentStore: AgentStore
    let delegate: AppDelegate

    var body: some View {
        ZStack {
            HStack(spacing: 0) {
                SidebarView(store: store)
                Rectangle()
                    .fill(InklingTheme.subtleDivider(scheme))
                    .frame(width: 1)
                VStack(spacing: 0) {
                    if let err = store.errorBanner {
                        HStack(spacing: 8) {
                            Image(systemName: "xmark.octagon.fill").foregroundStyle(.red)
                            Text(err).font(.caption.weight(.medium))
                            Spacer()
                            Button(L10n.s("common.close", lang: store.language)) { store.errorBanner = nil }
                                .buttonStyle(.borderless)
                                .font(.caption)
                        }
                        .padding(.horizontal, 18)
                        .padding(.vertical, 9)
                        .background(Color.red.opacity(0.14))
                    }

                    if let warnings = store.status?.warnings, !warnings.isEmpty {
                        ForEach(warnings) { w in
                            HStack(spacing: 8) {
                                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                                Text("\(w.title): \(w.detail)").font(.caption)
                                Spacer()
                            }
                            .padding(.horizontal, 18)
                            .padding(.vertical, 7)
                            .background(Color.orange.opacity(0.13))
                        }
                    }

                    Group {
                        switch store.selectedTab {
                        case .agent:
                            AgentTestView(store: store, agent: agentStore)
                        case .engine:
                            EngineConfigView(store: store)
                        case .gateway:
                            GatewayView(store: store)
                        case .mcpSkills:
                            McpSkillsView(agent: agentStore, language: store.language)
                        case .safety:
                            SafetyBoundaryView(agent: agentStore, language: store.language)
                        case .observability:
                            ObservabilityView(store: store)
                        case .logs:
                            LogsView(store: store)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .background(InklingTheme.canvasBackground(scheme))
            }
            .ignoresSafeArea(.container, edges: .top)

            // Floating Toast Pill (bottom-right)
            if let toast = store.toastMessage {
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        HStack(spacing: 7) {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(InklingTheme.brandSecondary)
                            Text(toast)
                                .font(.caption.weight(.semibold))
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 9)
                        .background(.ultraThickMaterial)
                        .overlay(Capsule().stroke(InklingTheme.brandPrimary.opacity(0.32), lineWidth: 1))
                        .clipShape(Capsule())
                        .shadow(color: .black.opacity(0.24), radius: 12, y: 4)
                        .padding(18)
                    }
                }
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            // Raycast-style Cmd+K Command Palette
            if store.showCommandPalette {
                CommandPaletteOverlay(
                    store: store,
                    agent: agentStore,
                    isPresented: $store.showCommandPalette
                )
                .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.16), value: store.toastMessage != nil)
        .animation(.easeOut(duration: 0.14), value: store.showCommandPalette)
        .frame(minWidth: 980, minHeight: 650)
        .preferredColorScheme(store.theme.colorScheme)
        .sheet(isPresented: $store.showCloseDialog) {
            CloseOptionsSheet(store: store)
        }
        .onAppear {
            delegate.store = store
            delegate.attachMainWindowDelegate()
            store.start()
        }
    }
}

@main
struct InklingTurboConsoleApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var store = ConsoleStore()
    @StateObject private var agentStore = AgentStore()

    var body: some Scene {
        WindowGroup(L10n.s("app.windowTitle", lang: store.language)) {
            RootContentView(store: store, agentStore: agentStore, delegate: appDelegate)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1180, height: 760)
        .commands {
            CommandGroup(after: .appSettings) {
                Button(L10n.s("v02.sidebar.quickActions", lang: store.language)) {
                    store.showCommandPalette.toggle()
                }
                .keyboardShortcut("k", modifiers: .command)

                Button(L10n.s("v02.cmd.autopilot.title", lang: store.language)) {
                    store.autoOptimizeForHardware(applyAndRestart: true)
                }
                .keyboardShortcut("o", modifiers: [.command, .shift])

                Button(L10n.s("agent.newChat", lang: store.language)) {
                    agentStore.startNewSession()
                    store.selectedTab = .agent
                }
                .keyboardShortcut("n", modifiers: .command)

                Divider()

                ForEach(Array(ConsoleTab.allCases.enumerated()), id: \.element.id) { idx, tab in
                    Button(tab.title(store.language)) {
                        store.selectedTab = tab
                    }
                    .keyboardShortcut(KeyEquivalent(Character("\(idx + 1)")), modifiers: .command)
                }
            }
        }

        MenuBarExtra {
            let est = store.status?.engine.state ?? "stopped"
            Text("Inkling Turbo v0.2.0")
            Text(String(format: L10n.s("app.menu.engineState", lang: store.language), est))
            Text(String(format: L10n.s("app.menu.gatewayState", lang: store.language), store.status?.gateway.running == true ? L10n.s("common.running", lang: store.language) : L10n.s("common.stopped", lang: store.language), store.status?.gateway.port ?? 11435))
            Divider()
            Button(L10n.s("app.menu.openWindow", lang: store.language)) {
                store.showMainConsoleWindow()
            }
            Button(L10n.s("v02.cmd.autopilot.title", lang: store.language)) {
                store.autoOptimizeForHardware(applyAndRestart: true)
            }
            if est == "stopped" {
                Button(L10n.s("app.menu.startEngine", lang: store.language)) { store.startEngine(applyDraft: false) }
            } else {
                Button(L10n.s("app.menu.stopEngine", lang: store.language)) { store.stopEngine() }
            }
            Divider()
            Button(L10n.s("app.menu.quitKeepBg", lang: store.language)) {
                store.shutdownConsole(stopServices: false)
            }
            Button(L10n.s("app.menu.quitStopAll", lang: store.language)) {
                store.shutdownConsole(stopServices: true)
            }
        } label: {
            let running = store.status?.engine.state == "running"
            Image(systemName: running ? "bolt.circle.fill" : "bolt.circle")
        }

        Settings {
            Form {
                Picker(L10n.s("common.language", lang: store.language), selection: $store.language) {
                    ForEach(AppLanguage.allCases) { option in
                        Text(option.menuTitle).tag(option)
                    }
                }
                Picker(L10n.s("common.theme", lang: store.language), selection: $store.theme) {
                    ForEach(AppTheme.allCases) { t in
                        Text(t.title(store.language)).tag(t)
                    }
                }
                Text(L10n.s("settings.window.note", lang: store.language))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .formStyle(.grouped)
            .navigationTitle(L10n.s("settings.window.title", lang: store.language))
            .frame(width: 440, height: 220)
            .preferredColorScheme(store.theme.colorScheme)
        }
    }
}
