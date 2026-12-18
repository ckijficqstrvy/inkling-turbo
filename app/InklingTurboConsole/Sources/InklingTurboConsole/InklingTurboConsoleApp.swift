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
        }
    }
}

struct CloseOptionsSheet: View {
    @ObservedObject var store: ConsoleStore

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "power.circle.fill")
                    .font(.system(size: 28))
                    .foregroundStyle(.red)
                VStack(alignment: .leading, spacing: 2) {
                    Text("關閉 Inkling Turbo 控制台")
                        .font(.headline)
                    Text("選擇要保留背景 Agent 服務，或是連同引擎與閘道一併停止：")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            VStack(spacing: 8) {
                Button {
                    store.showCloseDialog = false
                    store.hideConsoleToMenuBar()
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("僅關閉控制台（保留背景服務）").font(.callout.bold())
                        Text("隱藏視窗並常駐頂部選單列，引擎與 :\(store.status?.gateway.port ?? 11435) 閘道持續待機。").font(.caption2).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                }
                .buttonStyle(.bordered)

                Button {
                    store.showCloseDialog = false
                    store.shutdownConsole(stopServices: true)
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("停止引擎與閘道並關閉").font(.callout.bold())
                        Text("立刻中止推論引擎、釋放全部 Metal 統一記憶體並停止閘道。").font(.caption2).foregroundStyle(.white.opacity(0.85))
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)

                Button("取消") {
                    store.showCloseDialog = false
                }
                .buttonStyle(.bordered)
                .frame(maxWidth: .infinity, alignment: .trailing)
            }
        }
        .padding(20)
        .frame(width: 440)
    }
}

struct RootContentView: View {
    @ObservedObject var store: ConsoleStore
    @ObservedObject var agentStore: AgentStore
    let delegate: AppDelegate

    var body: some View {
        ZStack(alignment: .bottomTrailing) {
            HStack(spacing: 0) {
                SidebarView(store: store)
                Divider()
                VStack(spacing: 0) {
                    if let err = store.errorBanner {
                        HStack {
                            Image(systemName: "xmark.octagon.fill").foregroundStyle(.red)
                            Text(err).font(.caption)
                            Spacer()
                            Button("關閉") { store.errorBanner = nil }.buttonStyle(.borderless)
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(Color.red.opacity(0.14))
                    }

                    if let warnings = store.status?.warnings, !warnings.isEmpty {
                        ForEach(warnings) { w in
                            HStack(spacing: 8) {
                                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                                Text("\(w.title)：\(w.detail)").font(.caption)
                                Spacer()
                            }
                            .padding(.horizontal, 16)
                            .padding(.vertical, 7)
                            .background(Color.orange.opacity(0.14))
                        }
                    }

                    switch store.selectedTab {
                    case .agent:
                        AgentTestView(store: store, agent: agentStore)
                    case .engine:
                        EngineConfigView(store: store)
                    case .gateway:
                        GatewayView(store: store)
                    case .mcpSkills:
                        McpSkillsView(agent: agentStore)
                    case .safety:
                        SafetyBoundaryView(agent: agentStore)
                    case .observability:
                        ObservabilityView(store: store)
                    case .logs:
                        LogsView(store: store)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            if let toast = store.toastMessage {
                Text(toast)
                    .font(.caption.weight(.medium))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(.ultraThickMaterial)
                    .clipShape(Capsule())
                    .shadow(radius: 4)
                    .padding(16)
            }
        }
        .frame(minWidth: 960, minHeight: 640)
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
        WindowGroup("Inkling Turbo 控制台") {
            RootContentView(store: store, agentStore: agentStore, delegate: appDelegate)
        }
        .defaultSize(width: 1080, height: 720)

        MenuBarExtra {
            let est = store.status?.engine.state ?? "stopped"
            Text("引擎狀態：\(est)")
            Text("閘道：\(store.status?.gateway.running == true ? "運行中" : "已停止") (:\(store.status?.gateway.port ?? 11435))")
            Divider()
            Button("打開主控制台視窗") {
                store.showMainConsoleWindow()
            }
            if est == "stopped" {
                Button("啟動引擎") { store.startEngine(applyDraft: false) }
            } else {
                Button("停止引擎") { store.stopEngine() }
            }
            Divider()
            Button("僅退出控制台（保留背景）") {
                store.shutdownConsole(stopServices: false)
            }
            Button("停止所有服務並退出") {
                store.shutdownConsole(stopServices: true)
            }
        } label: {
            let running = store.status?.engine.state == "running"
            Image(systemName: running ? "bolt.circle.fill" : "bolt.circle")
        }
    }
}
