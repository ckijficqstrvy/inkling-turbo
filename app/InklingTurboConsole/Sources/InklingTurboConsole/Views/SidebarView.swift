import SwiftUI

struct SidebarView: View {
    @ObservedObject var store: ConsoleStore

    private var engineState: String {
        store.status?.engine.state ?? (store.daemonConnected ? "stopped" : "connecting")
    }

    private var stateColor: Color {
        switch engineState {
        case "running": return .green
        case "starting": return .orange
        case "stopped": return .secondary
        default: return .gray
        }
    }

    private var stateLabel: String {
        switch engineState {
        case "running":
            let phase = store.status?.engine.health?.currentPhase ?? "idle"
            return phase == "idle" ? "運行中" : "運行中 (\(phase))"
        case "starting": return "載入權重中…"
        case "stopped": return "已停止"
        default: return "連線守護程式…"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Header card
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    Image(systemName: "bolt.circle.fill")
                        .font(.system(size: 26))
                        .foregroundStyle(.tint)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Inkling Turbo")
                            .font(.headline)
                        Text("MLX · Metal 4 控制台")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                HStack(spacing: 6) {
                    Circle()
                        .fill(stateColor)
                        .frame(width: 8, height: 8)
                    Text(stateLabel)
                        .font(.caption.weight(.semibold))
                    Spacer()
                    let visionOn = (store.status?.engine.health?.visionEnabled ?? store.status?.config.vision) ?? false
                    if visionOn {
                        Text("視覺")
                            .font(.caption2.monospaced())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.blue.opacity(0.18))
                            .foregroundStyle(.blue)
                            .clipShape(Capsule())
                    }
                    let gwOn = store.status?.gateway.running ?? false
                    Text(gwOn ? "閘道 ON" : "閘道 OFF")
                        .font(.caption2.monospaced())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(gwOn ? Color.green.opacity(0.18) : Color.secondary.opacity(0.15))
                        .foregroundStyle(gwOn ? .green : .secondary)
                        .clipShape(Capsule())
                }

                if let st = store.status {
                    HStack(spacing: 8) {
                        Label(
                            String(format: "%.1fG", st.engine.health?.activeMetalGib ?? 0.0),
                            systemImage: "memorychip"
                        )
                        Spacer()
                        Label("\(st.config.maxContext / 1024)K", systemImage: "text.alignleft")
                        Spacer()
                        Label(":\(String(st.gateway.port))", systemImage: "network")
                            .lineLimit(1)
                    }
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                }
            }
            .padding(10)
            .background(Color.primary.opacity(0.05))
            .clipShape(RoundedRectangle(cornerRadius: 10))

            // Primary Lifecycle Controls
            VStack(spacing: 8) {
                if engineState == "stopped" {
                    Button {
                        store.startEngine(applyDraft: true)
                    } label: {
                        Label("啟動引擎", systemImage: "play.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(store.isBusyAction)
                } else {
                    HStack(spacing: 8) {
                        Button {
                            store.stopEngine()
                        } label: {
                            Label("停止", systemImage: "stop.fill")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .disabled(store.isBusyAction)

                        Button {
                            store.restartEngine(applyDraft: true)
                        } label: {
                            Label("重啟", systemImage: "arrow.clockwise")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .disabled(store.isBusyAction)
                    }
                }

                let gwRunning = store.status?.gateway.running ?? false
                Button {
                    gwRunning ? store.stopGateway() : store.startGateway()
                } label: {
                    Label(
                        gwRunning ? "關閉對外閘道" : "開啟對外閘道",
                        systemImage: gwRunning ? "antenna.radiowaves.left.and.right.slash" : "antenna.radiowaves.left.and.right"
                    )
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)
            }

            Divider()

            // Navigation Tabs
            VStack(spacing: 4) {
                ForEach(ConsoleTab.allCases) { tab in
                    Button {
                        store.selectedTab = tab
                        if tab == .observability {
                            Task { await store.refreshRequests() }
                        } else if tab == .logs {
                            Task { await store.refreshLogs() }
                        }
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: tab.icon)
                                .frame(width: 18)
                            Text(tab.rawValue)
                                .font(.callout)
                            Spacer()
                            if tab == .gateway, let active = store.status?.gateway.activeRequests, active > 0 {
                                Text("\(active)")
                                    .font(.caption2.monospacedDigit())
                                    .padding(.horizontal, 5)
                                    .background(Color.accentColor.opacity(0.25))
                                    .clipShape(Capsule())
                            }
                            if tab == .safety, let pend = store.status?.agentSummary?.pendingApprovalsCount, pend > 0 {
                                Text("\(pend)")
                                    .font(.caption2.monospacedDigit().bold())
                                    .padding(.horizontal, 5)
                                    .background(Color.orange.opacity(0.28))
                                    .foregroundStyle(.orange)
                                    .clipShape(Capsule())
                            }
                            if tab == .agent, store.status?.agentSummary?.busy == true {
                                Circle()
                                    .fill(Color.orange)
                                    .frame(width: 7, height: 7)
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(store.selectedTab == tab ? Color.accentColor.opacity(0.18) : Color.clear)
                        .foregroundStyle(store.selectedTab == tab ? Color.accentColor : Color.primary)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                    .buttonStyle(.plain)
                }
            }

            Spacer()

            Divider()

            // Bottom utilities & safe shutdown
            VStack(spacing: 8) {
                Picker("外觀", selection: $store.theme) {
                    ForEach(AppTheme.allCases) { t in
                        Text(t.rawValue).tag(t)
                    }
                }
                .pickerStyle(.segmented)

                HStack(spacing: 6) {
                    Button {
                        store.openFolder("")
                    } label: {
                        Label("目錄", systemImage: "folder")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        store.restartDaemon()
                    } label: {
                        Label("重啟服務", systemImage: "arrow.triangle.2.circlepath")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(store.isBusyAction)
                    .help("重新啟動背景 Daemon（套用最新程式與規則）")

                    Button {
                        store.showCloseDialog = true
                    } label: {
                        Image(systemName: "power")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .tint(.red)
                    .help("關閉控制台")
                }
            }
        }
        .padding(12)
        .frame(width: 245)
        .background(Color(nsColor: .windowBackgroundColor))
    }
}
