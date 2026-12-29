// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct SidebarView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore

    private var lang: AppLanguage { store.language }

    private var engineState: String {
        store.status?.engine.state ?? (store.daemonConnected ? "stopped" : "connecting")
    }

    private var stateColor: Color {
        switch engineState {
        case "running": return InklingTheme.liveGreen
        case "starting": return InklingTheme.warmAmber
        case "stopped": return .secondary
        default: return .gray
        }
    }

    private var stateLabel: String {
        switch engineState {
        case "running":
            let phase = store.status?.engine.health?.currentPhase ?? "idle"
            return phase == "idle"
                ? L10n.s("sidebar.state.running", lang: lang)
                : String(format: L10n.s("sidebar.state.runningPhase", lang: lang), phase)
        case "starting": return L10n.s("sidebar.state.starting", lang: lang)
        case "stopped": return L10n.s("sidebar.state.stopped", lang: lang)
        default: return L10n.s("sidebar.state.connecting", lang: lang)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Brand + Live Engine Card (padded below macOS traffic lights)
            brandStatusCard

            // Quick Command Palette Trigger (Cmd+K)
            Button {
                store.showCommandPalette = true
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text(L10n.s("v02.sidebar.quickActions", lang: lang))
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("⌘K")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(Color.primary.opacity(0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(InklingTheme.cardFill(scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
            }
            .buttonStyle(.plain)

            // Primary Engine & Gateway Lifecycle Strip
            lifecycleControls

            // 3-Group Navigation
            ScrollView(.vertical, showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    navGroup(
                        title: L10n.s("v02.sidebar.sec.workspace", lang: lang),
                        tabs: [.agent, .observability]
                    )
                    navGroup(
                        title: L10n.s("v02.sidebar.sec.runtime", lang: lang),
                        tabs: [.engine, .gateway]
                    )
                    navGroup(
                        title: L10n.s("v02.sidebar.sec.system", lang: lang),
                        tabs: [.mcpSkills, .safety, .logs]
                    )
                }
                .padding(.top, 2)
            }

            Spacer(minLength: 4)

            Rectangle()
                .fill(InklingTheme.subtleDivider(scheme))
                .frame(height: 1)

            // Compact Utility Dock (Theme icons + Globe Language Menu + Folder + Restart Daemon + Power)
            bottomUtilityDock
        }
        .padding(.top, 34)
        .padding(.horizontal, 12)
        .padding(.bottom, 12)
        .frame(width: 242)
        .background(InklingTheme.sidebarBackground(scheme))
    }

    // MARK: - Brand & Live Metal Gauge Card

    private var brandStatusCard: some View {
        let activeGib = store.status?.engine.health?.activeMetalGib ?? 0.0
        let totalRam = max(1.0, store.status?.hardware.ramTotalGb ?? 24.0)
        let memRatio = min(max(activeGib / totalRam, 0.0), 1.0)
        let gwOn = store.status?.gateway.running ?? false
        let port = store.status?.gateway.port ?? 11435

        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .fill(InklingTheme.brandGradient)
                        .frame(width: 32, height: 32)
                        .shadow(color: InklingTheme.brandPrimary.opacity(0.35), radius: 6, y: 2)
                    Image(systemName: "bolt.fill")
                        .font(.system(size: 16, weight: .bold))
                        .foregroundStyle(.white)
                }

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 5) {
                        Text("Inkling Turbo")
                            .font(.system(size: 14, weight: .bold, design: .rounded))
                        Text("0.2")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(InklingTheme.brandPrimary.opacity(0.18))
                            .foregroundStyle(InklingTheme.brandPrimary)
                            .clipShape(Capsule())
                    }
                    HStack(spacing: 4) {
                        LivePulseDot(color: stateColor, active: engineState == "running" || engineState == "starting")
                        Text(stateLabel)
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                Spacer(minLength: 0)
            }

            // Compact live Metal RAM progress strip + Gateway status
            VStack(spacing: 5) {
                HStack {
                    Text(L10n.s("v02.sidebar.metalRam", lang: lang))
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(String(format: "%.1f / %.0f GiB", activeGib, totalRam))
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(memRatio > 0.78 ? InklingTheme.warmAmber : .primary)
                }
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.primary.opacity(0.08))
                        Capsule()
                            .fill(memRatio > 0.78 ? AnyShapeStyle(InklingTheme.warmAmber) : AnyShapeStyle(InklingTheme.brandGradient))
                            .frame(width: max(engineState == "running" ? 6 : 0, geo.size.width * memRatio))
                            .animation(.easeOut(duration: 0.3), value: memRatio)
                    }
                }
                .frame(height: 5)
            }

            HStack(spacing: 6) {
                StatusPill(
                    text: gwOn ? ":\(port)" : L10n.s("common.stopped", lang: lang),
                    icon: gwOn ? "dot.radiowaves.left.and.right" : "wifi.slash",
                    color: gwOn ? InklingTheme.liveGreen : .secondary,
                    monospaced: true
                )
                if let st = store.status {
                    StatusPill(
                        text: "\(st.config.maxContext / 1024)K",
                        color: InklingTheme.crispCyan,
                        monospaced: true
                    )
                }
                if (store.status?.engine.health?.visionEnabled ?? store.status?.config.vision) == true {
                    StatusPill(text: "VL", color: InklingTheme.vividPurple, monospaced: true)
                }
                Spacer(minLength: 0)
            }
        }
        .padding(11)
        .background(InklingTheme.cardElevatedFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    // MARK: - Lifecycle Controls

    private var lifecycleControls: some View {
        let gwRunning = store.status?.gateway.running ?? false
        return VStack(spacing: 6) {
            if engineState == "stopped" {
                Button {
                    store.startEngine(applyDraft: true)
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "play.fill")
                            .font(.system(size: 11.5, weight: .bold))
                        Text(L10n.s("sidebar.startEngine", lang: lang))
                            .font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
                    .background(InklingTheme.brandGradient)
                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                    .shadow(color: InklingTheme.brandPrimary.opacity(0.28), radius: 6, y: 2)
                }
                .buttonStyle(.plain)
                .disabled(store.isBusyAction)
            } else {
                HStack(spacing: 6) {
                    Button {
                        store.stopEngine()
                    } label: {
                        Label(L10n.s("sidebar.stop", lang: lang), systemImage: "stop.fill")
                            .font(.system(size: 12, weight: .semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 6.5)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                    .disabled(store.isBusyAction)

                    Button {
                        store.restartEngine(applyDraft: true)
                    } label: {
                        Image(systemName: "arrow.clockwise")
                            .font(.system(size: 12, weight: .semibold))
                            .frame(width: 32, height: 28)
                    }
                    .buttonStyle(.bordered)
                    .disabled(store.isBusyAction)
                    .help(L10n.s("sidebar.restart", lang: lang))
                }
            }

            Button {
                gwRunning ? store.stopGateway() : store.startGateway()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: gwRunning ? "antenna.radiowaves.left.and.right" : "antenna.radiowaves.left.and.right.slash")
                        .font(.system(size: 11))
                        .foregroundStyle(gwRunning ? InklingTheme.liveGreen : .secondary)
                    Text(L10n.s(gwRunning ? "sidebar.closeGateway" : "sidebar.openGateway", lang: lang))
                        .font(.system(size: 11.5, weight: .medium))
                    Spacer()
                    Circle()
                        .fill(gwRunning ? InklingTheme.liveGreen : Color.secondary.opacity(0.35))
                        .frame(width: 6, height: 6)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(InklingTheme.cardFill(scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .buttonStyle(.plain)
        }
    }

    // MARK: - Grouped Navigation

    private func navGroup(title: String, tabs: [ConsoleTab]) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(.secondary.opacity(0.85))
                .tracking(0.6)
                .padding(.horizontal, 8)
                .padding(.bottom, 2)

            ForEach(tabs) { tab in
                let selected = store.selectedTab == tab
                Button {
                    store.selectedTab = tab
                    if tab == .observability {
                        Task { await store.refreshRequests() }
                    } else if tab == .logs {
                        Task { await store.refreshLogs() }
                    }
                } label: {
                    HStack(spacing: 9) {
                        Image(systemName: tab.icon)
                            .font(.system(size: 13, weight: selected ? .semibold : .regular))
                            .frame(width: 18)
                            .foregroundStyle(selected ? InklingTheme.brandPrimary : .secondary)
                        Text(tab.title(lang))
                            .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
                            .lineLimit(1)
                        Spacer(minLength: 4)
                        navBadge(for: tab)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7.5)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        selected
                            ? InklingTheme.brandPrimary.opacity(scheme == .dark ? 0.18 : 0.13)
                            : Color.clear
                    )
                    .foregroundStyle(selected ? Color.primary : Color.primary.opacity(0.82))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .stroke(selected ? InklingTheme.brandPrimary.opacity(0.32) : Color.clear, lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
    }

    @ViewBuilder
    private func navBadge(for tab: ConsoleTab) -> some View {
        if tab == .gateway, let active = store.status?.gateway.activeRequests, active > 0 {
            Text("\(active)")
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 1.5)
                .background(InklingTheme.brandPrimary.opacity(0.22))
                .foregroundStyle(InklingTheme.brandPrimary)
                .clipShape(Capsule())
        } else if tab == .safety, let pend = store.status?.agentSummary?.pendingApprovalsCount, pend > 0 {
            Text("\(pend)")
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 1.5)
                .background(InklingTheme.warmAmber.opacity(0.25))
                .foregroundStyle(InklingTheme.warmAmber)
                .clipShape(Capsule())
        } else if tab == .engine && store.hasUnsavedEngineEdits {
            Circle().fill(InklingTheme.warmAmber).frame(width: 7, height: 7)
        } else if tab == .gateway && store.hasUnsavedGatewayEdits {
            Circle().fill(InklingTheme.warmAmber).frame(width: 7, height: 7)
        } else if tab == .agent, store.status?.agentSummary?.busy == true {
            LivePulseDot(color: InklingTheme.warmAmber, active: true)
        }
    }

    // MARK: - Bottom Utility Dock

    private var bottomUtilityDock: some View {
        HStack(spacing: 6) {
            // Compact Theme Segmented Icons
            HStack(spacing: 2) {
                themeIconButton(.system, icon: "circle.lefthalf.filled")
                themeIconButton(.light, icon: "sun.max.fill")
                themeIconButton(.dark, icon: "moon.fill")
            }
            .padding(2)
            .background(Color.primary.opacity(0.06))
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))

            // Compact Globe Language Menu
            Menu {
                ForEach(AppLanguage.allCases) { option in
                    Button {
                        store.language = option
                    } label: {
                        HStack {
                            Text(option.menuTitle)
                            if store.language == option { Image(systemName: "checkmark") }
                        }
                    }
                }
            } label: {
                Image(systemName: "globe")
                    .font(.system(size: 12))
                    .frame(width: 26, height: 24)
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .help(L10n.s("common.language", lang: lang))

            Spacer(minLength: 2)

            Button {
                store.openFolder("")
            } label: {
                Image(systemName: "folder")
                    .font(.system(size: 12))
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.borderless)
            .help(L10n.s("common.folder", lang: lang))

            Button {
                store.restartDaemon()
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath")
                    .font(.system(size: 12))
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.borderless)
            .disabled(store.isBusyAction)
            .help(L10n.s("sidebar.restartDaemonHelp", lang: lang))

            Button {
                store.showCloseDialog = true
            } label: {
                Image(systemName: "power")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.red.opacity(0.9))
                    .frame(width: 24, height: 24)
            }
            .buttonStyle(.borderless)
            .help(L10n.s("sidebar.closeHelp", lang: lang))
        }
    }

    private func themeIconButton(_ target: AppTheme, icon: String) -> some View {
        let active = store.theme == target
        return Button {
            store.theme = target
        } label: {
            Image(systemName: icon)
                .font(.system(size: 10.5))
                .frame(width: 22, height: 20)
                .background(active ? InklingTheme.cardElevatedFill(scheme) : Color.clear)
                .foregroundStyle(active ? InklingTheme.brandPrimary : .secondary)
                .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
        }
        .buttonStyle(.plain)
        .help(target.title(lang))
    }
}
