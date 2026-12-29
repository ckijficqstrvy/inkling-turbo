// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct GatewayView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore
    @State private var revealKey = false

    private let effortOptions = ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
    private var lang: AppLanguage { store.language }

    var body: some View {
        ZStack(alignment: .bottom) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    headerCard
                    clientIntegrationGrid

                    if let cfg = cfgBinding {
                        basicSettingsCard(cfg: cfg)
                        advancedSettingsCard(cfg: cfg)
                    }

                    Spacer().frame(height: store.hasUnsavedGatewayEdits ? 74 : 24)
                }
                .padding(.horizontal, 24)
                .padding(.top, 26)
                .frame(maxWidth: 960)
                .frame(maxWidth: .infinity)
            }

            if store.hasUnsavedGatewayEdits {
                floatingApplyBar
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.spring(response: 0.28, dampingFraction: 0.85), value: store.hasUnsavedGatewayEdits)
    }

    private var cfgBinding: Binding<ServerConfig>? {
        guard store.draftConfig != nil else { return nil }
        return Binding(
            get: { store.draftConfig! },
            set: { newVal in
                store.draftConfig = newVal
                store.hasUnsavedGatewayEdits = true
            }
        )
    }

    // MARK: - Hero Status Card

    private var headerCard: some View {
        let gw = store.status?.gateway
        let running = gw?.running ?? false
        let sub = gw.map {
            String(format: L10n.s("gw.subtitle", lang: lang), $0.host, $0.port, $0.activeRequests, $0.totalRequests)
        } ?? "OpenAI · Anthropic · Ollama · Magpie"

        return PageHeaderBar(
            title: L10n.s("gw.title", lang: lang),
            subtitle: sub,
            badge: L10n.s(running ? "common.running" : "common.stopped", lang: lang),
            badgeColor: running ? InklingTheme.liveGreen : .secondary
        ) {
            Button {
                running ? store.stopGateway() : store.startGateway()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: running ? "stop.fill" : "play.fill")
                    Text(L10n.s(running ? "gw.stop" : "gw.start", lang: lang))
                        .font(.system(size: 12.5, weight: .semibold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 14)
                .padding(.vertical, 7.5)
                .background(running ? AnyShapeStyle(Color.red) : AnyShapeStyle(InklingTheme.brandGradient))
                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
            }
            .buttonStyle(.plain)
        }
    }

    // MARK: - One-Click Client Setup Grid (2x2)

    private var clientIntegrationGrid: some View {
        let gw = store.status?.gateway
        let localBase = gw?.localBase ?? "http://127.0.0.1:11435"
        let lanUrl = gw?.lanBases.first ?? localBase
        let apiKeyVal = (gw?.apiKey.isEmpty == false) ? gw!.apiKey : "local"
        let claudeCmd = "export ANTHROPIC_BASE_URL=\(localBase) ANTHROPIC_API_KEY=\(apiKeyVal) ANTHROPIC_MODEL=inkling-2-mini"
        let curlCmd = "curl -s \(localBase)/v1/chat/completions -H 'Content-Type: application/json' -H 'Authorization: Bearer \(apiKeyVal)' -d '{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'"

        return SurfaceCard(
            title: L10n.s("v02.gw.quickConnect", lang: lang),
            subtitle: L10n.s("v02.gw.quickConnectSub", lang: lang),
            icon: "link.badge.plus",
            tint: InklingTheme.brandSecondary
        ) {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                integrationTile(
                    icon: "terminal.fill",
                    tint: InklingTheme.vividPurple,
                    title: L10n.s("gw.clients.anthropic.title", lang: lang),
                    endpoint: localBase,
                    detail: "Claude Code · /v1/messages",
                    primaryCopyTitle: L10n.s("v02.gw.copyEnv", lang: lang),
                    primaryCopyPayload: claudeCmd,
                    primaryCopyLabel: "Claude Code"
                )

                integrationTile(
                    icon: "chevron.left.forwardslash.chevron.right",
                    tint: InklingTheme.brandPrimary,
                    title: L10n.s("gw.clients.openai.title", lang: lang),
                    endpoint: "\(localBase)/v1",
                    detail: "Cursor · Cline · Open WebUI · LAN \(lanUrl)",
                    primaryCopyTitle: L10n.s("common.copy", lang: lang),
                    primaryCopyPayload: "\(localBase)/v1",
                    primaryCopyLabel: "OpenAI URL",
                    secondaryCopyTitle: L10n.s("v02.gw.copyCurl", lang: lang),
                    secondaryCopyPayload: curlCmd
                )

                integrationTile(
                    icon: "cube.fill",
                    tint: InklingTheme.liveGreen,
                    title: L10n.s("gw.clients.ollama.title", lang: lang),
                    endpoint: localBase,
                    detail: "OLLAMA_HOST=\(localBase) · /api/chat",
                    primaryCopyTitle: L10n.s("common.copy", lang: lang),
                    primaryCopyPayload: "export OLLAMA_HOST=\(localBase)",
                    primaryCopyLabel: "OLLAMA_HOST"
                )

                integrationTile(
                    icon: "chart.bar.xaxis",
                    tint: InklingTheme.crispCyan,
                    title: L10n.s("gw.clients.metrics.title", lang: lang),
                    endpoint: "\(localBase)/metrics",
                    detail: L10n.s("gw.clients.metrics.detail", lang: lang),
                    primaryCopyTitle: L10n.s("common.copy", lang: lang),
                    primaryCopyPayload: "\(localBase)/metrics",
                    primaryCopyLabel: "Metrics URL"
                )
            }
        }
    }

    private func integrationTile(
        icon: String,
        tint: Color,
        title: String,
        endpoint: String,
        detail: String,
        primaryCopyTitle: String,
        primaryCopyPayload: String,
        primaryCopyLabel: String,
        secondaryCopyTitle: String? = nil,
        secondaryCopyPayload: String? = nil
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundStyle(tint)
                    .frame(width: 24, height: 24)
                    .background(tint.opacity(0.14))
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .lineLimit(1)
                Spacer(minLength: 0)
            }

            Text(endpoint)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(InklingTheme.brandPrimary)
                .lineLimit(1)
                .textSelection(.enabled)

            Text(detail)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)

            HStack(spacing: 6) {
                Button {
                    store.copyText(primaryCopyPayload, label: primaryCopyLabel)
                } label: {
                    Label(primaryCopyTitle, systemImage: "doc.on.doc")
                        .font(.caption2.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                if let sTitle = secondaryCopyTitle, let sPayload = secondaryCopyPayload {
                    Button {
                        store.copyText(sPayload, label: "curl")
                    } label: {
                        Text(sTitle).font(.caption2.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                Spacer(minLength: 0)
            }
        }
        .padding(12)
        .background(Color.primary.opacity(scheme == .dark ? 0.032 : 0.025))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    // MARK: - Access, Security & Default Reasoning

    private func basicSettingsCard(cfg: Binding<ServerConfig>) -> some View {
        let lanIps = store.status?.gateway.lanIps ?? []
        return SurfaceCard(
            title: L10n.s("gw.basic.group", lang: lang),
            icon: "lock.shield",
            tint: InklingTheme.brandPrimary
        ) {
            VStack(alignment: .leading, spacing: 13) {
                settingRow(label: L10n.s("gw.bind.label", lang: lang), hint: L10n.s("gw.bind.hint", lang: lang)) {
                    Picker("", selection: cfg.bindHost) {
                        Text(L10n.s("gw.bind.local", lang: lang)).tag("127.0.0.1")
                        ForEach(lanIps, id: \.ip) { info in
                            Text(
                                info.isTailscale
                                    ? String(format: L10n.s("gw.bind.vpn", lang: lang), info.ip)
                                    : String(format: L10n.s("gw.bind.nic", lang: lang), info.interface, info.ip)
                            ).tag(info.ip)
                        }
                        Text(L10n.s("gw.bind.all", lang: lang)).tag("0.0.0.0")
                    }
                    .labelsHidden()
                    .frame(maxWidth: 360)
                }

                settingRow(label: L10n.s("gw.key.label", lang: lang), hint: L10n.s("gw.key.hint", lang: lang)) {
                    HStack(spacing: 6) {
                        Group {
                            if revealKey {
                                TextField(L10n.s("gw.key.placeholder", lang: lang), text: cfg.apiKey)
                            } else {
                                SecureField(L10n.s("gw.key.placeholder", lang: lang), text: cfg.apiKey)
                            }
                        }
                        .textFieldStyle(.roundedBorder)

                        Button(L10n.s(revealKey ? "common.hide" : "common.show", lang: lang)) { revealKey.toggle() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        Button(L10n.s("gw.key.generate", lang: lang)) { store.generateApiKey() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        if !cfg.wrappedValue.apiKey.isEmpty {
                            Button(L10n.s("common.copy", lang: lang)) { store.copyText(cfg.wrappedValue.apiKey, label: "API Key") }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                        }
                    }
                }

                if cfg.wrappedValue.bindHost != "127.0.0.1" && cfg.wrappedValue.apiKey.isEmpty {
                    Label(L10n.s("gw.key.warn", lang: lang), systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(InklingTheme.warmAmber)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(InklingTheme.warmAmber.opacity(0.11))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }

                Rectangle().fill(InklingTheme.subtleDivider(scheme)).frame(height: 1)

                settingRow(label: L10n.s("gw.effort.label", lang: lang), hint: L10n.s("gw.effort.hint", lang: lang)) {
                    Picker("", selection: cfg.defaultReasoningEffort) {
                        ForEach(effortOptions, id: \.self) { lv in
                            Text(L10n.s("gw.effort.\(lv)", lang: lang)).tag(lv)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 260)
                }
            }
        }
    }

    // MARK: - Layer 2: Collapsible Advanced Gateway Controls

    private func advancedSettingsCard(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let wakeLabel = c.autoWake ? "Wake \(L10n.s("common.on", lang: lang))" : "Wake \(L10n.s("common.off", lang: lang))"
        let idleLabel = c.idleUnloadMin == 0 ? "Idle \(L10n.s("common.off", lang: lang))" : "Idle \(c.idleUnloadMin)m"
        let limitLabel = (c.perUserMaxConcurrent == 0 && c.perUserRpm == 0)
            ? L10n.s("common.unlimited", lang: lang)
            : "\(c.perUserMaxConcurrent)c/\(c.perUserRpm)rpm"
        let summary = ":\(c.gatewayPort) · \(wakeLabel) · \(idleLabel) · \(limitLabel)"

        return SettingsDisclosureCard(
            title: L10n.s("gw.adv.title", lang: lang),
            icon: "slider.horizontal.3",
            summary: summary
        ) {
            VStack(alignment: .leading, spacing: 12) {
                settingRow(label: L10n.s("gw.port.label", lang: lang), hint: L10n.s("gw.port.hint", lang: lang)) {
                    TextField("", value: cfg.gatewayPort, format: .number.grouping(.never))
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 90)
                }

                settingRow(label: L10n.s("gw.autoWake.label", lang: lang), hint: L10n.s("gw.autoWake.hint", lang: lang)) {
                    Toggle(L10n.s("gw.autoWake.toggle", lang: lang), isOn: cfg.autoWake)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }

                settingRow(label: L10n.s("gw.idle.label", lang: lang), hint: L10n.s("gw.idle.hint", lang: lang)) {
                    Picker("", selection: cfg.idleUnloadMin) {
                        Text(L10n.s("gw.idle.never", lang: lang)).tag(0)
                        Text(String(format: L10n.s("gw.idle.min", lang: lang), 10)).tag(10)
                        Text(String(format: L10n.s("gw.idle.min", lang: lang), 30)).tag(30)
                        Text(String(format: L10n.s("gw.idle.min", lang: lang), 60)).tag(60)
                    }
                    .labelsHidden()
                    .frame(width: 200)
                }

                settingRow(label: L10n.s("gw.forceEffort.label", lang: lang), hint: L10n.s("gw.forceEffort.hint", lang: lang)) {
                    Toggle(L10n.s("gw.forceEffort.toggle", lang: lang), isOn: cfg.forceReasoningEffort)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }

                settingRow(label: L10n.s("gw.userConc.label", lang: lang), hint: L10n.s("gw.rate.hint", lang: lang)) {
                    HStack(spacing: 18) {
                        HStack(spacing: 6) {
                            TextField("0", value: cfg.perUserMaxConcurrent, format: .number.grouping(.never))
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 72)
                            Text(L10n.s("gw.userConc.suffix", lang: lang)).font(.caption).foregroundStyle(.secondary)
                        }
                        HStack(spacing: 6) {
                            Text(L10n.s("gw.userRpm.label", lang: lang)).font(.callout)
                            TextField("0", value: cfg.perUserRpm, format: .number.grouping(.never))
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 72)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Sticky Floating Apply Bar

    private var floatingApplyBar: some View {
        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.circle.fill")
                .foregroundStyle(InklingTheme.warmAmber)
            Text(L10n.s("gw.unsaved", lang: lang))
                .font(.system(size: 12.5, weight: .semibold))
            Spacer()
            Button(L10n.s("v02.discard", lang: lang)) {
                store.discardUnsavedEdits()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button {
                store.applyGatewayConfig()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                    Text(L10n.s("gw.apply", lang: lang))
                        .font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 13)
                .padding(.vertical, 6)
                .background(InklingTheme.brandGradient)
                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(.ultraThickMaterial)
        .overlay(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .stroke(InklingTheme.warmAmber.opacity(0.42), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
        .shadow(color: .black.opacity(0.26), radius: 14, y: 6)
        .frame(maxWidth: 660)
        .padding(.horizontal, 24)
        .padding(.bottom, 16)
    }

    private func settingRow<Content: View>(
        label: String,
        hint: String?,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .center, spacing: 10) {
                Text(label)
                    .font(.system(size: 12.5, weight: .medium))
                    .frame(width: 165, alignment: .leading)
                content()
                Spacer(minLength: 0)
            }
            if let hint, !hint.isEmpty {
                Text(hint)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.leading, 175)
            }
        }
    }
}
