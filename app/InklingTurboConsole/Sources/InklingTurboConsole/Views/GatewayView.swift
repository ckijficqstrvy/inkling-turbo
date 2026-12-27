// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct GatewayView: View {
    @ObservedObject var store: ConsoleStore
    @State private var revealKey = false

    private let effortOptions = ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
    private var lang: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                headerCard

                if let cfg = cfgBinding {
                    basicSettingsCard(cfg: cfg)
                    advancedSettingsCard(cfg: cfg)
                    applyBar
                }

                clientIntegrationCards
            }
            .padding(20)
        }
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

    // MARK: - Layer 1: Status & Master Toggle

    private var headerCard: some View {
        let gw = store.status?.gateway
        let running = gw?.running ?? false
        return GroupBox {
            HStack(spacing: 16) {
                Image(systemName: running ? "antenna.radiowaves.left.and.right" : "antenna.radiowaves.left.and.right.slash")
                    .font(.system(size: 30))
                    .foregroundStyle(running ? .green : .secondary)

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(L10n.s("gw.title", lang: lang))
                            .font(.title3.bold())
                        Text(L10n.s(running ? "common.running" : "common.stopped", lang: lang))
                            .font(.caption.bold())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 2)
                            .background(running ? Color.green.opacity(0.18) : Color.secondary.opacity(0.15))
                            .foregroundStyle(running ? .green : .secondary)
                            .clipShape(Capsule())
                    }
                    if let gw {
                        Text(String(format: L10n.s("gw.subtitle", lang: lang), gw.host, gw.port, gw.activeRequests, gw.totalRequests))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                Button {
                    running ? store.stopGateway() : store.startGateway()
                } label: {
                    Label(L10n.s(running ? "gw.stop" : "gw.start", lang: lang), systemImage: running ? "stop.fill" : "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .tint(running ? .red : .accentColor)
            }
            .padding(6)
        }
    }

    // MARK: - Layer 1: Basic Access, Security & Default Reasoning

    private func basicSettingsCard(cfg: Binding<ServerConfig>) -> some View {
        let lanIps = store.status?.gateway.lanIps ?? []
        return GroupBox(L10n.s("gw.basic.group", lang: lang)) {
            VStack(alignment: .leading, spacing: 12) {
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
                    HStack {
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
                        Button(L10n.s("gw.key.generate", lang: lang)) { store.generateApiKey() }
                            .buttonStyle(.bordered)
                        if !cfg.wrappedValue.apiKey.isEmpty {
                            Button(L10n.s("common.copy", lang: lang)) { store.copyText(cfg.wrappedValue.apiKey, label: "API Key") }
                                .buttonStyle(.bordered)
                        }
                    }
                }

                if cfg.wrappedValue.bindHost != "127.0.0.1" && cfg.wrappedValue.apiKey.isEmpty {
                    Label(L10n.s("gw.key.warn", lang: lang), systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.orange.opacity(0.10))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }

                Divider()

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
            .padding(.top, 6)
        }
    }

    // MARK: - Layer 2: Collapsible Advanced Gateway Controls (Default Collapsed + Live Summary Badge)

    private func advancedSettingsCard(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let wakeLabel = c.autoWake ? "Wake \(L10n.s("common.on", lang: lang))" : "Wake \(L10n.s("common.off", lang: lang))"
        let idleLabel = c.idleUnloadMin == 0 ? "Idle \(L10n.s("common.off", lang: lang))" : "Idle \(c.idleUnloadMin)m"
        let limitLabel = (c.perUserMaxConcurrent == 0 && c.perUserRpm == 0)
            ? L10n.s("common.unlimited", lang: lang)
            : "\(c.perUserMaxConcurrent)c/\(c.perUserRpm)rpm"
        let summary = ":\(c.gatewayPort) · \(wakeLabel) · \(idleLabel) · \(limitLabel)"

        let gw = store.status?.gateway
        let localBase = gw?.localBase ?? "http://127.0.0.1:11435"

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
                }

                settingRow(label: L10n.s("gw.userConc.label", lang: lang), hint: L10n.s("gw.rate.hint", lang: lang)) {
                    HStack(spacing: 18) {
                        HStack(spacing: 6) {
                            TextField("0", value: cfg.perUserMaxConcurrent, format: .number.grouping(.never))
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 72)
                            Text(L10n.s("gw.userConc.suffix", lang: lang))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        HStack(spacing: 6) {
                            Text(L10n.s("gw.userRpm.label", lang: lang))
                                .font(.callout)
                            TextField("0", value: cfg.perUserRpm, format: .number.grouping(.never))
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 72)
                        }
                    }
                }

                Divider()

                VStack(alignment: .leading, spacing: 6) {
                    Text(L10n.s("gw.adv.metricsLabel", lang: lang))
                        .font(.callout.weight(.medium))
                    endpointRow(
                        title: L10n.s("gw.clients.metrics.title", lang: lang),
                        url: "\(localBase)/metrics",
                        detail: L10n.s("gw.clients.metrics.detail", lang: lang)
                    )
                }
            }
        }
    }

    private var applyBar: some View {
        HStack(spacing: 12) {
            Button {
                store.applyGatewayConfig()
            } label: {
                Label(L10n.s("gw.apply", lang: lang), systemImage: "checkmark.circle.fill")
            }
            .buttonStyle(.borderedProminent)
            if store.hasUnsavedGatewayEdits {
                Text(L10n.s("gw.unsaved", lang: lang))
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
            Spacer()
        }
    }

    // MARK: - Layer 1: Quick Client Integration Cards

    private var clientIntegrationCards: some View {
        let gw = store.status?.gateway
        let localBase = gw?.localBase ?? "http://127.0.0.1:11435"
        let lanUrl = gw?.lanBases.first ?? localBase
        let apiKeyVal = (gw?.apiKey.isEmpty == false) ? gw!.apiKey : "local"

        return GroupBox(L10n.s("gw.clients.group", lang: lang)) {
            VStack(alignment: .leading, spacing: 10) {
                endpointRow(
                    title: L10n.s("gw.clients.openai.title", lang: lang),
                    url: "\(localBase)/v1",
                    detail: String(format: L10n.s("gw.clients.openai.detail", lang: lang), lanUrl)
                )
                endpointRow(
                    title: L10n.s("gw.clients.anthropic.title", lang: lang),
                    url: localBase,
                    detail: "export ANTHROPIC_BASE_URL=\(localBase) ANTHROPIC_API_KEY=\(apiKeyVal) ANTHROPIC_MODEL=inkling-2-mini"
                )
                endpointRow(
                    title: L10n.s("gw.clients.ollama.title", lang: lang),
                    url: localBase,
                    detail: L10n.s("gw.clients.ollama.detail", lang: lang)
                )
            }
            .padding(.top, 4)
        }
    }

    private func endpointRow(title: String, url: String, detail: String) -> some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.callout.weight(.semibold))
                Text(url).font(.caption.monospaced()).foregroundStyle(.tint)
                Text(detail).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer()
            Button {
                store.copyText(url, label: L10n.s("common.endpointUrl", lang: lang))
            } label: {
                Label(L10n.s("common.copy", lang: lang), systemImage: "doc.on.doc")
            }
            .buttonStyle(.bordered)
        }
        .padding(10)
        .background(Color.primary.opacity(0.03))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func settingRow<Content: View>(
        label: String,
        hint: String?,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .center, spacing: 10) {
                Text(label)
                    .font(.callout)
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
