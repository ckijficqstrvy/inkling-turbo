import SwiftUI

struct GatewayView: View {
    @ObservedObject var store: ConsoleStore
    @State private var revealKey = false

    private let effortOptions = ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerCard

                if let cfg = cfgBinding {
                    networkAndPolicyCard(cfg: cfg)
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
                        Text("開放 Agent / Magpie API 閘道")
                            .font(.title3.bold())
                        Text(running ? "運行中" : "已停止")
                            .font(.caption.bold())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 2)
                            .background(running ? Color.green.opacity(0.18) : Color.secondary.opacity(0.15))
                            .foregroundStyle(running ? .green : .secondary)
                            .clipShape(Capsule())
                    }
                    if let gw {
                        Text("監聽 \(gw.host):\(gw.port) · 進行中請求 \(gw.activeRequests) · 累計 \(gw.totalRequests) 次")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                Button {
                    running ? store.stopGateway() : store.startGateway()
                } label: {
                    Label(running ? "關閉閘道" : "開啟閘道", systemImage: running ? "stop.fill" : "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .tint(running ? .red : .accentColor)
            }
            .padding(6)
        }
    }

    private func networkAndPolicyCard(cfg: Binding<ServerConfig>) -> some View {
        let lanIps = store.status?.gateway.lanIps ?? []
        return GroupBox("網路綁定、對外權限、自動喚醒與思考深度") {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("監聽範圍 (Bind Host)")
                        .frame(width: 165, alignment: .leading)
                    Picker("", selection: cfg.bindHost) {
                        Text("僅本機 (127.0.0.1)").tag("127.0.0.1")
                        ForEach(lanIps, id: \.ip) { info in
                            Text(
                                info.isTailscale
                                    ? "僅 Tailscale (\(info.ip))"
                                    : "單一網卡 \(info.interface) (\(info.ip))"
                            ).tag(info.ip)
                        }
                        Text("開放區網與 Tailscale (0.0.0.0)").tag("0.0.0.0")
                    }
                    .frame(maxWidth: 340)
                }

                HStack {
                    Text("對外閘道埠號 (Port)")
                        .frame(width: 165, alignment: .leading)
                    TextField("", value: cfg.gatewayPort, format: .number)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 90)
                    Text("預設 11435（避開 Ollama 11434 與 LM Studio 1234）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                HStack {
                    Text("API Key 保護（選填）")
                        .frame(width: 165, alignment: .leading)
                    Group {
                        if revealKey {
                            TextField("留空代表不驗證", text: cfg.apiKey)
                        } else {
                            SecureField("留空代表不驗證", text: cfg.apiKey)
                        }
                    }
                    .textFieldStyle(.roundedBorder)

                    Button(revealKey ? "隱藏" : "顯示") { revealKey.toggle() }
                        .buttonStyle(.bordered)
                    Button("隨機產生") { store.generateApiKey() }
                        .buttonStyle(.bordered)
                    if !cfg.wrappedValue.apiKey.isEmpty {
                        Button("複製") { store.copyText(cfg.wrappedValue.apiKey, label: "API Key 已複製") }
                            .buttonStyle(.bordered)
                    }
                }

                if cfg.wrappedValue.bindHost != "127.0.0.1" && cfg.wrappedValue.apiKey.isEmpty {
                    Label("已開啟區網 / Tailscale 對外監聽，建議設定 API Key 保護端點安全。", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }

                Divider()

                HStack(spacing: 24) {
                    Toggle("外部 Agent 呼叫時自動喚醒引擎 (JIT Auto-Wake)", isOn: cfg.autoWake)
                    HStack {
                        Text("閒置自動卸載")
                        Picker("", selection: cfg.idleUnloadMin) {
                            Text("永不卸載（常駐）").tag(0)
                            Text("閒置 10 分鐘").tag(10)
                            Text("閒置 30 分鐘").tag(30)
                            Text("閒置 60 分鐘").tag(60)
                        }
                        .frame(width: 160)
                    }
                }

                HStack(spacing: 20) {
                    HStack {
                        Text("預設思考深度 (Effort)")
                            .frame(width: 165, alignment: .leading)
                        Picker("", selection: cfg.defaultReasoningEffort) {
                            ForEach(effortOptions, id: \.self) { lv in
                                Text(lv == "auto" ? "auto（自動路由）" : lv).tag(lv)
                            }
                        }
                        .frame(width: 155)
                    }
                    Toggle("強制覆蓋外部客戶端指定深度", isOn: cfg.forceReasoningEffort)
                }

                HStack(spacing: 20) {
                    HStack {
                        Text("單一用戶併發上限")
                            .frame(width: 165, alignment: .leading)
                        TextField("0=不限", value: cfg.perUserMaxConcurrent, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 72)
                        Text("條（0=不限）")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    HStack {
                        Text("每分鐘請求上限 (RPM)")
                        TextField("0=不限", value: cfg.perUserRpm, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 72)
                    }
                }

                HStack {
                    Button {
                        store.applyGatewayConfig()
                    } label: {
                        Label("套用閘道設定（免重啟模型）", systemImage: "checkmark.circle.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    if store.hasUnsavedGatewayEdits {
                        Text("有未套用的閘道變更")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }
            }
            .padding(.top, 6)
        }
    }

    private var clientIntegrationCards: some View {
        let gw = store.status?.gateway
        let localBase = gw?.localBase ?? "http://127.0.0.1:11435"
        let lanUrl = gw?.lanBases.first ?? localBase
        let apiKeyVal = (gw?.apiKey.isEmpty == false) ? gw!.apiKey : "local"

        return GroupBox("外部 Agent 與 Magpie 快速串接端點") {
            VStack(alignment: .leading, spacing: 12) {
                endpointRow(
                    title: "Magpie / OpenAI / Cline / Cursor / Open WebUI",
                    url: "\(localBase)/v1",
                    detail: "區網/Tailscale：\(lanUrl)/v1 · Model ID：`inkling-2-mini-turbo`（回報完整 `supported_reasoning_levels`）"
                )
                endpointRow(
                    title: "Claude Code / Anthropic SDK",
                    url: localBase,
                    detail: "export ANTHROPIC_BASE_URL=\(localBase) ANTHROPIC_API_KEY=\(apiKeyVal) ANTHROPIC_MODEL=inkling-2-mini"
                )
                endpointRow(
                    title: "Ollama 相容客戶端",
                    url: localBase,
                    detail: "端點：/api/tags · /api/ps · /api/chat · /api/generate · Model：`inkling-2-mini:latest`"
                )
                endpointRow(
                    title: "Prometheus & 可觀測性端點",
                    url: "\(localBase)/metrics",
                    detail: "另提供 GET /health 與 GET /props（顯示即時 n_ctx 與休眠喚醒狀態）"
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
                store.copyText(url, label: "端點網址")
            } label: {
                Label("複製", systemImage: "doc.on.doc")
            }
            .buttonStyle(.bordered)
        }
        .padding(10)
        .background(Color.primary.opacity(0.03))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}
