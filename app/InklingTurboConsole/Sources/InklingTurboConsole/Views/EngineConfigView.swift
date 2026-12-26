import SwiftUI

struct EngineConfigView: View {
    @ObservedObject var store: ConsoleStore
    @State private var showAdvanced = false

    private let contextPresets = [8192, 16384, 32768, 65536, 131072, 262144]
    private let chunkPresets = [512, 1024, 2048, 4096]
    private let blockPresets = [4, 6, 8]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerSection

                if let binding = cfgBinding {
                    servingModeMasterSwitch(cfg: binding)
                    presetBar(cfg: binding)
                    mountSection(cfg: binding)
                    quantAndDraftSection(cfg: binding)
                    advancedSection(cfg: binding)
                    actionBar
                } else {
                    ProgressView("讀取伺服器組態中…")
                        .frame(maxWidth: .infinity, minHeight: 200)
                }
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
                store.hasUnsavedEngineEdits = true
            }
        )
    }

    private var headerSection: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text("引擎與掛載參數調校")
                    .font(.title2.bold())
                if let hw = store.status?.hardware {
                    Text("\(hw.gpuName) · 統一記憶體 \(String(format: "%.0f", hw.ramTotalGb)) GB · 可用磁碟 \(String(format: "%.1f", hw.diskFreeGb)) GB")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            if store.hasUnsavedEngineEdits {
                Label("參數已修改（未套用）", systemImage: "exclamationmark.circle.fill")
                    .font(.caption.weight(.medium))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.orange.opacity(0.16))
                    .foregroundStyle(.orange)
                    .clipShape(Capsule())
            }
        }
    }

    private func servingModeMasterSwitch(cfg: Binding<ServerConfig>) -> some View {
        let isMulti = cfg.wrappedValue.servingMode == "multi_user"
        let ramGb = store.status?.hardware.ramTotalGb ?? 24.0
        let autoBatchHint = ramGb <= 32 ? "Auto (4 併發 · 24G 安全)" : (ramGb <= 104 ? "Auto (16 併發)" : (ramGb <= 160 ? "Auto (16 併發)" : "Auto (24 併發 · 15×256K)"))
        return GroupBox("主模式開關（單人極速 vs 多人高併發共用）") {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    modeCard(
                        icon: "bolt.fill",
                        title: "單人極速使用（Solo Turbo）",
                        subtitle: "獨佔 GPU · Draft v4 (4-bit QAT) + 64K 混合雙語短表 + VPT=8 2-bit 核 · 最高單流速度",
                        isSelected: !isMulti,
                        tint: .blue
                    ) {
                        var c = cfg.wrappedValue
                        c.servingMode = "solo_turbo"
                        cfg.wrappedValue = c
                    }

                    modeCard(
                        icon: "person.3.fill",
                        title: "多人共用（Multi-User 高併發）",
                        subtitle: "連續批次 + 64-tok Paged k8v4 + 0-Copy Radix 前綴共享 + Single-Flight 去重 + 抗隊頭阻塞",
                        isSelected: isMulti,
                        tint: .green
                    ) {
                        var c = cfg.wrappedValue
                        c.servingMode = "multi_user"
                        c.globalKv = "k8v4"
                        c.prefixCache = true
                        cfg.wrappedValue = c
                    }
                }

                if isMulti {
                    Divider()
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("同時批次上限 (Slots)")
                                .frame(width: 150, alignment: .leading)
                            Picker("", selection: cfg.maxBatchSize) {
                                Text(autoBatchHint).tag(0)
                                Text("4 (M5/Max)").tag(4)
                                Text("6 (Ultra)").tag(6)
                                Text("8").tag(8)
                                Text("16").tag(16)
                            }
                            .pickerStyle(.segmented)
                            .frame(maxWidth: 460)
                        }

                        HStack {
                            Text("多人聚合視窗 (Coalesce)")
                                .frame(width: 150, alignment: .leading)
                            Picker("", selection: cfg.coalesceWindowMs) {
                                Text("即時 0ms").tag(0)
                                Text("40ms (推薦)").tag(40)
                                Text("200ms").tag(200)
                                Text("1 秒").tag(1000)
                                Text("3 秒").tag(3000)
                            }
                            .pickerStyle(.segmented)
                            .frame(maxWidth: 420)
                        }

                        HStack(spacing: 24) {
                            HStack {
                                Text("SWA 滑窗 KV 格式")
                                    .frame(width: 150, alignment: .leading)
                                Picker("", selection: cfg.swaKvDtype) {
                                    Text("BF16 (原精準)").tag("bf16")
                                    Text("INT8 (省 50% 顯存)").tag("int8")
                                }
                                .pickerStyle(.segmented)
                                .frame(width: 260)
                            }

                            Toggle("啟用 SSD L2 前綴冷快取（\(String(format: "%.0f", cfg.wrappedValue.diskKvMaxGib)) GiB）", isOn: cfg.diskKvCache)
                        }

                        Text("多人模式會自動依本機記憶體（\(String(format: "%.0f", ramGb)) GB）配置安全 Paged KV 池、Single-Flight 前綴去重、公平排隊與客戶端斷線秒停。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(.top, 4)
        }
    }

    private func modeCard(
        icon: String,
        title: String,
        subtitle: String,
        isSelected: Bool,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: icon)
                    .font(.title2)
                    .foregroundStyle(isSelected ? tint : .secondary)
                    .frame(width: 28)
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.callout.bold())
                    Text(subtitle).font(.caption2).foregroundStyle(.secondary).lineLimit(3)
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background(isSelected ? tint.opacity(0.14) : Color.primary.opacity(0.04))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(isSelected ? tint : Color.secondary.opacity(0.25), lineWidth: isSelected ? 1.8 : 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 10))
        }
        .buttonStyle(.plain)
    }

    private func presetBar(cfg: Binding<ServerConfig>) -> some View {
        GroupBox("一鍵推薦預設（Route 3A mix18 · Metal 4）") {
            HStack(spacing: 10) {
                presetButton(
                    title: "Route 3A 平衡高準（推薦）",
                    subtitle: "256K · k8v4+Quest 4K · Draft v4 64K · k6_core5 (10/10)",
                    isSelected: cfg.wrappedValue.servingMode == "solo_turbo" && cfg.wrappedValue.draft == "dflash2" && cfg.wrappedValue.moeTopK == 6 && cfg.wrappedValue.moeCoreK == 5
                ) {
                    var c = cfg.wrappedValue
                    c.servingMode = "solo_turbo"
                    c.maxContext = 262144
                    c.draft = "dflash2"
                    c.draftShortlistSize = 65536
                    c.denseBits = 4
                    c.headBits = 4
                    c.blockSize = 8
                    c.draftBits = 4
                    c.draftHeadBits = 0
                    c.chunkSize = 2048
                    c.adaptiveDraft = true
                    c.minTauThreshold = 2.3
                    c.adaptiveVerify = "roofline"
                    c.globalKv = "k8v4"
                    c.globalKvSparseBudget = 4096
                    c.moeTopK = 6
                    c.moeCoreK = 5
                    c.fuse = true
                    cfg.wrappedValue = c
                }

                presetButton(
                    title: "Route 3A 極速最高分",
                    subtitle: "256K · Draft v4 64K · k6_core4 (28/30 · 單人 60 t/s)",
                    isSelected: cfg.wrappedValue.servingMode == "solo_turbo" && cfg.wrappedValue.draft == "dflash2" && cfg.wrappedValue.moeTopK == 6 && cfg.wrappedValue.moeCoreK == 4
                ) {
                    var c = cfg.wrappedValue
                    c.servingMode = "solo_turbo"
                    c.maxContext = 262144
                    c.draft = "dflash2"
                    c.draftShortlistSize = 65536
                    c.denseBits = 4
                    c.headBits = 4
                    c.blockSize = 8
                    c.draftBits = 4
                    c.draftHeadBits = 0
                    c.chunkSize = 2048
                    c.adaptiveDraft = true
                    c.minTauThreshold = 2.3
                    c.adaptiveVerify = "roofline"
                    c.globalKv = "k8v4"
                    c.globalKvSparseBudget = 4096
                    c.moeTopK = 6
                    c.moeCoreK = 4
                    c.fuse = true
                    cfg.wrappedValue = c
                }

                presetButton(
                    title: "多人 256K 共用最佳化",
                    subtitle: "Multi-User · k6_core4 (+19% 吞吐) · Paged k8v4",
                    isSelected: cfg.wrappedValue.servingMode == "multi_user"
                ) {
                    var c = cfg.wrappedValue
                    c.servingMode = "multi_user"
                    c.maxContext = 262144
                    c.draft = "off"
                    c.denseBits = 4
                    c.headBits = 4
                    c.chunkSize = 2048
                    c.globalKv = "k8v4"
                    c.globalKvSparseBudget = 4096
                    c.prefixCache = true
                    c.moeTopK = 6
                    c.moeCoreK = 4
                    c.fuse = true
                    cfg.wrappedValue = c
                }
            }
            .padding(.top, 4)
        }
    }

    private func presetButton(title: String, subtitle: String, isSelected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.callout.bold())
                Text(subtitle).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(isSelected ? Color.accentColor.opacity(0.15) : Color.primary.opacity(0.04))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(isSelected ? Color.accentColor : Color.secondary.opacity(0.25), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
    }

    private func mountSection(cfg: Binding<ServerConfig>) -> some View {
        GroupBox("模型掛載與上下文視窗（Context Window）") {
            VStack(alignment: .leading, spacing: 12) {
                // Base Model
                HStack {
                    Text("目標模型 (Base)")
                        .frame(width: 145, alignment: .leading)
                    TextField("HF Repo 或本機路徑", text: cfg.model)
                        .textFieldStyle(.roundedBorder)
                    if let bases = store.status?.models.baseModels, !bases.isEmpty {
                        Menu("本機模型") {
                            ForEach(bases) { m in
                                Button("\(m.name) (\(String(format: "%.1f", m.sizeGb)) GB)") {
                                    cfg.model.wrappedValue = m.path
                                }
                            }
                        }
                        .frame(width: 110)
                    }
                }

                // Draft Model
                HStack {
                    Text("草稿模型 (DFlash 2)")
                        .frame(width: 145, alignment: .leading)
                    TextField("DFlash 2 Repo 或本機路徑", text: cfg.draftModel)
                        .textFieldStyle(.roundedBorder)
                    if let drafts = store.status?.models.draftModels, !drafts.isEmpty {
                        Menu("本機草稿") {
                            ForEach(drafts) { m in
                                Button("\(m.name) (\(String(format: "%.2f", m.sizeGb)) GB)") {
                                    cfg.draftModel.wrappedValue = m.path
                                }
                            }
                        }
                        .frame(width: 110)
                    }
                }

                // Context Window selector + custom stepper
                HStack(alignment: .center) {
                    Text("上下文長度上限")
                        .frame(width: 145, alignment: .leading)
                    HStack(spacing: 6) {
                        ForEach(contextPresets, id: \.self) { ctx in
                            Button("\(ctx / 1024)K") {
                                cfg.maxContext.wrappedValue = ctx
                            }
                            .buttonStyle(.bordered)
                            .tint(cfg.wrappedValue.maxContext == ctx ? .accentColor : .secondary)
                        }
                    }
                    Spacer()
                    TextField("", value: cfg.maxContext, format: .number)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 82)
                    Text("tok")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                // Estimated memory indicator
                let est = cfg.wrappedValue.estimatedMemoryGiB
                let totalRam = store.status?.hardware.ramTotalGb ?? 24.0
                HStack {
                    Text("預估 Metal 記憶體")
                        .frame(width: 145, alignment: .leading)
                    ProgressView(value: min(est / totalRam, 1.0))
                        .tint(est > totalRam * 0.78 ? .orange : .accentColor)
                    Text(String(format: "~%.1f / %.0f GiB", est, totalRam))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(est > totalRam * 0.78 ? .orange : .secondary)
                }

                // Chunk Size
                HStack {
                    Text("Prefill 分塊 (Chunk)")
                        .frame(width: 145, alignment: .leading)
                    Picker("", selection: cfg.chunkSize) {
                        ForEach(chunkPresets, id: \.self) { ch in
                            Text("\(ch)").tag(ch)
                        }
                    }
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 320)
                }

                Divider()

                // Multimodal Vision toggle & resolution cap
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("視覺模組 (Vision)")
                            .frame(width: 145, alignment: .leading)
                        Toggle("接入視覺模組（Inkling2 Vision · +0.32 GiB）", isOn: cfg.vision)
                    }

                    if cfg.wrappedValue.vision {
                        HStack {
                            Text("影像解析度上限")
                                .frame(width: 145, alignment: .leading)
                            Picker("", selection: cfg.visionMaxSide) {
                                Text("省記憶體 896px").tag(896)
                                Text("標準 1280px").tag(1280)
                                Text("高清 1568px").tag(1568)
                            }
                            .pickerStyle(.segmented)
                            .frame(maxWidth: 360)
                        }
                        Text("支援 OpenAI / Magpie / Anthropic / Ollama 圖片輸入；套用重啟引擎後，於 Magpie 重新取得模型即可開啟看圖。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .padding(.leading, 149)
                    }
                }

                Divider()

                // Multi-checkpoint Prefix KV Cache
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("前綴快取 (Prefix KV)")
                            .frame(width: 145, alignment: .leading)
                        Toggle("啟用多點 Prefix KV + DFlash2 狀態快取（Agent 多輪零重複 Prefill）", isOn: cfg.prefixCache)
                    }

                    if cfg.wrappedValue.prefixCache {
                        HStack {
                            Text("快取記憶體上限")
                                .frame(width: 145, alignment: .leading)
                            Picker("", selection: cfg.prefixCacheMaxGib) {
                                Text("1 GiB").tag(1.0)
                                Text("2 GiB").tag(2.0)
                                Text("4 GiB").tag(4.0)
                            }
                            .pickerStyle(.segmented)
                            .frame(maxWidth: 260)
                        }
                        Text("自動快取系統工具前綴與多輪對話狀態；工具呼叫 / 續聊直接接續計算。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .padding(.leading, 149)
                    }
                }

                Divider()

                // Phase 7-10: FWHT-128 k8v4 + Quest Page-Level Sparse Global KV
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Global KV 壓縮")
                            .frame(width: 145, alignment: .leading)
                        Picker("", selection: cfg.globalKv) {
                            Text("FWHT-128 k8v4 (2.61×)").tag("k8v4")
                            Text("原生 FP16").tag("fp16")
                        }
                        .pickerStyle(.segmented)
                        .frame(maxWidth: 320)
                    }

                    if cfg.wrappedValue.globalKv == "k8v4" {
                        HStack {
                            Text("Quest 分頁稀疏預算")
                                .frame(width: 145, alignment: .leading)
                            Picker("", selection: cfg.globalKvSparseBudget) {
                                Text("4K (256K 最速)").tag(4096)
                                Text("8K").tag(8192)
                                Text("關閉 (全掃描)").tag(0)
                            }
                            .pickerStyle(.segmented)
                            .frame(maxWidth: 340)
                        }
                    }

                    HStack {
                        Text("Roofline 動態驗證")
                            .frame(width: 145, alignment: .leading)
                        Picker("", selection: cfg.adaptiveVerify) {
                            Text("Roofline (推薦)").tag("roofline")
                            Text("Min-P").tag("min_p")
                            Text("關閉").tag("off")
                        }
                        .pickerStyle(.segmented)
                        .frame(maxWidth: 300)
                    }

                    Text("256K 最佳化預設：k8v4 壓縮 Global KV 61.7%（24 GB 零 Swap）＋ Quest 4K 實現 O(1) 恆定解碼（32–75 tok/s）＋ Roofline 動態驗證截斷。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.leading, 149)
                }
            }
            .padding(.top, 4)
        }
    }

    private func quantAndDraftSection(cfg: Binding<ServerConfig>) -> some View {
        GroupBox("量化與投機解碼（DFlash 2）設定") {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 24) {
                    HStack {
                        Text("Dense / Attn 位元")
                            .frame(width: 145, alignment: .leading)
                        Picker("", selection: cfg.denseBits) {
                            Text("4-bit").tag(4)
                            Text("6-bit").tag(6)
                            Text("8-bit").tag(8)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 210)
                    }

                    HStack {
                        Text("LM Head 位元")
                        Picker("", selection: cfg.headBits) {
                            Text("4-bit").tag(4)
                            Text("6-bit").tag(6)
                            Text("8-bit").tag(8)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 210)
                    }
                }

                HStack {
                    Text("DFlash 2 草稿加速")
                        .frame(width: 145, alignment: .leading)
                    Picker("", selection: cfg.draft) {
                        Text("開啟 (DFlash 2)").tag("dflash2")
                        Text("關閉 (1-tok)").tag("off")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 240)
                    Spacer()
                }

                if cfg.wrappedValue.draft == "dflash2" {
                    HStack(spacing: 24) {
                        HStack {
                            Text("Block Size (K)")
                                .frame(width: 145, alignment: .leading)
                            Picker("", selection: cfg.blockSize) {
                                ForEach(blockPresets, id: \.self) { b in
                                    Text("K=\(b)").tag(b)
                                }
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 180)
                        }

                        HStack {
                            Text("草稿量化")
                            Picker("", selection: cfg.draftBits) {
                                Text("4-bit").tag(4)
                                Text("8-bit").tag(8)
                                Text("BF16").tag(0)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 190)
                        }
                    }

                    HStack {
                        Text("草稿 Head 獨立位元")
                            .frame(width: 145, alignment: .leading)
                        Picker("", selection: cfg.draftHeadBits) {
                            Text("共享目標 Head (0)").tag(0)
                            Text("4-bit").tag(4)
                            Text("6-bit").tag(6)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 290)
                    }

                    HStack(spacing: 24) {
                        HStack {
                            Text("無損雙語短表")
                                .frame(width: 145, alignment: .leading)
                            Picker("", selection: cfg.draftShortlistSize) {
                                Text("完整 200K").tag(0)
                                Text("48K").tag(49152)
                                Text("64K 雙語 (推薦)").tag(65536)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 280)
                        }

                        HStack {
                            Text("長文自動退讓")
                            Picker("", selection: cfg.draftMaxCtx) {
                                Text("32K (推薦)").tag(32768)
                                Text("64K").tag(65536)
                                Text("不限").tag(0)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 210)
                        }
                    }

                    HStack(spacing: 20) {
                        Toggle("自適應退回 (Adaptive Draft)", isOn: cfg.adaptiveDraft)
                        if cfg.wrappedValue.adaptiveDraft {
                            HStack {
                                Text("EWMA τ 門檻")
                                    .font(.callout)
                                TextField("", value: cfg.minTauThreshold, format: .number)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(width: 60)
                            }
                        }
                    }
                }
            }
            .padding(.top, 4)
        }
    }

    private func advancedSection(cfg: Binding<ServerConfig>) -> some View {
        DisclosureGroup("進階引擎選項（MoE 專家數 / Metal Kernel / 防休眠 / 埠號）", isExpanded: $showAdvanced) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 24) {
                    HStack {
                        Text("MoE Top-K")
                            .frame(width: 145, alignment: .leading)
                        Stepper("\(cfg.wrappedValue.moeTopK)", value: cfg.moeTopK, in: 1...12)
                            .frame(width: 120)
                    }

                    HStack {
                        Text("Core Pass 1/2 K")
                        Picker("", selection: Binding(
                            get: { cfg.wrappedValue.moeCoreK ?? 0 },
                            set: { cfg.moeCoreK.wrappedValue = ($0 == 0 ? nil : $0) }
                        )) {
                            Text("同 Top-K").tag(0)
                            Text("K=3").tag(3)
                            Text("K=4").tag(4)
                            Text("K=5").tag(5)
                        }
                        .frame(width: 130)
                    }

                    HStack {
                        Text("VarLoop 模式")
                        Picker("", selection: cfg.varloop) {
                            Text("off").tag("off")
                            Text("moe_skip").tag("moe_skip")
                            Text("pass_exit").tag("pass_exit")
                        }
                        .frame(width: 120)
                    }
                }

                HStack(spacing: 24) {
                    Toggle("啟用 Phase 1–5 融合 Metal 4 Kernel (--fuse)", isOn: cfg.fuse)
                    Toggle("運行期間防止 Mac 休眠 (caffeinate)", isOn: cfg.keepAwake)
                }

                HStack {
                    Text("內部引擎連接埠")
                        .frame(width: 145, alignment: .leading)
                    TextField("", value: cfg.enginePort, format: .number)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 90)
                    Text("僅監聽 127.0.0.1，由閘道代為對外轉發")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.top, 8)
        }
        .padding(12)
        .background(Color.primary.opacity(0.03))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private var actionBar: some View {
        HStack(spacing: 12) {
            Button {
                store.saveConfigOnly()
            } label: {
                Label("僅儲存參數", systemImage: "square.and.arrow.down")
            }
            .buttonStyle(.bordered)
            .disabled(!store.hasUnsavedEngineEdits)

            let running = (store.status?.engine.state ?? "stopped") != "stopped"
            Button {
                if running {
                    store.restartEngine(applyDraft: true)
                } else {
                    store.startEngine(applyDraft: true)
                }
            } label: {
                Label(
                    running ? "儲存並套用重啟引擎" : "儲存並啟動引擎",
                    systemImage: running ? "arrow.clockwise.circle.fill" : "play.circle.fill"
                )
            }
            .buttonStyle(.borderedProminent)
            .disabled(store.isBusyAction)

            Spacer()
        }
        .padding(.top, 4)
    }
}
