// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct EngineConfigView: View {
    @ObservedObject var store: ConsoleStore
    @State private var showCustomModelPath = false

    private let contextPresets = [8192, 16384, 32768, 65536, 131072, 262144]
    private let chunkPresets = [512, 1024, 2048, 4096]
    private let blockPresets = [4, 6, 8]

    private var lang: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                headerSection

                if let binding = cfgBinding {
                    // === Layer 1: Everyday Settings (Default Expanded) ===
                    generalPreferencesCard(cfg: binding)
                    servingModeMasterSwitch(cfg: binding)
                    presetBar(cfg: binding)
                    everydayControlsSection(cfg: binding)

                    // === Layer 2: Collapsible Topic Sections (Default Collapsed + Live Summary Badges) ===
                    multiUserSection(cfg: binding)
                    cacheAndLongContextSection(cfg: binding)
                    draftDetailsSection(cfg: binding)

                    // === Layer 3: Expert / Advanced Zone (Default Collapsed + Caution Notice) ===
                    expertSection(cfg: binding)

                    actionBar
                } else {
                    ProgressView(L10n.s("engine.loading", lang: lang))
                        .frame(maxWidth: .infinity, minHeight: 200)
                }
            }
            .padding(20)
        }
    }

    // MARK: - Layer 1: General Preferences (Language, Appearance, Prevent Sleep)

    private func generalPreferencesCard(cfg: Binding<ServerConfig>) -> some View {
        GroupBox(L10n.s("engine.general.group", lang: lang)) {
            VStack(alignment: .leading, spacing: 12) {
                Text(L10n.s("engine.general.hint", lang: lang))
                    .font(.caption)
                    .foregroundStyle(.secondary)

                settingRow(label: L10n.s("common.language", lang: lang), hint: nil) {
                    Picker("", selection: $store.language) {
                        ForEach(AppLanguage.allCases) { option in
                            Text(option.menuTitle).tag(option)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 180)
                }

                settingRow(label: L10n.s("common.theme", lang: lang), hint: nil) {
                    Picker("", selection: $store.theme) {
                        ForEach(AppTheme.allCases) { option in
                            Text(option.title(lang)).tag(option)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 240)
                }

                settingRow(label: L10n.s("engine.keepAwake.label", lang: lang), hint: L10n.s("engine.keepAwake.hint", lang: lang)) {
                    Toggle(L10n.s("engine.keepAwake.toggle", lang: lang), isOn: cfg.keepAwake)
                }
            }
            .padding(.top, 4)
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
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.s("engine.title", lang: lang))
                    .font(.title2.bold())
                if let hw = store.status?.hardware {
                    Text(String(format: L10n.s("engine.hwSummary", lang: lang), hw.gpuName, hw.ramTotalGb, hw.diskFreeGb))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            HStack(spacing: 8) {
                if store.draftConfig != nil {
                    Button {
                        store.applyRecommendedDefaults()
                    } label: {
                        Label(L10n.s("engine.restoreDefaults", lang: lang), systemImage: "arrow.counterclockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                if store.hasUnsavedEngineEdits {
                    Label(L10n.s("engine.unsaved", lang: lang), systemImage: "exclamationmark.circle.fill")
                        .font(.caption.weight(.medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.orange.opacity(0.16))
                        .foregroundStyle(.orange)
                        .clipShape(Capsule())
                }
            }
        }
    }

    // MARK: - Layer 1: Serving Mode (Clean cards, no low-level scheduling inline)

    private func servingModeMasterSwitch(cfg: Binding<ServerConfig>) -> some View {
        let isMulti = cfg.wrappedValue.servingMode == "multi_user"
        return GroupBox(L10n.s("engine.mode.group", lang: lang)) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 12) {
                    modeCard(
                        icon: "bolt.fill",
                        title: L10n.s("engine.mode.solo.title", lang: lang),
                        subtitle: L10n.s("engine.mode.solo.sub", lang: lang),
                        isSelected: !isMulti,
                        tint: .blue
                    ) {
                        var c = cfg.wrappedValue
                        c.servingMode = "solo_turbo"
                        cfg.wrappedValue = c
                    }

                    modeCard(
                        icon: "person.3.fill",
                        title: L10n.s("engine.mode.multi.title", lang: lang),
                        subtitle: L10n.s("engine.mode.multi.sub", lang: lang),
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
                    Label(L10n.s("engine.mode.multiHint", lang: lang), systemImage: "slider.horizontal.3")
                        .font(.caption)
                        .foregroundStyle(.green)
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
                    Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(2)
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

    // MARK: - Layer 1: One-Click Presets (Aligned with docs/PROGRESS_LEDGER.md active default k6_core4)

    private func presetBar(cfg: Binding<ServerConfig>) -> some View {
        GroupBox(L10n.s("engine.presets.group", lang: lang)) {
            HStack(spacing: 10) {
                presetButton(
                    title: L10n.s("engine.preset.balanced.title", lang: lang),
                    subtitle: L10n.s("engine.preset.balanced.sub", lang: lang),
                    isSelected: cfg.wrappedValue.servingMode == "solo_turbo" && cfg.wrappedValue.draft == "dflash2" && cfg.wrappedValue.moeTopK == 6 && cfg.wrappedValue.moeCoreK == 5
                ) {
                    var c = cfg.wrappedValue
                    c.servingMode = "solo_turbo"
                    c.maxContext = 262144
                    c.draft = "dflash2"
                    c.draftShortlistSize = 65536
                    c.draftMaxCtx = 32768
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
                    title: L10n.s("engine.preset.turbo.title", lang: lang),
                    subtitle: L10n.s("engine.preset.turbo.sub", lang: lang),
                    isSelected: cfg.wrappedValue.servingMode == "solo_turbo" && cfg.wrappedValue.draft == "dflash2" && cfg.wrappedValue.moeTopK == 6 && cfg.wrappedValue.moeCoreK == 4
                ) {
                    var c = cfg.wrappedValue
                    c.servingMode = "solo_turbo"
                    c.maxContext = 262144
                    c.draft = "dflash2"
                    c.draftShortlistSize = 65536
                    c.draftMaxCtx = 32768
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
                    title: L10n.s("engine.preset.multi.title", lang: lang),
                    subtitle: L10n.s("engine.preset.multi.sub", lang: lang),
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
                Text(title).font(.callout.bold()).lineLimit(1)
                Text(subtitle).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .padding(10)
            .background(isSelected ? Color.accentColor.opacity(0.15) : Color.primary.opacity(0.04))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(isSelected ? Color.accentColor : Color.secondary.opacity(0.25), lineWidth: isSelected ? 1.5 : 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Layer 1: Everyday Model & System Controls

    private func everydayControlsSection(cfg: Binding<ServerConfig>) -> some View {
        GroupBox(L10n.s("engine.basic.group", lang: lang)) {
            VStack(alignment: .leading, spacing: 12) {
                // Target Model (Clean dropdown when local models exist; custom path tucked in Layer 2)
                let bases = store.status?.models.baseModels ?? []
                settingRow(label: L10n.s("engine.model.label", lang: lang), hint: L10n.s("engine.model.hint", lang: lang)) {
                    if !bases.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            let isKnownLocal = bases.contains { $0.path == cfg.wrappedValue.model }
                            let pickerBinding = Binding<String>(
                                get: { (isKnownLocal && !showCustomModelPath) ? cfg.wrappedValue.model : "__custom__" },
                                set: { newVal in
                                    if newVal == "__custom__" {
                                        showCustomModelPath = true
                                    } else {
                                        showCustomModelPath = false
                                        cfg.model.wrappedValue = newVal
                                    }
                                }
                            )
                            Picker("", selection: pickerBinding) {
                                ForEach(bases) { m in
                                    Text("\(m.name) (\(String(format: "%.1f", m.sizeGb)) GB)").tag(m.path)
                                }
                                Text(L10n.s("engine.model.customOption", lang: lang)).tag("__custom__")
                            }
                            .labelsHidden()
                            .frame(maxWidth: 420)

                            if !isKnownLocal || showCustomModelPath {
                                TextField(L10n.s("engine.model.placeholder", lang: lang), text: cfg.model)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(maxWidth: 420)
                            }
                        }
                    } else {
                        TextField(L10n.s("engine.model.placeholder", lang: lang), text: cfg.model)
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 420)
                    }
                }

                // Context Window Presets + Metal Memory Bar (exact numeric field moved to Layer 2)
                settingRow(label: L10n.s("engine.ctx.label", lang: lang), hint: L10n.s("engine.ctx.hint", lang: lang)) {
                    HStack(spacing: 6) {
                        ForEach(contextPresets, id: \.self) { ctx in
                            Button("\(ctx / 1024)K") {
                                cfg.maxContext.wrappedValue = ctx
                            }
                            .buttonStyle(.bordered)
                            .tint(cfg.wrappedValue.maxContext == ctx ? .accentColor : .secondary)
                        }
                        if !contextPresets.contains(cfg.wrappedValue.maxContext) {
                            Text("\(String(cfg.wrappedValue.maxContext)) tok")
                                .font(.caption.monospacedDigit())
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.accentColor.opacity(0.14))
                                .clipShape(Capsule())
                        }
                    }
                }

                let est = cfg.wrappedValue.estimatedMemoryGiB
                let totalRam = store.status?.hardware.ramTotalGb ?? 24.0
                settingRow(label: L10n.s("engine.mem.label", lang: lang), hint: L10n.s("engine.mem.hint", lang: lang)) {
                    HStack {
                        ProgressView(value: min(est / totalRam, 1.0))
                            .tint(est > totalRam * 0.78 ? .orange : .accentColor)
                        Text(String(format: "~%.1f / %.0f GiB", est, totalRam))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(est > totalRam * 0.78 ? .orange : .secondary)
                    }
                }

                Divider()

                // Draft Acceleration Toggle (on/off in Layer 1)
                let draftEnabledBinding = Binding<Bool>(
                    get: { cfg.wrappedValue.draft == "dflash2" },
                    set: { on in cfg.draft.wrappedValue = on ? "dflash2" : "off" }
                )
                settingRow(label: L10n.s("engine.draft.label", lang: lang), hint: L10n.s("engine.draft.hint", lang: lang)) {
                    Toggle(L10n.s("engine.draft.toggle", lang: lang), isOn: draftEnabledBinding)
                }

                Divider()

                // Vision Module Toggle (+ resolution only when enabled)
                settingRow(label: L10n.s("engine.vision.label", lang: lang), hint: L10n.s("engine.vision.hint", lang: lang)) {
                    VStack(alignment: .leading, spacing: 8) {
                        Toggle(L10n.s("engine.vision.toggle", lang: lang), isOn: cfg.vision)
                        if cfg.wrappedValue.vision {
                            HStack {
                                Text(L10n.s("engine.vision.resLabel", lang: lang))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Picker("", selection: cfg.visionMaxSide) {
                                    Text(L10n.s("engine.vision.resLow", lang: lang)).tag(896)
                                    Text(L10n.s("engine.vision.resStd", lang: lang)).tag(1280)
                                    Text(L10n.s("engine.vision.resHigh", lang: lang)).tag(1568)
                                }
                                .labelsHidden()
                                .pickerStyle(.segmented)
                                .frame(maxWidth: 360)
                            }
                        }
                    }
                }
            }
            .padding(.top, 4)
        }
    }

    // MARK: - Layer 2: Collapsible Topic Sections with Summary Badges

    private func multiUserSection(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let isMulti = c.servingMode == "multi_user"
        let slotsLabel = c.maxBatchSize == 0 ? "Auto" : "\(c.maxBatchSize)"
        let ssdLabel = c.diskKvCache ? "SSD \(Int(c.diskKvMaxGib))G" : "SSD \(L10n.s("common.off", lang: lang))"
        let summary = "Slots \(slotsLabel) · \(c.coalesceWindowMs)ms · \(c.swaKvDtype.uppercased()) · \(ssdLabel)"
        let ramGb = store.status?.hardware.ramTotalGb ?? 24.0
        let autoBatchText = ramGb <= 32 ? L10n.s("engine.slots.auto24", lang: lang) : (ramGb <= 160 ? L10n.s("engine.slots.autoMid", lang: lang) : L10n.s("engine.slots.autoUltra", lang: lang))

        return SettingsDisclosureCard(
            title: L10n.s("engine.l2.multi.title", lang: lang),
            icon: "person.3",
            summary: summary,
            accentBadge: isMulti ? L10n.s("engine.l2.multi.activeTag", lang: lang) : nil,
            accentColor: .green
        ) {
            VStack(alignment: .leading, spacing: 12) {
                Text(L10n.s("engine.l2.multi.hint", lang: lang))
                    .font(.caption)
                    .foregroundStyle(.secondary)

                settingRow(label: L10n.s("engine.slots.label", lang: lang), hint: L10n.s("engine.slots.hint", lang: lang)) {
                    Picker("", selection: cfg.maxBatchSize) {
                        Text(autoBatchText).tag(0)
                        Text("4 (M5/Max)").tag(4)
                        Text("6 (Ultra)").tag(6)
                        Text("8").tag(8)
                        Text("16").tag(16)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 460)
                }

                settingRow(label: L10n.s("engine.coalesce.label", lang: lang), hint: L10n.s("engine.coalesce.hint", lang: lang)) {
                    Picker("", selection: cfg.coalesceWindowMs) {
                        Text(L10n.s("engine.coalesce.instant", lang: lang)).tag(0)
                        Text(L10n.s("engine.coalesce.rec", lang: lang)).tag(40)
                        Text("200ms").tag(200)
                        Text(L10n.s("engine.coalesce.1s", lang: lang)).tag(1000)
                        Text(L10n.s("engine.coalesce.3s", lang: lang)).tag(3000)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 440)
                }

                settingRow(label: L10n.s("engine.swa.label", lang: lang), hint: L10n.s("engine.swa.hint", lang: lang)) {
                    Picker("", selection: cfg.swaKvDtype) {
                        Text(L10n.s("engine.swa.bf16", lang: lang)).tag("bf16")
                        Text(L10n.s("engine.swa.int8", lang: lang)).tag("int8")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 290)
                }

                settingRow(label: L10n.s("engine.diskKv.label", lang: lang), hint: L10n.s("engine.diskKv.hint", lang: lang)) {
                    VStack(alignment: .leading, spacing: 6) {
                        Toggle(String(format: L10n.s("engine.diskKv.toggle", lang: lang), c.diskKvMaxGib), isOn: cfg.diskKvCache)
                        if c.diskKvCache {
                            HStack(spacing: 8) {
                                Text(L10n.s("engine.diskKv.maxLabel", lang: lang))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Picker("", selection: cfg.diskKvMaxGib) {
                                    Text("4 GiB").tag(4.0)
                                    Text("8 GiB").tag(8.0)
                                    Text("16 GiB").tag(16.0)
                                    Text("32 GiB").tag(32.0)
                                }
                                .labelsHidden()
                                .pickerStyle(.segmented)
                                .frame(width: 280)
                            }
                        }
                    }
                }
            }
        }
    }

    private func cacheAndLongContextSection(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let questLabel = c.globalKv == "k8v4"
            ? (c.globalKvSparseBudget == 0 ? "Full" : "Quest \(c.globalKvSparseBudget / 1024)K")
            : "Dense"
        let prefixLabel = c.prefixCache ? "Prefix \(String(format: "%.0f", c.prefixCacheMaxGib))G" : "Prefix \(L10n.s("common.off", lang: lang))"
        let summary = "\(c.globalKv) · \(questLabel) · \(prefixLabel) · Chunk \(c.chunkSize)"

        return SettingsDisclosureCard(
            title: L10n.s("engine.l2.cache.title", lang: lang),
            icon: "memorychip",
            summary: summary
        ) {
            VStack(alignment: .leading, spacing: 12) {
                Text(L10n.s("engine.l2.cache.hint", lang: lang))
                    .font(.caption)
                    .foregroundStyle(.secondary)

                settingRow(label: L10n.s("engine.ctx.exactLabel", lang: lang), hint: L10n.s("engine.ctx.exactHint", lang: lang)) {
                    HStack(spacing: 6) {
                        TextField("", value: cfg.maxContext, format: .number.grouping(.never))
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 96)
                        Text("tok")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                settingRow(label: L10n.s("engine.prefix.label", lang: lang), hint: L10n.s("engine.prefix.hint", lang: lang)) {
                    VStack(alignment: .leading, spacing: 6) {
                        Toggle(L10n.s("engine.prefix.toggle", lang: lang), isOn: cfg.prefixCache)
                        if c.prefixCache {
                            HStack(spacing: 8) {
                                Text(L10n.s("engine.prefix.maxLabel", lang: lang))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Picker("", selection: cfg.prefixCacheMaxGib) {
                                    Text("1 GiB").tag(1.0)
                                    Text("2 GiB").tag(2.0)
                                    Text("4 GiB").tag(4.0)
                                }
                                .labelsHidden()
                                .pickerStyle(.segmented)
                                .frame(maxWidth: 260)
                            }
                        }
                    }
                }

                settingRow(label: L10n.s("engine.gkv.label", lang: lang), hint: L10n.s("engine.gkv.hint", lang: lang)) {
                    Picker("", selection: cfg.globalKv) {
                        Text(L10n.s("engine.gkv.k8v4", lang: lang)).tag("k8v4")
                        Text(L10n.s("engine.gkv.fp16", lang: lang)).tag("fp16")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 340)
                }

                if c.globalKv == "k8v4" {
                    settingRow(label: L10n.s("engine.quest.label", lang: lang), hint: L10n.s("engine.quest.hint", lang: lang)) {
                        Picker("", selection: cfg.globalKvSparseBudget) {
                            Text(L10n.s("engine.quest.4k", lang: lang)).tag(4096)
                            Text("8K").tag(8192)
                            Text(L10n.s("engine.quest.off", lang: lang)).tag(0)
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(maxWidth: 340)
                    }
                }

                settingRow(label: L10n.s("engine.chunk.label", lang: lang), hint: L10n.s("engine.chunk.hint", lang: lang)) {
                    Picker("", selection: cfg.chunkSize) {
                        ForEach(chunkPresets, id: \.self) { ch in
                            Text(String(ch)).tag(ch)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 320)
                }
            }
        }
    }

    private func draftDetailsSection(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let slLabel = c.draftShortlistSize == 0 ? "200K" : "\(c.draftShortlistSize / 1024)K"
        let ctxLabel = c.draftMaxCtx == 0 ? L10n.s("common.unlimited", lang: lang) : "\(c.draftMaxCtx / 1024)K"
        let summary = c.draft == "dflash2"
            ? "K=\(c.blockSize) · \(slLabel) · ≤\(ctxLabel) · \(c.adaptiveDraft ? "Adaptive" : "Fixed")"
            : L10n.s("common.off", lang: lang)

        return SettingsDisclosureCard(
            title: L10n.s("engine.l2.draft.title", lang: lang),
            icon: "sparkles",
            summary: summary
        ) {
            VStack(alignment: .leading, spacing: 12) {
                Text(L10n.s("engine.l2.draft.hint", lang: lang))
                    .font(.caption)
                    .foregroundStyle(.secondary)

                settingRow(label: L10n.s("engine.model.customPath", lang: lang), hint: L10n.s("engine.model.customHint", lang: lang)) {
                    HStack {
                        TextField(L10n.s("engine.model.placeholder", lang: lang), text: cfg.model)
                            .textFieldStyle(.roundedBorder)
                        if let bases = store.status?.models.baseModels, !bases.isEmpty {
                            Menu(L10n.s("engine.model.localMenu", lang: lang)) {
                                ForEach(bases) { m in
                                    Button("\(m.name) (\(String(format: "%.1f", m.sizeGb)) GB)") {
                                        showCustomModelPath = false
                                        cfg.model.wrappedValue = m.path
                                    }
                                }
                            }
                            .frame(width: 120)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.draftModel.label", lang: lang), hint: L10n.s("engine.draftModel.hint", lang: lang)) {
                    HStack {
                        TextField(L10n.s("engine.draftModel.placeholder", lang: lang), text: cfg.draftModel)
                            .textFieldStyle(.roundedBorder)
                        if let drafts = store.status?.models.draftModels, !drafts.isEmpty {
                            Menu(L10n.s("engine.draftModel.localMenu", lang: lang)) {
                                ForEach(drafts) { m in
                                    Button("\(m.name) (\(String(format: "%.2f", m.sizeGb)) GB)") {
                                        cfg.draftModel.wrappedValue = m.path
                                    }
                                }
                            }
                            .frame(width: 120)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.block.label", lang: lang), hint: L10n.s("engine.block.hint", lang: lang)) {
                    Picker("", selection: cfg.blockSize) {
                        ForEach(blockPresets, id: \.self) { b in
                            Text("K=\(b)").tag(b)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 200)
                }

                settingRow(label: L10n.s("engine.shortlist.label", lang: lang), hint: L10n.s("engine.shortlist.hint", lang: lang)) {
                    Picker("", selection: cfg.draftShortlistSize) {
                        Text(L10n.s("engine.shortlist.full", lang: lang)).tag(0)
                        Text("48K").tag(49152)
                        Text(L10n.s("engine.shortlist.64k", lang: lang)).tag(65536)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 320)
                }

                settingRow(label: L10n.s("engine.draftMaxCtx.label", lang: lang), hint: L10n.s("engine.draftMaxCtx.hint", lang: lang)) {
                    Picker("", selection: cfg.draftMaxCtx) {
                        Text(L10n.s("engine.draftMaxCtx.32k", lang: lang)).tag(32768)
                        Text("64K").tag(65536)
                        Text(L10n.s("common.unlimited", lang: lang)).tag(0)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 260)
                }

                settingRow(label: L10n.s("engine.adaptiveDraft.label", lang: lang), hint: L10n.s("engine.adaptiveDraft.hint", lang: lang)) {
                    Toggle(L10n.s("engine.adaptiveDraft.toggle", lang: lang), isOn: cfg.adaptiveDraft)
                }
            }
        }
    }

    // MARK: - Layer 3: Expert / Advanced Zone (Default Collapsed + Caution Notice)

    private func expertSection(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let coreLabel = c.moeCoreK.map { "_core\($0)" } ?? ""
        let summary = "d\(c.denseBits)h\(c.headBits) · k\(c.moeTopK)\(coreLabel) · \(c.adaptiveVerify) · :\(c.enginePort)"

        return SettingsDisclosureCard(
            title: L10n.s("engine.l3.title", lang: lang),
            icon: "wrench.and.screwdriver",
            summary: summary,
            accentColor: .orange
        ) {
            VStack(alignment: .leading, spacing: 12) {
                Label(L10n.s("engine.l3.warning", lang: lang), systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.orange.opacity(0.10))
                    .clipShape(RoundedRectangle(cornerRadius: 6))

                settingRow(label: L10n.s("engine.denseBits.label", lang: lang), hint: L10n.s("engine.bits.hint", lang: lang)) {
                    HStack(spacing: 18) {
                        Picker("", selection: cfg.denseBits) {
                            Text("4-bit").tag(4)
                            Text("6-bit").tag(6)
                            Text("8-bit").tag(8)
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 210)

                        HStack(spacing: 8) {
                            Text(L10n.s("engine.headBits.label", lang: lang))
                                .font(.callout)
                            Picker("", selection: cfg.headBits) {
                                Text("4-bit").tag(4)
                                Text("6-bit").tag(6)
                                Text("8-bit").tag(8)
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 210)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.draftBits.label", lang: lang), hint: nil) {
                    HStack(spacing: 18) {
                        Picker("", selection: cfg.draftBits) {
                            Text("4-bit").tag(4)
                            Text("8-bit").tag(8)
                            Text("BF16").tag(0)
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 210)

                        HStack(spacing: 8) {
                            Text(L10n.s("engine.draftHeadBits.label", lang: lang))
                                .font(.callout)
                            Picker("", selection: cfg.draftHeadBits) {
                                Text(L10n.s("engine.draftHeadBits.share", lang: lang)).tag(0)
                                Text("4-bit").tag(4)
                                Text("6-bit").tag(6)
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 280)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.adaptiveVerify.label", lang: lang), hint: nil) {
                    HStack(spacing: 18) {
                        Picker("", selection: cfg.adaptiveVerify) {
                            Text(L10n.s("engine.adaptiveVerify.roofline", lang: lang)).tag("roofline")
                            Text("Min-P").tag("min_p")
                            Text(L10n.s("common.off", lang: lang)).tag("off")
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(maxWidth: 300)

                        HStack(spacing: 8) {
                            Text(L10n.s("engine.minTau.label", lang: lang))
                                .font(.callout)
                            TextField("", value: cfg.minTauThreshold, format: .number)
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 64)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.moeTopK.label", lang: lang), hint: L10n.s("engine.moe.hint", lang: lang)) {
                    HStack(spacing: 20) {
                        Stepper("\(c.moeTopK)", value: cfg.moeTopK, in: 1...12)
                            .frame(width: 110)

                        HStack(spacing: 6) {
                            Text(L10n.s("engine.moeCoreK.label", lang: lang))
                                .font(.callout)
                            Picker("", selection: Binding(
                                get: { cfg.wrappedValue.moeCoreK ?? 0 },
                                set: { cfg.moeCoreK.wrappedValue = ($0 == 0 ? nil : $0) }
                            )) {
                                Text(L10n.s("engine.moeCoreK.same", lang: lang)).tag(0)
                                Text("K=3").tag(3)
                                Text("K=4").tag(4)
                                Text("K=5").tag(5)
                            }
                            .labelsHidden()
                            .frame(width: 135)
                        }

                        HStack(spacing: 6) {
                            Text(L10n.s("engine.varloop.label", lang: lang))
                                .font(.callout)
                            Picker("", selection: cfg.varloop) {
                                Text("off").tag("off")
                                Text("moe_skip").tag("moe_skip")
                                Text("pass_exit").tag("pass_exit")
                            }
                            .labelsHidden()
                            .frame(width: 120)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.metalKernel.label", lang: lang), hint: nil) {
                    Toggle(L10n.s("engine.fuse.toggle", lang: lang), isOn: cfg.fuse)
                }

                settingRow(label: L10n.s("engine.port.label", lang: lang), hint: L10n.s("engine.port.hint", lang: lang)) {
                    TextField("", value: cfg.enginePort, format: .number.grouping(.never))
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 90)
                }
            }
        }
    }

    // MARK: - Helpers

    private func settingRow<Content: View>(
        label: String,
        hint: String?,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .center, spacing: 10) {
                Text(label)
                    .font(.callout)
                    .frame(width: 155, alignment: .leading)
                content()
                Spacer(minLength: 0)
            }
            if let hint, !hint.isEmpty {
                Text(hint)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.leading, 165)
            }
        }
    }

    private var actionBar: some View {
        HStack(spacing: 12) {
            Button {
                store.saveConfigOnly()
            } label: {
                Label(L10n.s("engine.action.saveOnly", lang: lang), systemImage: "square.and.arrow.down")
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
                    L10n.s(running ? "engine.action.saveAndRestart" : "engine.action.saveAndStart", lang: lang),
                    systemImage: running ? "arrow.clockwise.circle.fill" : "play.circle.fill"
                )
            }
            .buttonStyle(.borderedProminent)
            .disabled(store.isBusyAction)

            if store.hasUnsavedEngineEdits {
                Text(L10n.s("engine.unsaved", lang: lang))
                    .font(.caption)
                    .foregroundStyle(.orange)
            }

            Spacer()
        }
        .padding(.top, 4)
    }
}
