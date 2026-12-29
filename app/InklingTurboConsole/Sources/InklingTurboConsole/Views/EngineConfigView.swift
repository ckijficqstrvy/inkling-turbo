// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct EngineConfigView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore
    @State private var showCustomModelPath = false

    private let contextPresets = [8192, 16384, 32768, 65536, 131072, 262144]
    private let chunkPresets = [512, 1024, 2048, 4096]
    private let blockPresets = [4, 6, 8]

    private var lang: AppLanguage { store.language }

    var body: some View {
        ZStack(alignment: .bottom) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    headerSection

                    if let binding = cfgBinding {
                        // === v0.2.0 One-Click Hardware Autopilot Hero ===
                        autopilotHeroCard(cfg: binding)

                        // === Layer 1: Everyday Model & System Controls ===
                        everydayControlsSection(cfg: binding)

                        // === Layer 2: Collapsible Topic Sections (Default Collapsed + Live Summary Badges) ===
                        multiUserSection(cfg: binding)
                        cacheAndLongContextSection(cfg: binding)
                        draftDetailsSection(cfg: binding)

                        // === Layer 3: Expert / Advanced Zone ===
                        expertSection(cfg: binding)

                        // Bottom clearance for floating sticky save bar
                        Spacer().frame(height: store.hasUnsavedEngineEdits ? 74 : 24)
                    } else {
                        ProgressView(L10n.s("engine.loading", lang: lang))
                            .frame(maxWidth: .infinity, minHeight: 240)
                    }
                }
                .padding(.horizontal, 24)
                .padding(.top, 26)
                .frame(maxWidth: 960)
                .frame(maxWidth: .infinity)
            }

            if store.hasUnsavedEngineEdits {
                floatingSaveBar
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.spring(response: 0.28, dampingFraction: 0.85), value: store.hasUnsavedEngineEdits)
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

    // MARK: - Header

    private var headerSection: some View {
        let hw = store.status?.hardware
        let sub = hw.map {
            String(format: L10n.s("engine.hwSummary", lang: lang), $0.gpuName, $0.ramTotalGb, $0.diskFreeGb)
        } ?? "Apple Silicon MLX / Metal 4"

        return PageHeaderBar(
            title: L10n.s("engine.title", lang: lang),
            subtitle: sub,
            badge: "v0.2.0",
            badgeColor: InklingTheme.brandPrimary
        ) {
            if store.draftConfig != nil {
                Button {
                    store.autoOptimizeForHardware(applyAndRestart: false)
                } label: {
                    Label(L10n.s("engine.restoreDefaults", lang: lang), systemImage: "arrow.counterclockwise")
                        .font(.caption.weight(.medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
    }

    // MARK: - v0.2.0 Hardware Autopilot Hero Card

    private func autopilotHeroCard(cfg: Binding<ServerConfig>) -> some View {
        let ram = store.status?.hardware.ramTotalGb ?? 24.0
        let swaBadge = ram <= 32.0 ? "SWA INT8" : "SWA BF16"
        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 14) {
                ZStack {
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(InklingTheme.brandGradient)
                        .frame(width: 44, height: 44)
                        .shadow(color: InklingTheme.brandPrimary.opacity(0.35), radius: 8, y: 3)
                    Image(systemName: "wand.and.stars")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(.white)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        StatusPill(text: L10n.s("v02.autopilot.badge", lang: lang), icon: "sparkles", color: InklingTheme.brandSecondary)
                        StatusPill(text: String(format: "%.0f GiB · %@", ram, swaBadge), color: InklingTheme.crispCyan, monospaced: true)
                    }
                    Text(L10n.s("v02.autopilot.title", lang: lang))
                        .font(.system(size: 15, weight: .bold))
                    Text(L10n.s("v02.autopilot.desc", lang: lang))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer(minLength: 8)

                VStack(alignment: .trailing, spacing: 6) {
                    Button {
                        store.autoOptimizeForHardware(applyAndRestart: true)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "bolt.fill")
                            Text(L10n.s("v02.autopilot.btnApply", lang: lang))
                                .font(.system(size: 12.5, weight: .semibold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(InklingTheme.brandGradient)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                        .shadow(color: InklingTheme.brandPrimary.opacity(0.3), radius: 6, y: 2)
                    }
                    .buttonStyle(.plain)
                    .disabled(store.isBusyAction)

                    Button {
                        store.autoOptimizeForHardware(applyAndRestart: false)
                    } label: {
                        Text(L10n.s("v02.autopilot.btnPreview", lang: lang))
                            .font(.caption)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }

            // v0.2.0 Active Capability Strip
            HStack(spacing: 6) {
                StatusPill(text: L10n.s("v02.cap.grouped", lang: lang), icon: "cpu", color: InklingTheme.brandPrimary)
                StatusPill(text: L10n.s("v02.cap.lowConc", lang: lang), icon: "bolt.horizontal.fill", color: InklingTheme.liveGreen)
                StatusPill(text: L10n.s("v02.cap.dynK", lang: lang), icon: "brain", color: InklingTheme.vividPurple)
                StatusPill(text: L10n.s("v02.cap.backends", lang: lang), icon: "square.stack.3d.up.fill", color: InklingTheme.crispCyan)
                Spacer(minLength: 0)
            }
        }
        .padding(16)
        .background(
            LinearGradient(
                colors: [
                    InklingTheme.brandPrimary.opacity(scheme == .dark ? 0.12 : 0.08),
                    InklingTheme.brandSecondary.opacity(scheme == .dark ? 0.07 : 0.04),
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(InklingTheme.brandPrimary.opacity(0.32), lineWidth: 1.2)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    // MARK: - Layer 1: Everyday Model & System Controls

    private func everydayControlsSection(cfg: Binding<ServerConfig>) -> some View {
        let bases = store.status?.models.baseModels ?? []
        let est = cfg.wrappedValue.estimatedMemoryGiB
        let totalRam = store.status?.hardware.ramTotalGb ?? 24.0
        let memRatio = min(max(est / totalRam, 0.0), 1.0)
        let isMulti = cfg.wrappedValue.servingMode == "multi_user"

        return SurfaceCard(
            title: L10n.s("engine.basic.group", lang: lang),
            icon: "cpu",
            tint: InklingTheme.brandPrimary
        ) {
            VStack(alignment: .leading, spacing: 14) {
                // Serving Mode Switch (Compact Segmented)
                settingRow(label: L10n.s("engine.mode.group", lang: lang), hint: isMulti ? L10n.s("engine.mode.multiHint", lang: lang) : L10n.s("engine.mode.solo.sub", lang: lang)) {
                    Picker("", selection: cfg.servingMode) {
                        Text(L10n.s("engine.mode.multi.title", lang: lang)).tag("multi_user")
                        Text(L10n.s("engine.mode.solo.title", lang: lang)).tag("solo_turbo")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 420)
                }

                // Target Model Picker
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

                // Context Window Pills
                settingRow(label: L10n.s("engine.ctx.label", lang: lang), hint: L10n.s("engine.ctx.hint", lang: lang)) {
                    HStack(spacing: 6) {
                        ForEach(contextPresets, id: \.self) { ctx in
                            let sel = cfg.wrappedValue.maxContext == ctx
                            Button("\(ctx / 1024)K") {
                                cfg.maxContext.wrappedValue = ctx
                            }
                            .font(.system(size: 11.5, weight: sel ? .bold : .medium, design: .monospaced))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4.5)
                            .background(sel ? InklingTheme.brandPrimary.opacity(0.2) : Color.primary.opacity(0.05))
                            .foregroundStyle(sel ? InklingTheme.brandPrimary : .primary)
                            .overlay(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .stroke(sel ? InklingTheme.brandPrimary.opacity(0.55) : Color.clear, lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                            .buttonStyle(.plain)
                        }
                    }
                }

                // Live Memory Footprint Estimator Bar
                settingRow(label: L10n.s("engine.mem.label", lang: lang), hint: L10n.s("engine.mem.hint", lang: lang)) {
                    HStack(spacing: 10) {
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.primary.opacity(0.08))
                                Capsule()
                                    .fill(memRatio > 0.78 ? AnyShapeStyle(InklingTheme.warmAmber) : AnyShapeStyle(InklingTheme.brandGradient))
                                    .frame(width: max(8, geo.size.width * memRatio))
                            }
                        }
                        .frame(height: 7)
                        .frame(maxWidth: 320)

                        Text(String(format: "~%.1f / %.0f GiB", est, totalRam))
                            .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(memRatio > 0.78 ? InklingTheme.warmAmber : .secondary)
                    }
                }

                Rectangle().fill(InklingTheme.subtleDivider(scheme)).frame(height: 1)

                // Draft Acceleration Toggle
                let draftEnabledBinding = Binding<Bool>(
                    get: { cfg.wrappedValue.draft == "dflash2" },
                    set: { on in cfg.draft.wrappedValue = on ? "dflash2" : "off" }
                )
                settingRow(label: L10n.s("engine.draft.label", lang: lang), hint: L10n.s("engine.draft.hint", lang: lang)) {
                    Toggle(L10n.s("engine.draft.toggle", lang: lang), isOn: draftEnabledBinding)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }

                // Vision Module Toggle + Resolution
                settingRow(label: L10n.s("engine.vision.label", lang: lang), hint: L10n.s("engine.vision.hint", lang: lang)) {
                    VStack(alignment: .leading, spacing: 8) {
                        Toggle(L10n.s("engine.vision.toggle", lang: lang), isOn: cfg.vision)
                            .toggleStyle(.switch)
                            .controlSize(.small)
                        if cfg.wrappedValue.vision {
                            HStack(spacing: 8) {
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
                                .frame(maxWidth: 340)
                            }
                        }
                    }
                }

                // Keep Awake Toggle
                settingRow(label: L10n.s("engine.keepAwake.label", lang: lang), hint: L10n.s("engine.keepAwake.hint", lang: lang)) {
                    Toggle(L10n.s("engine.keepAwake.toggle", lang: lang), isOn: cfg.keepAwake)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }
            }
        }
    }

    // MARK: - Layer 2: Collapsible Topic Sections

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
            accentColor: InklingTheme.liveGreen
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
                        Text("Auto (≤32G INT8)").tag("auto")
                        Text(L10n.s("engine.swa.int8", lang: lang)).tag("int8")
                        Text(L10n.s("engine.swa.bf16", lang: lang)).tag("bf16")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 390)
                }

                settingRow(label: L10n.s("engine.diskKv.label", lang: lang), hint: L10n.s("engine.diskKv.hint", lang: lang)) {
                    VStack(alignment: .leading, spacing: 6) {
                        Toggle(String(format: L10n.s("engine.diskKv.toggle", lang: lang), c.diskKvMaxGib), isOn: cfg.diskKvCache)
                            .toggleStyle(.switch)
                            .controlSize(.small)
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
                        Text("tok").font(.caption).foregroundStyle(.secondary)
                    }
                }

                settingRow(label: L10n.s("engine.prefix.label", lang: lang), hint: L10n.s("engine.prefix.hint", lang: lang)) {
                    VStack(alignment: .leading, spacing: 6) {
                        Toggle(L10n.s("engine.prefix.toggle", lang: lang), isOn: cfg.prefixCache)
                            .toggleStyle(.switch)
                            .controlSize(.small)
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
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }
            }
        }
    }

    // MARK: - Layer 3: Expert Zone

    private func expertSection(cfg: Binding<ServerConfig>) -> some View {
        let c = cfg.wrappedValue
        let coreLabel = c.moeCoreK.map { "_core\($0)" } ?? ""
        let summary = "d\(c.denseBits)h\(c.headBits) · k\(c.moeTopK)\(coreLabel) · \(c.adaptiveVerify) · :\(c.enginePort)"

        return SettingsDisclosureCard(
            title: L10n.s("engine.l3.title", lang: lang),
            icon: "wrench.and.screwdriver",
            summary: summary,
            accentColor: InklingTheme.warmAmber
        ) {
            VStack(alignment: .leading, spacing: 12) {
                Label(L10n.s("engine.l3.warning", lang: lang), systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(InklingTheme.warmAmber)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(InklingTheme.warmAmber.opacity(0.10))
                    .clipShape(RoundedRectangle(cornerRadius: 8))

                settingRow(label: L10n.s("engine.denseBits.label", lang: lang), hint: L10n.s("engine.bits.hint", lang: lang)) {
                    HStack(spacing: 18) {
                        Picker("", selection: cfg.denseBits) {
                            Text("4-bit").tag(4)
                            Text("6-bit").tag(6)
                            Text("8-bit").tag(8)
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 200)

                        HStack(spacing: 8) {
                            Text(L10n.s("engine.headBits.label", lang: lang)).font(.callout)
                            Picker("", selection: cfg.headBits) {
                                Text("4-bit").tag(4)
                                Text("6-bit").tag(6)
                                Text("8-bit").tag(8)
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 200)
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
                        .frame(width: 200)

                        HStack(spacing: 8) {
                            Text(L10n.s("engine.draftHeadBits.label", lang: lang)).font(.callout)
                            Picker("", selection: cfg.draftHeadBits) {
                                Text(L10n.s("engine.draftHeadBits.share", lang: lang)).tag(0)
                                Text("4-bit").tag(4)
                                Text("6-bit").tag(6)
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 260)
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
                        .frame(maxWidth: 280)

                        HStack(spacing: 8) {
                            Text(L10n.s("engine.minTau.label", lang: lang)).font(.callout)
                            TextField("", value: cfg.minTauThreshold, format: .number)
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 64)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.moeTopK.label", lang: lang), hint: L10n.s("engine.moe.hint", lang: lang)) {
                    HStack(spacing: 18) {
                        Stepper("\(c.moeTopK)", value: cfg.moeTopK, in: 1...12)
                            .frame(width: 105)

                        HStack(spacing: 6) {
                            Text(L10n.s("engine.moeCoreK.label", lang: lang)).font(.callout)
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
                            .frame(width: 130)
                        }

                        HStack(spacing: 6) {
                            Text(L10n.s("engine.varloop.label", lang: lang)).font(.callout)
                            Picker("", selection: cfg.varloop) {
                                Text("off").tag("off")
                                Text("moe_skip").tag("moe_skip")
                                Text("pass_exit").tag("pass_exit")
                            }
                            .labelsHidden()
                            .frame(width: 115)
                        }
                    }
                }

                settingRow(label: L10n.s("engine.metalKernel.label", lang: lang), hint: nil) {
                    Toggle(L10n.s("engine.fuse.toggle", lang: lang), isOn: cfg.fuse)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }

                settingRow(label: L10n.s("engine.port.label", lang: lang), hint: L10n.s("engine.port.hint", lang: lang)) {
                    TextField("", value: cfg.enginePort, format: .number.grouping(.never))
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 90)
                }
            }
        }
    }

    // MARK: - Sticky Floating Unsaved Bar

    private var floatingSaveBar: some View {
        let running = (store.status?.engine.state ?? "stopped") != "stopped"
        return HStack(spacing: 12) {
            Image(systemName: "exclamationmark.circle.fill")
                .foregroundStyle(InklingTheme.warmAmber)
            Text(L10n.s("v02.unsavedBar", lang: lang))
                .font(.system(size: 12.5, weight: .semibold))
            Spacer()
            Button(L10n.s("v02.discard", lang: lang)) {
                store.discardUnsavedEdits()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button(L10n.s("engine.action.saveOnly", lang: lang)) {
                store.saveConfigOnly()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button {
                if running {
                    store.restartEngine(applyDraft: true)
                } else {
                    store.startEngine(applyDraft: true)
                }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: running ? "arrow.clockwise" : "play.fill")
                    Text(L10n.s(running ? "engine.action.saveAndRestart" : "engine.action.saveAndStart", lang: lang))
                        .font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(InklingTheme.brandGradient)
                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            }
            .buttonStyle(.plain)
            .disabled(store.isBusyAction)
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
        .frame(maxWidth: 720)
        .padding(.horizontal, 24)
        .padding(.bottom, 16)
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
                    .font(.system(size: 12.5, weight: .medium))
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
}
