import SwiftUI

struct ObservabilityView: View {
    @ObservedObject var store: ConsoleStore
    @State private var selectedReqId: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("可觀測性與即時遙測")
                            .font(.title2.bold())
                        Text("即時監控 Metal 4 顯存、Prefill / Decode 吞吐量、DFlash 2 接受率與跨協定呼叫追蹤")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        Task {
                            await store.refreshStatus()
                            await store.refreshRequests()
                        }
                    } label: {
                        Label("立即更新", systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                }

                if let warnings = store.status?.warnings, !warnings.isEmpty {
                    ForEach(warnings) { w in
                        HStack {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                            VStack(alignment: .leading) {
                                Text(w.title).font(.callout.bold())
                                Text(w.detail).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                        }
                        .padding(10)
                        .background(Color.orange.opacity(0.12))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                }

                kpiGrid
                sparklineRow
                requestTraceSection
            }
            .padding(20)
        }
    }

    private var kpiGrid: some View {
        let eng = store.status?.engine
        let h = eng?.health
        let st = h?.stats
        let hw = store.status?.hardware
        let totalRam = hw?.ramTotalGb ?? 24.0
        let activeMetal = h?.activeMetalGib ?? 0.0
        let peakMetal = h?.peakMetalGib ?? 0.0

        return LazyVGrid(columns: [GridItem(.adaptive(minimum: 205), spacing: 12)], spacing: 12) {
            kpiCard(
                title: "引擎相位與即時活動",
                value: phaseTitle(eng: eng, health: h),
                sub: h?.activeRequest != nil
                    ? "生成中 \(h!.activeRequest!.generatedTokens) tok (\(h!.activeRequest!.id))"
                    : "累計請求 \(st?.totalRequests ?? 0) · 錯誤 \(st?.errorCount ?? 0)",
                tint: (h?.busy ?? false) ? .orange : (eng?.state == "running" ? .green : .secondary)
            )
            kpiCard(
                title: "Metal 4 GPU 記憶體",
                value: String(format: "%.2f GiB", activeMetal),
                sub: (h?.visionGib ?? 0.0) > 0.0
                    ? String(format: "峰值 %.2f GiB · 權重 %.2f+%.2f+%.2f GiB", peakMetal, h?.weightsGib ?? 0.0, h?.draftGib ?? 0.0, h?.visionGib ?? 0.0)
                    : String(format: "峰值 %.2f GiB · 權重 %.2f+%.2f GiB", peakMetal, h?.weightsGib ?? 0.0, h?.draftGib ?? 0.0),
                tint: activeMetal > totalRam * 0.78 ? .orange : .blue
            )
            kpiCard(
                title: "系統統一記憶體 / 負載",
                value: String(format: "%.1f%%", hw?.ramPct ?? 0.0),
                sub: String(format: "%.1f / %.0f GiB · Load %.2f", hw?.ramUsedGb ?? 0.0, totalRam, hw?.load1m ?? 0.0),
                tint: (hw?.ramPct ?? 0) > 85 ? .red : .teal
            )
            kpiCard(
                title: "Decode 出字速度",
                value: String(format: "%.1f tok/s", st?.lastDecodeTps ?? 0.0),
                sub: String(format: "平均 %.1f tok/s · 總生成 %d tok", st?.avgDecodeTps ?? 0.0, st?.totalCompletionTokens ?? 0),
                tint: .green
            )
            kpiCard(
                title: "Prefill 與首字延遲",
                value: String(format: "%.1f p/s", st?.lastPrefillTps ?? 0.0),
                sub: String(format: "TTFT %.0f ms (均 %.0f ms)", st?.lastTtftMs ?? 0.0, st?.avgTtftMs ?? 0.0),
                tint: .purple
            )
            kpiCard(
                title: "DFlash 2 平均接受 (τ)",
                value: String(format: "%.2f tok/step", st?.avgMeanAcceptLen ?? 0.0),
                sub: String(format: "最近接受率 %.1f%% · 1-tok退回 %d", (st?.lastAcceptRate ?? 0.0) * 100.0, st?.fallback1TokTokens ?? 0),
                tint: .indigo
            )
            if let sc = h?.scheduler {
                let isMulti = (sc.servingMode ?? "solo_turbo") == "multi_user"
                let utilPct = (sc.kvPoolUtilization ?? 0.0) * 100.0
                kpiCard(
                    title: isMulti ? "多人併發排程器（Multi-User）" : "推論排程模式（Solo Turbo）",
                    value: isMulti
                        ? "Batch \(sc.activeBatch ?? 0)/\(sc.maxBatchSize ?? 1) · Q \(sc.queueDepth ?? 0)"
                        : "單人極速 (B=1)",
                    sub: isMulti
                        ? String(format: "KV池 %.0f%% · 去重省 %d · 取消 %d · 搶佔 %d", utilPct, sc.singleFlightSavesTotal ?? 0, sc.cancelledTotal ?? 0, sc.preemptionsTotal ?? 0)
                        : String(format: "排隊 %d · 取消 %d", sc.queueDepth ?? 0, sc.cancelledTotal ?? 0),
                    tint: isMulti ? .mint : .blue
                )
            }
            prefixCacheCard(eng: eng, pc: h?.prefixCache)
        }
    }

    private func prefixCacheCard(eng: EngineStatus?, pc: PrefixCacheStats?) -> some View {
        let hits = pc?.hits ?? 0
        let totalLookups = hits + (pc?.misses ?? 0)
        let rate = totalLookups > 0 ? (Double(hits) / Double(totalLookups) * 100.0) : 0.0
        let memText = String(format: "%.2f / %.1f GiB · 省 %d tok", pc?.memoryGib ?? 0.0, pc?.maxGib ?? 2.0, pc?.savedTokens ?? 0)
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Prefix KV 前綴快取").font(.caption).foregroundStyle(.secondary)
                Spacer()
                if eng?.state == "running" && (pc?.enabled ?? false) {
                    Button("清除快取") {
                        store.clearPrefixCache()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }
            Text(String(format: "%.0f%% (%d 命中)", rate, hits))
                .font(.title3.bold().monospacedDigit())
                .foregroundStyle((pc?.enabled ?? true) ? .cyan : .secondary)
            Text(memText)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.primary.opacity(0.04))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.secondary.opacity(0.16), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private func phaseTitle(eng: EngineStatus?, health: EngineHealth?) -> String {
        guard let eng else { return "未連線" }
        if eng.state == "stopped" { return "IDLE · 已停止" }
        if eng.state == "starting" { return "LOADING" }
        return (health?.currentPhase ?? "idle").uppercased()
    }

    private func kpiCard(title: String, value: String, sub: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.bold().monospacedDigit()).foregroundStyle(tint)
            Text(sub).font(.caption2.monospacedDigit()).foregroundStyle(.secondary).lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.primary.opacity(0.04))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.secondary.opacity(0.16), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private var sparklineRow: some View {
        let series = store.status?.telemetrySeries ?? []
        let tpsVals = series.map(\.decodeTps)
        let memVals = series.map(\.activeMetalGib)
        return HStack(spacing: 12) {
            sparklineCard(title: "Decode 吞吐趨勢 (tok/s)", values: tpsVals, color: .green, unit: "tok/s")
            sparklineCard(title: "Metal Active 記憶體 (GiB)", values: memVals, color: .blue, unit: "GiB")
        }
    }

    private func sparklineCard(title: String, values: [Double], color: Color, unit: String) -> some View {
        let latest = values.last ?? 0.0
        let maxV = max(values.max() ?? 1.0, 0.01)
        return GroupBox {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(title).font(.caption.weight(.semibold))
                    Spacer()
                    Text(String(format: "%.2f %@", latest, unit))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(color)
                }
                Canvas { ctx, size in
                    guard values.count >= 2 else { return }
                    let w = size.width
                    let h = size.height
                    var path = Path()
                    var fill = Path()
                    for (idx, v) in values.enumerated() {
                        let x = w * CGFloat(idx) / CGFloat(values.count - 1)
                        let y = h - (CGFloat(v / maxV) * (h - 8)) - 4
                        if idx == 0 {
                            path.move(to: CGPoint(x: x, y: y))
                            fill.move(to: CGPoint(x: x, y: h))
                            fill.addLine(to: CGPoint(x: x, y: y))
                        } else {
                            path.addLine(to: CGPoint(x: x, y: y))
                            fill.addLine(to: CGPoint(x: x, y: y))
                        }
                    }
                    fill.addLine(to: CGPoint(x: w, y: h))
                    fill.closeSubpath()
                    ctx.fill(fill, with: .color(color.opacity(0.14)))
                    ctx.stroke(path, with: .color(color), lineWidth: 1.8)
                }
                .frame(height: 62)
            }
        }
    }

    private var requestTraceSection: some View {
        GroupBox("最近外部請求追蹤（Magpie / OpenAI / Anthropic / Ollama · 最近 100 筆）") {
            if store.requests.isEmpty {
                Text("尚無請求紀錄。透過 Agent / Magpie 呼叫 :\(store.status?.gateway.port ?? 11435) 後即會即時顯示於此。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, minHeight: 70)
            } else {
                VStack(spacing: 6) {
                    ForEach(store.requests) { item in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 10) {
                                Text(item.protocolName)
                                    .font(.caption2.monospaced().bold())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.accentColor.opacity(0.15))
                                    .clipShape(Capsule())
                                Text(item.clientIp)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                Text("effort=\(item.reasoningEffort)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                Spacer()
                                if let cached = item.cachedPromptTokens, cached > 0 {
                                    Text("KV命中 \(cached)")
                                        .font(.caption2.monospaced().bold())
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 2)
                                        .background(Color.cyan.opacity(0.18))
                                        .foregroundStyle(.cyan)
                                        .clipShape(Capsule())
                                }
                                Text("in \(item.promptTokens) / out \(item.completionTokens)")
                                    .font(.caption.monospacedDigit())
                                Text(String(format: "%.1f tok/s", item.decodeTps))
                                    .font(.caption.monospacedDigit().bold())
                                    .foregroundStyle(.green)
                                if let tau = item.meanAcceptLen, tau > 0 {
                                    Text(String(format: "τ=%.2f", tau))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.indigo)
                                }
                                Text("\(item.status)")
                                    .font(.caption2.monospaced().bold())
                                    .foregroundStyle(item.status == 200 ? .green : .red)
                            }
                            if !item.error.isEmpty {
                                Text(item.error)
                                    .font(.caption2)
                                    .foregroundStyle(.red)
                            }
                        }
                        .padding(8)
                        .background(Color.primary.opacity(0.03))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .onTapGesture {
                            selectedReqId = (selectedReqId == item.id ? nil : item.id)
                        }
                        if selectedReqId == item.id {
                            Text("id=\(item.id) · model=\(item.model) · finish=\(item.finishReason) · TTFT=\(String(format: "%.0f", item.ttftMs))ms · total=\(String(format: "%.0f", item.durationMs))ms")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 8)
                        }
                    }
                }
                .padding(.top, 4)
            }
        }
    }
}
