// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct ObservabilityView: View {
    @ObservedObject var store: ConsoleStore
    @State private var selectedReqId: String?
    private var lang: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(L10n.s("obs.title", lang: lang))
                            .font(.title2.bold())
                        Text(L10n.s("obs.subtitle", lang: lang))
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
                        Label(L10n.s("obs.refreshNow", lang: lang), systemImage: "arrow.clockwise")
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

        return LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 12)], spacing: 12) {
            kpiCard(
                title: L10n.s("obs.phase.title", lang: lang),
                value: phaseTitle(eng: eng, health: h),
                sub: h?.activeRequest != nil
                    ? String(format: L10n.s("obs.phase.gen", lang: lang), h!.activeRequest!.generatedTokens, h!.activeRequest!.id)
                    : String(format: L10n.s("obs.phase.total", lang: lang), st?.totalRequests ?? 0, st?.errorCount ?? 0),
                tint: (h?.busy ?? false) ? .orange : (eng?.state == "running" ? .green : .secondary)
            )
            kpiCard(
                title: L10n.s("obs.mem.title", lang: lang),
                value: String(format: "%.2f GiB", activeMetal),
                sub: (h?.visionGib ?? 0.0) > 0.0
                    ? String(format: L10n.s("obs.mem.subVision", lang: lang), peakMetal, h?.weightsGib ?? 0.0, h?.draftGib ?? 0.0, h?.visionGib ?? 0.0)
                    : String(format: L10n.s("obs.mem.sub", lang: lang), peakMetal, h?.weightsGib ?? 0.0, h?.draftGib ?? 0.0),
                tint: activeMetal > totalRam * 0.78 ? .orange : .blue
            )
            kpiCard(
                title: L10n.s("obs.sys.title", lang: lang),
                value: String(format: "%.1f%%", hw?.ramPct ?? 0.0),
                sub: String(format: "%.1f / %.0f GiB · Load %.2f", hw?.ramUsedGb ?? 0.0, totalRam, hw?.load1m ?? 0.0),
                tint: (hw?.ramPct ?? 0) > 85 ? .red : .teal
            )
            kpiCard(
                title: L10n.s("obs.decode.title", lang: lang),
                value: String(format: "%.1f tok/s", st?.lastDecodeTps ?? 0.0),
                sub: String(format: L10n.s("obs.decode.sub", lang: lang), st?.avgDecodeTps ?? 0.0, st?.totalCompletionTokens ?? 0),
                tint: .green
            )
            kpiCard(
                title: L10n.s("obs.prefill.title", lang: lang),
                value: String(format: "%.1f p/s", st?.lastPrefillTps ?? 0.0),
                sub: String(format: L10n.s("obs.prefill.sub", lang: lang), st?.lastTtftMs ?? 0.0, st?.avgTtftMs ?? 0.0),
                tint: .purple
            )
            kpiCard(
                title: L10n.s("obs.draft.title", lang: lang),
                value: String(format: "%.2f tok/step", st?.avgMeanAcceptLen ?? 0.0),
                sub: String(format: L10n.s("obs.draft.sub", lang: lang), (st?.lastAcceptRate ?? 0.0) * 100.0, st?.fallback1TokTokens ?? 0),
                tint: .indigo
            )
            if let sc = h?.scheduler {
                let isMulti = (sc.servingMode ?? "solo_turbo") == "multi_user"
                let utilPct = (sc.kvPoolUtilization ?? 0.0) * 100.0
                kpiCard(
                    title: L10n.s(isMulti ? "obs.sched.multi" : "obs.sched.solo", lang: lang),
                    value: isMulti
                        ? "Batch \(sc.activeBatch ?? 0)/\(sc.maxBatchSize ?? 1) · Q \(sc.queueDepth ?? 0)"
                        : L10n.s("obs.sched.soloVal", lang: lang),
                    sub: isMulti
                        ? String(format: L10n.s("obs.sched.multiSub", lang: lang), utilPct, sc.singleFlightSavesTotal ?? 0, sc.cancelledTotal ?? 0, sc.preemptionsTotal ?? 0)
                        : String(format: L10n.s("obs.sched.soloSub", lang: lang), sc.queueDepth ?? 0, sc.cancelledTotal ?? 0),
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
        let memText = String(format: L10n.s("obs.prefix.mem", lang: lang), pc?.memoryGib ?? 0.0, pc?.maxGib ?? 2.0, pc?.savedTokens ?? 0)
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L10n.s("obs.prefix.title", lang: lang)).font(.caption).foregroundStyle(.secondary)
                Spacer()
                if eng?.state == "running" && (pc?.enabled ?? false) {
                    Button(L10n.s("obs.prefix.clear", lang: lang)) {
                        store.clearPrefixCache()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }
            Text(String(format: L10n.s("obs.prefix.rate", lang: lang), rate, hits))
                .font(.title3.bold().monospacedDigit())
                .foregroundStyle((pc?.enabled ?? true) ? .cyan : .secondary)
            Text(memText)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.primary.opacity(0.04))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.secondary.opacity(0.16), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private func phaseTitle(eng: EngineStatus?, health: EngineHealth?) -> String {
        guard let eng else { return L10n.s("obs.phase.offline", lang: lang) }
        if eng.state == "stopped" { return L10n.s("obs.phase.stopped", lang: lang) }
        if eng.state == "starting" { return "LOADING" }
        return (health?.currentPhase ?? "idle").uppercased()
    }

    private func kpiCard(title: String, value: String, sub: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.bold().monospacedDigit()).foregroundStyle(tint)
            Text(sub)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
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
            sparklineCard(title: L10n.s("obs.chart.tps", lang: lang), values: tpsVals, color: .green, unit: "tok/s")
            sparklineCard(title: L10n.s("obs.chart.mem", lang: lang), values: memVals, color: .blue, unit: "GiB")
        }
    }

    private func sparklineCard(title: String, values: [Double], color: Color, unit: String) -> some View {
        let latest = values.last ?? 0.0
        let rawMin = values.min() ?? 0.0
        let rawMax = values.max() ?? 1.0
        let span = max(rawMax - rawMin, max(rawMax * 0.12, 0.01))
        let lo = max(0.0, rawMin - span * 0.15)
        let hi = max(lo + 0.01, rawMax + span * 0.15)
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
                        let norm = (v - lo) / (hi - lo)
                        let y = h - (CGFloat(max(0.0, min(1.0, norm))) * (h - 8)) - 4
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
        GroupBox(L10n.s("obs.traces.title", lang: lang)) {
            if store.requests.isEmpty {
                Text(String(format: L10n.s("obs.traces.empty", lang: lang), store.status?.gateway.port ?? 11435))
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
                                    Text(String(format: L10n.s("obs.traces.kvHit", lang: lang), cached))
                                        .font(.caption2.monospaced().bold())
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 2)
                                        .background(Color.cyan.opacity(0.18))
                                        .foregroundStyle(.cyan)
                                        .clipShape(Capsule())
                                }
                                Text(String(format: "in %d / out %d", item.promptTokens, item.completionTokens))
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
