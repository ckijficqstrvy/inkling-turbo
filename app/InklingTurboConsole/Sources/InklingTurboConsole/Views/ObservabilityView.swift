// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct ObservabilityView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore
    @State private var selectedReqId: String?
    private var lang: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerSection

                if let warnings = store.status?.warnings, !warnings.isEmpty {
                    ForEach(warnings) { w in
                        HStack(spacing: 10) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.system(size: 16))
                                .foregroundStyle(InklingTheme.warmAmber)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(w.title).font(.callout.bold())
                                Text(w.detail).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                        }
                        .padding(12)
                        .background(InklingTheme.warmAmber.opacity(0.11))
                        .overlay(
                            RoundedRectangle(cornerRadius: 11, style: .continuous)
                                .stroke(InklingTheme.warmAmber.opacity(0.32), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                    }
                }

                liveHeroTelemetryStrip
                sparklineRow
                kpiGrid
                requestTraceSection
            }
            .padding(.horizontal, 24)
            .padding(.top, 26)
            .padding(.bottom, 24)
            .frame(maxWidth: 1020)
            .frame(maxWidth: .infinity)
        }
    }

    // MARK: - Header

    private var headerSection: some View {
        let eng = store.status?.engine
        let h = eng?.health
        let isRunning = eng?.state == "running"
        let isBusy = h?.busy ?? false
        let phaseBadge = phaseTitle(eng: eng, health: h)
        let badgeTint: Color = isBusy ? InklingTheme.warmAmber : (isRunning ? InklingTheme.liveGreen : .secondary)

        return PageHeaderBar(
            title: L10n.s("obs.title", lang: lang),
            subtitle: L10n.s("obs.subtitle", lang: lang),
            badge: phaseBadge,
            badgeColor: badgeTint
        ) {
            Button {
                Task {
                    await store.refreshStatus()
                    await store.refreshRequests()
                }
            } label: {
                Label(L10n.s("obs.refreshNow", lang: lang), systemImage: "arrow.clockwise")
                    .font(.caption.weight(.semibold))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
    }

    // MARK: - Live Hero Telemetry Strip (3 Ring Gauges + Key Live Counters)

    private var liveHeroTelemetryStrip: some View {
        let eng = store.status?.engine
        let h = eng?.health
        let st = h?.stats
        let hw = store.status?.hardware
        let pc = h?.prefixCache
        let totalRam = max(1.0, hw?.ramTotalGb ?? 24.0)
        let activeMetal = h?.activeMetalGib ?? 0.0
        let metalProgress = activeMetal / totalRam
        let sysProgress = (hw?.ramPct ?? 0.0) / 100.0
        let hits = pc?.hits ?? 0
        let totalLookups = hits + (pc?.misses ?? 0)
        let kvRate = totalLookups > 0 ? (Double(hits) / Double(totalLookups)) : 0.0

        return SurfaceCard(
            title: L10n.s("v02.obs.liveHero", lang: lang),
            subtitle: hw.map { "\($0.gpuName) · \(Int($0.ramTotalGb)) GB Unified Memory" },
            icon: "waveform.path.ecg",
            tint: InklingTheme.brandPrimary,
            padding: 16
        ) {
            HStack(spacing: 20) {
                HStack(spacing: 16) {
                    MetricRingGauge(
                        progress: metalProgress,
                        valueText: String(format: "%.1fG", activeMetal),
                        labelText: L10n.s("v02.obs.metalRing", lang: lang),
                        tint: metalProgress > 0.78 ? InklingTheme.warmAmber : InklingTheme.brandPrimary,
                        size: 74
                    )
                    MetricRingGauge(
                        progress: sysProgress,
                        valueText: String(format: "%.0f%%", hw?.ramPct ?? 0.0),
                        labelText: L10n.s("v02.obs.sysRing", lang: lang),
                        tint: (hw?.ramPct ?? 0.0) > 85 ? .red : InklingTheme.brandSecondary,
                        size: 74
                    )
                    MetricRingGauge(
                        progress: kvRate,
                        valueText: String(format: "%.0f%%", kvRate * 100.0),
                        labelText: L10n.s("v02.obs.kvRing", lang: lang),
                        tint: InklingTheme.crispCyan,
                        size: 74
                    )
                }

                Divider().frame(height: 58)

                HStack(spacing: 14) {
                    heroMetricTile(
                        label: L10n.s("obs.decode.title", lang: lang),
                        value: String(format: "%.1f", st?.lastDecodeTps ?? 0.0),
                        unit: "tok/s",
                        sub: String(format: "avg %.1f", st?.avgDecodeTps ?? 0.0),
                        tint: InklingTheme.liveGreen
                    )
                    heroMetricTile(
                        label: L10n.s("obs.prefill.title", lang: lang),
                        value: String(format: "%.0f", st?.lastPrefillTps ?? 0.0),
                        unit: "p/s",
                        sub: String(format: "TTFT %.0fms", st?.lastTtftMs ?? 0.0),
                        tint: InklingTheme.vividPurple
                    )
                    heroMetricTile(
                        label: L10n.s("obs.draft.title", lang: lang),
                        value: String(format: "%.2f", st?.avgMeanAcceptLen ?? 0.0),
                        unit: "tok/step",
                        sub: String(format: "%.0f%% accept", (st?.lastAcceptRate ?? 0.0) * 100.0),
                        tint: InklingTheme.brandPrimary
                    )
                }
                .frame(maxWidth: .infinity)
            }
        }
    }

    private func heroMetricTile(label: String, value: String, unit: String, sub: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption2.weight(.medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value)
                    .font(.system(size: 22, weight: .bold, design: .rounded).monospacedDigit())
                    .foregroundStyle(tint)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
                Text(unit)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            Text(sub)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(InklingTheme.cardElevatedFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(tint.opacity(0.22), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    // MARK: - Smooth Gradient Area Sparklines

    private var sparklineRow: some View {
        let series = store.status?.telemetrySeries ?? []
        let tpsVals = series.map(\.decodeTps)
        let memVals = series.map(\.activeMetalGib)
        return HStack(spacing: 14) {
            sparklineCard(
                title: L10n.s("obs.chart.tps", lang: lang),
                icon: "bolt.fill",
                values: tpsVals,
                color: InklingTheme.liveGreen,
                unit: "tok/s"
            )
            sparklineCard(
                title: L10n.s("obs.chart.mem", lang: lang),
                icon: "memorychip",
                values: memVals,
                color: InklingTheme.brandPrimary,
                unit: "GiB"
            )
        }
    }

    private func sparklineCard(title: String, icon: String, values: [Double], color: Color, unit: String) -> some View {
        let latest = values.last ?? 0.0
        let rawMin = values.min() ?? 0.0
        let rawMax = values.max() ?? 1.0
        let span = max(rawMax - rawMin, max(rawMax * 0.14, 0.01))
        let lo = max(0.0, rawMin - span * 0.15)
        let hi = max(lo + 0.01, rawMax + span * 0.15)

        return SurfaceCard(padding: 14) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: icon)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(color)
                    Text(title)
                        .font(.caption.weight(.semibold))
                    Spacer()
                    Text(String(format: "%.2f %@", latest, unit))
                        .font(.callout.weight(.bold).monospacedDigit())
                        .foregroundStyle(color)
                }

                Canvas { ctx, size in
                    let w = size.width
                    let h = size.height

                    // Subtle horizontal dashed gridlines
                    for frac in [0.25, 0.5, 0.75] {
                        let y = h * CGFloat(frac)
                        var grid = Path()
                        grid.move(to: CGPoint(x: 0, y: y))
                        grid.addLine(to: CGPoint(x: w, y: y))
                        ctx.stroke(
                            grid,
                            with: .color(Color.secondary.opacity(0.14)),
                            style: StrokeStyle(lineWidth: 0.75, dash: [3, 4])
                        )
                    }

                    guard values.count >= 2 else { return }
                    var pts: [CGPoint] = []
                    pts.reserveCapacity(values.count)
                    for (idx, v) in values.enumerated() {
                        let x = w * CGFloat(idx) / CGFloat(values.count - 1)
                        let norm = (v - lo) / (hi - lo)
                        let y = h - (CGFloat(max(0.0, min(1.0, norm))) * (h - 14)) - 7
                        pts.append(CGPoint(x: x, y: y))
                    }

                    var linePath = Path()
                    linePath.move(to: pts[0])
                    for i in 1..<pts.count {
                        let prev = pts[i - 1]
                        let curr = pts[i]
                        let midX = (prev.x + curr.x) / 2.0
                        linePath.addCurve(
                            to: curr,
                            control1: CGPoint(x: midX, y: prev.y),
                            control2: CGPoint(x: midX, y: curr.y)
                        )
                    }

                    var areaPath = linePath
                    areaPath.addLine(to: CGPoint(x: w, y: h))
                    areaPath.addLine(to: CGPoint(x: 0, y: h))
                    areaPath.closeSubpath()

                    ctx.fill(
                        areaPath,
                        with: .linearGradient(
                            Gradient(colors: [color.opacity(0.28), color.opacity(0.02)]),
                            startPoint: CGPoint(x: 0, y: 0),
                            endPoint: CGPoint(x: 0, y: h)
                        )
                    )
                    ctx.stroke(
                        linePath,
                        with: .color(color),
                        style: StrokeStyle(lineWidth: 2.0, lineCap: .round, lineJoin: .round)
                    )

                    if let last = pts.last {
                        let halo = CGRect(x: last.x - 5.5, y: last.y - 5.5, width: 11, height: 11)
                        ctx.fill(Path(ellipseIn: halo), with: .color(color.opacity(0.28)))
                        let dot = CGRect(x: last.x - 3, y: last.y - 3, width: 6, height: 6)
                        ctx.fill(Path(ellipseIn: dot), with: .color(color))
                    }
                }
                .frame(height: 78)

                HStack {
                    Text(String(format: "min %.2f", rawMin))
                    Spacer()
                    Text(String(format: "max %.2f %@", rawMax, unit))
                }
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.tertiary)
            }
        }
    }

    // MARK: - Detailed KPI Cards

    private var kpiGrid: some View {
        let eng = store.status?.engine
        let h = eng?.health
        let st = h?.stats
        let hw = store.status?.hardware
        let totalRam = hw?.ramTotalGb ?? 24.0
        let activeMetal = h?.activeMetalGib ?? 0.0
        let peakMetal = h?.peakMetalGib ?? 0.0

        return LazyVGrid(columns: [GridItem(.adaptive(minimum: 225), spacing: 12)], spacing: 12) {
            kpiCard(
                title: L10n.s("obs.phase.title", lang: lang),
                icon: "cpu",
                value: phaseTitle(eng: eng, health: h),
                sub: h?.activeRequest != nil
                    ? String(format: L10n.s("obs.phase.gen", lang: lang), h!.activeRequest!.generatedTokens, h!.activeRequest!.id)
                    : String(format: L10n.s("obs.phase.total", lang: lang), st?.totalRequests ?? 0, st?.errorCount ?? 0),
                tint: (h?.busy ?? false) ? InklingTheme.warmAmber : (eng?.state == "running" ? InklingTheme.liveGreen : .secondary)
            )
            kpiCard(
                title: L10n.s("obs.mem.title", lang: lang),
                icon: "memorychip",
                value: String(format: "%.2f GiB", activeMetal),
                sub: (h?.visionGib ?? 0.0) > 0.0
                    ? String(format: L10n.s("obs.mem.subVision", lang: lang), peakMetal, h?.weightsGib ?? 0.0, h?.draftGib ?? 0.0, h?.visionGib ?? 0.0)
                    : String(format: L10n.s("obs.mem.sub", lang: lang), peakMetal, h?.weightsGib ?? 0.0, h?.draftGib ?? 0.0),
                tint: activeMetal > totalRam * 0.78 ? InklingTheme.warmAmber : InklingTheme.brandPrimary
            )
            kpiCard(
                title: L10n.s("obs.sys.title", lang: lang),
                icon: "gauge.with.dots.needle.67percent",
                value: String(format: "%.1f%%", hw?.ramPct ?? 0.0),
                sub: String(format: "%.1f / %.0f GiB · Load %.2f", hw?.ramUsedGb ?? 0.0, totalRam, hw?.load1m ?? 0.0),
                tint: (hw?.ramPct ?? 0) > 85 ? .red : InklingTheme.brandSecondary
            )
            kpiCard(
                title: L10n.s("obs.decode.title", lang: lang),
                icon: "bolt.fill",
                value: String(format: "%.1f tok/s", st?.lastDecodeTps ?? 0.0),
                sub: String(format: L10n.s("obs.decode.sub", lang: lang), st?.avgDecodeTps ?? 0.0, st?.totalCompletionTokens ?? 0),
                tint: InklingTheme.liveGreen
            )
            kpiCard(
                title: L10n.s("obs.prefill.title", lang: lang),
                icon: "text.alignleft",
                value: String(format: "%.1f p/s", st?.lastPrefillTps ?? 0.0),
                sub: String(format: L10n.s("obs.prefill.sub", lang: lang), st?.lastTtftMs ?? 0.0, st?.avgTtftMs ?? 0.0),
                tint: InklingTheme.vividPurple
            )
            kpiCard(
                title: L10n.s("obs.draft.title", lang: lang),
                icon: "sparkles",
                value: String(format: "%.2f tok/step", st?.avgMeanAcceptLen ?? 0.0),
                sub: String(format: L10n.s("obs.draft.sub", lang: lang), (st?.lastAcceptRate ?? 0.0) * 100.0, st?.fallback1TokTokens ?? 0),
                tint: InklingTheme.brandPrimary
            )
            if let sc = h?.scheduler {
                let isMulti = (sc.servingMode ?? "solo_turbo") == "multi_user"
                let utilPct = (sc.kvPoolUtilization ?? 0.0) * 100.0
                kpiCard(
                    title: L10n.s(isMulti ? "obs.sched.multi" : "obs.sched.solo", lang: lang),
                    icon: isMulti ? "person.3.sequence.fill" : "bolt.horizontal.fill",
                    value: isMulti
                        ? "Batch \(sc.activeBatch ?? 0)/\(sc.maxBatchSize ?? 1) · Q \(sc.queueDepth ?? 0)"
                        : L10n.s("obs.sched.soloVal", lang: lang),
                    sub: isMulti
                        ? String(format: L10n.s("obs.sched.multiSub", lang: lang), utilPct, sc.singleFlightSavesTotal ?? 0, sc.cancelledTotal ?? 0, sc.preemptionsTotal ?? 0)
                        : String(format: L10n.s("obs.sched.soloSub", lang: lang), sc.queueDepth ?? 0, sc.cancelledTotal ?? 0),
                    tint: isMulti ? InklingTheme.brandSecondary : InklingTheme.brandPrimary
                )
            }
            prefixCacheCard(eng: eng, pc: h?.prefixCache)
        }
    }

    private func kpiCard(title: String, icon: String, value: String, sub: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(tint)
                Text(title)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Text(value)
                .font(.system(size: 18, weight: .bold, design: .rounded).monospacedDigit())
                .foregroundStyle(tint)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text(sub)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(13)
        .background(InklingTheme.cardFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    private func prefixCacheCard(eng: EngineStatus?, pc: PrefixCacheStats?) -> some View {
        let hits = pc?.hits ?? 0
        let totalLookups = hits + (pc?.misses ?? 0)
        let rate = totalLookups > 0 ? (Double(hits) / Double(totalLookups) * 100.0) : 0.0
        let memText = String(format: L10n.s("obs.prefix.mem", lang: lang), pc?.memoryGib ?? 0.0, pc?.maxGib ?? 2.0, pc?.savedTokens ?? 0)

        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                HStack(spacing: 6) {
                    Image(systemName: "externaldrive.badge.checkmark")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(InklingTheme.crispCyan)
                    Text(L10n.s("obs.prefix.title", lang: lang))
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                }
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
                .font(.system(size: 18, weight: .bold, design: .rounded).monospacedDigit())
                .foregroundStyle((pc?.enabled ?? true) ? InklingTheme.crispCyan : .secondary)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text(memText)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(13)
        .background(InklingTheme.cardFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    // MARK: - Request Trace Timeline

    private var requestTraceSection: some View {
        SurfaceCard(
            title: L10n.s("obs.traces.title", lang: lang),
            icon: "list.bullet.rectangle.portrait",
            tint: InklingTheme.brandSecondary
        ) {
            if store.requests.isEmpty {
                HStack(spacing: 10) {
                    Image(systemName: "waveform")
                        .font(.title3)
                        .foregroundStyle(.tertiary)
                    Text(String(format: L10n.s("obs.traces.empty", lang: lang), store.status?.gateway.port ?? 11435))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, minHeight: 74)
            } else {
                VStack(spacing: 7) {
                    ForEach(store.requests) { item in
                        let isSelected = selectedReqId == item.id
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                StatusPill(text: item.protocolName, color: InklingTheme.brandPrimary, monospaced: true)
                                Text(item.clientIp)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                Text("effort=\(item.reasoningEffort)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                Spacer()
                                if let cached = item.cachedPromptTokens, cached > 0 {
                                    StatusPill(
                                        text: String(format: L10n.s("obs.traces.kvHit", lang: lang), cached),
                                        color: InklingTheme.crispCyan,
                                        monospaced: true
                                    )
                                }
                                Text(String(format: "in %d / out %d", item.promptTokens, item.completionTokens))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                                Text(String(format: "%.1f tok/s", item.decodeTps))
                                    .font(.caption.monospacedDigit().bold())
                                    .foregroundStyle(InklingTheme.liveGreen)
                                if let tau = item.meanAcceptLen, tau > 0 {
                                    Text(String(format: "τ=%.2f", tau))
                                        .font(.caption2.monospacedDigit().weight(.semibold))
                                        .foregroundStyle(InklingTheme.vividPurple)
                                }
                                Text("\(item.status)")
                                    .font(.caption2.monospaced().bold())
                                    .foregroundStyle(item.status == 200 ? InklingTheme.liveGreen : .red)
                                Image(systemName: isSelected ? "chevron.up" : "chevron.down")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.tertiary)
                            }
                            if !item.error.isEmpty {
                                Text(item.error)
                                    .font(.caption2)
                                    .foregroundStyle(.red)
                            }
                            if isSelected {
                                Text("id=\(item.id) · model=\(item.model) · finish=\(item.finishReason) · TTFT=\(String(format: "%.0f", item.ttftMs))ms · total=\(String(format: "%.0f", item.durationMs))ms")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                                    .padding(.top, 2)
                            }
                        }
                        .padding(.horizontal, 11)
                        .padding(.vertical, 9)
                        .background(isSelected ? InklingTheme.brandPrimary.opacity(0.08) : InklingTheme.cardElevatedFill(scheme))
                        .overlay(
                            RoundedRectangle(cornerRadius: 9, style: .continuous)
                                .stroke(isSelected ? InklingTheme.brandPrimary.opacity(0.32) : InklingTheme.cardBorder(scheme), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                        .contentShape(Rectangle())
                        .onTapGesture {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                selectedReqId = isSelected ? nil : item.id
                            }
                        }
                    }
                }
            }
        }
    }

    private func phaseTitle(eng: EngineStatus?, health: EngineHealth?) -> String {
        guard let eng else { return L10n.s("obs.phase.offline", lang: lang) }
        if eng.state == "stopped" { return L10n.s("obs.phase.stopped", lang: lang) }
        if eng.state == "starting" { return "LOADING" }
        return (health?.currentPhase ?? "idle").uppercased()
    }
}
