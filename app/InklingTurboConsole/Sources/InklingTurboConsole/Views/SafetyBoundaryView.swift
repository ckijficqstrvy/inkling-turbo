// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct SafetyBoundaryView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var agent: AgentStore
    let language: AppLanguage
    @State private var draftCfg: SafetyBoundaryConfigModel?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                PageHeaderBar(
                    title: L10n.s("safety.title", lang: language),
                    subtitle: L10n.s("safety.subtitle", lang: language),
                    badge: (draftCfg?.approvalMode ?? agent.safetyStatus?.config.approvalMode ?? "manual").uppercased(),
                    badgeColor: (draftCfg?.approvalMode == "turbo") ? InklingTheme.warmAmber : InklingTheme.liveGreen
                ) {
                    Button {
                        Task { await agent.refreshSafety() }
                    } label: {
                        Label(L10n.s("common.refresh", lang: language), systemImage: "arrow.clockwise")
                            .font(.caption.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                // Red-Team Scorecard (auto-visible whenever a test run finishes)
                if let rt = agent.redTeamReport {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Image(systemName: rt.ok ? "checkmark.shield.fill" : "exclamationmark.shield.fill")
                                .foregroundStyle(rt.ok ? .green : .red)
                            Text(String(format: L10n.s("safety.redteam.report", lang: language), rt.passed, rt.total, rt.score))
                                .font(.callout.bold())
                            Spacer()
                            Button(L10n.s("common.collapse", lang: language)) { agent.redTeamReport = nil }
                                .buttonStyle(.borderless)
                                .font(.caption)
                        }
                        ForEach(rt.vectors) { v in
                            HStack(spacing: 8) {
                                Image(systemName: v.passed ? "checkmark.circle.fill" : "xmark.octagon.fill")
                                    .foregroundStyle(v.passed ? .green : .red)
                                Text(v.name).font(.caption.weight(.medium))
                                Spacer()
                                Text("\(v.actual.uppercased()) · \(v.risk)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    .padding(12)
                    .background(Color.green.opacity(0.08))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.green.opacity(0.3), lineWidth: 1))
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }

                // Pending Approvals Queue (Layer 1 — urgent user actions)
                if !agent.pendingApprovals.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(String(format: L10n.s("safety.pending", lang: language), agent.pendingApprovals.count))
                            .font(.headline)
                            .foregroundStyle(.orange)
                        ForEach(agent.pendingApprovals) { apr in
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text("[\(apr.risk)] \(apr.tool)").font(.callout.bold())
                                    Spacer()
                                    Button(L10n.s("safety.deny", lang: language)) { agent.resolveApproval(id: apr.approvalId, approved: false) }
                                        .buttonStyle(.bordered)
                                        .tint(.red)
                                    Button(L10n.s("safety.allowOnce", lang: language)) { agent.resolveApproval(id: apr.approvalId, approved: true) }
                                        .buttonStyle(.borderedProminent)
                                        .tint(.orange)
                                }
                                Text(apr.summary).font(.caption).foregroundStyle(.secondary)
                                Text(apr.argsPreview)
                                    .font(.caption2.monospaced())
                                    .padding(6)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(Color.black.opacity(0.15))
                                    .clipShape(RoundedRectangle(cornerRadius: 6))
                            }
                            .padding(10)
                            .background(Color.orange.opacity(0.12))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }

                // === Layer 1: Everyday Approval Mode & Sandbox ===
                if let cfg = Binding($draftCfg) {
                    SurfaceCard(
                        title: L10n.s("safety.l1.mode.group", lang: language),
                        icon: "shield.lefthalf.filled",
                        tint: InklingTheme.brandPrimary
                    ) {
                        VStack(alignment: .leading, spacing: 12) {
                            Picker("", selection: cfg.approvalMode) {
                                Text(L10n.s("safety.mode.manual", lang: language)).tag("manual")
                                Text(L10n.s("safety.mode.auto", lang: language)).tag("auto")
                                Text(L10n.s("safety.mode.turbo", lang: language)).tag("turbo")
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .onChange(of: cfg.wrappedValue.approvalMode) { _, _ in
                                agent.updateSafetyConfig(cfg.wrappedValue)
                            }

                            Text(
                                cfg.wrappedValue.approvalMode == "turbo"
                                    ? L10n.s("safety.mode.turboDesc", lang: language)
                                    : (cfg.wrappedValue.approvalMode == "auto"
                                        ? L10n.s("safety.mode.autoDesc", lang: language)
                                        : L10n.s("safety.mode.manualDesc", lang: language))
                            )
                            .font(.caption)
                            .foregroundStyle(.secondary)

                            Divider()

                            VStack(alignment: .leading, spacing: 8) {
                                HStack {
                                    Toggle(L10n.s("safety.sandbox.toggle", lang: language), isOn: cfg.sandboxMode)
                                        .font(.callout.weight(.semibold))
                                        .onChange(of: cfg.wrappedValue.sandboxMode) { _, _ in
                                            agent.updateSafetyConfig(cfg.wrappedValue)
                                        }
                                    Spacer()
                                    Button {
                                        if let chosen = agent.pickSandboxDirectory() {
                                            cfg.wrappedValue.sandboxDir = chosen
                                            cfg.wrappedValue.sandboxMode = true
                                            agent.updateSafetyConfig(cfg.wrappedValue)
                                        }
                                    } label: {
                                        Label(L10n.s("safety.sandbox.pick", lang: language), systemImage: "folder.badge.gearshape")
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                }
                                HStack(spacing: 6) {
                                    Text(L10n.s("safety.sandbox.label", lang: language)).font(.caption).foregroundStyle(.secondary)
                                    Text(cfg.wrappedValue.sandboxDir.isEmpty ? L10n.s("safety.sandbox.unset", lang: language) : cfg.wrappedValue.sandboxDir)
                                        .font(.caption.monospaced())
                                        .foregroundStyle(cfg.wrappedValue.sandboxMode ? Color.accentColor : .secondary)
                                        .textSelection(.enabled)
                                }
                            }
                            .padding(10)
                            .background(cfg.wrappedValue.sandboxMode ? Color.accentColor.opacity(0.08) : Color.primary.opacity(0.03))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                        .padding(.top, 4)
                    }
                }

                // Slim KPI Summary Row (Layer 1 at-a-glance status)
                if let c = agent.safetyStatus?.counters {
                    HStack(spacing: 10) {
                        kpiTile(L10n.s("safety.kpi.total", lang: language), c.total, .primary)
                        kpiTile(L10n.s("safety.kpi.allowed", lang: language), c.allowed, c.allowed > 0 ? .green : .secondary)
                        kpiTile(L10n.s("safety.kpi.approved", lang: language), c.approved, c.approved > 0 ? .blue : .secondary)
                        kpiTile(L10n.s("safety.kpi.denied", lang: language), c.denied, c.denied > 0 ? .orange : .secondary)
                        kpiTile(L10n.s("safety.kpi.blocked", lang: language), c.blocked, c.blocked > 0 ? .red : .secondary)
                        kpiTile(L10n.s("safety.kpi.dlp", lang: language), c.secretRedactions, c.secretRedactions > 0 ? .red : .secondary)
                    }
                }

                // === Layer 2: Collapsible Granular Rules & Audit Log ===
                if let cfg = Binding($draftCfg) {
                    let enabledCount = [
                        cfg.wrappedValue.enforceWorkspaceWrite,
                        cfg.wrappedValue.requireApprovalForMedium,
                        cfg.wrappedValue.autoApproveReadonlyCmds,
                        cfg.wrappedValue.autoApproveBenignWorkspaceDocs,
                        cfg.wrappedValue.blockCriticalWithoutOverride,
                    ].filter { $0 }.count

                    SettingsDisclosureCard(
                        title: L10n.s("safety.rules.title", lang: language),
                        icon: "checklist",
                        summary: String(format: L10n.s("safety.rules.summary", lang: language), enabledCount)
                    ) {
                        VStack(alignment: .leading, spacing: 10) {
                            Toggle(L10n.s("safety.rules.workspace", lang: language), isOn: cfg.enforceWorkspaceWrite)
                            Toggle(L10n.s("safety.rules.medium", lang: language), isOn: cfg.requireApprovalForMedium)
                            Toggle(L10n.s("safety.rules.readonly", lang: language), isOn: cfg.autoApproveReadonlyCmds)
                            Toggle(L10n.s("safety.rules.docs", lang: language), isOn: cfg.autoApproveBenignWorkspaceDocs)
                            Toggle(L10n.s("safety.rules.critical", lang: language), isOn: cfg.blockCriticalWithoutOverride)

                            HStack {
                                Text(L10n.s("safety.rules.wsLabel", lang: language)).font(.caption).foregroundStyle(.secondary)
                                Text(cfg.wrappedValue.workspaceRoot).font(.caption.monospaced())
                                Spacer()
                                Button(L10n.s("safety.rules.apply", lang: language)) {
                                    agent.updateSafetyConfig(cfg.wrappedValue)
                                }
                                .buttonStyle(.borderedProminent)
                            }
                            .padding(.top, 4)
                        }
                    }
                }

                let entries = agent.safetyStatus?.entries ?? []
                let auditSummary = entries.isEmpty
                    ? L10n.s("safety.audit.none", lang: language)
                    : String(format: L10n.s("safety.audit.count", lang: language), entries.count)
                SettingsDisclosureCard(
                    title: L10n.s("safety.audit.title", lang: language),
                    icon: "list.bullet.rectangle",
                    summary: auditSummary
                ) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Spacer()
                            Button(L10n.s("safety.audit.clear", lang: language)) { agent.clearAuditLog() }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .disabled(entries.isEmpty)
                        }

                        if entries.isEmpty {
                            Text(L10n.s("safety.audit.empty", lang: language))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .padding(8)
                        } else {
                            ForEach(entries) { e in
                                HStack(alignment: .top, spacing: 10) {
                                    Text(e.decision.uppercased())
                                        .font(.caption2.monospaced().bold())
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(decisionColor(e.decision).opacity(0.18))
                                        .foregroundStyle(decisionColor(e.decision))
                                        .clipShape(Capsule())
                                        .frame(width: 78, alignment: .leading)
                                    Text(e.risk)
                                        .font(.caption2.monospaced())
                                        .frame(width: 64, alignment: .leading)
                                    Text(e.tool)
                                        .font(.caption.monospaced().bold())
                                        .frame(width: 120, alignment: .leading)
                                    Text(e.summary)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    Spacer()
                                }
                                .padding(.vertical, 4)
                                Divider()
                            }
                        }
                    }
                }

                // === Layer 3: Advanced Security Diagnostics & Hardening ===
                if let cfg = Binding($draftCfg) {
                    let acl = agent.safetyStatus?.fileAcl
                    let aclHealthy = (acl?.serverConfig.hardened ?? false) && (acl?.mcpPlugins.hardened ?? false)
                    let aclBadge = acl == nil ? "ACL —" : L10n.s(aclHealthy ? "safety.acl.ok" : "safety.acl.warn", lang: language)
                    let advSummary = String(
                        format: L10n.s("safety.adv.summary", lang: language),
                        aclBadge,
                        cfg.wrappedValue.lockedWritePaths.count
                    )

                    SettingsDisclosureCard(
                        title: L10n.s("safety.adv.title", lang: language),
                        icon: "shield.lefthalf.filled",
                        summary: advSummary,
                        accentColor: .orange
                    ) {
                        VStack(alignment: .leading, spacing: 14) {
                            Label(L10n.s("safety.adv.warning", lang: language), systemImage: "info.circle.fill")
                                .font(.caption)
                                .foregroundStyle(.orange)
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color.orange.opacity(0.10))
                                .clipShape(RoundedRectangle(cornerRadius: 6))

                            if agent.isPluginEnabled("llm_safety_auditor") {
                                HStack(alignment: .center, spacing: 12) {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(L10n.s("safety.redteam.section", lang: language)).font(.callout.weight(.medium))
                                        Text(L10n.s("safety.redteam.hint", lang: language))
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    Button {
                                        agent.runRedTeam()
                                    } label: {
                                        Label(
                                            L10n.s(agent.isRunningRedTeam ? "safety.redteam.running" : "safety.redteam.run", lang: language),
                                            systemImage: "flame.fill"
                                        )
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .tint(.orange)
                                    .disabled(agent.isRunningRedTeam)
                                }
                                Divider()
                            }

                            if let acl {
                                HStack(alignment: .center, spacing: 12) {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(L10n.s("safety.acl.title", lang: language)).font(.callout.weight(.medium))
                                        Text(L10n.s("safety.acl.hint", lang: language))
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                        Text("server-config.json: \(acl.serverConfig.detail) · mcp-plugins.json: \(acl.mcpPlugins.detail)")
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    Button(L10n.s("safety.acl.lock", lang: language)) {
                                        agent.hardenSecretFiles()
                                    }
                                    .buttonStyle(.bordered)
                                }
                                Divider()
                            }

                            VStack(alignment: .leading, spacing: 4) {
                                Text(String(format: L10n.s("safety.locked.title", lang: language), cfg.wrappedValue.lockedWritePaths.count))
                                    .font(.callout.weight(.medium))
                                Text(L10n.s("safety.locked.hint", lang: language))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Text(cfg.wrappedValue.lockedWritePaths.joined(separator: "\n"))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(8)
                                    .background(Color.primary.opacity(0.04))
                                    .clipShape(RoundedRectangle(cornerRadius: 6))
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, 24)
            .padding(.top, 26)
            .padding(.bottom, 24)
            .frame(maxWidth: 960)
            .frame(maxWidth: .infinity)
        }
        .onAppear {
            Task {
                await agent.refreshSafety()
                if draftCfg == nil {
                    draftCfg = agent.safetyStatus?.config
                }
            }
        }
        .onChange(of: agent.safetyStatus?.config) { _, newVal in
            if draftCfg == nil, let newVal {
                draftCfg = newVal
            }
        }
    }

    private func kpiTile(_ title: String, _ count: Int, _ color: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption2).foregroundStyle(.secondary)
            Text("\(count)")
                .font(.title2.monospacedDigit().bold())
                .foregroundStyle(color)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(11)
        .background(InklingTheme.cardFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private func decisionColor(_ d: String) -> Color {
        switch d.lowercased() {
        case "blocked", "denied": return .red
        case "approved": return .orange
        default: return .green
        }
    }
}
