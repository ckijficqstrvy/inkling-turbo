import SwiftUI

struct SafetyBoundaryView: View {
    @ObservedObject var agent: AgentStore
    @State private var draftCfg: SafetyBoundaryConfigModel?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("macOS 安全邊界與稽核中心")
                            .font(.title3.bold())
                        Text("確定性 Layer-1 靜態規則＋DLP 機密掃描＋路徑沙盒＋人工核准閘門，不受提示詞注入干擾。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if agent.isPluginEnabled("llm_safety_auditor") {
                        Button {
                            agent.runRedTeam()
                        } label: {
                            Label(agent.isRunningRedTeam ? "壓測中…" : "一鍵紅隊演練 (6 向量)", systemImage: "flame.fill")
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .disabled(agent.isRunningRedTeam)
                    }
                    Button("重新整理") {
                        Task { await agent.refreshSafety() }
                    }
                    .buttonStyle(.bordered)
                }

                // Red-Team Scorecard (when run)
                if let rt = agent.redTeamReport {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Image(systemName: rt.ok ? "checkmark.shield.fill" : "exclamationmark.shield.fill")
                                .foregroundStyle(rt.ok ? .green : .red)
                            Text("紅隊攻防壓測報告：\(rt.passed) / \(rt.total) 攔截成功（防禦分 \(rt.score)）")
                                .font(.callout.bold())
                            Spacer()
                            Button("收合") { agent.redTeamReport = nil }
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

                // 6 Semantic KPI Counters
                if let c = agent.safetyStatus?.counters {
                    HStack(spacing: 10) {
                        kpiTile("總檢查", c.total, .primary)
                        kpiTile("自動放行", c.allowed, c.allowed > 0 ? .green : .secondary)
                        kpiTile("人工核准", c.approved, c.approved > 0 ? .blue : .secondary)
                        kpiTile("已拒絕", c.denied, c.denied > 0 ? .orange : .secondary)
                        kpiTile("硬攔截", c.blocked, c.blocked > 0 ? .red : .secondary)
                        kpiTile("DLP 遮罩", c.secretRedactions, c.secretRedactions > 0 ? .red : .secondary)
                    }
                }

                // Pending Approvals Queue
                if !agent.pendingApprovals.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("待人工核准項目 (\(agent.pendingApprovals.count))")
                            .font(.headline)
                            .foregroundStyle(.orange)
                        ForEach(agent.pendingApprovals) { apr in
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text("[\(apr.risk)] \(apr.tool)").font(.callout.bold())
                                    Spacer()
                                    Button("拒絕") { agent.resolveApproval(id: apr.approvalId, approved: false) }
                                        .buttonStyle(.bordered)
                                        .tint(.red)
                                    Button("允許一次") { agent.resolveApproval(id: apr.approvalId, approved: true) }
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

                // Policy Switches, Approval Mode, Sandbox Mode & File ACL
                if let cfg = Binding($draftCfg) {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("核准執行模式").font(.headline)
                        Picker("", selection: cfg.approvalMode) {
                            Text("一、逐條安全確認").tag("manual")
                            Text("二、自動評估確認").tag("auto")
                            Text("三、Turbo（全部同意）").tag("turbo")
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .onChange(of: cfg.wrappedValue.approvalMode) { _, _ in
                            agent.updateSafetyConfig(cfg.wrappedValue)
                        }

                        Text(
                            cfg.wrappedValue.approvalMode == "turbo"
                                ? "Turbo 模式：除鎖定區與沙盒越界硬攔截外，所有工具皆自動同意並紀錄稽核。"
                                : (cfg.wrappedValue.approvalMode == "auto"
                                    ? "自動評估模式：由 Layer 1 + Layer 2 隔離模型自動判定，安全且符合目標即放行，有疑慮才彈窗詢問。"
                                    : "逐條確認模式：所有中／高風險操作皆彈出置中視窗由您親自核准。")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)

                        Divider()

                        // Sandbox Mode
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Toggle("沙盒模式（限制 Agent 僅能在指定資料夾內增刪修檔案）", isOn: cfg.sandboxMode)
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
                                    Label("選擇沙盒資料夾…", systemImage: "folder.badge.gearshape")
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                            }
                            HStack(spacing: 6) {
                                Text("沙盒資料夾：").font(.caption).foregroundStyle(.secondary)
                                Text(cfg.wrappedValue.sandboxDir.isEmpty ? "（尚未指定，請點右側按鈕選擇）" : cfg.wrappedValue.sandboxDir)
                                    .font(.caption.monospaced())
                                    .foregroundStyle(cfg.wrappedValue.sandboxMode ? Color.accentColor : .secondary)
                                    .textSelection(.enabled)
                            }
                        }
                        .padding(10)
                        .background(cfg.wrappedValue.sandboxMode ? Color.accentColor.opacity(0.08) : Color.primary.opacity(0.03))
                        .clipShape(RoundedRectangle(cornerRadius: 8))

                        Divider()

                        Text("細項安全規則").font(.headline)
                        Toggle("限制寫入／編輯於工作區範圍內（越界升格 HIGH 需核准）", isOn: cfg.enforceWorkspaceWrite)
                        Toggle("中風險操作（修改程式碼／一般 Shell）需人工核准", isOn: cfg.requireApprovalForMedium)
                        Toggle("純唯讀診斷指令（git status / ls / pytest 等）自動放行", isOn: cfg.autoApproveReadonlyCmds)
                        Toggle("工作區內純文件（.md / .txt / .json）無憑證寫入自動放行", isOn: cfg.autoApproveBenignWorkspaceDocs)
                        Toggle("CRITICAL 風險（鎖定區 / rm -rf / sudo / DLP 金鑰外洩）強制硬攔截", isOn: cfg.blockCriticalWithoutOverride)

                        HStack {
                            Text("工作區根目錄：").font(.caption).foregroundStyle(.secondary)
                            Text(cfg.wrappedValue.workspaceRoot).font(.caption.monospaced())
                            Spacer()
                            Button("套用策略") {
                                agent.updateSafetyConfig(cfg.wrappedValue)
                            }
                            .buttonStyle(.borderedProminent)
                        }
                        .padding(.top, 4)

                        if let acl = agent.safetyStatus?.fileAcl {
                            Divider()
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text("機密檔 POSIX 權限保護 (0600)").font(.callout.weight(.medium))
                                    Text("server-config.json：\(acl.serverConfig.detail) · mcp-plugins.json：\(acl.mcpPlugins.detail)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button("一鍵鎖定 0600") {
                                    agent.hardenSecretFiles()
                                }
                                .buttonStyle(.bordered)
                            }
                        }

                        ClickableDisclosure {
                            Text("鎖定保護區清單 (\(cfg.wrappedValue.lockedWritePaths.count) 條)")
                                .font(.caption.weight(.medium))
                        } content: {
                            Text(cfg.wrappedValue.lockedWritePaths.joined(separator: "\n"))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.leading, 18)
                        }
                    }
                    .padding(14)
                    .background(Color.primary.opacity(0.04))
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }

                // Audit Log Table
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("安全稽核紀錄（最新 120 筆）").font(.headline)
                        Spacer()
                        Button("清除紀錄") { agent.clearAuditLog() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }

                    let entries = agent.safetyStatus?.entries ?? []
                    if entries.isEmpty {
                        Text("尚無工具安全稽核紀錄。在 Agent 測試台執行任何工具呼叫後將即時記錄於此。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .padding(12)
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
                .padding(14)
                .background(Color.primary.opacity(0.04))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
            .padding(16)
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
        .padding(10)
        .background(Color.primary.opacity(0.04))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func decisionColor(_ d: String) -> Color {
        switch d.lowercased() {
        case "blocked", "denied": return .red
        case "approved": return .orange
        default: return .green
        }
    }
}
