import SwiftUI

struct McpSkillsView: View {
    @ObservedObject var agent: AgentStore

    @State private var section: Int = 0 // 0 = MCP, 1 = Skills, 2 = Feature Plugins
    @State private var showMCPSheet: Bool = false
    @State private var isEditingMCP: Bool = false
    @State private var showAddSkill: Bool = false
    @State private var inlineKeys: [String: String] = [:]

    // Add/Edit MCP fields
    @State private var mcpId = ""
    @State private var mcpName = ""
    @State private var mcpTransport = "stdio"
    @State private var mcpUrl = ""
    @State private var mcpCommand = ""
    @State private var mcpArgs = ""
    @State private var mcpApiKey = ""
    @State private var mcpNotes = ""

    // Add Skill fields
    @State private var skillName = ""
    @State private var skillDesc = ""
    @State private var skillBody = "# 執行步驟\n1. 先檢查輸入條件\n2. 輸出精簡結果"

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Picker("", selection: $section) {
                    Text("MCP 外部工具 (\(agent.mcpServers.count))").tag(0)
                    Text("Agent Skills (\(agent.skills.count))").tag(1)
                    Text("外掛功能 (\(agent.plugins.count))").tag(2)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(width: 440)

                if let notice = agent.statusNotice {
                    Text(notice)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(Color.accentColor)
                        .lineLimit(1)
                }

                Spacer()

                if section == 0 {
                    Button {
                        openAddMCPSheet()
                    } label: {
                        Label("新增 MCP", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                } else if section == 1 {
                    Button {
                        agent.importSkillFromPanel()
                    } label: {
                        Label("匯入本機 Skill", systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        showAddSkill = true
                    } label: {
                        Label("新增 Skill", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                }

                Button {
                    Task {
                        await agent.refreshMCP()
                        await agent.refreshSkills()
                        await agent.refreshPlugins()
                    }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .help("重新整理")
            }
            .padding(16)

            Divider()

            ScrollView {
                if section == 0 {
                    mcpSection
                } else if section == 1 {
                    skillsSection
                } else {
                    pluginsSection
                }
            }
        }
        .sheet(isPresented: $showMCPSheet) { mcpEditorSheet }
        .sheet(isPresented: $showAddSkill) { addSkillSheet }
        .onAppear {
            Task {
                await agent.refreshMCP()
                await agent.refreshSkills()
                await agent.refreshPlugins()
            }
        }
    }

    private func openAddMCPSheet() {
        isEditingMCP = false
        mcpId = ""
        mcpName = ""
        mcpTransport = "stdio"
        mcpUrl = ""
        mcpCommand = ""
        mcpArgs = ""
        mcpApiKey = ""
        mcpNotes = ""
        showMCPSheet = true
    }

    private func openEditMCPSheet(_ srv: MCPServerItem) {
        isEditingMCP = true
        mcpId = srv.id
        mcpName = srv.name
        mcpTransport = srv.transport
        mcpUrl = srv.url
        mcpCommand = srv.command
        mcpArgs = srv.args.joined(separator: " ")
        mcpApiKey = ""
        mcpNotes = srv.notes
        showMCPSheet = true
    }

    private var mcpSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("支援 MCP 2026-07-28 無狀態核心與 2025-11-25 傳統協定（POSIX Stdio / Streamable HTTP）。停用時佔用 0 Token；API Key 以 0600 權限加密存放，不會洩漏給模型。")
                .font(.caption)
                .foregroundStyle(.secondary)

            ForEach(agent.mcpServers) { srv in
                let isBusy = agent.busyMCPIds.contains(srv.id)
                VStack(alignment: .leading, spacing: 10) {
                    // Header row
                    HStack(spacing: 8) {
                        Circle()
                            .fill(srv.connected ? Color.green : (srv.enabled ? Color.orange : Color.secondary))
                            .frame(width: 9, height: 9)
                        Text(srv.name).font(.callout.bold())
                        Text(srv.transport == "stdio" ? "Stdio" : "HTTP")
                            .font(.caption2.monospaced())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.primary.opacity(0.08))
                            .clipShape(Capsule())

                        if srv.connected {
                            Text("已連線 · \(srv.toolCount) 工具")
                                .font(.caption2.monospaced())
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.green.opacity(0.18))
                                .foregroundStyle(.green)
                                .clipShape(Capsule())
                        }
                        if srv.hasApiKey {
                            Label("已存金鑰", systemImage: "key.fill")
                                .font(.caption2)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.blue.opacity(0.16))
                                .foregroundStyle(.blue)
                                .clipShape(Capsule())
                        }

                        Spacer()

                        if isBusy {
                            ProgressView()
                                .controlSize(.small)
                            Text("連線中…")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }

                        Button("編輯") { openEditMCPSheet(srv) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(isBusy)

                        Button("測試連線") { agent.probeMCP(id: srv.id) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(isBusy)

                        Toggle(srv.enabled ? "啟用" : "停用", isOn: Binding(
                            get: { srv.enabled },
                            set: { agent.toggleMCP(id: srv.id, enabled: $0) }
                        ))
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .disabled(isBusy)

                        Button(role: .destructive) {
                            agent.deleteMCP(id: srv.id)
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                        .disabled(isBusy)
                        .help("刪除此 MCP")
                    }

                    if !srv.notes.isEmpty {
                        Text(srv.notes).font(.caption).foregroundStyle(.secondary)
                    }
                    Text(srv.transport == "stdio" ? "\(srv.command) \(srv.args.joined(separator: " "))" : srv.url)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)

                    // Inline API Key bar for Streamable HTTP servers (Exa, Tavily, etc.)
                    if srv.transport == "streamable_http" {
                        HStack(spacing: 8) {
                            Image(systemName: "key")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            SecureField(
                                srv.hasApiKey ? "已設定 API Key（輸入新金鑰可覆寫）" : "貼上 \(srv.id.uppercased()) API Key 後按儲存並連線",
                                text: Binding(
                                    get: { inlineKeys[srv.id] ?? "" },
                                    set: { inlineKeys[srv.id] = $0 }
                                )
                            )
                            .textFieldStyle(.roundedBorder)
                            .font(.caption)

                            Button("儲存並連線") {
                                let k = inlineKeys[srv.id] ?? ""
                                inlineKeys[srv.id] = ""
                                agent.saveMCPApiKey(id: srv.id, apiKey: k, autoProbe: true)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            .disabled(isBusy || (inlineKeys[srv.id] ?? "").trimmingCharacters(in: .whitespaces).isEmpty)
                        }
                    }

                    if !srv.lastError.isEmpty {
                        HStack(spacing: 6) {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
                            Text("連線失敗：\(srv.lastError)")
                                .font(.caption2)
                                .foregroundStyle(.red)
                                .textSelection(.enabled)
                        }
                    }

                    if !srv.tools.isEmpty {
                        ClickableDisclosure {
                            Text("已探索工具 (\(srv.tools.count))")
                                .font(.caption.weight(.medium))
                        } content: {
                            VStack(alignment: .leading, spacing: 5) {
                                ForEach(srv.tools) { t in
                                    HStack {
                                        Text(t.fullName).font(.caption2.monospaced().bold())
                                        if t.readOnlyHint == true {
                                            Text("唯讀").font(.caption2).foregroundStyle(.green)
                                        }
                                        if t.destructiveHint == true {
                                            Text("破壞性").font(.caption2).foregroundStyle(.red)
                                        }
                                        Spacer()
                                    }
                                    if !t.description.isEmpty {
                                        Text(t.description).font(.caption2).foregroundStyle(.secondary)
                                    }
                                }
                            }
                            .padding(.leading, 18)
                        }
                    }
                }
                .padding(14)
                .background(Color.primary.opacity(0.04))
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(srv.connected ? Color.green.opacity(0.35) : Color.primary.opacity(0.08), lineWidth: 1)
                )
            }
        }
        .padding(16)
    }

    private var skillsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("遵循 agentskills.io 3-Tier 漸進式揭露標準：啟用時僅注入 name + description（約 40–80 tokens），模型判斷需要時才呼叫 load_skill 載入完整手冊。")
                .font(.caption)
                .foregroundStyle(.secondary)

            ForEach(agent.skills) { sk in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Image(systemName: sk.valid ? "doc.text.fill" : "exclamationmark.triangle.fill")
                            .foregroundStyle(sk.valid ? Color.accentColor : .orange)
                        Text(sk.name).font(.callout.bold())
                        Text("\(sk.bodyChars) 字元")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        Spacer()
                        Toggle(sk.enabled ? "啟用" : "停用", isOn: Binding(
                            get: { sk.enabled },
                            set: { agent.toggleSkill(name: sk.name, enabled: $0) }
                        ))
                        .toggleStyle(.switch)
                        .controlSize(.small)

                        Button(role: .destructive) {
                            agent.deleteSkill(name: sk.name)
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                        .help("刪除此 Skill")
                    }
                    Text(sk.description).font(.caption).foregroundStyle(.secondary)
                    if !sk.errors.isEmpty {
                        Text(sk.errors.joined(separator: "；"))
                            .font(.caption2)
                            .foregroundStyle(.red)
                    }
                }
                .padding(12)
                .background(Color.primary.opacity(0.04))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
        .padding(16)
    }

    private var pluginsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("一鍵開關內建進階外掛套件（關閉即零開銷、自動隱藏對應 UI 控件；其中「紅隊壓測」與「互動框選截圖」亦可於 MCP 分頁以標準 Stdio MCP 形式掛載給外部工具使用）。")
                .font(.caption)
                .foregroundStyle(.secondary)

            ForEach(agent.plugins) { p in
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 8) {
                            Image(systemName: p.enabled ? "sparkles" : "power.dotted")
                                .foregroundStyle(p.enabled ? Color.accentColor : .secondary)
                            Text(p.name)
                                .font(.callout.bold())
                            Text(p.category)
                                .font(.caption2)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.primary.opacity(0.08))
                                .clipShape(Capsule())
                            if p.kind.contains("mcp") {
                                Text("支援 MCP")
                                    .font(.caption2.monospaced())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.green.opacity(0.16))
                                    .foregroundStyle(.green)
                                    .clipShape(Capsule())
                            }
                        }
                        Text(p.description)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Toggle(p.enabled ? "啟用" : "停用", isOn: Binding(
                        get: { p.enabled },
                        set: { agent.togglePlugin(id: p.id, enabled: $0) }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.small)
                }
                .padding(14)
                .background(Color.primary.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(p.enabled ? Color.accentColor.opacity(0.28) : Color.primary.opacity(0.08), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
        .padding(16)
    }

    private var mcpEditorSheet: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(isEditingMCP ? "編輯 MCP 伺服器（\(mcpId)）" : "新增 MCP 伺服器").font(.headline)
            if !isEditingMCP {
                TextField("ID（如 chronos）", text: $mcpId)
            }
            TextField("顯示名稱", text: $mcpName)
            Picker("傳輸方式", selection: $mcpTransport) {
                Text("Stdio (本機子行程)").tag("stdio")
                Text("Streamable HTTP").tag("streamable_http")
            }
            .pickerStyle(.segmented)
            if mcpTransport == "stdio" {
                TextField("執行檔（如 npx / python3）", text: $mcpCommand)
                TextField("參數（空白分隔）", text: $mcpArgs)
            } else {
                TextField("Endpoint URL", text: $mcpUrl)
            }
            SecureField(isEditingMCP ? "新 API Key（留空則保留原金鑰）" : "API Key（選填，以 0600 儲存）", text: $mcpApiKey)
            TextField("備註", text: $mcpNotes)
            HStack {
                Spacer()
                Button("取消") { showMCPSheet = false }
                Button("儲存") {
                    agent.upsertMCP(id: mcpId, name: mcpName, transport: mcpTransport, url: mcpUrl, command: mcpCommand, argsText: mcpArgs, apiKey: mcpApiKey, notes: mcpNotes)
                    showMCPSheet = false
                }
                .buttonStyle(.borderedProminent)
                .disabled(mcpId.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 480)
    }

    private var addSkillSheet: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("新增 Agent Skill (SKILL.md)").font(.headline)
            TextField("名稱（小寫英文與連字號，如 code-review）", text: $skillName)
            TextField("觸發描述（description）", text: $skillDesc)
            Text("SKILL.md 內容：").font(.caption).foregroundStyle(.secondary)
            TextEditor(text: $skillBody)
                .font(.caption.monospaced())
                .frame(height: 180)
                .border(Color.primary.opacity(0.15))
            HStack {
                Spacer()
                Button("取消") { showAddSkill = false }
                Button("建立") {
                    agent.createSkill(name: skillName, description: skillDesc, body: skillBody)
                    showAddSkill = false
                }
                .buttonStyle(.borderedProminent)
                .disabled(skillName.trimmingCharacters(in: .whitespaces).isEmpty || skillDesc.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 500)
    }
}
