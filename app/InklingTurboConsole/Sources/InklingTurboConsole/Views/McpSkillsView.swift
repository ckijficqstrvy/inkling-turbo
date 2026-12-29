// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct McpSkillsView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var agent: AgentStore
    let language: AppLanguage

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
    @State private var skillBody = L10n.s("skills.editor.defaultBody")

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Picker("", selection: $section) {
                    Text(String(format: L10n.s("mcp.tab.servers", lang: language), agent.mcpServers.count)).tag(0)
                    Text(String(format: L10n.s("mcp.tab.skills", lang: language), agent.skills.count)).tag(1)
                    Text(String(format: L10n.s("mcp.tab.plugins", lang: language), agent.plugins.count)).tag(2)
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
                        Label(L10n.s("mcp.add", lang: language), systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                } else if section == 1 {
                    Button {
                        agent.importSkillFromPanel()
                    } label: {
                        Label(L10n.s("mcp.importSkill", lang: language), systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        skillBody = L10n.s("skills.editor.defaultBody", lang: language)
                        showAddSkill = true
                    } label: {
                        Label(L10n.s("mcp.addSkill", lang: language), systemImage: "plus")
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
                .controlSize(.small)
                .help(L10n.s("common.refresh", lang: language))
            }
            .padding(.horizontal, 24)
            .padding(.top, 26)
            .padding(.bottom, 12)
            .background(InklingTheme.cardFill(scheme))

            Divider().overlay(InklingTheme.subtleDivider(scheme))

            ScrollView {
                Group {
                    if section == 0 {
                        mcpSection
                    } else if section == 1 {
                        skillsSection
                    } else {
                        pluginsSection
                    }
                }
                .frame(maxWidth: 960)
                .frame(maxWidth: .infinity)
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
            Text(L10n.s("mcp.desc", lang: language))
                .font(.caption)
                .foregroundStyle(.secondary)

            ForEach(agent.mcpServers) { srv in
                let isBusy = agent.busyMCPIds.contains(srv.id)
                VStack(alignment: .leading, spacing: 10) {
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
                            Text(String(format: L10n.s("mcp.connected", lang: language), srv.toolCount))
                                .font(.caption2.monospaced())
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.green.opacity(0.18))
                                .foregroundStyle(.green)
                                .clipShape(Capsule())
                        }
                        if srv.hasApiKey {
                            Label(L10n.s("mcp.keySaved", lang: language), systemImage: "key.fill")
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
                            Text(L10n.s("mcp.connecting", lang: language))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }

                        Button(L10n.s("common.edit", lang: language)) { openEditMCPSheet(srv) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(isBusy)

                        Button(L10n.s("mcp.probe", lang: language)) { agent.probeMCP(id: srv.id) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(isBusy)

                        Toggle(L10n.s(srv.enabled ? "common.enabled" : "common.disabled", lang: language), isOn: Binding(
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
                        .help(L10n.s("mcp.deleteHelp", lang: language))
                    }

                    if !srv.notes.isEmpty {
                        Text(srv.notes).font(.caption).foregroundStyle(.secondary)
                    }
                    Text(srv.transport == "stdio" ? "\(srv.command) \(srv.args.joined(separator: " "))" : srv.url)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)

                    if srv.transport == "streamable_http" {
                        HStack(spacing: 8) {
                            Image(systemName: "key")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            SecureField(
                                srv.hasApiKey
                                    ? L10n.s("mcp.keyOverride", lang: language)
                                    : String(format: L10n.s("mcp.keyPaste", lang: language), srv.id.uppercased()),
                                text: Binding(
                                    get: { inlineKeys[srv.id] ?? "" },
                                    set: { inlineKeys[srv.id] = $0 }
                                )
                            )
                            .textFieldStyle(.roundedBorder)
                            .font(.caption)

                            Button(L10n.s("mcp.saveConnect", lang: language)) {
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
                            Text(String(format: L10n.s("mcp.connectFail", lang: language), srv.lastError))
                                .font(.caption2)
                                .foregroundStyle(.red)
                                .textSelection(.enabled)
                        }
                    }

                    if !srv.tools.isEmpty {
                        ClickableDisclosure {
                            Text(String(format: L10n.s("mcp.toolsDiscovered", lang: language), srv.tools.count))
                                .font(.caption.weight(.medium))
                        } content: {
                            VStack(alignment: .leading, spacing: 5) {
                                ForEach(srv.tools) { t in
                                    HStack {
                                        Text(t.fullName).font(.caption2.monospaced().bold())
                                        if t.readOnlyHint == true {
                                            Text(L10n.s("mcp.readOnly", lang: language)).font(.caption2).foregroundStyle(.green)
                                        }
                                        if t.destructiveHint == true {
                                            Text(L10n.s("mcp.destructive", lang: language)).font(.caption2).foregroundStyle(.red)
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
            Text(L10n.s("skills.desc", lang: language))
                .font(.caption)
                .foregroundStyle(.secondary)

            ForEach(agent.skills) { sk in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Image(systemName: sk.valid ? "doc.text.fill" : "exclamationmark.triangle.fill")
                            .foregroundStyle(sk.valid ? Color.accentColor : .orange)
                        Text(sk.name).font(.callout.bold())
                        Text(String(format: L10n.s("skills.chars", lang: language), sk.bodyChars))
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        Spacer()
                        Toggle(L10n.s(sk.enabled ? "common.enabled" : "common.disabled", lang: language), isOn: Binding(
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
                        .help(L10n.s("skills.deleteHelp", lang: language))
                    }
                    Text(sk.description).font(.caption).foregroundStyle(.secondary)
                    if !sk.errors.isEmpty {
                        Text(sk.errors.joined(separator: "; "))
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
            Text(L10n.s("plugins.desc", lang: language))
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
                                Text(L10n.s("plugins.mcpBadge", lang: language))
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
                    Toggle(L10n.s(p.enabled ? "common.enabled" : "common.disabled", lang: language), isOn: Binding(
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
            Text(
                isEditingMCP
                    ? String(format: L10n.s("mcp.editor.editTitle", lang: language), mcpId)
                    : L10n.s("mcp.editor.addTitle", lang: language)
            ).font(.headline)
            Text(L10n.s("mcp.editor.basicHint", lang: language))
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if !isEditingMCP {
                TextField(L10n.s("mcp.editor.idPlaceholder", lang: language), text: $mcpId)
            }
            TextField(L10n.s("mcp.editor.name", lang: language), text: $mcpName)
            if mcpTransport == "stdio" {
                TextField(L10n.s("mcp.editor.command", lang: language), text: $mcpCommand)
            } else {
                TextField(L10n.s("common.endpointUrl", lang: language), text: $mcpUrl)
            }
            SecureField(L10n.s(isEditingMCP ? "mcp.editor.keyEdit" : "mcp.editor.keyNew", lang: language), text: $mcpApiKey)

            ClickableDisclosure {
                Text(L10n.s("mcp.editor.advanced", lang: language))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            } content: {
                VStack(alignment: .leading, spacing: 8) {
                    Picker(L10n.s("mcp.editor.transport", lang: language), selection: $mcpTransport) {
                        Text(L10n.s("mcp.editor.stdio", lang: language)).tag("stdio")
                        Text("Streamable HTTP").tag("streamable_http")
                    }
                    .pickerStyle(.segmented)
                    if mcpTransport == "stdio" {
                        TextField(L10n.s("mcp.editor.args", lang: language), text: $mcpArgs)
                    }
                    TextField(L10n.s("mcp.editor.notes", lang: language), text: $mcpNotes)
                }
                .padding(8)
                .background(Color.primary.opacity(0.03))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            HStack {
                Spacer()
                Button(L10n.s("common.cancel", lang: language)) { showMCPSheet = false }
                Button(L10n.s("common.save", lang: language)) {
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
            Text(L10n.s("skills.editor.title", lang: language)).font(.headline)
            TextField(L10n.s("skills.editor.name", lang: language), text: $skillName)
            TextField(L10n.s("skills.editor.desc", lang: language), text: $skillDesc)
            Text(L10n.s("skills.editor.body", lang: language)).font(.caption).foregroundStyle(.secondary)
            TextEditor(text: $skillBody)
                .font(.caption.monospaced())
                .frame(height: 180)
                .border(Color.primary.opacity(0.15))
            HStack {
                Spacer()
                Button(L10n.s("common.cancel", lang: language)) { showAddSkill = false }
                Button(L10n.s("common.create", lang: language)) {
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
