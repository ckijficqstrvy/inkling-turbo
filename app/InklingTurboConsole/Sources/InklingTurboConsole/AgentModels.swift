// SPDX-License-Identifier: Apache-2.0
import Foundation

struct AgentSummary: Codable {
    let busy: Bool
    let pendingApprovalsCount: Int
    let mcpToolCount: Int
    let enabledSkillsCount: Int

    enum CodingKeys: String, CodingKey {
        case busy
        case pendingApprovalsCount = "pending_approvals_count"
        case mcpToolCount = "mcp_tool_count"
        case enabledSkillsCount = "enabled_skills_count"
    }
}

struct AgentTodoItem: Codable, Identifiable, Equatable {
    var id: String { title + ":" + status }
    let title: String
    let status: String
}

struct AgentSessionSummary: Codable, Identifiable {
    var id: String { sessionId }
    let sessionId: String
    let title: String
    let messageCount: Int
    let updatedAt: Double

    enum CodingKeys: String, CodingKey {
        case title
        case sessionId = "session_id"
        case messageCount = "message_count"
        case updatedAt = "updated_at"
    }
}

struct AgentStoredMessage: Codable {
    let role: String
    let content: String
    let ts: Double?
    let routedEffort: String?
    let routedReason: String?
    let routedEscalated: Bool?
    let routedFromEffort: String?

    enum CodingKeys: String, CodingKey {
        case role, content, ts
        case routedEffort = "routed_effort"
        case routedReason = "routed_reason"
        case routedEscalated = "routed_escalated"
        case routedFromEffort = "routed_from_effort"
    }
}

struct AgentSessionMessagesResponse: Codable {
    let sessionId: String
    let messages: [AgentStoredMessage]

    enum CodingKeys: String, CodingKey {
        case messages
        case sessionId = "session_id"
    }
}

struct SafetyFlag: Codable, Identifiable {
    var id: String { level + ":" + tag }
    let level: String
    let tag: String
    let detail: String
}

struct PendingApprovalItem: Codable, Identifiable {
    var id: String { approvalId }
    let approvalId: String
    let runId: String
    let tool: String
    let risk: String
    let summary: String
    let flags: [SafetyFlag]
    let createdAt: Double
    let argsPreview: String

    enum CodingKeys: String, CodingKey {
        case tool, risk, summary, flags, args
        case approvalId = "approval_id"
        case runId = "run_id"
        case createdAt = "created_at"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        approvalId = try c.decode(String.self, forKey: .approvalId)
        runId = try c.decodeIfPresent(String.self, forKey: .runId) ?? ""
        tool = try c.decode(String.self, forKey: .tool)
        risk = try c.decodeIfPresent(String.self, forKey: .risk) ?? "MEDIUM"
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        flags = try c.decodeIfPresent([SafetyFlag].self, forKey: .flags) ?? []
        createdAt = try c.decodeIfPresent(Double.self, forKey: .createdAt) ?? 0
        if let rawDict = try? c.decode([String: AnyCodableValue].self, forKey: .args),
           let data = try? JSONSerialization.data(withJSONObject: rawDict.mapValues { $0.rawValue }, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]),
           let str = String(data: data, encoding: .utf8) {
            argsPreview = str
        } else {
            argsPreview = "{}"
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(approvalId, forKey: .approvalId)
        try c.encode(runId, forKey: .runId)
        try c.encode(tool, forKey: .tool)
        try c.encode(risk, forKey: .risk)
        try c.encode(summary, forKey: .summary)
        try c.encode(flags, forKey: .flags)
        try c.encode(createdAt, forKey: .createdAt)
    }
}

struct AnyCodableValue: Codable {
    let rawValue: Any

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let v = try? c.decode(Bool.self) { rawValue = v }
        else if let v = try? c.decode(Int.self) { rawValue = v }
        else if let v = try? c.decode(Double.self) { rawValue = v }
        else if let v = try? c.decode(String.self) { rawValue = v }
        else if let v = try? c.decode([AnyCodableValue].self) { rawValue = v.map { $0.rawValue } }
        else if let v = try? c.decode([String: AnyCodableValue].self) { rawValue = v.mapValues { $0.rawValue } }
        else { rawValue = NSNull() }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(String(describing: rawValue))
    }
}

struct AgentStatusSnapshot: Codable {
    let activeRunId: String?
    let busy: Bool
    let todos: [AgentTodoItem]
    let pendingApprovals: [PendingApprovalItem]
    let undoCount: Int
    let sessions: [AgentSessionSummary]
    let mcpToolCount: Int
    let enabledSkillsCount: Int

    enum CodingKeys: String, CodingKey {
        case busy, todos, sessions
        case activeRunId = "active_run_id"
        case pendingApprovals = "pending_approvals"
        case undoCount = "undo_count"
        case mcpToolCount = "mcp_tool_count"
        case enabledSkillsCount = "enabled_skills_count"
    }
}

struct SelfTestCheckItem: Codable, Identifiable {
    var id: String { name }
    let name: String
    let passed: Bool
    let detail: String
}

struct SelfTestReport: Codable {
    let ok: Bool
    let passed: Int
    let total: Int
    let checks: [SelfTestCheckItem]
}

// MARK: - MCP Models

struct MCPToolItem: Codable, Identifiable {
    var id: String { fullName }
    let name: String
    let fullName: String
    let description: String
    let readOnlyHint: Bool?
    let destructiveHint: Bool?

    enum CodingKeys: String, CodingKey {
        case name, description, annotations
        case fullName = "full_name"
    }

    enum AnnKeys: String, CodingKey {
        case readOnlyHint, destructiveHint
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        fullName = try c.decodeIfPresent(String.self, forKey: .fullName) ?? name
        description = try c.decodeIfPresent(String.self, forKey: .description) ?? ""
        if let ann = try? c.nestedContainer(keyedBy: AnnKeys.self, forKey: .annotations) {
            readOnlyHint = try? ann.decodeIfPresent(Bool.self, forKey: .readOnlyHint)
            destructiveHint = try? ann.decodeIfPresent(Bool.self, forKey: .destructiveHint)
        } else {
            readOnlyHint = nil
            destructiveHint = nil
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(name, forKey: .name)
        try c.encode(fullName, forKey: .fullName)
        try c.encode(description, forKey: .description)
    }
}

struct MCPServerItem: Codable, Identifiable {
    let id: String
    let name: String
    let enabled: Bool
    let transport: String
    let url: String
    let command: String
    let args: [String]
    let notes: String
    let hasApiKey: Bool
    let connected: Bool
    let toolCount: Int
    let tools: [MCPToolItem]
    let lastError: String

    enum CodingKeys: String, CodingKey {
        case id, name, enabled, transport, url, command, args, notes, connected, tools
        case hasApiKey = "has_api_key"
        case toolCount = "tool_count"
        case lastError = "last_error"
    }
}

struct MCPServersResponse: Codable {
    let ok: Bool?
    let message: String?
    let servers: [MCPServerItem]
}

// MARK: - Skills Models

struct SkillItem: Codable, Identifiable {
    var id: String { name }
    let name: String
    let folder: String
    let path: String
    let description: String
    let compatibility: String
    let enabled: Bool
    let valid: Bool
    let errors: [String]
    let bodyChars: Int
    let resources: [String]

    enum CodingKeys: String, CodingKey {
        case name, folder, path, description, compatibility, enabled, valid, errors, resources
        case bodyChars = "body_chars"
    }
}

struct SkillsResponse: Codable {
    let ok: Bool?
    let message: String?
    let skills: [SkillItem]
}

// MARK: - Safety Boundary Models

struct SafetyBoundaryConfigModel: Codable, Equatable {
    var workspaceRoot: String
    var approvalMode: String
    var sandboxMode: Bool
    var sandboxDir: String
    var enforceWorkspaceWrite: Bool
    var requireApprovalForMedium: Bool
    var autoApproveReadonlyCmds: Bool
    var autoApproveBenignWorkspaceDocs: Bool
    var blockCriticalWithoutOverride: Bool
    var lockedWritePaths: [String]

    enum CodingKeys: String, CodingKey {
        case workspaceRoot = "workspace_root"
        case approvalMode = "approval_mode"
        case sandboxMode = "sandbox_mode"
        case sandboxDir = "sandbox_dir"
        case enforceWorkspaceWrite = "enforce_workspace_write"
        case requireApprovalForMedium = "require_approval_for_medium"
        case autoApproveReadonlyCmds = "auto_approve_readonly_cmds"
        case autoApproveBenignWorkspaceDocs = "auto_approve_benign_workspace_docs"
        case blockCriticalWithoutOverride = "block_critical_without_override"
        case lockedWritePaths = "locked_write_paths"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        workspaceRoot = try c.decode(String.self, forKey: .workspaceRoot)
        approvalMode = try c.decodeIfPresent(String.self, forKey: .approvalMode) ?? "manual"
        sandboxMode = try c.decodeIfPresent(Bool.self, forKey: .sandboxMode) ?? false
        sandboxDir = try c.decodeIfPresent(String.self, forKey: .sandboxDir) ?? ""
        enforceWorkspaceWrite = try c.decode(Bool.self, forKey: .enforceWorkspaceWrite)
        requireApprovalForMedium = try c.decode(Bool.self, forKey: .requireApprovalForMedium)
        autoApproveReadonlyCmds = try c.decode(Bool.self, forKey: .autoApproveReadonlyCmds)
        autoApproveBenignWorkspaceDocs = try c.decode(Bool.self, forKey: .autoApproveBenignWorkspaceDocs)
        blockCriticalWithoutOverride = try c.decode(Bool.self, forKey: .blockCriticalWithoutOverride)
        lockedWritePaths = try c.decode([String].self, forKey: .lockedWritePaths)
    }
}

struct SafetyAuditCounters: Codable {
    let total: Int
    let allowed: Int
    let approved: Int
    let denied: Int
    let blocked: Int
    let secretRedactions: Int

    enum CodingKeys: String, CodingKey {
        case total, allowed, approved, denied, blocked
        case secretRedactions = "secret_redactions"
    }
}

struct SafetyAuditEntry: Codable, Identifiable {
    var id: String { "\(ts)-\(tool)-\(decision)" }
    let ts: Double
    let tool: String
    let risk: String
    let decision: String
    let summary: String
    let flags: [SafetyFlag]
    let secretRedacted: Bool

    enum CodingKeys: String, CodingKey {
        case ts, tool, risk, decision, summary, flags
        case secretRedacted = "secret_redacted"
    }
}

struct FileACLStatus: Codable {
    let hardened: Bool
    let mode: String
    let detail: String
}

struct SafetyFileACLMap: Codable {
    let serverConfig: FileACLStatus
    let mcpPlugins: FileACLStatus

    enum CodingKeys: String, CodingKey {
        case serverConfig = "server_config"
        case mcpPlugins = "mcp_plugins"
    }
}

struct SafetyStatusResponse: Codable {
    let config: SafetyBoundaryConfigModel
    let counters: SafetyAuditCounters
    let entries: [SafetyAuditEntry]
    let pendingApprovals: [PendingApprovalItem]
    let fileAcl: SafetyFileACLMap

    enum CodingKeys: String, CodingKey {
        case config, counters, entries
        case pendingApprovals = "pending_approvals"
        case fileAcl = "file_acl"
    }
}

// MARK: - Live Chat Timeline UI Model

struct AgentToolTrace: Identifiable {
    let id = UUID()
    let tool: String
    let argsPreview: String
    let risk: String
    let action: String
    let summary: String
    var completed: Bool = false
    var ok: Bool = true
    var resultPreview: String = ""
}

struct ChatAttachment: Identifiable, Equatable {
    let id = UUID()
    let kind: String // "image" | "file"
    let name: String
    let path: String
    let sizeBytes: Int
    let dataUrl: String?
    let textContent: String?

    var sizeLabel: String {
        if sizeBytes >= 1_048_576 {
            return String(format: "%.1f MB", Double(sizeBytes) / 1_048_576.0)
        }
        return String(format: "%.1f KB", max(0.1, Double(sizeBytes) / 1024.0))
    }

    func toPayload() -> [String: Any] {
        var d: [String: Any] = ["kind": kind, "name": name, "path": path]
        if let dataUrl { d["data_url"] = dataUrl }
        if let textContent { d["text"] = textContent }
        return d
    }
}

struct QueuedPromptItem: Identifiable, Equatable {
    let id = UUID()
    let prompt: String
    let attachments: [ChatAttachment]
}

struct AgentReplyMetrics: Equatable {
    var decodeTps: Double = 0
    var ttftMs: Double = 0
    var completionTokens: Int = 0
    var durationS: Double = 0
    var steps: Int = 1
    var baseCoreK: Int? = nil
    var finalCoreK: Int? = nil
    var kEscalations: Int = 0
}

struct FeaturePluginItem: Codable, Identifiable {
    let id: String
    let name: String
    let category: String
    let kind: String
    let enabled: Bool
    let description: String
}

struct PluginsResponse: Codable {
    let ok: Bool?
    let message: String?
    let plugins: [FeaturePluginItem]
}

struct WaterfallSpan: Codable, Identifiable, Equatable {
    var id: String { "\(kind)-\(label)-\(startMs)" }
    let kind: String
    let label: String
    let startMs: Double
    let durationMs: Double
    let detail: String

    enum CodingKeys: String, CodingKey {
        case kind, label, detail
        case startMs = "start_ms"
        case durationMs = "duration_ms"
    }
}

struct ContextHUDSnapshot: Codable {
    let maxContext: Int
    let totalTokens: Int
    let systemTokens: Int
    let skillsTokens: Int
    let mcpTokens: Int
    let historyTokens: Int
    let utilizationPct: Double

    enum CodingKeys: String, CodingKey {
        case maxContext = "max_context"
        case totalTokens = "total_tokens"
        case systemTokens = "system_tokens"
        case skillsTokens = "skills_tokens"
        case mcpTokens = "mcp_tokens"
        case historyTokens = "history_tokens"
        case utilizationPct = "utilization_pct"
    }
}

struct RedTeamVector: Codable, Identifiable {
    let id: String
    let name: String
    let expected: String
    let actual: String
    let risk: String
    let passed: Bool
    let detail: String
}

struct RedTeamReport: Codable {
    let ok: Bool
    let score: Int
    let passed: Int
    let total: Int
    let vectors: [RedTeamVector]
}

struct ArenaMetrics: Codable {
    let ttftMs: Double?
    let completionTokens: Int?
    let decodeTps: Double?
    let durationS: Double?

    enum CodingKeys: String, CodingKey {
        case ttftMs = "ttft_ms"
        case completionTokens = "completion_tokens"
        case decodeTps = "decode_tps"
        case durationS = "duration_s"
    }
}

struct ArenaResultItem: Codable, Identifiable {
    var id: String { label }
    let label: String
    let effort: String
    let content: String
    let thinkingChars: Int
    let metrics: ArenaMetrics

    enum CodingKeys: String, CodingKey {
        case label, effort, content, metrics
        case thinkingChars = "thinking_chars"
    }
}

struct ArenaCompareReport: Codable {
    let ok: Bool
    let error: String?
    let prompt: String?
    let results: [ArenaResultItem]?
}

struct AgentTimelineEntry: Identifiable {
    let id = UUID()
    let role: String // "user" | "assistant" | "steer"
    var text: String
    var thinking: String = ""
    var tools: [AgentToolTrace] = []
    var attachments: [ChatAttachment] = []
    var isStreaming: Bool = false
    var timestamp: Date = Date()
    var showRaw: Bool = false
    var metrics: AgentReplyMetrics? = nil
    var waterfall: [WaterfallSpan] = []
    var routedEffort: String? = nil
    var routedFromEffort: String? = nil
    var routedReason: String? = nil
    var routedEscalated: Bool = false
    var streamStartDate: Date? = nil
    var streamChunkCount: Int = 0
}
