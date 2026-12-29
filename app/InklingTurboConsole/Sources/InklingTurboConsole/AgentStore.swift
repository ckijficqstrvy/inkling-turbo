// SPDX-License-Identifier: Apache-2.0
import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class AgentStore: ObservableObject {
    let controlPort: Int = 18088

    static func makeFreshSessionId() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "MMdd-HHmmss"
        return "sess-\(formatter.string(from: Date()))"
    }

    @Published var sessionId: String = AgentStore.makeFreshSessionId()
    @Published var mode: String = "agent" // "agent" | "plain"
    @Published var reasoningEffort: String = "default"
    @Published var timeline: [AgentTimelineEntry] = []
    @Published var todos: [AgentTodoItem] = []
    @Published var sessions: [AgentSessionSummary] = []
    @Published var pendingApprovals: [PendingApprovalItem] = []
    @Published var undoCount: Int = 0
    @Published var isRunning: Bool = false
    @Published var currentStepText: String = ""
    @Published var streamRevision: Int = 0
    @Published var pendingAttachments: [ChatAttachment] = []
    @Published var queuedPrompts: [QueuedPromptItem] = []

    @Published var mcpServers: [MCPServerItem] = []
    @Published var busyMCPIds: Set<String> = []
    @Published var skills: [SkillItem] = []
    @Published var plugins: [FeaturePluginItem] = []
    @Published var contextHUD: ContextHUDSnapshot?
    @Published var turnEnableMCP: Bool = true
    @Published var turnEnableSkills: Bool = true
    @Published var turnEnableShell: Bool = true
    @Published var safetyStatus: SafetyStatusResponse?
    @Published var redTeamReport: RedTeamReport?
    @Published var isRunningRedTeam: Bool = false
    @Published var arenaReport: ArenaCompareReport?
    @Published var arenaError: String?
    @Published var isRunningArena: Bool = false
    @Published var selfTestReport: SelfTestReport?
    @Published var isRunningSelfTest: Bool = false
    @Published var statusNotice: String?

    private var streamTask: Task<Void, Never>?
    private let session: URLSession
    private let streamSession: URLSession
    private let repoRoot: String = ConsoleStore.resolveRepoRoot()
    private var controlToken: String?

    // Per-step live decode speed tracking (excludes prefill & external tool wait time)
    private var stepFirstTokDate: Date?
    private var stepEstTokens: Double = 0
    private var committedTokens: Int = 0
    private var firstOverallTtftMs: Double?

    init() {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 10.0
        cfg.timeoutIntervalForResource = 30.0
        self.session = URLSession(configuration: cfg)

        let scfg = URLSessionConfiguration.ephemeral
        scfg.timeoutIntervalForRequest = 3600.0
        scfg.timeoutIntervalForResource = 7200.0
        self.streamSession = URLSession(configuration: scfg)
    }

    private func baseURL(_ path: String) -> URL {
        URL(string: "http://127.0.0.1:\(controlPort)\(path)")!
    }

    private func postDict(path: String, body: [String: Any] = [:], longRunning: Bool = false) async -> Data? {
        let (data, _) = await postDictResult(path: path, body: body, longRunning: longRunning)
        return data
    }

    private func currentControlToken(forceReload: Bool = false) -> String? {
        if forceReload || controlToken == nil || controlToken?.isEmpty == true {
            controlToken = ConsoleStore.loadControlToken(repoRoot: repoRoot)
        }
        return controlToken
    }

    private func authorizedRequest(path: String, method: String = "GET", forceReload: Bool = false) -> URLRequest {
        var req = URLRequest(url: baseURL(path))
        req.httpMethod = method
        if let tok = currentControlToken(forceReload: forceReload) {
            req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    private func postDictResult(path: String, body: [String: Any] = [:], longRunning: Bool = false) async -> (Data?, String?) {
        let rawBody = try? JSONSerialization.data(withJSONObject: body)
        func buildReq(forceReload: Bool) -> URLRequest {
            var req = authorizedRequest(path: path, method: "POST", forceReload: forceReload)
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.setValue("1", forHTTPHeaderField: "X-Inkling-GUI")
            req.httpBody = rawBody
            req.timeoutInterval = longRunning ? 300.0 : 10.0
            return req
        }
        do {
            let activeSession = longRunning ? streamSession : session
            var (data, resp) = try await activeSession.data(for: buildReq(forceReload: false))
            if let http = resp as? HTTPURLResponse, http.statusCode == 401 {
                (data, resp) = try await activeSession.data(for: buildReq(forceReload: true))
            }
            if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                let preview = String(data: data, encoding: .utf8)?.prefix(200) ?? ""
                return (nil, "HTTP \(http.statusCode) \(preview)")
            }
            return (data, nil)
        } catch {
            return (nil, error.localizedDescription)
        }
    }

    private func getData(path: String) async -> Data? {
        do {
            var (data, resp) = try await session.data(for: authorizedRequest(path: path, forceReload: false))
            if let http = resp as? HTTPURLResponse, http.statusCode == 401 {
                (data, resp) = try await session.data(for: authorizedRequest(path: path, forceReload: true))
            }
            if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                return nil
            }
            return data
        } catch {
            return nil
        }
    }

    private func flash(_ msg: String) {
        statusNotice = msg
        Task {
            try? await Task.sleep(nanoseconds: 2_800_000_000)
            if self.statusNotice == msg {
                self.statusNotice = nil
            }
        }
    }

    // MARK: - Refreshers

    func refreshAgentStatus() async {
        guard let data = await getData(path: "/api/agent/status"),
              let snap = try? JSONDecoder().decode(AgentStatusSnapshot.self, from: data) else { return }
        self.todos = snap.todos
        self.pendingApprovals = snap.pendingApprovals
        self.undoCount = snap.undoCount
        self.sessions = snap.sessions
        if !snap.busy && streamTask == nil {
            self.isRunning = false
        }
    }

    func loadSession(_ sid: String) async {
        sessionId = sid
        let encoded = sid.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? "default"
        guard let data = await getData(path: "/api/agent/session?id=\(encoded)"),
              let resp = try? JSONDecoder().decode(AgentSessionMessagesResponse.self, from: data) else {
            timeline = []
            return
        }
        timeline = resp.messages.map {
            AgentTimelineEntry(
                role: $0.role,
                text: $0.content,
                routedEffort: $0.routedEffort,
                routedFromEffort: $0.routedFromEffort,
                routedReason: $0.routedReason,
                routedEscalated: $0.routedEscalated ?? false
            )
        }
        streamRevision &+= 1
    }

    func startNewSession() {
        // Hard-stop any in-flight run and dismiss pending approvals before starting fresh
        streamTask?.cancel()
        streamTask = nil
        isRunning = false
        currentStepText = ""
        pendingApprovals = []
        queuedPrompts = []
        pendingAttachments = []

        sessionId = AgentStore.makeFreshSessionId()
        timeline = []
        todos = []
        Task {
            _ = await postDict(path: "/api/agent/stop")
            await refreshAgentStatus()
            await refreshContextHUD()
        }
        flash(String(format: L10n.s("as.newSession"), sessionId))
    }

    func deleteCurrentSession() {
        let sid = sessionId
        Task {
            _ = await postDict(path: "/api/agent/session/delete", body: ["session_id": sid])
            timeline = []
            todos = []
            await refreshAgentStatus()
            flash(L10n.s("as.cleared"))
        }
    }

    func undoLastFileEdit() {
        Task {
            if let data = await postDict(path: "/api/agent/undo"),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if obj["ok"] as? Bool == true {
                    flash(String(format: L10n.s("as.undone"), obj["path"] as? String ?? ""))
                } else {
                    flash(obj["error"] as? String ?? L10n.s("as.undoFail"))
                }
            }
            await refreshAgentStatus()
        }
    }

    func deleteSessionById(_ sid: String) {
        Task {
            _ = await postDict(path: "/api/agent/session/delete", body: ["session_id": sid])
            if sid == sessionId {
                timeline = []
                todos = []
            }
            await refreshAgentStatus()
            flash(L10n.s("as.deleted"))
        }
    }

    func pickAttachments(imagesOnly: Bool) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        if imagesOnly {
            panel.allowedContentTypes = [.png, .jpeg, .webP, .gif]
            panel.prompt = L10n.s("as.pickImage")
        } else {
            panel.prompt = L10n.s("as.pickFile")
        }
        guard panel.runModal() == .OK else { return }
        let imageExts: Set<String> = ["png", "jpg", "jpeg", "webp", "gif"]
        for url in panel.urls {
            let ext = url.pathExtension.lowercased()
            guard let data = try? Data(contentsOf: url) else { continue }
            if imageExts.contains(ext) {
                let mime = (ext == "jpg" || ext == "jpeg") ? "image/jpeg" : "image/\(ext)"
                let b64 = data.base64EncodedString()
                pendingAttachments.append(
                    ChatAttachment(
                        kind: "image",
                        name: url.lastPathComponent,
                        path: url.path,
                        sizeBytes: data.count,
                        dataUrl: "data:\(mime);base64,\(b64)",
                        textContent: nil
                    )
                )
            } else {
                let text = String(data: data.prefix(262_144), encoding: .utf8) ?? String(format: L10n.s("as.binaryFile"), url.path)
                pendingAttachments.append(
                    ChatAttachment(
                        kind: "file",
                        name: url.lastPathComponent,
                        path: url.path,
                        sizeBytes: data.count,
                        dataUrl: nil,
                        textContent: text
                    )
                )
            }
        }
    }

    func removeAttachment(_ id: UUID) {
        pendingAttachments.removeAll { $0.id == id }
    }

    func enqueuePrompt(_ prompt: String) {
        let clean = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let atts = pendingAttachments
        guard !clean.isEmpty || !atts.isEmpty else { return }
        pendingAttachments = []
        queuedPrompts.append(QueuedPromptItem(prompt: clean, attachments: atts))
        flash(String(format: L10n.s("as.queuedCount"), queuedPrompts.count))
    }

    func removeQueuedPrompt(_ id: UUID) {
        queuedPrompts.removeAll { $0.id == id }
    }

    func steerCurrentRun(_ message: String, interruptCurrent: Bool = true) {
        let clean = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        timeline.append(AgentTimelineEntry(role: "steer", text: clean))
        streamRevision &+= 1
        currentStepText = L10n.s(interruptCurrent ? "as.steerNow" : "as.steerLater")
        Task {
            _ = await postDict(
                path: "/api/agent/steer",
                body: ["message": clean, "interrupt_current": interruptCurrent]
            )
            flash(L10n.s(interruptCurrent ? "as.steeredNow" : "as.steeredLater"))
        }
    }

    func isPluginEnabled(_ id: String) -> Bool {
        if let p = plugins.first(where: { $0.id == id }) {
            return p.enabled
        }
        return true
    }

    func refreshPlugins() async {
        guard let data = await getData(path: "/api/plugins"),
              let resp = try? JSONDecoder().decode(PluginsResponse.self, from: data) else { return }
        self.plugins = resp.plugins
    }

    func togglePlugin(id: String, enabled: Bool) {
        Task {
            if let data = await postDict(path: "/api/plugins/toggle", body: ["id": id, "enabled": enabled]),
               let resp = try? JSONDecoder().decode(PluginsResponse.self, from: data) {
                self.plugins = resp.plugins
                flash(resp.message ?? L10n.s("as.pluginUpdated"))
            }
        }
    }

    func refreshContextHUD() async {
        let enc = sessionId.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? "default"
        let q = "/api/agent/context_hud?session_id=\(enc)&mcp=\(turnEnableMCP ? 1 : 0)&skills=\(turnEnableSkills ? 1 : 0)&shell=\(turnEnableShell ? 1 : 0)"
        guard let data = await getData(path: q),
              let snap = try? JSONDecoder().decode(ContextHUDSnapshot.self, from: data) else { return }
        self.contextHUD = snap
    }

    func captureRegionScreenshot() {
        Task {
            let tmpPath = "/tmp/inkling_shot_\(UUID().uuidString.prefix(8)).png"
            let ok = await Task.detached(priority: .userInitiated) { () -> Bool in
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
                proc.arguments = ["-i", "-x", tmpPath]
                do {
                    try proc.run()
                    proc.waitUntilExit()
                    return proc.terminationStatus == 0 && FileManager.default.fileExists(atPath: tmpPath)
                } catch {
                    return false
                }
            }.value
            guard ok, let data = try? Data(contentsOf: URL(fileURLWithPath: tmpPath)), !data.isEmpty else {
                try? FileManager.default.removeItem(atPath: tmpPath)
                return
            }
            try? FileManager.default.removeItem(atPath: tmpPath)
            let b64 = data.base64EncodedString()
            pendingAttachments.append(
                ChatAttachment(
                    kind: "image",
                    name: String(format: L10n.s("as.screenshotName"), DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .medium)),
                    path: tmpPath,
                    sizeBytes: data.count,
                    dataUrl: "data:image/png;base64,\(b64)",
                    textContent: nil
                )
            )
            flash(L10n.s("as.screenshotAdded"))
        }
    }

    func pasteClipboardImageIfPresent() -> Bool {
        guard isPluginEnabled("vision_quick_capture") else { return false }
        let pb = NSPasteboard.general
        var pngData: Data? = pb.data(forType: .png)
        if pngData == nil, let tiff = pb.data(forType: .tiff),
           let rep = NSBitmapImageRep(data: tiff) {
            pngData = rep.representation(using: .png, properties: [:])
        }
        guard let data = pngData, !data.isEmpty else { return false }
        let b64 = data.base64EncodedString()
        pendingAttachments.append(
            ChatAttachment(
                kind: "image",
                name: String(format: L10n.s("as.clipImageName"), pendingAttachments.count + 1),
                path: "clipboard",
                sizeBytes: data.count,
                dataUrl: "data:image/png;base64,\(b64)",
                textContent: nil
            )
        )
        flash(L10n.s("as.clipImageAdded"))
        return true
    }

    func forkSession(upToIndex: Int) {
        let src = sessionId
        Task {
            guard let data = await postDict(path: "/api/agent/fork", body: ["session_id": src, "up_to_index": upToIndex]),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  obj["ok"] as? Bool == true,
                  let newSid = obj["session_id"] as? String else {
                flash(L10n.s("as.forkFail"))
                return
            }
            await refreshAgentStatus()
            await loadSession(newSid)
            await refreshContextHUD()
            flash(String(format: L10n.s("as.forked"), newSid))
        }
    }

    func runRedTeam() {
        guard !isRunningRedTeam else { return }
        isRunningRedTeam = true
        Task {
            defer { self.isRunningRedTeam = false }
            guard let data = await postDict(path: "/api/safety/redteam", longRunning: true),
                  let rep = try? JSONDecoder().decode(RedTeamReport.self, from: data) else {
                flash(L10n.s("as.rtFail"))
                return
            }
            self.redTeamReport = rep
            await refreshSafety()
            flash(String(format: L10n.s("as.rtDone"), rep.passed, rep.total, rep.score))
        }
    }

    func runArena(prompt: String, effortA: String, effortB: String) {
        guard !isRunningArena else { return }
        let clean = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        isRunningArena = true
        arenaReport = nil
        arenaError = nil
        Task {
            defer { self.isRunningArena = false }
            let (data, reqErr) = await postDictResult(
                path: "/api/agent/arena",
                body: ["prompt": clean, "effort_a": effortA, "effort_b": effortB],
                longRunning: true
            )
            guard let data else {
                let msg = String(format: L10n.s("as.arenaReqFail"), reqErr ?? L10n.s("as.arenaConnDrop"))
                self.arenaError = msg
                flash(msg)
                return
            }
            guard let rep = try? JSONDecoder().decode(ArenaCompareReport.self, from: data) else {
                let raw = String(data: data, encoding: .utf8)?.prefix(200) ?? ""
                let msg = String(format: L10n.s("as.arenaParseFail"), String(raw))
                self.arenaError = msg
                flash(msg)
                return
            }
            self.arenaReport = rep
            if !rep.ok {
                self.arenaError = rep.error ?? L10n.s("as.arenaFail")
            }
            flash(rep.ok ? L10n.s("as.arenaDone") : (rep.error ?? L10n.s("as.arenaFail")))
        }
    }

    // MARK: - Agent Run & SSE Stream

    func sendPrompt(_ prompt: String, explicitAttachments: [ChatAttachment]? = nil) {
        let clean = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let atts = explicitAttachments ?? pendingAttachments
        guard (!clean.isEmpty || !atts.isEmpty), !isRunning else { return }
        if explicitAttachments == nil {
            pendingAttachments = []
        }

        let displayPrompt = clean.isEmpty ? String(format: L10n.s("as.attachedCount"), atts.count) : clean
        timeline.append(AgentTimelineEntry(role: "user", text: displayPrompt, attachments: atts))
        timeline.append(AgentTimelineEntry(role: "assistant", text: "", thinking: "", tools: [], isStreaming: true, streamStartDate: Date()))
        let assistantIdx = timeline.count - 1
        isRunning = true
        currentStepText = L10n.s("as.preparing")
        stepFirstTokDate = nil
        stepEstTokens = 0
        committedTokens = 0
        firstOverallTtftMs = nil
        streamRevision &+= 1

        streamTask?.cancel()
        streamTask = Task { [weak self] in
            guard let self else { return }
            let payload: [String: Any] = [
                "prompt": clean,
                "session_id": self.sessionId,
                "mode": self.mode,
                "reasoning_effort": self.reasoningEffort,
                "temperature": self.mode == "agent" ? 0.4 : 0.7,
                "max_steps": 20,
                "attachments": atts.map { $0.toPayload() },
                "enable_mcp": self.turnEnableMCP,
                "enable_skills": self.turnEnableSkills,
                "enable_shell": self.turnEnableShell,
            ]
            guard let data = await self.postDict(path: "/api/agent/run", body: payload),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  obj["ok"] as? Bool == true,
                  let runId = obj["run_id"] as? String else {
                var errMsg = L10n.s("as.startFail")
                if let d = await self.postDict(path: "/api/agent/status"),
                   let st = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                   st["busy"] as? Bool == true {
                    errMsg = L10n.s("as.busyError")
                }
                self.finishAssistant(at: assistantIdx, error: errMsg)
                return
            }

            let sseReq = self.authorizedRequest(path: "/api/agent/events?run_id=\(runId)", forceReload: false)
            do {
                let (bytes, _) = try await self.streamSession.bytes(for: sseReq)
                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard line.hasPrefix("data:") else { continue }
                    let raw = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                    if raw == "[DONE]" { break }
                    guard let jdata = raw.data(using: .utf8),
                          let evt = try? JSONSerialization.jsonObject(with: jdata) as? [String: Any],
                          let type = evt["type"] as? String else { continue }
                    self.handleEvent(type: type, evt: evt, assistantIdx: assistantIdx)
                }
            } catch {
                if !Task.isCancelled {
                    self.finishAssistant(at: assistantIdx, error: String(format: L10n.s("as.streamDrop"), error.localizedDescription))
                }
            }

            if assistantIdx < self.timeline.count {
                self.timeline[assistantIdx].isStreaming = false
            }
            self.isRunning = false
            self.currentStepText = ""
            self.streamTask = nil
            await self.refreshAgentStatus()
            await self.refreshSafety()

            // Auto-dequeue next follow-up prompt if user queued one while busy
            if !self.queuedPrompts.isEmpty {
                let nextItem = self.queuedPrompts.removeFirst()
                self.sendPrompt(nextItem.prompt, explicitAttachments: nextItem.attachments)
            }
        }
    }

    func stopRun() {
        Task {
            _ = await postDict(path: "/api/agent/stop")
            streamTask?.cancel()
            streamTask = nil
            isRunning = false
            currentStepText = ""
            if let last = timeline.indices.last {
                timeline[last].isStreaming = false
                if !timeline[last].text.contains(L10n.s("as.abortedTag")) {
                    timeline[last].text += "\n\n" + L10n.s("as.abortedTag")
                }
            }
            await refreshAgentStatus()
            flash(L10n.s("as.abortedToast"))
        }
    }

    private func finishAssistant(at idx: Int, error: String) {
        if idx < timeline.count {
            timeline[idx].text = "⚠️ \(error)"
            timeline[idx].isStreaming = false
        }
        isRunning = false
        currentStepText = ""
        streamTask = nil
    }

    private func handleEvent(type: String, evt: [String: Any], assistantIdx: Int) {
        guard assistantIdx < timeline.count else { return }
        switch type {
        case "status":
            if let msg = evt["message"] as? String, !msg.isEmpty {
                currentStepText = msg
            }
        case "effort_routed":
            if let eff = evt["effort"] as? String, !eff.isEmpty {
                let escalated = (evt["escalated"] as? Bool) ?? false
                if escalated {
                    if let from = evt["from_effort"] as? String, !from.isEmpty {
                        timeline[assistantIdx].routedFromEffort = from
                    } else if timeline[assistantIdx].routedFromEffort == nil {
                        timeline[assistantIdx].routedFromEffort = timeline[assistantIdx].routedEffort
                    }
                }
                timeline[assistantIdx].routedEffort = eff
                timeline[assistantIdx].routedReason = evt["reason"] as? String
                timeline[assistantIdx].routedEscalated = escalated
                streamRevision &+= 1
            }
        case "step_start":
            let step = evt["step"] as? Int ?? 1
            let maxS = evt["max_steps"] as? Int ?? 20
            stepFirstTokDate = nil
            stepEstTokens = 0
            currentStepText = String(format: L10n.s("as.stepThinking"), step, maxS)
        case "step_metrics":
            let stepTps = (evt["decode_tps"] as? Double) ?? Double(evt["decode_tps"] as? Int ?? 0)
            let totalTok = (evt["total_completion_tokens"] as? Int) ?? (committedTokens + Int(stepEstTokens))
            committedTokens = totalTok
            stepEstTokens = 0
            stepFirstTokDate = nil
            if let start = timeline[assistantIdx].streamStartDate {
                let elapsed = max(0.05, Date().timeIntervalSince(start))
                timeline[assistantIdx].metrics = AgentReplyMetrics(
                    decodeTps: stepTps > 0 ? stepTps : (timeline[assistantIdx].metrics?.decodeTps ?? 0),
                    ttftMs: firstOverallTtftMs ?? ((evt["ttft_ms"] as? Double) ?? (elapsed * 1000.0)),
                    completionTokens: totalTok,
                    durationS: elapsed,
                    steps: (evt["step"] as? Int) ?? (timeline[assistantIdx].metrics?.steps ?? 1),
                    baseCoreK: (evt["base_core_k"] as? Int) ?? timeline[assistantIdx].metrics?.baseCoreK,
                    finalCoreK: (evt["final_core_k"] as? Int) ?? timeline[assistantIdx].metrics?.finalCoreK,
                    kEscalations: (evt["k_escalations"] as? Int) ?? (timeline[assistantIdx].metrics?.kEscalations ?? 0)
                )
            }
        case "thinking":
            if let t = evt["text"] as? String {
                timeline[assistantIdx].thinking += t
                timeline[assistantIdx].streamChunkCount += 1
                updateLiveMetrics(at: assistantIdx, addedText: t)
                streamRevision &+= 1
            }
        case "delta":
            if let t = evt["text"] as? String {
                timeline[assistantIdx].text += t
                timeline[assistantIdx].streamChunkCount += 1
                currentStepText = L10n.s("as.streaming")
                updateLiveMetrics(at: assistantIdx, addedText: t)
                streamRevision &+= 1
            }
        case "tool_call":
            let tool = evt["tool"] as? String ?? "tool"
            let risk = evt["risk"] as? String ?? "LOW"
            let action = evt["action"] as? String ?? "allow"
            let summary = evt["summary"] as? String ?? ""
            var argsStr = "{}"
            if let argsObj = evt["args"],
               let d = try? JSONSerialization.data(withJSONObject: argsObj, options: [.sortedKeys]),
               let s = String(data: d, encoding: .utf8) {
                argsStr = s
            }
            currentStepText = String(format: L10n.s("as.runningTool"), tool)
            timeline[assistantIdx].tools.append(
                AgentToolTrace(tool: tool, argsPreview: argsStr, risk: risk, action: action, summary: summary)
            )
            streamRevision &+= 1
        case "tool_result":
            let tool = evt["tool"] as? String ?? ""
            let ok = evt["ok"] as? Bool ?? false
            var resStr = ""
            if let resObj = evt["result"],
               let d = try? JSONSerialization.data(withJSONObject: resObj, options: [.sortedKeys]),
               let s = String(data: d, encoding: .utf8) {
                resStr = String(s.prefix(500))
            }
            if let idx = timeline[assistantIdx].tools.lastIndex(where: { $0.tool == tool && !$0.completed }) {
                timeline[assistantIdx].tools[idx].completed = true
                timeline[assistantIdx].tools[idx].ok = ok
                timeline[assistantIdx].tools[idx].resultPreview = resStr
            }
            streamRevision &+= 1
        case "todo_update":
            if let rawItems = evt["items"],
               let d = try? JSONSerialization.data(withJSONObject: rawItems),
               let parsed = try? JSONDecoder().decode([AgentTodoItem].self, from: d) {
                self.todos = parsed
            }
        case "approval_request":
            if let aprObj = evt["approval"],
               let d = try? JSONSerialization.data(withJSONObject: aprObj),
               let apr = try? JSONDecoder().decode(PendingApprovalItem.self, from: d) {
                if !self.pendingApprovals.contains(where: { $0.approvalId == apr.approvalId }) {
                    self.pendingApprovals.append(apr)
                }
                currentStepText = L10n.s("as.waitingApproval")
            }
        case "done":
            if let m = evt["metrics"] as? [String: Any] {
                timeline[assistantIdx].metrics = AgentReplyMetrics(
                    decodeTps: (m["decode_tps"] as? Double) ?? Double(m["decode_tps"] as? Int ?? 0),
                    ttftMs: (m["ttft_ms"] as? Double) ?? Double(m["ttft_ms"] as? Int ?? 0),
                    completionTokens: m["completion_tokens"] as? Int ?? timeline[assistantIdx].streamChunkCount,
                    durationS: (m["duration_s"] as? Double) ?? 0,
                    steps: m["steps"] as? Int ?? 1,
                    baseCoreK: (m["base_core_k"] as? Int) ?? timeline[assistantIdx].metrics?.baseCoreK,
                    finalCoreK: (m["final_core_k"] as? Int) ?? timeline[assistantIdx].metrics?.finalCoreK,
                    kEscalations: (m["k_escalations"] as? Int) ?? (timeline[assistantIdx].metrics?.kEscalations ?? 0)
                )
            }
            if let wfRaw = evt["waterfall"],
               let d = try? JSONSerialization.data(withJSONObject: wfRaw),
               let spans = try? JSONDecoder().decode([WaterfallSpan].self, from: d) {
                timeline[assistantIdx].waterfall = spans
            }
            streamRevision &+= 1
        case "error":
            let msg = evt["message"] as? String ?? L10n.s("as.unknownError")
            timeline[assistantIdx].text += (timeline[assistantIdx].text.isEmpty ? "" : "\n\n") + "⚠️ \(msg)"
            streamRevision &+= 1
        default:
            break
        }
    }

    private static func estimateBilingualTokens(_ text: String) -> Double {
        var est = 0.0
        for scalar in text.unicodeScalars {
            if scalar.value >= 0x2E80 {
                est += 0.72 // CJK ideographs / fullwidth punctuation
            } else {
                est += 0.28 // ASCII / Latin / whitespace
            }
        }
        return max(1.0, est)
    }

    private func updateLiveMetrics(at idx: Int, addedText: String = "") {
        guard idx < timeline.count, let start = timeline[idx].streamStartDate else { return }
        let now = Date()
        let wallElapsed = max(0.05, now.timeIntervalSince(start))
        if firstOverallTtftMs == nil {
            firstOverallTtftMs = wallElapsed * 1000.0
        }
        if stepFirstTokDate == nil {
            stepFirstTokDate = now
        }
        stepEstTokens += Self.estimateBilingualTokens(addedText)
        let decodeElapsed = max(0.15, now.timeIntervalSince(stepFirstTokDate ?? now))
        let liveTps = stepEstTokens / decodeElapsed
        let totalEstTok = committedTokens + Int(stepEstTokens.rounded())
        timeline[idx].metrics = AgentReplyMetrics(
            decodeTps: liveTps,
            ttftMs: firstOverallTtftMs ?? (wallElapsed * 1000.0),
            completionTokens: totalEstTok,
            durationS: wallElapsed,
            steps: timeline[idx].metrics?.steps ?? 1
        )
    }

    func toggleRawMode(entryId: UUID) {
        if let idx = timeline.firstIndex(where: { $0.id == entryId }) {
            timeline[idx].showRaw.toggle()
        }
    }

    func regenerateLast() {
        guard !isRunning else { return }
        guard let lastUser = timeline.last(where: { $0.role == "user" }) else { return }
        let prompt = lastUser.text
        if let last = timeline.last, last.role == "assistant" {
            timeline.removeLast()
        }
        if let last = timeline.last, last.role == "user" {
            timeline.removeLast()
        }
        sendPrompt(prompt)
    }

    // MARK: - Self-Test

    func runSelfTest(includeLiveLLM: Bool) {
        guard !isRunningSelfTest else { return }
        isRunningSelfTest = true
        Task {
            defer { self.isRunningSelfTest = false }
            guard let data = await postDict(path: "/api/agent/selftest", body: ["include_live_llm": includeLiveLLM]),
                  let rep = try? JSONDecoder().decode(SelfTestReport.self, from: data) else {
                flash(L10n.s("as.selfTestFail"))
                return
            }
            self.selfTestReport = rep
            flash(String(format: L10n.s("as.selfTestDone"), rep.passed, rep.total))
        }
    }

    // MARK: - MCP

    func refreshMCP() async {
        guard let data = await getData(path: "/api/mcp/servers"),
              let resp = try? JSONDecoder().decode(MCPServersResponse.self, from: data) else { return }
        self.mcpServers = resp.servers
    }

    func toggleMCP(id: String, enabled: Bool) {
        guard !busyMCPIds.contains(id) else { return }
        busyMCPIds.insert(id)
        Task {
            defer { self.busyMCPIds.remove(id) }
            if let data = await postDict(path: "/api/mcp/toggle", body: ["id": id, "enabled": enabled]),
               let resp = try? JSONDecoder().decode(MCPServersResponse.self, from: data) {
                self.mcpServers = resp.servers
                flash(resp.message ?? L10n.s("as.mcpUpdated"))
            } else {
                flash(L10n.s("as.daemonTimeout"))
            }
        }
    }

    func probeMCP(id: String) {
        guard !busyMCPIds.contains(id) else { return }
        busyMCPIds.insert(id)
        Task {
            defer { self.busyMCPIds.remove(id) }
            if let data = await postDict(path: "/api/mcp/probe", body: ["id": id]),
               let resp = try? JSONDecoder().decode(MCPServersResponse.self, from: data) {
                self.mcpServers = resp.servers
                flash(resp.message ?? L10n.s("as.probeDone"))
            } else {
                flash(L10n.s("as.probeTimeout"))
            }
        }
    }

    func saveMCPApiKey(id: String, apiKey: String, autoProbe: Bool = true) {
        guard !busyMCPIds.contains(id) else { return }
        busyMCPIds.insert(id)
        Task {
            defer { self.busyMCPIds.remove(id) }
            let cleanKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
            let body: [String: Any] = cleanKey.isEmpty
                ? ["id": id, "clear_api_key": true]
                : ["id": id, "api_key": cleanKey, "enabled": true]
            if let data = await postDict(path: "/api/mcp/upsert", body: body),
               let resp = try? JSONDecoder().decode(MCPServersResponse.self, from: data) {
                self.mcpServers = resp.servers
                if !cleanKey.isEmpty && autoProbe {
                    if let pdata = await postDict(path: "/api/mcp/probe", body: ["id": id]),
                       let presp = try? JSONDecoder().decode(MCPServersResponse.self, from: pdata) {
                        self.mcpServers = presp.servers
                        flash(presp.message ?? L10n.s("as.keySavedConnected"))
                        return
                    }
                }
                flash(L10n.s(cleanKey.isEmpty ? "as.keyCleared" : "as.keySaved0600"))
            }
        }
    }

    func deleteMCP(id: String) {
        Task {
            if let data = await postDict(path: "/api/mcp/delete", body: ["id": id]),
               let resp = try? JSONDecoder().decode(MCPServersResponse.self, from: data) {
                self.mcpServers = resp.servers
                flash(resp.message ?? L10n.s("as.mcpDeleted"))
            }
        }
    }

    func upsertMCP(id: String, name: String, transport: String, url: String, command: String, argsText: String, apiKey: String, notes: String) {
        let args = argsText.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        Task {
            let body: [String: Any] = [
                "id": id,
                "name": name,
                "transport": transport,
                "url": url,
                "command": command,
                "args": args,
                "api_key": apiKey,
                "notes": notes,
                "enabled": false,
            ]
            if let data = await postDict(path: "/api/mcp/upsert", body: body),
               let resp = try? JSONDecoder().decode(MCPServersResponse.self, from: data) {
                self.mcpServers = resp.servers
                flash(resp.message ?? L10n.s("as.mcpSaved"))
            }
        }
    }

    // MARK: - Skills

    func refreshSkills() async {
        guard let data = await getData(path: "/api/skills"),
              let resp = try? JSONDecoder().decode(SkillsResponse.self, from: data) else { return }
        self.skills = resp.skills
    }

    func toggleSkill(name: String, enabled: Bool) {
        Task {
            if let data = await postDict(path: "/api/skills/toggle", body: ["name": name, "enabled": enabled]),
               let resp = try? JSONDecoder().decode(SkillsResponse.self, from: data) {
                self.skills = resp.skills
                flash(resp.message ?? L10n.s("as.skillUpdated"))
            }
        }
    }

    func createSkill(name: String, description: String, body: String) {
        Task {
            if let data = await postDict(path: "/api/skills/create", body: ["name": name, "description": description, "body": body]),
               let resp = try? JSONDecoder().decode(SkillsResponse.self, from: data) {
                self.skills = resp.skills
                flash(resp.message ?? L10n.s("as.skillCreated"))
            }
        }
    }

    func importSkillFromPanel() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.prompt = L10n.s("as.importSkill")
        panel.message = L10n.s("as.importSkillMsg")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task {
            if let data = await postDict(path: "/api/skills/import", body: ["source_path": url.path]),
               let resp = try? JSONDecoder().decode(SkillsResponse.self, from: data) {
                self.skills = resp.skills
                flash(resp.message ?? L10n.s("as.skillImported"))
            } else {
                flash(L10n.s("as.skillImportFail"))
            }
        }
    }

    func deleteSkill(name: String) {
        Task {
            if let data = await postDict(path: "/api/skills/delete", body: ["name": name]),
               let resp = try? JSONDecoder().decode(SkillsResponse.self, from: data) {
                self.skills = resp.skills
                flash(resp.message ?? L10n.s("as.skillDeleted"))
            }
        }
    }

    // MARK: - Safety Boundary

    func refreshSafety() async {
        guard let data = await getData(path: "/api/safety/status"),
              let resp = try? JSONDecoder().decode(SafetyStatusResponse.self, from: data) else { return }
        self.safetyStatus = resp
        self.pendingApprovals = resp.pendingApprovals
    }

    func updateSafetyConfig(_ cfg: SafetyBoundaryConfigModel) {
        Task {
            let body: [String: Any] = [
                "workspace_root": cfg.workspaceRoot,
                "approval_mode": cfg.approvalMode,
                "sandbox_mode": cfg.sandboxMode,
                "sandbox_dir": cfg.sandboxDir,
                "enforce_workspace_write": cfg.enforceWorkspaceWrite,
                "require_approval_for_medium": cfg.requireApprovalForMedium,
                "auto_approve_readonly_cmds": cfg.autoApproveReadonlyCmds,
                "auto_approve_benign_workspace_docs": cfg.autoApproveBenignWorkspaceDocs,
                "block_critical_without_override": cfg.blockCriticalWithoutOverride,
                "locked_write_paths": cfg.lockedWritePaths,
            ]
            _ = await postDict(path: "/api/safety/config", body: body)
            await refreshSafety()
            flash(L10n.s("as.safetySaved"))
        }
    }

    func setApprovalMode(_ mode: String) {
        Task {
            _ = await postDict(path: "/api/safety/config", body: ["approval_mode": mode])
            await refreshSafety()
            let label = L10n.s(mode == "turbo" ? "as.mode.turbo" : (mode == "auto" ? "as.mode.auto" : "as.mode.manual"))
            flash(String(format: L10n.s("as.modeSwitched"), label))
        }
    }

    func pickSandboxDirectory() -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = L10n.s("as.pickSandbox")
        guard panel.runModal() == .OK, let url = panel.url else { return nil }
        return url.path
    }

    func resolveApproval(id: String, approved: Bool) {
        Task {
            _ = await postDict(path: "/api/safety/approve", body: ["approval_id": id, "approved": approved])
            self.pendingApprovals.removeAll { $0.approvalId == id }
            await refreshSafety()
            flash(L10n.s(approved ? "as.apprApproved" : "as.apprDenied"))
        }
    }

    func clearAuditLog() {
        Task {
            _ = await postDict(path: "/api/safety/audit/clear")
            await refreshSafety()
            flash(L10n.s("as.auditCleared"))
        }
    }

    func hardenSecretFiles() {
        Task {
            _ = await postDict(path: "/api/safety/harden")
            await refreshSafety()
            flash(L10n.s("as.aclHardened"))
        }
    }
}
