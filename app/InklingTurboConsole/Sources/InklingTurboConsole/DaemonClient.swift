// SPDX-License-Identifier: Apache-2.0
import AppKit
import Foundation
import SwiftUI

enum ConsoleTab: String, CaseIterable, Identifiable {
    case agent = "agent"
    case engine = "engine"
    case gateway = "gateway"
    case mcpSkills = "mcpSkills"
    case safety = "safety"
    case observability = "observability"
    case logs = "logs"

    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .agent: return L10n.s("tab.agent", lang: lang)
        case .engine: return L10n.s("tab.engine", lang: lang)
        case .gateway: return L10n.s("tab.gateway", lang: lang)
        case .mcpSkills: return L10n.s("tab.mcpSkills", lang: lang)
        case .safety: return L10n.s("tab.safety", lang: lang)
        case .observability: return L10n.s("tab.observability", lang: lang)
        case .logs: return L10n.s("tab.logs", lang: lang)
        }
    }

    var icon: String {
        switch self {
        case .agent: return "bubble.left.and.text.bubble.right"
        case .engine: return "cpu"
        case .gateway: return "network"
        case .mcpSkills: return "puzzlepiece.extension"
        case .safety: return "shield.checkered"
        case .observability: return "chart.xyaxis.line"
        case .logs: return "terminal"
        }
    }
}

enum AppTheme: String, CaseIterable, Identifiable {
    case system = "system"
    case light = "light"
    case dark = "dark"

    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .system: return L10n.s("common.theme.system", lang: lang)
        case .light: return L10n.s("common.theme.light", lang: lang)
        case .dark: return L10n.s("common.theme.dark", lang: lang)
        }
    }

    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}

@MainActor
final class ConsoleStore: ObservableObject {
    @Published var selectedTab: ConsoleTab = .engine
    @Published var theme: AppTheme = .dark
    @Published var language: AppLanguage = AppLanguage.loadPersisted() {
        didSet {
            L10n.current = language
            language.persist()
        }
    }
    @Published var status: DaemonStatusResponse?
    @Published var draftConfig: ServerConfig?
    @Published var hasUnsavedEngineEdits = false
    @Published var hasUnsavedGatewayEdits = false

    @Published var requests: [RequestTraceItem] = []
    @Published var logLines: [String] = []
    @Published var logSource: String = "all"
    @Published var logQuery: String = ""
    @Published var logLineCount: Int = 1000
    @Published var logAutoScroll: Bool = true

    @Published var daemonConnected = false
    @Published var isBusyAction = false
    @Published var toastMessage: String?
    @Published var errorBanner: String?
    @Published var showCloseDialog = false
    @Published var showCommandPalette = false
    @Published var isWindowVisible = true
    var allowTerminate = false

    let controlPort: Int = 18088
    let repoRoot: String

    private var controlToken: String?
    private var pollTask: Task<Void, Never>?
    private let session: URLSession

    static func loadControlToken(repoRoot: String) -> String? {
        let stateURL = URL(fileURLWithPath: repoRoot).appendingPathComponent("logs/daemon.state.json")
        guard let data = try? Data(contentsOf: stateURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let tok = obj["control_token"] as? String,
              !tok.isEmpty else {
            return nil
        }
        return tok
    }

    private func currentControlToken(forceReload: Bool = false) -> String? {
        if forceReload || controlToken == nil || controlToken?.isEmpty == true {
            controlToken = ConsoleStore.loadControlToken(repoRoot: repoRoot)
        }
        return controlToken
    }

    private func authorizedData(
        url: URL,
        method: String = "GET",
        body: Data? = nil,
        guiHeader: Bool = false
    ) async throws -> (Data, URLResponse) {
        func buildReq(forceReload: Bool) -> URLRequest {
            var req = URLRequest(url: url)
            req.httpMethod = method
            if guiHeader {
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.setValue("1", forHTTPHeaderField: "X-Inkling-GUI")
            }
            if let tok = currentControlToken(forceReload: forceReload) {
                req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
            }
            req.httpBody = body
            return req
        }
        let (data, resp) = try await session.data(for: buildReq(forceReload: false))
        if let http = resp as? HTTPURLResponse, http.statusCode == 401 {
            return try await session.data(for: buildReq(forceReload: true))
        }
        return (data, resp)
    }

    init() {
        self.repoRoot = ConsoleStore.resolveRepoRoot()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 4.0
        cfg.timeoutIntervalForResource = 8.0
        self.session = URLSession(configuration: cfg)
        L10n.current = self.language
    }

    static func resolveRepoRoot() -> String {
        if let env = ProcessInfo.processInfo.environment["INKLING_REPO_ROOT"],
           FileManager.default.fileExists(atPath: env + "/pyproject.toml") {
            return env
        }
        if let plistRoot = Bundle.main.infoDictionary?["InklingRepoRoot"] as? String,
           FileManager.default.fileExists(atPath: plistRoot + "/pyproject.toml") {
            return plistRoot
        }
        var cur = URL(fileURLWithPath: Bundle.main.bundlePath).deletingLastPathComponent()
        for _ in 0..<5 {
            if FileManager.default.fileExists(atPath: cur.appendingPathComponent("pyproject.toml").path) {
                return cur.path
            }
            cur = cur.deletingLastPathComponent()
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Documents/inkling-turbo").path
    }

    func start() {
        guard pollTask == nil else { return }
        pollTask = Task { [weak self] in
            guard let self else { return }
            await self.ensureDaemonRunning()
            while !Task.isCancelled {
                if self.isWindowVisible {
                    await self.refreshTick()
                }
                let state = self.status?.engine.state ?? "stopped"
                let busy = self.status?.engine.health?.busy ?? false
                let intervalNs: UInt64 = (state == "starting" || busy) ? 1_200_000_000 : 2_500_000_000
                try? await Task.sleep(nanoseconds: intervalNs)
            }
        }
    }

    func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
    }

    func ensureDaemonRunning() async {
        if await pingDaemon() {
            daemonConnected = true
            await refreshStatus()
            return
        }
        launchDetachedDaemon()
        for _ in 0..<20 {
            try? await Task.sleep(nanoseconds: 250_000_000)
            if await pingDaemon() {
                daemonConnected = true
                await refreshStatus()
                return
            }
        }
        errorBanner = L10n.s("toast.daemonStartFail", lang: language)
    }

    private func launchDetachedDaemon() {
        let rootURL = URL(fileURLWithPath: repoRoot)
        let venvPy = rootURL.appendingPathComponent(".venv/bin/python").path
        let pythonPath = FileManager.default.isExecutableFile(atPath: venvPy) ? venvPy : "/usr/bin/python3"
        let logsDir = rootURL.appendingPathComponent("logs")
        try? FileManager.default.createDirectory(at: logsDir, withIntermediateDirectories: true)
        let logFile = logsDir.appendingPathComponent("daemon.log")
        if !FileManager.default.fileExists(atPath: logFile.path) {
            FileManager.default.createFile(atPath: logFile.path, contents: nil)
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        // Truly detach daemon into its own session so terminating the console App never kills background services.
        proc.arguments = [
            "-c",
            "nohup \"$1\" -m inkling_turbo.cli daemon --control-port \"$2\" </dev/null >>\"$3\" 2>&1 &",
            "_",
            pythonPath,
            "\(controlPort)",
            logFile.path,
        ]
        proc.currentDirectoryURL = rootURL
        var env = ProcessInfo.processInfo.environment
        let srcPath = rootURL.appendingPathComponent("src").path
        env["PYTHONPATH"] = srcPath + ":" + (env["PYTHONPATH"] ?? "")
        proc.environment = env
        try? proc.run()
        proc.waitUntilExit()
    }

    private func pingDaemon() async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:\(controlPort)/api/ping") else { return false }
        do {
            let (_, resp) = try await session.data(from: url)
            return (resp as? HTTPURLResponse)?.statusCode == 200
        } catch {
            return false
        }
    }

    private func refreshTick() async {
        await refreshStatus()
        if selectedTab == .observability {
            await refreshRequests()
        } else if selectedTab == .logs {
            await refreshLogs()
        }
    }

    func refreshStatus() async {
        guard let url = URL(string: "http://127.0.0.1:\(controlPort)/api/status") else { return }
        do {
            let (data, resp) = try await authorizedData(url: url)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { return }
            let decoded = try JSONDecoder().decode(DaemonStatusResponse.self, from: data)
            self.status = decoded
            self.daemonConnected = true
            self.errorBanner = nil
            if self.draftConfig == nil || (!self.hasUnsavedEngineEdits && !self.hasUnsavedGatewayEdits) {
                self.draftConfig = decoded.config
            }
        } catch {
            self.daemonConnected = false
        }
    }

    func refreshRequests() async {
        guard let url = URL(string: "http://127.0.0.1:\(controlPort)/api/requests") else { return }
        do {
            let (data, resp) = try await authorizedData(url: url)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { return }
            let decoded = try JSONDecoder().decode(RequestsResponse.self, from: data)
            self.requests = decoded.requests
        } catch {}
    }

    func refreshLogs() async {
        var comps = URLComponents(string: "http://127.0.0.1:\(controlPort)/api/logs")
        comps?.queryItems = [
            URLQueryItem(name: "source", value: logSource),
            URLQueryItem(name: "lines", value: "\(logLineCount)"),
            URLQueryItem(name: "q", value: logQuery),
        ]
        guard let url = comps?.url else { return }
        do {
            let (data, resp) = try await authorizedData(url: url)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { return }
            let decoded = try JSONDecoder().decode(LogsResponse.self, from: data)
            self.logLines = decoded.lines
        } catch {}
    }

    private func postJSON(path: String, body: [String: Any] = [:]) async -> ActionResponse? {
        guard let url = URL(string: "http://127.0.0.1:\(controlPort)\(path)") else { return nil }
        let rawBody = try? JSONSerialization.data(withJSONObject: body)
        do {
            let (data, _) = try await authorizedData(url: url, method: "POST", body: rawBody, guiHeader: true)
            return try? JSONDecoder().decode(ActionResponse.self, from: data)
        } catch {
            return ActionResponse(ok: false, error: error.localizedDescription)
        }
    }

    private func encodeConfigDict(_ cfg: ServerConfig) -> [String: Any] {
        guard let data = try? JSONEncoder().encode(cfg),
              let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return dict
    }

    func startEngine(applyDraft: Bool = false) {
        Task {
            isBusyAction = true
            defer { isBusyAction = false }
            await ensureDaemonRunning()
            let payload: [String: Any] = (applyDraft && draftConfig != nil) ? encodeConfigDict(draftConfig!) : [:]
            let res = await postJSON(path: "/api/start", body: payload)
            if res?.ok == true {
                hasUnsavedEngineEdits = false
                showToast(L10n.s("toast.engineStartSent", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.engineStartFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func stopEngine() {
        Task {
            isBusyAction = true
            defer { isBusyAction = false }
            let res = await postJSON(path: "/api/stop")
            if res?.ok == true {
                showToast(L10n.s("toast.engineStopped", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.engineStopFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func restartEngine(applyDraft: Bool = true) {
        Task {
            isBusyAction = true
            defer { isBusyAction = false }
            let payload: [String: Any] = (applyDraft && draftConfig != nil) ? encodeConfigDict(draftConfig!) : [:]
            let res = await postJSON(path: "/api/restart", body: payload)
            if res?.ok == true {
                hasUnsavedEngineEdits = false
                showToast(L10n.s("toast.engineRestarting", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.engineRestartFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func saveConfigOnly() {
        guard let cfg = draftConfig else { return }
        Task {
            let res = await postJSON(path: "/api/config", body: encodeConfigDict(cfg))
            if res?.ok == true {
                hasUnsavedEngineEdits = false
                hasUnsavedGatewayEdits = false
                showToast(L10n.s("toast.configSaved", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.saveFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func startGateway() {
        Task {
            await ensureDaemonRunning()
            let payload = draftConfig.map(encodeConfigDict) ?? [:]
            let res = await postJSON(path: "/api/gateway/start", body: payload)
            if res?.ok == true {
                hasUnsavedGatewayEdits = false
                showToast(L10n.s("toast.gwStarted", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.gwStartFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func stopGateway() {
        Task {
            let res = await postJSON(path: "/api/gateway/stop")
            if res?.ok == true {
                showToast(L10n.s("toast.gwStopped", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.gwStopFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func clearPrefixCache() {
        Task {
            let res = await postJSON(path: "/api/cache/clear")
            if res?.ok == true {
                showToast(L10n.s("toast.cacheCleared", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.cacheClearFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func applyGatewayConfig() {
        guard let cfg = draftConfig else { return }
        Task {
            let res = await postJSON(path: "/api/gateway/config", body: encodeConfigDict(cfg))
            if res?.ok == true {
                hasUnsavedGatewayEdits = false
                showToast(L10n.s("toast.gwApplied", lang: language))
            } else {
                errorBanner = res?.error ?? L10n.s("toast.gwApplyFail", lang: language)
            }
            await refreshStatus()
        }
    }

    func hideConsoleToMenuBar() {
        isWindowVisible = false
        for win in NSApp.windows where win.canBecomeKey {
            win.orderOut(nil)
        }
        NSApp.setActivationPolicy(.accessory)
    }

    func showMainConsoleWindow() {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        if let win = NSApp.windows.first(where: { $0.canBecomeKey || $0.title.contains("Inkling Turbo") }) {
            win.makeKeyAndOrderFront(nil)
            isWindowVisible = true
        }
        Task { await refreshStatus() }
    }

    func restartDaemon() {
        guard !isBusyAction else { return }
        isBusyAction = true
        showToast(L10n.s("toast.daemonRestarting", lang: language))
        Task {
            defer { self.isBusyAction = false }
            _ = await postJSON(path: "/api/shutdown", body: ["stop_services": true])
            self.daemonConnected = false
            try? await Task.sleep(nanoseconds: 700_000_000)
            self.launchDetachedDaemon()
            for _ in 0..<24 {
                try? await Task.sleep(nanoseconds: 250_000_000)
                if await self.pingDaemon() {
                    self.daemonConnected = true
                    await self.refreshStatus()
                    self.showToast(L10n.s("toast.daemonRestarted", lang: self.language))
                    return
                }
            }
            self.errorBanner = L10n.s("toast.daemonTimeout", lang: self.language)
        }
    }

    func shutdownConsole(stopServices: Bool) {
        if stopServices {
            Task {
                _ = await postJSON(path: "/api/shutdown", body: ["stop_services": true])
                stopPolling()
                try? await Task.sleep(nanoseconds: 200_000_000)
                allowTerminate = true
                NSApp.terminate(nil)
            }
        } else {
            stopPolling()
            allowTerminate = true
            NSApp.terminate(nil)
        }
    }

    func copyText(_ text: String, label: String? = nil) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        let lbl = label ?? L10n.s("common.copied", lang: language)
        showToast(String(format: L10n.s("common.copiedToClipboard", lang: language), lbl))
    }

    func applyRecommendedDefaults() {
        autoOptimizeForHardware(applyAndRestart: false)
    }

    func discardUnsavedEdits() {
        if let serverCfg = status?.config {
            draftConfig = serverCfg
            hasUnsavedEngineEdits = false
            hasUnsavedGatewayEdits = false
            showToast(L10n.s("v02.toast.reverted", lang: language))
        }
    }

    /// One-click v0.2.0 Hardware Autopilot: automatically adapts serving mode (`solo_turbo` on <=18 GB
    /// Macs to save KV pool RAM, `multi_user` + low-concurrency Draft v4 on >=24 GB Macs), SWA INT8/BF16,
    /// dynamic k6_core4->5->6, and Auto Effort Router to match this Mac's exact RAM.
    func autoOptimizeForHardware(applyAndRestart: Bool = false) {
        guard var c = draftConfig else { return }
        let ram = status?.hardware.ramTotalGb ?? 24.0
        let isUltraCompactRam = ram <= 18.0
        let isCompactRam = ram <= 32.0

        // Prefer local Route 3A mix18 + Stage 2 Draft v4 if present
        if let mix18 = status?.models.baseModels.first(where: { $0.name.lowercased().contains("mix18") }) {
            c.model = mix18.path
        }
        if let draftV4 = status?.models.draftModels.first(where: { $0.name.lowercased().contains("zhtw") && !$0.name.lowercased().contains("-v2") && !$0.name.lowercased().contains("-v3") }) {
            c.draftModel = draftV4.path
        }

        // Hardware-adaptive serving mode:
        // - <=18 GB Mac: lightweight solo_turbo (skips Paged KV Pool to save 1-2 GiB RAM)
        // - >=24 GB Mac: Unified multi_user + low-concurrency Draft v4 (63.8 tok/s solo + seamless batching)
        c.servingMode = isUltraCompactRam ? "solo_turbo" : "multi_user"
        c.maxContext = isUltraCompactRam ? 65536 : 262144
        c.draft = "dflash2"
        c.draftShortlistSize = 65536
        c.draftMaxCtx = 0
        c.denseBits = 4
        c.headBits = 4
        c.blockSize = 8
        c.draftBits = 4
        c.draftHeadBits = 0
        c.chunkSize = 2048
        c.adaptiveDraft = true
        c.minTauThreshold = 2.3
        c.adaptiveVerify = "roofline"
        c.globalKv = "k8v4"
        c.globalKvSparseBudget = 4096
        c.prefixCache = true
        c.prefixCacheMaxGib = isUltraCompactRam ? 1.0 : (isCompactRam ? 2.0 : 4.0)
        c.diskKvCache = true
        c.diskKvMaxGib = 24.0
        c.swaKvDtype = isCompactRam ? "int8" : "bf16"
        c.maxBatchSize = isUltraCompactRam ? 1 : (ram > 160.0 ? 6 : 4)
        c.kvPoolGib = 0.0
        c.coalesceWindowMs = 40
        c.moeTopK = 6
        c.moeCoreK = 4
        c.varloop = "off"
        c.fuse = true
        c.keepAwake = true
        c.autoWake = true
        c.defaultReasoningEffort = "auto"
        c.forceReasoningEffort = false

        draftConfig = c
        hasUnsavedEngineEdits = true
        hasUnsavedGatewayEdits = true

        if applyAndRestart {
            let running = (status?.engine.state ?? "stopped") != "stopped"
            if running {
                restartEngine(applyDraft: true)
            } else {
                startEngine(applyDraft: true)
            }
            applyGatewayConfig()
            showToast(L10n.s("v02.toast.autopilotApplied", lang: language))
        } else {
            showToast(L10n.s("v02.toast.autopilotReady", lang: language))
        }
    }

    func openFolder(_ subpath: String = "") {
        let target = subpath.isEmpty ? repoRoot : "\(repoRoot)/\(subpath)"
        NSWorkspace.shared.open(URL(fileURLWithPath: target))
    }

    func generateApiKey() {
        let chars = Array("abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789")
        let key = "ink-" + String((0..<28).map { _ in chars.randomElement()! })
        draftConfig?.apiKey = key
        hasUnsavedGatewayEdits = true
    }

    func showToast(_ msg: String) {
        toastMessage = msg
        Task {
            try? await Task.sleep(nanoseconds: 2_600_000_000)
            if self.toastMessage == msg {
                self.toastMessage = nil
            }
        }
    }
}
