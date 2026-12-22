import AppKit
import Foundation
import SwiftUI

enum ConsoleTab: String, CaseIterable, Identifiable {
    case agent = "Agent 實戰測試"
    case engine = "引擎與掛載參數"
    case gateway = "對外閘道與串接"
    case mcpSkills = "MCP 與 Skills"
    case safety = "安全邊界與稽核"
    case observability = "可觀測性儀表板"
    case logs = "即時終端機日誌"

    var id: String { rawValue }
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
    case system = "系統"
    case light = "淺色"
    case dark = "深色"

    var id: String { rawValue }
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
    @Published var isWindowVisible = true
    var allowTerminate = false

    let controlPort: Int = 18088
    let repoRoot: String

    private var pollTask: Task<Void, Never>?
    private let session: URLSession

    init() {
        self.repoRoot = ConsoleStore.resolveRepoRoot()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 4.0
        cfg.timeoutIntervalForResource = 8.0
        self.session = URLSession(configuration: cfg)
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
        errorBanner = "無法啟動背景控制守護程式（請確認 .venv 已安裝 inkling-turbo）。"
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
            let (data, resp) = try await session.data(from: url)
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
            let (data, _) = try await session.data(from: url)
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
            let (data, _) = try await session.data(from: url)
            let decoded = try JSONDecoder().decode(LogsResponse.self, from: data)
            self.logLines = decoded.lines
        } catch {}
    }

    private func postJSON(path: String, body: [String: Any] = [:]) async -> ActionResponse? {
        guard let url = URL(string: "http://127.0.0.1:\(controlPort)\(path)") else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("1", forHTTPHeaderField: "X-Inkling-GUI")
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        do {
            let (data, _) = try await session.data(for: req)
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
                showToast("已送出引擎啟動指令")
            } else {
                errorBanner = res?.error ?? "啟動失敗"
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
                showToast("已停止推論引擎並釋放 Metal 記憶體")
            } else {
                errorBanner = res?.error ?? "停止失敗"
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
                showToast("引擎重啟中…")
            } else {
                errorBanner = res?.error ?? "重啟失敗"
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
                showToast("參數已儲存至 server-config.json")
            } else {
                errorBanner = res?.error ?? "儲存失敗"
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
                showToast("Agent / Magpie 閘道已開啟")
            } else {
                errorBanner = res?.error ?? "開啟閘道失敗"
            }
            await refreshStatus()
        }
    }

    func stopGateway() {
        Task {
            let res = await postJSON(path: "/api/gateway/stop")
            if res?.ok == true {
                showToast("對外閘道已關閉")
            } else {
                errorBanner = res?.error ?? "關閉閘道失敗"
            }
            await refreshStatus()
        }
    }

    func clearPrefixCache() {
        Task {
            let res = await postJSON(path: "/api/cache/clear")
            if res?.ok == true {
                showToast("已清除 Prefix KV 前綴快取並釋放顯存")
            } else {
                errorBanner = res?.error ?? "清除快取失敗"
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
                showToast("閘道設定已即時生效")
            } else {
                errorBanner = res?.error ?? "套用設定失敗"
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
        showToast("正在重啟背景服務…")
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
                    self.showToast("背景服務已重啟完成")
                    return
                }
            }
            self.errorBanner = "重啟背景服務逾時，請檢查 daemon.log。"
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

    func copyText(_ text: String, label: String = "已複製") {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        showToast("\(label)到剪貼簿")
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
