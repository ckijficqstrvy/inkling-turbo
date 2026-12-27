// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct AgentTestView: View {
    @Environment(\.colorScheme) private var colorScheme
    @ObservedObject var store: ConsoleStore
    @ObservedObject var agent: AgentStore

    @State private var inputText: String = ""
    @State private var composerHeight: CGFloat = 32
    @State private var showTodos: Bool = true
    @State private var showSelfTestSheet: Bool = false
    @State private var showHistorySheet: Bool = false
    @State private var showArenaSheet: Bool = false
    @State private var arenaPrompt: String = L10n.s("agent.defaultArenaPrompt")
    @State private var arenaEffortA: String = "none"
    @State private var arenaEffortB: String = "medium"
    @State private var historyQuery: String = ""
    @State private var autoScrollEnabled: Bool = true
    @State private var isBottomVisible: Bool = true
    @State private var scrollMonitor: Any? = nil
    @State private var copiedEntryId: UUID? = nil

    private let reasoningLevels = ["default", "auto", "none", "low", "medium", "high"]

    var body: some View {
        ZStack {
            VStack(spacing: 0) {
                // Top Toolbar (2 clean rows so no button truncates even at minWidth 960pt)
                VStack(spacing: 6) {
                    HStack(spacing: 8) {
                        Picker("", selection: $agent.mode) {
                            Text("Agent").tag("agent")
                            Text(L10n.s("agent.mode.plain", lang: store.language)).tag("plain")
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 125)

                        Picker("", selection: $agent.reasoningEffort) {
                            ForEach(reasoningLevels, id: \.self) { lvl in
                                Text(lvl == "default" ? L10n.s("agent.effort.default", lang: store.language) : (lvl == "auto" ? L10n.s("agent.effort.auto", lang: store.language) : String(format: L10n.s("agent.effort.prefix", lang: store.language), lvl))).tag(lvl)
                            }
                        }
                        .labelsHidden()
                        .frame(minWidth: 125, idealWidth: 138, maxWidth: 160)

                        // Quick 3-Mode Approval Switcher
                        let curAppr = agent.safetyStatus?.config.approvalMode ?? "manual"
                        Menu {
                            Button("\(L10n.s("safety.mode.manual", lang: store.language)) \(curAppr == "manual" ? "✓" : "")") { agent.setApprovalMode("manual") }
                            Button("\(L10n.s("safety.mode.auto", lang: store.language)) \(curAppr == "auto" ? "✓" : "")") { agent.setApprovalMode("auto") }
                            Button("\(L10n.s("safety.mode.turbo", lang: store.language)) \(curAppr == "turbo" ? "✓" : "")") { agent.setApprovalMode("turbo") }
                        } label: {
                            Label(
                                L10n.s(curAppr == "turbo" ? "agent.appr.turbo" : (curAppr == "auto" ? "agent.appr.auto" : "agent.appr.manual"), lang: store.language),
                                systemImage: curAppr == "turbo" ? "bolt.shield.fill" : "shield.lefthalf.filled"
                            )
                            .font(.caption.weight(.medium))
                            .lineLimit(1)
                        }
                        .fixedSize(horizontal: true, vertical: false)
                        .help(L10n.s("agent.appr.help", lang: store.language))

                        if agent.safetyStatus?.config.sandboxMode == true {
                            Label(L10n.s("agent.sandbox", lang: store.language), systemImage: "lock.doc.fill")
                                .font(.caption2.weight(.semibold))
                                .lineLimit(1)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(Color.accentColor.opacity(0.18))
                                .foregroundStyle(Color.accentColor)
                                .clipShape(Capsule())
                                .fixedSize(horizontal: true, vertical: false)
                                .help(L10n.s("safety.sandbox.label", lang: store.language) + (agent.safetyStatus?.config.sandboxDir ?? ""))
                        }

                        Spacer(minLength: 0)
                    }

                    HStack(spacing: 8) {
                        Button {
                            agent.startNewSession()
                        } label: {
                            Label(L10n.s("agent.newChat", lang: store.language), systemImage: "square.and.pencil")
                                .lineLimit(1)
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .fixedSize(horizontal: true, vertical: false)

                        Button {
                            Task { await agent.refreshAgentStatus() }
                            showHistorySheet = true
                        } label: {
                            Label(String(format: L10n.s("agent.history", lang: store.language), agent.sessions.count), systemImage: "clock.arrow.circlepath")
                                .lineLimit(1)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .fixedSize(horizontal: true, vertical: false)

                        if agent.isPluginEnabled("conversation_fork_arena") {
                            Button {
                                showArenaSheet = true
                            } label: {
                                Label(L10n.s("agent.arena", lang: store.language), systemImage: "flag.2.crossed")
                                    .lineLimit(1)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                        }

                        Spacer(minLength: 0)

                        if agent.undoCount > 0 {
                            Button {
                                agent.undoLastFileEdit()
                            } label: {
                                Label(String(format: L10n.s("agent.undo", lang: store.language), agent.undoCount), systemImage: "arrow.uturn.backward")
                                    .lineLimit(1)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                        }

                        Button {
                            showSelfTestSheet = true
                            agent.runSelfTest(includeLiveLLM: store.status?.engine.state == "running")
                        } label: {
                            Label(L10n.s("agent.selfTest", lang: store.language), systemImage: "checkmark.shield")
                                .lineLimit(1)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .fixedSize(horizontal: true, vertical: false)
                        .disabled(agent.isRunningSelfTest)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.primary.opacity(0.03))

                Divider()

            // Collapsible Todo Progress Bar (Whole-Row Clickable)
            if !agent.todos.isEmpty {
                let doneCount = agent.todos.filter { $0.status == "done" }.count
                VStack(alignment: .leading, spacing: 6) {
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { showTodos.toggle() }
                    } label: {
                        HStack {
                            Image(systemName: showTodos ? "chevron.down" : "chevron.right")
                                .font(.caption2)
                            Text(String(format: L10n.s("agent.todoProgress", lang: store.language), doneCount, agent.todos.count))
                                .font(.caption.weight(.semibold))
                            Spacer()
                            ProgressView(value: Double(doneCount), total: Double(max(1, agent.todos.count)))
                                .frame(width: 120)
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)

                    if showTodos {
                        ForEach(agent.todos) { item in
                            HStack(spacing: 6) {
                                Image(systemName: todoIcon(item.status))
                                    .foregroundStyle(todoColor(item.status))
                                    .font(.caption)
                                Text(item.title)
                                    .font(.caption)
                                    .strikethrough(item.status == "done")
                            }
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .background(Color.accentColor.opacity(0.07))
                Divider()
            }

            // Conversation Timeline with Guaranteed Auto-Scroll (including on tab switch!)
            ScrollViewReader { proxy in
                ZStack(alignment: .bottom) {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 18) {
                            if agent.timeline.isEmpty {
                                emptyWelcomeView
                            }
                            ForEach(Array(agent.timeline.enumerated()), id: \.element.id) { idx, entry in
                                messageRow(entry, isLast: idx == agent.timeline.count - 1)
                                    .id(entry.id)
                            }
                            Color.clear
                                .frame(height: 16)
                                .id("BOTTOM_ANCHOR")
                                .onAppear { isBottomVisible = true }
                                .onDisappear {
                                    isBottomVisible = false
                                    autoScrollEnabled = false
                                }
                        }
                        .padding(.horizontal, 18)
                        .padding(.vertical, 14)
                    }

                    if !agent.timeline.isEmpty && (!isBottomVisible || !autoScrollEnabled) {
                        Button {
                            autoScrollEnabled = true
                            isBottomVisible = true
                            withAnimation(.easeOut(duration: 0.2)) {
                                proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                            }
                        } label: {
                            Label(L10n.s("agent.scrollLatest", lang: store.language), systemImage: "arrow.down")
                                .font(.caption2.weight(.medium))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(.ultraThinMaterial)
                                .overlay(Capsule().stroke(Color.primary.opacity(0.15), lineWidth: 1))
                                .clipShape(Capsule())
                                .shadow(color: .black.opacity(0.15), radius: 3, y: 1)
                        }
                        .buttonStyle(.plain)
                        .padding(.bottom, 8)
                        .help(L10n.s("agent.scrollLatestHelp", lang: store.language))
                    }
                }
                .onAppear {
                    if scrollMonitor == nil {
                        scrollMonitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { event in
                            // Any upward scroll immediately pauses auto-scroll so user never fights the stream
                            if event.scrollingDeltaY > 1.5 {
                                DispatchQueue.main.async {
                                    self.autoScrollEnabled = false
                                }
                            }
                            return event
                        }
                    }
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) {
                        proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                    }
                }
                .onDisappear {
                    if let mon = scrollMonitor {
                        NSEvent.removeMonitor(mon)
                        scrollMonitor = nil
                    }
                }
                .onChange(of: agent.timeline.count) { _, _ in
                    guard autoScrollEnabled else { return }
                    DispatchQueue.main.async {
                        proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                    }
                }
                .onChange(of: agent.streamRevision) { _, _ in
                    guard autoScrollEnabled && isBottomVisible else { return }
                    DispatchQueue.main.async {
                        proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                    }
                }
            }

            Divider()

            // Compact Dynamic Composer with Attachments + Live Steer / Queue
            composerView
        }

            // Centered Prominent Safety Approval Modal Overlay (Never hidden at top!)
            if let apr = agent.pendingApprovals.first {
                Color.black.opacity(colorScheme == .dark ? 0.52 : 0.28)
                    .ignoresSafeArea()
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 10) {
                        Image(systemName: "shield.lefthalf.filled.trianglebadge.exclamationmark")
                            .font(.system(size: 26))
                            .foregroundStyle(riskColor(apr.risk))
                        VStack(alignment: .leading, spacing: 2) {
                            Text(String(format: L10n.s("agent.pendingTitle", lang: store.language), apr.risk))
                                .font(.headline.bold())
                                .foregroundStyle(riskColor(apr.risk))
                            Text(String(format: L10n.s("agent.pendingTool", lang: store.language), apr.tool))
                                .font(.callout.monospaced().weight(.semibold))
                        }
                        Spacer()
                        if agent.pendingApprovals.count > 1 {
                            Text(String(format: L10n.s("agent.pendingMore", lang: store.language), agent.pendingApprovals.count))
                                .font(.caption2.weight(.medium))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.orange.opacity(0.2))
                                .clipShape(Capsule())
                        }
                    }

                    if !apr.summary.isEmpty {
                        Text(apr.summary)
                            .font(.callout)
                            .foregroundStyle(.primary)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    ScrollView {
                        Text(apr.argsPreview)
                            .font(.system(size: 12, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 160)
                    .padding(10)
                    .background(colorScheme == .dark ? Color.black.opacity(0.28) : Color(nsColor: .controlBackgroundColor))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.15), lineWidth: 1))
                    .clipShape(RoundedRectangle(cornerRadius: 8))

                    HStack(spacing: 12) {
                        Button {
                            agent.resolveApproval(id: apr.approvalId, approved: false)
                        } label: {
                            Label(L10n.s("agent.pendingDeny", lang: store.language), systemImage: "xmark.circle.fill")
                                .font(.callout.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 4)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .controlSize(.large)

                        Button {
                            agent.resolveApproval(id: apr.approvalId, approved: true)
                        } label: {
                            Label(L10n.s("agent.pendingAllow", lang: store.language), systemImage: "checkmark.shield.fill")
                                .font(.callout.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 4)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)
                        .controlSize(.large)
                    }
                }
                .padding(22)
                .frame(width: 540)
                .background(Color(nsColor: .windowBackgroundColor))
                .overlay(RoundedRectangle(cornerRadius: 14).stroke(riskColor(apr.risk).opacity(0.55), lineWidth: 1.5))
                .clipShape(RoundedRectangle(cornerRadius: 14))
                .shadow(color: .black.opacity(0.35), radius: 22, y: 8)
            }
        }
        .sheet(isPresented: $showSelfTestSheet) { selfTestSheetView }
        .sheet(isPresented: $showHistorySheet) { historySheetView }
        .sheet(isPresented: $showArenaSheet) { arenaSheetView }
        .onAppear {
            Task {
                await agent.refreshPlugins()
                await agent.refreshSafety()
                await agent.refreshAgentStatus()
                await agent.refreshContextHUD()
                if agent.timeline.isEmpty {
                    await agent.loadSession(agent.sessionId)
                }
            }
        }
    }

    // MARK: - Compact Dynamic Auto-Growing Composer (Never Locked! Supports Attachments + Steer + Queue)

    private var composerView: some View {
        let busy = agent.isRunning || (store.status?.agentSummary?.busy == true)
        let hasText = !inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let canSend = hasText || !agent.pendingAttachments.isEmpty

        return VStack(alignment: .leading, spacing: 6) {
            // Plugin 6: Context Token Budget HUD + Per-Turn Tool Hot Toggles
            if agent.isPluginEnabled("context_hud"), let hud = agent.contextHUD {
                HStack(spacing: 8) {
                    Image(systemName: "gauge.with.dots.needle.33percent")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    if agent.timeline.isEmpty && hud.historyTokens == 0 {
                        Text(String(format: L10n.s("agent.hud.empty", lang: store.language), hud.systemTokens + hud.skillsTokens + hud.mcpTokens, hud.maxContext / 1024))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    } else {
                        Text(String(format: L10n.s("agent.hud.full", lang: store.language), hud.totalTokens, hud.maxContext / 1024, hud.utilizationPct, hud.historyTokens, hud.systemTokens + hud.skillsTokens + hud.mcpTokens))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    hotTogglePill("MCP", isOn: $agent.turnEnableMCP)
                    hotTogglePill("Skills", isOn: $agent.turnEnableSkills)
                    hotTogglePill("Shell", isOn: $agent.turnEnableShell)
                }
                .padding(.horizontal, 4)
            }

            // Queued follow-up chips
            if !agent.queuedPrompts.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(agent.queuedPrompts) { q in
                            HStack(spacing: 4) {
                                Image(systemName: "text.badge.plus").foregroundStyle(.blue)
                                Text(String(format: L10n.s("agent.queued", lang: store.language), q.prompt.isEmpty ? String(format: L10n.s("as.attachedCount", lang: store.language), q.attachments.count) : q.prompt))
                                    .lineLimit(1)
                                    .frame(maxWidth: 220)
                                Button {
                                    agent.removeQueuedPrompt(q.id)
                                } label: {
                                    Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            .font(.caption2)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.blue.opacity(0.14))
                            .clipShape(Capsule())
                        }
                    }
                }
            }

            // Pending attachment chips
            if !agent.pendingAttachments.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(agent.pendingAttachments) { att in
                            HStack(spacing: 5) {
                                Image(systemName: att.kind == "image" ? "photo.fill" : "doc.text.fill")
                                    .foregroundStyle(att.kind == "image" ? .purple : .orange)
                                Text("\(att.name) (\(att.sizeLabel))")
                                    .lineLimit(1)
                                Button {
                                    agent.removeAttachment(att.id)
                                } label: {
                                    Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            .font(.caption2)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.primary.opacity(0.08))
                            .clipShape(Capsule())
                        }
                    }
                }
            }

            // Main input bar (dead-center aligned, native IME-safe placeholder)
            HStack(alignment: .center, spacing: 8) {
                // Left Attachment Button (+ File / Image)
                Menu {
                    Button {
                        agent.pickAttachments(imagesOnly: true)
                    } label: {
                        Label(L10n.s("agent.attachImage", lang: store.language), systemImage: "photo")
                    }
                    Button {
                        agent.pickAttachments(imagesOnly: false)
                    } label: {
                        Label(L10n.s("agent.attachFile", lang: store.language), systemImage: "doc.badge.plus")
                    }
                } label: {
                    Image(systemName: "plus.circle.fill")
                        .font(.system(size: 20))
                        .foregroundStyle(.secondary)
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .frame(width: 24, height: 24)
                .help(L10n.s("agent.attachHelp", lang: store.language))

                // Plugin 2: One-Click macOS Region Screenshot Button
                if agent.isPluginEnabled("vision_quick_capture") {
                    Button {
                        agent.captureRegionScreenshot()
                    } label: {
                        Image(systemName: "camera.viewfinder")
                            .font(.system(size: 18))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .frame(width: 24, height: 24)
                    .help(L10n.s("agent.captureHelp", lang: store.language))
                }

                AutoGrowingChatInput(
                    text: $inputText,
                    dynamicHeight: $composerHeight,
                    placeholder: busy
                        ? L10n.s("agent.inputPlaceholderBusy", lang: store.language)
                        : L10n.s("agent.inputPlaceholder", lang: store.language),
                    minHeight: 30,
                    maxHeight: 140,
                    isDisabled: false,
                    onSubmit: { handleEnterSubmit(busy: busy) },
                    onPasteImage: { agent.pasteClipboardImageIfPresent() }
                )
                .frame(height: composerHeight)

                if busy {
                    HStack(spacing: 6) {
                        if hasText {
                            Button {
                                steerFromInput()
                            } label: {
                                Label(L10n.s("agent.steer", lang: store.language), systemImage: "arrow.triangle.turn.up.right.diamond.fill")
                                    .font(.caption.weight(.semibold))
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.orange)
                            .controlSize(.small)
                        }
                        if canSend {
                            Button {
                                queueFromInput()
                            } label: {
                                Label(L10n.s("agent.queue", lang: store.language), systemImage: "text.badge.plus")
                                    .font(.caption)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                        Button {
                            agent.stopRun()
                        } label: {
                            Label(L10n.s("sidebar.stop", lang: store.language), systemImage: "stop.fill")
                                .font(.caption.weight(.semibold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .controlSize(.small)
                    }
                } else {
                    Button {
                        sendCurrentInput()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 24))
                            .foregroundStyle(canSend ? Color.accentColor : Color.secondary.opacity(0.45))
                    }
                    .buttonStyle(.plain)
                    .disabled(!canSend)
                    .help(L10n.s("agent.sendHelp", lang: store.language))
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.primary.opacity(0.055))
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .overlay(
                RoundedRectangle(cornerRadius: 12)
                    .stroke(busy ? Color.orange.opacity(0.45) : Color.primary.opacity(0.14), lineWidth: 1)
            )

            // Compact subtle status footer
            HStack(spacing: 10) {
                Text(L10n.s(busy ? "agent.hintBusy" : "agent.hintIdle", lang: store.language))
                Text("·")
                Label("MCP \(store.status?.agentSummary?.mcpToolCount ?? 0)", systemImage: "puzzlepiece.extension")
                Label("Skills \(store.status?.agentSummary?.enabledSkillsCount ?? 0)", systemImage: "doc.text")
                if busy && !agent.currentStepText.isEmpty {
                    Text("·")
                    Text(agent.currentStepText).foregroundStyle(.orange)
                }
                Spacer()
                if let notice = agent.statusNotice {
                    Text(notice).foregroundStyle(Color.accentColor)
                }
            }
            .font(.caption2)
            .foregroundStyle(.secondary)
            .padding(.horizontal, 4)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private func handleEnterSubmit(busy: Bool) {
        if busy {
            steerFromInput()
        } else {
            sendCurrentInput()
        }
    }

    private func sendCurrentInput() {
        let text = inputText
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !agent.pendingAttachments.isEmpty else { return }
        inputText = ""
        composerHeight = 30
        autoScrollEnabled = true
        agent.sendPrompt(text)
    }

    private func steerFromInput() {
        let text = inputText
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        inputText = ""
        composerHeight = 30
        autoScrollEnabled = true
        agent.steerCurrentRun(text, interruptCurrent: true)
    }

    private func queueFromInput() {
        let text = inputText
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !agent.pendingAttachments.isEmpty else { return }
        inputText = ""
        composerHeight = 30
        agent.enqueuePrompt(text)
    }

    // MARK: - Message Rows

    @ViewBuilder
    private func messageRow(_ entry: AgentTimelineEntry, isLast: Bool) -> some View {
        if entry.role == "steer" {
            HStack(spacing: 8) {
                Image(systemName: "arrow.triangle.turn.up.right.diamond.fill")
                    .foregroundStyle(.orange)
                Text(String(format: L10n.s("agent.steerLabel", lang: store.language), entry.text))
                    .font(.caption.weight(.medium))
                Spacer()
                Text(timeString(entry.timestamp))
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(Color.orange.opacity(0.14))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(Color.orange.opacity(0.35), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 8))
        } else if entry.role == "user" {
            VStack(alignment: .trailing, spacing: 4) {
                HStack(spacing: 6) {
                    Button {
                        copyWithFeedback(entry)
                    } label: {
                        Image(systemName: copiedEntryId == entry.id ? "checkmark" : "doc.on.doc")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help(L10n.s("agent.copyMsgHelp", lang: store.language))

                    Text(timeString(entry.timestamp))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text(L10n.s("agent.you", lang: store.language))
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Image(systemName: "person.circle.fill")
                        .font(.caption)
                        .foregroundStyle(Color.accentColor)
                }

                if !entry.attachments.isEmpty {
                    HStack(spacing: 6) {
                        Spacer()
                        ForEach(entry.attachments) { att in
                            Label(att.name, systemImage: att.kind == "image" ? "photo.fill" : "doc.text.fill")
                                .font(.caption2)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(Color.primary.opacity(0.08))
                                .clipShape(Capsule())
                        }
                    }
                }

                HStack {
                    Spacer(minLength: 90)
                    Text(entry.text)
                        .font(.body)
                        .textSelection(.enabled)
                        .padding(.horizontal, 13)
                        .padding(.vertical, 9)
                        .background(Color.accentColor.opacity(0.22))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(Color.accentColor.opacity(0.35), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                // Assistant Header
                HStack(spacing: 6) {
                    Image(systemName: "bolt.circle.fill")
                        .font(.callout)
                        .foregroundStyle(Color.accentColor)
                    Text("Inkling Agent")
                        .font(.caption.weight(.bold))
                    Text(timeString(entry.timestamp))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    if entry.isStreaming {
                        ProgressView().controlSize(.mini)
                        Text(agent.currentStepText.isEmpty ? L10n.s("agent.generating", lang: store.language) : agent.currentStepText)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.orange)
                    }
                    Spacer()
                }

                // Whole-Row Clickable Thinking Disclosure
                if !entry.thinking.isEmpty {
                    ClickableDisclosure {
                        Text(String(format: L10n.s("agent.thinkingChars", lang: store.language), entry.thinking.count))
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                    } content: {
                        Text(entry.thinking)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.leading, 18)
                    }
                    .padding(9)
                    .background(Color.primary.opacity(0.035))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                }

                // Whole-Row Clickable Compact Tool Call Cards
                if !entry.tools.isEmpty {
                    VStack(alignment: .leading, spacing: 5) {
                        ForEach(entry.tools) { t in
                            ClickableDisclosure {
                                HStack(spacing: 6) {
                                    Image(systemName: t.completed ? (t.ok ? "checkmark.circle.fill" : "xmark.octagon.fill") : "gearshape.2.fill")
                                        .foregroundStyle(t.completed ? (t.ok ? .green : .red) : .orange)
                                    Text(t.tool).font(.caption.monospaced().bold())
                                    Text(t.risk)
                                        .font(.caption2.monospaced())
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(riskColor(t.risk).opacity(0.18))
                                        .foregroundStyle(riskColor(t.risk))
                                        .clipShape(Capsule())
                                    Text(t.summary).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                                }
                            } content: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(String(format: L10n.s("agent.argsPrefix", lang: store.language), t.argsPreview))
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                        .textSelection(.enabled)
                                    if !t.resultPreview.isEmpty {
                                        Text(t.resultPreview)
                                            .font(.caption2.monospaced())
                                            .textSelection(.enabled)
                                            .padding(6)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(colorScheme == .dark ? Color.black.opacity(0.2) : Color(nsColor: .controlBackgroundColor))
                                            .clipShape(RoundedRectangle(cornerRadius: 5))
                                    }
                                }
                                .padding(.leading, 18)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .background(Color.primary.opacity(0.04))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }

                // Assistant Body (Rendered Markdown OR RAW)
                if !entry.text.isEmpty || entry.isStreaming {
                    Group {
                        if entry.text.isEmpty {
                            HStack(spacing: 6) {
                                ProgressView().controlSize(.small)
                                Text(agent.currentStepText.isEmpty ? L10n.s("agent.waitingFirstTok", lang: store.language) : agent.currentStepText)
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                            }
                        } else if entry.showRaw {
                            Text(entry.text + (entry.isStreaming ? " ▍" : ""))
                                .font(.system(size: 12.5, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        } else {
                            MarkdownMessageView(
                                markdown: entry.text + (entry.isStreaming ? " ▍" : ""),
                                onCopyCode: { code in
                                    store.copyText(code, label: L10n.s("common.codeCopied", lang: store.language))
                                }
                            )
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
                    .background(Color.primary.opacity(0.045))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12)
                            .stroke(Color.primary.opacity(0.09), lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                }

                // Plugin 1: Execution Waterfall Timeline Bar
                if agent.isPluginEnabled("execution_waterfall"), !entry.waterfall.isEmpty {
                    waterfallView(entry.waterfall)
                }

                // Auto-routed thinking effort badge (shown directly below reply)
                if let eff = entry.routedEffort, !eff.isEmpty {
                    let routeText: String = {
                        if entry.routedEscalated, let from = entry.routedFromEffort, !from.isEmpty, from != eff {
                            return String(format: L10n.s("agent.routedEscalated", lang: store.language), from, eff)
                        }
                        return String(format: L10n.s("agent.routed", lang: store.language), eff)
                    }()
                    HStack(spacing: 5) {
                        Image(systemName: entry.routedEscalated ? "arrow.up.circle.fill" : "brain")
                        Text(routeText)
                            .fontWeight(.medium)
                        if let reason = entry.routedReason, !reason.isEmpty {
                            Text("· \(reason)")
                                .foregroundStyle(.secondary)
                        }
                    }
                    .font(.caption2)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(effortBadgeColor(eff).opacity(0.12))
                    .foregroundStyle(effortBadgeColor(eff))
                    .clipShape(Capsule())
                    .lineLimit(1)
                }

                // Speed Metrics + MD/RAW + Copy + Fork + Regenerate Footer
                if !entry.text.isEmpty || entry.metrics != nil {
                    HStack(spacing: 10) {
                        if let m = entry.metrics, m.decodeTps > 0 {
                            HStack(spacing: 6) {
                                Image(systemName: "bolt.fill")
                                    .foregroundStyle(colorScheme == .dark ? .yellow : .orange)
                                Text(String(format: "%.1f tok/s", m.decodeTps))
                                    .fontWeight(.semibold)
                                    .foregroundStyle(.primary)
                                if m.ttftMs > 0 {
                                    Text(String(format: L10n.s("agent.ttftFmt", lang: store.language), m.ttftMs / 1000.0))
                                }
                                if m.completionTokens > 0 {
                                    Text("· \(m.completionTokens) tok")
                                }
                                if m.durationS > 0 {
                                    Text(String(format: "· %.1fs", m.durationS))
                                }
                            }
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                        }

                        Spacer()

                        Button {
                            agent.toggleRawMode(entryId: entry.id)
                        } label: {
                            Label(entry.showRaw ? L10n.s("agent.showMd", lang: store.language) : "RAW", systemImage: entry.showRaw ? "doc.richtext" : "chevron.left.forwardslash.chevron.right")
                                .font(.caption2)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)

                        Button {
                            copyWithFeedback(entry)
                        } label: {
                            Label(L10n.s(copiedEntryId == entry.id ? "common.copied" : "common.copy", lang: store.language), systemImage: copiedEntryId == entry.id ? "checkmark" : "doc.on.doc")
                                .font(.caption2)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)

                        if agent.isPluginEnabled("conversation_fork_arena"), !entry.isStreaming {
                            Button {
                                if let idx = agent.timeline.firstIndex(where: { $0.id == entry.id }) {
                                    agent.forkSession(upToIndex: idx)
                                }
                            } label: {
                                Label(L10n.s("agent.fork", lang: store.language), systemImage: "arrow.triangle.branch")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                            .help(L10n.s("agent.forkHelp", lang: store.language))
                        }

                        if isLast && !entry.isStreaming && !agent.isRunning {
                            Button {
                                agent.regenerateLast()
                            } label: {
                                Label(L10n.s("agent.retry", lang: store.language), systemImage: "arrow.clockwise")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                    .padding(.horizontal, 4)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.trailing, 28)
        }
    }

    // MARK: - Plugin Helper Views (Context Hot Toggle, Waterfall, A/B Arena)

    private func hotTogglePill(_ title: String, isOn: Binding<Bool>) -> some View {
        Button {
            isOn.wrappedValue.toggle()
            Task { await agent.refreshContextHUD() }
        } label: {
            Text(title)
                .font(.caption2.weight(.medium))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(isOn.wrappedValue ? Color.accentColor.opacity(0.22) : Color.primary.opacity(0.06))
                .foregroundStyle(isOn.wrappedValue ? Color.accentColor : .secondary)
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    private func waterfallView(_ spans: [WaterfallSpan]) -> some View {
        let totalMs = max(1.0, spans.map { $0.startMs + $0.durationMs }.max() ?? 1.0)
        return ClickableDisclosure {
            HStack(spacing: 8) {
                Text(String(format: L10n.s("agent.waterfall", lang: store.language), spans.count, totalMs / 1000.0))
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(.secondary)
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 3)
                            .fill(Color.primary.opacity(0.08))
                        ForEach(spans) { sp in
                            let x = CGFloat(sp.startMs / totalMs) * geo.size.width
                            let w = max(3, CGFloat(sp.durationMs / totalMs) * geo.size.width)
                            RoundedRectangle(cornerRadius: 2)
                                .fill(spanColor(sp.kind))
                                .frame(width: min(w, max(2, geo.size.width - x)), height: 6)
                                .offset(x: x)
                        }
                    }
                }
                .frame(height: 6)
            }
        } content: {
            VStack(alignment: .leading, spacing: 4) {
                ForEach(spans) { sp in
                    HStack(spacing: 8) {
                        Circle().fill(spanColor(sp.kind)).frame(width: 7, height: 7)
                        Text(sp.label).font(.caption2.monospaced().bold()).frame(width: 120, alignment: .leading)
                        Text(String(format: "%.0f ms", sp.durationMs)).font(.caption2.monospacedDigit()).frame(width: 60, alignment: .trailing)
                        Text(sp.detail).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                        Spacer()
                    }
                }
            }
            .padding(.leading, 18)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.03))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func spanColor(_ kind: String) -> Color {
        switch kind {
        case "prefill": return .blue
        case "decode": return .green
        case "tool": return .orange
        case "mcp": return .purple
        case "audit", "approval": return .red
        default: return .gray
        }
    }

    private var arenaSheetView: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(L10n.s("agent.arenaTitle", lang: store.language), systemImage: "flag.2.crossed")
                    .font(.headline)
                Spacer()
                Button(L10n.s("common.close", lang: store.language)) { showArenaSheet = false }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            HStack(spacing: 10) {
                Picker(L10n.s("agent.configA", lang: store.language), selection: $arenaEffortA) {
                    ForEach(["none", "low", "medium", "high"], id: \.self) { Text(String(format: L10n.s("agent.effort.prefix", lang: store.language), $0)).tag($0) }
                }
                .frame(width: 160)
                Picker(L10n.s("agent.configB", lang: store.language), selection: $arenaEffortB) {
                    ForEach(["none", "low", "medium", "high"], id: \.self) { Text(String(format: L10n.s("agent.effort.prefix", lang: store.language), $0)).tag($0) }
                }
                .frame(width: 160)
                Spacer()
                Button {
                    agent.runArena(prompt: arenaPrompt, effortA: arenaEffortA, effortB: arenaEffortB)
                } label: {
                    Label(L10n.s(agent.isRunningArena ? "agent.arenaRunning" : "agent.arenaRun", lang: store.language), systemImage: "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(agent.isRunningArena || arenaPrompt.trimmingCharacters(in: .whitespaces).isEmpty)
            }

            TextField(L10n.s("agent.arenaPromptPh", lang: store.language), text: $arenaPrompt)
                .textFieldStyle(.roundedBorder)
                .onChange(of: store.language) { oldLang, newLang in
                    if arenaPrompt == L10n.s("agent.defaultArenaPrompt", lang: oldLang) {
                        arenaPrompt = L10n.s("agent.defaultArenaPrompt", lang: newLang)
                    }
                }

            Divider()

            if let rep = agent.arenaReport, let results = rep.results, results.count >= 2 {
                HStack(alignment: .top, spacing: 12) {
                    ForEach(results) { item in
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(item.label).font(.callout.bold())
                                Spacer()
                                Text(String(format: L10n.s("agent.arenaMetrics", lang: store.language), item.metrics.decodeTps ?? 0, (item.metrics.ttftMs ?? 0) / 1000.0, item.thinkingChars))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            ScrollView {
                                if item.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                    Text(item.thinkingChars > 0
                                        ? String(format: L10n.s("agent.arenaThinkOnly", lang: store.language), item.thinkingChars)
                                        : L10n.s("agent.arenaEmpty", lang: store.language))
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                } else {
                                    MarkdownMessageView(markdown: item.content)
                                }
                            }
                            .padding(10)
                            .background(Color.primary.opacity(0.04))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            } else if agent.isRunningArena {
                VStack(spacing: 8) {
                    Spacer()
                    ProgressView(String(format: L10n.s("agent.arenaBusy", lang: store.language), arenaEffortA, arenaEffortB))
                    Text(L10n.s("agent.arenaWaitHint", lang: store.language))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
            } else if let err = agent.arenaError ?? agent.arenaReport?.error {
                VStack(spacing: 8) {
                    Spacer()
                    Label(err, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                        .multilineTextAlignment(.center)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
            } else {
                VStack { Spacer(); Text(L10n.s("agent.arenaEmptyHint", lang: store.language)).foregroundStyle(.secondary); Spacer() }
                    .frame(maxWidth: .infinity)
            }
        }
        .padding(18)
        .frame(width: 760, height: 500)
    }

    // MARK: - Dedicated History Window Sheet

    private var historySheetView: some View {
        let filtered = agent.sessions.filter { s in
            historyQuery.trimmingCharacters(in: .whitespaces).isEmpty
                || s.title.localizedCaseInsensitiveContains(historyQuery)
                || s.sessionId.localizedCaseInsensitiveContains(historyQuery)
        }
        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(L10n.s("agent.historyTitle", lang: store.language), systemImage: "clock.arrow.circlepath")
                    .font(.headline)
                Spacer()
                Button {
                    agent.startNewSession()
                    showHistorySheet = false
                } label: {
                    Label(L10n.s("agent.newChat", lang: store.language), systemImage: "square.and.pencil")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)

                Button(L10n.s("common.close", lang: store.language)) { showHistorySheet = false }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            TextField(L10n.s("agent.historySearch", lang: store.language), text: $historyQuery)
                .textFieldStyle(.roundedBorder)

            Divider()

            if filtered.isEmpty {
                VStack(spacing: 8) {
                    Spacer()
                    Text(L10n.s("agent.historyEmpty", lang: store.language))
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
            } else {
                ScrollView {
                    VStack(spacing: 8) {
                        ForEach(filtered) { s in
                            let isCurrent = s.sessionId == agent.sessionId
                            HStack(spacing: 10) {
                                Button {
                                    Task {
                                        await agent.loadSession(s.sessionId)
                                        showHistorySheet = false
                                    }
                                } label: {
                                    HStack(spacing: 10) {
                                        Image(systemName: isCurrent ? "bubble.left.and.bubble.right.fill" : "bubble.left")
                                            .foregroundStyle(isCurrent ? Color.accentColor : .secondary)
                                        VStack(alignment: .leading, spacing: 3) {
                                            Text(s.title)
                                                .font(.callout.weight(isCurrent ? .bold : .medium))
                                                .lineLimit(1)
                                            Text(String(format: L10n.s("agent.historyMeta", lang: store.language), s.sessionId, s.messageCount, dateTimeString(s.updatedAt)))
                                                .font(.caption2.monospacedDigit())
                                                .foregroundStyle(.secondary)
                                        }
                                        Spacer()
                                        if isCurrent {
                                            Text(L10n.s("agent.current", lang: store.language))
                                                .font(.caption2)
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 2)
                                                .background(Color.accentColor.opacity(0.2))
                                                .foregroundStyle(Color.accentColor)
                                                .clipShape(Capsule())
                                        }
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)

                                Button(role: .destructive) {
                                    agent.deleteSessionById(s.sessionId)
                                } label: {
                                    Image(systemName: "trash")
                                        .foregroundStyle(.red.opacity(0.8))
                                }
                                .buttonStyle(.borderless)
                                .help(L10n.s("agent.deleteChatHelp", lang: store.language))
                            }
                            .padding(10)
                            .background(isCurrent ? Color.accentColor.opacity(0.08) : Color.primary.opacity(0.04))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }
            }
        }
        .padding(18)
        .frame(width: 560, height: 440)
    }

    private func copyWithFeedback(_ entry: AgentTimelineEntry) {
        store.copyText(entry.text, label: L10n.s("common.message", lang: store.language))
        copiedEntryId = entry.id
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            if copiedEntryId == entry.id {
                copiedEntryId = nil
            }
        }
    }

    private func timeString(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f.string(from: date)
    }

    private func dateTimeString(_ ts: Double) -> String {
        let f = DateFormatter()
        f.dateFormat = "MM/dd HH:mm"
        return f.string(from: Date(timeIntervalSince1970: ts))
    }

    // MARK: - Welcome & Self-Test Sheet

    private var emptyWelcomeView: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L10n.s("agent.welcomeTitle", lang: store.language))
                .font(.title3.bold())
            Text(L10n.s("agent.welcomeDesc", lang: store.language))
                .font(.callout)
                .foregroundStyle(.secondary)

            HStack(spacing: 8) {
                quickPromptButton(L10n.s("agent.quick.status.title", lang: store.language), L10n.s("agent.quick.status.prompt", lang: store.language))
                quickPromptButton(L10n.s("agent.quick.safety.title", lang: store.language), L10n.s("agent.quick.safety.prompt", lang: store.language))
                quickPromptButton(L10n.s("agent.quick.skill.title", lang: store.language), L10n.s("agent.quick.skill.prompt", lang: store.language))
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.04))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private func quickPromptButton(_ title: String, _ prompt: String) -> some View {
        Button(title) {
            autoScrollEnabled = true
            agent.sendPrompt(prompt)
        }
        .buttonStyle(.bordered)
        .disabled(agent.isRunning)
    }

    private var selfTestSheetView: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(L10n.s("agent.selfTestTitle", lang: store.language))
                    .font(.headline)
                Spacer()
                if agent.isRunningSelfTest {
                    ProgressView().scaleEffect(0.75)
                }
                Button(L10n.s("common.close", lang: store.language)) { showSelfTestSheet = false }
                    .buttonStyle(.bordered)
            }
            Divider()
            if let rep = agent.selfTestReport {
                HStack {
                    Image(systemName: rep.ok ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(rep.ok ? .green : .orange)
                    Text(String(format: L10n.s("agent.selfTestPassed", lang: store.language), rep.passed, rep.total))
                        .font(.callout.bold())
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(rep.checks) { c in
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: c.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                                    .foregroundStyle(c.passed ? .green : .red)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(c.name).font(.callout.weight(.medium))
                                    Text(c.detail).font(.caption.monospaced()).foregroundStyle(.secondary)
                                }
                                Spacer()
                            }
                            .padding(8)
                            .background(Color.primary.opacity(0.04))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }
            } else {
                Text(L10n.s("agent.selfTestRunning", lang: store.language)).foregroundStyle(.secondary)
            }
        }
        .padding(18)
        .frame(width: 560, height: 420)
    }

    private func effortBadgeColor(_ effort: String) -> Color {
        switch effort.lowercased() {
        case "none", "minimal": return .green
        case "low": return .blue
        case "medium": return .orange
        case "high", "xhigh", "max": return .purple
        default: return .secondary
        }
    }

    private func todoIcon(_ status: String) -> String {
        switch status {
        case "done": return "checkmark.circle.fill"
        case "in_progress": return "arrow.triangle.2.circlepath.circle.fill"
        case "failed": return "xmark.circle.fill"
        default: return "circle"
        }
    }

    private func todoColor(_ status: String) -> Color {
        switch status {
        case "done": return .green
        case "in_progress": return .orange
        case "failed": return .red
        default: return .secondary
        }
    }

    private func riskColor(_ risk: String) -> Color {
        switch risk.uppercased() {
        case "CRITICAL": return .red
        case "HIGH": return colorScheme == .dark ? .orange : Color(red: 0.78, green: 0.35, blue: 0.0)
        case "MEDIUM": return colorScheme == .dark ? .yellow : Color(red: 0.65, green: 0.43, blue: 0.0)
        default: return colorScheme == .dark ? .green : Color(red: 0.08, green: 0.52, blue: 0.25)
        }
    }
}
