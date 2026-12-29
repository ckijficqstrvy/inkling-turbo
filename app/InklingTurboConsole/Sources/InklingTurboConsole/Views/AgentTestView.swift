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
    private var lang: AppLanguage { store.language }

    var body: some View {
        ZStack {
            VStack(spacing: 0) {
                topStudioBar

                Divider().overlay(InklingTheme.subtleDivider(colorScheme))

                // Collapsible Todo Progress Bar
                if !agent.todos.isEmpty {
                    todoProgressBar
                    Divider().overlay(InklingTheme.subtleDivider(colorScheme))
                }

                // Centered Conversation Timeline with Guaranteed Auto-Scroll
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
                                    .frame(height: 18)
                                    .id("BOTTOM_ANCHOR")
                                    .onAppear { isBottomVisible = true }
                                    .onDisappear {
                                        isBottomVisible = false
                                        autoScrollEnabled = false
                                    }
                            }
                            .padding(.horizontal, 24)
                            .padding(.vertical, 18)
                            .frame(maxWidth: 880)
                            .frame(maxWidth: .infinity)
                        }

                        if !agent.timeline.isEmpty && (!isBottomVisible || !autoScrollEnabled) {
                            Button {
                                autoScrollEnabled = true
                                isBottomVisible = true
                                withAnimation(.easeOut(duration: 0.2)) {
                                    proxy.scrollTo("BOTTOM_ANCHOR", anchor: .bottom)
                                }
                            } label: {
                                Label(L10n.s("agent.scrollLatest", lang: lang), systemImage: "arrow.down")
                                    .font(.caption2.weight(.semibold))
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .background(.ultraThinMaterial)
                                    .overlay(Capsule().stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1))
                                    .clipShape(Capsule())
                                    .shadow(color: .black.opacity(0.18), radius: 5, y: 2)
                            }
                            .buttonStyle(.plain)
                            .padding(.bottom, 10)
                            .help(L10n.s("agent.scrollLatestHelp", lang: lang))
                        }
                    }
                    .onAppear {
                        if scrollMonitor == nil {
                            scrollMonitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { event in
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

                // Floating Centered Dynamic Composer
                composerView
            }

            // Centered Prominent Safety Approval Modal Overlay
            if let apr = agent.pendingApprovals.first {
                safetyApprovalModal(apr)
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

    // MARK: - Single Sleek Studio Top Bar (Hidden-TitleBar Safe)

    private var topStudioBar: some View {
        let curAppr = agent.safetyStatus?.config.approvalMode ?? "manual"
        let apprTint: Color = curAppr == "turbo" ? InklingTheme.warmAmber : (curAppr == "auto" ? InklingTheme.brandPrimary : InklingTheme.liveGreen)

        return HStack(spacing: 8) {
            Picker("", selection: $agent.mode) {
                Text("Agent").tag("agent")
                Text(L10n.s("agent.mode.plain", lang: lang)).tag("plain")
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .frame(width: 120)

            Picker("", selection: $agent.reasoningEffort) {
                ForEach(reasoningLevels, id: \.self) { lvl in
                    Text(
                        lvl == "default"
                            ? L10n.s("agent.effort.default", lang: lang)
                            : (lvl == "auto"
                                ? L10n.s("agent.effort.auto", lang: lang)
                                : String(format: L10n.s("agent.effort.prefix", lang: lang), lvl))
                    )
                    .tag(lvl)
                }
            }
            .labelsHidden()
            .controlSize(.small)
            .frame(minWidth: 112, idealWidth: 128, maxWidth: 148)

            Menu {
                Button("\(L10n.s("safety.mode.manual", lang: lang)) \(curAppr == "manual" ? "✓" : "")") { agent.setApprovalMode("manual") }
                Button("\(L10n.s("safety.mode.auto", lang: lang)) \(curAppr == "auto" ? "✓" : "")") { agent.setApprovalMode("auto") }
                Button("\(L10n.s("safety.mode.turbo", lang: lang)) \(curAppr == "turbo" ? "✓" : "")") { agent.setApprovalMode("turbo") }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: curAppr == "turbo" ? "bolt.shield.fill" : "shield.lefthalf.filled")
                        .font(.system(size: 11, weight: .semibold))
                    Text(L10n.s(curAppr == "turbo" ? "agent.appr.turbo" : (curAppr == "auto" ? "agent.appr.auto" : "agent.appr.manual"), lang: lang))
                        .font(.caption.weight(.medium))
                        .lineLimit(1)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(apprTint.opacity(0.13))
                .foregroundStyle(apprTint)
                .overlay(Capsule().stroke(apprTint.opacity(0.28), lineWidth: 1))
                .clipShape(Capsule())
            }
            .menuStyle(.borderlessButton)
            .fixedSize(horizontal: true, vertical: false)
            .help(L10n.s("agent.appr.help", lang: lang))

            if agent.safetyStatus?.config.sandboxMode == true {
                StatusPill(
                    text: L10n.s("agent.sandbox", lang: lang),
                    icon: "lock.doc.fill",
                    color: InklingTheme.brandPrimary
                )
                .help(L10n.s("safety.sandbox.label", lang: lang) + (agent.safetyStatus?.config.sandboxDir ?? ""))
            }

            Spacer(minLength: 6)

            if agent.undoCount > 0 {
                Button {
                    agent.undoLastFileEdit()
                } label: {
                    Label(String(format: L10n.s("agent.undo", lang: lang), agent.undoCount), systemImage: "arrow.uturn.backward")
                        .font(.caption.weight(.medium))
                        .lineLimit(1)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize(horizontal: true, vertical: false)
            }

            if agent.isPluginEnabled("conversation_fork_arena") {
                Button {
                    showArenaSheet = true
                } label: {
                    Label(L10n.s("agent.arena", lang: lang), systemImage: "flag.2.crossed")
                        .font(.caption.weight(.medium))
                        .lineLimit(1)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize(horizontal: true, vertical: false)
            }

            Button {
                Task { await agent.refreshAgentStatus() }
                showHistorySheet = true
            } label: {
                Label("\(agent.sessions.count)", systemImage: "clock.arrow.circlepath")
                    .font(.caption.weight(.medium).monospacedDigit())
                    .lineLimit(1)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .fixedSize(horizontal: true, vertical: false)
            .help(String(format: L10n.s("agent.history", lang: lang), agent.sessions.count))

            Button {
                showSelfTestSheet = true
                agent.runSelfTest(includeLiveLLM: store.status?.engine.state == "running")
            } label: {
                Image(systemName: "checkmark.shield")
                    .font(.system(size: 12, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(agent.isRunningSelfTest)
            .help(L10n.s("agent.selfTest", lang: lang))

            Button {
                agent.startNewSession()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "square.and.pencil")
                        .font(.system(size: 11, weight: .semibold))
                    Text(L10n.s("agent.newChat", lang: lang))
                        .font(.caption.weight(.semibold))
                        .lineLimit(1)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(InklingTheme.brandGradient)
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            }
            .buttonStyle(.plain)
            .fixedSize(horizontal: true, vertical: false)
        }
        .padding(.horizontal, 18)
        .padding(.top, 24)
        .padding(.bottom, 10)
        .background(InklingTheme.cardFill(colorScheme))
    }

    // MARK: - Collapsible Todo Progress Bar

    private var todoProgressBar: some View {
        let doneCount = agent.todos.filter { $0.status == "done" }.count
        return VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) { showTodos.toggle() }
            } label: {
                HStack {
                    Image(systemName: showTodos ? "chevron.down" : "chevron.right")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text(String(format: L10n.s("agent.todoProgress", lang: lang), doneCount, agent.todos.count))
                        .font(.caption.weight(.semibold))
                    Spacer()
                    ProgressView(value: Double(doneCount), total: Double(max(1, agent.todos.count)))
                        .tint(InklingTheme.brandPrimary)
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
                            .foregroundStyle(item.status == "done" ? .secondary : .primary)
                    }
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 9)
        .background(InklingTheme.brandPrimary.opacity(0.07))
    }

    // MARK: - Centered Floating Glass Composer

    private var composerView: some View {
        let busy = agent.isRunning || (store.status?.agentSummary?.busy == true)
        let hasText = !inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let canSend = hasText || !agent.pendingAttachments.isEmpty

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 7) {
                // Plugin 6: Context Token Budget HUD + Per-Turn Tool Hot Toggles
                if agent.isPluginEnabled("context_hud"), let hud = agent.contextHUD {
                    HStack(spacing: 8) {
                        Image(systemName: "gauge.with.dots.needle.33percent")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        if agent.timeline.isEmpty && hud.historyTokens == 0 {
                            Text(String(format: L10n.s("agent.hud.empty", lang: lang), hud.systemTokens + hud.skillsTokens + hud.mcpTokens, hud.maxContext / 1024))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        } else {
                            Text(String(format: L10n.s("agent.hud.full", lang: lang), hud.totalTokens, hud.maxContext / 1024, hud.utilizationPct, hud.historyTokens, hud.systemTokens + hud.skillsTokens + hud.mcpTokens))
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
                                    Image(systemName: "text.badge.plus").foregroundStyle(InklingTheme.brandPrimary)
                                    Text(String(format: L10n.s("agent.queued", lang: lang), q.prompt.isEmpty ? String(format: L10n.s("as.attachedCount", lang: lang), q.attachments.count) : q.prompt))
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
                                .background(InklingTheme.brandPrimary.opacity(0.14))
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
                                        .foregroundStyle(att.kind == "image" ? InklingTheme.vividPurple : InklingTheme.warmAmber)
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
                                .background(InklingTheme.cardElevatedFill(colorScheme))
                                .overlay(Capsule().stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1))
                                .clipShape(Capsule())
                            }
                        }
                    }
                }

                // Main floating glass composer container
                HStack(alignment: .center, spacing: 8) {
                    Menu {
                        Button {
                            agent.pickAttachments(imagesOnly: true)
                        } label: {
                            Label(L10n.s("agent.attachImage", lang: lang), systemImage: "photo")
                        }
                        Button {
                            agent.pickAttachments(imagesOnly: false)
                        } label: {
                            Label(L10n.s("agent.attachFile", lang: lang), systemImage: "doc.badge.plus")
                        }
                    } label: {
                        Image(systemName: "plus.circle.fill")
                            .font(.system(size: 20))
                            .foregroundStyle(.secondary)
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .frame(width: 24, height: 24)
                    .help(L10n.s("agent.attachHelp", lang: lang))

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
                        .help(L10n.s("agent.captureHelp", lang: lang))
                    }

                    AutoGrowingChatInput(
                        text: $inputText,
                        dynamicHeight: $composerHeight,
                        placeholder: busy
                            ? L10n.s("agent.inputPlaceholderBusy", lang: lang)
                            : L10n.s("agent.inputPlaceholder", lang: lang),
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
                                    Label(L10n.s("agent.steer", lang: lang), systemImage: "arrow.triangle.turn.up.right.diamond.fill")
                                        .font(.caption.weight(.semibold))
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(InklingTheme.warmAmber)
                                .controlSize(.small)
                            }
                            if canSend {
                                Button {
                                    queueFromInput()
                                } label: {
                                    Label(L10n.s("agent.queue", lang: lang), systemImage: "text.badge.plus")
                                        .font(.caption)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                            Button {
                                agent.stopRun()
                            } label: {
                                Label(L10n.s("sidebar.stop", lang: lang), systemImage: "stop.fill")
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
                            ZStack {
                                Circle()
                                    .fill(canSend ? AnyShapeStyle(InklingTheme.brandGradient) : AnyShapeStyle(Color.secondary.opacity(0.22)))
                                    .frame(width: 28, height: 28)
                                Image(systemName: "arrow.up")
                                    .font(.system(size: 12, weight: .bold))
                                    .foregroundStyle(.white)
                            }
                        }
                        .buttonStyle(.plain)
                        .disabled(!canSend)
                        .help(L10n.s("agent.sendHelp", lang: lang))
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(InklingTheme.cardElevatedFill(colorScheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 15, style: .continuous)
                        .stroke(
                            busy
                                ? InklingTheme.warmAmber.opacity(0.55)
                                : (canSend ? InklingTheme.brandPrimary.opacity(0.45) : InklingTheme.cardBorder(colorScheme)),
                            lineWidth: 1.2
                        )
                )
                .clipShape(RoundedRectangle(cornerRadius: 15, style: .continuous))
                .shadow(
                    color: colorScheme == .dark ? Color.black.opacity(0.28) : Color.black.opacity(0.06),
                    radius: 10,
                    y: 3
                )

                // Compact subtle status footer
                HStack(spacing: 10) {
                    Text(L10n.s(busy ? "agent.hintBusy" : "agent.hintIdle", lang: lang))
                    Text("·")
                    Label("MCP \(store.status?.agentSummary?.mcpToolCount ?? 0)", systemImage: "puzzlepiece.extension")
                    Label("Skills \(store.status?.agentSummary?.enabledSkillsCount ?? 0)", systemImage: "doc.text")
                    if busy && !agent.currentStepText.isEmpty {
                        Text("·")
                        Text(agent.currentStepText).foregroundStyle(InklingTheme.warmAmber)
                    }
                    Spacer()
                    if let notice = agent.statusNotice {
                        Text(notice).foregroundStyle(InklingTheme.brandPrimary)
                    }
                }
                .font(.caption2)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 6)
            }
            .padding(.horizontal, 24)
            .padding(.top, 8)
            .padding(.bottom, 12)
            .frame(maxWidth: 880)
            .frame(maxWidth: .infinity)
        }
        .background(InklingTheme.canvasBackground(colorScheme))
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

    // MARK: - Safety Approval Modal Overlay

    private func safetyApprovalModal(_ apr: PendingApprovalItem) -> some View {
        ZStack {
            Color.black.opacity(colorScheme == .dark ? 0.56 : 0.30)
                .ignoresSafeArea()
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 10) {
                    Image(systemName: "shield.lefthalf.filled.trianglebadge.exclamationmark")
                        .font(.system(size: 26))
                        .foregroundStyle(riskColor(apr.risk))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(String(format: L10n.s("agent.pendingTitle", lang: lang), apr.risk))
                            .font(.headline.bold())
                            .foregroundStyle(riskColor(apr.risk))
                        Text(String(format: L10n.s("agent.pendingTool", lang: lang), apr.tool))
                            .font(.callout.monospaced().weight(.semibold))
                    }
                    Spacer()
                    if agent.pendingApprovals.count > 1 {
                        StatusPill(
                            text: String(format: L10n.s("agent.pendingMore", lang: lang), agent.pendingApprovals.count),
                            color: InklingTheme.warmAmber
                        )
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
                .background(colorScheme == .dark ? Color.black.opacity(0.32) : Color(nsColor: .controlBackgroundColor))
                .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1))
                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))

                HStack(spacing: 12) {
                    Button {
                        agent.resolveApproval(id: apr.approvalId, approved: false)
                    } label: {
                        Label(L10n.s("agent.pendingDeny", lang: lang), systemImage: "xmark.circle.fill")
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
                        Label(L10n.s("agent.pendingAllow", lang: lang), systemImage: "checkmark.shield.fill")
                            .font(.callout.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(InklingTheme.liveGreen)
                    .controlSize(.large)
                }
            }
            .padding(22)
            .frame(width: 540)
            .background(InklingTheme.canvasBackground(colorScheme))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(riskColor(apr.risk).opacity(0.55), lineWidth: 1.5))
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .shadow(color: .black.opacity(0.38), radius: 26, y: 10)
        }
    }

    // MARK: - Message Rows

    @ViewBuilder
    private func messageRow(_ entry: AgentTimelineEntry, isLast: Bool) -> some View {
        if entry.role == "steer" {
            HStack(spacing: 8) {
                Image(systemName: "arrow.triangle.turn.up.right.diamond.fill")
                    .foregroundStyle(InklingTheme.warmAmber)
                Text(String(format: L10n.s("agent.steerLabel", lang: lang), entry.text))
                    .font(.caption.weight(.medium))
                Spacer()
                Text(timeString(entry.timestamp))
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(InklingTheme.warmAmber.opacity(0.13))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(InklingTheme.warmAmber.opacity(0.35), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        } else if entry.role == "user" {
            VStack(alignment: .trailing, spacing: 5) {
                HStack(spacing: 6) {
                    Button {
                        copyWithFeedback(entry)
                    } label: {
                        Image(systemName: copiedEntryId == entry.id ? "checkmark" : "doc.on.doc")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help(L10n.s("agent.copyMsgHelp", lang: lang))

                    Text(timeString(entry.timestamp))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text(L10n.s("agent.you", lang: lang))
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Image(systemName: "person.circle.fill")
                        .font(.caption)
                        .foregroundStyle(InklingTheme.brandPrimary)
                }

                if !entry.attachments.isEmpty {
                    HStack(spacing: 6) {
                        Spacer()
                        ForEach(entry.attachments) { att in
                            Label(att.name, systemImage: att.kind == "image" ? "photo.fill" : "doc.text.fill")
                                .font(.caption2)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3.5)
                                .background(InklingTheme.cardFill(colorScheme))
                                .overlay(Capsule().stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1))
                                .clipShape(Capsule())
                        }
                    }
                }

                HStack {
                    Spacer(minLength: 90)
                    Text(entry.text)
                        .font(.body)
                        .textSelection(.enabled)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(InklingTheme.brandPrimary.opacity(colorScheme == .dark ? 0.22 : 0.14))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .stroke(InklingTheme.brandPrimary.opacity(0.35), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                // Assistant Header
                HStack(spacing: 7) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(InklingTheme.brandGradient)
                            .frame(width: 20, height: 20)
                        Image(systemName: "bolt.fill")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(.white)
                    }
                    Text("Inkling Agent")
                        .font(.caption.weight(.bold))
                    Text(timeString(entry.timestamp))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    if entry.isStreaming {
                        ProgressView().controlSize(.mini)
                        Text(agent.currentStepText.isEmpty ? L10n.s("agent.generating", lang: lang) : agent.currentStepText)
                            .font(.caption2.monospaced())
                            .foregroundStyle(InklingTheme.warmAmber)
                    }
                    Spacer()
                }

                // Whole-Row Clickable Thinking Disclosure
                if !entry.thinking.isEmpty {
                    ClickableDisclosure {
                        HStack(spacing: 6) {
                            Image(systemName: "brain")
                                .font(.caption2)
                                .foregroundStyle(InklingTheme.vividPurple)
                            Text(String(format: L10n.s("agent.thinkingChars", lang: lang), entry.thinking.count))
                                .font(.caption.weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                    } content: {
                        Text(entry.thinking)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.leading, 18)
                    }
                    .padding(10)
                    .background(InklingTheme.cardFill(colorScheme))
                    .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                // Whole-Row Clickable Compact Tool Call Cards
                if !entry.tools.isEmpty {
                    VStack(alignment: .leading, spacing: 5) {
                        ForEach(entry.tools) { t in
                            ClickableDisclosure {
                                HStack(spacing: 6) {
                                    Image(systemName: t.completed ? (t.ok ? "checkmark.circle.fill" : "xmark.octagon.fill") : "gearshape.2.fill")
                                        .foregroundStyle(t.completed ? (t.ok ? InklingTheme.liveGreen : .red) : InklingTheme.warmAmber)
                                    Text(t.tool).font(.caption.monospaced().bold())
                                    StatusPill(text: t.risk, color: riskColor(t.risk), monospaced: true)
                                    Text(t.summary).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                                }
                            } content: {
                                VStack(alignment: .leading, spacing: 5) {
                                    Text(String(format: L10n.s("agent.argsPrefix", lang: lang), t.argsPreview))
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                        .textSelection(.enabled)
                                    if !t.resultPreview.isEmpty {
                                        Text(t.resultPreview)
                                            .font(.caption2.monospaced())
                                            .textSelection(.enabled)
                                            .padding(7)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(colorScheme == .dark ? Color.black.opacity(0.24) : Color(nsColor: .controlBackgroundColor))
                                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                    }
                                }
                                .padding(.leading, 18)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 8)
                            .background(InklingTheme.cardFill(colorScheme))
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        }
                    }
                }

                // Assistant Body (Rendered Markdown OR RAW)
                if !entry.text.isEmpty || entry.isStreaming {
                    Group {
                        if entry.text.isEmpty {
                            HStack(spacing: 7) {
                                ProgressView().controlSize(.small)
                                Text(agent.currentStepText.isEmpty ? L10n.s("agent.waitingFirstTok", lang: lang) : agent.currentStepText)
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
                                    store.copyText(code, label: L10n.s("common.codeCopied", lang: lang))
                                }
                            )
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(15)
                    .background(InklingTheme.cardFill(colorScheme))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                }

                // Plugin 1: Execution Waterfall Timeline Bar
                if agent.isPluginEnabled("execution_waterfall"), !entry.waterfall.isEmpty {
                    waterfallView(entry.waterfall)
                }

                // Auto-routed thinking effort + live GPU K-Core precision badge
                if (entry.routedEffort != nil && !(entry.routedEffort?.isEmpty ?? true)) || entry.metrics?.finalCoreK != nil {
                    HStack(spacing: 6) {
                        if let eff = entry.routedEffort, !eff.isEmpty {
                            let routeText: String = {
                                if entry.routedEscalated, let from = entry.routedFromEffort, !from.isEmpty, from != eff {
                                    return String(format: L10n.s("agent.routedEscalated", lang: lang), from, eff)
                                }
                                return String(format: L10n.s("agent.routed", lang: lang), eff)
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
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3.5)
                            .background(effortBadgeColor(eff).opacity(0.13))
                            .foregroundStyle(effortBadgeColor(eff))
                            .clipShape(Capsule())
                            .lineLimit(1)
                        }

                        if let fk = entry.metrics?.finalCoreK {
                            let bk = entry.metrics?.baseCoreK ?? fk
                            let escalatedMid = (entry.metrics?.kEscalations ?? 0) > 0 && fk > bk
                            let kTint: Color = fk >= 6 ? InklingTheme.vividPurple : (fk == 5 ? InklingTheme.brandPrimary : InklingTheme.brandSecondary)
                            let kLabel = escalatedMid ? "GPU K\(bk)→K\(fk)" : "GPU K=\(fk)"
                            StatusPill(
                                text: kLabel,
                                icon: escalatedMid ? "arrow.up.right.circle.fill" : "cpu",
                                color: kTint,
                                monospaced: true
                            )
                        }
                    }
                }

                // Speed Metrics + MD/RAW + Copy + Fork + Regenerate Footer
                if !entry.text.isEmpty || entry.metrics != nil {
                    HStack(spacing: 8) {
                        if let m = entry.metrics, m.decodeTps > 0 {
                            HStack(spacing: 6) {
                                Image(systemName: "bolt.fill")
                                    .foregroundStyle(InklingTheme.brandSecondary)
                                Text(String(format: "%.1f tok/s", m.decodeTps))
                                    .fontWeight(.bold)
                                    .foregroundStyle(.primary)
                                if m.ttftMs > 0 {
                                    Text(String(format: L10n.s("agent.ttftFmt", lang: lang), m.ttftMs / 1000.0))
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
                            Label(entry.showRaw ? L10n.s("agent.showMd", lang: lang) : "RAW", systemImage: entry.showRaw ? "doc.richtext" : "chevron.left.forwardslash.chevron.right")
                                .font(.caption2)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)

                        Button {
                            copyWithFeedback(entry)
                        } label: {
                            Label(L10n.s(copiedEntryId == entry.id ? "common.copied" : "common.copy", lang: lang), systemImage: copiedEntryId == entry.id ? "checkmark" : "doc.on.doc")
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
                                Label(L10n.s("agent.fork", lang: lang), systemImage: "arrow.triangle.branch")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                            .help(L10n.s("agent.forkHelp", lang: lang))
                        }

                        if isLast && !entry.isStreaming && !agent.isRunning {
                            Button {
                                agent.regenerateLast()
                            } label: {
                                Label(L10n.s("agent.retry", lang: lang), systemImage: "arrow.clockwise")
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
            .padding(.trailing, 20)
        }
    }

    // MARK: - v0.2.0 Hero Welcome Canvas

    private var emptyWelcomeView: some View {
        let engineRunning = store.status?.engine.state == "running"
        let engineStarting = store.status?.engine.state == "starting"

        return VStack(alignment: .center, spacing: 20) {
            Spacer().frame(height: 16)

            // Glowing brand emblem
            ZStack {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(InklingTheme.brandGradient)
                    .frame(width: 56, height: 56)
                    .shadow(color: InklingTheme.brandPrimary.opacity(0.42), radius: 16, y: 5)
                Image(systemName: "bolt.fill")
                    .font(.system(size: 26, weight: .bold))
                    .foregroundStyle(.white)
            }

            VStack(spacing: 8) {
                StatusPill(
                    text: L10n.s("v02.agent.welcomeBadge", lang: lang),
                    icon: "sparkles",
                    color: InklingTheme.brandPrimary,
                    monospaced: true
                )
                Text(L10n.s("agent.welcomeTitle", lang: lang))
                    .font(.system(size: 22, weight: .bold, design: .rounded))
                    .multilineTextAlignment(.center)
                Text(L10n.s("agent.welcomeDesc", lang: lang))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 560)
            }

            // One-click Autopilot Engine Launch card when engine is stopped
            if !engineRunning && !engineStarting {
                HStack(spacing: 14) {
                    Image(systemName: "wand.and.stars")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(InklingTheme.brandPrimary)
                        .frame(width: 36, height: 36)
                        .background(InklingTheme.brandPrimary.opacity(0.14))
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                    VStack(alignment: .leading, spacing: 2) {
                        Text(L10n.s("v02.autopilot.title", lang: lang))
                            .font(.callout.weight(.semibold))
                        Text(L10n.s("v02.agent.engineOfflineHint", lang: lang))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        store.autoOptimizeForHardware(applyAndRestart: true)
                    } label: {
                        Label(L10n.s("v02.autopilot.btnApply", lang: lang), systemImage: "bolt.fill")
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 7)
                            .background(InklingTheme.brandGradient)
                            .foregroundStyle(.white)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
                .padding(14)
                .frame(maxWidth: 680)
                .background(InklingTheme.cardFill(colorScheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 13, style: .continuous)
                        .stroke(InklingTheme.brandPrimary.opacity(0.32), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
            }

            // 3 Glass Quick Starter Cards
            HStack(spacing: 12) {
                starterCard(
                    icon: "cpu",
                    tint: InklingTheme.brandPrimary,
                    title: L10n.s("agent.quick.status.title", lang: lang),
                    prompt: L10n.s("agent.quick.status.prompt", lang: lang)
                )
                starterCard(
                    icon: "shield.checkered",
                    tint: InklingTheme.liveGreen,
                    title: L10n.s("agent.quick.safety.title", lang: lang),
                    prompt: L10n.s("agent.quick.safety.prompt", lang: lang)
                )
                starterCard(
                    icon: "sparkles.rectangle.stack",
                    tint: InklingTheme.vividPurple,
                    title: L10n.s("agent.quick.skill.title", lang: lang),
                    prompt: L10n.s("agent.quick.skill.prompt", lang: lang)
                )
            }
            .frame(maxWidth: 740)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
    }

    private func starterCard(icon: String, tint: Color, title: String, prompt: String) -> some View {
        Button {
            autoScrollEnabled = true
            agent.sendPrompt(prompt)
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: icon)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(tint)
                        .frame(width: 26, height: 26)
                        .background(tint.opacity(0.14))
                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    Spacer()
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.tertiary)
                }
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Text(prompt)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)
            }
            .padding(13)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(InklingTheme.cardFill(colorScheme))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(agent.isRunning)
    }

    // MARK: - Plugin Helper Views (Context Hot Toggle, Waterfall, A/B Arena)

    private func hotTogglePill(_ title: String, isOn: Binding<Bool>) -> some View {
        Button {
            isOn.wrappedValue.toggle()
            Task { await agent.refreshContextHUD() }
        } label: {
            Text(title)
                .font(.caption2.weight(.semibold))
                .padding(.horizontal, 7)
                .padding(.vertical, 2.5)
                .background(isOn.wrappedValue ? InklingTheme.brandPrimary.opacity(0.20) : Color.primary.opacity(0.06))
                .foregroundStyle(isOn.wrappedValue ? InklingTheme.brandPrimary : .secondary)
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    private func waterfallView(_ spans: [WaterfallSpan]) -> some View {
        let totalMs = max(1.0, spans.map { $0.startMs + $0.durationMs }.max() ?? 1.0)
        return ClickableDisclosure {
            HStack(spacing: 8) {
                Text(String(format: L10n.s("agent.waterfall", lang: lang), spans.count, totalMs / 1000.0))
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
        .padding(.vertical, 7)
        .background(InklingTheme.cardFill(colorScheme))
        .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).stroke(InklingTheme.cardBorder(colorScheme), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
    }

    private func spanColor(_ kind: String) -> Color {
        switch kind {
        case "prefill": return InklingTheme.brandPrimary
        case "decode": return InklingTheme.liveGreen
        case "tool": return InklingTheme.warmAmber
        case "mcp": return InklingTheme.vividPurple
        case "audit", "approval": return .red
        default: return .gray
        }
    }

    // MARK: - Sheets (Arena, History, Self-Test)

    private var arenaSheetView: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(L10n.s("agent.arenaTitle", lang: lang), systemImage: "flag.2.crossed")
                    .font(.headline)
                Spacer()
                Button(L10n.s("common.close", lang: lang)) { showArenaSheet = false }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            HStack(spacing: 10) {
                Picker(L10n.s("agent.configA", lang: lang), selection: $arenaEffortA) {
                    ForEach(["none", "low", "medium", "high"], id: \.self) { Text(String(format: L10n.s("agent.effort.prefix", lang: lang), $0)).tag($0) }
                }
                .frame(width: 160)
                Picker(L10n.s("agent.configB", lang: lang), selection: $arenaEffortB) {
                    ForEach(["none", "low", "medium", "high"], id: \.self) { Text(String(format: L10n.s("agent.effort.prefix", lang: lang), $0)).tag($0) }
                }
                .frame(width: 160)
                Spacer()
                Button {
                    agent.runArena(prompt: arenaPrompt, effortA: arenaEffortA, effortB: arenaEffortB)
                } label: {
                    Label(L10n.s(agent.isRunningArena ? "agent.arenaRunning" : "agent.arenaRun", lang: lang), systemImage: "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(agent.isRunningArena || arenaPrompt.trimmingCharacters(in: .whitespaces).isEmpty)
            }

            TextField(L10n.s("agent.arenaPromptPh", lang: lang), text: $arenaPrompt)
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
                                Text(String(format: L10n.s("agent.arenaMetrics", lang: lang), item.metrics.decodeTps ?? 0, (item.metrics.ttftMs ?? 0) / 1000.0, item.thinkingChars))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            ScrollView {
                                if item.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                    Text(item.thinkingChars > 0
                                        ? String(format: L10n.s("agent.arenaThinkOnly", lang: lang), item.thinkingChars)
                                        : L10n.s("agent.arenaEmpty", lang: lang))
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                } else {
                                    MarkdownMessageView(markdown: item.content)
                                }
                            }
                            .padding(10)
                            .background(InklingTheme.cardFill(colorScheme))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            } else if agent.isRunningArena {
                VStack(spacing: 8) {
                    Spacer()
                    ProgressView(String(format: L10n.s("agent.arenaBusy", lang: lang), arenaEffortA, arenaEffortB))
                    Text(L10n.s("agent.arenaWaitHint", lang: lang))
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
                VStack { Spacer(); Text(L10n.s("agent.arenaEmptyHint", lang: lang)).foregroundStyle(.secondary); Spacer() }
                    .frame(maxWidth: .infinity)
            }
        }
        .padding(18)
        .frame(width: 760, height: 500)
    }

    private var historySheetView: some View {
        let filtered = agent.sessions.filter { s in
            historyQuery.trimmingCharacters(in: .whitespaces).isEmpty
                || s.title.localizedCaseInsensitiveContains(historyQuery)
                || s.sessionId.localizedCaseInsensitiveContains(historyQuery)
        }
        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(L10n.s("agent.historyTitle", lang: lang), systemImage: "clock.arrow.circlepath")
                    .font(.headline)
                Spacer()
                Button {
                    agent.startNewSession()
                    showHistorySheet = false
                } label: {
                    Label(L10n.s("agent.newChat", lang: lang), systemImage: "square.and.pencil")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)

                Button(L10n.s("common.close", lang: lang)) { showHistorySheet = false }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            TextField(L10n.s("agent.historySearch", lang: lang), text: $historyQuery)
                .textFieldStyle(.roundedBorder)

            Divider()

            if filtered.isEmpty {
                VStack(spacing: 8) {
                    Spacer()
                    Text(L10n.s("agent.historyEmpty", lang: lang))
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
                                            .foregroundStyle(isCurrent ? InklingTheme.brandPrimary : .secondary)
                                        VStack(alignment: .leading, spacing: 3) {
                                            Text(s.title)
                                                .font(.callout.weight(isCurrent ? .bold : .medium))
                                                .lineLimit(1)
                                            Text(String(format: L10n.s("agent.historyMeta", lang: lang), s.sessionId, s.messageCount, dateTimeString(s.updatedAt)))
                                                .font(.caption2.monospacedDigit())
                                                .foregroundStyle(.secondary)
                                        }
                                        Spacer()
                                        if isCurrent {
                                            StatusPill(text: L10n.s("agent.current", lang: lang), color: InklingTheme.brandPrimary)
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
                                .help(L10n.s("agent.deleteChatHelp", lang: lang))
                            }
                            .padding(10)
                            .background(isCurrent ? InklingTheme.brandPrimary.opacity(0.10) : InklingTheme.cardFill(colorScheme))
                            .overlay(
                                RoundedRectangle(cornerRadius: 9, style: .continuous)
                                    .stroke(isCurrent ? InklingTheme.brandPrimary.opacity(0.32) : InklingTheme.cardBorder(colorScheme), lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                        }
                    }
                }
            }
        }
        .padding(18)
        .frame(width: 560, height: 440)
    }

    private var selfTestSheetView: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(L10n.s("agent.selfTestTitle", lang: lang))
                    .font(.headline)
                Spacer()
                if agent.isRunningSelfTest {
                    ProgressView().scaleEffect(0.75)
                }
                Button(L10n.s("common.close", lang: lang)) { showSelfTestSheet = false }
                    .buttonStyle(.bordered)
            }
            Divider()
            if let rep = agent.selfTestReport {
                HStack {
                    Image(systemName: rep.ok ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(rep.ok ? InklingTheme.liveGreen : InklingTheme.warmAmber)
                    Text(String(format: L10n.s("agent.selfTestPassed", lang: lang), rep.passed, rep.total))
                        .font(.callout.bold())
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(rep.checks) { c in
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: c.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                                    .foregroundStyle(c.passed ? InklingTheme.liveGreen : .red)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(c.name).font(.callout.weight(.medium))
                                    Text(c.detail).font(.caption.monospaced()).foregroundStyle(.secondary)
                                }
                                Spacer()
                            }
                            .padding(9)
                            .background(InklingTheme.cardFill(colorScheme))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }
            } else {
                Text(L10n.s("agent.selfTestRunning", lang: lang)).foregroundStyle(.secondary)
            }
        }
        .padding(18)
        .frame(width: 560, height: 420)
    }

    // MARK: - Formatting & Semantic Colors

    private func copyWithFeedback(_ entry: AgentTimelineEntry) {
        store.copyText(entry.text, label: L10n.s("common.message", lang: lang))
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

    private func effortBadgeColor(_ effort: String) -> Color {
        switch effort.lowercased() {
        case "none", "minimal": return InklingTheme.liveGreen
        case "low": return InklingTheme.brandPrimary
        case "medium": return InklingTheme.warmAmber
        case "high", "xhigh", "max": return InklingTheme.vividPurple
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
        case "done": return InklingTheme.liveGreen
        case "in_progress": return InklingTheme.warmAmber
        case "failed": return .red
        default: return .secondary
        }
    }

    private func riskColor(_ risk: String) -> Color {
        switch risk.uppercased() {
        case "CRITICAL": return .red
        case "HIGH": return colorScheme == .dark ? InklingTheme.warmAmber : Color(red: 0.78, green: 0.35, blue: 0.0)
        case "MEDIUM": return colorScheme == .dark ? .yellow : Color(red: 0.65, green: 0.43, blue: 0.0)
        default: return colorScheme == .dark ? InklingTheme.liveGreen : Color(red: 0.08, green: 0.52, blue: 0.25)
        }
    }
}
