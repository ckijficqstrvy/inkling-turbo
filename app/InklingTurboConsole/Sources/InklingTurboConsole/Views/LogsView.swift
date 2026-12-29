// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct LogsView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var store: ConsoleStore
    @State private var levelFilter: String = "all" // all | warn | error
    private var lang: AppLanguage { store.language }

    private var displayedLines: [String] {
        switch levelFilter {
        case "warn":
            return store.logLines.filter {
                let low = $0.lowercased()
                return low.contains("warn") || low.contains("error") || low.contains("traceback") || low.contains("failed")
            }
        case "error":
            return store.logLines.filter {
                let low = $0.lowercased()
                return low.contains("error") || low.contains("traceback") || low.contains("failed") || low.contains("exception")
            }
        default:
            return store.logLines
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            PageHeaderBar(
                title: L10n.s("logs.title", lang: lang),
                subtitle: String(format: L10n.s("logs.showing", lang: lang), displayedLines.count),
                badge: store.logSource.uppercased(),
                badgeColor: InklingTheme.brandPrimary
            ) {
                HStack(spacing: 8) {
                    Button {
                        let text = displayedLines.joined(separator: "\n")
                        store.copyText(text, label: L10n.s("v02.logs.copyAll", lang: lang))
                    } label: {
                        Label(L10n.s("v02.logs.copyAll", lang: lang), systemImage: "doc.on.doc")
                            .font(.caption.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(displayedLines.isEmpty)

                    Button {
                        Task { await store.refreshLogs() }
                    } label: {
                        Label(L10n.s("common.refresh", lang: lang), systemImage: "arrow.clockwise")
                            .font(.caption.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        store.openFolder("logs")
                    } label: {
                        Label(L10n.s("logs.openDir", lang: lang), systemImage: "folder")
                            .font(.caption.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }

            // Sleek Filter & Control Bar
            VStack(spacing: 10) {
                HStack(spacing: 12) {
                    Picker("", selection: $store.logSource) {
                        Text(L10n.s("logs.all", lang: lang)).tag("all")
                        Text(L10n.s("logs.engine", lang: lang)).tag("engine")
                        Text(L10n.s("logs.daemon", lang: lang)).tag("daemon")
                        Text(L10n.s("logs.safety", lang: lang)).tag("safety")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 300)
                    .onChange(of: store.logSource) { _, _ in
                        Task { await store.refreshLogs() }
                    }

                    // Severity level pills
                    HStack(spacing: 4) {
                        levelPill("all", title: L10n.s("v02.logs.levelAll", lang: lang), tint: InklingTheme.brandPrimary)
                        levelPill("warn", title: L10n.s("v02.logs.levelWarn", lang: lang), tint: InklingTheme.warmAmber)
                        levelPill("error", title: L10n.s("v02.logs.levelErr", lang: lang), tint: .red)
                    }

                    Spacer()

                    HStack(spacing: 6) {
                        Image(systemName: "magnifyingglass")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        TextField(L10n.s("logs.filterPlaceholder", lang: lang), text: $store.logQuery)
                            .textFieldStyle(.plain)
                            .font(.caption)
                            .frame(width: 150)
                            .onSubmit { Task { await store.refreshLogs() } }
                        if !store.logQuery.isEmpty {
                            Button {
                                store.logQuery = ""
                                Task { await store.refreshLogs() }
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(InklingTheme.cardElevatedFill(scheme))
                    .overlay(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                }

                HStack(spacing: 14) {
                    Toggle(L10n.s("logs.autoScroll", lang: lang), isOn: $store.logAutoScroll)
                        .font(.caption)
                        .toggleStyle(.checkbox)

                    Picker(L10n.s("logs.lines", lang: lang), selection: $store.logLineCount) {
                        Text(String(format: L10n.s("logs.linesItem", lang: lang), 200)).tag(200)
                        Text(String(format: L10n.s("logs.linesItem", lang: lang), 500)).tag(500)
                        Text(String(format: L10n.s("logs.linesItem", lang: lang), 1000)).tag(1000)
                        Text(String(format: L10n.s("logs.linesItem", lang: lang), 3000)).tag(3000)
                        Text(String(format: L10n.s("logs.linesItem", lang: lang), 5000)).tag(5000)
                    }
                    .font(.caption)
                    .frame(width: 148)
                    .onChange(of: store.logLineCount) { _, _ in
                        Task { await store.refreshLogs() }
                    }

                    Spacer()

                    Text(String(format: L10n.s("logs.showing", lang: lang), displayedLines.count))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            .padding(12)
            .background(InklingTheme.cardFill(scheme))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            // Obsidian Terminal Pane
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 3) {
                        if displayedLines.isEmpty {
                            Text(L10n.s("logs.empty", lang: lang))
                                .font(.system(.caption, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .padding(14)
                        } else {
                            ForEach(Array(displayedLines.enumerated()), id: \.offset) { idx, line in
                                HStack(alignment: .top, spacing: 10) {
                                    Text("\(idx + 1)")
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundStyle(Color.white.opacity(0.28))
                                        .frame(width: 36, alignment: .trailing)
                                    Text(line)
                                        .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                                        .textSelection(.enabled)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .foregroundStyle(lineColor(line))
                                }
                                .id(idx)
                            }
                        }
                    }
                    .padding(12)
                }
                .background(Color(red: 0.052, green: 0.060, blue: 0.078))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Color.white.opacity(0.10), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .onChange(of: displayedLines.count) { _, count in
                    if store.logAutoScroll && count > 0 {
                        proxy.scrollTo(count - 1, anchor: .bottom)
                    }
                }
            }
        }
        .padding(.horizontal, 24)
        .padding(.top, 26)
        .padding(.bottom, 20)
        .onAppear {
            Task { await store.refreshLogs() }
        }
    }

    private func levelPill(_ id: String, title: String, tint: Color) -> some View {
        let active = levelFilter == id
        return Button {
            levelFilter = id
        } label: {
            Text(title)
                .font(.caption2.weight(.semibold))
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(active ? tint.opacity(0.18) : Color.clear)
                .foregroundStyle(active ? tint : .secondary)
                .overlay(
                    Capsule().stroke(active ? tint.opacity(0.45) : InklingTheme.cardBorder(scheme), lineWidth: 1)
                )
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    private func lineColor(_ line: String) -> Color {
        let low = line.lowercased()
        if low.contains("error") || low.contains("traceback") || low.contains("failed") || low.contains("exception") {
            return Color(red: 1.0, green: 0.48, blue: 0.48)
        }
        if low.contains("warn") {
            return Color(red: 1.0, green: 0.80, blue: 0.34)
        }
        if low.contains("[engine] ready") || low.contains("ready") {
            return Color(red: 0.38, green: 0.90, blue: 0.56)
        }
        return Color(white: 0.88)
    }
}
