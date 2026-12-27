// SPDX-License-Identifier: Apache-2.0
import SwiftUI

struct LogsView: View {
    @ObservedObject var store: ConsoleStore
    private var lang: AppLanguage { store.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Text(L10n.s("logs.title", lang: lang))
                    .font(.title2.bold())
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)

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

                Spacer()

                TextField(L10n.s("logs.filterPlaceholder", lang: lang), text: $store.logQuery)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 150)
                    .onSubmit { Task { await store.refreshLogs() } }

                Button {
                    Task { await store.refreshLogs() }
                } label: {
                    Label(L10n.s("common.refresh", lang: lang), systemImage: "arrow.clockwise")
                }
                .buttonStyle(.bordered)

                Button {
                    store.openFolder("logs")
                } label: {
                    Label(L10n.s("logs.openDir", lang: lang), systemImage: "folder")
                }
                .buttonStyle(.bordered)
            }

            HStack {
                Toggle(L10n.s("logs.autoScroll", lang: lang), isOn: $store.logAutoScroll)
                    .font(.caption)
                Picker(L10n.s("logs.lines", lang: lang), selection: $store.logLineCount) {
                    Text(String(format: L10n.s("logs.linesItem", lang: lang), 200)).tag(200)
                    Text(String(format: L10n.s("logs.linesItem", lang: lang), 500)).tag(500)
                    Text(String(format: L10n.s("logs.linesItem", lang: lang), 1000)).tag(1000)
                    Text(String(format: L10n.s("logs.linesItem", lang: lang), 3000)).tag(3000)
                    Text(String(format: L10n.s("logs.linesItem", lang: lang), 5000)).tag(5000)
                }
                .frame(width: 130)
                .onChange(of: store.logLineCount) { _, _ in
                    Task { await store.refreshLogs() }
                }
                Spacer()
                Text(String(format: L10n.s("logs.showing", lang: lang), store.logLines.count))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if store.logLines.isEmpty {
                            Text(L10n.s("logs.empty", lang: lang))
                                .font(.system(.caption, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .padding(8)
                        } else {
                            ForEach(Array(store.logLines.enumerated()), id: \.offset) { idx, line in
                                Text(line)
                                    .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .foregroundStyle(lineColor(line))
                                    .id(idx)
                            }
                        }
                    }
                    .padding(10)
                }
                .background(Color.black.opacity(0.85))
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .onChange(of: store.logLines.count) { _, count in
                    if store.logAutoScroll && count > 0 {
                        proxy.scrollTo(count - 1, anchor: .bottom)
                    }
                }
            }
        }
        .padding(20)
        .onAppear {
            Task { await store.refreshLogs() }
        }
    }

    private func lineColor(_ line: String) -> Color {
        let low = line.lowercased()
        if low.contains("error") || low.contains("traceback") || low.contains("failed") {
            return Color(red: 1.0, green: 0.45, blue: 0.45)
        }
        if low.contains("warn") {
            return .yellow
        }
        if low.contains("[engine] ready") {
            return .green
        }
        return Color(white: 0.9)
    }
}
