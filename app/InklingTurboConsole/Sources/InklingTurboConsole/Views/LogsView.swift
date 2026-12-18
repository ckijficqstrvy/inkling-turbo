import SwiftUI

struct LogsView: View {
    @ObservedObject var store: ConsoleStore

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Text("即時終端機日誌")
                    .font(.title2.bold())

                Picker("", selection: $store.logSource) {
                    Text("全部合併").tag("all")
                    Text("引擎").tag("engine")
                    Text("守護程式").tag("daemon")
                    Text("安全稽核").tag("safety")
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(width: 340)
                .onChange(of: store.logSource) { _, _ in
                    Task { await store.refreshLogs() }
                }

                Spacer()

                TextField("篩選關鍵字…", text: $store.logQuery)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 180)
                    .onSubmit { Task { await store.refreshLogs() } }

                Button {
                    Task { await store.refreshLogs() }
                } label: {
                    Label("重新整理", systemImage: "arrow.clockwise")
                }
                .buttonStyle(.bordered)

                Button {
                    store.openFolder("logs")
                } label: {
                    Label("開啟目錄", systemImage: "folder")
                }
                .buttonStyle(.bordered)
            }

            HStack {
                Toggle("自動捲動至底部", isOn: $store.logAutoScroll)
                    .font(.caption)
                Picker("行數", selection: $store.logLineCount) {
                    Text("200 行").tag(200)
                    Text("500 行").tag(500)
                    Text("1000 行").tag(1000)
                    Text("3000 行").tag(3000)
                    Text("5000 行").tag(5000)
                }
                .frame(width: 120)
                .onChange(of: store.logLineCount) { _, _ in
                    Task { await store.refreshLogs() }
                }
                Spacer()
                Text("共顯示 \(store.logLines.count) 行")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if store.logLines.isEmpty {
                            Text("（尚無日誌輸出）")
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
