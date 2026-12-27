// SPDX-License-Identifier: Apache-2.0
import AppKit
import SwiftUI

/// Block-level native SwiftUI Markdown renderer with:
/// - Fenced code blocks + language badge + one-click Copy button
/// - Headings (# .. ####), bullet & numbered lists, blockquotes, tables, horizontal rules
/// - Inline bold / italic / code / links via AttributedString
struct MarkdownMessageView: View {
    @Environment(\.colorScheme) private var colorScheme
    let markdown: String
    var onCopyCode: ((String) -> Void)? = nil

    private enum Block: Identifiable {
        case heading(id: Int, level: Int, text: String)
        case code(id: Int, lang: String, code: String)
        case quote(id: Int, text: String)
        case listItem(id: Int, marker: String, indent: Int, text: String)
        case table(id: Int, headers: [String], rows: [[String]])
        case divider(id: Int)
        case paragraph(id: Int, text: String)

        var id: Int {
            switch self {
            case .heading(let i, _, _),
                 .code(let i, _, _),
                 .quote(let i, _),
                 .listItem(let i, _, _, _),
                 .table(let i, _, _),
                 .divider(let i),
                 .paragraph(let i, _):
                return i
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(parseBlocks(markdown)) { block in
                switch block {
                case .heading(_, let level, let text):
                    inlineMarkdown(text)
                        .font(headingFont(level))
                        .padding(.top, level <= 2 ? 4 : 2)
                        .textSelection(.enabled)

                case .code(_, let lang, let code):
                    codeBlockView(lang: lang, code: code)

                case .quote(_, let text):
                    HStack(alignment: .top, spacing: 8) {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Color.accentColor.opacity(0.65))
                            .frame(width: 3)
                        inlineMarkdown(text)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                    .padding(.vertical, 2)

                case .listItem(_, let marker, let indent, let text):
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(marker)
                            .font(.body.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(minWidth: 16, alignment: .trailing)
                        inlineMarkdown(text)
                            .font(.body)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.leading, CGFloat(indent * 14))

                case .table(_, let headers, let rows):
                    tableView(headers: headers, rows: rows)

                case .divider:
                    Divider().padding(.vertical, 2)

                case .paragraph(_, let text):
                    inlineMarkdown(text)
                        .font(.body)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func codeBlockView(lang: String, code: String) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(lang.isEmpty ? "code" : lang)
                    .font(.caption2.monospaced().weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    if let onCopyCode {
                        onCopyCode(code)
                    } else {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(code, forType: .string)
                    }
                } label: {
                    Label(L10n.s("common.copyCode"), systemImage: "doc.on.doc")
                        .font(.caption2)
                }
                .buttonStyle(.borderless)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.primary.opacity(0.06))

            Divider().opacity(0.4)

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(size: 12.5, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(colorScheme == .dark ? Color.black.opacity(0.28) : Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.primary.opacity(colorScheme == .dark ? 0.14 : 0.18), lineWidth: 1)
        )
    }

    private func tableView(headers: [String], rows: [[String]]) -> some View {
        ScrollView(.horizontal, showsIndicators: true) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 0) {
                    ForEach(Array(headers.enumerated()), id: \.offset) { _, h in
                        inlineMarkdown(h)
                            .font(.caption.bold())
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .frame(minWidth: 90, alignment: .leading)
                    }
                }
                .background(Color.primary.opacity(0.08))

                ForEach(Array(rows.enumerated()), id: \.offset) { rIdx, row in
                    Divider().opacity(0.35)
                    HStack(spacing: 0) {
                        ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                            inlineMarkdown(cell)
                                .font(.caption)
                                .textSelection(.enabled)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .frame(minWidth: 90, alignment: .leading)
                        }
                    }
                    .background(rIdx % 2 == 1 ? Color.primary.opacity(0.025) : Color.clear)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color.primary.opacity(0.12), lineWidth: 1)
            )
        }
    }

    private func inlineMarkdown(_ raw: String) -> Text {
        let opts = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        if let attr = try? AttributedString(markdown: raw, options: opts) {
            return Text(attr)
        }
        return Text(raw)
    }

    private func headingFont(_ level: Int) -> Font {
        switch level {
        case 1: return .title3.bold()
        case 2: return .headline.bold()
        case 3: return .callout.bold()
        default: return .subheadline.bold()
        }
    }

    private func parseBlocks(_ raw: String) -> [Block] {
        let lines = raw.components(separatedBy: "\n")
        var blocks: [Block] = []
        var idCounter = 0
        func nextId() -> Int { defer { idCounter += 1 }; return idCounter }

        var i = 0
        var paraBuf: [String] = []

        func flushPara() {
            if !paraBuf.isEmpty {
                blocks.append(.paragraph(id: nextId(), text: paraBuf.joined(separator: "\n")))
                paraBuf.removeAll()
            }
        }

        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Fenced code block
            if trimmed.hasPrefix("```") {
                flushPara()
                let lang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var codeLines: [String] = []
                i += 1
                while i < lines.count {
                    if lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                        i += 1
                        break
                    }
                    codeLines.append(lines[i])
                    i += 1
                }
                blocks.append(.code(id: nextId(), lang: lang, code: codeLines.joined(separator: "\n")))
                continue
            }

            if trimmed.isEmpty {
                flushPara()
                i += 1
                continue
            }

            // Horizontal rule
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                flushPara()
                blocks.append(.divider(id: nextId()))
                i += 1
                continue
            }

            // Heading
            if trimmed.hasPrefix("#") {
                let hashes = trimmed.prefix(while: { $0 == "#" })
                if hashes.count >= 1 && hashes.count <= 4 {
                    let rest = String(trimmed.dropFirst(hashes.count))
                    if rest.hasPrefix(" ") {
                        flushPara()
                        blocks.append(.heading(id: nextId(), level: hashes.count, text: rest.trimmingCharacters(in: .whitespaces)))
                        i += 1
                        continue
                    }
                }
            }

            // Blockquote
            if trimmed.hasPrefix("> ") {
                flushPara()
                var qLines: [String] = []
                while i < lines.count && lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(">") {
                    let t = lines[i].trimmingCharacters(in: .whitespaces)
                    qLines.append(String(t.dropFirst()).trimmingCharacters(in: .whitespaces))
                    i += 1
                }
                blocks.append(.quote(id: nextId(), text: qLines.joined(separator: "\n")))
                continue
            }

            // Table (header | sep | rows)
            if trimmed.contains("|"), i + 1 < lines.count, isTableSeparator(lines[i + 1]) {
                flushPara()
                let headers = splitTableRow(trimmed)
                i += 2
                var rows: [[String]] = []
                while i < lines.count {
                    let rTrim = lines[i].trimmingCharacters(in: .whitespaces)
                    if rTrim.isEmpty || !rTrim.contains("|") { break }
                    rows.append(splitTableRow(rTrim))
                    i += 1
                }
                blocks.append(.table(id: nextId(), headers: headers, rows: rows))
                continue
            }

            // Bullet list
            let leadingSpaces = line.prefix(while: { $0 == " " || $0 == "\t" }).count
            if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") || trimmed.hasPrefix("• ") {
                flushPara()
                let text = String(trimmed.dropFirst(2))
                blocks.append(.listItem(id: nextId(), marker: "•", indent: min(3, leadingSpaces / 2), text: text))
                i += 1
                continue
            }

            // Numbered list
            if let dotIdx = trimmed.firstIndex(of: "."),
               dotIdx > trimmed.startIndex,
               trimmed[..<dotIdx].allSatisfy({ $0.isNumber }) {
                let afterDot = trimmed.index(after: dotIdx)
                if afterDot < trimmed.endIndex && trimmed[afterDot] == " " {
                    flushPara()
                    let num = String(trimmed[...dotIdx])
                    let text = String(trimmed[trimmed.index(after: afterDot)...])
                    blocks.append(.listItem(id: nextId(), marker: num, indent: min(3, leadingSpaces / 2), text: text))
                    i += 1
                    continue
                }
            }

            paraBuf.append(line)
            i += 1
        }
        flushPara()
        return blocks
    }

    private func isTableSeparator(_ line: String) -> Bool {
        let t = line.trimmingCharacters(in: .whitespaces)
        return t.contains("-") && t.contains("|") && t.allSatisfy { $0 == "|" || $0 == "-" || $0 == ":" || $0 == " " }
    }

    private func splitTableRow(_ line: String) -> [String] {
        var s = line.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("|") { s.removeFirst() }
        if s.hasSuffix("|") { s.removeLast() }
        return s.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }
}
