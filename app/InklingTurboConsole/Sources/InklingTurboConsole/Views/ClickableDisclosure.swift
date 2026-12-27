// SPDX-License-Identifier: Apache-2.0
import SwiftUI

/// Whole-row clickable disclosure control for macOS:
/// Clicking the chevron, icon, OR anywhere on the title text expands/collapses cleanly.
struct ClickableDisclosure<LabelContent: View, BodyContent: View>: View {
    @State private var isExpanded: Bool
    let label: () -> LabelContent
    let content: () -> BodyContent

    init(
        initiallyExpanded: Bool = false,
        @ViewBuilder label: @escaping () -> LabelContent,
        @ViewBuilder content: @escaping () -> BodyContent
    ) {
        self._isExpanded = State(initialValue: initiallyExpanded)
        self.label = label
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.14)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 12)
                    label()
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                content()
                    .padding(.top, 6)
            }
        }
    }
}

/// Shared progressive-disclosure card used across Engine, Gateway, Safety, and MCP settings.
struct SettingsDisclosureCard<Content: View>: View {
    let title: String
    let icon: String
    let summary: String
    var accentBadge: String? = nil
    var accentColor: Color = .secondary
    var initiallyExpanded: Bool = false
    @ViewBuilder let content: () -> Content

    var body: some View {
        ClickableDisclosure(initiallyExpanded: initiallyExpanded) {
            HStack(spacing: 8) {
                Image(systemName: icon)
                    .foregroundStyle(accentBadge != nil ? accentColor : .secondary)
                    .frame(width: 16)
                Text(title)
                    .font(.callout.weight(.semibold))
                    .lineLimit(1)
                if let accentBadge {
                    Text(accentBadge)
                        .font(.caption2.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(accentColor.opacity(0.18))
                        .foregroundStyle(accentColor)
                        .clipShape(Capsule())
                        .fixedSize()
                }
                Spacer(minLength: 6)
                Text(summary)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.primary.opacity(0.06))
                    .clipShape(Capsule())
            }
        } content: {
            Divider().padding(.bottom, 6)
            content()
        }
        .padding(12)
        .background(Color.primary.opacity(0.03))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(accentBadge != nil ? accentColor.opacity(0.35) : Color.secondary.opacity(0.16), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}
