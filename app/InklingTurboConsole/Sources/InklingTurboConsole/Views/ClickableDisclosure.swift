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
                withAnimation(.easeInOut(duration: 0.16)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 7) {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.secondary)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        .frame(width: 12)
                    label()
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                content()
                    .padding(.top, 10)
            }
        }
    }
}

/// Shared progressive-disclosure card styled with Inkling Turbo 0.2.0 surface tokens.
struct SettingsDisclosureCard<Content: View>: View {
    @Environment(\.colorScheme) private var scheme
    let title: String
    let icon: String
    let summary: String
    var accentBadge: String? = nil
    var accentColor: Color = .secondary
    var initiallyExpanded: Bool = false
    @ViewBuilder let content: () -> Content

    var body: some View {
        ClickableDisclosure(initiallyExpanded: initiallyExpanded) {
            HStack(spacing: 9) {
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(accentBadge != nil ? accentColor : InklingTheme.brandPrimary)
                    .frame(width: 22, height: 22)
                    .background((accentBadge != nil ? accentColor : InklingTheme.brandPrimary).opacity(0.12))
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .lineLimit(1)
                if let accentBadge {
                    StatusPill(text: accentBadge, color: accentColor)
                }
                Spacer(minLength: 6)
                Text(summary)
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(Color.primary.opacity(0.06))
                    .clipShape(Capsule())
            }
        } content: {
            Rectangle()
                .fill(InklingTheme.subtleDivider(scheme))
                .frame(height: 1)
                .padding(.bottom, 8)
            content()
        }
        .padding(14)
        .background(InklingTheme.cardFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .stroke(
                    accentBadge != nil ? accentColor.opacity(0.32) : InklingTheme.cardBorder(scheme),
                    lineWidth: 1
                )
        )
        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
    }
}
