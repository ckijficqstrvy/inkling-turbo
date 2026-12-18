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
