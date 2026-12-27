// SPDX-License-Identifier: Apache-2.0
import AppKit
import SwiftUI

/// Native macOS auto-growing multiline input:
/// - Starts compact at 1 line (~30 pt) and dynamically grows up to `maxHeight`
/// - `Enter` submits (IME-safe: ignores `Enter` while Zhuyin/Pinyin composition is active)
/// - `Shift + Enter` inserts a newline
struct AutoGrowingChatInput: NSViewRepresentable {
    @Binding var text: String
    @Binding var dynamicHeight: CGFloat
    var placeholder: String = L10n.s("agent.inputPlaceholder")
    var minHeight: CGFloat = 30
    var maxHeight: CGFloat = 140
    var isDisabled: Bool = false
    var onSubmit: () -> Void
    var onPasteImage: (() -> Bool)? = nil

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    func makeNSView(context: Context) -> NSScrollView {
        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder

        let textView = SubmitTextView()
        textView.delegate = context.coordinator
        textView.isRichText = false
        textView.allowsUndo = true
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.isAutomaticTextReplacementEnabled = false
        textView.font = NSFont.systemFont(ofSize: 13.5)
        textView.textColor = NSColor.labelColor
        textView.insertionPointColor = NSColor.controlAccentColor
        textView.drawsBackground = false
        textView.textContainerInset = NSSize(width: 4, height: 6)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.lineFragmentPadding = 4
        textView.placeholderText = placeholder
        textView.onSubmit = { [weak coordinator = context.coordinator] in
            coordinator?.handleSubmit()
        }
        textView.onPasteImage = { [weak coordinator = context.coordinator] in
            coordinator?.parent.onPasteImage?() ?? false
        }

        scrollView.documentView = textView
        context.coordinator.textView = textView
        DispatchQueue.main.async {
            context.coordinator.recalculateHeight()
        }
        return scrollView
    }

    func updateNSView(_ nsView: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let textView = context.coordinator.textView else { return }
        if textView.placeholderText != placeholder {
            textView.placeholderText = placeholder
            textView.needsDisplay = true
        }
        if textView.string != text && !textView.hasMarkedText() {
            textView.string = text
            context.coordinator.recalculateHeight()
        }
        textView.isEditable = !isDisabled
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: AutoGrowingChatInput
        weak var textView: SubmitTextView?

        init(_ parent: AutoGrowingChatInput) {
            self.parent = parent
        }

        func textDidChange(_ notification: Notification) {
            guard let tv = textView else { return }
            if parent.text != tv.string {
                parent.text = tv.string
            }
            recalculateHeight()
        }

        func handleSubmit() {
            guard !parent.isDisabled else { return }
            let trimmed = (textView?.string ?? parent.text).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            parent.onSubmit()
        }

        func recalculateHeight() {
            guard let tv = textView,
                  let layoutManager = tv.layoutManager,
                  let textContainer = tv.textContainer else { return }
            layoutManager.ensureLayout(for: textContainer)
            let usedRect = layoutManager.usedRect(for: textContainer)
            let inset = tv.textContainerInset.height * 2
            let contentH = ceil(usedRect.height + inset)
            let clamped = min(max(contentH, parent.minHeight), parent.maxHeight)
            if abs(parent.dynamicHeight - clamped) > 0.5 {
                DispatchQueue.main.async {
                    self.parent.dynamicHeight = clamped
                }
            }
        }
    }
}

final class SubmitTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var onPasteImage: (() -> Bool)?
    var placeholderText: String = ""

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        // Draw placeholder natively ONLY when completely empty and NOT composing IME text
        if string.isEmpty && !hasMarkedText() && !placeholderText.isEmpty {
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font ?? NSFont.systemFont(ofSize: 13.5),
                .foregroundColor: NSColor.placeholderTextColor,
            ]
            let inset = textContainerInset
            let pad = textContainer?.lineFragmentPadding ?? 4
            let rect = NSRect(
                x: inset.width + pad,
                y: inset.height,
                width: max(0, bounds.width - (inset.width + pad) * 2),
                height: max(0, bounds.height - inset.height * 2)
            )
            placeholderText.draw(in: rect, withAttributes: attrs)
        }
    }

    override func setMarkedText(_ string: Any, selectedRange: NSRange, replacementRange: NSRange) {
        super.setMarkedText(string, selectedRange: selectedRange, replacementRange: replacementRange)
        needsDisplay = true
    }

    override func unmarkText() {
        super.unmarkText()
        needsDisplay = true
    }

    override func paste(_ sender: Any?) {
        if onPasteImage?() == true {
            return
        }
        super.paste(sender)
    }

    override func keyDown(with event: NSEvent) {
        let isReturn = (event.keyCode == 36 || event.keyCode == 76)
        if isReturn {
            // Never hijack Enter while IME (Zhuyin / Pinyin / Cangjie) is composing
            if hasMarkedText() {
                super.keyDown(with: event)
                return
            }
            let shiftHeld = event.modifierFlags.contains(.shift)
            if shiftHeld {
                insertNewline(nil)
                return
            }
            onSubmit?()
            return
        }
        super.keyDown(with: event)
    }
}
