// SPDX-License-Identifier: Apache-2.0
import SwiftUI

/// Inkling Turbo 0.2.0 unified macOS design tokens & reusable surface components.
enum InklingTheme {
    // Signature Apple-Silicon cyan-cobalt gradient accent
    static let brandPrimary = Color(red: 0.08, green: 0.56, blue: 0.98)
    static let brandSecondary = Color(red: 0.02, green: 0.78, blue: 0.74)
    static let brandGradient = LinearGradient(
        colors: [brandPrimary, brandSecondary],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    static let liveGreen = Color(red: 0.16, green: 0.80, blue: 0.45)
    static let warmAmber = Color(red: 0.98, green: 0.62, blue: 0.14)
    static let vividPurple = Color(red: 0.64, green: 0.42, blue: 0.98)
    static let crispCyan = Color(red: 0.14, green: 0.76, blue: 0.92)

    static func canvasBackground(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color(red: 0.075, green: 0.082, blue: 0.098)
            : Color(red: 0.965, green: 0.970, blue: 0.980)
    }

    static func sidebarBackground(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color(red: 0.058, green: 0.064, blue: 0.078)
            : Color(red: 0.935, green: 0.942, blue: 0.955)
    }

    static func cardFill(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color.white.opacity(0.042)
            : Color.white.opacity(0.92)
    }

    static func cardElevatedFill(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color.white.opacity(0.065)
            : Color.white
    }

    static func cardBorder(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color.white.opacity(0.09)
            : Color.black.opacity(0.08)
    }

    static func subtleDivider(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color.white.opacity(0.07)
            : Color.black.opacity(0.07)
    }
}

/// Clean elevated macOS surface card replacing stock SwiftUI GroupBox.
struct SurfaceCard<Content: View>: View {
    @Environment(\.colorScheme) private var scheme
    var title: String? = nil
    var subtitle: String? = nil
    var icon: String? = nil
    var tint: Color = InklingTheme.brandPrimary
    var padding: CGFloat = 16
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if title != nil || icon != nil {
                HStack(spacing: 8) {
                    if let icon {
                        Image(systemName: icon)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(tint)
                            .frame(width: 24, height: 24)
                            .background(tint.opacity(0.14))
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                    VStack(alignment: .leading, spacing: 1) {
                        if let title {
                            Text(title)
                                .font(.system(size: 13.5, weight: .semibold))
                        }
                        if let subtitle, !subtitle.isEmpty {
                            Text(subtitle)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer(minLength: 0)
                }
            }
            content()
        }
        .padding(padding)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(InklingTheme.cardFill(scheme))
        .overlay(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .stroke(InklingTheme.cardBorder(scheme), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
        .shadow(
            color: scheme == .dark ? Color.black.opacity(0.22) : Color.black.opacity(0.04),
            radius: scheme == .dark ? 8 : 6,
            y: 2
        )
    }
}

/// Compact pill badge with optional leading icon and semantic tint.
struct StatusPill: View {
    let text: String
    var icon: String? = nil
    var color: Color = InklingTheme.brandPrimary
    var monospaced: Bool = false

    var body: some View {
        HStack(spacing: 4) {
            if let icon {
                Image(systemName: icon)
                    .font(.system(size: 9.5, weight: .semibold))
            }
            Text(text)
                .font(monospaced ? .system(size: 10.5, weight: .semibold, design: .monospaced) : .system(size: 10.5, weight: .semibold))
                .lineLimit(1)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3.5)
        .background(color.opacity(0.15))
        .foregroundStyle(color)
        .overlay(
            Capsule().stroke(color.opacity(0.26), lineWidth: 0.75)
        )
        .clipShape(Capsule())
    }
}

/// Live animated status pulse dot for active services / running inference.
struct LivePulseDot: View {
    let color: Color
    let active: Bool
    @State private var pulse = false

    var body: some View {
        ZStack {
            if active {
                Circle()
                    .fill(color.opacity(0.32))
                    .frame(width: 14, height: 14)
                    .scaleEffect(pulse ? 1.25 : 0.75)
                    .opacity(pulse ? 0.15 : 0.75)
                    .animation(.easeInOut(duration: 1.35).repeatForever(autoreverses: true), value: pulse)
            }
            Circle()
                .fill(color)
                .frame(width: 7.5, height: 7.5)
        }
        .frame(width: 14, height: 14)
        .onAppear { pulse = true }
    }
}

/// Circular memory / utilization ring gauge for Mission Control Telemetry.
struct MetricRingGauge: View {
    let progress: Double
    let valueText: String
    let labelText: String
    let tint: Color
    var size: CGFloat = 68

    private var clamped: Double { min(max(progress, 0.0), 1.0) }

    var body: some View {
        ZStack {
            Circle()
                .stroke(tint.opacity(0.16), lineWidth: 6.5)
            Circle()
                .trim(from: 0, to: clamped)
                .stroke(
                    AngularGradient(
                        colors: [tint.opacity(0.75), tint],
                        center: .center,
                        startAngle: .degrees(-90),
                        endAngle: .degrees(270)
                    ),
                    style: StrokeStyle(lineWidth: 6.5, lineCap: .round)
                )
                .rotationEffect(.degrees(-90))
                .animation(.easeOut(duration: 0.35), value: clamped)
            VStack(spacing: 1) {
                Text(valueText)
                    .font(.system(size: 12, weight: .bold, design: .rounded).monospacedDigit())
                Text(labelText)
                    .font(.system(size: 9, weight: .medium))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: size, height: size)
    }
}

/// Consistent section page header across all console views.
struct PageHeaderBar<Trailing: View>: View {
    let title: String
    let subtitle: String
    var badge: String? = nil
    var badgeColor: Color = InklingTheme.brandPrimary
    @ViewBuilder let trailing: () -> Trailing

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(title)
                        .font(.system(size: 21, weight: .bold, design: .rounded))
                    if let badge {
                        StatusPill(text: badge, color: badgeColor, monospaced: true)
                    }
                }
                if !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
            }
            Spacer(minLength: 8)
            trailing()
        }
    }
}
