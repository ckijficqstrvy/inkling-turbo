#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_DIR="$ROOT_DIR/app/InklingTurboConsole"
APP_NAME="${INKLING_APP_NAME:-Inkling Turbo Console.app}"
APP_DIR="$ROOT_DIR/$APP_NAME"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RES_DIR="$CONTENTS_DIR/Resources"

echo "[build] Compiling InklingTurboConsole (release)..."
if ! command -v swift >/dev/null 2>&1; then
  echo "[error] Swift toolchain not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi
cd "$PKG_DIR"
swift build -c release

BIN_PATH="$PKG_DIR/.build/release/InklingTurboConsole"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "[error] Missing compiled binary at $BIN_PATH" >&2
  exit 1
fi

echo "[build] Packaging $APP_NAME..."
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RES_DIR"
cp "$BIN_PATH" "$MACOS_DIR/InklingTurboConsole"
chmod +x "$MACOS_DIR/InklingTurboConsole"

# Generate crisp native macOS AppIcon (.icns) using Swift/AppKit + iconutil (zero extra deps)
ICONSET_DIR="$(mktemp -d)/AppIcon.iconset"
mkdir -p "$ICONSET_DIR"
swift - "$ICONSET_DIR" <<'SWIFT'
import AppKit
let outDir = CommandLine.arguments[1]
let sizes: [(Int, String)] = [
    (16, "icon_16x16.png"), (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"), (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"), (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"), (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"), (1024, "icon_512x512@2x.png"),
]
for (px, name) in sizes {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let rect = NSRect(x: 0, y: 0, width: px, height: px)
    let pad = CGFloat(px) * 0.055
    let bgRect = rect.insetBy(dx: pad, dy: pad)
    let radius = CGFloat(px) * 0.225
    let path = NSBezierPath(roundedRect: bgRect, xRadius: radius, yRadius: radius)
    // Sleek v0.2.0 deep midnight-obsidian -> electric cobalt -> cyan gradient
    let grad = NSGradient(colors: [
        NSColor(calibratedRed: 0.045, green: 0.075, blue: 0.165, alpha: 1.0),
        NSColor(calibratedRed: 0.055, green: 0.365, blue: 0.785, alpha: 1.0),
        NSColor(calibratedRed: 0.020, green: 0.745, blue: 0.725, alpha: 1.0),
    ])!
    grad.draw(in: path, angle: -42)
    // Subtle inner rim highlight
    let rimPath = NSBezierPath(roundedRect: bgRect.insetBy(dx: max(1, CGFloat(px) * 0.012), dy: max(1, CGFloat(px) * 0.012)), xRadius: radius * 0.94, yRadius: radius * 0.94)
    NSColor(calibratedWhite: 1.0, alpha: 0.22).setStroke()
    rimPath.lineWidth = max(1, CGFloat(px) * 0.014)
    rimPath.stroke()
    if let sym = NSImage(systemSymbolName: "bolt.fill", accessibilityDescription: nil) {
        let cfg = NSImage.SymbolConfiguration(pointSize: CGFloat(px) * 0.50, weight: .bold)
        let styled = sym.withSymbolConfiguration(cfg) ?? sym
        let sSize = styled.size
        let target = NSRect(
            x: (CGFloat(px) - sSize.width) / 2.0,
            y: (CGFloat(px) - sSize.height) / 2.0,
            width: sSize.width,
            height: sSize.height
        )
        // Render crisp white tinted bolt emblem
        let tinted = NSImage(size: sSize)
        tinted.lockFocus()
        styled.draw(in: NSRect(origin: .zero, size: sSize), from: .zero, operation: .sourceOver, fraction: 1.0)
        NSColor.white.set()
        NSRect(origin: .zero, size: sSize).fill(using: .sourceAtop)
        tinted.unlockFocus()
        tinted.draw(in: target, from: .zero, operation: .sourceOver, fraction: 0.98)
    }
    NSGraphicsContext.restoreGraphicsState()
    if let png = rep.representation(using: .png, properties: [:]) {
        try? png.write(to: URL(fileURLWithPath: outDir).appendingPathComponent(name))
    }
}
SWIFT
iconutil -c icns "$ICONSET_DIR" -o "$RES_DIR/AppIcon.icns" || true
rm -rf "$(dirname "$ICONSET_DIR")"

cat > "$CONTENTS_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleLocalizations</key>
    <array>
        <string>en</string>
        <string>zh-Hant</string>
        <string>zh-Hans</string>
    </array>
    <key>CFBundleExecutable</key>
    <string>InklingTurboConsole</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.inklingturbo.console</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Inkling Turbo Console</string>
    <key>CFBundleDisplayName</key>
    <string>Inkling Turbo Console</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.0</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>InklingRepoRoot</key>
    <string>$ROOT_DIR</string>
</dict>
</plist>
EOF

codesign --force --deep --sign - "$APP_DIR"
echo "[build] Done -> $APP_DIR"
