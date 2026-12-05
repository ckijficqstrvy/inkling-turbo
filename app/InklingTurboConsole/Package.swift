// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "InklingTurboConsole",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "InklingTurboConsole", targets: ["InklingTurboConsole"]),
    ],
    targets: [
        .executableTarget(
            name: "InklingTurboConsole",
            path: "Sources/InklingTurboConsole",
            swiftSettings: [
                .unsafeFlags(["-parse-as-library"]),
            ]
        ),
    ]
)
