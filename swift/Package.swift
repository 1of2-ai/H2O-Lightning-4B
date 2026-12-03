// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "H2OLightningCoreAI",
    platforms: [
        .macOS("27.0"),
        .iOS("27.0"),
    ],
    products: [
        .library(
            name: "H2OLightningCoreAI",
            targets: ["H2OLightningCoreAI"]
        ),
        .executable(
            name: "h2o-lightning-cli",
            targets: ["H2OLightningCLI"]
        ),
    ],
    targets: [
        .target(
            name: "H2OLightningCoreAI",
            path: "Sources/H2OLightningCoreAI"
        ),
        .executableTarget(
            name: "H2OLightningCLI",
            dependencies: ["H2OLightningCoreAI"],
            path: "Sources/H2OLightningCLI"
        ),
        .testTarget(
            name: "H2OLightningCoreAITests",
            dependencies: ["H2OLightningCoreAI"],
            path: "Tests/H2OLightningCoreAITests"
        ),
    ]
)
