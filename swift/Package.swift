// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "H2OLightning",
    platforms: [
        .macOS("26.2"),
    ],
    products: [
        .library(
            name: "H2OLightningHost",
            targets: ["H2OLightningHost"]
        ),
        .library(
            name: "H2OLightningMetal",
            targets: ["H2OLightningMetal"]
        ),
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
            name: "H2OLightningHost",
            path: "Sources/H2OLightningHost"
        ),
        .target(
            name: "CH2OMetalShaderABI",
            path: "Sources/CH2OMetalShaderABI"
        ),
        .target(
            name: "H2OLightningMetal",
            dependencies: ["H2OLightningHost", "CH2OMetalShaderABI"],
            path: "Sources/H2OLightningMetal",
            exclude: ["Shaders", "Resources/H2OLightningShaders.sha256"],
            resources: [
                .copy("Resources/H2OLightningShaders.metallib")
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
            ]
        ),
        .target(
            name: "H2OLightningCoreAI",
            dependencies: ["H2OLightningHost"],
            path: "Sources/H2OLightningCoreAI"
        ),
        .executableTarget(
            name: "H2OLightningCLI",
            dependencies: ["H2OLightningMetal", "H2OLightningCoreAI"],
            path: "Sources/H2OLightningCLI"
        ),
        .testTarget(
            name: "H2OLightningCoreAITests",
            dependencies: ["H2OLightningHost"],
            path: "Tests/H2OLightningCoreAITests"
        ),
        .testTarget(
            name: "H2OLightningMetalTests",
            dependencies: ["H2OLightningMetal", "H2OLightningHost", "CH2OMetalShaderABI"],
            path: "Tests/H2OLightningMetalTests"
        ),
    ]
)
