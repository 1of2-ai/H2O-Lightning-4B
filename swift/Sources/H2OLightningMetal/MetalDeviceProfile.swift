import Foundation
import Metal

/// Runtime Apple Silicon GPU hardware profile driving cross-chip (M1–M6, Base–Ultra) kernel dispatch
/// and memory budgeting for `H2OLightningMetal`.
public struct MetalDeviceProfile: Sendable, Equatable, Codable {
    private enum CodingKeys: String, CodingKey {
        case deviceName = "device_name"
        case tier = "gpu_tier"
        case scale = "scale_class"
        case workingSetGiB = "working_set_gib"
        case useNAXKernels = "nax_enabled"
        case naxMode = "nax_mode"
        case useNativeQuantMPP = "native_quant_mpp"
        case useLowRegFallback = "low_reg_fallback"
        case qmvMaxM = "qmv_max_m"
        case decodeSplitK = "decode_split_k"
        case defaultInitialMaxSeq = "default_initial_max_seq"
    }
    public enum ProfileError: Error, LocalizedError {
        case metal4Unsupported(String)

        public var errorDescription: String? {
            switch self {
            case .metal4Unsupported(let name):
                return "Metal 4 (MTLGPUFamily.metal4) is not supported on GPU '\(name)'. H2OLightningMetal requires an Apple Silicon Mac (M1+) running macOS 26.2+."
            }
        }
    }

    /// Architectural GPU tier derived from `MTLDevice.supportsFamily(...)`.
    public enum GPUTier: String, Sendable, Codable {
        /// M1 (`Apple7`) & M2 (`Apple8`): static register file (no Dynamic Caching).
        case legacyStaticReg = "legacy_static_reg"
        /// M3 & M4 (`Apple9`): Dynamic Caching, shader-ALU matrix pipeline.
        case dynamicCaching = "dynamic_caching"
        /// M5 (`Apple10`) & M6 (`Apple11`+): Dynamic Caching + per-core GPU Neural Accelerators (NAX).
        case neuralAccelerator = "neural_accelerator"
    }

    /// GPU core-count / DRAM bandwidth tier inferred from device name and unified working set.
    public enum ScaleClass: String, Sendable, Codable {
        case base   // 7-12 cores, 68-170 GB/s
        case pro    // 14-20 cores, 150-307 GB/s
        case max    // 24-40 cores, 300-614 GB/s
        case ultra  // 48-80 cores, 800-1228 GB/s
    }

    /// NAX quantized GEMM dispatch strategy on `Apple10+` (M5/M6) hardware.
    public enum NAXKernelMode: String, Sendable, Codable {
        /// Automatically picks native `int8_t`/`uint4b_format` MPP on M5/M6+.
        case auto
        /// Direct `half x int8_t` & `half x uint4b_format` MPP (`BK=32`, zero threadgroup dequant).
        case native
        /// `BM=128` threadgroup-staged FP16 MPP (`BK=64`).
        case tiled
    }

    /// Named simulation presets for deterministic cross-chip unit testing & CLI A/B benchmarking.
    public enum Preset: String, Sendable, CaseIterable {
        case m1Base = "m1-base"
        case m1Max = "m1-max"
        case m4Base = "m4-base"
        case m4Max = "m4-max"
        case m5Base = "m5-base"
        case m5Max = "m5-max"
        case m5Ultra = "m5-ultra"
        case m6Base = "m6-base"
    }

    public let deviceName: String
    public let tier: GPUTier
    public let scale: ScaleClass
    public let workingSetGiB: Double
    public let naxMode: NAXKernelMode

    // Derived runtime dispatch parameters
    public let qmvMaxM: Int
    public let preferBM64OnNarrowN: Bool
    public let useLowRegFallback: Bool
    public let useNAXKernels: Bool
    public let useNativeQuantMPP: Bool
    public let decodeSplitK: Int
    public let defaultInitialMaxSeq: Int

    public init(
        deviceName: String,
        tier: GPUTier,
        scale: ScaleClass,
        workingSetGiB: Double,
        naxMode: NAXKernelMode = .auto
    ) {
        let safeWorkingSetGiB = (workingSetGiB.isFinite && workingSetGiB > 0.0) ? workingSetGiB : 8.0
        self.deviceName = deviceName
        self.tier = tier
        self.scale = scale
        self.workingSetGiB = safeWorkingSetGiB
        self.naxMode = naxMode

        let isNAX = (tier == .neuralAccelerator)
        self.useNAXKernels = isNAX
        self.useLowRegFallback = (tier == .legacyStaticReg)
        // On M5/M6 NAX, M_ridge jumps ~3.5x (~46-54 tok), so decode GEMV stays faster up to M=8.
        self.qmvMaxM = isNAX ? 8 : 4
        // On 7-12 core Base chips, N=2560 already gives 40 N-tiles (3-5x cores) at BM=64,
        // avoiding 2x redundant weight traffic from dropping to BM=32.
        self.preferBM64OnNarrowN = (scale == .base)
        self.useNativeQuantMPP = isNAX && (naxMode != .tiled)

        switch scale {
        case .base:  self.decodeSplitK = 1
        case .pro:   self.decodeSplitK = 2
        case .max:   self.decodeSplitK = 4
        case .ultra: self.decodeSplitK = 8
        }

        if safeWorkingSetGiB <= 8.5 {
            self.defaultInitialMaxSeq = 512
        } else if safeWorkingSetGiB <= 28.0 {
            self.defaultInitialMaxSeq = 1024
        } else {
            self.defaultInitialMaxSeq = 2048
        }
    }

    /// Detect profile from the live `MTLDevice` (validating Metal 4 support).
    public static func detect(device: MTLDevice, naxMode: NAXKernelMode = .auto) throws -> MetalDeviceProfile {
        guard device.supportsFamily(.metal4) else {
            throw ProfileError.metal4Unsupported(device.name)
        }

        let tier: GPUTier
        if device.supportsFamily(.apple10) {
            tier = .neuralAccelerator
        } else if device.supportsFamily(.apple9) {
            tier = .dynamicCaching
        } else {
            tier = .legacyStaticReg
        }

        let lower = device.name.lowercased()
        let scale: ScaleClass
        if lower.contains("ultra") {
            scale = .ultra
        } else if lower.contains("max") {
            scale = .max
        } else if lower.contains("pro") {
            scale = .pro
        } else {
            scale = .base
        }

        let workingSetGiB = Double(device.recommendedMaxWorkingSetSize) / 1_073_741_824.0
        return MetalDeviceProfile(
            deviceName: device.name,
            tier: tier,
            scale: scale,
            workingSetGiB: workingSetGiB,
            naxMode: naxMode
        )
    }

    /// Build a simulated profile override for cross-chip correctness testing or CLI A/B runs.
    public static func preset(_ preset: Preset, naxMode: NAXKernelMode = .auto) -> MetalDeviceProfile {
        switch preset {
        case .m1Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M1", tier: .legacyStaticReg, scale: .base, workingSetGiB: 5.3, naxMode: naxMode)
        case .m1Max:
            return MetalDeviceProfile(deviceName: "Simulated Apple M1 Max", tier: .legacyStaticReg, scale: .max, workingSetGiB: 21.3, naxMode: naxMode)
        case .m4Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M4", tier: .dynamicCaching, scale: .base, workingSetGiB: 10.7, naxMode: naxMode)
        case .m4Max:
            return MetalDeviceProfile(deviceName: "Simulated Apple M4 Max", tier: .dynamicCaching, scale: .max, workingSetGiB: 96.0, naxMode: naxMode)
        case .m5Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M5", tier: .neuralAccelerator, scale: .base, workingSetGiB: 16.0, naxMode: naxMode)
        case .m5Max:
            return MetalDeviceProfile(deviceName: "Simulated Apple M5 Max", tier: .neuralAccelerator, scale: .max, workingSetGiB: 96.0, naxMode: naxMode)
        case .m5Ultra:
            return MetalDeviceProfile(deviceName: "Simulated Apple M5 Ultra", tier: .neuralAccelerator, scale: .ultra, workingSetGiB: 192.0, naxMode: naxMode)
        case .m6Base:
            return MetalDeviceProfile(deviceName: "Simulated Apple M6", tier: .neuralAccelerator, scale: .base, workingSetGiB: 16.0, naxMode: naxMode)
        }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let deviceName = try c.decode(String.self, forKey: .deviceName)
        let tier = try c.decode(GPUTier.self, forKey: .tier)
        let scale = try c.decode(ScaleClass.self, forKey: .scale)
        let workingSetGiB = try c.decode(Double.self, forKey: .workingSetGiB)
        let naxMode = try c.decodeIfPresent(NAXKernelMode.self, forKey: .naxMode) ?? .auto
        self.init(
            deviceName: deviceName,
            tier: tier,
            scale: scale,
            workingSetGiB: workingSetGiB,
            naxMode: naxMode
        )
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(deviceName, forKey: .deviceName)
        try c.encode(tier, forKey: .tier)
        try c.encode(scale, forKey: .scale)
        try c.encode((workingSetGiB * 10.0).rounded() / 10.0, forKey: .workingSetGiB)
        try c.encode(useNAXKernels, forKey: .useNAXKernels)
        try c.encode(naxMode, forKey: .naxMode)
        try c.encode(useNativeQuantMPP, forKey: .useNativeQuantMPP)
        try c.encode(useLowRegFallback, forKey: .useLowRegFallback)
        try c.encode(qmvMaxM, forKey: .qmvMaxM)
        try c.encode(decodeSplitK, forKey: .decodeSplitK)
        try c.encode(defaultInitialMaxSeq, forKey: .defaultInitialMaxSeq)
    }

    public var jsonDictionary: [String: Any] {
        [
            "device_name": deviceName,
            "gpu_tier": tier.rawValue,
            "scale_class": scale.rawValue,
            "working_set_gib": (workingSetGiB * 10.0).rounded() / 10.0,
            "nax_enabled": useNAXKernels,
            "nax_mode": naxMode.rawValue,
            "native_quant_mpp": useNativeQuantMPP,
            "low_reg_fallback": useLowRegFallback,
            "qmv_max_m": qmvMaxM,
            "decode_split_k": decodeSplitK,
            "default_initial_max_seq": defaultInitialMaxSeq,
        ]
    }

    public var summary: String {
        let naxStr = useNAXKernels ? (useNativeQuantMPP ? "NAX-native" : "NAX-tiled") : "MPP-tiled"
        return "\(deviceName) [tier=\(tier.rawValue), scale=\(scale.rawValue), ws=\(String(format: "%.1f", workingSetGiB))GiB, qmm=\(naxStr), qmvMaxM=\(qmvMaxM), splitK=\(decodeSplitK), initMaxSeq=\(defaultInitialMaxSeq)]"
    }
}
