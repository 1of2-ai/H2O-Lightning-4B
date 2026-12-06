internal import CH2OMetalShaderABI
import CoreGraphics
import Foundation
@_exported import H2OLightningHost
import Metal

/// Bare-metal Swift 6 + Metal 4 / MPP inference engine for H2O-Lightning-4B v2.0.3 (macOS 26.2+).
///
/// Zero runtime shader compilation (precompiled `.metallib`), zero-copy `mmap` `.h2ometal` weights (<5 ms),
/// zero sequence-length padding, Chunked WY Parallel Gated DeltaNet (`C=64`), fused Metal FlashAttention-2,
/// in-register SwiGLU MLP, Layer-31 last-token pruning, and reusable GPU `EncodedImageBuffer` + `PrefixSession`.
///
/// Thread-safe: CPU prompt building/tokenization runs concurrently across callers while GPU staging,
/// command-buffer encoding, execution, and readback are serialized via an internal FIFO `GPUExecutionGate`.
public final class H2OMetalDecider: @unchecked Sendable {
    public enum EngineError: Error, LocalizedError {
        case noMetalDevice
        case serveConfigMismatch(expected: String, actual: String)
        case invalidManifestGeometry(String)
        case invalidOptions(String)
        case contextLengthExceeded(needed: Int, max: Int)
        case gpuExecutionFailed(stage: String, status: MTLCommandBufferStatus, underlying: String?)
        case allocationFailed(name: String, bytes: Int)
        case missingImage
        case incompatibleSession(String)

        public var errorDescription: String? {
            switch self {
            case .noMetalDevice:
                return "No Metal GPU device available"
            case .serveConfigMismatch(let expected, let actual):
                return "serve_config.json SHA-256 mismatch vs .h2ometal manifest (expected \(expected), got \(actual))"
            case .invalidManifestGeometry(let msg):
                return "Unsupported or malformed .h2ometal manifest geometry: \(msg)"
            case .invalidOptions(let msg):
                return "Invalid decision options: \(msg)"
            case .contextLengthExceeded(let needed, let max):
                return "Stateful sequence length \(needed) exceeds boxCtx capacity \(max)"
            case .gpuExecutionFailed(let stage, let status, let underlying):
                return "Metal GPU execution failed at \(stage) (status=\(status.rawValue)): \(underlying ?? "unknown error")"
            case .allocationFailed(let name, let bytes):
                return "Failed to allocate Metal resource '\(name)' (\(bytes) bytes)"
            case .missingImage:
                return "Either image or encodedImage must be provided"
            case .incompatibleSession(let msg):
                return "Incompatible Metal resource or PrefixSession: \(msg)"
            }
        }
    }

    public typealias QuestionType = H2OQuestionType
    public typealias OptionItem = H2OOptionItem
    public typealias ImageInput = H2OImageInput
    public typealias DecideResult = H2ODecideResult

    /// Reusable one-way cached-prefix state snapshot (all 32 layers' KV + GDN states for a shared document/image prefix).
    public final class PrefixSession: @unchecked Sendable {
        public let kCache: MTLBuffer
        public let vCache: MTLBuffer
        public let convStates: MTLBuffer
        public let recStates: MTLBuffer
        public let prefixLen: Int
        public let nextPosStart: Int
        public let isImage: Bool
        public let prefixGpuMs: Double
        public let hasStateText: Bool
        internal let defaultTrim: Bool
        internal let deviceRegistryID: UInt64
        internal let boxCtx: Int

        internal init(
            kCache: MTLBuffer, vCache: MTLBuffer, convStates: MTLBuffer, recStates: MTLBuffer,
            prefixLen: Int, nextPosStart: Int, isImage: Bool, prefixGpuMs: Double,
            hasStateText: Bool, defaultTrim: Bool, deviceRegistryID: UInt64, boxCtx: Int
        ) {
            self.kCache = kCache
            self.vCache = vCache
            self.convStates = convStates
            self.recStates = recStates
            self.prefixLen = prefixLen
            self.nextPosStart = nextPosStart
            self.isImage = isImage
            self.prefixGpuMs = prefixGpuMs
            self.hasStateText = hasStateText
            self.defaultTrim = defaultTrim
            self.deviceRegistryID = deviceRegistryID
            self.boxCtx = boxCtx
        }
    }

    internal struct QuantWeight {
        let qOff: Int
        let sOff: Int
        let isUInt4: Bool
    }

    internal struct LayerOffsets {
        let index: Int
        let isGDN: Bool
        let cacheIdx: Int
        let tapIdx: Int32
        let inputNorm: Int
        let postAttnNorm: Int
        // GDN
        let gdnQkvz: QuantWeight?
        let gdnAB: Int
        let gdnOut: QuantWeight?
        let gdnConvW: Int
        let gdnNegExpA: Int
        let gdnDtBias: Int
        let gdnNorm: Int
        // Full Attn
        let attnQgkv: QuantWeight?
        let attnO: QuantWeight?
        let attnQNorm: Int
        let attnKNorm: Int
        // MLP
        let mlpGate: QuantWeight
        let mlpUp: QuantWeight
        let mlpDown: QuantWeight
    }

    /// Lightweight snapshot of GPU memory held by this engine instance.
    public struct MemoryUsage: Sendable, Codable, Equatable {
        public let weightsMappedBytes: Int
        public let arenaScratchBytes: Int
        public let visionScratchBytes: Int
        public let statefulCachesAllocated: Bool

        public init(
            weightsMappedBytes: Int,
            arenaScratchBytes: Int,
            visionScratchBytes: Int,
            statefulCachesAllocated: Bool
        ) {
            self.weightsMappedBytes = weightsMappedBytes
            self.arenaScratchBytes = arenaScratchBytes
            self.visionScratchBytes = visionScratchBytes
            self.statefulCachesAllocated = statefulCachesAllocated
        }
    }

    public let device: MTLDevice
    public let profile: MetalDeviceProfile
    internal let queue: MTLCommandQueue
    public let store: MetalWeightStore
    internal let pipelines: MetalPipelineLibrary
    internal let visionEncoder: MetalVisionEncoder
    internal let arena: MetalScratchArena
    public let tokenizer: Qwen35Tokenizer
    public let calibrator: YFRCalibrator
    public let serveConfig: H2OServeConfig
    public let availableVisionBuckets: [VisionBucket] = VisionBucket.allBuckets

    /// Thread-safe snapshot of currently allocated backbone scratch arena bytes.
    public var arenaAllocatedBytes: Int { arena.allocatedBytes }
    /// Thread-safe snapshot of currently allocated vision encoder scratch bytes.
    public var visionScratchBytes: Int { visionEncoder.allocatedScratchBytes }
    /// Thread-safe snapshot of mapped weights, scratch buffers, and stateful cache allocation state.
    public var memoryUsage: MemoryUsage {
        let m = arena.memoryMetrics
        return MemoryUsage(
            weightsMappedBytes: store.fileSize,
            arenaScratchBytes: m.allocatedBytes,
            visionScratchBytes: visionEncoder.allocatedScratchBytes,
            statefulCachesAllocated: m.hasStatefulCaches
        )
    }
    /// Quantization recipe recorded in the loaded `.h2ometal` archive.
    public var weightsRecipe: String { store.manifest.recipe }
    /// Time in seconds spent mapping and validating the `.h2ometal` weight archive.
    public var weightsLoadSeconds: Double { store.loadSeconds }

    internal let gpuGate = GPUExecutionGate()
    internal let embedQOff: Int
    internal let embedSOff: Int
    internal let finalNormOff: Int
    internal let readoutHeadOff: Int
    internal let readoutVocabSize: Int
    internal let readoutPaddedSize: Int
    internal let layers: [LayerOffsets]
    internal let rmsEps: Float

    public init(
        modelDir: URL,
        weightsURL: URL,
        initialMaxSeq: Int? = nil,
        boxCtx: Int = 4096,
        profile overrideProfile: MetalDeviceProfile? = nil,
        naxMode: MetalDeviceProfile.NAXKernelMode = .auto,
        metallibURL: URL? = nil
    ) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw EngineError.noMetalDevice
        }
        let detectedProfile = try MetalDeviceProfile.detect(device: dev, naxMode: naxMode)
        let activeProfile: MetalDeviceProfile
        if let over = overrideProfile {
            if naxMode != .auto && over.naxMode != naxMode {
                activeProfile = MetalDeviceProfile(
                    deviceName: over.deviceName,
                    tier: over.tier,
                    scale: over.scale,
                    workingSetGiB: over.workingSetGiB,
                    naxMode: naxMode
                )
            } else {
                activeProfile = over
            }
        } else {
            activeProfile = detectedProfile
        }

        self.device = dev
        self.profile = activeProfile
        self.queue = q
        self.store = try MetalWeightStore(url: weightsURL, device: dev)

        // Validate 4B manifest geometry invariants upfront before allocating pipelines or scratch
        let m = store.manifest
        guard m.textConfig.hiddenSize == 2560 else {
            throw EngineError.invalidManifestGeometry("hidden_size=\(m.textConfig.hiddenSize) (expected 2560)")
        }
        guard m.textConfig.layerTypes.count == 32 else {
            throw EngineError.invalidManifestGeometry("layer_types count=\(m.textConfig.layerTypes.count) (expected 32)")
        }
        guard m.textConfig.layerTypes.last == "full_attention" else {
            throw EngineError.invalidManifestGeometry("layer 31 must be 'full_attention', got '\(m.textConfig.layerTypes.last ?? "nil")'")
        }
        guard m.textConfig.rmsNormEps.isFinite && m.textConfig.rmsNormEps > 0 else {
            throw EngineError.invalidManifestGeometry("invalid rms_norm_eps=\(m.textConfig.rmsNormEps)")
        }
        guard m.resTapLayers.count <= 4, m.resTapLayers.allSatisfy({ $0 >= 0 && $0 < 32 }) else {
            throw EngineError.invalidManifestGeometry("res_tap_layers=\(m.resTapLayers) must have <= 4 entries in 0..<32")
        }
        guard m.readoutVocabSize > 0, m.readoutPaddedSize >= m.readoutVocabSize, m.readoutPaddedSize <= 288 else {
            throw EngineError.invalidManifestGeometry("readout vocab=\(m.readoutVocabSize) padded=\(m.readoutPaddedSize) out of bounds (<= 288)")
        }

        self.pipelines = try MetalPipelineLibrary(device: dev, metallibURL: metallibURL)
        self.visionEncoder = try MetalVisionEncoder(device: dev, queue: q, store: store, pipelines: pipelines, profile: activeProfile)
        self.arena = try MetalScratchArena(
            device: dev,
            initialMaxSeq: initialMaxSeq ?? activeProfile.defaultInitialMaxSeq,
            boxCtx: boxCtx
        )

        let tokPath = modelDir.appendingPathComponent("tokenizer/tokenizer.json")
        let tokURL = FileManager.default.fileExists(atPath: tokPath.path)
            ? tokPath
            : modelDir.appendingPathComponent("tokenizer.json")
        self.tokenizer = try Qwen35Tokenizer(tokenizerJSONURL: tokURL)
        self.calibrator = try YFRCalibrator(modelDir: modelDir)

        // Load serve_config.json directly in memory (zero temp file I/O) and verify SHA-256 contract match
        let serveURL = modelDir.appendingPathComponent("serve_config.json")
        let loadedServe = try H2OServeConfig(serveConfigURL: serveURL, readoutTokenIds: m.readoutTokenIds)
        if !m.serveConfigSha256.isEmpty && loadedServe.serveConfigSha256 != m.serveConfigSha256 {
            throw EngineError.serveConfigMismatch(expected: m.serveConfigSha256, actual: loadedServe.serveConfigSha256)
        }
        self.serveConfig = loadedServe

        let embT = try store.tensor("embed.weight")
        guard let embS = embT.scalesOffset else {
            throw EngineError.invalidManifestGeometry("embed.weight missing scales_offset")
        }
        self.embedQOff = embT.offset
        self.embedSOff = embS
        self.finalNormOff = try store.tensor("final_norm.weight").offset
        self.readoutHeadOff = try store.tensor("readout_lm_head.weight").offset
        self.readoutVocabSize = m.readoutVocabSize
        self.readoutPaddedSize = m.readoutPaddedSize
        self.rmsEps = m.textConfig.rmsNormEps

        let wStore = self.store
        func qWeight(_ name: String) throws -> QuantWeight {
            let t = try wStore.tensor(name)
            guard t.dtype == "int8_g32" || t.dtype == "uint4_g32" else {
                throw EngineError.invalidManifestGeometry("tensor '\(name)' has unexpected quant dtype '\(t.dtype)'")
            }
            guard let sOff = t.scalesOffset else {
                throw EngineError.invalidManifestGeometry("quantized tensor '\(name)' missing scales_offset")
            }
            return QuantWeight(qOff: t.offset, sOff: sOff, isUInt4: t.dtype == "uint4_g32")
        }

        let tapLayers = m.resTapLayers
        var gdnCount = 0
        var attnCount = 0
        var lArr = [LayerOffsets]()
        lArr.reserveCapacity(32)
        for (i, ltype) in m.textConfig.layerTypes.enumerated() {
            let isGDN: Bool
            if ltype == "linear_attention" {
                isGDN = true
            } else if ltype == "full_attention" {
                isGDN = false
            } else {
                throw EngineError.invalidManifestGeometry("layer \(i) has unsupported layer_type '\(ltype)'")
            }
            let cIdx = isGDN ? gdnCount : attnCount
            if isGDN { gdnCount += 1 } else { attnCount += 1 }
            let tapIdx = Int32(tapLayers.firstIndex(of: i) ?? -1)
            let mlpGate = try qWeight("L\(i).mlp.gate")
            let mlpUp = try qWeight("L\(i).mlp.up")
            guard mlpGate.isUInt4 == mlpUp.isUInt4 else {
                throw EngineError.invalidManifestGeometry("layer \(i) mlp.gate and mlp.up have mismatched quantization dtypes")
            }
            lArr.append(LayerOffsets(
                index: i,
                isGDN: isGDN,
                cacheIdx: cIdx,
                tapIdx: tapIdx,
                inputNorm: try wStore.tensor("L\(i).input_norm").offset,
                postAttnNorm: try wStore.tensor("L\(i).post_attn_norm").offset,
                gdnQkvz: isGDN ? try qWeight("L\(i).gdn.qkvz") : nil,
                gdnAB: isGDN ? try wStore.tensor("L\(i).gdn.ab").offset : 0,
                gdnOut: isGDN ? try qWeight("L\(i).gdn.out") : nil,
                gdnConvW: isGDN ? try wStore.tensor("L\(i).gdn.conv_w").offset : 0,
                gdnNegExpA: isGDN ? try wStore.tensor("L\(i).gdn.neg_exp_a").offset : 0,
                gdnDtBias: isGDN ? try wStore.tensor("L\(i).gdn.dt_bias").offset : 0,
                gdnNorm: isGDN ? try wStore.tensor("L\(i).gdn.norm").offset : 0,
                attnQgkv: isGDN ? nil : try qWeight("L\(i).attn.qgkv"),
                attnO: isGDN ? nil : try qWeight("L\(i).attn.o"),
                attnQNorm: isGDN ? 0 : try wStore.tensor("L\(i).attn.q_norm").offset,
                attnKNorm: isGDN ? 0 : try wStore.tensor("L\(i).attn.k_norm").offset,
                mlpGate: mlpGate,
                mlpUp: mlpUp,
                mlpDown: try qWeight("L\(i).mlp.down")
            ))
        }
        guard gdnCount == 24 && attnCount == 8 else {
            throw EngineError.invalidManifestGeometry("expected 24 GDN + 8 full_attention layers, got \(gdnCount) + \(attnCount)")
        }
        self.layers = lArr
    }

    /// Convenience initializer loading directly from a packaged `H2O-Lightning-4B-Metal-v2.0.3` release bundle directory.
    public convenience init(
        bundleDir: URL,
        initialMaxSeq: Int? = nil,
        boxCtx: Int = 4096,
        profile: MetalDeviceProfile? = nil,
        naxMode: MetalDeviceProfile.NAXKernelMode = .auto,
        metallibURL: URL? = nil
    ) throws {
        let q4q8 = bundleDir.appendingPathComponent("h2o_lightning_4b_q4q8.h2ometal")
        let compact = bundleDir.appendingPathComponent("h2o_lightning_4b_q4_compact.h2ometal")
        let weightsURL: URL
        if FileManager.default.fileExists(atPath: q4q8.path) {
            weightsURL = q4q8
        } else if FileManager.default.fileExists(atPath: compact.path) {
            weightsURL = compact
        } else if let any = try? FileManager.default
            .contentsOfDirectory(at: bundleDir, includingPropertiesForKeys: nil)
            .first(where: { $0.pathExtension == "h2ometal" }) {
            weightsURL = any
        } else {
            weightsURL = compact
        }
        try self.init(
            modelDir: bundleDir,
            weightsURL: weightsURL,
            initialMaxSeq: initialMaxSeq,
            boxCtx: boxCtx,
            profile: profile,
            naxMode: naxMode,
            metallibURL: metallibURL
        )
    }

    /// Explicitly release transient backbone & vision GPU scratch buffers (and optionally the 177.5 MiB
    /// stateful KV/GDN caches, which are lazily recreated on the next `makePrefixSession` or `localizeBox` call).
    /// Safe to invoke from macOS memory-pressure handlers; executes atomically under the internal FIFO GPU gate.
    public func releaseTransientMemory(includeStatefulCaches: Bool = false) throws {
        try gpuGate.withLockSync {
            try arena.releaseTransientMemory(includeStatefulCaches: includeStatefulCaches)
            visionEncoder.releaseScratchMemory()
        }
    }

    // MARK: - Validation & Command Buffer Helpers

    internal func validateOptions(_ options: [OptionItem], type qtype: QuestionType) throws {
        do {
            try H2ODecisionFormatter.validateOptions(options, type: qtype, maxOptions: serveConfig.wideLabels.count)
        } catch let H2ODecisionValidationError.invalidOptions(msg) {
            throw EngineError.invalidOptions(msg)
        }
    }

    internal func validateEncodedImages(_ images: [EncodedImageBuffer]) throws {
        for img in images {
            guard img.buffer.device === self.device else {
                throw EngineError.incompatibleSession("EncodedImageBuffer belongs to device '\(img.buffer.device.name)' (expected '\(device.name)')")
            }
        }
    }

    internal func validateSession(_ session: PrefixSession, suffixLen: Int) throws {
        guard session.deviceRegistryID == device.registryID else {
            throw EngineError.incompatibleSession("PrefixSession was created on a different Metal device")
        }
        guard session.prefixLen >= 0 && session.prefixLen <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: session.prefixLen, max: arena.boxCtx)
        }
        let total = session.prefixLen + suffixLen
        guard total <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: total, max: arena.boxCtx)
        }
    }

    internal func makeCommandBuffer(stage: String) throws -> MTLCommandBuffer {
        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.allocationFailed(name: "MTLCommandBuffer(\(stage))", bytes: 0)
        }
        return cb
    }

    internal func makePrivateBuffer(length: Int, name: String) throws -> MTLBuffer {
        let allocLen = max(length, 256)
        guard let buf = device.makeBuffer(length: allocLen, options: .storageModePrivate) else {
            throw EngineError.allocationFailed(name: name, bytes: allocLen)
        }
        return buf
    }

    internal static func verifyCommandBufferCompleted(_ cb: MTLCommandBuffer, stage: String) throws -> Double {
        guard cb.status == .completed else {
            throw EngineError.gpuExecutionFailed(
                stage: stage,
                status: cb.status,
                underlying: cb.error?.localizedDescription
            )
        }
        return max(0.0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
    }

    internal func commitAndCheck(_ cb: MTLCommandBuffer, stage: String) throws -> Double {
        cb.commit()
        cb.waitUntilCompleted()
        return try Self.verifyCommandBufferCompleted(cb, stage: stage)
    }

    internal func commitAndAwaitCheck(_ cb: MTLCommandBuffer, stage: String) async throws -> Double {
        cb.commit()
        await cb.completed()
        return try Self.verifyCommandBufferCompleted(cb, stage: stage)
    }

    internal func readLogitsAndAux() -> (logits: [Float], aux: [Float16]) {
        let lp = arena.logitsFP32.contents().bindMemory(to: Float.self, capacity: readoutVocabSize)
        let logits = Array(UnsafeBufferPointer(start: lp, count: readoutVocabSize))
        let ap = arena.auxResFP16.contents().bindMemory(to: Float16.self, capacity: 4 * 2560)
        let aux = Array(UnsafeBufferPointer(start: ap, count: 4 * 2560))
        return (logits, aux)
    }

    internal func readBatchLogitsAndAux(batchIndex b: Int) -> (logits: [Float], aux: [Float16]) {
        let lp = arena.logitsFP32.contents().bindMemory(to: Float.self, capacity: (b + 1) * readoutPaddedSize)
            .advanced(by: b * readoutPaddedSize)
        let logits = Array(UnsafeBufferPointer(start: lp, count: readoutVocabSize))
        let ap = arena.auxResFP16.contents().bindMemory(to: Float16.self, capacity: (b + 1) * 4 * 2560)
            .advanced(by: b * 4 * 2560)
        let aux = Array(UnsafeBufferPointer(start: ap, count: 4 * 2560))
        return (logits, aux)
    }

    internal func formatDecision(
        qtype: QuestionType,
        names: [String],
        descs: [String],
        logits: [Float],
        aux: [Float16],
        seqLen: Int,
        isImage: Bool,
        visionMs: Double,
        backboneMs: Double,
        useCalibrator: Bool,
        applyIDK: Bool,
        applyFloor: Bool
    ) -> DecideResult {
        H2ODecisionFormatter.formatDecision(
            qtype: qtype,
            names: names,
            descs: descs,
            logits: logits,
            aux: aux,
            seqLen: seqLen,
            isImage: isImage,
            visionMs: visionMs,
            backboneMs: backboneMs,
            serveConfig: serveConfig,
            calibrator: calibrator,
            useCalibrator: useCalibrator,
            applyIDK: applyIDK,
            applyFloor: applyFloor
        )
    }
}
