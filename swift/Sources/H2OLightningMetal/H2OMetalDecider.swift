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

        fileprivate init(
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

    private struct QuantWeight {
        let qOff: Int
        let sOff: Int
        let isUInt4: Bool
    }

    private struct LayerOffsets {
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

    private let gpuGate = GPUExecutionGate()
    private let embedQOff: Int
    private let embedSOff: Int
    private let finalNormOff: Int
    private let readoutHeadOff: Int
    private let readoutVocabSize: Int
    private let readoutPaddedSize: Int
    private let layers: [LayerOffsets]
    private let rmsEps: Float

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
        let weightsURL = FileManager.default.fileExists(atPath: q4q8.path) ? q4q8 : compact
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

    private func validateEncodedImages(_ images: [EncodedImageBuffer]) throws {
        for img in images {
            guard img.buffer.device === self.device else {
                throw EngineError.incompatibleSession("EncodedImageBuffer belongs to device '\(img.buffer.device.name)' (expected '\(device.name)')")
            }
        }
    }

    private func validateSession(_ session: PrefixSession, suffixLen: Int) throws {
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

    private func makeCommandBuffer(stage: String) throws -> MTLCommandBuffer {
        guard let cb = queue.makeCommandBuffer() else {
            throw EngineError.allocationFailed(name: "MTLCommandBuffer(\(stage))", bytes: 0)
        }
        return cb
    }

    private func makePrivateBuffer(length: Int, name: String) throws -> MTLBuffer {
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

    // MARK: - Vision Encoding (Reusable GPU Handle)

    private func encodeImageLocked(_ input: ImageInput, preferHighRes: Bool) throws -> EncodedImageBuffer {
        let bucket = input.bucket ?? VisionBucket.select(
            width: input.width, height: input.height, available: availableVisionBuckets, preferHighRes: preferHighRes
        )
        return try visionEncoder.encode(rgb: input.rgb, width: input.width, height: input.height, bucket: bucket)
    }

    private func encodeImageAsyncLocked(_ input: ImageInput, preferHighRes: Bool) async throws -> EncodedImageBuffer {
        let bucket = input.bucket ?? VisionBucket.select(
            width: input.width, height: input.height, available: availableVisionBuckets, preferHighRes: preferHighRes
        )
        return try await visionEncoder.encodeAsync(rgb: input.rgb, width: input.width, height: input.height, bucket: bucket)
    }

    public func encodeImage(_ input: ImageInput, preferHighRes: Bool = false) throws -> EncodedImageBuffer {
        try gpuGate.withLockSync {
            try encodeImageLocked(input, preferHighRes: preferHighRes)
        }
    }

    /// Non-blocking Swift Concurrency variant of `encodeImage` that awaits GPU completion without blocking cooperative threads.
    public func encodeImageAsync(_ input: ImageInput, preferHighRes: Bool = false) async throws -> EncodedImageBuffer {
        try Task.checkCancellation()
        return try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            return try await encodeImageAsyncLocked(input, preferHighRes: preferHighRes)
        }
    }

    // MARK: - Low-Level Single-Command-Buffer Forward Pass

    private func encodeLinear(
        _ enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        w: QuantWeight,
        resid: MTLBuffer, rOff: Int = 0,
        out: MTLBuffer, oOff: Int = 0,
        M: Int, N: Int, K: Int, addResidual: Bool = false
    ) {
        var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: addResidual ? 1 : 0)
        let wBuf = store.buffer
        if M <= profile.qmvMaxM {
            enc.setComputePipelineState(w.isUInt4 ? pipelines.qmvUInt4G32 : pipelines.qmvInt8G32)
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(wBuf, offset: w.qOff, index: 1)
            enc.setBuffer(wBuf, offset: w.sOff, index: 2)
            enc.setBuffer(resid, offset: rOff, index: 3)
            enc.setBuffer(out, offset: oOff, index: 4)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: M, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }

        let pso: MTLComputePipelineState
        let bm: Int
        if profile.useNAXKernels {
            // Native MPP uint4b_format requires 128-byte row alignment -> K % 256 == 0
            if profile.useNativeQuantMPP && (!w.isUInt4 || K % 256 == 0) {
                if M >= 96 {
                    pso = w.isUInt4 ? pipelines.qmmUInt4G32NAXM128 : pipelines.qmmInt8G32NAXM128
                    bm = 128
                } else {
                    pso = w.isUInt4 ? pipelines.qmmUInt4G32NAX : pipelines.qmmInt8G32NAX
                    bm = 64
                }
            } else {
                if M >= 96 {
                    pso = w.isUInt4 ? pipelines.qmmUInt4G32M128 : pipelines.qmmInt8G32M128
                    bm = 128
                } else if M <= 48 {
                    pso = w.isUInt4 ? pipelines.qmmUInt4G32M16 : pipelines.qmmInt8G32M16
                    bm = 16
                } else {
                    pso = w.isUInt4 ? pipelines.qmmUInt4G32 : pipelines.qmmInt8G32
                    bm = 64
                }
            }
        } else if M <= 48 {
            pso = w.isUInt4 ? pipelines.qmmUInt4G32M16 : pipelines.qmmInt8G32M16
            bm = 16
        } else if !profile.preferBM64OnNarrowN && (N <= 4096 || (M % 64 > 0 && M % 64 <= 32)) {
            pso = w.isUInt4 ? pipelines.qmmUInt4G32M32 : pipelines.qmmInt8G32M32
            bm = 32
        } else {
            pso = w.isUInt4 ? pipelines.qmmUInt4G32 : pipelines.qmmInt8G32
            bm = 64
        }

        enc.setComputePipelineState(pso)
        enc.setBuffer(A, offset: aOff, index: 0)
        enc.setBuffer(wBuf, offset: w.qOff, index: 1)
        enc.setBuffer(wBuf, offset: w.sOff, index: 2)
        enc.setBuffer(resid, offset: rOff, index: 3)
        enc.setBuffer(out, offset: oOff, index: 4)
        enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeSwiGLU(
        _ enc: MTLComputeCommandEncoder,
        A: MTLBuffer, aOff: Int = 0,
        gate: QuantWeight, up: QuantWeight,
        out: MTLBuffer, oOff: Int = 0,
        M: Int, N: Int, K: Int
    ) {
        var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        let wBuf = store.buffer
        if M <= profile.qmvMaxM {
            enc.setComputePipelineState(gate.isUInt4 ? pipelines.qmvSwiGLUUInt4G32 : pipelines.qmvSwiGLUInt8G32)
            enc.setBuffer(A, offset: aOff, index: 0)
            enc.setBuffer(wBuf, offset: gate.qOff, index: 1)
            enc.setBuffer(wBuf, offset: gate.sOff, index: 2)
            enc.setBuffer(wBuf, offset: up.qOff, index: 3)
            enc.setBuffer(wBuf, offset: up.sOff, index: 4)
            enc.setBuffer(out, offset: oOff, index: 5)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: M, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }

        let pso: MTLComputePipelineState
        let bm: Int
        if profile.useNAXKernels {
            if profile.useNativeQuantMPP && (!gate.isUInt4 || K % 256 == 0) {
                if M >= 96 {
                    pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32NAXM128 : pipelines.qmmSwiGLUInt8G32NAXM128
                    bm = 128
                } else {
                    pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32NAX : pipelines.qmmSwiGLUInt8G32NAX
                    bm = 64
                }
            } else {
                if M >= 96 {
                    pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32M128 : pipelines.qmmSwiGLUInt8G32M128
                    bm = 128
                } else if M <= 48 {
                    pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32M16 : pipelines.qmmSwiGLUInt8G32M16
                    bm = 16
                } else {
                    pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32 : pipelines.qmmSwiGLUInt8G32
                    bm = 64
                }
            }
        } else if profile.useLowRegFallback {
            // M1/M2 static register file: cap dual-accumulator SwiGLU at BM <= 32 to avoid spilling!
            if M <= 48 {
                pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32M16 : pipelines.qmmSwiGLUInt8G32M16
                bm = 16
            } else {
                pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32M32 : pipelines.qmmSwiGLUInt8G32M32
                bm = 32
            }
        } else if M <= 48 {
            pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32M16 : pipelines.qmmSwiGLUInt8G32M16
            bm = 16
        } else if M % 64 > 0 && M % 64 <= 32 {
            pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32M32 : pipelines.qmmSwiGLUInt8G32M32
            bm = 32
        } else {
            pso = gate.isUInt4 ? pipelines.qmmSwiGLUUInt4G32 : pipelines.qmmSwiGLUInt8G32
            bm = 64
        }

        enc.setComputePipelineState(pso)
        enc.setBuffer(A, offset: aOff, index: 0)
        enc.setBuffer(wBuf, offset: gate.qOff, index: 1)
        enc.setBuffer(wBuf, offset: gate.sOff, index: 2)
        enc.setBuffer(wBuf, offset: up.qOff, index: 3)
        enc.setBuffer(wBuf, offset: up.sOff, index: 4)
        enc.setBuffer(out, offset: oOff, index: 5)
        enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeDecodeAttention(
        _ enc: MTLComputeCommandEncoder,
        params apIn: AttnParams,
        kBuf: MTLBuffer, kOff: Int,
        vBuf: MTLBuffer, vOff: Int,
        outBuf: MTLBuffer, outOff: Int
    ) {
        var ap = apIn
        if Int(ap.kvLen) >= 256 && profile.decodeSplitK > 1 {
            let splitK = profile.decodeSplitK
            ap.splitK = UInt32(splitK)
            enc.setComputePipelineState(pipelines.flashAttnDecodeSplitKPart)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 0)
            enc.setBuffer(kBuf, offset: kOff, index: 1)
            enc.setBuffer(vBuf, offset: vOff, index: 2)
            enc.setBuffer(arena.splitKScratch.buffer, offset: arena.splitKScratch.offset, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: splitK, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pipelines.flashAttnDecodeSplitKReduce)
            enc.setBuffer(arena.splitKScratch.buffer, offset: arena.splitKScratch.offset, index: 0)
            enc.setBuffer(arena.attnGate.buffer, offset: arena.attnGate.offset, index: 1)
            enc.setBuffer(outBuf, offset: outOff, index: 2)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pipelines.flashAttnDecodeGQA)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 0)
            enc.setBuffer(arena.attnGate.buffer, offset: arena.attnGate.offset, index: 1)
            enc.setBuffer(kBuf, offset: kOff, index: 2)
            enc.setBuffer(vBuf, offset: vOff, index: 3)
            enc.setBuffer(outBuf, offset: outOff, index: 4)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    private func encodePrefillAttention(
        _ enc: MTLComputeCommandEncoder,
        seqLen: Int,
        params apIn: AttnParams,
        kBuf: MTLBuffer, kOff: Int,
        vBuf: MTLBuffer, vOff: Int,
        outBuf: MTLBuffer, outOff: Int
    ) {
        var ap = apIn
        if profile.useLowRegFallback {
            enc.setComputePipelineState(pipelines.flashAttn2BackboneLowReg)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 0)
            enc.setBuffer(arena.attnGate.buffer, offset: arena.attnGate.offset, index: 1)
            enc.setBuffer(kBuf, offset: kOff, index: 2)
            enc.setBuffer(vBuf, offset: vOff, index: 3)
            enc.setBuffer(outBuf, offset: outOff, index: 4)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (seqLen + 31) / 32, height: 16, depth: 2),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pipelines.flashAttn2Backbone)
            enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 0)
            enc.setBuffer(arena.attnGate.buffer, offset: arena.attnGate.offset, index: 1)
            enc.setBuffer(kBuf, offset: kOff, index: 2)
            enc.setBuffer(vBuf, offset: vOff, index: 3)
            enc.setBuffer(outBuf, offset: outOff, index: 4)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (seqLen + 31) / 32, height: 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    private func encodeRMSNorm(
        _ enc: MTLComputeCommandEncoder,
        resid: MTLBuffer, rOff: Int = 0,
        delta: MTLBuffer, dOff: Int = 0,
        normOff: Int,
        out: MTLBuffer, oOff: Int = 0,
        auxOff: Int = 0,
        S: Int, addDelta: Bool, tapIndex: Int32 = -1, lastTokenOnly: Bool = false
    ) {
        var rp = RmsNormParams(
            S: UInt32(S), H: 2560, addDelta: addDelta ? 1 : 0,
            tapIndex: tapIndex, lastTokenOnly: lastTokenOnly ? 1 : 0, eps: rmsEps
        )
        enc.setComputePipelineState(pipelines.fusedAddRMSNorm)
        enc.setBuffer(resid, offset: rOff, index: 0)
        enc.setBuffer(delta, offset: dOff, index: 1)
        enc.setBuffer(store.buffer, offset: normOff, index: 2)
        enc.setBuffer(out, offset: oOff, index: 3)
        enc.setBuffer(arena.auxResFP16, offset: auxOff, index: 4)
        enc.setBytes(&rp, length: MemoryLayout<RmsNormParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: lastTokenOnly ? 1 : S, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeBackboneForward(
        commandBuffer cb: MTLCommandBuffer,
        inputIds: [Int],
        encodedImages: [EncodedImageBuffer],
        cos16: [Float16],
        sin16: [Float16],
        bidirectional: Bool,
        useCache: Bool,
        cacheOffset: Int,
        computeReadout: Bool,
        pruneLastLayer: Bool = false,
        readOnlyGdnSession: PrefixSession? = nil
    ) throws {
        let S = inputIds.count
        if useCache {
            let needed = cacheOffset + S
            guard cacheOffset >= 0 && needed <= arena.boxCtx else {
                throw EngineError.contextLengthExceeded(needed: needed, max: arena.boxCtx)
            }
        }
        try arena.ensureSeqCapacity(S)
        let statefulCaches = useCache ? try arena.ensureStatefulCaches() : nil

        // Stage inputs into shared buffers
        let idPtr = arena.inputIds.contents().bindMemory(to: Int32.self, capacity: S)
        let mapPtr = arena.imgMap.contents().bindMemory(to: Int32.self, capacity: S)
        var imgCursor: Int32 = 0
        for i in 0..<S {
            let tid = inputIds[i]
            idPtr[i] = Int32(tid)
            if tid == PromptContract.imagePadTokenId {
                mapPtr[i] = imgCursor
                imgCursor += 1
            } else {
                mapPtr[i] = -1
            }
        }
        cos16.withUnsafeBytes { if let p = $0.baseAddress, $0.count > 0 { memcpy(arena.ropeCos.contents(), p, $0.count) } }
        sin16.withUnsafeBytes { if let p = $0.baseAddress, $0.count > 0 { memcpy(arena.ropeSin.contents(), p, $0.count) } }

        // Select single GPU vision buffer zero-copy, or GPU-blit concatenate multiple images!
        let imgEmbedBuf: MTLBuffer
        if encodedImages.isEmpty {
            imgEmbedBuf = arena.multiImgConcat
        } else if encodedImages.count == 1 {
            imgEmbedBuf = encodedImages[0].buffer
        } else {
            let totalBytes = encodedImages.reduce(0) { $0 + $1.numTokens * 2560 * 2 }
            let concatBuf = try arena.ensureMultiImgCapacity(totalBytes)
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(multiImgConcat)", bytes: 0)
            }
            var dstOff = 0
            for ei in encodedImages {
                let sz = ei.numTokens * 2560 * 2
                if sz > 0 {
                    blit.copy(from: ei.buffer, sourceOffset: 0, to: concatBuf, destinationOffset: dstOff, size: sz)
                    dstOff += sz
                }
            }
            blit.endEncoding()
            imgEmbedBuf = concatBuf
        }

        guard let enc = cb.makeComputeCommandEncoder() else {
            throw EngineError.allocationFailed(name: "MTLComputeCommandEncoder(backbone)", bytes: 0)
        }
        let wBuf = store.buffer

        // 1. Fused Int8 Embedding + GPU Image Scatter -> arena.resid [S, 2560] half
        var ep = EmbedParams(S: UInt32(S), H: 2560)
        enc.setComputePipelineState(pipelines.embedInt8Scatter)
        enc.setBuffer(arena.inputIds, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: embedQOff, index: 1)
        enc.setBuffer(wBuf, offset: embedSOff, index: 2)
        enc.setBuffer(arena.imgMap, offset: 0, index: 3)
        enc.setBuffer(imgEmbedBuf, offset: 0, index: 4)
        enc.setBuffer(arena.resid, offset: 0, index: 5)
        enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 6)
        enc.dispatchThreads(MTLSize(width: 2560, height: S, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        let kvLen = useCache ? (cacheOffset + S) : S

        // 2. 32 Hybrid Layers (24 GDN + 8 Full-Attn)
        for L in layers {
            // Input RMSNorm (fuses previous layer's MLP residual add + Y_FR tap at layers 10, 16, 21, 26!)
            encodeRMSNorm(
                enc,
                resid: arena.resid,
                delta: arena.mlpOut,
                normOff: L.inputNorm,
                out: arena.normed,
                S: S,
                addDelta: L.index > 0,
                tapIndex: L.tapIdx,
                lastTokenOnly: false
            )

            // Layer 31 last-token pruning in `decide` AND `decideWithPrefix`!
            let pruneLast = (L.index == 31 && pruneLastLayer && computeReadout)
            let postM = pruneLast ? 1 : S
            let postResidOff = pruneLast ? ((S - 1) * 2560 * 2) : 0

            if L.isGDN {
                // Fused QKV+Z projection [S, 12288]
                encodeLinear(enc, A: arena.normed, w: L.gdnQkvz!,
                             resid: arena.qkvz.buffer, rOff: arena.qkvz.offset,
                             out: arena.qkvz.buffer, oOff: arena.qkvz.offset,
                             M: S, N: 12288, K: 2560)

                // Fused A+B projection [S, 64] FP16 (narrow 16x16 MPP fills all cores!)
                if S <= profile.qmvMaxM {
                    var abP = QmmParams(M: UInt32(S), N: 64, K: 2560, addResidual: 0)
                    enc.setComputePipelineState(pipelines.qmvFP16)
                    enc.setBuffer(arena.normed, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.gdnAB, index: 1)
                    enc.setBuffer(arena.logitsFP32, offset: 0, index: 2)
                    enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 3)
                    enc.setBytes(&abP, length: MemoryLayout<QmmParams>.stride, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: 16, height: S, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                } else {
                    var abP = QmmParams(M: UInt32(S), N: 64, K: 2560, addResidual: 0)
                    enc.setComputePipelineState(pipelines.gemmFP16NarrowMPP)
                    enc.setBuffer(arena.normed, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.gdnAB, index: 1)
                    enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 2)
                    enc.setBytes(&abP, length: MemoryLayout<QmmParams>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: 4, height: (S + 15) / 16, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }

                let gdnCacheMode: UInt32 = (readOnlyGdnSession != nil) ? 2 : (useCache ? 1 : 0)
                let convBuf = readOnlyGdnSession?.convStates ?? (statefulCaches?.convStates ?? arena.multiImgConcat)
                let recBuf = readOnlyGdnSession?.recStates ?? (statefulCaches?.recStates ?? arena.multiImgConcat)
                var gp = GdnParams(S: UInt32(S), useCache: gdnCacheMode)
                let convOff = (gdnCacheMode != 0) ? (L.cacheIdx * arena.convLayerStride) : 0
                let recOff = (gdnCacheMode != 0) ? (L.cacheIdx * arena.recLayerStride) : 0

                // Causal depthwise conv1d + SiLU
                enc.setComputePipelineState(pipelines.gdnConv1DSiLU)
                enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset, index: 0)
                enc.setBuffer(wBuf, offset: L.gdnConvW, index: 1)
                enc.setBuffer(convBuf, offset: convOff, index: 2)
                enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 3)
                enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 4)
                enc.dispatchThreads(MTLSize(width: 8192, height: S, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                if gdnCacheMode == 1 {
                    enc.setComputePipelineState(pipelines.gdnUpdateConvState)
                    enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset, index: 0)
                    enc.setBuffer(convBuf, offset: convOff, index: 1)
                    enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 2)
                    enc.dispatchThreads(MTLSize(width: 8192, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }

                // L2-norm Q (with 1/sqrt(128)) & K + compute g, beta
                enc.setComputePipelineState(pipelines.gdnL2NormAndGates)
                enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 0)
                enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 1)
                enc.setBuffer(wBuf, offset: L.gdnNegExpA, index: 2)
                enc.setBuffer(wBuf, offset: L.gdnDtBias, index: 3)
                enc.setBuffer(arena.gdnG.buffer, offset: arena.gdnG.offset, index: 4)
                enc.setBuffer(arena.gdnBeta.buffer, offset: arena.gdnBeta.offset, index: 5)
                enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: 33, height: S, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                // Delta-rule recurrence: S=1 decode fast path vs Chunked WY C=64 prefill!
                if S == 1 && gdnCacheMode == 1 {
                    enc.setComputePipelineState(pipelines.gdnStepDecode)
                    enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 0)
                    enc.setBuffer(arena.gdnG.buffer, offset: arena.gdnG.offset, index: 1)
                    enc.setBuffer(arena.gdnBeta.buffer, offset: arena.gdnBeta.offset, index: 2)
                    enc.setBuffer(recBuf, offset: recOff, index: 3)
                    enc.setBuffer(arena.gdnCoreOut.buffer, offset: arena.gdnCoreOut.offset, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                } else {
                    enc.setComputePipelineState(profile.useNAXKernels ? pipelines.gdnChunkWYPrepareMPP : pipelines.gdnChunkWYPrepare)
                    enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 0)
                    enc.setBuffer(arena.gdnG.buffer, offset: arena.gdnG.offset, index: 1)
                    enc.setBuffer(arena.gdnBeta.buffer, offset: arena.gdnBeta.offset, index: 2)
                    enc.setBuffer(arena.gdnGCum.buffer, offset: arena.gdnGCum.offset, index: 3)
                    enc.setBuffer(arena.gdnW.buffer, offset: arena.gdnW.offset, index: 4)
                    enc.setBuffer(arena.gdnU.buffer, offset: arena.gdnU.offset, index: 5)
                    enc.setBuffer(arena.gdnQK.buffer, offset: arena.gdnQK.offset, index: 6)
                    enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: Int(gp.numChunks), height: 32, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                    enc.setComputePipelineState(profile.useNAXKernels ? pipelines.gdnChunkRecurrenceMPP : pipelines.gdnChunkRecurrence)
                    enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 0)
                    enc.setBuffer(arena.gdnGCum.buffer, offset: arena.gdnGCum.offset, index: 1)
                    enc.setBuffer(arena.gdnW.buffer, offset: arena.gdnW.offset, index: 2)
                    enc.setBuffer(arena.gdnU.buffer, offset: arena.gdnU.offset, index: 3)
                    enc.setBuffer(arena.gdnQK.buffer, offset: arena.gdnQK.offset, index: 4)
                    enc.setBuffer(recBuf, offset: recOff, index: 5)
                    enc.setBuffer(arena.gdnCoreOut.buffer, offset: arena.gdnCoreOut.offset, index: 6)
                    enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }

                // Fused Gated RMSNorm -> arena.gdnAttnOut [S, 4096] half (aliases dead gdnW!)
                enc.setComputePipelineState(pipelines.gdnGatedRMSNorm)
                enc.setBuffer(arena.gdnCoreOut.buffer, offset: arena.gdnCoreOut.offset, index: 0)
                enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset, index: 1)
                enc.setBuffer(wBuf, offset: L.gdnNorm, index: 2)
                enc.setBuffer(arena.gdnAttnOut.buffer, offset: arena.gdnAttnOut.offset, index: 3)
                enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 32, height: S, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                // GDN out_proj [S, 4096] -> blockDelta [S, 2560]
                encodeLinear(enc, A: arena.gdnAttnOut.buffer, aOff: arena.gdnAttnOut.offset,
                             w: L.gdnOut!, resid: arena.blockDelta, out: arena.blockDelta,
                             M: S, N: 2560, K: 4096)
            } else {
                // Full Attention (layers 3, 7, 11, 15, 19, 23, 27, 31)
                encodeLinear(enc, A: arena.normed, w: L.attnQgkv!,
                             resid: arena.attnQgkv.buffer, rOff: arena.attnQgkv.offset,
                             out: arena.attnQgkv.buffer, oOff: arena.attnQgkv.offset,
                             M: S, N: 10240, K: 2560)

                let kBuf = statefulCaches?.kCache ?? arena.attnKScratch.buffer
                let vBuf = statefulCaches?.vCache ?? arena.attnVScratch.buffer
                let kOff = useCache ? (L.cacheIdx * arena.kLayerStride) : arena.attnKScratch.offset
                let vOff = useCache ? (L.cacheIdx * arena.kLayerStride) : arena.attnVScratch.offset
                let kvStride = useCache ? arena.boxCtx : S

                var ap = AttnParams(
                    S: UInt32(S),
                    kvLen: UInt32(kvLen),
                    kvStride: UInt32(kvStride),
                    cacheOffset: useCache ? UInt32(cacheOffset) : 0,
                    isBidirectional: bidirectional ? 1 : 0,
                    lastTokenOnly: pruneLast ? 1 : 0,
                    rmsEps: rmsEps
                )
                enc.setComputePipelineState(pipelines.attnQKNormMRoPEScatter)
                enc.setBuffer(arena.attnQgkv.buffer, offset: arena.attnQgkv.offset, index: 0)
                enc.setBuffer(wBuf, offset: L.attnQNorm, index: 1)
                enc.setBuffer(wBuf, offset: L.attnKNorm, index: 2)
                enc.setBuffer(arena.ropeCos, offset: 0, index: 3)
                enc.setBuffer(arena.ropeSin, offset: 0, index: 4)
                enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 5)
                enc.setBuffer(arena.attnGate.buffer, offset: arena.attnGate.offset, index: 6)
                enc.setBuffer(kBuf, offset: kOff, index: 7)
                enc.setBuffer(vBuf, offset: vOff, index: 8)
                enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 9)
                enc.dispatchThreadgroups(MTLSize(width: 20, height: S, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                if (S == 1 && useCache) || pruneLast {
                    encodeDecodeAttention(
                        enc, params: ap,
                        kBuf: kBuf, kOff: kOff,
                        vBuf: vBuf, vOff: vOff,
                        outBuf: arena.attnOut.buffer, outOff: arena.attnOut.offset
                    )
                } else {
                    encodePrefillAttention(
                        enc, seqLen: S, params: ap,
                        kBuf: kBuf, kOff: kOff,
                        vBuf: vBuf, vOff: vOff,
                        outBuf: arena.attnOut.buffer, outOff: arena.attnOut.offset
                    )
                }

                // o_proj [postM, 4096] -> blockDelta [postM, 2560]
                encodeLinear(enc, A: arena.attnOut.buffer, aOff: arena.attnOut.offset,
                             w: L.attnO!, resid: arena.blockDelta, out: arena.blockDelta,
                             M: postM, N: 2560, K: 4096)
            }

            // Post-attention residual add + RMSNorm -> arena.normed [postM, 2560]
            encodeRMSNorm(
                enc,
                resid: arena.resid, rOff: postResidOff,
                delta: arena.blockDelta, dOff: 0,
                normOff: L.postAttnNorm,
                out: arena.normed,
                S: postM,
                addDelta: true,
                tapIndex: -1,
                lastTokenOnly: false
            )

            // Fused SwiGLU MLP: gate + up + silu(gate)*up -> arena.mlpMid [postM, 9216] -> down -> arena.mlpOut [postM, 2560]
            encodeSwiGLU(enc, A: arena.normed, gate: L.mlpGate, up: L.mlpUp,
                         out: arena.mlpMid.buffer, oOff: arena.mlpMid.offset,
                         M: postM, N: 9216, K: 2560)
            encodeLinear(enc, A: arena.mlpMid.buffer, aOff: arena.mlpMid.offset,
                         w: L.mlpDown, resid: arena.mlpOut, out: arena.mlpOut,
                         M: postM, N: 2560, K: 9216)
        }

        // 3. Final RMSNorm (last token only!) + exact 283-row FP16 readout_lm_head
        if computeReadout {
            let finalPruned = pruneLastLayer // Layer 31 already pruned to 1 row at resid[S-1] & mlpOut[0]!
            encodeRMSNorm(
                enc,
                resid: arena.resid, rOff: finalPruned ? ((S - 1) * 2560 * 2) : 0,
                delta: arena.mlpOut, dOff: 0,
                normOff: finalNormOff,
                out: arena.normed,
                S: finalPruned ? 1 : S,
                addDelta: true,
                tapIndex: -1,
                lastTokenOnly: !finalPruned
            )

            var headP = QmmParams(M: 1, N: UInt32(readoutPaddedSize), K: 2560, addResidual: 1 /* OutFP32 */)
            enc.setComputePipelineState(pipelines.qmvFP16)
            enc.setBuffer(arena.normed, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: readoutHeadOff, index: 1)
            enc.setBuffer(arena.logitsFP32, offset: 0, index: 2)
            enc.setBuffer(arena.workspace, offset: 0, index: 3)
            enc.setBytes(&headP, length: MemoryLayout<QmmParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (readoutPaddedSize + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        enc.endEncoding()
    }

    private func readLogitsAndAux() -> (logits: [Float], aux: [Float16]) {
        let lp = arena.logitsFP32.contents().bindMemory(to: Float.self, capacity: readoutVocabSize)
        let logits = Array(UnsafeBufferPointer(start: lp, count: readoutVocabSize))
        let ap = arena.auxResFP16.contents().bindMemory(to: Float16.self, capacity: 4 * 2560)
        let aux = Array(UnsafeBufferPointer(start: ap, count: 4 * 2560))
        return (logits, aux)
    }

    // MARK: - High-Level Decide API (Accepts Raw Images OR Pre-Encoded GPU Image Buffers!)

    public func decide(
        type qtype: QuestionType,
        stateText: String,
        instructions: String,
        options: [OptionItem],
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        bidirectional: Bool = true,
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) throws -> DecideResult {
        try validateOptions(options, type: qtype)

        var encImgs = [EncodedImageBuffer]()
        var visionMs = 0.0
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try gpuGate.withLockSync {
                for img in images {
                    let ei = try encodeImageLocked(img, preferHighRes: preferHighRes)
                    encImgs.append(ei)
                    visionMs += ei.gpuMs
                }
            }
        }
        let imgGrids = encImgs.map(\.gridTHW)

        // CPU prompt construction, tokenization, and MRoPE run outside the GPU gate
        var names = options.map(\.name)
        var descs = options.map(\.description)
        let labels = serveConfig.wideLabels.map(\.label)
        let userTurn = PromptContract.buildUserTurn(
            stateText: stateText,
            instructions: instructions,
            optionDescriptions: descs,
            wideLabels: labels,
            trim: trim,
            ask: serveConfig.ask
        )
        let chat = PromptContract.buildChatText(
            system: serveConfig.systemOverride,
            userText: userTurn,
            numImages: encImgs.count,
            quote: true
        )
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: imgGrids
        )
        let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imgGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try gpuGate.withLockSync {
            try autoreleasepool {
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "decide")
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: ids,
                    encodedImages: encImgs,
                    cos16: cos16,
                    sin16: sin16,
                    bidirectional: bidirectional,
                    useCache: false,
                    cacheOffset: 0,
                    computeReadout: true,
                    pruneLastLayer: true
                )
                let ms = try commitAndCheck(cb, stage: "decide")
                let (l, a) = readLogitsAndAux()
                return (ms, l, a)
            }
        }

        return formatDecision(
            qtype: qtype, names: &names, descs: &descs, logits: logits, aux: aux,
            seqLen: ids.count, isImage: !encImgs.isEmpty,
            visionMs: visionMs, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    /// Non-blocking Swift Concurrency variant of `decide` that never blocks Swift's cooperative thread pool.
    public func decideAsync(
        type qtype: QuestionType,
        stateText: String,
        instructions: String,
        options: [OptionItem],
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        bidirectional: Bool = true,
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) async throws -> DecideResult {
        try Task.checkCancellation()
        try validateOptions(options, type: qtype)

        var encImgs = [EncodedImageBuffer]()
        var visionMs = 0.0
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try await gpuGate.withLockAsync {
                for img in images {
                    try Task.checkCancellation()
                    let ei = try await encodeImageAsyncLocked(img, preferHighRes: preferHighRes)
                    encImgs.append(ei)
                    visionMs += ei.gpuMs
                }
            }
        }
        let imgGrids = encImgs.map(\.gridTHW)

        var names = options.map(\.name)
        var descs = options.map(\.description)
        let labels = serveConfig.wideLabels.map(\.label)
        let userTurn = PromptContract.buildUserTurn(
            stateText: stateText,
            instructions: instructions,
            optionDescriptions: descs,
            wideLabels: labels,
            trim: trim,
            ask: serveConfig.ask
        )
        let chat = PromptContract.buildChatText(
            system: serveConfig.systemOverride,
            userText: userTurn,
            numImages: encImgs.count,
            quote: true
        )
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: imgGrids
        )
        let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imgGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        try Task.checkCancellation()
        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "decideAsync")
            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: ids,
                encodedImages: encImgs,
                cos16: cos16,
                sin16: sin16,
                bidirectional: bidirectional,
                useCache: false,
                cacheOffset: 0,
                computeReadout: true,
                pruneLastLayer: true
            )
            let ms = try await commitAndAwaitCheck(cb, stage: "decideAsync")
            let (l, a) = readLogitsAndAux()
            return (ms, l, a)
        }

        return formatDecision(
            qtype: qtype, names: &names, descs: &descs, logits: logits, aux: aux,
            seqLen: ids.count, isImage: !encImgs.isEmpty,
            visionMs: visionMs, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    // MARK: - Throughput Multiplier: One-Way Cached Prefix Session (~15-22 ms / follow-up question!)

    private func buildPrefixSuffixText(
        session: PrefixSession,
        instructions: String,
        optionDescriptions: [String],
        trim: Bool
    ) -> String {
        let labels = serveConfig.wideLabels.map(\.label)
        let suffixBody: String
        if session.hasStateText {
            // Exact remainder of `buildUserTurn` + `buildChatText` after `"\(trimmedState)\n\n"`:
            // preserves leading whitespace/blank lines on `instructions` while rstripping trailing whitespace.
            var lines = [PromptContract.rstrip(instructions), ""]
            if !trim {
                lines.append("Options:")
            }
            for (i, d) in optionDescriptions.enumerated() {
                lines.append("\(labels[i]). \(d)")
            }
            if !serveConfig.ask.isEmpty {
                lines.append("")
                lines.append(serveConfig.ask)
            }
            suffixBody = PromptContract.rstrip(lines.joined(separator: "\n"))
        } else {
            suffixBody = PromptContract.buildUserTurn(
                stateText: "",
                instructions: instructions,
                optionDescriptions: optionDescriptions,
                wideLabels: labels,
                trim: trim,
                ask: serveConfig.ask
            ).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return "\(PromptContract.quoteControls(suffixBody))<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    /// Pre-compute all 32 layers' KV + GDN states for a shared `system + images + stateText` prefix (one-way causal).
    /// Follow-up questions via `decideWithPrefix(session:...)` evaluate ONLY the short question suffix (~30 tokens)!
    public func makePrefixSession(
        stateText: String,
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) throws -> PrefixSession {
        var encImgs = [EncodedImageBuffer]()
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try gpuGate.withLockSync {
                for img in images {
                    encImgs.append(try encodeImageLocked(img, preferHighRes: preferHighRes))
                }
            }
        }
        let imgGrids = encImgs.map(\.gridTHW)

        // Exact prefix up through the rendered state block + `\n\n` boundary (preserves exact BPE merges vs `decide`!)
        let trimmedState = PromptContract.rstrip(stateText).trimmingCharacters(in: .whitespacesAndNewlines)
        let visionSlots = String(repeating: PromptContract.visionSlot, count: encImgs.count)
        let escapedState = PromptContract.quoteControls(trimmedState)
        let sysPart = serveConfig.systemOverride.map { "<|im_start|>system\n\($0.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n" } ?? ""
        let hasState = !escapedState.isEmpty
        let stateBlock = hasState ? "\(escapedState)\n\n" : ""
        let prefixText = "\(sysPart)<|im_start|>user\n\(visionSlots)\(stateBlock)"
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: prefixText, tokenizer: tokenizer, imageGridsTHW: imgGrids
        )
        guard ids.count <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: ids.count, max: arena.boxCtx)
        }
        let (pT, pH, pW, nextPos) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imgGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        return try gpuGate.withLockSync {
            try autoreleasepool {
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "makePrefixSession")
                let caches = try arena.ensureStatefulCaches()
                try arena.zeroCaches(commandBuffer: cb)
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: ids,
                    encodedImages: encImgs,
                    cos16: cos16,
                    sin16: sin16,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: 0,
                    computeReadout: false
                )

                // Snapshot ONLY the `prefixLen` active KV rows per head (head-major [8, 4, prefixLen, 256] -> 7x smaller & faster!)
                let kvHeadBytes = ids.count * 256 * 2
                let kSnap = try makePrivateBuffer(length: 8 * 4 * kvHeadBytes, name: "prefixSession.kSnap")
                let vSnap = try makePrivateBuffer(length: 8 * 4 * kvHeadBytes, name: "prefixSession.vSnap")
                let cSnap = try makePrivateBuffer(length: caches.convStates.length, name: "prefixSession.cSnap")
                let rSnap = try makePrivateBuffer(length: caches.recStates.length, name: "prefixSession.rSnap")
                let headStride = arena.boxCtx * 256 * 2
                guard let blit = cb.makeBlitCommandEncoder() else {
                    throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(prefixSnapshot)", bytes: 0)
                }
                if kvHeadBytes > 0 {
                    for l in 0..<8 {
                        let lOff = l * arena.kLayerStride
                        for h in 0..<4 {
                            let srcOff = lOff + h * headStride
                            let dstOff = (l * 4 + h) * kvHeadBytes
                            blit.copy(from: caches.kCache, sourceOffset: srcOff, to: kSnap, destinationOffset: dstOff, size: kvHeadBytes)
                            blit.copy(from: caches.vCache, sourceOffset: srcOff, to: vSnap, destinationOffset: dstOff, size: kvHeadBytes)
                        }
                    }
                }
                blit.copy(from: caches.convStates, sourceOffset: 0, to: cSnap, destinationOffset: 0, size: caches.convStates.length)
                blit.copy(from: caches.recStates, sourceOffset: 0, to: rSnap, destinationOffset: 0, size: caches.recStates.length)
                blit.endEncoding()

                let gpuMs = try commitAndCheck(cb, stage: "makePrefixSession")
                return PrefixSession(
                    kCache: kSnap, vCache: vSnap, convStates: cSnap, recStates: rSnap,
                    prefixLen: ids.count, nextPosStart: nextPos, isImage: !encImgs.isEmpty, prefixGpuMs: gpuMs,
                    hasStateText: hasState, defaultTrim: trim, deviceRegistryID: device.registryID, boxCtx: arena.boxCtx
                )
            }
        }
    }

    /// Non-blocking Swift Concurrency variant of `makePrefixSession`.
    public func makePrefixSessionAsync(
        stateText: String,
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) async throws -> PrefixSession {
        try Task.checkCancellation()
        var encImgs = [EncodedImageBuffer]()
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try await gpuGate.withLockAsync {
                for img in images {
                    try Task.checkCancellation()
                    encImgs.append(try await encodeImageAsyncLocked(img, preferHighRes: preferHighRes))
                }
            }
        }
        let imgGrids = encImgs.map(\.gridTHW)

        let trimmedState = PromptContract.rstrip(stateText).trimmingCharacters(in: .whitespacesAndNewlines)
        let visionSlots = String(repeating: PromptContract.visionSlot, count: encImgs.count)
        let escapedState = PromptContract.quoteControls(trimmedState)
        let sysPart = serveConfig.systemOverride.map { "<|im_start|>system\n\($0.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n" } ?? ""
        let hasState = !escapedState.isEmpty
        let stateBlock = hasState ? "\(escapedState)\n\n" : ""
        let prefixText = "\(sysPart)<|im_start|>user\n\(visionSlots)\(stateBlock)"
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: prefixText, tokenizer: tokenizer, imageGridsTHW: imgGrids
        )
        guard ids.count <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: ids.count, max: arena.boxCtx)
        }
        let (pT, pH, pW, nextPos) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imgGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        try Task.checkCancellation()
        return try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "makePrefixSessionAsync")
            let caches = try arena.ensureStatefulCaches()
            try arena.zeroCaches(commandBuffer: cb)
            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: ids,
                encodedImages: encImgs,
                cos16: cos16,
                sin16: sin16,
                bidirectional: false,
                useCache: true,
                cacheOffset: 0,
                computeReadout: false
            )

            let kvHeadBytes = ids.count * 256 * 2
            let kSnap = try makePrivateBuffer(length: 8 * 4 * kvHeadBytes, name: "prefixSession.kSnap")
            let vSnap = try makePrivateBuffer(length: 8 * 4 * kvHeadBytes, name: "prefixSession.vSnap")
            let cSnap = try makePrivateBuffer(length: caches.convStates.length, name: "prefixSession.cSnap")
            let rSnap = try makePrivateBuffer(length: caches.recStates.length, name: "prefixSession.rSnap")
            let headStride = arena.boxCtx * 256 * 2
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(prefixSnapshot)", bytes: 0)
            }
            if kvHeadBytes > 0 {
                for l in 0..<8 {
                    let lOff = l * arena.kLayerStride
                    for h in 0..<4 {
                        let srcOff = lOff + h * headStride
                        let dstOff = (l * 4 + h) * kvHeadBytes
                        blit.copy(from: caches.kCache, sourceOffset: srcOff, to: kSnap, destinationOffset: dstOff, size: kvHeadBytes)
                        blit.copy(from: caches.vCache, sourceOffset: srcOff, to: vSnap, destinationOffset: dstOff, size: kvHeadBytes)
                    }
                }
            }
            blit.copy(from: caches.convStates, sourceOffset: 0, to: cSnap, destinationOffset: 0, size: caches.convStates.length)
            blit.copy(from: caches.recStates, sourceOffset: 0, to: rSnap, destinationOffset: 0, size: caches.recStates.length)
            blit.endEncoding()

            let gpuMs = try await commitAndAwaitCheck(cb, stage: "makePrefixSessionAsync")
            return PrefixSession(
                kCache: kSnap, vCache: vSnap, convStates: cSnap, recStates: rSnap,
                prefixLen: ids.count, nextPosStart: nextPos, isImage: !encImgs.isEmpty, prefixGpuMs: gpuMs,
                hasStateText: hasState, defaultTrim: trim, deviceRegistryID: device.registryID, boxCtx: arena.boxCtx
            )
        }
    }

    public func decideWithPrefix(
        session: PrefixSession,
        type qtype: QuestionType,
        instructions: String,
        options: [OptionItem],
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool? = nil
    ) throws -> DecideResult {
        try validateOptions(options, type: qtype)
        let effectiveTrim = trim ?? session.defaultTrim

        var names = options.map(\.name)
        var descs = options.map(\.description)
        let suffixText = buildPrefixSuffixText(
            session: session, instructions: instructions, optionDescriptions: descs, trim: effectiveTrim
        )
        let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
        try validateSession(session, suffixLen: ids.count)

        let pos = (0..<ids.count).map { session.nextPosStart + $0 }
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)

        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try gpuGate.withLockSync {
            try autoreleasepool {
                defer { try? arena.shrinkToBaselineIfNeeded() }
                // Only restore the compact `prefixLen` KV slices (ZERO 50 MB GDN blit: GDN reads session directly with useCache=2!)
                let cb = try makeCommandBuffer(stage: "decideWithPrefix")
                let caches = try arena.ensureStatefulCaches()
                let kvHeadBytes = session.prefixLen * 256 * 2
                let headStride = arena.boxCtx * 256 * 2
                if kvHeadBytes > 0 {
                    guard let blit = cb.makeBlitCommandEncoder() else {
                        throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(prefixRestore)", bytes: 0)
                    }
                    for l in 0..<8 {
                        let lOff = l * arena.kLayerStride
                        for h in 0..<4 {
                            let srcOff = (l * 4 + h) * kvHeadBytes
                            let dstOff = lOff + h * headStride
                            blit.copy(from: session.kCache, sourceOffset: srcOff, to: caches.kCache, destinationOffset: dstOff, size: kvHeadBytes)
                            blit.copy(from: session.vCache, sourceOffset: srcOff, to: caches.vCache, destinationOffset: dstOff, size: kvHeadBytes)
                        }
                    }
                    blit.endEncoding()
                }

                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: ids,
                    encodedImages: [],
                    cos16: cos16,
                    sin16: sin16,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: session.prefixLen,
                    computeReadout: true,
                    pruneLastLayer: true,
                    readOnlyGdnSession: session
                )
                let ms = try commitAndCheck(cb, stage: "decideWithPrefix")
                let (l, a) = readLogitsAndAux()
                return (ms, l, a)
            }
        }

        return formatDecision(
            qtype: qtype, names: &names, descs: &descs, logits: logits, aux: aux,
            seqLen: session.prefixLen + ids.count, isImage: session.isImage,
            visionMs: 0.0, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    /// Non-blocking Swift Concurrency variant of `decideWithPrefix`.
    public func decideWithPrefixAsync(
        session: PrefixSession,
        type qtype: QuestionType,
        instructions: String,
        options: [OptionItem],
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool? = nil
    ) async throws -> DecideResult {
        try Task.checkCancellation()
        try validateOptions(options, type: qtype)
        let effectiveTrim = trim ?? session.defaultTrim

        var names = options.map(\.name)
        var descs = options.map(\.description)
        let suffixText = buildPrefixSuffixText(
            session: session, instructions: instructions, optionDescriptions: descs, trim: effectiveTrim
        )
        let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
        try validateSession(session, suffixLen: ids.count)

        let pos = (0..<ids.count).map { session.nextPosStart + $0 }
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)

        try Task.checkCancellation()
        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "decideWithPrefixAsync")
            let caches = try arena.ensureStatefulCaches()
            let kvHeadBytes = session.prefixLen * 256 * 2
            let headStride = arena.boxCtx * 256 * 2
            if kvHeadBytes > 0 {
                guard let blit = cb.makeBlitCommandEncoder() else {
                    throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(prefixRestore)", bytes: 0)
                }
                for l in 0..<8 {
                    let lOff = l * arena.kLayerStride
                    for h in 0..<4 {
                        let srcOff = (l * 4 + h) * kvHeadBytes
                        let dstOff = lOff + h * headStride
                        blit.copy(from: session.kCache, sourceOffset: srcOff, to: caches.kCache, destinationOffset: dstOff, size: kvHeadBytes)
                        blit.copy(from: session.vCache, sourceOffset: srcOff, to: caches.vCache, destinationOffset: dstOff, size: kvHeadBytes)
                    }
                }
                blit.endEncoding()
            }

            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: ids,
                encodedImages: [],
                cos16: cos16,
                sin16: sin16,
                bidirectional: false,
                useCache: true,
                cacheOffset: session.prefixLen,
                computeReadout: true,
                pruneLastLayer: true,
                readOnlyGdnSession: session
            )
            let ms = try await commitAndAwaitCheck(cb, stage: "decideWithPrefixAsync")
            let (l, a) = readLogitsAndAux()
            return (ms, l, a)
        }

        return formatDecision(
            qtype: qtype, names: &names, descs: &descs, logits: logits, aux: aux,
            seqLen: session.prefixLen + ids.count, isImage: session.isImage,
            visionMs: 0.0, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    // MARK: - Box Localization (Single-Pass Prefill + ~7 ms/tok Constrained JSON Decode + Two-Way Present!)

    public func localizeBox(
        instructions: String,
        image: ImageInput? = nil,
        encodedImage preEncoded: EncodedImageBuffer? = nil,
        preferHighRes: Bool = false
    ) throws -> BoxResult {
        let encImg: EncodedImageBuffer
        if let pre = preEncoded {
            try validateEncodedImages([pre])
            encImg = pre
        } else if let img = image {
            encImg = try gpuGate.withLockSync {
                try encodeImageLocked(img, preferHighRes: preferHighRes)
            }
        } else {
            throw EngineError.missingImage
        }

        // Tokenize both grounding prompt and two-way `present` prompt outside the GPU gate
        let chat = BoxJSONGrammarFSM.buildGroundingChatText(instructions: instructions, numImages: 1)
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: [encImg.gridTHW]
        )
        guard ids.count <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: ids.count, max: arena.boxCtx)
        }
        let (pT, pH, pW, nextPosStart) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: [encImg.gridTHW])
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        let presUser = PromptContract.buildUserTurn(
            stateText: "",
            instructions: BoxJSONGrammarFSM.boxPresentQuestion(for: instructions),
            optionDescriptions: ["yes", "no"],
            wideLabels: serveConfig.wideLabels.map(\.label),
            trim: true,
            ask: serveConfig.ask
        )
        let presChat = PromptContract.buildChatText(
            system: serveConfig.systemOverride, userText: presUser, numImages: 1, quote: true
        )
        let (pIds, pMM) = PromptContract.encodeMultimodalPrompt(
            chatText: presChat, tokenizer: tokenizer, imageGridsTHW: [encImg.gridTHW]
        )
        let (ppT, ppH, ppW, _) = MRoPE.computePositions(mmTokenTypeIds: pMM, imageGridsTHW: [encImg.gridTHW])
        let (pCos, pSin) = MRoPE.computeCosSinFloat16(posT: ppT, posH: ppH, posW: ppW)

        let fsm = BoxJSONGrammarFSM(readoutTokenIds: serveConfig.readoutTokenIds, tokenizer: tokenizer)

        let (steps, pLogits): ([BoxJSONGrammarFSM.StepRecord], [Float]) = try gpuGate.withLockSync {
            defer { try? arena.shrinkToBaselineIfNeeded() }

            // 1. Single-pass full causal Box prompt prefill into persistent KV + GDN caches!
            var logits: [Float] = try autoreleasepool {
                let cb0 = try makeCommandBuffer(stage: "localizeBox.prefill")
                try arena.zeroCaches(commandBuffer: cb0)
                try encodeBackboneForward(
                    commandBuffer: cb0,
                    inputIds: ids,
                    encodedImages: [encImg],
                    cos16: cos16,
                    sin16: sin16,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: 0,
                    computeReadout: true
                )
                _ = try commitAndCheck(cb0, stage: "localizeBox.prefill")
                return readLogitsAndAux().logits
            }
            var curOff = ids.count
            var textPos = nextPosStart

            // 2. Autoregressive constrained JSON decode (S = 1 -> ~7 ms/token!)
            var genText = ""
            var decodedSteps = [BoxJSONGrammarFSM.StepRecord]()
            decodedSteps.reserveCapacity(BoxJSONGrammarFSM.maxTokens)

            for stepIdx in 0..<BoxJSONGrammarFSM.maxTokens {
                let (rec, nextText, done) = fsm.step(generatedText: genText, readoutLogits: logits)
                if done || rec == nil { break }
                guard let record = rec else { break }
                decodedSteps.append(record)
                genText = nextText

                // Once `genText` is complete Box JSON (or at the final step), `fsm.step` can only emit stop —
                // skip the unnecessary 32-layer decode pass!
                if BoxJSONGrammarFSM.isCompleteBoxJSON(genText) || stepIdx == BoxJSONGrammarFSM.maxTokens - 1 {
                    break
                }
                guard curOff + 1 <= arena.boxCtx else {
                    throw EngineError.contextLengthExceeded(needed: curOff + 1, max: arena.boxCtx)
                }

                logits = try autoreleasepool {
                    let (c1, s1) = MRoPE.singleTextStepCosSinFloat16(textPos: textPos)
                    let cb = try makeCommandBuffer(stage: "localizeBox.decode[\(stepIdx)]")
                    try encodeBackboneForward(
                        commandBuffer: cb,
                        inputIds: [record.tokenId],
                        encodedImages: [],
                        cos16: c1,
                        sin16: s1,
                        bidirectional: false,
                        useCache: true,
                        cacheOffset: curOff,
                        computeReadout: true
                    )
                    _ = try commitAndCheck(cb, stage: "localizeBox.decode[\(stepIdx)]")
                    return readLogitsAndAux().logits
                }
                curOff += 1
                textPos += 1
            }

            // 3. Two-way `present` check reusing already-encoded GPU `encImg` (0 ms vision cost!)
            let presentLogits: [Float] = try autoreleasepool {
                let cbP = try makeCommandBuffer(stage: "localizeBox.present")
                try encodeBackboneForward(
                    commandBuffer: cbP,
                    inputIds: pIds,
                    encodedImages: [encImg],
                    cos16: pCos,
                    sin16: pSin,
                    bidirectional: true,
                    useCache: false,
                    cacheOffset: 0,
                    computeReadout: true,
                    pruneLastLayer: true
                )
                _ = try commitAndCheck(cbP, stage: "localizeBox.present")
                return readLogitsAndAux().logits
            }
            return (decodedSteps, presentLogits)
        }

        let pLps = YFRCalibrator.logitsToOptionLogprobs(
            readoutLogits: pLogits,
            labelTokenIdGroups: [serveConfig.wideLabels[0].tokenIds, serveConfig.wideLabels[1].tokenIds],
            idToRow: serveConfig.idToRow
        )
        let pYes = YFRCalibrator.probabilities(logprobs: pLps, temperature: 1.0)[0]
        return BoxJSONGrammarFSM.parse(steps: steps, present: pYes, calA: serveConfig.boxCalA, calB: serveConfig.boxCalB)
    }

    /// Non-blocking Swift Concurrency variant of `localizeBox`.
    public func localizeBoxAsync(
        instructions: String,
        image: ImageInput? = nil,
        encodedImage preEncoded: EncodedImageBuffer? = nil,
        preferHighRes: Bool = false
    ) async throws -> BoxResult {
        try Task.checkCancellation()
        let encImg: EncodedImageBuffer
        if let pre = preEncoded {
            try validateEncodedImages([pre])
            encImg = pre
        } else if let img = image {
            encImg = try await gpuGate.withLockAsync {
                try Task.checkCancellation()
                return try await encodeImageAsyncLocked(img, preferHighRes: preferHighRes)
            }
        } else {
            throw EngineError.missingImage
        }

        let chat = BoxJSONGrammarFSM.buildGroundingChatText(instructions: instructions, numImages: 1)
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: [encImg.gridTHW]
        )
        guard ids.count <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: ids.count, max: arena.boxCtx)
        }
        let (pT, pH, pW, nextPosStart) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: [encImg.gridTHW])
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        let presUser = PromptContract.buildUserTurn(
            stateText: "",
            instructions: BoxJSONGrammarFSM.boxPresentQuestion(for: instructions),
            optionDescriptions: ["yes", "no"],
            wideLabels: serveConfig.wideLabels.map(\.label),
            trim: true,
            ask: serveConfig.ask
        )
        let presChat = PromptContract.buildChatText(
            system: serveConfig.systemOverride, userText: presUser, numImages: 1, quote: true
        )
        let (pIds, pMM) = PromptContract.encodeMultimodalPrompt(
            chatText: presChat, tokenizer: tokenizer, imageGridsTHW: [encImg.gridTHW]
        )
        let (ppT, ppH, ppW, _) = MRoPE.computePositions(mmTokenTypeIds: pMM, imageGridsTHW: [encImg.gridTHW])
        let (pCos, pSin) = MRoPE.computeCosSinFloat16(posT: ppT, posH: ppH, posW: ppW)

        let fsm = BoxJSONGrammarFSM(readoutTokenIds: serveConfig.readoutTokenIds, tokenizer: tokenizer)

        try Task.checkCancellation()
        let (steps, pLogits): ([BoxJSONGrammarFSM.StepRecord], [Float]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }

            let cb0 = try makeCommandBuffer(stage: "localizeBoxAsync.prefill")
            try arena.zeroCaches(commandBuffer: cb0)
            try encodeBackboneForward(
                commandBuffer: cb0,
                inputIds: ids,
                encodedImages: [encImg],
                cos16: cos16,
                sin16: sin16,
                bidirectional: false,
                useCache: true,
                cacheOffset: 0,
                computeReadout: true
            )
            _ = try await commitAndAwaitCheck(cb0, stage: "localizeBoxAsync.prefill")
            var logits = readLogitsAndAux().logits

            var curOff = ids.count
            var textPos = nextPosStart
            var genText = ""
            var decodedSteps = [BoxJSONGrammarFSM.StepRecord]()
            decodedSteps.reserveCapacity(BoxJSONGrammarFSM.maxTokens)

            for stepIdx in 0..<BoxJSONGrammarFSM.maxTokens {
                try Task.checkCancellation()
                let (rec, nextText, done) = fsm.step(generatedText: genText, readoutLogits: logits)
                if done || rec == nil { break }
                guard let record = rec else { break }
                decodedSteps.append(record)
                genText = nextText

                if BoxJSONGrammarFSM.isCompleteBoxJSON(genText) || stepIdx == BoxJSONGrammarFSM.maxTokens - 1 {
                    break
                }
                guard curOff + 1 <= arena.boxCtx else {
                    throw EngineError.contextLengthExceeded(needed: curOff + 1, max: arena.boxCtx)
                }

                let (c1, s1) = MRoPE.singleTextStepCosSinFloat16(textPos: textPos)
                let cb = try makeCommandBuffer(stage: "localizeBoxAsync.decode[\(stepIdx)]")
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: [record.tokenId],
                    encodedImages: [],
                    cos16: c1,
                    sin16: s1,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: curOff,
                    computeReadout: true
                )
                _ = try await commitAndAwaitCheck(cb, stage: "localizeBoxAsync.decode[\(stepIdx)]")
                logits = readLogitsAndAux().logits
                curOff += 1
                textPos += 1
            }

            try Task.checkCancellation()
            let cbP = try makeCommandBuffer(stage: "localizeBoxAsync.present")
            try encodeBackboneForward(
                commandBuffer: cbP,
                inputIds: pIds,
                encodedImages: [encImg],
                cos16: pCos,
                sin16: pSin,
                bidirectional: true,
                useCache: false,
                cacheOffset: 0,
                computeReadout: true,
                pruneLastLayer: true
            )
            _ = try await commitAndAwaitCheck(cbP, stage: "localizeBoxAsync.present")
            let presentLogits = readLogitsAndAux().logits
            return (decodedSteps, presentLogits)
        }

        let pLps = YFRCalibrator.logitsToOptionLogprobs(
            readoutLogits: pLogits,
            labelTokenIdGroups: [serveConfig.wideLabels[0].tokenIds, serveConfig.wideLabels[1].tokenIds],
            idToRow: serveConfig.idToRow
        )
        let pYes = YFRCalibrator.probabilities(logprobs: pLps, temperature: 1.0)[0]
        return BoxJSONGrammarFSM.parse(steps: steps, present: pYes, calA: serveConfig.boxCalA, calB: serveConfig.boxCalB)
    }

    // MARK: - True Packed Multi-Request Batching (Maximizes M4 Max Throughput!)

    public struct PrefixQuestion: Sendable {
        public let type: QuestionType
        public let instructions: String
        public let options: [OptionItem]
        public let useCalibrator: Bool
        public let applyIDK: Bool
        public let applyFloor: Bool
        public let trim: Bool

        public init(
            type: QuestionType, instructions: String, options: [OptionItem],
            useCalibrator: Bool = true, applyIDK: Bool = false, applyFloor: Bool = true, trim: Bool = true
        ) {
            self.type = type; self.instructions = instructions; self.options = options
            self.useCalibrator = useCalibrator; self.applyIDK = applyIDK; self.applyFloor = applyFloor; self.trim = trim
        }
    }

    private func encodePackedBatchForward(
        commandBuffer cb: MTLCommandBuffer,
        seqs: [[Int]],
        cosList: [[Float16]],
        sinList: [[Float16]],
        bidirectionalFlags: [Bool],
        prefixSession: PrefixSession? = nil
    ) throws {
        let B = seqs.count
        var offs = [Int]()
        offs.reserveCapacity(B)
        var T = 0
        for s in seqs {
            if let session = prefixSession {
                try validateSession(session, suffixLen: s.count)
            }
            offs.append(T)
            T += s.count
        }
        try arena.ensureSeqCapacity(T)
        try arena.ensureBatchCapacity(B)
        let statefulCaches = (prefixSession != nil) ? try arena.ensureStatefulCaches() : nil

        // Stage all B sequences contiguously into shared buffers
        let idPtr = arena.inputIds.contents().bindMemory(to: Int32.self, capacity: T)
        let mapPtr = arena.imgMap.contents().bindMemory(to: Int32.self, capacity: T)
        let cosPtr = arena.ropeCos.contents().bindMemory(to: Float16.self, capacity: T * 64)
        let sinPtr = arena.ropeSin.contents().bindMemory(to: Float16.self, capacity: T * 64)
        for b in 0..<B {
            let off = offs[b]
            let ids = seqs[b]
            for i in 0..<ids.count {
                idPtr[off + i] = Int32(ids[i])
                mapPtr[off + i] = -1
            }
            cosList[b].withUnsafeBytes { if let p = $0.baseAddress, $0.count > 0 { memcpy(cosPtr.advanced(by: off * 64), p, $0.count) } }
            sinList[b].withUnsafeBytes { if let p = $0.baseAddress, $0.count > 0 { memcpy(sinPtr.advanced(by: off * 64), p, $0.count) } }
        }

        // For PrefixSession batching, restore compact KV cache ONCE for all B suffix questions (zero GDN blit!)
        if let session = prefixSession, let caches = statefulCaches {
            let kvHeadBytes = session.prefixLen * 256 * 2
            let headStride = arena.boxCtx * 256 * 2
            if kvHeadBytes > 0 {
                guard let blit = cb.makeBlitCommandEncoder() else {
                    throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(packedPrefixRestore)", bytes: 0)
                }
                for l in 0..<8 {
                    let lOff = l * arena.kLayerStride
                    for h in 0..<4 {
                        let srcOff = (l * 4 + h) * kvHeadBytes
                        let dstOff = lOff + h * headStride
                        blit.copy(from: session.kCache, sourceOffset: srcOff, to: caches.kCache, destinationOffset: dstOff, size: kvHeadBytes)
                        blit.copy(from: session.vCache, sourceOffset: srcOff, to: caches.vCache, destinationOffset: dstOff, size: kvHeadBytes)
                    }
                }
                blit.endEncoding()
            }
        }

        guard let enc = cb.makeComputeCommandEncoder() else {
            throw EngineError.allocationFailed(name: "MTLComputeCommandEncoder(packedBatch)", bytes: 0)
        }
        let wBuf = store.buffer

        // 1. Single batched Int8 embedding lookup over all T tokens
        var ep = EmbedParams(S: UInt32(T), H: 2560)
        enc.setComputePipelineState(pipelines.embedInt8Scatter)
        enc.setBuffer(arena.inputIds, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: embedQOff, index: 1)
        enc.setBuffer(wBuf, offset: embedSOff, index: 2)
        enc.setBuffer(arena.imgMap, offset: 0, index: 3)
        enc.setBuffer(arena.multiImgConcat, offset: 0, index: 4)
        enc.setBuffer(arena.resid, offset: 0, index: 5)
        enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 6)
        enc.dispatchThreads(MTLSize(width: 2560, height: T, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        let gdnCacheMode: UInt32 = (prefixSession != nil) ? 2 : 0
        let convBuf = prefixSession?.convStates ?? arena.multiImgConcat
        let recBuf = prefixSession?.recStates ?? arena.multiImgConcat
        let prefixLen = prefixSession?.prefixLen ?? 0

        // 2. 32 Hybrid Layers: ALL linear projections run as ONE packed [T, H] GEMM at peak ~13.3 TFLOPS!
        for L in layers {
            // Input RMSNorm (+ per-item Y_FR tap at layers 10, 16, 21, 26)
            if L.tapIdx >= 0 {
                for b in 0..<B {
                    let sb = seqs[b].count
                    let byteOff = offs[b] * 2560 * 2
                    encodeRMSNorm(
                        enc,
                        resid: arena.resid, rOff: byteOff,
                        delta: arena.mlpOut, dOff: byteOff,
                        normOff: L.inputNorm,
                        out: arena.normed, oOff: byteOff,
                        auxOff: b * 4 * 2560 * 2,
                        S: sb, addDelta: L.index > 0, tapIndex: L.tapIdx, lastTokenOnly: false
                    )
                }
            } else {
                encodeRMSNorm(
                    enc,
                    resid: arena.resid, delta: arena.mlpOut,
                    normOff: L.inputNorm, out: arena.normed,
                    S: T, addDelta: L.index > 0, tapIndex: -1, lastTokenOnly: false
                )
            }

            let isLastLayer = (L.index == 31)
            let postM = isLastLayer ? B : T

            if L.isGDN {
                encodeLinear(enc, A: arena.normed, w: L.gdnQkvz!,
                             resid: arena.qkvz.buffer, rOff: arena.qkvz.offset,
                             out: arena.qkvz.buffer, oOff: arena.qkvz.offset,
                             M: T, N: 12288, K: 2560)

                var abP = QmmParams(M: UInt32(T), N: 64, K: 2560, addResidual: 0)
                enc.setComputePipelineState(pipelines.gemmFP16NarrowMPP)
                enc.setBuffer(arena.normed, offset: 0, index: 0)
                enc.setBuffer(wBuf, offset: L.gdnAB, index: 1)
                enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 2)
                enc.setBytes(&abP, length: MemoryLayout<QmmParams>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 4, height: (T + 15) / 16, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                let convOff = (gdnCacheMode != 0) ? (L.cacheIdx * arena.convLayerStride) : 0
                let recOff = (gdnCacheMode != 0) ? (L.cacheIdx * arena.recLayerStride) : 0

                // Isolated per-sequence causal conv1d
                for b in 0..<B {
                    let sb = seqs[b].count
                    var gp = GdnParams(S: UInt32(sb), useCache: gdnCacheMode)
                    enc.setComputePipelineState(pipelines.gdnConv1DSiLU)
                    enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset + offs[b] * 12288 * 2, index: 0)
                    enc.setBuffer(wBuf, offset: L.gdnConvW, index: 1)
                    enc.setBuffer(convBuf, offset: convOff, index: 2)
                    enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset + offs[b] * 8192 * 4, index: 3)
                    enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 4)
                    enc.dispatchThreads(MTLSize(width: 8192, height: sb, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }

                // Pointwise L2-norm + gates across ALL T tokens in one dispatch!
                var gpAll = GdnParams(S: UInt32(T), useCache: gdnCacheMode)
                enc.setComputePipelineState(pipelines.gdnL2NormAndGates)
                enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 0)
                enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 1)
                enc.setBuffer(wBuf, offset: L.gdnNegExpA, index: 2)
                enc.setBuffer(wBuf, offset: L.gdnDtBias, index: 3)
                enc.setBuffer(arena.gdnG.buffer, offset: arena.gdnG.offset, index: 4)
                enc.setBuffer(arena.gdnBeta.buffer, offset: arena.gdnBeta.offset, index: 5)
                enc.setBytes(&gpAll, length: MemoryLayout<GdnParams>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: 33, height: T, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                // Isolated per-sequence Chunked WY + Recurrence (reusing gdnQK @ offset!)
                for b in 0..<B {
                    let sb = seqs[b].count
                    let ob = offs[b]
                    var gp = GdnParams(S: UInt32(sb), useCache: gdnCacheMode)

                    enc.setComputePipelineState(profile.useNAXKernels ? pipelines.gdnChunkWYPrepareMPP : pipelines.gdnChunkWYPrepare)
                    enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset + ob * 8192 * 4, index: 0)
                    enc.setBuffer(arena.gdnG.buffer, offset: arena.gdnG.offset + ob * 32 * 4, index: 1)
                    enc.setBuffer(arena.gdnBeta.buffer, offset: arena.gdnBeta.offset + ob * 32 * 4, index: 2)
                    enc.setBuffer(arena.gdnGCum.buffer, offset: arena.gdnGCum.offset + ob * 32 * 4, index: 3)
                    enc.setBuffer(arena.gdnW.buffer, offset: arena.gdnW.offset + ob * 4096 * 4, index: 4)
                    enc.setBuffer(arena.gdnU.buffer, offset: arena.gdnU.offset + ob * 4096 * 4, index: 5)
                    enc.setBuffer(arena.gdnQK.buffer, offset: arena.gdnQK.offset, index: 6)
                    enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: Int(gp.numChunks), height: 32, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                    enc.setComputePipelineState(profile.useNAXKernels ? pipelines.gdnChunkRecurrenceMPP : pipelines.gdnChunkRecurrence)
                    enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset + ob * 8192 * 4, index: 0)
                    enc.setBuffer(arena.gdnGCum.buffer, offset: arena.gdnGCum.offset + ob * 32 * 4, index: 1)
                    enc.setBuffer(arena.gdnW.buffer, offset: arena.gdnW.offset + ob * 4096 * 4, index: 2)
                    enc.setBuffer(arena.gdnU.buffer, offset: arena.gdnU.offset + ob * 4096 * 4, index: 3)
                    enc.setBuffer(arena.gdnQK.buffer, offset: arena.gdnQK.offset, index: 4)
                    enc.setBuffer(recBuf, offset: recOff, index: 5)
                    enc.setBuffer(arena.gdnCoreOut.buffer, offset: arena.gdnCoreOut.offset + ob * 4096 * 4, index: 6)
                    enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }

                // Pointwise gated RMSNorm across ALL T tokens! (writes into gdnAttnOut aliasing dead gdnW!)
                enc.setComputePipelineState(pipelines.gdnGatedRMSNorm)
                enc.setBuffer(arena.gdnCoreOut.buffer, offset: arena.gdnCoreOut.offset, index: 0)
                enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset, index: 1)
                enc.setBuffer(wBuf, offset: L.gdnNorm, index: 2)
                enc.setBuffer(arena.gdnAttnOut.buffer, offset: arena.gdnAttnOut.offset, index: 3)
                enc.setBytes(&gpAll, length: MemoryLayout<GdnParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 32, height: T, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                encodeLinear(enc, A: arena.gdnAttnOut.buffer, aOff: arena.gdnAttnOut.offset,
                             w: L.gdnOut!, resid: arena.blockDelta, out: arena.blockDelta,
                             M: T, N: 2560, K: 4096)
            } else {
                // Full Attention (layers 3, 7, 11, 15, 19, 23, 27, 31)
                encodeLinear(enc, A: arena.normed, w: L.attnQgkv!,
                             resid: arena.attnQgkv.buffer, rOff: arena.attnQgkv.offset,
                             out: arena.attnQgkv.buffer, oOff: arena.attnQgkv.offset,
                             M: T, N: 10240, K: 2560)

                let useKVCache = (prefixSession != nil)
                let kBuf = statefulCaches?.kCache ?? arena.attnKScratch.buffer
                let vBuf = statefulCaches?.vCache ?? arena.attnVScratch.buffer
                let kOff = useKVCache ? (L.cacheIdx * arena.kLayerStride) : arena.attnKScratch.offset
                let vOff = useKVCache ? (L.cacheIdx * arena.kLayerStride) : arena.attnVScratch.offset

                for b in 0..<B {
                    let sb = seqs[b].count
                    let ob = offs[b]
                    let kvLen = useKVCache ? (prefixLen + sb) : sb
                    let kvStride = useKVCache ? arena.boxCtx : sb
                    var ap = AttnParams(
                        S: UInt32(sb), kvLen: UInt32(kvLen), kvStride: UInt32(kvStride),
                        cacheOffset: UInt32(prefixLen),
                        isBidirectional: (!useKVCache && bidirectionalFlags[b]) ? 1 : 0,
                        lastTokenOnly: isLastLayer ? 1 : 0,
                        rmsEps: rmsEps
                    )
                    enc.setComputePipelineState(pipelines.attnQKNormMRoPEScatter)
                    enc.setBuffer(arena.attnQgkv.buffer, offset: arena.attnQgkv.offset + ob * 10240 * 2, index: 0)
                    enc.setBuffer(wBuf, offset: L.attnQNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.attnKNorm, index: 2)
                    enc.setBuffer(arena.ropeCos, offset: ob * 64 * 2, index: 3)
                    enc.setBuffer(arena.ropeSin, offset: ob * 64 * 2, index: 4)
                    enc.setBuffer(arena.attnQ.buffer, offset: arena.attnQ.offset, index: 5)
                    enc.setBuffer(arena.attnGate.buffer, offset: arena.attnGate.offset, index: 6)
                    enc.setBuffer(kBuf, offset: kOff, index: 7)
                    enc.setBuffer(vBuf, offset: vOff, index: 8)
                    enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 9)
                    enc.dispatchThreadgroups(MTLSize(width: 20, height: sb, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                    if isLastLayer {
                        // Layer-31 batch pruning: emit ONLY each sequence's final token into attnOut[b]!
                        encodeDecodeAttention(
                            enc, params: ap,
                            kBuf: kBuf, kOff: kOff,
                            vBuf: vBuf, vOff: vOff,
                            outBuf: arena.attnOut.buffer, outOff: arena.attnOut.offset + b * 4096 * 2
                        )
                    } else {
                        encodePrefillAttention(
                            enc, seqLen: sb, params: ap,
                            kBuf: kBuf, kOff: kOff,
                            vBuf: vBuf, vOff: vOff,
                            outBuf: arena.attnOut.buffer, outOff: arena.attnOut.offset + ob * 4096 * 2
                        )
                    }
                }

                encodeLinear(enc, A: arena.attnOut.buffer, aOff: arena.attnOut.offset,
                             w: L.attnO!, resid: arena.blockDelta, out: arena.blockDelta,
                             M: postM, N: 2560, K: 4096)
            }

            // Post-attention residual add + RMSNorm
            if isLastLayer {
                for b in 0..<B {
                    let lastTok = offs[b] + seqs[b].count - 1
                    encodeRMSNorm(
                        enc,
                        resid: arena.resid, rOff: lastTok * 2560 * 2,
                        delta: arena.blockDelta, dOff: b * 2560 * 2,
                        normOff: L.postAttnNorm,
                        out: arena.normed, oOff: b * 2560 * 2,
                        S: 1, addDelta: true, tapIndex: -1, lastTokenOnly: false
                    )
                }
            } else {
                encodeRMSNorm(
                    enc,
                    resid: arena.resid, delta: arena.blockDelta,
                    normOff: L.postAttnNorm, out: arena.normed,
                    S: T, addDelta: true, tapIndex: -1, lastTokenOnly: false
                )
            }

            encodeSwiGLU(enc, A: arena.normed, gate: L.mlpGate, up: L.mlpUp,
                         out: arena.mlpMid.buffer, oOff: arena.mlpMid.offset,
                         M: postM, N: 9216, K: 2560)
            encodeLinear(enc, A: arena.mlpMid.buffer, aOff: arena.mlpMid.offset,
                         w: L.mlpDown, resid: arena.mlpOut, out: arena.mlpOut,
                         M: postM, N: 2560, K: 9216)
        }

        // 3. Final RMSNorm (each item's pruned last token -> normed[b]) + single batched readout_lm_head [B, 288]
        for b in 0..<B {
            let lastTok = offs[b] + seqs[b].count - 1
            encodeRMSNorm(
                enc,
                resid: arena.resid, rOff: lastTok * 2560 * 2,
                delta: arena.mlpOut, dOff: b * 2560 * 2,
                normOff: finalNormOff,
                out: arena.normed, oOff: b * 2560 * 2,
                S: 1, addDelta: true, tapIndex: -1, lastTokenOnly: false
            )
        }
        var headP = QmmParams(M: UInt32(B), N: UInt32(readoutPaddedSize), K: 2560, addResidual: 1 /* OutFP32 */)
        enc.setComputePipelineState(pipelines.qmvFP16)
        enc.setBuffer(arena.normed, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: readoutHeadOff, index: 1)
        enc.setBuffer(arena.logitsFP32, offset: 0, index: 2)
        enc.setBuffer(arena.workspace, offset: 0, index: 3)
        enc.setBytes(&headP, length: MemoryLayout<QmmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (readoutPaddedSize + 3) / 4, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func readBatchLogitsAndAux(batchIndex b: Int) -> (logits: [Float], aux: [Float16]) {
        let lp = arena.logitsFP32.contents().bindMemory(to: Float.self, capacity: (b + 1) * readoutPaddedSize)
            .advanced(by: b * readoutPaddedSize)
        let logits = Array(UnsafeBufferPointer(start: lp, count: readoutVocabSize))
        let ap = arena.auxResFP16.contents().bindMemory(to: Float16.self, capacity: (b + 1) * 4 * 2560)
            .advanced(by: b * 4 * 2560)
        let aux = Array(UnsafeBufferPointer(start: ap, count: 4 * 2560))
        return (logits, aux)
    }

    /// Evaluate multiple follow-up questions against one cached `PrefixSession` in a SINGLE packed weight pass!
    /// Hits ~40+ decisions/sec on M4 Max by sharing all 32 layers' weight reads across all questions.
    public func decideWithPrefixBatch(
        session: PrefixSession,
        questions: [PrefixQuestion],
        maxBatchTokens: Int = 1024
    ) throws -> [DecideResult] {
        guard !questions.isEmpty else { return [] }
        let effectiveMaxTokens = max(1, maxBatchTokens)

        var allNames = [[String]]()
        var allDescs = [[String]]()
        var allIds = [[Int]]()
        var allCos = [[Float16]]()
        var allSin = [[Float16]]()
        allNames.reserveCapacity(questions.count)
        allDescs.reserveCapacity(questions.count)
        allIds.reserveCapacity(questions.count)
        allCos.reserveCapacity(questions.count)
        allSin.reserveCapacity(questions.count)

        for q in questions {
            try validateOptions(q.options, type: q.type)
            let names = q.options.map(\.name)
            let descs = q.options.map(\.description)
            let suffixText = buildPrefixSuffixText(
                session: session, instructions: q.instructions, optionDescriptions: descs, trim: q.trim
            )
            let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
            try validateSession(session, suffixLen: ids.count)
            let pos = (0..<ids.count).map { session.nextPosStart + $0 }
            let (c16, s16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)
            allNames.append(names); allDescs.append(descs); allIds.append(ids); allCos.append(c16); allSin.append(s16)
        }

        var results = [DecideResult]()
        results.reserveCapacity(questions.count)
        var cursor = 0
        while cursor < questions.count {
            var end = cursor
            var tokSum = 0
            while end < questions.count && (end == cursor || (tokSum + allIds[end].count <= effectiveMaxTokens && (end - cursor) < 16)) {
                tokSum += allIds[end].count
                end += 1
            }
            let sliceCount = end - cursor
            let (avgMs, batchOutputs): (Double, [([Float], [Float16])]) = try gpuGate.withLockSync {
                try autoreleasepool {
                    defer { try? arena.shrinkToBaselineIfNeeded() }
                    let cb = try makeCommandBuffer(stage: "decideWithPrefixBatch")
                    try encodePackedBatchForward(
                        commandBuffer: cb,
                        seqs: Array(allIds[cursor..<end]),
                        cosList: Array(allCos[cursor..<end]),
                        sinList: Array(allSin[cursor..<end]),
                        bidirectionalFlags: [Bool](repeating: false, count: sliceCount),
                        prefixSession: session
                    )
                    let gpuMs = try commitAndCheck(cb, stage: "decideWithPrefixBatch")
                    var outs = [([Float], [Float16])]()
                    outs.reserveCapacity(sliceCount)
                    for localIdx in 0..<sliceCount {
                        outs.append(readBatchLogitsAndAux(batchIndex: localIdx))
                    }
                    return (gpuMs / Double(sliceCount), outs)
                }
            }
            for localIdx in 0..<sliceCount {
                let gi = cursor + localIdx
                let q = questions[gi]
                var names = allNames[gi], descs = allDescs[gi]
                let (logits, aux) = batchOutputs[localIdx]
                results.append(formatDecision(
                    qtype: q.type, names: &names, descs: &descs, logits: logits, aux: aux,
                    seqLen: session.prefixLen + allIds[gi].count, isImage: session.isImage,
                    visionMs: 0.0, backboneMs: avgMs,
                    useCalibrator: q.useCalibrator, applyIDK: q.applyIDK, applyFloor: q.applyFloor
                ))
            }
            cursor = end
        }
        return results
    }

    /// Non-blocking Swift Concurrency variant of `decideWithPrefixBatch`.
    public func decideWithPrefixBatchAsync(
        session: PrefixSession,
        questions: [PrefixQuestion],
        maxBatchTokens: Int = 1024
    ) async throws -> [DecideResult] {
        try Task.checkCancellation()
        guard !questions.isEmpty else { return [] }
        let effectiveMaxTokens = max(1, maxBatchTokens)

        var allNames = [[String]]()
        var allDescs = [[String]]()
        var allIds = [[Int]]()
        var allCos = [[Float16]]()
        var allSin = [[Float16]]()
        allNames.reserveCapacity(questions.count)
        allDescs.reserveCapacity(questions.count)
        allIds.reserveCapacity(questions.count)
        allCos.reserveCapacity(questions.count)
        allSin.reserveCapacity(questions.count)

        for q in questions {
            try validateOptions(q.options, type: q.type)
            let names = q.options.map(\.name)
            let descs = q.options.map(\.description)
            let suffixText = buildPrefixSuffixText(
                session: session, instructions: q.instructions, optionDescriptions: descs, trim: q.trim
            )
            let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
            try validateSession(session, suffixLen: ids.count)
            let pos = (0..<ids.count).map { session.nextPosStart + $0 }
            let (c16, s16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)
            allNames.append(names); allDescs.append(descs); allIds.append(ids); allCos.append(c16); allSin.append(s16)
        }

        var results = [DecideResult]()
        results.reserveCapacity(questions.count)
        var cursor = 0
        while cursor < questions.count {
            try Task.checkCancellation()
            var end = cursor
            var tokSum = 0
            while end < questions.count && (end == cursor || (tokSum + allIds[end].count <= effectiveMaxTokens && (end - cursor) < 16)) {
                tokSum += allIds[end].count
                end += 1
            }
            let sliceCount = end - cursor
            let seqSlice = Array(allIds[cursor..<end])
            let cosSlice = Array(allCos[cursor..<end])
            let sinSlice = Array(allSin[cursor..<end])
            let (avgMs, batchOutputs): (Double, [([Float], [Float16])]) = try await gpuGate.withLockAsync {
                try Task.checkCancellation()
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "decideWithPrefixBatchAsync")
                try encodePackedBatchForward(
                    commandBuffer: cb,
                    seqs: seqSlice,
                    cosList: cosSlice,
                    sinList: sinSlice,
                    bidirectionalFlags: [Bool](repeating: false, count: sliceCount),
                    prefixSession: session
                )
                let gpuMs = try await commitAndAwaitCheck(cb, stage: "decideWithPrefixBatchAsync")
                var outs = [([Float], [Float16])]()
                outs.reserveCapacity(sliceCount)
                for localIdx in 0..<sliceCount {
                    outs.append(readBatchLogitsAndAux(batchIndex: localIdx))
                }
                return (gpuMs / Double(sliceCount), outs)
            }
            for localIdx in 0..<sliceCount {
                let gi = cursor + localIdx
                let q = questions[gi]
                var names = allNames[gi], descs = allDescs[gi]
                let (logits, aux) = batchOutputs[localIdx]
                results.append(formatDecision(
                    qtype: q.type, names: &names, descs: &descs, logits: logits, aux: aux,
                    seqLen: session.prefixLen + allIds[gi].count, isImage: session.isImage,
                    visionMs: 0.0, backboneMs: avgMs,
                    useCalibrator: q.useCalibrator, applyIDK: q.applyIDK, applyFloor: q.applyFloor
                ))
            }
            cursor = end
        }
        return results
    }

    public struct BatchRequest: Sendable {
        public let type: QuestionType
        public let stateText: String
        public let instructions: String
        public let options: [OptionItem]
        public let images: [ImageInput]
        public let encodedImages: [EncodedImageBuffer]?
        public let bidirectional: Bool
        public let useCalibrator: Bool
        public let applyIDK: Bool
        public let applyFloor: Bool
        public let trim: Bool
        public let preferHighRes: Bool

        internal var hasImages: Bool {
            !images.isEmpty || !(encodedImages?.isEmpty ?? true)
        }

        public init(
            type: QuestionType,
            stateText: String,
            instructions: String,
            options: [OptionItem],
            images: [ImageInput] = [],
            encodedImages: [EncodedImageBuffer]? = nil,
            bidirectional: Bool = true,
            useCalibrator: Bool = true,
            applyIDK: Bool = false,
            applyFloor: Bool = true,
            trim: Bool = true,
            preferHighRes: Bool = false
        ) {
            self.type = type
            self.stateText = stateText
            self.instructions = instructions
            self.options = options
            self.images = images
            self.encodedImages = encodedImages
            self.bidirectional = bidirectional
            self.useCalibrator = useCalibrator
            self.applyIDK = applyIDK
            self.applyFloor = applyFloor
            self.trim = trim
            self.preferHighRes = preferHighRes
        }
    }

    private struct PreparedBatchItem: Sendable {
        let index: Int
        let ids: [Int]
        let cos16: [Float16]
        let sin16: [Float16]
        let names: [String]
        let descs: [String]
    }

    private func decideImageRequestAsync(_ req: BatchRequest) async throws -> DecideResult {
        try Task.checkCancellation()
        var encImgs = [EncodedImageBuffer]()
        var visionMs = 0.0
        if let pre = req.encodedImages, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !req.images.isEmpty {
            encImgs.reserveCapacity(req.images.count)
            try await gpuGate.withLockAsync {
                for img in req.images {
                    try Task.checkCancellation()
                    let ei = try await encodeImageAsyncLocked(img, preferHighRes: req.preferHighRes)
                    encImgs.append(ei)
                    visionMs += ei.gpuMs
                }
            }
        }
        let imgGrids = encImgs.map(\.gridTHW)

        var names = req.options.map(\.name)
        var descs = req.options.map(\.description)
        let labels = serveConfig.wideLabels.map(\.label)
        let userTurn = PromptContract.buildUserTurn(
            stateText: req.stateText,
            instructions: req.instructions,
            optionDescriptions: descs,
            wideLabels: labels,
            trim: req.trim,
            ask: serveConfig.ask
        )
        let chat = PromptContract.buildChatText(
            system: serveConfig.systemOverride,
            userText: userTurn,
            numImages: encImgs.count,
            quote: true
        )
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: imgGrids
        )
        let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imgGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        try Task.checkCancellation()
        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "decideBatch.image")
            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: ids,
                encodedImages: encImgs,
                cos16: cos16,
                sin16: sin16,
                bidirectional: req.bidirectional,
                useCache: false,
                cacheOffset: 0,
                computeReadout: true,
                pruneLastLayer: true
            )
            let ms = try await commitAndAwaitCheck(cb, stage: "decideBatch.image")
            let (l, a) = readLogitsAndAux()
            return (ms, l, a)
        }

        return formatDecision(
            qtype: req.type, names: &names, descs: &descs, logits: logits, aux: aux,
            seqLen: ids.count, isImage: true,
            visionMs: visionMs, backboneMs: backboneMs,
            useCalibrator: req.useCalibrator, applyIDK: req.applyIDK, applyFloor: req.applyFloor
        )
    }

    /// Execute a batch of decisions with bounded parallel CPU tokenization + packed multi-request GPU weight sharing!
    /// Contiguous text-only runs are packed into shared `[sum(S_b), H]` GEMM passes (~13+ TFLOPS) for max throughput.
    public func decideBatch(_ requests: [BatchRequest], maxBatchTokens: Int? = nil) async throws -> [DecideResult] {
        guard !requests.isEmpty else { return [] }
        for req in requests {
            try validateOptions(req.options, type: req.type)
            if let pre = req.encodedImages, !pre.isEmpty {
                try validateEncodedImages(pre)
            }
        }
        let effectiveMaxTokens = max(1, maxBatchTokens ?? profile.defaultInitialMaxSeq)
        let maxWorkers = max(1, min(ProcessInfo.processInfo.activeProcessorCount, 8))
        let windowSize = 64

        let labels = serveConfig.wideLabels.map(\.label)
        let ask = serveConfig.ask
        let systemOverride = serveConfig.systemOverride
        let tok = tokenizer

        var results = [DecideResult]()
        results.reserveCapacity(requests.count)

        var windowStart = 0
        while windowStart < requests.count {
            try Task.checkCancellation()
            let windowEnd = min(requests.count, windowStart + windowSize)
            let windowSlice = Array(requests[windowStart..<windowEnd])

            let prepared: [PreparedBatchItem] = try await withThrowingTaskGroup(of: PreparedBatchItem.self) { group in
                var nextIdx = 0
                let initialCount = min(maxWorkers, windowSlice.count)
                func enqueue(_ localIdx: Int) {
                    let req = windowSlice[localIdx]
                    group.addTask {
                        try Task.checkCancellation()
                        let names = req.options.map(\.name)
                        let descs = req.options.map(\.description)
                        if !req.hasImages {
                            let user = PromptContract.buildUserTurn(
                                stateText: req.stateText, instructions: req.instructions,
                                optionDescriptions: descs, wideLabels: labels, trim: req.trim, ask: ask
                            )
                            let chat = PromptContract.buildChatText(
                                system: systemOverride, userText: user, numImages: 0, quote: true
                            )
                            let (ids, mm) = PromptContract.encodeMultimodalPrompt(chatText: chat, tokenizer: tok, imageGridsTHW: [])
                            let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mm, imageGridsTHW: [])
                            let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)
                            return PreparedBatchItem(index: localIdx, ids: ids, cos16: cos16, sin16: sin16, names: names, descs: descs)
                        }
                        return PreparedBatchItem(index: localIdx, ids: [], cos16: [], sin16: [], names: names, descs: descs)
                    }
                }
                while nextIdx < initialCount {
                    enqueue(nextIdx)
                    nextIdx += 1
                }
                var arr = [PreparedBatchItem]()
                arr.reserveCapacity(windowSlice.count)
                while let item = try await group.next() {
                    arr.append(item)
                    if nextIdx < windowSlice.count {
                        try Task.checkCancellation()
                        enqueue(nextIdx)
                        nextIdx += 1
                    }
                }
                return arr.sorted { $0.index < $1.index }
            }

            var cursor = 0
            while cursor < windowSlice.count {
                try Task.checkCancellation()
                if windowSlice[cursor].hasImages {
                    let res = try await decideImageRequestAsync(windowSlice[cursor])
                    results.append(res)
                    cursor += 1
                    continue
                }

                // Collect contiguous text-only requests up to effectiveMaxTokens / 16 items
                var end = cursor
                var tokSum = 0
                while end < windowSlice.count && !windowSlice[end].hasImages &&
                      (end == cursor || (tokSum + prepared[end].ids.count <= effectiveMaxTokens && (end - cursor) < 16)) {
                    tokSum += prepared[end].ids.count
                    end += 1
                }
                let sliceCount = end - cursor
                let seqs = (cursor..<end).map { prepared[$0].ids }
                let cosList = (cursor..<end).map { prepared[$0].cos16 }
                let sinList = (cursor..<end).map { prepared[$0].sin16 }
                let biFlags = (cursor..<end).map { windowSlice[$0].bidirectional }

                let (avgMs, batchOutputs): (Double, [([Float], [Float16])]) = try await gpuGate.withLockAsync {
                    try Task.checkCancellation()
                    defer { try? arena.shrinkToBaselineIfNeeded() }
                    let cb = try makeCommandBuffer(stage: "decideBatch.text")
                    try encodePackedBatchForward(
                        commandBuffer: cb, seqs: seqs, cosList: cosList, sinList: sinList,
                        bidirectionalFlags: biFlags, prefixSession: nil
                    )
                    let gpuMs = try await commitAndAwaitCheck(cb, stage: "decideBatch.text")
                    var outs = [([Float], [Float16])]()
                    outs.reserveCapacity(sliceCount)
                    for localIdx in 0..<sliceCount {
                        outs.append(readBatchLogitsAndAux(batchIndex: localIdx))
                    }
                    return (gpuMs / Double(sliceCount), outs)
                }

                for localIdx in 0..<sliceCount {
                    let gi = cursor + localIdx
                    let req = windowSlice[gi]
                    var names = prepared[gi].names, descs = prepared[gi].descs
                    let (logits, aux) = batchOutputs[localIdx]
                    results.append(formatDecision(
                        qtype: req.type, names: &names, descs: &descs, logits: logits, aux: aux,
                        seqLen: seqs[localIdx].count, isImage: false, visionMs: 0, backboneMs: avgMs,
                        useCalibrator: req.useCalibrator, applyIDK: req.applyIDK, applyFloor: req.applyFloor
                    ))
                }
                cursor = end
            }

            windowStart = windowEnd
        }
        return results
    }

    // MARK: - Calibration & Post-Processing (Exact Mirror of H2O v2.0.3 Contract)

    internal func formatDecision(
        qtype: QuestionType,
        names: inout [String],
        descs: inout [String],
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
