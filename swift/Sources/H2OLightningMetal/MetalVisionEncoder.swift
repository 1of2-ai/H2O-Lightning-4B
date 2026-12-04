internal import CH2OMetalShaderABI
import Foundation
import H2OLightningHost
import Metal
import os

/// GPU-resident encoded image embeddings `[numTokens, 2560]` FP16, reusable across multiple decisions / Box calls
/// with zero CPU readback!
public struct EncodedImageBuffer: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let bucket: VisionBucket
    public let gpuMs: Double
    public var numTokens: Int { bucket.numTokens }
    public var gridTHW: (Int, Int, Int) { bucket.gridTHW }
}

/// Bare-metal 24-block Qwen3.5 Vision Encoder running entirely inside a single `MTLCommandBuffer`:
///   - Lazily allocates scratch buffers sized to the largest bucket actually encoded (`0 MiB` for text-only!)
///   - GPU bit-exact Pillow 22-bit BICUBIC resize + merge-block packing
///   - FP16 -> FP32 `mpp::tensor_ops::matmul2d` GEMMs + FP32 residuals & LayerNorm (zero block-23 FP16 overflow!)
///   - Metal 4 MPP FlashAttention-2 (8 KB shared memory, zero `[16, N, N]` DRAM materialization)
internal final class MetalVisionEncoder: @unchecked Sendable {
    internal enum VisionError: Error, LocalizedError {
        case invalidDimensions(width: Int, height: Int, reason: String)
        case invalidRGBLength(actual: Int, expected: Int)
        case unsupportedBucket(String)
        case allocationFailed(name: String, bytes: Int)
        case gpuExecutionFailed(stage: String, status: MTLCommandBufferStatus, underlying: String?)

        internal var errorDescription: String? {
            switch self {
            case .invalidDimensions(let w, let h, let reason):
                return "Invalid vision input dimensions \(w)x\(h): \(reason)"
            case .invalidRGBLength(let actual, let expected):
                return "RGB buffer length \(actual) is smaller than required \(expected) bytes"
            case .unsupportedBucket(let name):
                return "Unsupported or unrecognized vision bucket '\(name)'"
            case .allocationFailed(let name, let bytes):
                return "Failed to allocate Metal vision resource '\(name)' (\(bytes) bytes)"
            case .gpuExecutionFailed(let stage, let status, let underlying):
                return "Metal vision GPU execution failed at \(stage) (status=\(status.rawValue)): \(underlying ?? "unknown error")"
            }
        }
    }

    internal struct LayerWeights: Sendable {
        let norm1W: Int
        let norm1B: Int
        let qkvW: Int
        let qkvB: Int
        let projW: Int
        let projB: Int
        let norm2W: Int
        let norm2B: Int
        let fc1W: Int
        let fc1B: Int
        let fc2W: Int
        let fc2B: Int
    }

    internal struct BucketTables: Sendable {
        let biIdxOff: Int
        let biWOff: Int
        let rotCosOff: Int
        let rotSinOff: Int
    }

    public static let maxInputPixels = 64_000_000
    public static let maxTransientBytes = 256 * 1024 * 1024
    private static let transientRetainCapBytes = 32 * 1024 * 1024

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let store: MetalWeightStore
    private let pso: MetalPipelineLibrary
    public let profile: MetalDeviceProfile

    // Cached weight byte offsets
    private let patchW: Int
    private let patchB: Int
    private let posRaw: Int
    private let layers: [LayerWeights]
    private let mergerNormW: Int
    private let mergerNormB: Int
    private let mergerFc1W: Int
    private let mergerFc1B: Int
    private let mergerFc2W: Int
    private let mergerFc2B: Int
    private let bucketTables: [String: BucketTables]

    // Lazily allocated, bucket-sized scratch buffers (0 B until first image encode!)
    private var allocN: Int = 0
    private var rgbBuf: MTLBuffer?
    private var horizBuf: MTLBuffer?
    private var patchesBuf: MTLBuffer?
    private var xFP32: MTLBuffer?
    private var normedFP16: MTLBuffer?
    private var qHead: MTLBuffer?
    private var kHead: MTLBuffer?
    private var vHead: MTLBuffer?
    private var attnOutFP16: MTLBuffer?
    private var mlpFP16: MTLBuffer? // also aliases QKV FP16 [N, 3072] during attention sub-block!

    // Tiny reusable BICUBIC coeff staging buffers (also lazy)
    private var hXminBuf: MTLBuffer?
    private var hCntBuf: MTLBuffer?
    private var hCoeffBuf: MTLBuffer?
    private var vXminBuf: MTLBuffer?
    private var vCntBuf: MTLBuffer?
    private var vCoeffBuf: MTLBuffer?
    private var cachedHKey: (Int, Int) = (-1, -1)
    private var cachedVKey: (Int, Int) = (-1, -1)
    private var cachedHKsize: Int = 0
    private var cachedVKsize: Int = 0

    private let _scratchBytesLock = OSAllocatedUnfairLock<Int>(initialState: 0)

    private func computeScratchBytes() -> Int {
        let bufs: [MTLBuffer?] = [
            rgbBuf, horizBuf, patchesBuf, xFP32, normedFP16,
            qHead, kHead, vHead, attnOutFP16, mlpFP16,
            hXminBuf, hCntBuf, hCoeffBuf, vXminBuf, vCntBuf, vCoeffBuf
        ]
        return bufs.compactMap { $0?.length }.reduce(0, +)
    }

    private func refreshScratchBytes() {
        let total = computeScratchBytes()
        _scratchBytesLock.withLock { $0 = total }
    }

    /// Total GPU scratch bytes currently allocated by the vision encoder (`0` before first `encode`). Thread-safe.
    public var allocatedScratchBytes: Int {
        _scratchBytesLock.withLock { $0 }
    }

    public init(
        device: MTLDevice,
        queue: MTLCommandQueue,
        store: MetalWeightStore,
        pipelines: MetalPipelineLibrary,
        profile: MetalDeviceProfile? = nil
    ) throws {
        self.device = device
        self.queue = queue
        self.store = store
        self.pso = pipelines
        self.profile = try profile ?? MetalDeviceProfile.detect(device: device)

        self.patchW = try store.tensor("V.patch_embed.w").offset
        self.patchB = try store.tensor("V.patch_embed.b").offset
        self.posRaw = try store.tensor("V.pos_embed.raw").offset

        var lArr = [LayerWeights]()
        for j in 0..<store.manifest.visionConfig.depth {
            lArr.append(LayerWeights(
                norm1W: try store.tensor("V.B\(j).norm1.w").offset,
                norm1B: try store.tensor("V.B\(j).norm1.b").offset,
                qkvW: try store.tensor("V.B\(j).qkv.w").offset,
                qkvB: try store.tensor("V.B\(j).qkv.b").offset,
                projW: try store.tensor("V.B\(j).proj.w").offset,
                projB: try store.tensor("V.B\(j).proj.b").offset,
                norm2W: try store.tensor("V.B\(j).norm2.w").offset,
                norm2B: try store.tensor("V.B\(j).norm2.b").offset,
                fc1W: try store.tensor("V.B\(j).fc1.w").offset,
                fc1B: try store.tensor("V.B\(j).fc1.b").offset,
                fc2W: try store.tensor("V.B\(j).fc2.w").offset,
                fc2B: try store.tensor("V.B\(j).fc2.b").offset
            ))
        }
        self.layers = lArr

        self.mergerNormW = try store.tensor("V.merger.norm.w").offset
        self.mergerNormB = try store.tensor("V.merger.norm.b").offset
        self.mergerFc1W = try store.tensor("V.merger.fc1.w").offset
        self.mergerFc1B = try store.tensor("V.merger.fc1.b").offset
        self.mergerFc2W = try store.tensor("V.merger.fc2.w").offset
        self.mergerFc2B = try store.tensor("V.merger.fc2.b").offset

        var bMap = [String: BucketTables]()
        for b in VisionBucket.allBuckets {
            bMap[b.name] = BucketTables(
                biIdxOff: try store.tensor("V.B_\(b.name).bi_idx").offset,
                biWOff: try store.tensor("V.B_\(b.name).bi_w").offset,
                rotCosOff: try store.tensor("V.B_\(b.name).rot_cos").offset,
                rotSinOff: try store.tensor("V.B_\(b.name).rot_sin").offset
            )
        }
        self.bucketTables = bMap
    }

    private func makeBuffer(length: Int, options: MTLResourceOptions, name: String) throws -> MTLBuffer {
        let allocLen = max(length, 256)
        guard let buf = device.makeBuffer(length: allocLen, options: options) else {
            throw VisionError.allocationFailed(name: name, bytes: allocLen)
        }
        return buf
    }

    private func ensurePatchScratch(_ N: Int) throws {
        guard N > 0 else {
            throw VisionError.invalidDimensions(width: N, height: 1, reason: "numPatches must be > 0")
        }
        guard N > allocN else { return }
        let newPatches = try makeBuffer(length: N * 1536 * 2, options: .storageModePrivate, name: "patchesBuf")
        let newX = try makeBuffer(length: N * 1024 * 4, options: .storageModePrivate, name: "xFP32")
        let newNormed = try makeBuffer(length: N * 1024 * 2, options: .storageModePrivate, name: "normedFP16")
        let newQ = try makeBuffer(length: 16 * N * 64 * 2, options: .storageModePrivate, name: "qHead")
        let newK = try makeBuffer(length: 16 * N * 64 * 2, options: .storageModePrivate, name: "kHead")
        let newV = try makeBuffer(length: 16 * N * 64 * 2, options: .storageModePrivate, name: "vHead")
        let newAttn = try makeBuffer(length: N * 1024 * 2, options: .storageModePrivate, name: "attnOutFP16")
        let newMlp = try makeBuffer(length: N * 4096 * 2, options: .storageModePrivate, name: "mlpFP16")

        self.patchesBuf = newPatches
        self.xFP32 = newX
        self.normedFP16 = newNormed
        self.qHead = newQ
        self.kHead = newK
        self.vHead = newV
        self.attnOutFP16 = newAttn
        self.mlpFP16 = newMlp
        self.allocN = N
        refreshScratchBytes()
    }

    private func ensureCoeffTables(inW: Int, inH: Int, outW: Int, outH: Int) throws {
        if cachedHKey != (inW, outW) {
            let tab = ImagePreprocess.precomputeCoeffs(inSize: inW, outSize: outW)
            let xmins = tab.xmins.map { Int32($0) }
            let cnts = tab.counts.map { Int32($0) }
            let coeffBytes = tab.coeffs.count * 4
            let idxBytes = outW * 4

            let cBuf: MTLBuffer
            if let existing = hCoeffBuf, existing.length >= coeffBytes {
                cBuf = existing
            } else {
                cBuf = try makeBuffer(length: coeffBytes, options: .storageModeShared, name: "hCoeffBuf")
            }
            let xBuf: MTLBuffer
            let nBuf: MTLBuffer
            if let exX = hXminBuf, let exC = hCntBuf, exX.length >= idxBytes, exC.length >= idxBytes {
                xBuf = exX; nBuf = exC
            } else {
                xBuf = try makeBuffer(length: idxBytes, options: .storageModeShared, name: "hXminBuf")
                nBuf = try makeBuffer(length: idxBytes, options: .storageModeShared, name: "hCntBuf")
            }

            if idxBytes > 0 {
                xmins.withUnsafeBytes { if let p = $0.baseAddress { memcpy(xBuf.contents(), p, idxBytes) } }
                cnts.withUnsafeBytes { if let p = $0.baseAddress { memcpy(nBuf.contents(), p, idxBytes) } }
            }
            if coeffBytes > 0 {
                tab.coeffs.withUnsafeBytes { if let p = $0.baseAddress { memcpy(cBuf.contents(), p, coeffBytes) } }
            }
            self.hCoeffBuf = cBuf
            self.hXminBuf = xBuf
            self.hCntBuf = nBuf
            self.cachedHKey = (inW, outW)
            self.cachedHKsize = tab.ksize
            refreshScratchBytes()
        }
        if cachedVKey != (inH, outH) {
            let tab = ImagePreprocess.precomputeCoeffs(inSize: inH, outSize: outH)
            let xmins = tab.xmins.map { Int32($0) }
            let cnts = tab.counts.map { Int32($0) }
            let coeffBytes = tab.coeffs.count * 4
            let idxBytes = outH * 4

            let cBuf: MTLBuffer
            if let existing = vCoeffBuf, existing.length >= coeffBytes {
                cBuf = existing
            } else {
                cBuf = try makeBuffer(length: coeffBytes, options: .storageModeShared, name: "vCoeffBuf")
            }
            let xBuf: MTLBuffer
            let nBuf: MTLBuffer
            if let exX = vXminBuf, let exC = vCntBuf, exX.length >= idxBytes, exC.length >= idxBytes {
                xBuf = exX; nBuf = exC
            } else {
                xBuf = try makeBuffer(length: idxBytes, options: .storageModeShared, name: "vXminBuf")
                nBuf = try makeBuffer(length: idxBytes, options: .storageModeShared, name: "vCntBuf")
            }

            if idxBytes > 0 {
                xmins.withUnsafeBytes { if let p = $0.baseAddress { memcpy(xBuf.contents(), p, idxBytes) } }
                cnts.withUnsafeBytes { if let p = $0.baseAddress { memcpy(nBuf.contents(), p, idxBytes) } }
            }
            if coeffBytes > 0 {
                tab.coeffs.withUnsafeBytes { if let p = $0.baseAddress { memcpy(cBuf.contents(), p, coeffBytes) } }
            }
            self.vCoeffBuf = cBuf
            self.vXminBuf = xBuf
            self.vCntBuf = nBuf
            self.cachedVKey = (inH, outH)
            self.cachedVKsize = tab.ksize
            refreshScratchBytes()
        }
    }

    /// Release all lazy patch, resize, and bicubic coefficient scratch buffers (reclaiming up to ~95 MiB).
    internal func releaseScratchMemory() {
        allocN = 0
        rgbBuf = nil
        horizBuf = nil
        patchesBuf = nil
        xFP32 = nil
        normedFP16 = nil
        qHead = nil
        kHead = nil
        vHead = nil
        attnOutFP16 = nil
        mlpFP16 = nil
        hXminBuf = nil
        hCntBuf = nil
        hCoeffBuf = nil
        vXminBuf = nil
        vCntBuf = nil
        vCoeffBuf = nil
        cachedHKey = (-1, -1)
        cachedVKey = (-1, -1)
        cachedHKsize = 0
        cachedVKsize = 0
        refreshScratchBytes()
    }

    private func releaseOversizedTransients() {
        var changed = false
        if let r = rgbBuf, r.length > Self.transientRetainCapBytes {
            rgbBuf = nil
            changed = true
        }
        if let h = horizBuf, h.length > Self.transientRetainCapBytes {
            horizBuf = nil
            changed = true
        }
        if changed {
            refreshScratchBytes()
        }
    }

    private func encodeCommandBuffer(
        rgb: [UInt8],
        width inW: Int,
        height inH: Int,
        bucket: VisionBucket
    ) throws -> (cb: MTLCommandBuffer, outBuf: MTLBuffer, bucket: VisionBucket) {
        guard inW > 0, inH > 0 else {
            throw VisionError.invalidDimensions(width: inW, height: inH, reason: "width and height must be positive")
        }
        let (pixels, pxOverflow) = inW.multipliedReportingOverflow(by: inH)
        guard !pxOverflow, pixels <= Self.maxInputPixels else {
            throw VisionError.invalidDimensions(
                width: inW, height: inH,
                reason: "pixel count exceeds limit \(Self.maxInputPixels)"
            )
        }
        let (expectedRGB, rgbOverflow) = pixels.multipliedReportingOverflow(by: 3)
        guard !rgbOverflow else {
            throw VisionError.invalidDimensions(width: inW, height: inH, reason: "RGB byte count overflow")
        }
        guard rgb.count >= expectedRGB else {
            throw VisionError.invalidRGBLength(actual: rgb.count, expected: expectedRGB)
        }
        guard let validBucket = VisionBucket.validated(bucket), let tables = bucketTables[validBucket.name] else {
            throw VisionError.unsupportedBucket(bucket.name)
        }
        let (hRowPx, hRowOv) = inH.multipliedReportingOverflow(by: validBucket.width)
        let (horizNeed, hBytesOv) = hRowPx.multipliedReportingOverflow(by: 3)
        guard !hRowOv, !hBytesOv, horizNeed > 0, horizNeed <= Self.maxTransientBytes else {
            throw VisionError.invalidDimensions(
                width: inW, height: inH,
                reason: "intermediate bicubic buffer exceeds limit \(Self.maxTransientBytes) bytes"
            )
        }

        let N = validBucket.numPatches
        let T = validBucket.numTokens
        let wBuf = store.buffer

        try ensurePatchScratch(N)

        let stagedRGB: MTLBuffer
        if let existing = rgbBuf, existing.length >= expectedRGB {
            stagedRGB = existing
        } else {
            stagedRGB = try makeBuffer(length: expectedRGB, options: .storageModeShared, name: "rgbBuf")
            self.rgbBuf = stagedRGB
        }
        rgb.withUnsafeBytes { raw in
            if let base = raw.baseAddress, expectedRGB > 0 {
                memcpy(stagedRGB.contents(), base, expectedRGB)
            }
        }

        let stagedHoriz: MTLBuffer
        if let existing = horizBuf, existing.length >= horizNeed {
            stagedHoriz = existing
        } else {
            stagedHoriz = try makeBuffer(length: horizNeed, options: .storageModePrivate, name: "horizBuf")
            self.horizBuf = stagedHoriz
        }

        try ensureCoeffTables(inW: inW, inH: inH, outW: validBucket.width, outH: validBucket.height)
        refreshScratchBytes()

        guard let patchesBuf = self.patchesBuf,
              let xFP32 = self.xFP32,
              let normedFP16 = self.normedFP16,
              let qHead = self.qHead,
              let kHead = self.kHead,
              let vHead = self.vHead,
              let attnOutFP16 = self.attnOutFP16,
              let mlpFP16 = self.mlpFP16,
              let hXmin = self.hXminBuf,
              let hCnt = self.hCntBuf,
              let hCoeff = self.hCoeffBuf,
              let vXmin = self.vXminBuf,
              let vCnt = self.vCntBuf,
              let vCoeff = self.vCoeffBuf else {
            throw VisionError.allocationFailed(name: "visionScratch", bytes: 0)
        }

        // Output buffer (shared so tests/callers can inspect if needed, zero-copy for backbone GPU scatter!)
        let outBuf = try makeBuffer(length: T * 2560 * 2, options: .storageModeShared, name: "visionOutBuf")

        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw VisionError.allocationFailed(name: "MTLCommandBuffer/ComputeEncoder", bytes: 0)
        }

        // 1. GPU bit-exact Pillow BICUBIC resize + merge-block patch pack -> patchesBuf [N, 1536] half
        var hp = BicubicPassParams(
            inSize: UInt32(inW), outSize: UInt32(validBucket.width), otherDim: UInt32(inH),
            ksize: UInt32(cachedHKsize), patchW: UInt32(validBucket.patchW), patchH: UInt32(validBucket.patchH)
        )
        enc.setComputePipelineState(pso.bicubicHorizPillow)
        enc.setBuffer(stagedRGB, offset: 0, index: 0)
        enc.setBuffer(hXmin, offset: 0, index: 1)
        enc.setBuffer(hCnt, offset: 0, index: 2)
        enc.setBuffer(hCoeff, offset: 0, index: 3)
        enc.setBuffer(stagedHoriz, offset: 0, index: 4)
        enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: validBucket.width, height: inH, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

        var vp = BicubicPassParams(
            inSize: UInt32(inH), outSize: UInt32(validBucket.height), otherDim: UInt32(validBucket.width),
            ksize: UInt32(cachedVKsize), patchW: UInt32(validBucket.patchW), patchH: UInt32(validBucket.patchH)
        )
        enc.setComputePipelineState(pso.bicubicVertPackPillow)
        enc.setBuffer(stagedHoriz, offset: 0, index: 0)
        enc.setBuffer(vXmin, offset: 0, index: 1)
        enc.setBuffer(vCnt, offset: 0, index: 2)
        enc.setBuffer(vCoeff, offset: 0, index: 3)
        enc.setBuffer(patchesBuf, offset: 0, index: 4)
        enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: validBucket.width, height: validBucket.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

        // Helper for MPP FP16 -> FP32/FP16 GEMM (BM=128 on M5/M6 NAX for 2x weight reuse!)
        func encodeGemm(
            A: MTLBuffer, wOff: Int, bOff: Int, resid: MTLBuffer,
            out32: MTLBuffer, out16: MTLBuffer, M: Int, Ndim: Int, K: Int, mode: UInt32
        ) {
            var gp = GemmParams(M: UInt32(M), N: UInt32(Ndim), K: UInt32(K), epilogueMode: mode)
            let useM128 = profile.useNAXKernels && M >= 128
            let bm = useM128 ? 128 : 64
            enc.setComputePipelineState(useM128 ? pso.gemmFP16MPPM128 : pso.gemmFP16MPP)
            enc.setBuffer(A, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: wOff, index: 1)
            enc.setBuffer(wBuf, offset: bOff, index: 2)
            enc.setBuffer(resid, offset: 0, index: 3)
            enc.setBuffer(out32, offset: 0, index: 4)
            enc.setBuffer(out16, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GemmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (Ndim + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        func encodeLN(wOff: Int, bOff: Int) {
            var lp = VitLNParams(N: UInt32(N), dim: 1024, eps: 1e-6)
            enc.setComputePipelineState(pso.vitLayerNormFP32ToFP16)
            enc.setBuffer(xFP32, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: wOff, index: 1)
            enc.setBuffer(wBuf, offset: bOff, index: 2)
            enc.setBuffer(normedFP16, offset: 0, index: 3)
            enc.setBytes(&lp, length: MemoryLayout<VitLNParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        // 2. Patch Embed + Bilinear Pos Embed -> xFP32 [N, 1024]
        encodeGemm(A: patchesBuf, wOff: patchW, bOff: patchB, resid: xFP32,
                   out32: xFP32, out16: normedFP16, M: N, Ndim: 1024, K: 1536, mode: 0)

        var posP = VitPosParams(N: UInt32(N), dim: 1024)
        enc.setComputePipelineState(pso.vitAddBilinearPosEmbed)
        enc.setBuffer(xFP32, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: posRaw, index: 1)
        enc.setBuffer(wBuf, offset: tables.biIdxOff, index: 2)
        enc.setBuffer(wBuf, offset: tables.biWOff, index: 3)
        enc.setBytes(&posP, length: MemoryLayout<VitPosParams>.stride, index: 4)
        enc.dispatchThreads(MTLSize(width: 1024, height: N, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // 3. 24 Transformer Blocks
        var vitAttnP = VitAttnParams(N: UInt32(N), numHeads: 16, headDim: 64)
        for blk in layers {
            // Attention sub-block (FP16 QKV aliases dead mlpFP16 -> 2x less QKV bandwidth & -45 MiB RAM!)
            encodeLN(wOff: blk.norm1W, bOff: blk.norm1B)
            encodeGemm(A: normedFP16, wOff: blk.qkvW, bOff: blk.qkvB, resid: xFP32,
                       out32: xFP32, out16: mlpFP16, M: N, Ndim: 3072, K: 1024, mode: 4)

            enc.setComputePipelineState(pso.vitQKVRopeSplit)
            enc.setBuffer(mlpFP16, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: tables.rotCosOff, index: 1)
            enc.setBuffer(wBuf, offset: tables.rotSinOff, index: 2)
            enc.setBuffer(qHead, offset: 0, index: 3)
            enc.setBuffer(kHead, offset: 0, index: 4)
            enc.setBuffer(vHead, offset: 0, index: 5)
            enc.setBytes(&vitAttnP, length: MemoryLayout<VitAttnParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: N, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pso.flashAttn2VitMMA)
            enc.setBuffer(qHead, offset: 0, index: 0)
            enc.setBuffer(kHead, offset: 0, index: 1)
            enc.setBuffer(vHead, offset: 0, index: 2)
            enc.setBuffer(attnOutFP16, offset: 0, index: 3)
            enc.setBytes(&vitAttnP, length: MemoryLayout<VitAttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (N + 31) / 32, height: 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            encodeGemm(A: attnOutFP16, wOff: blk.projW, bOff: blk.projB, resid: xFP32,
                       out32: xFP32, out16: normedFP16, M: N, Ndim: 1024, K: 1024, mode: 2)

            // MLP sub-block (fused tanh GELU directly to FP16 — zero cast pass, zero mlpFP32 buffer!)
            encodeLN(wOff: blk.norm2W, bOff: blk.norm2B)
            encodeGemm(A: normedFP16, wOff: blk.fc1W, bOff: blk.fc1B, resid: xFP32,
                       out32: xFP32, out16: mlpFP16, M: N, Ndim: 4096, K: 1024, mode: 1)
            encodeGemm(A: mlpFP16, wOff: blk.fc2W, bOff: blk.fc2B, resid: xFP32,
                       out32: xFP32, out16: normedFP16, M: N, Ndim: 1024, K: 4096, mode: 2)
        }

        // 4. Spatial Merger: LN(dim=1024) -> view as [T=N/4, 4096] -> fc1 (direct FP16 erf GELU!) -> fc2 -> outBuf [T, 2560] half
        encodeLN(wOff: mergerNormW, bOff: mergerNormB)
        encodeGemm(A: normedFP16, wOff: mergerFc1W, bOff: mergerFc1B, resid: xFP32,
                   out32: xFP32, out16: mlpFP16, M: T, Ndim: 4096, K: 4096, mode: 3)
        encodeGemm(A: mlpFP16, wOff: mergerFc2W, bOff: mergerFc2B, resid: xFP32,
                   out32: xFP32, out16: outBuf, M: T, Ndim: 2560, K: 4096, mode: 4)

        enc.endEncoding()
        return (cb, outBuf, validBucket)
    }

    /// Encode raw RGB `[inH, inW, 3]` UInt8 pixels into a GPU-resident `EncodedImageBuffer` `[numTokens, 2560]` FP16.
    public func encode(
        rgb: [UInt8],
        width inW: Int,
        height inH: Int,
        bucket: VisionBucket
    ) throws -> EncodedImageBuffer {
        let (cb, outBuf, validBucket) = try encodeCommandBuffer(rgb: rgb, width: inW, height: inH, bucket: bucket)
        defer { releaseOversizedTransients() }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else {
            throw VisionError.gpuExecutionFailed(
                stage: "visionEncoder.encode",
                status: cb.status,
                underlying: cb.error?.localizedDescription
            )
        }
        let gpuMs = max(0.0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
        return EncodedImageBuffer(buffer: outBuf, bucket: validBucket, gpuMs: gpuMs)
    }

    /// Async GPU-non-blocking variant for Swift concurrency (`decideBatch` image requests).
    internal func encodeAsync(
        rgb: [UInt8],
        width inW: Int,
        height inH: Int,
        bucket: VisionBucket
    ) async throws -> EncodedImageBuffer {
        let (cb, outBuf, validBucket) = try encodeCommandBuffer(rgb: rgb, width: inW, height: inH, bucket: bucket)
        defer { releaseOversizedTransients() }
        cb.commit()
        await cb.completed()
        guard cb.status == .completed else {
            throw VisionError.gpuExecutionFailed(
                stage: "visionEncoder.encodeAsync",
                status: cb.status,
                underlying: cb.error?.localizedDescription
            )
        }
        let gpuMs = max(0.0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
        return EncodedImageBuffer(buffer: outBuf, bucket: validBucket, gpuMs: gpuMs)
    }
}
