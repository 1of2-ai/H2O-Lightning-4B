import Foundation
import H2OLightningHost
import Metal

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
public final class MetalVisionEncoder: @unchecked Sendable {
    public struct LayerWeights {
        public let norm1W: Int
        public let norm1B: Int
        public let qkvW: Int
        public let qkvB: Int
        public let projW: Int
        public let projB: Int
        public let norm2W: Int
        public let norm2B: Int
        public let fc1W: Int
        public let fc1B: Int
        public let fc2W: Int
        public let fc2B: Int
    }

    public struct BucketTables {
        public let biIdxOff: Int
        public let biWOff: Int
        public let rotCosOff: Int
        public let rotSinOff: Int
    }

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

    /// Total GPU scratch bytes currently allocated by the vision encoder (`0` before first `encode`).
    public var allocatedScratchBytes: Int {
        let bufs: [MTLBuffer?] = [
            rgbBuf, horizBuf, patchesBuf, xFP32, normedFP16,
            qHead, kHead, vHead, attnOutFP16, mlpFP16,
            hXminBuf, hCntBuf, hCoeffBuf, vXminBuf, vCntBuf, vCoeffBuf
        ]
        return bufs.compactMap { $0?.length }.reduce(0, +)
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

    private func ensurePatchScratch(_ N: Int) {
        guard N > allocN else { return }
        self.allocN = N
        func priv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
        }
        self.patchesBuf = priv(N * 1536 * 2)
        self.xFP32 = priv(N * 1024 * 4)
        self.normedFP16 = priv(N * 1024 * 2)
        self.qHead = priv(16 * N * 64 * 2)
        self.kHead = priv(16 * N * 64 * 2)
        self.vHead = priv(16 * N * 64 * 2)
        self.attnOutFP16 = priv(N * 1024 * 2)
        self.mlpFP16 = priv(N * 4096 * 2)
    }

    private func ensureCoeffTables(inW: Int, inH: Int, outW: Int, outH: Int) {
        if cachedHKey != (inW, outW) {
            let tab = ImagePreprocess.precomputeCoeffs(inSize: inW, outSize: outW)
            let xmins = tab.xmins.map { Int32($0) }
            let cnts = tab.counts.map { Int32($0) }
            if hCoeffBuf == nil || hCoeffBuf!.length < tab.coeffs.count * 4 {
                hCoeffBuf = device.makeBuffer(length: max(tab.coeffs.count * 4, 256), options: .storageModeShared)!
            }
            if hXminBuf == nil || hXminBuf!.length < outW * 4 {
                hXminBuf = device.makeBuffer(length: max(outW * 4, 256), options: .storageModeShared)!
                hCntBuf = device.makeBuffer(length: max(outW * 4, 256), options: .storageModeShared)!
            }
            memcpy(hXminBuf!.contents(), xmins, outW * 4)
            memcpy(hCntBuf!.contents(), cnts, outW * 4)
            memcpy(hCoeffBuf!.contents(), tab.coeffs, tab.coeffs.count * 4)
            cachedHKey = (inW, outW)
            cachedHKsize = tab.ksize
        }
        if cachedVKey != (inH, outH) {
            let tab = ImagePreprocess.precomputeCoeffs(inSize: inH, outSize: outH)
            let xmins = tab.xmins.map { Int32($0) }
            let cnts = tab.counts.map { Int32($0) }
            if vCoeffBuf == nil || vCoeffBuf!.length < tab.coeffs.count * 4 {
                vCoeffBuf = device.makeBuffer(length: max(tab.coeffs.count * 4, 256), options: .storageModeShared)!
            }
            if vXminBuf == nil || vXminBuf!.length < outH * 4 {
                vXminBuf = device.makeBuffer(length: max(outH * 4, 256), options: .storageModeShared)!
                vCntBuf = device.makeBuffer(length: max(outH * 4, 256), options: .storageModeShared)!
            }
            memcpy(vXminBuf!.contents(), xmins, outH * 4)
            memcpy(vCntBuf!.contents(), cnts, outH * 4)
            memcpy(vCoeffBuf!.contents(), tab.coeffs, tab.coeffs.count * 4)
            cachedVKey = (inH, outH)
            cachedVKsize = tab.ksize
        }
    }

    /// Encode raw RGB `[inH, inW, 3]` UInt8 pixels into a GPU-resident `EncodedImageBuffer` `[numTokens, 2560]` FP16.
    public func encode(
        rgb: [UInt8],
        width inW: Int,
        height inH: Int,
        bucket: VisionBucket,
        debugDumpDir: URL? = nil
    ) throws -> EncodedImageBuffer {
        let N = bucket.numPatches
        let T = bucket.numTokens
        let tables = bucketTables[bucket.name]!
        let wBuf = store.buffer

        ensurePatchScratch(N)

        // Stage RGB bytes into lazily sized shared buffer
        if rgbBuf == nil || rgbBuf!.length < rgb.count {
            rgbBuf = device.makeBuffer(length: max(rgb.count, 256), options: .storageModeShared)!
        }
        _ = rgb.withUnsafeBytes { raw in
            memcpy(rgbBuf!.contents(), raw.baseAddress!, raw.count)
        }
        let horizNeed = inH * bucket.width * 3
        if horizBuf == nil || horizBuf!.length < horizNeed {
            horizBuf = device.makeBuffer(length: max(horizNeed, 256), options: .storageModePrivate)!
        }
        ensureCoeffTables(inW: inW, inH: inH, outW: bucket.width, outH: bucket.height)

        let patchesBuf = self.patchesBuf!
        let xFP32 = self.xFP32!
        let normedFP16 = self.normedFP16!
        let qHead = self.qHead!
        let kHead = self.kHead!
        let vHead = self.vHead!
        let attnOutFP16 = self.attnOutFP16!
        let mlpFP16 = self.mlpFP16!

        // Output buffer (shared so tests/callers can inspect if needed, zero-copy for backbone GPU scatter!)
        let outBuf = device.makeBuffer(length: T * 2560 * 2, options: .storageModeShared)!

        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        // 1. GPU bit-exact Pillow BICUBIC resize + merge-block patch pack -> patchesBuf [N, 1536] half
        var hp = BicubicPassParams(
            inSize: UInt32(inW), outSize: UInt32(bucket.width), otherDim: UInt32(inH),
            ksize: UInt32(cachedHKsize), patchW: UInt32(bucket.patchW), patchH: UInt32(bucket.patchH)
        )
        enc.setComputePipelineState(pso.bicubicHorizPillow)
        enc.setBuffer(rgbBuf!, offset: 0, index: 0)
        enc.setBuffer(hXminBuf!, offset: 0, index: 1)
        enc.setBuffer(hCntBuf!, offset: 0, index: 2)
        enc.setBuffer(hCoeffBuf!, offset: 0, index: 3)
        enc.setBuffer(horizBuf!, offset: 0, index: 4)
        enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: bucket.width, height: inH, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

        var vp = BicubicPassParams(
            inSize: UInt32(inH), outSize: UInt32(bucket.height), otherDim: UInt32(bucket.width),
            ksize: UInt32(cachedVKsize), patchW: UInt32(bucket.patchW), patchH: UInt32(bucket.patchH)
        )
        enc.setComputePipelineState(pso.bicubicVertPackPillow)
        enc.setBuffer(horizBuf!, offset: 0, index: 0)
        enc.setBuffer(vXminBuf!, offset: 0, index: 1)
        enc.setBuffer(vCntBuf!, offset: 0, index: 2)
        enc.setBuffer(vCoeffBuf!, offset: 0, index: 3)
        enc.setBuffer(patchesBuf, offset: 0, index: 4)
        enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: bucket.width, height: bucket.height, depth: 1),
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
        cb.commit()
        cb.waitUntilCompleted()
        let gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        return EncodedImageBuffer(buffer: outBuf, bucket: bucket, gpuMs: gpuMs)
    }
}
