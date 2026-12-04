import Foundation
import Metal

/// Precompiled Metal 4.0 + MPP compute pipeline table loaded from `H2OLightningShaders.metallib` (<10 ms).
internal final class MetalPipelineLibrary: @unchecked Sendable {
    internal enum PipelineError: Error, LocalizedError {
        case metallibNotFound
        case missingFunction(String)
        case compilationFailed(String, String)
        case unsupportedSIMDWidth(String, Int)

        internal var errorDescription: String? {
            switch self {
            case .metallibNotFound:
                return "H2OLightningShaders.metallib not found in H2OLightningMetal bundle"
            case .missingFunction(let n):
                return "Missing Metal kernel function '\(n)'"
            case .compilationFailed(let n, let msg):
                return "Failed to compile Metal pipeline '\(n)': \(msg)"
            case .unsupportedSIMDWidth(let n, let w):
                return "Metal pipeline '\(n)' reported threadExecutionWidth=\(w) (expected 32)"
            }
        }
    }

    internal let device: MTLDevice
    internal let library: MTLLibrary

    // QuantMatMul.metal
    internal let gemmFP16MPP: MTLComputePipelineState
    internal let gemmFP16MPPM128: MTLComputePipelineState
    internal let gemmFP16NarrowMPP: MTLComputePipelineState
    internal let qmmInt8G32: MTLComputePipelineState
    internal let qmmInt8G32M128: MTLComputePipelineState
    internal let qmmInt8G32M32: MTLComputePipelineState
    internal let qmmInt8G32M16: MTLComputePipelineState
    internal let qmmUInt4G32: MTLComputePipelineState
    internal let qmmUInt4G32M128: MTLComputePipelineState
    internal let qmmUInt4G32M32: MTLComputePipelineState
    internal let qmmUInt4G32M16: MTLComputePipelineState
    internal let qmmSwiGLUInt8G32: MTLComputePipelineState
    internal let qmmSwiGLUInt8G32M128: MTLComputePipelineState
    internal let qmmSwiGLUInt8G32M32: MTLComputePipelineState
    internal let qmmSwiGLUInt8G32M16: MTLComputePipelineState
    internal let qmmSwiGLUUInt4G32: MTLComputePipelineState
    internal let qmmSwiGLUUInt4G32M128: MTLComputePipelineState
    internal let qmmSwiGLUUInt4G32M32: MTLComputePipelineState
    internal let qmmSwiGLUUInt4G32M16: MTLComputePipelineState
    internal let qmmInt8G32NAX: MTLComputePipelineState
    internal let qmmInt8G32NAXM128: MTLComputePipelineState
    internal let qmmUInt4G32NAX: MTLComputePipelineState
    internal let qmmUInt4G32NAXM128: MTLComputePipelineState
    internal let qmmSwiGLUInt8G32NAX: MTLComputePipelineState
    internal let qmmSwiGLUInt8G32NAXM128: MTLComputePipelineState
    internal let qmmSwiGLUUInt4G32NAX: MTLComputePipelineState
    internal let qmmSwiGLUUInt4G32NAXM128: MTLComputePipelineState
    internal let qmvInt8G32: MTLComputePipelineState
    internal let qmvUInt4G32: MTLComputePipelineState
    internal let qmvSwiGLUInt8G32: MTLComputePipelineState
    internal let qmvSwiGLUUInt4G32: MTLComputePipelineState
    internal let qmvFP16: MTLComputePipelineState

    // GatedDeltaNet.metal
    internal let gdnConv1DSiLU: MTLComputePipelineState
    internal let gdnUpdateConvState: MTLComputePipelineState
    internal let gdnL2NormAndGates: MTLComputePipelineState
    internal let gdnChunkWYPrepare: MTLComputePipelineState
    internal let gdnChunkRecurrence: MTLComputePipelineState
    internal let gdnChunkWYPrepareMPP: MTLComputePipelineState
    internal let gdnChunkRecurrenceMPP: MTLComputePipelineState
    internal let gdnStepDecode: MTLComputePipelineState
    internal let gdnGatedRMSNorm: MTLComputePipelineState

    // FlashAttention.metal
    internal let attnQKNormMRoPEScatter: MTLComputePipelineState
    internal let flashAttn2Backbone: MTLComputePipelineState
    internal let flashAttn2BackboneLowReg: MTLComputePipelineState
    internal let flashAttnDecodeGQA: MTLComputePipelineState
    internal let flashAttnDecodeSplitKPart: MTLComputePipelineState
    internal let flashAttnDecodeSplitKReduce: MTLComputePipelineState
    internal let vitQKVRopeSplit: MTLComputePipelineState
    internal let flashAttn2VitMMA: MTLComputePipelineState

    // NormAndPreprocess.metal
    internal let embedInt8Scatter: MTLComputePipelineState
    internal let fusedAddRMSNorm: MTLComputePipelineState
    internal let vitAddBilinearPosEmbed: MTLComputePipelineState
    internal let vitLayerNormFP32ToFP16: MTLComputePipelineState
    internal let bicubicHorizPillow: MTLComputePipelineState
    internal let bicubicVertPackPillow: MTLComputePipelineState

    /// Safe `.metallib` lookup that never triggers SwiftPM's uncatchable `Bundle.module` `fatalError` on relocated binaries.
    internal static func locateMetallibURL(explicitURL: URL? = nil) -> URL? {
        let fm = FileManager.default
        if let explicit = explicitURL {
            return fm.fileExists(atPath: explicit.path) ? explicit : nil
        }

        let bundleNames = [
            "H2OLightning_H2OLightningMetal.bundle",
            "H2OLightningCoreAI_H2OLightningMetal.bundle",
        ]
        let selfBundle = Bundle(for: MetalPipelineLibrary.self)
        let searchRoots: [URL] = [
            Bundle.main.resourceURL,
            Bundle.main.bundleURL,
            selfBundle.resourceURL,
            selfBundle.bundleURL,
            Bundle.main.executableURL?.deletingLastPathComponent(),
            selfBundle.executableURL?.deletingLastPathComponent(),
        ].compactMap { $0 }

        // 1. Search SwiftPM resource bundles in standard app & relocated CLI locations
        for root in searchRoots {
            for bundleName in bundleNames {
                let bundleURL = root.appendingPathComponent(bundleName, isDirectory: true)
                if let bundle = Bundle(url: bundleURL),
                   let found = bundle.url(forResource: "H2OLightningShaders", withExtension: "metallib"),
                   fm.fileExists(atPath: found.path) {
                    return found
                }
                let nestedCandidates = [
                    bundleURL.appendingPathComponent("Contents/Resources/H2OLightningShaders.metallib"),
                    bundleURL.appendingPathComponent("H2OLightningShaders.metallib"),
                ]
                for candidate in nestedCandidates where fm.fileExists(atPath: candidate.path) {
                    return candidate
                }
            }
        }

        // 2. Direct metallib inside main or framework bundle resources
        for directRoot in [Bundle.main.resourceURL, selfBundle.resourceURL].compactMap({ $0 }) {
            let direct = directRoot.appendingPathComponent("H2OLightningShaders.metallib")
            if fm.fileExists(atPath: direct.path) {
                return direct
            }
        }

        // 3. Build-tree fallback relative to source file for `swift test` / local development
        let devFallback = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Resources/H2OLightningShaders.metallib")
        if fm.fileExists(atPath: devFallback.path) {
            return devFallback
        }

        return nil
    }

    internal init(device: MTLDevice, metallibURL: URL? = nil) throws {
        guard device.supportsFamily(.metal4) else {
            throw MetalDeviceProfile.ProfileError.metal4Unsupported(device.name)
        }
        self.device = device
        guard let url = Self.locateMetallibURL(explicitURL: metallibURL) else {
            throw PipelineError.metallibNotFound
        }
        let lib = try device.makeLibrary(URL: url)
        self.library = lib

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw PipelineError.missingFunction(name)
            }
            let pso: MTLComputePipelineState
            do {
                pso = try device.makeComputePipelineState(function: fn)
            } catch {
                throw PipelineError.compilationFailed(name, error.localizedDescription)
            }
            guard pso.threadExecutionWidth == 32 else {
                throw PipelineError.unsupportedSIMDWidth(name, pso.threadExecutionWidth)
            }
            return pso
        }

        self.gemmFP16MPP = try makePSO("gemm_fp16_mpp")
        self.gemmFP16MPPM128 = try makePSO("gemm_fp16_mpp_m128")
        self.gemmFP16NarrowMPP = try makePSO("gemm_fp16_narrow_mpp")
        self.qmmInt8G32 = try makePSO("qmm_int8_g32")
        self.qmmInt8G32M128 = try makePSO("qmm_int8_g32_m128")
        self.qmmInt8G32M32 = try makePSO("qmm_int8_g32_m32")
        self.qmmInt8G32M16 = try makePSO("qmm_int8_g32_m16")
        self.qmmUInt4G32 = try makePSO("qmm_uint4_g32")
        self.qmmUInt4G32M128 = try makePSO("qmm_uint4_g32_m128")
        self.qmmUInt4G32M32 = try makePSO("qmm_uint4_g32_m32")
        self.qmmUInt4G32M16 = try makePSO("qmm_uint4_g32_m16")
        self.qmmSwiGLUInt8G32 = try makePSO("qmm_swiglu_int8_g32")
        self.qmmSwiGLUInt8G32M128 = try makePSO("qmm_swiglu_int8_g32_m128")
        self.qmmSwiGLUInt8G32M32 = try makePSO("qmm_swiglu_int8_g32_m32")
        self.qmmSwiGLUInt8G32M16 = try makePSO("qmm_swiglu_int8_g32_m16")
        self.qmmSwiGLUUInt4G32 = try makePSO("qmm_swiglu_uint4_g32")
        self.qmmSwiGLUUInt4G32M128 = try makePSO("qmm_swiglu_uint4_g32_m128")
        self.qmmSwiGLUUInt4G32M32 = try makePSO("qmm_swiglu_uint4_g32_m32")
        self.qmmSwiGLUUInt4G32M16 = try makePSO("qmm_swiglu_uint4_g32_m16")
        self.qmmInt8G32NAX = try makePSO("qmm_int8_g32_nax")
        self.qmmInt8G32NAXM128 = try makePSO("qmm_int8_g32_nax_m128")
        self.qmmUInt4G32NAX = try makePSO("qmm_uint4_g32_nax")
        self.qmmUInt4G32NAXM128 = try makePSO("qmm_uint4_g32_nax_m128")
        self.qmmSwiGLUInt8G32NAX = try makePSO("qmm_swiglu_int8_g32_nax")
        self.qmmSwiGLUInt8G32NAXM128 = try makePSO("qmm_swiglu_int8_g32_nax_m128")
        self.qmmSwiGLUUInt4G32NAX = try makePSO("qmm_swiglu_uint4_g32_nax")
        self.qmmSwiGLUUInt4G32NAXM128 = try makePSO("qmm_swiglu_uint4_g32_nax_m128")
        self.qmvInt8G32 = try makePSO("qmv_int8_g32")
        self.qmvUInt4G32 = try makePSO("qmv_uint4_g32")
        self.qmvSwiGLUInt8G32 = try makePSO("qmv_swiglu_int8_g32")
        self.qmvSwiGLUUInt4G32 = try makePSO("qmv_swiglu_uint4_g32")
        self.qmvFP16 = try makePSO("qmv_fp16")

        self.gdnConv1DSiLU = try makePSO("gdn_conv1d_silu")
        self.gdnUpdateConvState = try makePSO("gdn_update_conv_state")
        self.gdnL2NormAndGates = try makePSO("gdn_l2norm_and_gates")
        self.gdnChunkWYPrepare = try makePSO("gdn_chunk_wy_prepare")
        self.gdnChunkRecurrence = try makePSO("gdn_chunk_recurrence")
        self.gdnChunkWYPrepareMPP = try makePSO("gdn_chunk_wy_prepare_mpp")
        self.gdnChunkRecurrenceMPP = try makePSO("gdn_chunk_recurrence_mpp")
        self.gdnStepDecode = try makePSO("gdn_step_decode")
        self.gdnGatedRMSNorm = try makePSO("gdn_gated_rmsnorm")

        self.attnQKNormMRoPEScatter = try makePSO("attn_qknorm_mrope_scatter")
        self.flashAttn2Backbone = try makePSO("flash_attn2_backbone")
        self.flashAttn2BackboneLowReg = try makePSO("flash_attn2_backbone_lowreg")
        self.flashAttnDecodeGQA = try makePSO("flash_attn_decode_gqa")
        self.flashAttnDecodeSplitKPart = try makePSO("flash_attn_decode_splitk_part")
        self.flashAttnDecodeSplitKReduce = try makePSO("flash_attn_decode_splitk_reduce")
        self.vitQKVRopeSplit = try makePSO("vit_qkv_rope_split")
        self.flashAttn2VitMMA = try makePSO("flash_attn2_vit_mma")

        self.embedInt8Scatter = try makePSO("embed_int8_scatter")
        self.fusedAddRMSNorm = try makePSO("fused_add_rmsnorm")
        self.vitAddBilinearPosEmbed = try makePSO("vit_add_bilinear_pos_embed")
        self.vitLayerNormFP32ToFP16 = try makePSO("vit_layernorm_fp32_to_fp16")
        self.bicubicHorizPillow = try makePSO("bicubic_horiz_pillow")
        self.bicubicVertPackPillow = try makePSO("bicubic_vert_pack_pillow")
    }
}

// Shared C-ABI shader parameter structs (byte-exact mirror of MSL structs)
internal struct GemmParams: Sendable {
    var M: UInt32
    var N: UInt32
    var K: UInt32
    var epilogueMode: UInt32
    init(M: UInt32, N: UInt32, K: UInt32, epilogueMode: UInt32) {
        self.M = M; self.N = N; self.K = K; self.epilogueMode = epilogueMode
    }
}

internal struct QmmParams: Sendable {
    var M: UInt32
    var N: UInt32
    var K: UInt32
    var addResidual: UInt32
    init(M: UInt32, N: UInt32, K: UInt32, addResidual: UInt32 = 0) {
        self.M = M; self.N = N; self.K = K; self.addResidual = addResidual
    }
}

internal struct GdnParams: Sendable {
    var S: UInt32
    var useCache: UInt32
    var numChunks: UInt32
    var convStride: UInt32
    init(S: UInt32, useCache: UInt32 = 0, convStride: UInt32 = 8192) {
        self.S = S
        self.useCache = useCache
        self.numChunks = (S + 63) / 64
        self.convStride = convStride
    }
}

internal struct AttnParams: Sendable {
    var S: UInt32
    var kvLen: UInt32
    var kvStride: UInt32
    var cacheOffset: UInt32
    var isBidirectional: UInt32
    var lastTokenOnly: UInt32
    var rmsEps: Float
    var splitK: UInt32
    init(S: UInt32, kvLen: UInt32, kvStride: UInt32, cacheOffset: UInt32 = 0, isBidirectional: UInt32 = 1, lastTokenOnly: UInt32 = 0, rmsEps: Float = 1e-6, splitK: UInt32 = 1) {
        self.S = S; self.kvLen = kvLen; self.kvStride = kvStride; self.cacheOffset = cacheOffset
        self.isBidirectional = isBidirectional; self.lastTokenOnly = lastTokenOnly; self.rmsEps = rmsEps
        self.splitK = splitK
    }
}

internal struct VitAttnParams: Sendable {
    var N: UInt32
    var numHeads: UInt32
    var headDim: UInt32
    init(N: UInt32, numHeads: UInt32 = 16, headDim: UInt32 = 64) {
        self.N = N; self.numHeads = numHeads; self.headDim = headDim
    }
}

internal struct EmbedParams: Sendable {
    var S: UInt32
    var H: UInt32
    init(S: UInt32, H: UInt32 = 2560) {
        self.S = S; self.H = H
    }
}

internal struct RmsNormParams: Sendable {
    var S: UInt32
    var H: UInt32
    var addDelta: UInt32
    var tapIndex: Int32
    var lastTokenOnly: UInt32
    var eps: Float
    init(S: UInt32, H: UInt32 = 2560, addDelta: UInt32 = 0, tapIndex: Int32 = -1, lastTokenOnly: UInt32 = 0, eps: Float = 1e-6) {
        self.S = S; self.H = H; self.addDelta = addDelta
        self.tapIndex = tapIndex; self.lastTokenOnly = lastTokenOnly; self.eps = eps
    }
}

internal struct VitPosParams: Sendable {
    var N: UInt32
    var dim: UInt32
    init(N: UInt32, dim: UInt32 = 1024) {
        self.N = N; self.dim = dim
    }
}

internal struct VitLNParams: Sendable {
    var N: UInt32
    var dim: UInt32
    var eps: Float
    init(N: UInt32, dim: UInt32 = 1024, eps: Float = 1e-6) {
        self.N = N; self.dim = dim; self.eps = eps
    }
}

internal struct BicubicPassParams: Sendable {
    var inSize: UInt32
    var outSize: UInt32
    var otherDim: UInt32
    var ksize: UInt32
    var patchW: UInt32
    var patchH: UInt32
    init(inSize: UInt32, outSize: UInt32, otherDim: UInt32, ksize: UInt32, patchW: UInt32, patchH: UInt32) {
        self.inSize = inSize; self.outSize = outSize; self.otherDim = otherDim
        self.ksize = ksize; self.patchW = patchW; self.patchH = patchH
    }
}
