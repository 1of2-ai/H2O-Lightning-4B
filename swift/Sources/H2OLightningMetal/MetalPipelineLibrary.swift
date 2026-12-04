import Foundation
import Metal

/// Precompiled Metal 4.0 + MPP compute pipeline table loaded from `H2OLightningShaders.metallib` (<10 ms).
public final class MetalPipelineLibrary: @unchecked Sendable {
    public enum PipelineError: Error, LocalizedError {
        case metallibNotFound
        case missingFunction(String)
        case compilationFailed(String, String)
        case unsupportedSIMDWidth(String, Int)

        public var errorDescription: String? {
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

    public let device: MTLDevice
    public let library: MTLLibrary

    // QuantMatMul.metal
    public let gemmFP16MPP: MTLComputePipelineState
    public let gemmFP16MPPM128: MTLComputePipelineState
    public let gemmFP16NarrowMPP: MTLComputePipelineState
    public let qmmInt8G32: MTLComputePipelineState
    public let qmmInt8G32M128: MTLComputePipelineState
    public let qmmInt8G32M32: MTLComputePipelineState
    public let qmmInt8G32M16: MTLComputePipelineState
    public let qmmUInt4G32: MTLComputePipelineState
    public let qmmUInt4G32M128: MTLComputePipelineState
    public let qmmUInt4G32M32: MTLComputePipelineState
    public let qmmUInt4G32M16: MTLComputePipelineState
    public let qmmSwiGLUInt8G32: MTLComputePipelineState
    public let qmmSwiGLUInt8G32M128: MTLComputePipelineState
    public let qmmSwiGLUInt8G32M32: MTLComputePipelineState
    public let qmmSwiGLUInt8G32M16: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32M128: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32M32: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32M16: MTLComputePipelineState
    public let qmmInt8G32NAX: MTLComputePipelineState
    public let qmmInt8G32NAXM128: MTLComputePipelineState
    public let qmmUInt4G32NAX: MTLComputePipelineState
    public let qmmUInt4G32NAXM128: MTLComputePipelineState
    public let qmmSwiGLUInt8G32NAX: MTLComputePipelineState
    public let qmmSwiGLUInt8G32NAXM128: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32NAX: MTLComputePipelineState
    public let qmmSwiGLUUInt4G32NAXM128: MTLComputePipelineState
    public let qmvInt8G32: MTLComputePipelineState
    public let qmvUInt4G32: MTLComputePipelineState
    public let qmvSwiGLUInt8G32: MTLComputePipelineState
    public let qmvSwiGLUUInt4G32: MTLComputePipelineState
    public let qmvFP16: MTLComputePipelineState

    // GatedDeltaNet.metal
    public let gdnConv1DSiLU: MTLComputePipelineState
    public let gdnUpdateConvState: MTLComputePipelineState
    public let gdnL2NormAndGates: MTLComputePipelineState
    public let gdnChunkWYPrepare: MTLComputePipelineState
    public let gdnChunkRecurrence: MTLComputePipelineState
    public let gdnChunkWYPrepareMPP: MTLComputePipelineState
    public let gdnChunkRecurrenceMPP: MTLComputePipelineState
    public let gdnStepDecode: MTLComputePipelineState
    public let gdnGatedRMSNorm: MTLComputePipelineState

    // FlashAttention.metal
    public let attnQKNormMRoPEScatter: MTLComputePipelineState
    public let flashAttn2Backbone: MTLComputePipelineState
    public let flashAttn2BackboneLowReg: MTLComputePipelineState
    public let flashAttnDecodeGQA: MTLComputePipelineState
    public let flashAttnDecodeSplitKPart: MTLComputePipelineState
    public let flashAttnDecodeSplitKReduce: MTLComputePipelineState
    public let vitQKVRopeSplit: MTLComputePipelineState
    public let flashAttn2VitMMA: MTLComputePipelineState

    // NormAndPreprocess.metal
    public let embedInt8Scatter: MTLComputePipelineState
    public let fusedAddRMSNorm: MTLComputePipelineState
    public let vitAddBilinearPosEmbed: MTLComputePipelineState
    public let vitLayerNormFP32ToFP16: MTLComputePipelineState
    public let bicubicHorizPillow: MTLComputePipelineState
    public let bicubicVertPackPillow: MTLComputePipelineState

    public init(device: MTLDevice) throws {
        guard device.supportsFamily(.metal4) else {
            throw MetalDeviceProfile.ProfileError.metal4Unsupported(device.name)
        }
        self.device = device
        guard let url = Bundle.module.url(forResource: "H2OLightningShaders", withExtension: "metallib") else {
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
public struct GemmParams: Sendable {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var epilogueMode: UInt32
    public init(M: UInt32, N: UInt32, K: UInt32, epilogueMode: UInt32) {
        self.M = M; self.N = N; self.K = K; self.epilogueMode = epilogueMode
    }
}

public struct QmmParams: Sendable {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var addResidual: UInt32
    public init(M: UInt32, N: UInt32, K: UInt32, addResidual: UInt32 = 0) {
        self.M = M; self.N = N; self.K = K; self.addResidual = addResidual
    }
}

public struct GdnParams: Sendable {
    public var S: UInt32
    public var useCache: UInt32
    public var numChunks: UInt32
    public var convStride: UInt32
    public init(S: UInt32, useCache: UInt32 = 0, convStride: UInt32 = 8192) {
        self.S = S
        self.useCache = useCache
        self.numChunks = (S + 63) / 64
        self.convStride = convStride
    }
}

public struct AttnParams: Sendable {
    public var S: UInt32
    public var kvLen: UInt32
    public var kvStride: UInt32
    public var cacheOffset: UInt32
    public var isBidirectional: UInt32
    public var lastTokenOnly: UInt32
    public var rmsEps: Float
    public var splitK: UInt32
    public init(S: UInt32, kvLen: UInt32, kvStride: UInt32, cacheOffset: UInt32 = 0, isBidirectional: UInt32 = 1, lastTokenOnly: UInt32 = 0, rmsEps: Float = 1e-6, splitK: UInt32 = 1) {
        self.S = S; self.kvLen = kvLen; self.kvStride = kvStride; self.cacheOffset = cacheOffset
        self.isBidirectional = isBidirectional; self.lastTokenOnly = lastTokenOnly; self.rmsEps = rmsEps
        self.splitK = splitK
    }
}

public struct VitAttnParams: Sendable {
    public var N: UInt32
    public var numHeads: UInt32
    public var headDim: UInt32
    public init(N: UInt32, numHeads: UInt32 = 16, headDim: UInt32 = 64) {
        self.N = N; self.numHeads = numHeads; self.headDim = headDim
    }
}

public struct EmbedParams: Sendable {
    public var S: UInt32
    public var H: UInt32
    public init(S: UInt32, H: UInt32 = 2560) {
        self.S = S; self.H = H
    }
}

public struct RmsNormParams: Sendable {
    public var S: UInt32
    public var H: UInt32
    public var addDelta: UInt32
    public var tapIndex: Int32
    public var lastTokenOnly: UInt32
    public var eps: Float
    public init(S: UInt32, H: UInt32 = 2560, addDelta: UInt32 = 0, tapIndex: Int32 = -1, lastTokenOnly: UInt32 = 0, eps: Float = 1e-6) {
        self.S = S; self.H = H; self.addDelta = addDelta
        self.tapIndex = tapIndex; self.lastTokenOnly = lastTokenOnly; self.eps = eps
    }
}

public struct VitPosParams: Sendable {
    public var N: UInt32
    public var dim: UInt32
    public init(N: UInt32, dim: UInt32 = 1024) {
        self.N = N; self.dim = dim
    }
}

public struct VitLNParams: Sendable {
    public var N: UInt32
    public var dim: UInt32
    public var eps: Float
    public init(N: UInt32, dim: UInt32 = 1024, eps: Float = 1e-6) {
        self.N = N; self.dim = dim; self.eps = eps
    }
}

public struct BicubicPassParams: Sendable {
    public var inSize: UInt32
    public var outSize: UInt32
    public var otherDim: UInt32
    public var ksize: UInt32
    public var patchW: UInt32
    public var patchH: UInt32
    public init(inSize: UInt32, outSize: UInt32, otherDim: UInt32, ksize: UInt32, patchW: UInt32, patchH: UInt32) {
        self.inSize = inSize; self.outSize = outSize; self.otherDim = otherDim
        self.ksize = ksize; self.patchW = patchW; self.patchH = patchH
    }
}
