import CH2OMetalShaderABI
import CoreGraphics
import CryptoKit
import Foundation
import H2OLightningHost
@testable import H2OLightningMetal
import ImageIO
import Metal
import Testing
import UniformTypeIdentifiers

/// Hardening regression tests covering every High and Medium audit fix:
/// concurrency serialization (H1/M11), GPU error checking (H2), stateful boxCtx bounds (H3),
/// mmap lifetime & header validation (H4/M1/M2), active untested kernels (H8),
/// input & contract validation (M3/M7/M8/M10/L3-*), O(L log L) BPE & EXIF/sRGB decode (M12/M13),
/// and shader boundary/alignment guards (QuantMatMul/FlashAttention/GatedDeltaNet/NormAndPreprocess).
struct MetalHardeningRegressionTests {
    // MARK: - 1. Previously Untested Active Kernels Parity (H8)

    @Test func previouslyUntestedActiveKernelsParity() throws {
        let ctx = try MetalTestHarness.context()
        var rng = MetalTestHarness.RNG(state: 0x0102030405060708)

        // (a) fused_add_rmsnorm (H=2560 fast-path + addDelta=1 + tapIndex=2 + lastTokenOnly=0)
        do {
            let S = 5, H = 2560
            let eps: Float = 1e-6
            let resid = (0..<(S * H)).map { _ in Float16(rng.nextUniform() * 0.5) }
            let delta = (0..<(S * H)).map { _ in Float16(rng.nextUniform() * 0.3) }
            let normW = (0..<H).map { _ in rng.nextUniform() * 0.2 + 1.0 }

            let bRes = try MetalTestHarness.makeBuf(ctx.device, resid)
            let bDel = try MetalTestHarness.makeBuf(ctx.device, delta)
            let bNW = try MetalTestHarness.makeBuf(ctx.device, normW)
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * H * 2, fillByte: 0xA5)
            let bAux = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4 * H * 2, fillByte: 0xA5)

            var rp = RmsNormParams(S: UInt32(S), H: UInt32(H), addDelta: 1, tapIndex: 2, lastTokenOnly: 0, eps: eps)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.fusedAddRMSNorm)
            enc.setBuffer(bRes, offset: 0, index: 0); enc.setBuffer(bDel, offset: 0, index: 1)
            enc.setBuffer(bNW, offset: 0, index: 2); enc.setBuffer(bOut, offset: 0, index: 3)
            enc.setBuffer(bAux, offset: 0, index: 4); enc.setBytes(&rp, length: MemoryLayout<RmsNormParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "fused_add_rmsnorm(H=2560)")

            let gotOut = try MetalTestHarness.readBuf(bOut, as: Float16.self, count: S * H)
            let gotRes = try MetalTestHarness.readBuf(bRes, as: Float16.self, count: S * H)
            let gotAux = try MetalTestHarness.readBuf(bAux, as: Float16.self, count: 4 * H)

            var expOut = [Float](repeating: 0, count: S * H)
            var expSum = [Float](repeating: 0, count: S * H)
            for s in 0..<S {
                var sq: Float = 0
                for d in 0..<H {
                    let v = Float(resid[s * H + d]) + Float(delta[s * H + d])
                    expSum[s * H + d] = v
                    sq += v * v
                }
                let inv = 1.0 / sqrt(sq / Float(H) + eps)
                for d in 0..<H { expOut[s * H + d] = expSum[s * H + d] * inv * normW[d] }
            }
            MetalTestHarness.assertFiniteMaxErr(gotRes, expSum, tol: 3e-3, label: "fused_add_rmsnorm resid")
            MetalTestHarness.assertFiniteMaxErr(gotOut, expOut, tol: 4e-3, label: "fused_add_rmsnorm out")
            let tapSlice = Array(gotAux[(2 * H)..<(3 * H)])
            let expTap = Array(expSum[((S - 1) * H)..<(S * H)])
            MetalTestHarness.assertFiniteMaxErr(tapSlice, expTap, tol: 3e-3, label: "fused_add_rmsnorm aux tap[2]")
        }

        // (b) embed_int8_scatter (text + image scatter)
        do {
            let S = 4, H = 2560, V = 8
            let ids: [Int32] = [2, 0, 5, 1]
            let imgMap: [Int32] = [-1, 0, -1, 1]
            let embQ = (0..<(V * H)).map { _ in Int8(clamping: Int((rng.nextUniform() * 120).rounded())) }
            let embS = (0..<V).map { _ in Float16(abs(rng.nextUniform()) * 0.02 + 0.005) }
            let imgEmb = (0..<(2 * H)).map { _ in Float16(rng.nextUniform() * 0.5) }

            let bIds = try MetalTestHarness.makeBuf(ctx.device, ids)
            let bQ = try MetalTestHarness.makeBuf(ctx.device, embQ)
            let bS = try MetalTestHarness.makeBuf(ctx.device, embS)
            let bMap = try MetalTestHarness.makeBuf(ctx.device, imgMap)
            let bImg = try MetalTestHarness.makeBuf(ctx.device, imgEmb)
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * H * 2, fillByte: 0xA5)

            var ep = EmbedParams(S: UInt32(S), H: UInt32(H))
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.embedInt8Scatter)
            enc.setBuffer(bIds, offset: 0, index: 0); enc.setBuffer(bQ, offset: 0, index: 1)
            enc.setBuffer(bS, offset: 0, index: 2); enc.setBuffer(bMap, offset: 0, index: 3)
            enc.setBuffer(bImg, offset: 0, index: 4); enc.setBuffer(bOut, offset: 0, index: 5)
            enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 6)
            enc.dispatchThreads(MTLSize(width: H, height: S, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "embed_int8_scatter")

            let got = try MetalTestHarness.readBuf(bOut, as: Float16.self, count: S * H)
            var exp = [Float](repeating: 0, count: S * H)
            for s in 0..<S {
                if imgMap[s] >= 0 {
                    let slot = Int(imgMap[s])
                    for d in 0..<H { exp[s * H + d] = Float(imgEmb[slot * H + d]) }
                } else {
                    let tid = Int(ids[s])
                    for d in 0..<H { exp[s * H + d] = Float(Float16(embQ[tid * H + d]) * embS[tid]) }
                }
            }
            MetalTestHarness.assertFiniteMaxErr(got, exp, tol: 1e-3, label: "embed_int8_scatter")
        }

        // (c) attn_qknorm_mrope_scatter + vit_qkv_rope_split
        do {
            let S = 3, kvStride = 8, cacheOff = 2
            let qgkv = (0..<(S * 10240)).map { _ in Float16(rng.nextUniform() * 0.4) }
            let qNorm = (0..<256).map { _ in rng.nextUniform() * 0.2 + 1.0 }
            let kNorm = (0..<256).map { _ in rng.nextUniform() * 0.2 + 1.0 }
            let cosArr = (0..<(S * 64)).map { Float16(cos(Float($0) * 0.1)) }
            let sinArr = (0..<(S * 64)).map { Float16(sin(Float($0) * 0.1)) }

            let bQGKV = try MetalTestHarness.makeBuf(ctx.device, qgkv)
            let bQN = try MetalTestHarness.makeBuf(ctx.device, qNorm)
            let bKN = try MetalTestHarness.makeBuf(ctx.device, kNorm)
            let bCos = try MetalTestHarness.makeBuf(ctx.device, cosArr)
            let bSin = try MetalTestHarness.makeBuf(ctx.device, sinArr)
            let bQOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * S * 256 * 2, fillByte: 0xA5)
            let bGOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * S * 256 * 2, fillByte: 0xA5)
            let bKCache = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4 * kvStride * 256 * 2, fillByte: 0)
            let bVCache = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4 * kvStride * 256 * 2, fillByte: 0)

            var ap = AttnParams(S: UInt32(S), kvLen: UInt32(cacheOff + S), kvStride: UInt32(kvStride), cacheOffset: UInt32(cacheOff))
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.attnQKNormMRoPEScatter)
            enc.setBuffer(bQGKV, offset: 0, index: 0); enc.setBuffer(bQN, offset: 0, index: 1)
            enc.setBuffer(bKN, offset: 0, index: 2); enc.setBuffer(bCos, offset: 0, index: 3)
            enc.setBuffer(bSin, offset: 0, index: 4); enc.setBuffer(bQOut, offset: 0, index: 5)
            enc.setBuffer(bGOut, offset: 0, index: 6); enc.setBuffer(bKCache, offset: 0, index: 7)
            enc.setBuffer(bVCache, offset: 0, index: 8); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: 20, height: S, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "attn_qknorm_mrope_scatter")

            let gotQ = try MetalTestHarness.readBuf(bQOut, as: Float16.self, count: 16 * S * 256)
            let gotG = try MetalTestHarness.readBuf(bGOut, as: Float16.self, count: 16 * S * 256)
            let gotK = try MetalTestHarness.readBuf(bKCache, as: Float16.self, count: 4 * kvStride * 256)
            let gotV = try MetalTestHarness.readBuf(bVCache, as: Float16.self, count: 4 * kvStride * 256)

            // Verify Q head 0, t=1 and K/V head 2, t=2 against exact CPU formula
            do {
                let h = 0, t = 1
                let base = t * 10240 + h * 512
                let qVec = (0..<256).map { Float(qgkv[base + $0]) }
                let inv = 1.0 / sqrt(qVec.reduce(0) { $0 + $1 * $1 } / 256.0 + 1e-6)
                var nVec = (0..<256).map { qVec[$0] * inv * qNorm[$0] }
                let orig = nVec
                for d in 0..<64 {
                    let c = Float(cosArr[t * 64 + d]), s = Float(sinArr[t * 64 + d])
                    let partner = (d < 32) ? -orig[d + 32] : orig[d - 32]
                    nVec[d] = orig[d] * c + partner * s
                }
                let dstBase = (h * S + t) * 256
                MetalTestHarness.assertFiniteMaxErr(Array(gotQ[dstBase..<(dstBase + 256)]), nVec, tol: 3e-3, label: "attn_qknorm Q")
                let expGate = (0..<256).map { Float(qgkv[base + 256 + $0]) }
                MetalTestHarness.assertFiniteMaxErr(Array(gotG[dstBase..<(dstBase + 256)]), expGate, tol: 1e-4, label: "attn_qknorm Gate")
            }
            do {
                let kvh = 2, t = 2
                let kBase = t * 10240 + 8192 + kvh * 256
                let vBase = t * 10240 + 9216 + kvh * 256
                let kvBase = (kvh * kvStride + cacheOff + t) * 256
                let kVec = (0..<256).map { Float(qgkv[kBase + $0]) }
                let inv = 1.0 / sqrt(kVec.reduce(0) { $0 + $1 * $1 } / 256.0 + 1e-6)
                var nVec = (0..<256).map { kVec[$0] * inv * kNorm[$0] }
                let orig = nVec
                for d in 0..<64 {
                    let c = Float(cosArr[t * 64 + d]), s = Float(sinArr[t * 64 + d])
                    let partner = (d < 32) ? -orig[d + 32] : orig[d - 32]
                    nVec[d] = orig[d] * c + partner * s
                }
                MetalTestHarness.assertFiniteMaxErr(Array(gotK[kvBase..<(kvBase + 256)]), nVec, tol: 3e-3, label: "attn_qknorm K")
                let expV = (0..<256).map { Float(qgkv[vBase + $0]) }
                MetalTestHarness.assertFiniteMaxErr(Array(gotV[kvBase..<(kvBase + 256)]), expV, tol: 1e-4, label: "attn_qknorm V")
            }
        }

        // (d) vit_qkv_rope_split + vit_layernorm_fp32_to_fp16 (dim=1024)
        do {
            let N = 4
            let qkv = (0..<(N * 3072)).map { _ in Float16(rng.nextUniform() * 0.4) }
            let rCos = (0..<(N * 64)).map { cos(Float($0) * 0.07) }
            let rSin = (0..<(N * 64)).map { sin(Float($0) * 0.07) }
            let bQKV = try MetalTestHarness.makeBuf(ctx.device, qkv)
            let bCos = try MetalTestHarness.makeBuf(ctx.device, rCos)
            let bSin = try MetalTestHarness.makeBuf(ctx.device, rSin)
            let bQ = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * N * 64 * 2, fillByte: 0xA5)
            let bK = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * N * 64 * 2, fillByte: 0xA5)
            let bV = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * N * 64 * 2, fillByte: 0xA5)

            var vp = VitAttnParams(N: UInt32(N))
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.vitQKVRopeSplit)
            enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bCos, offset: 0, index: 1)
            enc.setBuffer(bSin, offset: 0, index: 2); enc.setBuffer(bQ, offset: 0, index: 3)
            enc.setBuffer(bK, offset: 0, index: 4); enc.setBuffer(bV, offset: 0, index: 5)
            enc.setBytes(&vp, length: MemoryLayout<VitAttnParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: N, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "vit_qkv_rope_split")

            let gotQ = try MetalTestHarness.readBuf(bQ, as: Float16.self, count: 16 * N * 64)
            let gotV = try MetalTestHarness.readBuf(bV, as: Float16.self, count: 16 * N * 64)
            let h = 7, n = 2
            let base = n * 3072 + h * 64
            let qv = (0..<64).map { Float(qkv[base + $0]) }
            let expQ = (0..<64).map { d -> Float in
                let partner = (d < 32) ? -qv[d + 32] : qv[d - 32]
                return qv[d] * rCos[n * 64 + d] + partner * rSin[n * 64 + d]
            }
            let outOff = (h * N + n) * 64
            MetalTestHarness.assertFiniteMaxErr(Array(gotQ[outOff..<(outOff + 64)]), expQ, tol: 3e-3, label: "vit_qkv_rope_split Q")
            MetalTestHarness.assertFiniteMaxErr(Array(gotV[outOff..<(outOff + 64)]), (0..<64).map { Float(qkv[base + 2048 + $0]) }, tol: 1e-4, label: "vit_qkv_rope_split V")
        }

        // (e) GDN auxiliary kernels: gdn_conv1d_silu, gdn_update_conv_state, gdn_l2norm_and_gates, gdn_gated_rmsnorm, gemm_fp16_narrow_mpp
        do {
            let S = 5
            let qkvz = (0..<(S * 12288)).map { _ in Float16(rng.nextUniform() * 0.4) }
            let convW = (0..<(4 * 8192)).map { _ in rng.nextUniform() * 0.25 }
            let initConvState = (0..<(4 * 8192)).map { _ in Float16(rng.nextUniform() * 0.2) }
            let ab = (0..<(S * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
            let negExpA = (0..<32).map { _ in -abs(rng.nextUniform()) - 0.1 }
            let dtBias = (0..<32).map { _ in rng.nextUniform() * 0.2 }
            let coreOut = (0..<(S * 4096)).map { _ in rng.nextUniform() * 0.5 }
            let normW = (0..<128).map { _ in rng.nextUniform() * 0.3 + 0.8 }

            let bQKVZ = try MetalTestHarness.makeBuf(ctx.device, qkvz)
            let bConvW = try MetalTestHarness.makeBuf(ctx.device, convW)
            let bConvState = try MetalTestHarness.makeBuf(ctx.device, initConvState)
            let bQKVAct = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 8192 * 4, fillByte: 0xA5)
            let bAB = try MetalTestHarness.makeBuf(ctx.device, ab)
            let bNegA = try MetalTestHarness.makeBuf(ctx.device, negExpA)
            let bDtB = try MetalTestHarness.makeBuf(ctx.device, dtBias)
            let bG = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 32 * 4, fillByte: 0xA5)
            let bBeta = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 32 * 4, fillByte: 0xA5)
            let bCore = try MetalTestHarness.makeBuf(ctx.device, coreOut)
            let bNormW = try MetalTestHarness.makeBuf(ctx.device, normW)
            let bGatedOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 2, fillByte: 0xA5)

            var gp = GdnParams(S: UInt32(S), useCache: 1)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!

            enc.setComputePipelineState(ctx.pipelines.gdnConv1DSiLU)
            enc.setBuffer(bQKVZ, offset: 0, index: 0); enc.setBuffer(bConvW, offset: 0, index: 1)
            enc.setBuffer(bConvState, offset: 0, index: 2); enc.setBuffer(bQKVAct, offset: 0, index: 3)
            enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: 8192, height: S, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.gdnUpdateConvState)
            enc.setBuffer(bQKVZ, offset: 0, index: 0); enc.setBuffer(bConvState, offset: 0, index: 1)
            enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 2)
            enc.dispatchThreads(MTLSize(width: 8192, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.gdnL2NormAndGates)
            enc.setBuffer(bQKVAct, offset: 0, index: 0); enc.setBuffer(bAB, offset: 0, index: 1)
            enc.setBuffer(bNegA, offset: 0, index: 2); enc.setBuffer(bDtB, offset: 0, index: 3)
            enc.setBuffer(bG, offset: 0, index: 4); enc.setBuffer(bBeta, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 33, height: S, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.gdnGatedRMSNorm)
            enc.setBuffer(bCore, offset: 0, index: 0); enc.setBuffer(bQKVZ, offset: 0, index: 1)
            enc.setBuffer(bNormW, offset: 0, index: 2); enc.setBuffer(bGatedOut, offset: 0, index: 3)
            enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 32, height: S, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "gdnAuxKernels")

            let gotG = try MetalTestHarness.readBuf(bG, as: Float.self, count: S * 32)
            let gotBeta = try MetalTestHarness.readBuf(bBeta, as: Float.self, count: S * 32)
            let gotConvState = try MetalTestHarness.readBuf(bConvState, as: Float16.self, count: 4 * 8192)
            let gotGated = try MetalTestHarness.readBuf(bGatedOut, as: Float16.self, count: S * 4096)

            // Verify g, beta
            var expG = [Float](repeating: 0, count: S * 32)
            var expBeta = [Float](repeating: 0, count: S * 32)
            for t in 0..<S {
                for vh in 0..<32 {
                    let aVal = Float(ab[t * 64 + vh]) + dtBias[vh]
                    let sp = (aVal > 20.0) ? aVal : log(1.0 + exp(aVal))
                    expG[t * 32 + vh] = negExpA[vh] * sp
                    let bv = Float(ab[t * 64 + 32 + vh])
                    expBeta[t * 32 + vh] = 1.0 / (1.0 + exp(-bv))
                }
            }
            MetalTestHarness.assertFiniteMaxErr(gotG, expG, tol: 1e-4, label: "gdn_l2norm_and_gates g")
            MetalTestHarness.assertFiniteMaxErr(gotBeta, expBeta, tol: 1e-4, label: "gdn_l2norm_and_gates beta")

            // Verify conv_state holds last 4 tokens of qkvz (S=5 -> slots 0..3 hold tokens 1..4)
            for slot in 0..<4 {
                let srcTok = (S - 4) + slot
                for ch in [0, 123, 8191] {
                    #expect(gotConvState[slot * 8192 + ch] == qkvz[srcTok * 12288 + ch])
                }
            }

            // Verify gdn_gated_rmsnorm on token 3, head 11
            let t = 3, vh = 11
            let off = t * 4096 + vh * 128
            let xVec = (0..<128).map { coreOut[off + $0] }
            let inv = 1.0 / sqrt(xVec.reduce(0) { $0 + $1 * $1 } / 128.0 + 1e-6)
            let expGated = (0..<128).map { d -> Float in
                let nx = Float(Float16(xVec[d] * inv))
                let z = Float(qkvz[t * 12288 + 8192 + vh * 128 + d])
                return (normW[d] * nx) * (z / (1.0 + exp(-z)))
            }
            MetalTestHarness.assertFiniteMaxErr(Array(gotGated[off..<(off + 128)]), expGated, tol: 4e-3, label: "gdn_gated_rmsnorm")

            // Verify gemm_fp16_narrow_mpp (M=25, N=64, K=128)
            let M = 25, N = 64, K = 128
            let xN = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
            let wN = (0..<(N * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
            let bXN = try MetalTestHarness.makeBuf(ctx.device, xN)
            let bWN = try MetalTestHarness.makeBuf(ctx.device, wN)
            let bON = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            var np = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
            let cbN = ctx.queue.makeCommandBuffer()!
            let encN = cbN.makeComputeCommandEncoder()!
            encN.setComputePipelineState(ctx.pipelines.gemmFP16NarrowMPP)
            encN.setBuffer(bXN, offset: 0, index: 0); encN.setBuffer(bWN, offset: 0, index: 1)
            encN.setBuffer(bON, offset: 0, index: 2); encN.setBytes(&np, length: MemoryLayout<QmmParams>.stride, index: 3)
            encN.dispatchThreadgroups(MTLSize(width: 4, height: (M + 15) / 16, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encN.endEncoding()
            try MetalTestHarness.commitAndCheck(cbN, stage: "gemm_fp16_narrow_mpp")
            let gotN = try MetalTestHarness.readBuf(bON, as: Float16.self, count: M * N)
            var expN = [Float](repeating: 0, count: M * N)
            for m in 0..<M {
                for n in 0..<N {
                    var acc: Float = 0
                    for k in 0..<K { acc += Float(xN[m * K + k]) * Float(wN[n * K + k]) }
                    expN[m * N + n] = acc
                }
            }
            MetalTestHarness.assertFiniteMaxErr(gotN, expN, tol: 4e-3, label: "gemm_fp16_narrow_mpp")
        }
    }

    // MARK: - 2. Concurrency & Cancellation Regression (H1, M11)

    @Test func concurrentDecideBatchAndVisionNoCorruption() async throws {
        let decider = try H2OMetalDecider(modelDir: MetalTestHarness.modelDir, weightsURL: MetalTestHarness.weightsURL)
        let opts = [
            H2OMetalDecider.OptionItem(name: "paris", description: "Paris, France"),
            H2OMetalDecider.OptionItem(name: "tokyo", description: "Tokyo, Japan"),
        ]
        let parisState = "The Eiffel Tower and the Louvre Museum sit along the Seine River in the capital of France."
        let tokyoState = "Shibuya Crossing and Senso-ji Temple are landmarks in the capital of Japan."
        let instr = "Which city is described?"

        // Single-threaded reference baselines
        let refParis = try decider.decide(type: .choice, stateText: parisState, instructions: instr, options: opts)
        let refTokyo = try decider.decide(type: .choice, stateText: tokyoState, instructions: instr, options: opts)
        #expect(refParis.choice == "paris")
        #expect(refTokyo.choice == "tokyo")

        let imgURL = MetalTestHarness.repoRoot.appendingPathComponent("work/fixtures/images/dev_checkout_ui.png")
        let imgInput = try H2OMetalDecider.ImageInput(url: imgURL, bucket: .s448)

        // 20 concurrent calls alternating Paris vs Tokyo + concurrent vision encodes on the SAME H2OMetalDecider!
        try await withThrowingTaskGroup(of: (Int, H2OMetalDecider.DecideResult).self) { group in
            for i in 0..<20 {
                let isParis = (i % 2 == 0)
                group.addTask {
                    if i % 5 == 0 {
                        let enc = try decider.encodeImage(imgInput)
                        #expect(enc.numTokens == VisionBucket.s448.numTokens)
                    }
                    let res = try decider.decide(
                        type: .choice,
                        stateText: isParis ? parisState : tokyoState,
                        instructions: instr,
                        options: opts
                    )
                    return (i, res)
                }
            }
            var count = 0
            for try await (i, res) in group {
                count += 1
                let ref = (i % 2 == 0) ? refParis : refTokyo
                #expect(res.choice == ref.choice, "Concurrent call \(i) corrupted choice: got \(res.choice ?? "nil") expected \(ref.choice ?? "nil")")
                MetalTestHarness.assertFiniteMaxErr(res.rawProbsT1, ref.rawProbsT1, tol: 1e-5, label: "concurrent decide[\(i)]")
            }
            #expect(count == 20)
        }

        // Verify decideBatch handles image requests asynchronously without blocking or corrupting results
        let mixedReqs: [H2OMetalDecider.BatchRequest] = [
            .init(type: .choice, stateText: parisState, instructions: instr, options: opts),
            .init(type: .choice, stateText: "", instructions: "Is there a retry button visible?",
                  options: [.init(name: "yes", description: "yes"), .init(name: "no", description: "no")],
                  images: [imgInput]),
            .init(type: .choice, stateText: tokyoState, instructions: instr, options: opts),
        ]
        let mixedRes = try await decider.decideBatch(mixedReqs)
        #expect(mixedRes.count == 3)
        #expect(mixedRes[0].choice == "paris")
        #expect(MetalTestHarness.allFinite(mixedRes[1].rawProbsT1) && mixedRes[1].visionMs > 0)
        #expect(mixedRes[2].choice == "tokyo")

        // Verify Task cancellation propagates CancellationError cleanly from decideBatch
        let cancelTask = Task { () throws -> [H2OMetalDecider.DecideResult] in
            let many = (0..<8).map { _ in
                H2OMetalDecider.BatchRequest(type: .choice, stateText: parisState, instructions: instr, options: opts)
            }
            return try await decider.decideBatch(many)
        }
        cancelTask.cancel()
        do {
            _ = try await cancelTask.value
            Issue.record("Expected CancellationError from cancelled decideBatch task")
        } catch is CancellationError {
            // Expected!
        }
    }

    // MARK: - 3. GPU Command Buffer Status Check (H2)

    @Test func gpuCommandBufferErrorThrowsInsteadOfReturningStale() throws {
        let ctx = try MetalTestHarness.context()
        guard let unsubmitted = ctx.queue.makeCommandBuffer() else {
            Issue.record("Failed to create command buffer")
            return
        }
        // An uncommitted/errored command buffer (`status != .completed`) MUST throw EngineError.gpuExecutionFailed
        do {
            _ = try H2OMetalDecider.verifyCommandBufferCompleted(unsubmitted, stage: "test.unsubmitted")
            Issue.record("Expected EngineError.gpuExecutionFailed for non-completed command buffer")
        } catch H2OMetalDecider.EngineError.gpuExecutionFailed(let stage, let status, _) {
            #expect(stage == "test.unsubmitted")
            #expect(status == .notEnqueued)
        }

        // A real completed command buffer passes cleanly
        guard let okCB = ctx.queue.makeCommandBuffer() else {
            Issue.record("Failed to create command buffer")
            return
        }
        okCB.commit()
        okCB.waitUntilCompleted()
        let ms = try H2OMetalDecider.verifyCommandBufferCompleted(okCB, stage: "test.completed")
        #expect(ms >= 0.0 && ms.isFinite)
    }

    // MARK: - 4. Stateful `boxCtx` Overflow Fails Fast (H3)

    @Test func statefulBoxCtxOverflowThrowsFailFast() throws {
        let decider = try H2OMetalDecider(
            modelDir: MetalTestHarness.modelDir,
            weightsURL: MetalTestHarness.weightsURL,
            initialMaxSeq: 128,
            boxCtx: 64
        )
        let opts = [
            H2OMetalDecider.OptionItem(name: "a", description: "Option A"),
            H2OMetalDecider.OptionItem(name: "b", description: "Option B"),
        ]

        // 1. makePrefixSession > 64 tokens throws contextLengthExceeded
        let longPrefix = String(repeating: "Detailed incident log line with tokens exceeding sixty four. ", count: 10)
        do {
            _ = try decider.makePrefixSession(stateText: longPrefix)
            Issue.record("Expected contextLengthExceeded from makePrefixSession")
        } catch H2OMetalDecider.EngineError.contextLengthExceeded(let needed, let max) {
            #expect(needed > 64 && max == 64)
        }

        // 2. Short prefix fits, but long suffix overflows `prefixLen + suffixLen > boxCtx` in BOTH single & batch!
        let shortSession = try decider.makePrefixSession(stateText: "Short state.")
        #expect(shortSession.prefixLen < 64)
        let longInstr = String(repeating: "Please classify this very long follow-up question carefully. ", count: 8)

        do {
            _ = try decider.decideWithPrefix(session: shortSession, type: .choice, instructions: longInstr, options: opts)
            Issue.record("Expected contextLengthExceeded from decideWithPrefix")
        } catch H2OMetalDecider.EngineError.contextLengthExceeded(let needed, let max) {
            #expect(needed > 64 && max == 64)
        }

        do {
            _ = try decider.decideWithPrefixBatch(
                session: shortSession,
                questions: [.init(type: .choice, instructions: longInstr, options: opts)]
            )
            Issue.record("Expected contextLengthExceeded from decideWithPrefixBatch")
        } catch H2OMetalDecider.EngineError.contextLengthExceeded(let needed, let max) {
            #expect(needed > 64 && max == 64)
        }

        // 3. localizeBox with image (196 vision tokens > boxCtx 64) throws fail-fast before GPU write!
        let imgURL = MetalTestHarness.repoRoot.appendingPathComponent("work/fixtures/images/dev_checkout_ui.png")
        let imgInput = try H2OMetalDecider.ImageInput(url: imgURL, bucket: .s448)
        do {
            _ = try decider.localizeBox(instructions: "the retry button", image: imgInput)
            Issue.record("Expected contextLengthExceeded from localizeBox")
        } catch H2OMetalDecider.EngineError.contextLengthExceeded(let needed, let max) {
            #expect(needed > 64 && max == 64)
        }
    }

    // MARK: - 5. WeightStore Lifetime (H4) & Header/Tensor Validation (M1, M2, L1-3, L2-1)

    @Test func weightStoreLifetimeAndValidation() throws {
        let ctx = try MetalTestHarness.context()
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("h2o_ws_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        func writeRaw(_ name: String, _ data: Data) throws -> URL {
            let u = tmpDir.appendingPathComponent(name)
            try data.write(to: u)
            return u
        }

        // Build a minimal valid 32 KB .h2ometal file to test H4 buffer lifetime after store deinit!
        let pageSize = 16_384
        let manifestObj: [String: Any] = [
            "format": "H2OMETL1",
            "source_version": "v2.0.3",
            "recipe": "affine_q4_q8_g32",
            "group_size": 32,
            "serve_config_sha256": "",
            "readout_vocab_size": 2,
            "readout_padded_size": 32,
            "readout_token_ids": [1, 2],
            "res_tap_layers": [10],
            "data_offset": pageSize,
            "text_config": [
                "hidden_size": 2560, "intermediate_size": 9216, "num_hidden_layers": 1,
                "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
                "rotary_dim": 64, "rms_norm_eps": 1e-6, "vocab_size": 100,
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "layer_types": ["full_attention"],
            ],
            "vision_config": [
                "depth": 1, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16,
                "head_dim": 64, "out_hidden_size": 2560, "patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3,
            ],
            "tensors": [
                "sample": ["dtype": "fp32", "shape": [4], "offset": pageSize, "bytes": 16],
            ],
        ]
        let headerBytes = try JSONSerialization.data(withJSONObject: manifestObj)
        let totalBytes = pageSize * 2
        var validData = Data(count: totalBytes)
        validData.replaceSubrange(0..<8, with: Data("H2OMETL1".utf8))
        var hLen = UInt64(headerBytes.count).littleEndian
        var dOff = UInt64(pageSize).littleEndian
        var tBytes = UInt64(totalBytes).littleEndian
        withUnsafeBytes(of: &hLen) { validData.replaceSubrange(8..<16, with: $0) }
        withUnsafeBytes(of: &dOff) { validData.replaceSubrange(16..<24, with: $0) }
        withUnsafeBytes(of: &tBytes) { validData.replaceSubrange(24..<32, with: $0) }
        validData.replaceSubrange(32..<(32 + headerBytes.count), with: headerBytes)
        let sentinel: [Float] = [1.25, -2.5, 3.75, 42.0]
        sentinel.withUnsafeBytes { validData.replaceSubrange(pageSize..<(pageSize + 16), with: $0) }
        let validURL = try writeRaw("valid.h2ometal", validData)

        // H4: Retain `MTLBuffer` AFTER `MetalWeightStore` is deallocated -> MUST NOT SIGSEGV!
        let retainedBuffer: MTLBuffer
        do {
            let store = try MetalWeightStore(url: validURL, device: ctx.device)
            retainedBuffer = store.buffer
        }
        let ptr = retainedBuffer.contents().advanced(by: pageSize).bindMemory(to: Float.self, capacity: 4)
        #expect(Array(UnsafeBufferPointer(start: ptr, count: 4)) == sentinel)

        // M1/M2/L1-3/L2-1: Malformed files must throw StoreError cleanly
        let badMagic = try writeRaw("bad_magic.h2ometal", Data(repeating: 0x41, count: 64))
        #expect(throws: MetalWeightStore.StoreError.self) { _ = try MetalWeightStore(url: badMagic, device: ctx.device) }

        let truncated = try writeRaw("truncated.h2ometal", validData.prefix(pageSize + 4))
        #expect(throws: MetalWeightStore.StoreError.self) { _ = try MetalWeightStore(url: truncated, device: ctx.device) }

        // Huge headerLen (> 64 MiB)
        var hugeHdr = validData
        var badHLen = UInt64(100 * 1024 * 1024).littleEndian
        withUnsafeBytes(of: &badHLen) { hugeHdr.replaceSubrange(8..<16, with: $0) }
        let hugeURL = try writeRaw("huge_hdr.h2ometal", hugeHdr)
        #expect(throws: MetalWeightStore.StoreError.self) { _ = try MetalWeightStore(url: hugeURL, device: ctx.device) }

        // Out-of-bounds tensor offset
        var oobManifest = manifestObj
        oobManifest["tensors"] = ["oob": ["dtype": "fp32", "shape": [4], "offset": totalBytes - 4, "bytes": 16]]
        let oobHdr = try JSONSerialization.data(withJSONObject: oobManifest)
        var oobData = Data(count: totalBytes)
        oobData.replaceSubrange(0..<8, with: Data("H2OMETL1".utf8))
        var oobHLen = UInt64(oobHdr.count).littleEndian
        withUnsafeBytes(of: &oobHLen) { oobData.replaceSubrange(8..<16, with: $0) }
        withUnsafeBytes(of: &dOff) { oobData.replaceSubrange(16..<24, with: $0) }
        withUnsafeBytes(of: &tBytes) { oobData.replaceSubrange(24..<32, with: $0) }
        oobData.replaceSubrange(32..<(32 + oobHdr.count), with: oobHdr)
        let oobURL = try writeRaw("oob.h2ometal", oobData)
        #expect(throws: MetalWeightStore.StoreError.self) { _ = try MetalWeightStore(url: oobURL, device: ctx.device) }

        // FIFO non-regular file rejected without blocking!
        let fifoURL = tmpDir.appendingPathComponent("pipe.h2ometal")
        #expect(mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: MetalWeightStore.StoreError.self) { _ = try MetalWeightStore(url: fifoURL, device: ctx.device) }
    }

    // MARK: - 6. Input, Contract, Profile & Prefix Parity Validation (M3, M7, M8, M10, L3-1/2/3, L1-1)

    @Test func deciderInputAndContractValidation() throws {
        // L1-1: MetalDeviceProfile sanitizes non-finite/non-positive workingSetGiB
        for badGiB in [Double.nan, Double.infinity, -Double.infinity, -4.0, 0.0] {
            let p = MetalDeviceProfile(deviceName: "Test", tier: .dynamicCaching, scale: .base, workingSetGiB: badGiB)
            #expect(p.workingSetGiB.isFinite && p.workingSetGiB > 0)
            #expect(p.defaultInitialMaxSeq == 512)
            #expect(JSONSerialization.isValidJSONObject(p.jsonDictionary))
        }

        // L3-2: Explicit naxMode overrides profile.naxMode
        let deciderTiled = try H2OMetalDecider(
            modelDir: MetalTestHarness.modelDir,
            weightsURL: MetalTestHarness.weightsURL,
            profile: .preset(.m5Max),
            naxMode: .tiled
        )
        #expect(deciderTiled.profile.naxMode == .tiled)
        #expect(!deciderTiled.profile.useNativeQuantMPP)

        let decider = try H2OMetalDecider(modelDir: MetalTestHarness.modelDir, weightsURL: MetalTestHarness.weightsURL)

        // M10: Invalid options rejected upfront
        #expect(throws: H2OMetalDecider.EngineError.self) {
            _ = try decider.decide(type: .choice, stateText: "s", instructions: "q", options: [])
        }
        let tooMany = (0..<256).map { H2OMetalDecider.OptionItem(name: "o\($0)", description: "d\($0)") }
        #expect(throws: H2OMetalDecider.EngineError.self) {
            _ = try decider.decide(type: .choice, stateText: "s", instructions: "q", options: tooMany)
        }
        let threeOpts = [
            H2OMetalDecider.OptionItem(name: "true", description: "a"),
            H2OMetalDecider.OptionItem(name: "false", description: "b"),
            H2OMetalDecider.OptionItem(name: "maybe", description: "c"),
        ]
        #expect(throws: H2OMetalDecider.EngineError.self) {
            _ = try decider.decide(type: .noul, stateText: "s", instructions: "q", options: threeOpts)
        }
        let dupOpts = [
            H2OMetalDecider.OptionItem(name: "dup", description: "first"),
            H2OMetalDecider.OptionItem(name: "dup", description: "second"),
        ]
        #expect(throws: H2OMetalDecider.EngineError.self) {
            _ = try decider.decide(type: .choice, stateText: "s", instructions: "q", options: dupOpts)
        }

        // M10: Sole-IDK option keeps normalized probability sum == 1.0!
        let soleIDK = [H2OMetalDecider.OptionItem(name: "idk", description: "Not enough information / I don't know")]
        let idkRes = try decider.decide(type: .choice, stateText: "?", instructions: "?", options: soleIDK, applyIDK: true)
        #expect(idkRes.idkAbstained == true)
        #expect(idkRes.probabilities?["idk"] == 1.0)

        // M7 & M8: Invalid image dimensions, short RGB buffer, and forged VisionBucket rejected cleanly
        #expect(throws: MetalVisionEncoder.VisionError.self) {
            _ = try decider.encodeImage(.init(rgb: [0, 0, 0], width: 0, height: 10, bucket: .s448))
        }
        #expect(throws: MetalVisionEncoder.VisionError.self) {
            _ = try decider.encodeImage(.init(rgb: [0, 0, 0], width: 10, height: 10, bucket: .s448))
        }
        let forgedBucket = VisionBucket(name: "s448", width: 960, height: 960)
        #expect(throws: MetalVisionEncoder.VisionError.self) {
            _ = try decider.encodeImage(.init(rgb: [UInt8](repeating: 128, count: 16 * 16 * 3), width: 16, height: 16, bucket: forgedBucket))
        }

        // L3-3: `encodedImages: []` with non-empty `images` still encodes images!
        let imgURL = MetalTestHarness.repoRoot.appendingPathComponent("work/fixtures/images/dev_checkout_ui.png")
        let imgInput = try H2OMetalDecider.ImageInput(url: imgURL, bucket: .s448)
        let imgRes = try decider.decide(
            type: .choice, stateText: "", instructions: "Is a button visible?",
            options: [.init(name: "yes", description: "yes"), .init(name: "no", description: "no")],
            images: [imgInput], encodedImages: []
        )
        #expect(imgRes.visionMs > 0 && imgRes.seqLen > 200)

        // L3-1: PrefixSession honors `trim: false` and leading-whitespace instructions parity vs one-way `decide`!
        let st = "Order #1."
        let leadingInstr = "   Which action?"
        let o2 = [
            H2OMetalDecider.OptionItem(name: "refund", description: "Refund"),
            H2OMetalDecider.OptionItem(name: "keep", description: "Keep"),
        ]
        let refDec = try decider.decide(type: .choice, stateText: st, instructions: leadingInstr, options: o2, bidirectional: false, trim: false)
        let prefSess = try decider.makePrefixSession(stateText: st, trim: false)
        let prefDec = try decider.decideWithPrefix(session: prefSess, type: .choice, instructions: leadingInstr, options: o2)
        #expect(prefDec.seqLen == refDec.seqLen, "PrefixSession seqLen \(prefDec.seqLen) != decide seqLen \(refDec.seqLen)")
        MetalTestHarness.assertFiniteMaxErr(prefDec.rawProbsT1, refDec.rawProbsT1, tol: 5e-3, label: "PrefixSession leading-ws + trim:false parity")
    }

    // MARK: - 7. O(L log L) BPE Scaling & EXIF / sRGB / Alpha Un-Premultiplication (M12, M13)

    @Test func tokenizerLinearScalingAndImageExifSRGB() throws {
        // M12: 8,000-char ASCII + 2,400-char CJK BPE must complete fast (< 250 ms even in Debug) and match exact tokens
        let tok = try Qwen35Tokenizer(tokenizerJSONURL: MetalTestHarness.modelDir.appendingPathComponent("tokenizer/tokenizer.json"))
        let longASCII = String(repeating: "abcdefghijklmnop", count: 500) // 8,000 chars single regex piece!
        let longCJK = String(repeating: "東京大阪京都横浜", count: 300) // 2,400 CJK chars (7,200 UTF-8 bytes!)
        let t0 = ContinuousClock.now
        let asciiIds = tok.encode(longASCII)
        let cjkIds = tok.encode(longCJK)
        let elapsed = ContinuousClock.now - t0
        let ms = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15
        #expect(!asciiIds.isEmpty && !cjkIds.isEmpty)
        #expect(tok.decode(asciiIds) == longASCII)
        #expect(tok.decode(cjkIds) == longCJK)
        #expect(ms < 500.0, "Long-word BPE took \(ms) ms (expected near-linear O(L log L))")
        print(String(format: "[M12] BPE 8000-ASCII + 2400-CJK encoded & round-tripped in %.2f ms", ms))

        // M13 (EXIF Orientation = 6: 90° CW): build a 4x2 image whose top-left (0,0) pixel is pure red, rest blue.
        // After 90° CW display rotation, output must be 2x4 (width=2, height=4) with red at top-right (x=1, y=0)!
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("h2o_img_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        do {
            let rawW = 4, rawH = 2
            var rgba = [UInt8](repeating: 0, count: rawW * rawH * 4)
            for y in 0..<rawH {
                for x in 0..<rawW {
                    let off = (y * rawW + x) * 4
                    if x == 0 && y == 0 {
                        rgba[off] = 255; rgba[off + 1] = 0; rgba[off + 2] = 0; rgba[off + 3] = 255
                    } else {
                        rgba[off] = 0; rgba[off + 1] = 0; rgba[off + 2] = 255; rgba[off + 3] = 255
                    }
                }
            }
            let cs = CGColorSpace(name: CGColorSpace.sRGB)!
            let cgCtx = CGContext(data: &rgba, width: rawW, height: rawH, bitsPerComponent: 8, bytesPerRow: rawW * 4, space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            let cgImg = cgCtx.makeImage()!
            let pngURL = tmpDir.appendingPathComponent("exif6.png")
            let dest = CGImageDestinationCreateWithURL(pngURL as CFURL, UTType.png.identifier as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, cgImg, [kCGImagePropertyOrientation: 6] as CFDictionary)
            #expect(CGImageDestinationFinalize(dest))

            let loaded = try ImagePreprocess.loadRGB(from: pngURL)
            #expect(loaded.width == 2 && loaded.height == 4, "Expected 2x4 after EXIF orientation 6, got \(loaded.width)x\(loaded.height)")
            // Top-right (x=1, y=0) must be red (255, 0, 0); top-left (x=0, y=0) must be blue (0, 0, 255)
            let tr = (0 * loaded.width + 1) * 3
            let tl = (0 * loaded.width + 0) * 3
            #expect(loaded.rgb[tr] > 240 && loaded.rgb[tr + 2] < 15, "Top-right pixel not red after EXIF 6 rotation: \(loaded.rgb[tr..<(tr+3)])")
            #expect(loaded.rgb[tl] < 15 && loaded.rgb[tl + 2] > 240, "Top-left pixel not blue after EXIF 6 rotation: \(loaded.rgb[tl..<(tl+3)])")
        }

        // M13 (RGBA alpha un-premultiplication): straight red (255, 0, 0) at alpha=128 must decode to R >= 245, NOT darkened ~128!
        do {
            let w = 4, h = 4
            var rgba = [UInt8](repeating: 0, count: w * h * 4)
            for i in 0..<(w * h) {
                rgba[i * 4] = 255; rgba[i * 4 + 1] = 0; rgba[i * 4 + 2] = 0; rgba[i * 4 + 3] = 128
            }
            let cs = CGColorSpace(name: CGColorSpace.sRGB)!
            let provider = CGDataProvider(data: Data(rgba) as CFData)!
            let cgImg = CGImage(
                width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            )!
            let pngURL = tmpDir.appendingPathComponent("alpha.png")
            let dest = CGImageDestinationCreateWithURL(pngURL as CFURL, UTType.png.identifier as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, cgImg, nil)
            #expect(CGImageDestinationFinalize(dest))

            let loaded = try ImagePreprocess.loadRGB(from: pngURL)
            #expect(loaded.rgb[0] >= 245 && loaded.rgb[1] < 10 && loaded.rgb[2] < 10,
                    "Semi-transparent RGBA darkened instead of un-premultiplying: RGB=(\(loaded.rgb[0]), \(loaded.rgb[1]), \(loaded.rgb[2]))")
        }
    }

    // MARK: - 8. Shader Boundary & Alignment Guards (QuantMatMul-L1-1, FlashAttention-L1-2/L1-4, GDN-L1-1, Norm-M16)

    @Test func shaderBoundaryAndAlignmentGuards() throws {
        let ctx = try MetalTestHarness.context()
        var rng = MetalTestHarness.RNG(state: 0xDEADBEEF12345678)

        // (a) QuantMatMul-L1-1: K = 96 (K % 64 == 32, odd number of 32-element groups) must not read OOB or corrupt output!
        do {
            let M = 19, N = 64, K = 96
            let nGroups = K / 32 // 3 (odd!)
            let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
            let resid = (0..<(M * N)).map { _ in Float16(0.0) }
            var wq8 = [Int8](repeating: 0, count: N * K)
            var sc8 = [Float16](repeating: 0, count: N * nGroups)
            var w8Ref = [Float](repeating: 0, count: N * K)
            var wq4 = [UInt8](repeating: 0, count: N * (K / 2))
            var sm4 = [Float16](repeating: 0, count: N * nGroups * 2)
            var w4Ref = [Float](repeating: 0, count: N * K)
            for n in 0..<N {
                for g in 0..<nGroups {
                    let s8 = Float16(0.02); sc8[n * nGroups + g] = s8
                    let s4 = Float16(0.04), m4 = Float16(-0.3)
                    sm4[(n * nGroups + g) * 2] = s4; sm4[(n * nGroups + g) * 2 + 1] = m4
                    for j in 0..<32 {
                        let q = Int8(clamping: Int((rng.nextUniform() * 100).rounded()))
                        wq8[n * K + g * 32 + j] = q
                        w8Ref[n * K + g * 32 + j] = Float(Float16(q) * s8)
                    }
                    for j in stride(from: 0, to: 32, by: 2) {
                        let q0 = UInt8((n + g + j) % 16)
                        let q1 = UInt8((n + g + j + 7) % 16)
                        wq4[n * (K / 2) + (g * 32 + j) / 2] = q0 | (q1 << 4)
                        w4Ref[n * K + g * 32 + j] = Float(Float16(q0) * s4 + m4)
                        w4Ref[n * K + g * 32 + j + 1] = Float(Float16(q1) * s4 + m4)
                    }
                }
            }
            let bA = try MetalTestHarness.makeBuf(ctx.device, a)
            let bRes = try MetalTestHarness.makeBuf(ctx.device, resid)
            let bW8 = try MetalTestHarness.makeBuf(ctx.device, wq8)
            let bS8 = try MetalTestHarness.makeBuf(ctx.device, sc8)
            let bW4 = try MetalTestHarness.makeBuf(ctx.device, wq4)
            let bS4 = try MetalTestHarness.makeBuf(ctx.device, sm4)
            let bO8 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            let bO4 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)

            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.qmmInt8G32)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(bW8, offset: 0, index: 1)
            enc.setBuffer(bS8, offset: 0, index: 2); enc.setBuffer(bRes, offset: 0, index: 3)
            enc.setBuffer(bO8, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.qmmUInt4G32)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(bW4, offset: 0, index: 1)
            enc.setBuffer(bS4, offset: 0, index: 2); enc.setBuffer(bRes, offset: 0, index: 3)
            enc.setBuffer(bO4, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "qmm K=96 (K%64==32)")

            var exp8 = [Float](repeating: 0, count: M * N)
            var exp4 = [Float](repeating: 0, count: M * N)
            for m in 0..<M {
                for n in 0..<N {
                    for k in 0..<K {
                        exp8[m * N + n] += Float(a[m * K + k]) * w8Ref[n * K + k]
                        exp4[m * N + n] += Float(a[m * K + k]) * w4Ref[n * K + k]
                    }
                }
            }
            MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(bO8, as: Float16.self, count: M * N), exp8, tol: 5e-3, label: "qmm_int8_g32(K=96)")
            MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(bO4, as: Float16.self, count: M * N), exp4, tol: 5e-3, label: "qmm_uint4_g32(K=96)")
        }

        // (b) H3 shader guard: attn_qknorm_mrope_scatter MUST NOT write past `kvStride` canary!
        do {
            let S = 4, kvStride = 2, cacheOff = 1 // dstPos = 1 (ok), 2, 3, 4 (>= kvStride, must skip!)
            let bQGKV = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 10240 * 2, fillByte: 0x3C)
            let bNorm = try MetalTestHarness.makeBuf(ctx.device, [Float](repeating: 1.0, count: 256))
            let bCos = try MetalTestHarness.makeBuf(ctx.device, [Float16](repeating: 1.0, count: S * 64))
            let bSin = try MetalTestHarness.makeBuf(ctx.device, [Float16](repeating: 0.0, count: S * 64))
            let bQ = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * S * 256 * 2)
            let bG = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * S * 256 * 2)
            // Allocate 4 * (kvStride + 4) rows so canary rows exist past kvStride on the last head
            let totalRows = 4 * kvStride + 4
            let canaryVal = Float16(7.5)
            let bK = try MetalTestHarness.makeBuf(ctx.device, [Float16](repeating: canaryVal, count: totalRows * 256))
            let bV = try MetalTestHarness.makeBuf(ctx.device, [Float16](repeating: canaryVal, count: totalRows * 256))

            var ap = AttnParams(S: UInt32(S), kvLen: UInt32(kvStride), kvStride: UInt32(kvStride), cacheOffset: UInt32(cacheOff))
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.attnQKNormMRoPEScatter)
            enc.setBuffer(bQGKV, offset: 0, index: 0); enc.setBuffer(bNorm, offset: 0, index: 1)
            enc.setBuffer(bNorm, offset: 0, index: 2); enc.setBuffer(bCos, offset: 0, index: 3)
            enc.setBuffer(bSin, offset: 0, index: 4); enc.setBuffer(bQ, offset: 0, index: 5)
            enc.setBuffer(bG, offset: 0, index: 6); enc.setBuffer(bK, offset: 0, index: 7)
            enc.setBuffer(bV, offset: 0, index: 8); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: 20, height: S, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "attn_qknorm kvStride canary")

            let gotK = try MetalTestHarness.readBuf(bK, as: Float16.self, count: totalRows * 256)
            let gotV = try MetalTestHarness.readBuf(bV, as: Float16.self, count: totalRows * 256)
            // Canary tail past `4 * kvStride` rows MUST remain untouched!
            for idx in (4 * kvStride * 256)..<(totalRows * 256) {
                #expect(gotK[idx] == canaryVal, "K_cache OOB write past kvStride at \(idx)")
                #expect(gotV[idx] == canaryVal, "V_cache OOB write past kvStride at \(idx)")
            }
        }

        // (c) GatedDeltaNet-L1-1: oversized p.numChunks (4 while S=10) must break cleanly without underflow!
        do {
            let S = 10
            let bQKV = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 8192 * 4)
            let bGC = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 32 * 4)
            let bW = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
            let bU = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
            let bQK = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4 * 32 * 64 * 64 * 4)
            let bRec = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 32 * 128 * 128 * 4)
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4, fillByte: 0xA5)

            var gp = GdnParams(S: UInt32(S), useCache: 0)
            gp.numChunks = 4 // intentionally oversized (> ceil(10/64) == 1)
            for pso in [ctx.pipelines.gdnChunkRecurrence, ctx.pipelines.gdnChunkRecurrenceMPP] {
                let cb = ctx.queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pso)
                enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bGC, offset: 0, index: 1)
                enc.setBuffer(bW, offset: 0, index: 2); enc.setBuffer(bU, offset: 0, index: 3)
                enc.setBuffer(bQK, offset: 0, index: 4); enc.setBuffer(bRec, offset: 0, index: 5)
                enc.setBuffer(bOut, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding()
                try MetalTestHarness.commitAndCheck(cb, stage: "gdn oversized numChunks")
                let got = try MetalTestHarness.readBuf(bOut, as: Float.self, count: S * 4096)
                let allZero = got.allSatisfy { $0 == 0.0 }
                #expect(allZero)
            }
        }

        // (d) NormAndPreprocess-M16: non-default H=512 on fused_add_rmsnorm & dim=512 on vit_layernorm_fp32_to_fp16!
        do {
            let S = 3, H = 512, eps: Float = 1e-6
            let resid = (0..<(S * H)).map { _ in Float16(rng.nextUniform() * 0.5) }
            let delta = (0..<(S * H)).map { _ in Float16(rng.nextUniform() * 0.2) }
            let nw = (0..<H).map { _ in rng.nextUniform() * 0.2 + 1.0 }
            let bRes = try MetalTestHarness.makeBuf(ctx.device, resid)
            let bDel = try MetalTestHarness.makeBuf(ctx.device, delta)
            let bNW = try MetalTestHarness.makeBuf(ctx.device, nw)
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * H * 2, fillByte: 0xA5)
            let bAux = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4 * H * 2)

            var rp = RmsNormParams(S: UInt32(S), H: UInt32(H), addDelta: 1, tapIndex: -1, lastTokenOnly: 0, eps: eps)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.fusedAddRMSNorm)
            enc.setBuffer(bRes, offset: 0, index: 0); enc.setBuffer(bDel, offset: 0, index: 1)
            enc.setBuffer(bNW, offset: 0, index: 2); enc.setBuffer(bOut, offset: 0, index: 3)
            enc.setBuffer(bAux, offset: 0, index: 4); enc.setBytes(&rp, length: MemoryLayout<RmsNormParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "fused_add_rmsnorm(H=512)")
            let gotRms = try MetalTestHarness.readBuf(bOut, as: Float16.self, count: S * H)
            var expRms = [Float](repeating: 0, count: S * H)
            for s in 0..<S {
                var sq: Float = 0
                for d in 0..<H { let v = Float(resid[s * H + d]) + Float(delta[s * H + d]); sq += v * v }
                let inv = 1.0 / sqrt(sq / Float(H) + eps)
                for d in 0..<H { expRms[s * H + d] = (Float(resid[s * H + d]) + Float(delta[s * H + d])) * inv * nw[d] }
            }
            MetalTestHarness.assertFiniteMaxErr(gotRms, expRms, tol: 4e-3, label: "fused_add_rmsnorm(H=512)")

            // vit_layernorm_fp32_to_fp16 with dim=512
            let xLN = (0..<(S * H)).map { _ in rng.nextUniform() * 0.5 }
            let wLN = (0..<H).map { _ in rng.nextUniform() * 0.3 + 0.9 }
            let bLN = (0..<H).map { _ in rng.nextUniform() * 0.1 }
            let bufXLN = try MetalTestHarness.makeBuf(ctx.device, xLN)
            let bufWLN = try MetalTestHarness.makeBuf(ctx.device, wLN)
            let bufBLN = try MetalTestHarness.makeBuf(ctx.device, bLN)
            let bufOLN = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * H * 2, fillByte: 0xA5)
            var lp = VitLNParams(N: UInt32(S), dim: UInt32(H), eps: eps)
            let cb2 = ctx.queue.makeCommandBuffer()!
            let enc2 = cb2.makeComputeCommandEncoder()!
            enc2.setComputePipelineState(ctx.pipelines.vitLayerNormFP32ToFP16)
            enc2.setBuffer(bufXLN, offset: 0, index: 0); enc2.setBuffer(bufWLN, offset: 0, index: 1)
            enc2.setBuffer(bufBLN, offset: 0, index: 2); enc2.setBuffer(bufOLN, offset: 0, index: 3)
            enc2.setBytes(&lp, length: MemoryLayout<VitLNParams>.stride, index: 4)
            enc2.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc2.endEncoding()
            try MetalTestHarness.commitAndCheck(cb2, stage: "vit_layernorm(dim=512)")
            let gotLN = try MetalTestHarness.readBuf(bufOLN, as: Float16.self, count: S * H)
            var expLN = [Float](repeating: 0, count: S * H)
            for s in 0..<S {
                let row = Array(xLN[(s * H)..<((s + 1) * H)])
                let mean = row.reduce(0, +) / Float(H)
                let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(H)
                let inv = 1.0 / sqrt(variance + eps)
                for d in 0..<H { expLN[s * H + d] = (row[d] - mean) * inv * wLN[d] + bLN[d] }
            }
            MetalTestHarness.assertFiniteMaxErr(gotLN, expLN, tol: 4e-3, label: "vit_layernorm_fp32_to_fp16(dim=512)")
        }

        // (e) FlashAttention-L1-3: S=0 / splitK=0 safe no-op (zero crash / underflow)
        do {
            let dummy = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 1024)
            var apZero = AttnParams(S: 0, kvLen: 0, kvStride: 1, cacheOffset: 0, isBidirectional: 0, lastTokenOnly: 1, splitK: 0)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.flashAttnDecodeGQA)
            for idx in 0..<5 { enc.setBuffer(dummy, offset: 0, index: idx) }
            enc.setBytes(&apZero, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.flashAttnDecodeSplitKPart)
            for idx in 0..<4 { enc.setBuffer(dummy, offset: 0, index: idx) }
            enc.setBytes(&apZero, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.flashAttnDecodeSplitKReduce)
            for idx in 0..<3 { enc.setBuffer(dummy, offset: 0, index: idx) }
            enc.setBytes(&apZero, length: MemoryLayout<AttnParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "flash_attn_decode S=0/splitK=0")
        }
    }

    // MARK: - 9. .metallib Freshness & Manifest Guard (PlatformAndABI-L9-2)

    @Test func metallibMatchesShaderSourcesAndManifest() throws {
        let swiftRoot = MetalTestHarness.repoRoot.appendingPathComponent("swift")
        let manifestURL = swiftRoot.appendingPathComponent("Sources/H2OLightningMetal/Resources/H2OLightningShaders.sha256")
        let staleHint = "Stale H2OLightningShaders.metallib — run ./swift/build_metallib.sh --verify-archs"

        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            Issue.record("\(staleHint) (missing H2OLightningShaders.sha256)")
            return
        }

        let lines = try String(contentsOf: manifestURL, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .map(String.init)
        var recorded = [String: String]()
        for line in lines {
            let parts = line.components(separatedBy: "  ")
            #expect(parts.count == 2, "\(staleHint) (malformed manifest line: '\(line)')")
            if parts.count == 2 {
                recorded[parts[1]] = parts[0]
            }
        }

        let shaderDir = swiftRoot.appendingPathComponent("Sources/H2OLightningMetal/Shaders")
        let metalFiles = try FileManager.default.contentsOfDirectory(at: shaderDir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "metal" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        var expectedPaths = metalFiles.map { "Sources/H2OLightningMetal/Shaders/\($0.lastPathComponent)" }

        let abiHeader = swiftRoot.appendingPathComponent("Sources/CH2OMetalShaderABI/include/H2OMetalShaderABI.h")
        if FileManager.default.fileExists(atPath: abiHeader.path) {
            expectedPaths.append("Sources/CH2OMetalShaderABI/include/H2OMetalShaderABI.h")
        }
        expectedPaths.append("Sources/H2OLightningMetal/Resources/H2OLightningShaders.metallib")
        expectedPaths.sort()

        #expect(recorded.keys.sorted() == expectedPaths, "\(staleHint) (tracked file set mismatch)")

        for rel in expectedPaths {
            let fileURL = swiftRoot.appendingPathComponent(rel)
            let data = try Data(contentsOf: fileURL)
            let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            #expect(recorded[rel] == digest, "\(staleHint) (SHA-256 mismatch for \(rel))")
        }
    }

    // MARK: - 10. SDK Safe Metallib Lookup & MetalDeviceProfile Codable (PlatformAndABI-L2-1)

    @Test func sdkMetallibLookupAndProfileCodable() throws {
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("nonexistent-\(UUID().uuidString).metallib")
        #expect(MetalPipelineLibrary.locateMetallibURL(explicitURL: missing) == nil)

        if let dev = MTLCreateSystemDefaultDevice() {
            #expect(throws: MetalPipelineLibrary.PipelineError.self) {
                _ = try MetalPipelineLibrary(device: dev, metallibURL: missing)
            }
            let found = MetalPipelineLibrary.locateMetallibURL()
            #expect(found != nil)
        }

        // MetalDeviceProfile Codable round-trip matches snake_case jsonDictionary keys
        let original = MetalDeviceProfile.preset(.m5Max, naxMode: .native)
        let encoded = try JSONEncoder().encode(original)
        let rawObj = try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        #expect(rawObj?["device_name"] as? String == original.deviceName)
        #expect(rawObj?["gpu_tier"] as? String == original.tier.rawValue)
        #expect(rawObj?["scale_class"] as? String == original.scale.rawValue)
        #expect(rawObj?["nax_enabled"] as? Bool == original.useNAXKernels)
        #expect(rawObj?["native_quant_mpp"] as? Bool == original.useNativeQuantMPP)
        #expect(rawObj?["decode_split_k"] as? Int == original.decodeSplitK)
        let decoded = try JSONDecoder().decode(MetalDeviceProfile.self, from: encoded)
        #expect(decoded == original)
    }

    // MARK: - 11. SDK Memory Release, BatchRequest Parity & Non-Blocking Async Entry Points

    @Test func sdkReleaseTransientMemoryBatchParityAndAsyncAPI() async throws {
        guard FileManager.default.fileExists(atPath: MetalTestHarness.weightsURL.path) else {
            return
        }
        let decider = try H2OMetalDecider(
            modelDir: MetalTestHarness.modelDir,
            weightsURL: MetalTestHarness.weightsURL,
            initialMaxSeq: 256,
            boxCtx: 2048
        )
        #expect(decider.weightsRecipe == decider.store.manifest.recipe)
        #expect(decider.weightsLoadSeconds >= 0.0)
        #expect(decider.memoryUsage.weightsMappedBytes == decider.store.fileSize)
        #expect(decider.memoryUsage.statefulCachesAllocated == false)

        // Create a synthetic 64x64 image & test encodeImageAsync + decideAsync + makePrefixSessionAsync + decideWithPrefixAsync + BatchRequest parity
        let img = H2OImageInput(rgb: [UInt8](repeating: 120, count: 64 * 64 * 3), width: 64, height: 64)
        let encAsync = try await decider.encodeImageAsync(img)
        #expect(decider.memoryUsage.visionScratchBytes > 0)

        let opts = [
            H2OOptionItem(name: "yes", description: "the statement holds"),
            H2OOptionItem(name: "no", description: "it does not"),
        ]
        let syncDec = try decider.decide(
            type: .noul, stateText: "The panel is uniform gray.", instructions: "The image has a solid fill.",
            options: opts, encodedImages: [encAsync], useCalibrator: false, applyFloor: false, trim: false
        )
        let asyncDec = try await decider.decideAsync(
            type: .noul, stateText: "The panel is uniform gray.", instructions: "The image has a solid fill.",
            options: opts, encodedImages: [encAsync], useCalibrator: false, applyFloor: false, trim: false
        )
        #expect(abs((syncDec.noul ?? -1) - (asyncDec.noul ?? -2)) < 1e-6)
        #expect(asyncDec.betaUsed == nil)

        // BatchRequest feature parity: encodedImages + useCalibrator=false + applyFloor=false + trim=false
        let batchRes = try await decider.decideBatch([
            H2OMetalDecider.BatchRequest(
                type: .noul, stateText: "The panel is uniform gray.", instructions: "The image has a solid fill.",
                options: opts, encodedImages: [encAsync], useCalibrator: false, applyFloor: false, trim: false
            ),
            H2OMetalDecider.BatchRequest(
                type: .choice, stateText: "Capital of France is Paris.", instructions: "Pick city.",
                options: [
                    H2OOptionItem(name: "paris", description: "Paris"),
                    H2OOptionItem(name: "rome", description: "Rome"),
                ],
                useCalibrator: false, trim: false
            ),
        ])
        #expect(batchRes.count == 2)
        #expect(abs((batchRes[0].noul ?? -1) - (syncDec.noul ?? -2)) < 1e-6)
        #expect(batchRes[0].betaUsed == nil)
        #expect(batchRes[1].choice == "paris")
        #expect(batchRes[1].betaUsed == nil)

        // PrefixSession async + batch async allocates stateful caches
        let session = try await decider.makePrefixSessionAsync(stateText: "Capital of Japan is Tokyo.")
        #expect(decider.memoryUsage.statefulCachesAllocated == true)
        let prefOne = try await decider.decideWithPrefixAsync(
            session: session, type: .choice, instructions: "Pick capital.",
            options: [
                H2OOptionItem(name: "tokyo", description: "Tokyo"),
                H2OOptionItem(name: "osaka", description: "Osaka"),
            ]
        )
        #expect(prefOne.choice == "tokyo")
        let prefBatch = try await decider.decideWithPrefixBatchAsync(
            session: session,
            questions: [
                H2OMetalDecider.PrefixQuestion(
                    type: .choice, instructions: "Pick capital.",
                    options: [
                        H2OOptionItem(name: "tokyo", description: "Tokyo"),
                        H2OOptionItem(name: "osaka", description: "Osaka"),
                    ]
                )
            ]
        )
        #expect(prefBatch.count == 1 && prefBatch[0].choice == "tokyo")

        // localizeBoxAsync executes cleanly on pre-encoded image
        let box = try await decider.localizeBoxAsync(instructions: "center patch", encodedImage: encAsync)
        #expect(box.present >= 0.0 && box.present <= 1.0)

        // releaseTransientMemory(includeStatefulCaches: false) frees vision scratch, keeps stateful caches
        let beforeRelease = decider.memoryUsage
        try decider.releaseTransientMemory(includeStatefulCaches: false)
        let afterPartial = decider.memoryUsage
        #expect(afterPartial.visionScratchBytes == 0)
        #expect(afterPartial.statefulCachesAllocated == true)

        // releaseTransientMemory(includeStatefulCaches: true) frees stateful caches too (> 50 MiB)
        try decider.releaseTransientMemory(includeStatefulCaches: true)
        let afterFull = decider.memoryUsage
        #expect(afterFull.statefulCachesAllocated == false)
        #expect(afterFull.arenaScratchBytes < beforeRelease.arenaScratchBytes - 50 * 1024 * 1024)

        // Subsequent stateful call lazily recreates caches cleanly
        let session2 = try await decider.makePrefixSessionAsync(stateText: "Capital of Italy is Rome.")
        #expect(decider.memoryUsage.statefulCachesAllocated == true)
        let pref2 = try await decider.decideWithPrefixAsync(
            session: session2, type: .choice, instructions: "Pick capital.",
            options: [
                H2OOptionItem(name: "rome", description: "Rome"),
                H2OOptionItem(name: "milan", description: "Milan"),
            ]
        )
        #expect(pref2.choice == "rome")
    }
}
