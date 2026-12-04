internal import CH2OMetalShaderABI
import Foundation
import H2OLightningHost
import Metal

extension H2OMetalDecider {
    // MARK: - Low-Level Kernel Encoders

    internal func encodeLinear(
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

    internal func encodeSwiGLU(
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
        } else if !profile.preferBM64OnNarrowN && (M % 64 > 0 && M % 64 <= 32) {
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

    internal func encodeDecodeAttention(
        _ enc: MTLComputeCommandEncoder,
        params apIn: AttnParams,
        kBuf: MTLBuffer, kOff: Int,
        vBuf: MTLBuffer, vOff: Int,
        outBuf: MTLBuffer, outOff: Int
    ) {
        let splitK = (apIn.kvLen >= 128) ? min(profile.decodeSplitK, max(1, Int(apIn.kvLen) / 32)) : 1
        var ap = apIn
        ap.splitK = UInt32(splitK)
        if splitK > 1 {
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

    internal func encodePrefillAttention(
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

    internal func encodeRMSNorm(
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

    // MARK: - Unified 32-Layer Backbone Dispatch (Shared by Single & Packed-Batch Forward)

    internal func encodeBackboneLayer(
        _ enc: MTLComputeCommandEncoder,
        layer L: LayerOffsets,
        seqLens: [Int],
        seqOffsets: [Int],
        totalTokens T: Int,
        bidirectionalFlags: [Bool],
        useCache: Bool,
        cacheOffset: Int,
        pruneLastLayer: Bool,
        statefulCaches: MetalScratchArena.StatefulCaches?,
        readOnlyGdnSession: PrefixSession?
    ) {
        let B = seqLens.count
        let wBuf = store.buffer

        // Input RMSNorm (+ per-item Y_FR tap at layers 10, 16, 21, 26)
        if B > 1 && L.tapIdx >= 0 {
            for b in 0..<B {
                let byteOff = seqOffsets[b] * 2560 * 2
                encodeRMSNorm(
                    enc,
                    resid: arena.resid, rOff: byteOff,
                    delta: arena.mlpOut, dOff: byteOff,
                    normOff: L.inputNorm,
                    out: arena.normed, oOff: byteOff,
                    auxOff: b * 4 * 2560 * 2,
                    S: seqLens[b], addDelta: L.index > 0, tapIndex: L.tapIdx, lastTokenOnly: false
                )
            }
        } else {
            encodeRMSNorm(
                enc,
                resid: arena.resid, delta: arena.mlpOut,
                normOff: L.inputNorm, out: arena.normed,
                S: T, addDelta: L.index > 0, tapIndex: L.tapIdx, lastTokenOnly: false
            )
        }

        let pruneLast = (L.index == 31 && pruneLastLayer)
        let postM = pruneLast ? B : T

        if L.isGDN {
            encodeLinear(enc, A: arena.normed, w: L.gdnQkvz!,
                         resid: arena.qkvz.buffer, rOff: arena.qkvz.offset,
                         out: arena.qkvz.buffer, oOff: arena.qkvz.offset,
                         M: T, N: 12288, K: 2560)

            var abP = QmmParams(M: UInt32(T), N: 64, K: 2560, addResidual: 0)
            if T <= profile.qmvMaxM {
                enc.setComputePipelineState(pipelines.qmvFP16)
                enc.setBuffer(arena.normed, offset: 0, index: 0)
                enc.setBuffer(wBuf, offset: L.gdnAB, index: 1)
                enc.setBuffer(arena.logitsFP32, offset: 0, index: 2)
                enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 3)
                enc.setBytes(&abP, length: MemoryLayout<QmmParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 16, height: T, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pipelines.gemmFP16NarrowMPP)
                enc.setBuffer(arena.normed, offset: 0, index: 0)
                enc.setBuffer(wBuf, offset: L.gdnAB, index: 1)
                enc.setBuffer(arena.ab.buffer, offset: arena.ab.offset, index: 2)
                enc.setBytes(&abP, length: MemoryLayout<QmmParams>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 4, height: (T + 15) / 16, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }

            let gdnCacheMode: UInt32 = (readOnlyGdnSession != nil) ? 2 : (useCache ? 1 : 0)
            let convBuf = readOnlyGdnSession?.convStates ?? (statefulCaches?.convStates ?? arena.multiImgConcat)
            let recBuf = readOnlyGdnSession?.recStates ?? (statefulCaches?.recStates ?? arena.multiImgConcat)
            let convOff = (gdnCacheMode != 0) ? (L.cacheIdx * arena.convLayerStride) : 0
            let recOff = (gdnCacheMode != 0) ? (L.cacheIdx * arena.recLayerStride) : 0

            // Isolated per-sequence causal depthwise conv1d + SiLU
            for b in 0..<B {
                let sb = seqLens[b]
                let ob = seqOffsets[b]
                var gp = GdnParams(S: UInt32(sb), useCache: gdnCacheMode)
                enc.setComputePipelineState(pipelines.gdnConv1DSiLU)
                enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset + ob * 12288 * 2, index: 0)
                enc.setBuffer(wBuf, offset: L.gdnConvW, index: 1)
                enc.setBuffer(convBuf, offset: convOff, index: 2)
                enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset + ob * 8192 * 4, index: 3)
                enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 4)
                enc.dispatchThreads(MTLSize(width: 8192, height: sb, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            if gdnCacheMode == 1 {
                var gpAll = GdnParams(S: UInt32(T), useCache: gdnCacheMode)
                enc.setComputePipelineState(pipelines.gdnUpdateConvState)
                enc.setBuffer(arena.qkvz.buffer, offset: arena.qkvz.offset, index: 0)
                enc.setBuffer(convBuf, offset: convOff, index: 1)
                enc.setBytes(&gpAll, length: MemoryLayout<GdnParams>.stride, index: 2)
                enc.dispatchThreads(MTLSize(width: 8192, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            // Pointwise L2-norm + gates across all T tokens in one dispatch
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

            // Delta-rule recurrence: S=1 decode fast path vs per-sequence Chunked WY C=64 prefill
            if B == 1 && T == 1 && gdnCacheMode == 1 {
                enc.setComputePipelineState(pipelines.gdnStepDecode)
                enc.setBuffer(arena.qkvAct.buffer, offset: arena.qkvAct.offset, index: 0)
                enc.setBuffer(arena.gdnG.buffer, offset: arena.gdnG.offset, index: 1)
                enc.setBuffer(arena.gdnBeta.buffer, offset: arena.gdnBeta.offset, index: 2)
                enc.setBuffer(recBuf, offset: recOff, index: 3)
                enc.setBuffer(arena.gdnCoreOut.buffer, offset: arena.gdnCoreOut.offset, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                for b in 0..<B {
                    let sb = seqLens[b]
                    let ob = seqOffsets[b]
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
            }

            // Pointwise gated RMSNorm across all T tokens (writes into gdnAttnOut aliasing dead gdnW)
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

            let kBuf = statefulCaches?.kCache ?? arena.attnKScratch.buffer
            let vBuf = statefulCaches?.vCache ?? arena.attnVScratch.buffer
            let kOff = useCache ? (L.cacheIdx * arena.kLayerStride) : arena.attnKScratch.offset
            let vOff = useCache ? (L.cacheIdx * arena.kLayerStride) : arena.attnVScratch.offset

            for b in 0..<B {
                let sb = seqLens[b]
                let ob = seqOffsets[b]
                let kvLen = useCache ? (cacheOffset + sb) : sb
                let kvStride = useCache ? arena.boxCtx : sb
                var ap = AttnParams(
                    S: UInt32(sb),
                    kvLen: UInt32(kvLen),
                    kvStride: UInt32(kvStride),
                    cacheOffset: useCache ? UInt32(cacheOffset) : 0,
                    isBidirectional: (!useCache && bidirectionalFlags[b]) ? 1 : 0,
                    lastTokenOnly: pruneLast ? 1 : 0,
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

                if (B == 1 && sb == 1 && useCache) || pruneLast {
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
        if pruneLast {
            for b in 0..<B {
                let lastTok = seqOffsets[b] + seqLens[b] - 1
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

        // Fused SwiGLU MLP: gate + up + silu(gate)*up -> arena.mlpMid [postM, 9216] -> down -> arena.mlpOut [postM, 2560]
        encodeSwiGLU(enc, A: arena.normed, gate: L.mlpGate, up: L.mlpUp,
                     out: arena.mlpMid.buffer, oOff: arena.mlpMid.offset,
                     M: postM, N: 9216, K: 2560)
        encodeLinear(enc, A: arena.mlpMid.buffer, aOff: arena.mlpMid.offset,
                     w: L.mlpDown, resid: arena.mlpOut, out: arena.mlpOut,
                     M: postM, N: 2560, K: 9216)
    }

    // MARK: - Single-Sequence & Packed-Batch Forward Passes

    internal func encodeBackboneForward(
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

        // 2. 32 Hybrid Layers (24 GDN + 8 Full-Attn)
        let effectivePrune = pruneLastLayer && computeReadout
        let seqLens = [S]
        let seqOffsets = [0]
        let biFlags = [bidirectional]
        for L in layers {
            encodeBackboneLayer(
                enc,
                layer: L,
                seqLens: seqLens,
                seqOffsets: seqOffsets,
                totalTokens: S,
                bidirectionalFlags: biFlags,
                useCache: useCache,
                cacheOffset: cacheOffset,
                pruneLastLayer: effectivePrune,
                statefulCaches: statefulCaches,
                readOnlyGdnSession: readOnlyGdnSession
            )
        }

        // 3. Final RMSNorm (last token only) + exact 283-row FP16 readout_lm_head
        if computeReadout {
            let finalPruned = pruneLastLayer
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

    internal func encodePackedBatchForward(
        commandBuffer cb: MTLCommandBuffer,
        seqs: [[Int]],
        cosList: [[Float16]],
        sinList: [[Float16]],
        bidirectionalFlags: [Bool],
        prefixSession: PrefixSession? = nil
    ) throws {
        let B = seqs.count
        var seqLens = [Int]()
        var offs = [Int]()
        seqLens.reserveCapacity(B)
        offs.reserveCapacity(B)
        var T = 0
        for s in seqs {
            if let session = prefixSession {
                try validateSession(session, suffixLen: s.count)
            }
            offs.append(T)
            seqLens.append(s.count)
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

        if let session = prefixSession, let caches = statefulCaches {
            try encodePrefixKVRestore(commandBuffer: cb, session: session, caches: caches, stage: "packedPrefixRestore")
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

        // 2. 32 Hybrid Layers: ALL linear projections run as ONE packed [T, H] GEMM at peak ~13.3 TFLOPS!
        let useKVCache = (prefixSession != nil)
        let prefixLen = prefixSession?.prefixLen ?? 0
        for L in layers {
            encodeBackboneLayer(
                enc,
                layer: L,
                seqLens: seqLens,
                seqOffsets: offs,
                totalTokens: T,
                bidirectionalFlags: bidirectionalFlags,
                useCache: useKVCache,
                cacheOffset: prefixLen,
                pruneLastLayer: true,
                statefulCaches: statefulCaches,
                readOnlyGdnSession: prefixSession
            )
        }

        // 3. Final RMSNorm (each item's pruned last token -> normed[b]) + single batched readout_lm_head [B, 288]
        for b in 0..<B {
            let lastTok = offs[b] + seqLens[b] - 1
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
}
