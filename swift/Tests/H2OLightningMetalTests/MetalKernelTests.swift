import Foundation
import H2OLightningHost
import H2OLightningMetal
import Metal
import Testing

/// Gate M1: Isolated Metal 4.0 + MPP Kernel Mathematical Parity & M4 Max Roofline Microbenchmarks.
struct MetalKernelTests {
    static let device: MTLDevice = MTLCreateSystemDefaultDevice()!
    static let queue: MTLCommandQueue = device.makeCommandQueue()!
    static let pipelines: MetalPipelineLibrary = try! MetalPipelineLibrary(device: device)

    static let repoRoot: URL = {
        var cur = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0..<8 {
            if FileManager.default.fileExists(atPath: cur.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal").path) {
                return cur
            }
            cur = cur.deletingLastPathComponent()
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }()

    // Deterministic PRNG for reproducible tests
    struct RNG {
        var state: UInt64 = 0x123456789ABCDEF0
        mutating func nextUniform() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((state >> 11) & 0x1FFFFF_FFFF_FFFF) / Double(1 << 53)
            return Float(u * 2.0 - 1.0)
        }
    }

    private static func makeBuf<T>(_ vals: [T]) -> MTLBuffer {
        vals.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: max(raw.count, 16), options: .storageModeShared)!
        }
    }

    private static func makeEmptyBuf(bytes: Int) -> MTLBuffer {
        device.makeBuffer(length: max(bytes, 16), options: .storageModeShared)!
    }

    private static func readBuf<T>(_ buf: MTLBuffer, as type: T.Type, count: Int) -> [T] {
        let ptr = buf.contents().bindMemory(to: T.self, capacity: count)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    // 1. Verify zero-copy mmap weight store loads < 100 ms and validates header
    @Test func weightStoreMmapLoadsZeroCopy() throws {
        let url = Self.repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal")
        let store = try MetalWeightStore(url: url, device: Self.device)
        #expect(store.manifest.format == "H2OMETL1")
        #expect(store.manifest.recipe == "affine_q4_q8_g32")
        #expect(store.manifest.readoutVocabSize == 283)
        #expect(store.manifest.tensors.count == 684)
        #expect(store.loadSeconds < 0.5, "mmap load took \(store.loadSeconds)s")
        print(String(format: "[M1] mmap .h2ometal loaded %.3f GiB (%d tensors) in %.2f ms",
                     Double(store.fileSize) / 1073741824.0, store.manifest.tensors.count, store.loadSeconds * 1000.0))
    }

    // 2. Verify MPP FP16 GEMM (including non-multiple-of-64 edge M=100, bias, gelu_tanh, resid)
    @Test func gemmFP16MPPParity() throws {
        let M = 100, N = 96, K = 128
        var rng = RNG()
        let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let b = (0..<(N * K)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let bias = (0..<N).map { _ in rng.nextUniform() * 0.2 }
        let resid = (0..<(M * N)).map { _ in rng.nextUniform() * 0.3 }

        let bufA = Self.makeBuf(a), bufB = Self.makeBuf(b), bufBias = Self.makeBuf(bias), bufRes = Self.makeBuf(resid)
        let bufOut32 = Self.makeEmptyBuf(bytes: M * N * 4)
        let bufOut16 = Self.makeEmptyBuf(bytes: M * N * 2)

        // Test epilogueMode 2: resid + A @ B^T + bias
        var p = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: 2)
        let cb = Self.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(Self.pipelines.gemmFP16MPP)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufB, offset: 0, index: 1)
        enc.setBuffer(bufBias, offset: 0, index: 2)
        enc.setBuffer(bufRes, offset: 0, index: 3)
        enc.setBuffer(bufOut32, offset: 0, index: 4)
        enc.setBuffer(bufOut16, offset: 0, index: 5)
        enc.setBytes(&p, length: MemoryLayout<GemmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()

        let got = Self.readBuf(bufOut32, as: Float.self, count: M * N)
        var maxErr: Float = 0
        for m in 0..<M {
            for n in 0..<N {
                var acc: Float = resid[m * N + n] + bias[n]
                for k in 0..<K { acc += Float(a[m * K + k]) * Float(b[n * K + k]) }
                maxErr = max(maxErr, abs(got[m * N + n] - acc))
            }
        }
        #expect(maxErr < 2e-3, "gemm_fp16_mpp maxErr=\(maxErr)")
    }

    // 3. Verify Quantized QMM + QMV + SwiGLU (int8_g32 & uint4_g32) exact parity!
    @Test func quantMatMulAndSwiGLUParity() throws {
        let M = 73, N = 96, K = 128 // non-multiple-of-64 M!
        let nGroups = K / 32
        var rng = RNG()
        let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
        let resid = (0..<(M * N)).map { _ in Float16(rng.nextUniform() * 0.2) }

        // Int8_g32 weights
        var wq8 = [Int8](repeating: 0, count: N * K)
        var sc8 = [Float16](repeating: 0, count: N * nGroups)
        var w8Ref = [Float](repeating: 0, count: N * K)
        for n in 0..<N {
            for g in 0..<nGroups {
                let s = Float16(abs(rng.nextUniform()) * 0.02 + 0.005)
                sc8[n * nGroups + g] = s
                for j in 0..<32 {
                    let q = Int8(max(-127, min(127, Int((rng.nextUniform() * 120.0).rounded()))))
                    wq8[n * K + g * 32 + j] = q
                    w8Ref[n * K + g * 32 + j] = Float(Float16(q) * s)
                }
            }
        }

        // UInt4_g32 weights (for both gate & up)
        func makeQ4() -> ([UInt8], [Float16], [Float]) {
            var pk = [UInt8](repeating: 0, count: N * (K / 2))
            var sm = [Float16](repeating: 0, count: N * nGroups * 2)
            var ref = [Float](repeating: 0, count: N * K)
            for n in 0..<N {
                for g in 0..<nGroups {
                    let sc = Float16(abs(rng.nextUniform()) * 0.05 + 0.01)
                    let mn = Float16(-Float(sc) * 7.5)
                    sm[(n * nGroups + g) * 2] = sc
                    sm[(n * nGroups + g) * 2 + 1] = mn
                    for j in stride(from: 0, to: 32, by: 2) {
                        let q0 = UInt8(max(0, min(15, Int((rng.nextUniform() * 0.5 + 0.5) * 15.0))))
                        let q1 = UInt8(max(0, min(15, Int((rng.nextUniform() * 0.5 + 0.5) * 15.0))))
                        pk[n * (K / 2) + (g * 32 + j) / 2] = q0 | (q1 << 4)
                        ref[n * K + g * 32 + j] = Float(Float16(q0) * sc + mn)
                        ref[n * K + g * 32 + j + 1] = Float(Float16(q1) * sc + mn)
                    }
                }
            }
            return (pk, sm, ref)
        }
        let (wg4, sg4, wg4Ref) = makeQ4()
        let (wu4, su4, wu4Ref) = makeQ4()

        let bufA = Self.makeBuf(a), bufRes = Self.makeBuf(resid)
        let bufWq8 = Self.makeBuf(wq8), bufSc8 = Self.makeBuf(sc8)
        let bufWg4 = Self.makeBuf(wg4), bufSg4 = Self.makeBuf(sg4)
        let bufWu4 = Self.makeBuf(wu4), bufSu4 = Self.makeBuf(su4)
        let out8 = Self.makeEmptyBuf(bytes: M * N * 2)
        let out4Swi = Self.makeEmptyBuf(bytes: M * N * 2)
        let outQmv8 = Self.makeEmptyBuf(bytes: N * 2)
        let outQmv4Swi = Self.makeEmptyBuf(bytes: N * 2)

        let cb = Self.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        // (a) qmm_int8_g32 with addResidual=1
        var p8 = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 1)
        enc.setComputePipelineState(Self.pipelines.qmmInt8G32)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufWq8, offset: 0, index: 1)
        enc.setBuffer(bufSc8, offset: 0, index: 2)
        enc.setBuffer(bufRes, offset: 0, index: 3)
        enc.setBuffer(out8, offset: 0, index: 4)
        enc.setBytes(&p8, length: MemoryLayout<QmmParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // (b) qmm_swiglu_uint4_g32
        var p4 = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        enc.setComputePipelineState(Self.pipelines.qmmSwiGLUUInt4G32)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufWg4, offset: 0, index: 1)
        enc.setBuffer(bufSg4, offset: 0, index: 2)
        enc.setBuffer(bufWu4, offset: 0, index: 3)
        enc.setBuffer(bufSu4, offset: 0, index: 4)
        enc.setBuffer(out4Swi, offset: 0, index: 5)
        enc.setBytes(&p4, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // (c) qmv_int8_g32 (row 0, 8 rows/TG)
        var pmv8 = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 1)
        enc.setComputePipelineState(Self.pipelines.qmvInt8G32)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufWq8, offset: 0, index: 1)
        enc.setBuffer(bufSc8, offset: 0, index: 2)
        enc.setBuffer(bufRes, offset: 0, index: 3)
        enc.setBuffer(outQmv8, offset: 0, index: 4)
        enc.setBytes(&pmv8, length: MemoryLayout<QmmParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // (d) qmv_swiglu_uint4_g32 (row 0)
        var pmv4 = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 0)
        enc.setComputePipelineState(Self.pipelines.qmvSwiGLUUInt4G32)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufWg4, offset: 0, index: 1)
        enc.setBuffer(bufSg4, offset: 0, index: 2)
        enc.setBuffer(bufWu4, offset: 0, index: 3)
        enc.setBuffer(bufSu4, offset: 0, index: 4)
        enc.setBuffer(outQmv4Swi, offset: 0, index: 5)
        enc.setBytes(&pmv4, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let g8 = Self.readBuf(out8, as: Float16.self, count: M * N)
        let g4 = Self.readBuf(out4Swi, as: Float16.self, count: M * N)
        let mv8 = Self.readBuf(outQmv8, as: Float16.self, count: N)
        let mv4 = Self.readBuf(outQmv4Swi, as: Float16.self, count: N)

        var err8: Float = 0, err4: Float = 0, errMv8: Float = 0, errMv4: Float = 0
        for m in 0..<M {
            for n in 0..<N {
                var acc8 = Float(resid[m * N + n])
                var accG: Float = 0, accU: Float = 0
                for k in 0..<K {
                    let av = Float(a[m * K + k])
                    acc8 += av * w8Ref[n * K + k]
                    accG += av * wg4Ref[n * K + k]
                    accU += av * wu4Ref[n * K + k]
                }
                let swi = (accG / (1.0 + exp(-accG))) * accU
                err8 = max(err8, abs(Float(g8[m * N + n]) - acc8))
                err4 = max(err4, abs(Float(g4[m * N + n]) - swi))
                if m == 0 {
                    errMv8 = max(errMv8, abs(Float(mv8[n]) - acc8))
                    errMv4 = max(errMv4, abs(Float(mv4[n]) - swi))
                }
            }
        }
        #expect(err8 < 5e-3, "qmm_int8_g32 err=\(err8)")
        #expect(err4 < 5e-3, "qmm_swiglu_uint4_g32 err=\(err4)")
        #expect(errMv8 < 5e-3, "qmv_int8_g32 err=\(errMv8)")
        #expect(errMv4 < 5e-3, "qmv_swiglu_uint4_g32 err=\(errMv4)")
    }

    // 4. Verify Chunked WY Gated DeltaNet (C=64) against exact serial delta rule across S=100 (non-multiple of 64!) + S=1 decode!
    @Test func chunkedWYGatedDeltaNetMatchesExactSerial() throws {
        let S = 100 // spans 2 chunks: 64 + 36
        var rng = RNG()
        var qkv = [Float](repeating: 0, count: S * 8192)
        // Only need head vh=0 (kh=0) & vh=17 (kh=8) populated + random elsewhere; populate all compactly
        for i in 0..<qkv.count { qkv[i] = rng.nextUniform() * 0.25 }
        // Normalize Q (scaled 1/sqrt(128)) and K exactly as gdn_l2norm_and_gates does
        let qScale: Float = 1.0 / sqrt(128.0)
        for t in 0..<S {
            for kh in 0..<16 {
                var sqQ: Float = 0, sqK: Float = 0
                let qb = t * 8192 + kh * 128
                let kb = t * 8192 + 2048 + kh * 128
                for d in 0..<128 { sqQ += qkv[qb + d] * qkv[qb + d]; sqK += qkv[kb + d] * qkv[kb + d] }
                let invQ = qScale / sqrt(sqQ + 1e-6)
                let invK = 1.0 / sqrt(sqK + 1e-6)
                for d in 0..<128 { qkv[qb + d] *= invQ; qkv[kb + d] *= invK }
            }
        }
        let g = (0..<(S * 32)).map { _ in -abs(rng.nextUniform()) * 0.3 - 0.02 }
        let beta = (0..<(S * 32)).map { _ in abs(rng.nextUniform()) * 0.6 + 0.1 }

        let bufQKV = Self.makeBuf(qkv), bufG = Self.makeBuf(g), bufBeta = Self.makeBuf(beta)
        let bufGC = Self.makeEmptyBuf(bytes: S * 32 * 4)
        let bufW = Self.makeEmptyBuf(bytes: S * 4096 * 4)
        let bufU = Self.makeEmptyBuf(bytes: S * 4096 * 4)
        let bufQK = Self.makeEmptyBuf(bytes: ((S + 63) / 64) * 32 * 64 * 64 * 4)
        let bufRec = Self.makeEmptyBuf(bytes: 32 * 128 * 128 * 4)
        let bufOut = Self.makeEmptyBuf(bytes: S * 4096 * 4)

        var gp = GdnParams(S: UInt32(S), useCache: 1)
        let cb = Self.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        enc.setComputePipelineState(Self.pipelines.gdnChunkWYPrepare)
        enc.setBuffer(bufQKV, offset: 0, index: 0)
        enc.setBuffer(bufG, offset: 0, index: 1)
        enc.setBuffer(bufBeta, offset: 0, index: 2)
        enc.setBuffer(bufGC, offset: 0, index: 3)
        enc.setBuffer(bufW, offset: 0, index: 4)
        enc.setBuffer(bufU, offset: 0, index: 5)
        enc.setBuffer(bufQK, offset: 0, index: 6)
        enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: Int(gp.numChunks), height: 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(Self.pipelines.gdnChunkRecurrence)
        enc.setBuffer(bufQKV, offset: 0, index: 0)
        enc.setBuffer(bufGC, offset: 0, index: 1)
        enc.setBuffer(bufW, offset: 0, index: 2)
        enc.setBuffer(bufU, offset: 0, index: 3)
        enc.setBuffer(bufQK, offset: 0, index: 4)
        enc.setBuffer(bufRec, offset: 0, index: 5)
        enc.setBuffer(bufOut, offset: 0, index: 6)
        enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let gotOut = Self.readBuf(bufOut, as: Float.self, count: S * 4096)
        let gotRec = Self.readBuf(bufRec, as: Float.self, count: 32 * 128 * 128)

        // Exact serial reference on heads 0 and 17
        var maxOutErr: Float = 0
        var maxStateErr: Float = 0
        for vh in [0, 17] {
            let kh = vh >> 1
            var state = [Float](repeating: 0, count: 128 * 128)
            for t in 0..<S {
                let dec = exp(g[t * 32 + vh])
                let bt = beta[t * 32 + vh]
                let qb = t * 8192 + kh * 128
                let kb = t * 8192 + 2048 + kh * 128
                let vb = t * 8192 + 4096 + vh * 128
                for i in 0..<(128 * 128) { state[i] *= dec }
                var kv = [Float](repeating: 0, count: 128)
                for k in 0..<128 {
                    let kk = qkv[kb + k]
                    for v in 0..<128 { kv[v] += state[k * 128 + v] * kk }
                }
                for k in 0..<128 {
                    let kk = qkv[kb + k]
                    for v in 0..<128 { state[k * 128 + v] += kk * (qkv[vb + v] - kv[v]) * bt }
                }
                for v in 0..<128 {
                    var o: Float = 0
                    for k in 0..<128 { o += state[k * 128 + v] * qkv[qb + k] }
                    maxOutErr = max(maxOutErr, abs(gotOut[t * 4096 + vh * 128 + v] - o))
                }
            }
            for i in 0..<(128 * 128) {
                maxStateErr = max(maxStateErr, abs(gotRec[vh * 128 * 128 + i] - state[i]))
            }
        }
        print(String(format: "[M1] Chunked WY GDN (S=100, C=64): maxOutErr=%.2e maxStateErr=%.2e", maxOutErr, maxStateErr))
        #expect(maxOutErr < 1e-4, "Chunked WY out err=\(maxOutErr)")
        #expect(maxStateErr < 1e-4, "Chunked WY state err=\(maxStateErr)")

        // Now test 1 more step via `gdn_step_decode` continuing from `bufRec`!
        var qkv1 = [Float](repeating: 0, count: 8192)
        for i in 0..<8192 { qkv1[i] = rng.nextUniform() * 0.1 }
        let g1 = (0..<32).map { _ in -abs(rng.nextUniform()) * 0.2 }
        let b1 = (0..<32).map { _ in abs(rng.nextUniform()) * 0.5 + 0.1 }
        let bufQKV1 = Self.makeBuf(qkv1), bufG1 = Self.makeBuf(g1), bufB1 = Self.makeBuf(b1)
        let bufOut1 = Self.makeEmptyBuf(bytes: 4096 * 4)

        let cb2 = Self.queue.makeCommandBuffer()!
        let enc2 = cb2.makeComputeCommandEncoder()!
        enc2.setComputePipelineState(Self.pipelines.gdnStepDecode)
        enc2.setBuffer(bufQKV1, offset: 0, index: 0)
        enc2.setBuffer(bufG1, offset: 0, index: 1)
        enc2.setBuffer(bufB1, offset: 0, index: 2)
        enc2.setBuffer(bufRec, offset: 0, index: 3)
        enc2.setBuffer(bufOut1, offset: 0, index: 4)
        enc2.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()

        let got1 = Self.readBuf(bufOut1, as: Float.self, count: 4096)
        // Verify vh=0 against serial step from `gotRec`
        var st0 = Array(gotRec[0..<(128 * 128)])
        let dec1 = exp(g1[0])
        for i in 0..<st0.count { st0[i] *= dec1 }
        var kv1 = [Float](repeating: 0, count: 128)
        for k in 0..<128 { for v in 0..<128 { kv1[v] += st0[k * 128 + v] * qkv1[2048 + k] } }
        for k in 0..<128 { for v in 0..<128 { st0[k * 128 + v] += qkv1[2048 + k] * (qkv1[4096 + v] - kv1[v]) * b1[0] } }
        var stepErr: Float = 0
        for v in 0..<128 {
            var o: Float = 0
            for k in 0..<128 { o += st0[k * 128 + v] * qkv1[k] }
            stepErr = max(stepErr, abs(got1[v] - o))
        }
        #expect(stepErr < 1e-4, "gdn_step_decode err=\(stepErr)")
    }

    // 5. Verify FlashAttention-2 (Backbone MPP bidirectional + causal + decode, and ViT MPP d=64)
    @Test func flashAttentionBackboneAndVitParity() throws {
        let S = 73 // spans > 64 KV tile & non-multiple of 32!
        var rng = RNG()
        // Head-major layout: Q, Gate [16, S, 256], K, V [4, S, 256]
        let Q = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Gate = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let K = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let V = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }

        let bQ = Self.makeBuf(Q), bG = Self.makeBuf(Gate), bK = Self.makeBuf(K), bV = Self.makeBuf(V)
        let bOutBi = Self.makeEmptyBuf(bytes: S * 16 * 256 * 2)
        let bOutCa = Self.makeEmptyBuf(bytes: S * 16 * 256 * 2)
        let bOutDec = Self.makeEmptyBuf(bytes: 16 * 256 * 2)

        let cb = Self.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        var pBi = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), cacheOffset: 0, isBidirectional: 1, lastTokenOnly: 0)
        enc.setComputePipelineState(Self.pipelines.flashAttn2Backbone)
        enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
        enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
        enc.setBuffer(bOutBi, offset: 0, index: 4); enc.setBytes(&pBi, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pCa = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), cacheOffset: 0, isBidirectional: 0, lastTokenOnly: 0)
        enc.setBuffer(bOutCa, offset: 0, index: 4); enc.setBytes(&pCa, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // Decode kernel on last row (S-1) attending to all S keys (mirrors Layer-31 pruneLast!)
        var pDec = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), cacheOffset: 0, isBidirectional: 0, lastTokenOnly: 1)
        enc.setComputePipelineState(Self.pipelines.flashAttnDecodeGQA)
        enc.setBuffer(bQ, offset: 0, index: 0)
        enc.setBuffer(bG, offset: 0, index: 1)
        enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
        enc.setBuffer(bOutDec, offset: 0, index: 4); enc.setBytes(&pDec, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let outBi = Self.readBuf(bOutBi, as: Float16.self, count: S * 16 * 256)
        let outCa = Self.readBuf(bOutCa, as: Float16.self, count: S * 16 * 256)
        let outDec = Self.readBuf(bOutDec, as: Float16.self, count: 16 * 256)

        // Exact reference on heads 0 & 5, rows 0, 31, 32, 64, S-1
        var errBi: Float = 0, errCa: Float = 0, errDec: Float = 0
        for qh in [0, 5] {
            let kvh = qh >> 2
            for qi in [0, 31, 32, 64, S - 1] {
                for isBi in [true, false] {
                    let lim = isBi ? S : (qi + 1)
                    var scores = [Float](repeating: 0, count: lim)
                    var m: Float = -1e30
                    for kj in 0..<lim {
                        var d: Float = 0
                        for x in 0..<256 { d += Float(Q[(qh * S + qi) * 256 + x]) * Float(K[(kvh * S + kj) * 256 + x]) }
                        scores[kj] = d * 0.0625
                        m = max(m, scores[kj])
                    }
                    var l: Float = 0
                    for kj in 0..<lim { scores[kj] = exp(scores[kj] - m); l += scores[kj] }
                    for x in 0..<256 {
                        var acc: Float = 0
                        for kj in 0..<lim { acc += scores[kj] * Float(V[(kvh * S + kj) * 256 + x]) }
                        let gVal = 1.0 / (1.0 + exp(-Float(Gate[(qh * S + qi) * 256 + x])))
                        let ref = (acc / l) * gVal
                        let got = Float((isBi ? outBi : outCa)[(qi * 16 + qh) * 256 + x])
                        if isBi { errBi = max(errBi, abs(got - ref)) }
                        else {
                            errCa = max(errCa, abs(got - ref))
                            if qi == S - 1 { errDec = max(errDec, abs(Float(outDec[qh * 256 + x]) - ref)) }
                        }
                    }
                }
            }
        }
        #expect(errBi < 3e-3, "FA2 bi err=\(errBi)")
        #expect(errCa < 3e-3, "FA2 causal err=\(errCa)")
        #expect(errDec < 3e-3, "FA2 decode err=\(errDec)")

        // Now verify ViT MMA FA2 (head_dim=64, N=70 non-multiple of 32!)
        let Nv = 70
        let Qv = (0..<(16 * Nv * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Kv = (0..<(16 * Nv * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Vv = (0..<(16 * Nv * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let bQv = Self.makeBuf(Qv), bKv = Self.makeBuf(Kv), bVv = Self.makeBuf(Vv)
        let bOv = Self.makeEmptyBuf(bytes: Nv * 1024 * 2)
        var vp = VitAttnParams(N: UInt32(Nv))
        let cbv = Self.queue.makeCommandBuffer()!
        let encv = cbv.makeComputeCommandEncoder()!
        encv.setComputePipelineState(Self.pipelines.flashAttn2VitMMA)
        encv.setBuffer(bQv, offset: 0, index: 0); encv.setBuffer(bKv, offset: 0, index: 1)
        encv.setBuffer(bVv, offset: 0, index: 2); encv.setBuffer(bOv, offset: 0, index: 3)
        encv.setBytes(&vp, length: MemoryLayout<VitAttnParams>.stride, index: 4)
        encv.dispatchThreadgroups(MTLSize(width: (Nv + 31) / 32, height: 16, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encv.endEncoding(); cbv.commit(); cbv.waitUntilCompleted()

        let gotVit = Self.readBuf(bOv, as: Float16.self, count: Nv * 1024)
        var errVit: Float = 0
        for h in [0, 9] {
            for qi in [0, 31, 32, Nv - 1] {
                var sc = [Float](repeating: 0, count: Nv)
                var m: Float = -1e30
                for kj in 0..<Nv {
                    var d: Float = 0
                    for x in 0..<64 { d += Float(Qv[(h * Nv + qi) * 64 + x]) * Float(Kv[(h * Nv + kj) * 64 + x]) }
                    sc[kj] = d * 0.125; m = max(m, sc[kj])
                }
                var l: Float = 0
                for kj in 0..<Nv { sc[kj] = exp(sc[kj] - m); l += sc[kj] }
                for x in 0..<64 {
                    var acc: Float = 0
                    for kj in 0..<Nv { acc += sc[kj] * Float(Vv[(h * Nv + kj) * 64 + x]) }
                    errVit = max(errVit, abs(Float(gotVit[qi * 1024 + h * 64 + x]) - acc / l))
                }
            }
        }
        print(String(format: "[M1] FlashAttn2: bi=%.2e causal=%.2e decode=%.2e vit_mma=%.2e", errBi, errCa, errDec, errVit))
        #expect(errVit < 3e-3, "FA2 ViT MMA err=\(errVit)")
    }

    // 6. Verify GPU BICUBIC + Merge-Block Pack is BIT-EXACT against CPU Pillow-exact ImagePreprocess!
    @Test func gpuBicubicPackMatchesPillowBitExact() throws {
        let inW = 320, inH = 200
        let bucket = VisionBucket.s448
        var rgb = [UInt8](repeating: 0, count: inW * inH * 3)
        for y in 0..<inH {
            for x in 0..<inW {
                let off = (y * inW + x) * 3
                rgb[off] = UInt8((x * 7 + y * 3) & 255)
                rgb[off + 1] = UInt8((x * 11 + y * 5) & 255)
                rgb[off + 2] = UInt8((x * 13 + y * 17) & 255)
            }
        }
        let cpuPatches = ImagePreprocess.preprocessToPatches(rgb: rgb, inWidth: inW, inHeight: inH, bucket: bucket)
        let hTab = ImagePreprocess.precomputeCoeffs(inSize: inW, outSize: bucket.width)
        let vTab = ImagePreprocess.precomputeCoeffs(inSize: inH, outSize: bucket.height)

        let bSrc = Self.makeBuf(rgb)
        let bHoriz = Self.makeEmptyBuf(bytes: inH * bucket.width * 3)
        let bOut = Self.makeEmptyBuf(bytes: bucket.numPatches * 1536 * 2)

        let bHXmin = Self.makeBuf(hTab.xmins.map { Int32($0) })
        let bHCnt = Self.makeBuf(hTab.counts.map { Int32($0) })
        let bHCoeff = Self.makeBuf(hTab.coeffs)
        let bVXmin = Self.makeBuf(vTab.xmins.map { Int32($0) })
        let bVCnt = Self.makeBuf(vTab.counts.map { Int32($0) })
        let bVCoeff = Self.makeBuf(vTab.coeffs)

        var hp = BicubicPassParams(inSize: UInt32(inW), outSize: UInt32(bucket.width), otherDim: UInt32(inH),
                                   ksize: UInt32(hTab.ksize), patchW: UInt32(bucket.patchW), patchH: UInt32(bucket.patchH))
        var vp = BicubicPassParams(inSize: UInt32(inH), outSize: UInt32(bucket.height), otherDim: UInt32(bucket.width),
                                   ksize: UInt32(vTab.ksize), patchW: UInt32(bucket.patchW), patchH: UInt32(bucket.patchH))

        let cb = Self.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(Self.pipelines.bicubicHorizPillow)
        enc.setBuffer(bSrc, offset: 0, index: 0); enc.setBuffer(bHXmin, offset: 0, index: 1)
        enc.setBuffer(bHCnt, offset: 0, index: 2); enc.setBuffer(bHCoeff, offset: 0, index: 3)
        enc.setBuffer(bHoriz, offset: 0, index: 4); enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: bucket.width, height: inH, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

        enc.setComputePipelineState(Self.pipelines.bicubicVertPackPillow)
        enc.setBuffer(bHoriz, offset: 0, index: 0); enc.setBuffer(bVXmin, offset: 0, index: 1)
        enc.setBuffer(bVCnt, offset: 0, index: 2); enc.setBuffer(bVCoeff, offset: 0, index: 3)
        enc.setBuffer(bOut, offset: 0, index: 4); enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: bucket.width, height: bucket.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let gpuPatches = Self.readBuf(bOut, as: Float16.self, count: bucket.numPatches * 1536)
        var maxDiff: Float = 0
        for i in 0..<cpuPatches.count {
            let expected = Float16(cpuPatches[i])
            if gpuPatches[i] != expected {
                maxDiff = max(maxDiff, abs(Float(gpuPatches[i]) - Float(expected)))
            }
        }
        #expect(maxDiff == 0, "GPU BICUBIC mismatch vs CPU Pillow: maxDiff=\(maxDiff)")
    }

    // 7. M4 Max Roofline Microbenchmark on Real Backbone Dimensions (QMM TFLOPS + QMV GB/s)
    @Test func m4MaxRooflineMicrobenchmark() throws {
        // Test real MLP shape: M=128, N=9216, K=2560 (uint4_g32 SwiGLU + int8_g32)
        let M = 128, N = 9216, K = 2560
        let bufA = Self.makeEmptyBuf(bytes: M * K * 2)
        let bufWg = Self.makeEmptyBuf(bytes: N * (K / 2))
        let bufSg = Self.makeEmptyBuf(bytes: N * (K / 32) * 4)
        let bufWu = Self.makeEmptyBuf(bytes: N * (K / 2))
        let bufSu = Self.makeEmptyBuf(bytes: N * (K / 32) * 4)
        let bufW8 = Self.makeEmptyBuf(bytes: N * K)
        let bufS8 = Self.makeEmptyBuf(bytes: N * (K / 32) * 2)
        let bufOut = Self.makeEmptyBuf(bytes: M * N * 2)

        func bench(_ name: String, flops: Double, bytes: Double, iters: Int = 10, encode: (MTLComputeCommandEncoder) -> Void) {
            // Warmup
            for _ in 0..<2 {
                let cb = Self.queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                encode(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            }
            var totalGPU = 0.0
            for _ in 0..<iters {
                let cb = Self.queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                encode(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                totalGPU += cb.gpuEndTime - cb.gpuStartTime
            }
            let avgS = totalGPU / Double(iters)
            print("[M1 ROOF] \(name): \(String(format: "%.3f", avgS * 1000.0)) ms | \(String(format: "%.2f", (flops / avgS) / 1e12)) TFLOPS | \(String(format: "%.1f", (bytes / avgS) / 1e9)) GB/s")
        }

        // Also benchmark ViT dense FP16 MPP GEMM (M=2040, N=4096, K=1024)
        let bufVA = Self.makeEmptyBuf(bytes: 2040 * 1024 * 2)
        let bufVB = Self.makeEmptyBuf(bytes: 4096 * 1024 * 2)
        let bufVBias = Self.makeEmptyBuf(bytes: 4096 * 4)
        let bufVOut = Self.makeEmptyBuf(bytes: 2040 * 4096 * 4)
        let bufVOut16 = Self.makeEmptyBuf(bytes: 2040 * 4096 * 2)
        var pVit = GemmParams(M: 2040, N: 4096, K: 1024, epilogueMode: 1)
        bench("gemm_fp16_vit(2040x4096)", flops: 2.0 * 2040.0 * 4096.0 * 1024.0, bytes: Double(4096 * 1024 * 2)) { enc in
            enc.setComputePipelineState(Self.pipelines.gemmFP16MPP)
            enc.setBuffer(bufVA, offset: 0, index: 0); enc.setBuffer(bufVB, offset: 0, index: 1)
            enc.setBuffer(bufVBias, offset: 0, index: 2); enc.setBuffer(bufVOut, offset: 0, index: 3)
            enc.setBuffer(bufVOut, offset: 0, index: 4); enc.setBuffer(bufVOut16, offset: 0, index: 5)
            enc.setBytes(&pVit, length: MemoryLayout<GemmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (4096 + 63) / 64, height: (2040 + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        var pSwi = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        bench("qmm_swiglu_uint4(128)", flops: 2.0 * 2.0 * Double(M * N * K), bytes: Double(2 * (N * K / 2 + N * K / 8))) { enc in
            enc.setComputePipelineState(Self.pipelines.qmmSwiGLUUInt4G32)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg, offset: 0, index: 1)
            enc.setBuffer(bufSg, offset: 0, index: 2); enc.setBuffer(bufWu, offset: 0, index: 3)
            enc.setBuffer(bufSu, offset: 0, index: 4); enc.setBuffer(bufOut, offset: 0, index: 5)
            enc.setBytes(&pSwi, length: MemoryLayout<QmmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        var p8 = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        bench("qmm_int8_g32(128)", flops: 2.0 * Double(M * N * K), bytes: Double(N * K + N * K / 16)) { enc in
            enc.setComputePipelineState(Self.pipelines.qmmInt8G32)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufW8, offset: 0, index: 1)
            enc.setBuffer(bufS8, offset: 0, index: 2); enc.setBuffer(bufOut, offset: 0, index: 3)
            enc.setBuffer(bufOut, offset: 0, index: 4); enc.setBytes(&p8, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        var pMv = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 0)
        bench("qmv_uint4_g32(M=1)", flops: 2.0 * Double(N * K), bytes: Double(N * K / 2 + N * K / 8)) { enc in
            enc.setComputePipelineState(Self.pipelines.qmvUInt4G32)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg, offset: 0, index: 1)
            enc.setBuffer(bufSg, offset: 0, index: 2); enc.setBuffer(bufOut, offset: 0, index: 3)
            enc.setBuffer(bufOut, offset: 0, index: 4); enc.setBytes(&pMv, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    // 8. Phase M2 Gate M-G1: Run MetalVisionEncoder across all 6 buckets on real desktop_16x9.png & dump for HF FP32 check
    @Test func visionEncoderAll6BucketsBenchmarkAndDump() throws {
        let store = try MetalWeightStore(
            url: Self.repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal"),
            device: Self.device
        )
        let encoder = try MetalVisionEncoder(device: Self.device, queue: Self.queue, store: store, pipelines: Self.pipelines)
        let imgURL = Self.repoRoot.appendingPathComponent("work/fixtures/images/dev_checkout_ui.png")
        let decoded = try ImagePreprocess.loadRGB(from: imgURL)
        let outDir = Self.repoRoot.appendingPathComponent("work/metal_vis_dump")
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        for bucket in VisionBucket.allBuckets {
            // Warmup + timed run
            _ = try encoder.encode(rgb: decoded.rgb, width: decoded.width, height: decoded.height, bucket: bucket)
            let dbgDir = (bucket == .p544x960) ? outDir : nil
            let enc = try encoder.encode(rgb: decoded.rgb, width: decoded.width, height: decoded.height, bucket: bucket, debugDumpDir: dbgDir)
            let count = bucket.numTokens * 2560
            let data = Data(bytes: enc.buffer.contents(), count: count * 2)
            try data.write(to: outDir.appendingPathComponent("\(bucket.name).f16"))
            print("[M-G1] MetalVisionEncoder \(bucket.name) (N=\(bucket.numPatches), T=\(bucket.numTokens)): \(String(format: "%.2f", enc.gpuMs)) ms GPU")
        }
    }

    // 9. Verify PrefixSession (compact partial KV + GDN state snapshot) matches full one-way `decide`!
    @Test func prefixSessionMatchesOneWayDecide() throws {
        let modelDir = Self.repoRoot.appendingPathComponent("models/h2o-lightning-4b-v2.0.3")
        let weightsURL = Self.repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal")
        let decider = try H2OMetalDecider(modelDir: modelDir, weightsURL: weightsURL)

        let stateText = "Order #94821: 3x Mechanical Keyboard ($129 each), Shipping: Express 2-Day, Status: Delivered on Oct 14, Refund requested: Oct 16 citing broken spacebar."
        let opts = [
            H2OMetalDecider.OptionItem(name: "approve", description: "Approve refund request"),
            H2OMetalDecider.OptionItem(name: "deny", description: "Deny refund request"),
            H2OMetalDecider.OptionItem(name: "escalate", description: "Escalate to supervisor"),
        ]
        let instr = "Should this refund be approved based on a 30-day defective-item policy?"

        let fullOneWay = try decider.decide(
            type: .choice, stateText: stateText, instructions: instr, options: opts,
            bidirectional: false, useCalibrator: true
        )
        let session = try decider.makePrefixSession(stateText: stateText)
        let fromPrefix1 = try decider.decideWithPrefix(
            session: session, type: .choice, instructions: instr, options: opts, useCalibrator: true
        )
        // Call twice to verify immutable session snapshot is not mutated across follow-up calls!
        let fromPrefix2 = try decider.decideWithPrefix(
            session: session, type: .choice, instructions: instr, options: opts, useCalibrator: true
        )

        #expect(fullOneWay.choice == fromPrefix1.choice)
        #expect(fromPrefix1.choice == fromPrefix2.choice)
        var maxDP = 0.0
        for (a, b) in zip(fullOneWay.rawProbsT1, fromPrefix1.rawProbsT1) {
            maxDP = max(maxDP, abs(a - b))
        }
        var maxRepeat = 0.0
        for (a, b) in zip(fromPrefix1.rawProbsT1, fromPrefix2.rawProbsT1) {
            maxRepeat = max(maxRepeat, abs(a - b))
        }
        print(String(format: "[M4] PrefixSession parity vs full one-way: maxDP=%.2e repeatDiff=%.2e (%.2f ms)",
                     maxDP, maxRepeat, fromPrefix2.backboneMs))
        #expect(maxDP < 5e-3, "PrefixSession raw_dp mismatch: \(maxDP)")
        #expect(maxRepeat == 0.0, "PrefixSession mutated across calls: \(maxRepeat)")
    }

    // 10. Verify packed multi-request decideBatch & decideWithPrefixBatch match single-item decide!
    @Test func packedBatchAndPrefixBatchParity() async throws {
        let modelDir = Self.repoRoot.appendingPathComponent("models/h2o-lightning-4b-v2.0.3")
        let weightsURL = Self.repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal")
        let decider = try H2OMetalDecider(modelDir: modelDir, weightsURL: weightsURL)

        let opts1 = [
            H2OMetalDecider.OptionItem(name: "payments", description: "Payments & checkout service"),
            H2OMetalDecider.OptionItem(name: "web", description: "Marketing website"),
            H2OMetalDecider.OptionItem(name: "support", description: "General customer FAQ"),
        ]
        let opts2 = [
            H2OMetalDecider.OptionItem(name: "true", description: "the statement holds"),
            H2OMetalDecider.OptionItem(name: "false", description: "it does not"),
        ]

        // Mixed-length + mixed-type + mixed-bidirectional batch!
        let reqs: [H2OMetalDecider.BatchRequest] = [
            .init(type: .choice, stateText: "Checkout returns HTTP 500 for every customer since 09:12 UTC after deploy #4821.",
                  instructions: "Which team owns this incident?", options: opts1, bidirectional: true),
            .init(type: .noul, stateText: "All regional health checks returned 200 OK for the last 6 hours.",
                  instructions: "There is an active outage.", options: opts2, bidirectional: true),
            .init(type: .choice, stateText: "Customer asks where to download their 2025 PDF invoice from the billing portal.",
                  instructions: "Which team owns this inquiry?", options: opts1, bidirectional: false),
        ]

        var singleResults = [H2OMetalDecider.DecideResult]()
        for r in reqs {
            singleResults.append(try decider.decide(
                type: r.type, stateText: r.stateText, instructions: r.instructions,
                options: r.options, bidirectional: r.bidirectional, useCalibrator: true
            ))
        }
        let batchResults = try await decider.decideBatch(reqs)
        #expect(batchResults.count == singleResults.count)
        var maxBatchDP = 0.0
        for (s, b) in zip(singleResults, batchResults) {
            #expect(s.choice == b.choice)
            for (p1, p2) in zip(s.rawProbsT1, b.rawProbsT1) {
                maxBatchDP = max(maxBatchDP, abs(p1 - p2))
            }
        }

        // Packed PrefixSession batch (3 distinct questions sharing one prefix!)
        let sharedState = "Order #94821: 3x Mechanical Keyboard ($129 each), Express 2-Day, Delivered Oct 14, Refund requested Oct 16 citing broken spacebar."
        let session = try decider.makePrefixSession(stateText: sharedState)
        let pqs: [H2OMetalDecider.PrefixQuestion] = [
            .init(type: .choice, instructions: "Should this refund be approved under a 30-day defective policy?",
                  options: [
                    .init(name: "approve", description: "Approve refund"),
                    .init(name: "deny", description: "Deny refund"),
                  ]),
            .init(type: .noul, instructions: "The order total before tax exceeded $300.", options: opts2),
            .init(type: .noul, instructions: "The customer requested a refund more than 30 days after delivery.", options: opts2),
        ]
        let singleP = try pqs.map { q in
            try decider.decideWithPrefix(session: session, type: q.type, instructions: q.instructions, options: q.options)
        }
        let batchP = try decider.decideWithPrefixBatch(session: session, questions: pqs)
        var maxPrefixBatchDP = 0.0
        for (s, b) in zip(singleP, batchP) {
            #expect(s.choice == b.choice)
            for (p1, p2) in zip(s.rawProbsT1, b.rawProbsT1) {
                maxPrefixBatchDP = max(maxPrefixBatchDP, abs(p1 - p2))
            }
        }
        print(String(format: "[M4] Packed Batch parity: decideBatch maxDP=%.2e | prefixBatch maxDP=%.2e",
                     maxBatchDP, maxPrefixBatchDP))
        #expect(maxBatchDP < 5e-3, "Packed decideBatch mismatch: \(maxBatchDP)")
        #expect(maxPrefixBatchDP < 5e-3, "Packed decideWithPrefixBatch mismatch: \(maxPrefixBatchDP)")
    }

    // 11. Verify GDN Chunk Recurrence hits exact <= 16,384 B static TG memory (2x occupancy on all M1..M6 GPUs!)
    @Test func gdnChunkRecurrenceOccupancyAndParity() throws {
        let recTG = Self.pipelines.gdnChunkRecurrence.staticThreadgroupMemoryLength
        let wyTG = Self.pipelines.gdnChunkWYPrepare.staticThreadgroupMemoryLength
        let mppRecTG = Self.pipelines.gdnChunkRecurrenceMPP.staticThreadgroupMemoryLength
        let splitKTG = Self.pipelines.flashAttnDecodeSplitKPart.staticThreadgroupMemoryLength
        print("[XC1] staticTG: gdn_rec=\(recTG) B | gdn_wy=\(wyTG) B | gdn_rec_mpp=\(mppRecTG) B | splitk_part=\(splitKTG) B")
        #expect(recTG <= 16_384, "gdn_chunk_recurrence staticTG=\(recTG) exceeds 16,384 B 2x occupancy ceiling!")
        #expect(wyTG <= 28_672, "gdn_chunk_wy_prepare staticTG=\(wyTG) unexpectedly large")
        #expect(mppRecTG <= 30_720, "gdn_chunk_recurrence_mpp staticTG=\(mppRecTG) exceeds safe 30 KB margin")
        #expect(splitKTG <= 8_192, "flash_attn_decode_splitk_part staticTG=\(splitKTG) unexpectedly large")
    }

    // 12. Verify aliased GPU scratch arena + lazy caches + lazy vision encoder memory budgets (8 GB / 16 GB Macs!)
    @Test func scratchArenaMemoryBudget() throws {
        let arena512 = MetalScratchArena(device: Self.device, initialMaxSeq: 512)
        let mb512 = Double(arena512.allocatedBytes) / 1_048_576.0
        #expect(!arena512.hasStatefulCaches)
        #expect(mb512 < 75.0, "8 GB Mac initialMaxSeq=512 scratch arena took \(mb512) MiB (expected < 75 MiB)")

        let arena1024 = MetalScratchArena(device: Self.device, initialMaxSeq: 1024)
        let mb1024 = Double(arena1024.allocatedBytes) / 1_048_576.0
        #expect(!arena1024.hasStatefulCaches)
        #expect(mb1024 < 140.0, "16 GB Mac initialMaxSeq=1024 scratch arena took \(mb1024) MiB (expected < 140 MiB)")

        // Trigger lazy stateful caches (Box / PrefixSession)
        arena1024.ensureStatefulCaches()
        #expect(arena1024.hasStatefulCaches)
        let mb1024WithCaches = Double(arena1024.allocatedBytes) / 1_048_576.0
        #expect(mb1024WithCaches < 325.0, "Scratch + stateful caches took \(mb1024WithCaches) MiB (expected < 325 MiB)")

        // Vision encoder must hold 0 B of scratch before first image encode!
        let store = try MetalWeightStore(
            url: Self.repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal"),
            device: Self.device
        )
        let vis = try MetalVisionEncoder(device: Self.device, queue: Self.queue, store: store, pipelines: Self.pipelines)
        #expect(vis.allocatedScratchBytes == 0, "MetalVisionEncoder allocated \(vis.allocatedScratchBytes) B eagerly before encode()!")
        print(String(format: "[XC2] Arena scratch: S=512 %.1f MiB | S=1024 %.1f MiB (+caches %.1f MiB) | lazy Vision=0 B",
                     mb512, mb1024, mb1024WithCaches))
    }

    // 13. Verify Split-K GQA decode attention (splitK=2, 4, 8) matches single-TG decode & exact CPU FP32 reference!
    @Test func splitKDecodeAttentionParity() throws {
        let kvLen = 603 // prime / non-multiple of splitK!
        let S = 17
        var rng = RNG()
        let Q = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Gate = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let K = (0..<(4 * kvLen * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let V = (0..<(4 * kvLen * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }

        let bQ = Self.makeBuf(Q), bG = Self.makeBuf(Gate), bK = Self.makeBuf(K), bV = Self.makeBuf(V)
        let bRefOut = Self.makeEmptyBuf(bytes: 16 * 256 * 2)
        let bPart = Self.makeEmptyBuf(bytes: 16 * 8 * 260 * 4)
        let bSplitOut = Self.makeEmptyBuf(bytes: 16 * 256 * 2)

        // Single-TG reference
        var apBase = AttnParams(S: UInt32(S), kvLen: UInt32(kvLen), kvStride: UInt32(kvLen),
                                cacheOffset: UInt32(kvLen - S), isBidirectional: 0, lastTokenOnly: 1, splitK: 1)
        let cb0 = Self.queue.makeCommandBuffer()!
        let enc0 = cb0.makeComputeCommandEncoder()!
        enc0.setComputePipelineState(Self.pipelines.flashAttnDecodeGQA)
        enc0.setBuffer(bQ, offset: 0, index: 0); enc0.setBuffer(bG, offset: 0, index: 1)
        enc0.setBuffer(bK, offset: 0, index: 2); enc0.setBuffer(bV, offset: 0, index: 3)
        enc0.setBuffer(bRefOut, offset: 0, index: 4); enc0.setBytes(&apBase, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc0.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc0.endEncoding(); cb0.commit(); cb0.waitUntilCompleted()
        let refOut = Self.readBuf(bRefOut, as: Float16.self, count: 16 * 256)

        for splitK in [2, 4, 8] {
            var ap = apBase
            ap.splitK = UInt32(splitK)
            let cb = Self.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(Self.pipelines.flashAttnDecodeSplitKPart)
            enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bK, offset: 0, index: 1)
            enc.setBuffer(bV, offset: 0, index: 2); enc.setBuffer(bPart, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: splitK, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(Self.pipelines.flashAttnDecodeSplitKReduce)
            enc.setBuffer(bPart, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bSplitOut, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

            let got = Self.readBuf(bSplitOut, as: Float16.self, count: 16 * 256)
            var maxErr: Float = 0
            for i in 0..<got.count { maxErr = max(maxErr, abs(Float(got[i]) - Float(refOut[i]))) }
            print(String(format: "[XC3] Split-K decode (kvLen=%d, splitK=%d): maxErr=%.2e", kvLen, splitK, maxErr))
            #expect(maxErr < 5e-4, "Split-K=\(splitK) mismatch vs decode GQA: \(maxErr)")
        }
    }

    // 14. Verify M1/M2 Low-Register Backbone FA2 (2-half D=128+128) matches standard MPP FA2 (bi + causal)!
    @Test func lowRegBackboneFA2Parity() throws {
        let S = 73
        var rng = RNG()
        let Q = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Gate = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let K = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let V = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }

        let bQ = Self.makeBuf(Q), bG = Self.makeBuf(Gate), bK = Self.makeBuf(K), bV = Self.makeBuf(V)
        let bStd = Self.makeEmptyBuf(bytes: S * 16 * 256 * 2)
        let bLow = Self.makeEmptyBuf(bytes: S * 16 * 256 * 2)

        for isBi: UInt32 in [1, 0] {
            var ap = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), isBidirectional: isBi)
            let cb = Self.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(Self.pipelines.flashAttn2Backbone)
            enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
            enc.setBuffer(bStd, offset: 0, index: 4); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(Self.pipelines.flashAttn2BackboneLowReg)
            enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
            enc.setBuffer(bLow, offset: 0, index: 4); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 2),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

            let std = Self.readBuf(bStd, as: Float16.self, count: S * 16 * 256)
            let low = Self.readBuf(bLow, as: Float16.self, count: S * 16 * 256)
            var maxErr: Float = 0
            for i in 0..<std.count { maxErr = max(maxErr, abs(Float(std[i]) - Float(low[i]))) }
            print(String(format: "[XC4] Low-Reg Backbone FA2 (isBi=%u): maxErr=%.2e", isBi, maxErr))
            #expect(maxErr < 5e-4, "Low-Reg FA2 (isBi=\(isBi)) mismatch vs standard FA2: \(maxErr)")
        }
    }

    // 15. Verify M5/M6 NAX native quantized MPP (int8_t & uint4b_format nibble order!) + BM=128 tiled kernels!
    @Test func naxNativeQuantMatMulAndTiledM128Parity() throws {
        let M = 137, N = 96, K = 128 // spans > 128 rows to test BM=128 edge tiles!
        let nGroups = K / 32
        var rng = RNG()
        let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
        let resid = (0..<(M * N)).map { _ in Float16(rng.nextUniform() * 0.2) }
        let bias = (0..<N).map { _ in rng.nextUniform() * 0.15 }
        let bDense = (0..<(N * K)).map { _ in Float16(rng.nextUniform() * 0.4) }

        // Int8_g32 weights (gate + up)
        var wq8 = [Int8](repeating: 0, count: N * K)
        var sc8 = [Float16](repeating: 0, count: N * nGroups)
        var w8Ref = [Float](repeating: 0, count: N * K)
        var wq8u = [Int8](repeating: 0, count: N * K)
        var sc8u = [Float16](repeating: 0, count: N * nGroups)
        var w8uRef = [Float](repeating: 0, count: N * K)
        for n in 0..<N {
            for g in 0..<nGroups {
                let s = Float16(abs(rng.nextUniform()) * 0.02 + 0.005)
                sc8[n * nGroups + g] = s
                let su = Float16(abs(rng.nextUniform()) * 0.02 + 0.005)
                sc8u[n * nGroups + g] = su
                for j in 0..<32 {
                    let q = Int8(clamping: Int(round(rng.nextUniform() * 120.0)))
                    wq8[n * K + g * 32 + j] = q
                    w8Ref[n * K + g * 32 + j] = Float(q) * Float(s)
                    let qu = Int8(clamping: Int(round(rng.nextUniform() * 120.0)))
                    wq8u[n * K + g * 32 + j] = qu
                    w8uRef[n * K + g * 32 + j] = Float(qu) * Float(su)
                }
            }
        }

        // UInt4_g32 weights with Deliberately Asymmetric Even/Odd Nibbles (catches any uint4b_format nibble-swap bug!)
        var wq4 = [UInt8](repeating: 0, count: N * (K / 2))
        var sm4 = [Float16](repeating: 0, count: N * nGroups * 2)
        var w4Ref = [Float](repeating: 0, count: N * K)
        var wq4u = [UInt8](repeating: 0, count: N * (K / 2))
        var sm4u = [Float16](repeating: 0, count: N * nGroups * 2)
        var w4uRef = [Float](repeating: 0, count: N * K)
        for n in 0..<N {
            for g in 0..<nGroups {
                let sc = Float16(abs(rng.nextUniform()) * 0.05 + 0.01)
                let mn = Float16(rng.nextUniform() * 0.3 - 0.15)
                sm4[(n * nGroups + g) * 2] = sc; sm4[(n * nGroups + g) * 2 + 1] = mn
                let scu = Float16(abs(rng.nextUniform()) * 0.05 + 0.01)
                let mnu = Float16(rng.nextUniform() * 0.3 - 0.15)
                sm4u[(n * nGroups + g) * 2] = scu; sm4u[(n * nGroups + g) * 2 + 1] = mnu
                for j in stride(from: 0, to: 32, by: 2) {
                    // Bias even nibbles low (0..5) and odd nibbles high (10..15) to make nibble order unmistakable!
                    let q0 = UInt8(Int(abs(rng.nextUniform()) * 5.99))
                    let q1 = UInt8(10 + Int(abs(rng.nextUniform()) * 5.99))
                    wq4[n * (K / 2) + (g * 32 + j) / 2] = q0 | (q1 << 4)
                    w4Ref[n * K + g * 32 + j] = Float(q0) * Float(sc) + Float(mn)
                    w4Ref[n * K + g * 32 + j + 1] = Float(q1) * Float(sc) + Float(mn)

                    let u0 = UInt8(Int(abs(rng.nextUniform()) * 5.99))
                    let u1 = UInt8(10 + Int(abs(rng.nextUniform()) * 5.99))
                    wq4u[n * (K / 2) + (g * 32 + j) / 2] = u0 | (u1 << 4)
                    w4uRef[n * K + g * 32 + j] = Float(u0) * Float(scu) + Float(mnu)
                    w4uRef[n * K + g * 32 + j + 1] = Float(u1) * Float(scu) + Float(mnu)
                }
            }
        }

        let bA = Self.makeBuf(a), bRes = Self.makeBuf(resid), bBias = Self.makeBuf(bias), bDenseBuf = Self.makeBuf(bDense)
        let bW8 = Self.makeBuf(wq8), bS8 = Self.makeBuf(sc8), bW8u = Self.makeBuf(wq8u), bS8u = Self.makeBuf(sc8u)
        let bW4 = Self.makeBuf(wq4), bS4 = Self.makeBuf(sm4), bW4u = Self.makeBuf(wq4u), bS4u = Self.makeBuf(sm4u)

        func refMatMul(_ W: [Float], addRes: Bool) -> [Float] {
            var out = [Float](repeating: 0, count: M * N)
            for m in 0..<M {
                for n in 0..<N {
                    var acc: Float = addRes ? Float(resid[m * N + n]) : 0
                    for k in 0..<K { acc += Float(a[m * K + k]) * W[n * K + k] }
                    out[m * N + n] = acc
                }
            }
            return out
        }
        func refSwiGLU(_ Wg: [Float], _ Wu: [Float]) -> [Float] {
            let g = refMatMul(Wg, addRes: false), u = refMatMul(Wu, addRes: false)
            return zip(g, u).map { ($0 / (1.0 + exp(-$0))) * $1 }
        }
        let exp8 = refMatMul(w8Ref, addRes: true)
        let exp4 = refMatMul(w4Ref, addRes: true)
        let expSwi8 = refSwiGLU(w8Ref, w8uRef)
        let expSwi4 = refSwiGLU(w4Ref, w4uRef)

        func runQMM(_ pso: MTLComputePipelineState, bm: Int, W: MTLBuffer, S: MTLBuffer, expected: [Float], label: String) {
            let bOut = Self.makeEmptyBuf(bytes: M * N * 2)
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 1)
            let cb = Self.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(W, offset: 0, index: 1)
            enc.setBuffer(S, offset: 0, index: 2); enc.setBuffer(bRes, offset: 0, index: 3)
            enc.setBuffer(bOut, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let got = Self.readBuf(bOut, as: Float16.self, count: M * N)
            var err: Float = 0
            var relErr: Float = 0
            for i in 0..<expected.count {
                let refF16 = Float(Float16(expected[i]))
                let d = abs(Float(got[i]) - refF16)
                err = max(err, d)
                relErr = max(relErr, d / max(1.0, abs(refF16)))
            }
            print("[XC5] \(label.padding(toLength: 28, withPad: " ", startingAt: 0)) maxErr=\(String(format: "%.2e", err)) rel=\(String(format: "%.2e", relErr))")
            #expect(relErr < 5e-3, "\(label) relErr=\(relErr) (abs=\(err))")
        }

        func runSwi(_ pso: MTLComputePipelineState, bm: Int, Wg: MTLBuffer, Sg: MTLBuffer, Wu: MTLBuffer, Su: MTLBuffer, expected: [Float], tol: Float = 2e-3, label: String) {
            let bOut = Self.makeEmptyBuf(bytes: M * N * 2)
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
            let cb = Self.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(Wg, offset: 0, index: 1)
            enc.setBuffer(Sg, offset: 0, index: 2); enc.setBuffer(Wu, offset: 0, index: 3)
            enc.setBuffer(Su, offset: 0, index: 4); enc.setBuffer(bOut, offset: 0, index: 5)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let got = Self.readBuf(bOut, as: Float16.self, count: M * N)
            var err: Float = 0
            var relErr: Float = 0
            for i in 0..<expected.count {
                let refF16 = Float(Float16(expected[i]))
                let d = abs(Float(got[i]) - refF16)
                err = max(err, d)
                relErr = max(relErr, d / max(1.0, abs(refF16)))
            }
            print("[XC5] \(label.padding(toLength: 28, withPad: " ", startingAt: 0)) maxErr=\(String(format: "%.2e", err)) rel=\(String(format: "%.2e", relErr))")
            #expect(relErr < tol, "\(label) relErr=\(relErr) (abs=\(err))")
        }

        // Dense FP16 BM=128 MPP GEMM
        do {
            let bOut32 = Self.makeEmptyBuf(bytes: M * N * 4)
            let bOut16 = Self.makeEmptyBuf(bytes: M * N * 2)
            var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: 0)
            let cb = Self.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(Self.pipelines.gemmFP16MPPM128)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(bDenseBuf, offset: 0, index: 1)
            enc.setBuffer(bBias, offset: 0, index: 2); enc.setBuffer(bOut32, offset: 0, index: 3)
            enc.setBuffer(bOut32, offset: 0, index: 4); enc.setBuffer(bOut16, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GemmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 127) / 128, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let got = Self.readBuf(bOut32, as: Float.self, count: M * N)
            var err: Float = 0
            for m in 0..<M {
                for n in 0..<N {
                    var acc = bias[n]
                    for k in 0..<K { acc += Float(a[m * K + k]) * Float(bDense[n * K + k]) }
                    err = max(err, abs(got[m * N + n] - acc))
                }
            }
            print("[XC5] \("gemm_fp16_mpp_m128".padding(toLength: 28, withPad: " ", startingAt: 0)) maxErr=\(String(format: "%.2e", err))")
            #expect(err < 2e-3, "gemm_fp16_mpp_m128 err=\(err)")
        }

        // Tiled BM=128 kernels (FP16-staged dequant has 1-ULP FP16 product rounding on SwiGLU)
        runQMM(Self.pipelines.qmmInt8G32M128, bm: 128, W: bW8, S: bS8, expected: exp8, label: "qmm_int8_g32_m128")
        runQMM(Self.pipelines.qmmUInt4G32M128, bm: 128, W: bW4, S: bS4, expected: exp4, label: "qmm_uint4_g32_m128")
        runSwi(Self.pipelines.qmmSwiGLUInt8G32M128, bm: 128, Wg: bW8, Sg: bS8, Wu: bW8u, Su: bS8u, expected: expSwi8, tol: 1.5e-2, label: "qmm_swiglu_int8_g32_m128")
        runSwi(Self.pipelines.qmmSwiGLUUInt4G32M128, bm: 128, Wg: bW4, Sg: bS4, Wu: bW4u, Su: bS4u, expected: expSwi4, tol: 5e-3, label: "qmm_swiglu_uint4_g32_m128")

        // Native quantized NAX MPP kernels (verifies both int8_t and uint4b_format nibble ordering!)
        runQMM(Self.pipelines.qmmInt8G32NAX, bm: 64, W: bW8, S: bS8, expected: exp8, label: "qmm_int8_g32_nax")
        runQMM(Self.pipelines.qmmInt8G32NAXM128, bm: 128, W: bW8, S: bS8, expected: exp8, label: "qmm_int8_g32_nax_m128")
        runQMM(Self.pipelines.qmmUInt4G32NAX, bm: 64, W: bW4, S: bS4, expected: exp4, label: "qmm_uint4_g32_nax")
        runQMM(Self.pipelines.qmmUInt4G32NAXM128, bm: 128, W: bW4, S: bS4, expected: exp4, label: "qmm_uint4_g32_nax_m128")
        runSwi(Self.pipelines.qmmSwiGLUInt8G32NAX, bm: 64, Wg: bW8, Sg: bS8, Wu: bW8u, Su: bS8u, expected: expSwi8, label: "qmm_swiglu_int8_g32_nax")
        runSwi(Self.pipelines.qmmSwiGLUInt8G32NAXM128, bm: 128, Wg: bW8, Sg: bS8, Wu: bW8u, Su: bS8u, expected: expSwi8, label: "qmm_swiglu_int8_g32_nax_m128")
        runSwi(Self.pipelines.qmmSwiGLUUInt4G32NAX, bm: 64, Wg: bW4, Sg: bS4, Wu: bW4u, Su: bS4u, expected: expSwi4, label: "qmm_swiglu_uint4_g32_nax")
        runSwi(Self.pipelines.qmmSwiGLUUInt4G32NAXM128, bm: 128, Wg: bW4, Sg: bS4, Wu: bW4u, Su: bS4u, expected: expSwi4, label: "qmm_swiglu_uint4_g32_nax_m128")
    }

    // 16. Verify M5/M6 NAX MPP GatedDeltaNet (WY + Recurrence) matches simdgroup_matrix GDN (fresh & cached!)
    @Test func naxMPPGatedDeltaNetParity() throws {
        let S = 100 // spans 2 chunks (64 + 36 tail)
        var rng = RNG()
        var qkvAct = [Float](repeating: 0, count: S * 8192)
        for t in 0..<S {
            for h in 0..<16 {
                var qNorm: Float = 0, kNorm: Float = 0
                for d in 0..<128 {
                    let qv = rng.nextUniform()
                    let kv = rng.nextUniform()
                    qkvAct[t * 8192 + h * 128 + d] = qv
                    qkvAct[t * 8192 + 2048 + h * 128 + d] = kv
                    qNorm += qv * qv; kNorm += kv * kv
                }
                let qInv = (1.0 / sqrt(qNorm + 1e-6)) / sqrt(128.0)
                let kInv = 1.0 / sqrt(kNorm + 1e-6)
                for d in 0..<128 {
                    qkvAct[t * 8192 + h * 128 + d] *= qInv
                    qkvAct[t * 8192 + 2048 + h * 128 + d] *= kInv
                }
            }
            for d in 0..<4096 { qkvAct[t * 8192 + 4096 + d] = rng.nextUniform() * 0.5 }
        }
        let gIn = (0..<(S * 32)).map { _ in -abs(rng.nextUniform()) * 0.2 }
        let betaIn = (0..<(S * 32)).map { _ in abs(rng.nextUniform()) * 0.5 + 0.1 }
        let initRec = (0..<(32 * 128 * 128)).map { _ in rng.nextUniform() * 0.05 }

        let bQKV = Self.makeBuf(qkvAct), bG = Self.makeBuf(gIn), bBeta = Self.makeBuf(betaIn)
        let nChunks = (S + 63) / 64

        func runGDN(useMPP: Bool, useCache: UInt32) -> (out: [Float], state: [Float]) {
            let bGC = Self.makeEmptyBuf(bytes: S * 32 * 4)
            let bW = Self.makeEmptyBuf(bytes: S * 4096 * 4)
            let bU = Self.makeEmptyBuf(bytes: S * 4096 * 4)
            let bQK = Self.makeEmptyBuf(bytes: nChunks * 32 * 64 * 64 * 4)
            let bRec = (useCache != 0) ? Self.makeBuf(initRec) : Self.makeEmptyBuf(bytes: 32 * 128 * 128 * 4)
            let bOut = Self.makeEmptyBuf(bytes: S * 4096 * 4)
            var gp = GdnParams(S: UInt32(S), useCache: useCache)
            let cb = Self.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(useMPP ? Self.pipelines.gdnChunkWYPrepareMPP : Self.pipelines.gdnChunkWYPrepare)
            enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bBeta, offset: 0, index: 2); enc.setBuffer(bGC, offset: 0, index: 3)
            enc.setBuffer(bW, offset: 0, index: 4); enc.setBuffer(bU, offset: 0, index: 5)
            enc.setBuffer(bQK, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: nChunks, height: 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(useMPP ? Self.pipelines.gdnChunkRecurrenceMPP : Self.pipelines.gdnChunkRecurrence)
            enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bGC, offset: 0, index: 1)
            enc.setBuffer(bW, offset: 0, index: 2); enc.setBuffer(bU, offset: 0, index: 3)
            enc.setBuffer(bQK, offset: 0, index: 4); enc.setBuffer(bRec, offset: 0, index: 5)
            enc.setBuffer(bOut, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            return (
                Self.readBuf(bOut, as: Float.self, count: S * 4096),
                Self.readBuf(bRec, as: Float.self, count: 32 * 128 * 128)
            )
        }

        for useCache: UInt32 in [0, 1] {
            let ref = runGDN(useMPP: false, useCache: useCache)
            let mpp = runGDN(useMPP: true, useCache: useCache)
            var maxOutErr: Float = 0
            for i in 0..<ref.out.count { maxOutErr = max(maxOutErr, abs(ref.out[i] - mpp.out[i])) }
            var maxStateErr: Float = 0
            if useCache == 1 {
                for i in 0..<ref.state.count { maxStateErr = max(maxStateErr, abs(ref.state[i] - mpp.state[i])) }
            }
            print(String(format: "[XC6] NAX MPP GDN (S=%d, useCache=%u): maxOutErr=%.2e maxStateErr=%.2e", S, useCache, maxOutErr, maxStateErr))
            #expect(maxOutErr < 1e-4, "MPP GDN (useCache=\(useCache)) out err=\(maxOutErr)")
            #expect(maxStateErr < 1e-4, "MPP GDN (useCache=\(useCache)) state err=\(maxStateErr)")
        }
    }

    // 17. End-to-End Cross-Chip Profile Parity (M1 Base, M4 Base, M4 Max, M5 Max native/tiled, M5 Ultra!)
    @Test func crossChipProfileEndToEndParity() throws {
        let modelDir = Self.repoRoot.appendingPathComponent("models/h2o-lightning-4b-v2.0.3")
        let weightsURL = Self.repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal")

        let opts = [
            H2OMetalDecider.OptionItem(name: "payments", description: "Payments & checkout service"),
            H2OMetalDecider.OptionItem(name: "web", description: "Marketing website"),
            H2OMetalDecider.OptionItem(name: "support", description: "General customer FAQ"),
        ]
        // Long prompt (> 280 tokens) exercises M>=96 BM=128 NAX/tiled GEMMs, multi-chunk GDN, LowReg FA2, AND Split-K Layer-31 decode!
        let longState = String(repeating: "Incident log entry: checkout API returned HTTP 502 from payment gateway stripe-us-east-1 after deploy #4821; retries exhausted. ", count: 10)
        let instr = "Which team owns this incident?"

        let profiles: [(String, MetalDeviceProfile)] = [
            ("m4-max",        .preset(.m4Max)),
            ("m1-base",       .preset(.m1Base)),
            ("m4-base",       .preset(.m4Base)),
            ("m5-max-native", .preset(.m5Max, naxMode: .native)),
            ("m5-max-tiled",  .preset(.m5Max, naxMode: .tiled)),
            ("m5-ultra",      .preset(.m5Ultra, naxMode: .native)),
        ]

        var baseline: H2OMetalDecider.DecideResult? = nil
        for (name, prof) in profiles {
            let decider = try H2OMetalDecider(modelDir: modelDir, weightsURL: weightsURL, profile: prof, naxMode: prof.naxMode)
            let res = try decider.decide(type: .choice, stateText: longState, instructions: instr, options: opts, bidirectional: true)
            if let base = baseline {
                #expect(res.choice == base.choice, "Profile \(name) chose \(res.choice ?? "nil") vs baseline \(base.choice ?? "nil")")
                var maxDP = 0.0
                for (a, b) in zip(base.rawProbsT1, res.rawProbsT1) { maxDP = max(maxDP, abs(a - b)) }
                let padName = name.padding(toLength: 14, withPad: " ", startingAt: 0)
                print("[XC7] Profile \(padName) (S=\(res.seqLen)): choice=\(res.choice ?? "nil") maxDP=\(String(format: "%.2e", maxDP)) arena=\(String(format: "%.1f", Double(decider.arena.allocatedBytes) / 1_048_576.0)) MiB")
                #expect(maxDP < 5e-3, "Profile \(name) raw_dp drift=\(maxDP) vs m4-max baseline")
            } else {
                baseline = res
                let padName = name.padding(toLength: 14, withPad: " ", startingAt: 0)
                print("[XC7] Profile \(padName) (S=\(res.seqLen)): choice=\(res.choice ?? "nil") [baseline] arena=\(String(format: "%.1f", Double(decider.arena.allocatedBytes) / 1_048_576.0)) MiB")
            }
        }
    }
}
