import Accelerate
import CH2OMetalShaderABI
import Foundation
import H2OLightningHost
@testable import H2OLightningMetal
import Metal
import os
import Testing

/// Shared Metal test harness with safe initialization, ASan-safe buffer staging,
/// GPU status verification, sentinel fills, and NaN/Inf-checked numerical assertions.
enum MetalTestHarness {
    enum HarnessError: Error, LocalizedError {
        case metalUnavailable
        case commandBufferFailed(String)
        case bufferBounds(String)

        var errorDescription: String? {
            switch self {
            case .metalUnavailable: return "Metal 4 GPU device unavailable"
            case .commandBufferFailed(let msg): return msg
            case .bufferBounds(let msg): return msg
            }
        }
    }

    struct Context: @unchecked Sendable {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pipelines: MetalPipelineLibrary
    }

    private static let cachedCtx = OSAllocatedUnfairLock<Context?>(initialState: nil)

    static func context() throws -> Context {
        if let existing = cachedCtx.withLock({ $0 }) { return existing }
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw HarnessError.metalUnavailable
        }
        let p = try MetalPipelineLibrary(device: dev)
        let ctx = Context(device: dev, queue: q, pipelines: p)
        cachedCtx.withLock { $0 = ctx }
        return ctx
    }

    static let repoRoot: URL = {
        var cur = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0..<8 {
            if FileManager.default.fileExists(atPath: cur.appendingPathComponent("Package.swift").path)
                || FileManager.default.fileExists(atPath: cur.appendingPathComponent("swift/Package.swift").path) {
                return cur
            }
            cur = cur.deletingLastPathComponent()
        }
        preconditionFailure("Could not locate repository root from \(#filePath)")
    }()

    static let modelDir: URL = {
        let candidates = [
            repoRoot.appendingPathComponent("models/h2o-lightning-4b-v2.0.3"),
            repoRoot.appendingPathComponent("exports/release/H2O-Lightning-4B-Metal-v2.0.3"),
            repoRoot.appendingPathComponent("exports/release/H2O-Lightning-4B-Metal-Compact-v2.0.3"),
        ]
        return candidates.first {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("tokenizer/tokenizer.json").path)
        } ?? candidates[0]
    }()

    static let weightsURL: URL = {
        let candidates = [
            repoRoot.appendingPathComponent("exports/metal/h2o_lightning_4b_q4q8.h2ometal"),
            repoRoot.appendingPathComponent("exports/release/H2O-Lightning-4B-Metal-v2.0.3/h2o_lightning_4b_q4q8.h2ometal"),
            repoRoot.appendingPathComponent("exports/release/H2O-Lightning-4B-Metal-Compact-v2.0.3/h2o_lightning_4b_q4_compact.h2ometal"),
        ]
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) } ?? candidates[0]
    }()

    static var hasLocalWeights: Bool {
        FileManager.default.fileExists(atPath: weightsURL.path)
    }

    static var hasLocalModelDir: Bool {
        FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("tokenizer/tokenizer.json").path)
    }

    static var hasLocalBundle: Bool {
        hasLocalWeights && hasLocalModelDir
    }

    static func sampleImage(bucket: VisionBucket? = nil) throws -> H2OImageInput {
        let imgURL = repoRoot.appendingPathComponent("work/fixtures/images/dev_checkout_ui.png")
        if FileManager.default.fileExists(atPath: imgURL.path) {
            return try H2OImageInput(url: imgURL, bucket: bucket)
        }
        let width = 320
        let height = 180
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 3
                let inBanner = y < 32
                let inButton = x >= 110 && x < 210 && y >= 110 && y < 146
                if inBanner {
                    rgb[idx] = 220; rgb[idx + 1] = 48; rgb[idx + 2] = 48
                } else if inButton {
                    rgb[idx] = 32; rgb[idx + 1] = 110; rgb[idx + 2] = 230
                } else {
                    rgb[idx] = UInt8((x * 255) / width)
                    rgb[idx + 1] = UInt8((y * 255) / height)
                    rgb[idx + 2] = 240
                }
            }
        }
        return H2OImageInput(rgb: rgb, width: width, height: height, bucket: bucket)
    }

    struct RNG {
        var state: UInt64 = 0x123456789ABCDEF0
        mutating func nextUniform() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((state >> 11) & 0x1FFFFF_FFFF_FFFF) / Double(1 << 53)
            return Float(u * 2.0 - 1.0)
        }
    }

    /// ASan-safe staging: copies into a zero-padded `>= 16 B` array before `makeBuffer(bytes:length:)`.
    static func makeBuf<T>(_ device: MTLDevice, _ vals: [T]) throws -> MTLBuffer {
        let rawBytes = vals.count * MemoryLayout<T>.stride
        let allocLen = max(rawBytes, 16)
        guard let buf = device.makeBuffer(length: allocLen, options: .storageModeShared) else {
            throw HarnessError.bufferBounds("Failed to allocate \(allocLen) B staging buffer")
        }
        memset(buf.contents(), 0, allocLen)
        if rawBytes > 0 {
            vals.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(buf.contents(), base, rawBytes)
                }
            }
        }
        return buf
    }

    static func makeEmptyBuf(_ device: MTLDevice, bytes: Int, fillByte: UInt8 = 0) throws -> MTLBuffer {
        let allocLen = max(bytes, 16)
        guard let buf = device.makeBuffer(length: allocLen, options: .storageModeShared) else {
            throw HarnessError.bufferBounds("Failed to allocate \(allocLen) B buffer")
        }
        memset(buf.contents(), Int32(fillByte), allocLen)
        return buf
    }

    static func fillSentinel(_ buf: MTLBuffer, byte: UInt8 = 0xA5) {
        memset(buf.contents(), Int32(byte), buf.length)
    }

    static func readBuf<T>(_ buf: MTLBuffer, as type: T.Type, count: Int) throws -> [T] {
        let needed = count * MemoryLayout<T>.stride
        guard count >= 0, needed <= buf.length else {
            throw HarnessError.bufferBounds("readBuf requested \(needed) B from \(buf.length) B buffer")
        }
        let ptr = buf.contents().bindMemory(to: T.self, capacity: count)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    static func commitAndCheck(_ cb: MTLCommandBuffer, stage: String) throws {
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else {
            let msg = "\(stage) failed: status=\(cb.status.rawValue) err=\(cb.error?.localizedDescription ?? "none")"
            Issue.record("\(msg)")
            throw HarnessError.commandBufferFailed(msg)
        }
    }

    @discardableResult
    static func assertFiniteMaxErr(_ actual: [Float], _ expected: [Float], tol: Float, label: String) -> Float {
        #expect(actual.count == expected.count && !actual.isEmpty, "\(label): count mismatch \(actual.count) vs \(expected.count)")
        var maxErr: Float = 0
        for i in 0..<min(actual.count, expected.count) {
            let a = actual[i], e = expected[i]
            #expect(a.isFinite, "\(label)[\(i)] actual is non-finite (\(a))")
            #expect(e.isFinite, "\(label)[\(i)] expected is non-finite (\(e))")
            if !a.isFinite || !e.isFinite { return .infinity }
            maxErr = max(maxErr, abs(a - e))
        }
        #expect(maxErr < tol, "\(label) maxErr=\(maxErr) >= \(tol)")
        return maxErr
    }

    @discardableResult
    static func assertFiniteMaxErr(_ actual: [Float16], _ expected: [Float], tol: Float, label: String) -> Float {
        assertFiniteMaxErr(actual.map { Float($0) }, expected, tol: tol, label: label)
    }

    @discardableResult
    static func assertFiniteMaxErr(_ actual: [Double], _ expected: [Double], tol: Double, label: String) -> Double {
        #expect(actual.count == expected.count && !actual.isEmpty, "\(label): count mismatch \(actual.count) vs \(expected.count)")
        var maxErr: Double = 0
        for i in 0..<min(actual.count, expected.count) {
            let a = actual[i], e = expected[i]
            #expect(a.isFinite, "\(label)[\(i)] actual is non-finite (\(a))")
            #expect(e.isFinite, "\(label)[\(i)] expected is non-finite (\(e))")
            if !a.isFinite || !e.isFinite { return .infinity }
            maxErr = max(maxErr, abs(a - e))
        }
        #expect(maxErr < tol, "\(label) maxErr=\(maxErr) >= \(tol)")
        return maxErr
    }

    @discardableResult
    static func assertFiniteRelErr(_ actual: [Float16], _ expected: [Float], tol: Float, label: String) -> (absErr: Float, relErr: Float) {
        #expect(actual.count == expected.count && !actual.isEmpty, "\(label): count mismatch \(actual.count) vs \(expected.count)")
        var maxAbs: Float = 0
        var maxRel: Float = 0
        for i in 0..<min(actual.count, expected.count) {
            let a = Float(actual[i])
            let e = Float(Float16(expected[i]))
            #expect(a.isFinite, "\(label)[\(i)] actual is non-finite (\(a))")
            #expect(e.isFinite, "\(label)[\(i)] expected is non-finite (\(e))")
            if !a.isFinite || !e.isFinite { return (.infinity, .infinity) }
            let d = abs(a - e)
            maxAbs = max(maxAbs, d)
            maxRel = max(maxRel, d / max(1.0, abs(e)))
        }
        #expect(maxRel < tol, "\(label) relErr=\(maxRel) (abs=\(maxAbs)) >= \(tol)")
        return (maxAbs, maxRel)
    }

    static func allFinite(_ xs: [Float16]) -> Bool { xs.allSatisfy(\.isFinite) }
    static func allFinite(_ xs: [Float]) -> Bool { xs.allSatisfy(\.isFinite) }
    static func allFinite(_ xs: [Double]) -> Bool { xs.allSatisfy(\.isFinite) }

    /// Exact FP32 serial Gated Delta Rule reference accelerated with `vDSP_mmul` / `vDSP_vsma` for fast all-32-head verification.
    static func cpuSerialGDN(
        qkv: [Float], g: [Float], beta: [Float], S: Int, heads: Range<Int>, initState: [Float]? = nil
    ) -> (out: [Float], state: [Float]) {
        var out = [Float](repeating: 0, count: S * 4096)
        var finalState = initState ?? [Float](repeating: 0, count: 32 * 128 * 128)
        var kv = [Float](repeating: 0, count: 128)
        var delta = [Float](repeating: 0, count: 128)
        var oRow = [Float](repeating: 0, count: 128)

        for vh in heads {
            let kh = vh >> 1
            var state = Array(finalState[(vh * 128 * 128)..<((vh + 1) * 128 * 128)])
            for t in 0..<S {
                var dec = exp(g[t * 32 + vh])
                let bt = beta[t * 32 + vh]
                let qb = t * 8192 + kh * 128
                let kb = t * 8192 + 2048 + kh * 128
                let vb = t * 8192 + 4096 + vh * 128

                // state *= dec
                vDSP_vsmul(state, 1, &dec, &state, 1, vDSP_Length(128 * 128))
                // kv[1, 128] = k[1, 128] @ state[128, 128]
                qkv.withUnsafeBufferPointer { qkvPtr in
                    vDSP_mmul(qkvPtr.baseAddress!.advanced(by: kb), 1, state, 1, &kv, 1, 1, 128, 128)
                }
                for v in 0..<128 {
                    delta[v] = (qkv[vb + v] - kv[v]) * bt
                }
                // state[k, :] += k[k] * delta[:]
                state.withUnsafeMutableBufferPointer { sPtr in
                    for k in 0..<128 {
                        var kk = qkv[kb + k]
                        let rowPtr = sPtr.baseAddress!.advanced(by: k * 128)
                        vDSP_vsma(delta, 1, &kk, rowPtr, 1, rowPtr, 1, 128)
                    }
                }
                // oRow[1, 128] = q[1, 128] @ state[128, 128]
                qkv.withUnsafeBufferPointer { qkvPtr in
                    vDSP_mmul(qkvPtr.baseAddress!.advanced(by: qb), 1, state, 1, &oRow, 1, 1, 128, 128)
                }
                for v in 0..<128 {
                    out[t * 4096 + vh * 128 + v] = oRow[v]
                }
            }
            finalState.replaceSubrange((vh * 128 * 128)..<((vh + 1) * 128 * 128), with: state)
        }
        return (out, finalState)
    }
}

/// Gate M1: Isolated Metal 4.0 + MPP Kernel Mathematical Parity & Cross-Chip Verification.
struct MetalKernelTests {
    // 1. Verify zero-copy mmap weight store loads < 500 ms and validates header
    @Test(.enabled(if: MetalTestHarness.hasLocalWeights)) func weightStoreMmapLoadsZeroCopy() throws {
        let ctx = try MetalTestHarness.context()
        let store = try MetalWeightStore(url: MetalTestHarness.weightsURL, device: ctx.device)
        #expect(store.manifest.format == "H2OMETL1")
        #expect(store.manifest.recipe == "affine_q4_q8_g32")
        #expect(store.manifest.readoutVocabSize == 283)
        #expect(store.manifest.tensors.count == 684)
        #expect(store.loadSeconds < 0.5, "mmap load took \(store.loadSeconds)s")
        print(String(format: "[M1] mmap .h2ometal loaded %.3f GiB (%d tensors) in %.2f ms",
                     Double(store.fileSize) / 1073741824.0, store.manifest.tensors.count, store.loadSeconds * 1000.0))
    }

    // 2. Verify MPP FP16 GEMM across ALL 5 epilogue modes (0=FP32, 1=tanhGELU->FP16, 2=resid->FP32, 3=erfGELU->FP16, 4=FP16)
    @Test func gemmFP16MPPParity() throws {
        let ctx = try MetalTestHarness.context()
        let M = 100, N = 96, K = 128
        var rng = MetalTestHarness.RNG()
        let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let b = (0..<(N * K)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let bias = (0..<N).map { _ in rng.nextUniform() * 0.2 }
        let resid = (0..<(M * N)).map { _ in rng.nextUniform() * 0.3 }

        let bufA = try MetalTestHarness.makeBuf(ctx.device, a)
        let bufB = try MetalTestHarness.makeBuf(ctx.device, b)
        let bufBias = try MetalTestHarness.makeBuf(ctx.device, bias)
        let bufRes = try MetalTestHarness.makeBuf(ctx.device, resid)
        let bufOut32 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 4, fillByte: 0xA5)
        let bufOut16 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)

        var baseRef = [Float](repeating: 0, count: M * N)
        for m in 0..<M {
            for n in 0..<N {
                var acc = bias[n]
                for k in 0..<K { acc += Float(a[m * K + k]) * Float(b[n * K + k]) }
                baseRef[m * N + n] = acc
            }
        }

        for mode: UInt32 in [0, 1, 2, 3, 4] {
            MetalTestHarness.fillSentinel(bufOut32)
            MetalTestHarness.fillSentinel(bufOut16)
            var p = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: mode)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.gemmFP16MPP)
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
            try MetalTestHarness.commitAndCheck(cb, stage: "gemm_fp16_mpp(mode=\(mode))")

            switch mode {
            case 0:
                let got = try MetalTestHarness.readBuf(bufOut32, as: Float.self, count: M * N)
                MetalTestHarness.assertFiniteMaxErr(got, baseRef, tol: 2e-3, label: "gemm_fp16_mpp(mode=0)")
            case 1:
                let got = try MetalTestHarness.readBuf(bufOut16, as: Float16.self, count: M * N)
                let expected = baseRef.map { x -> Float in
                    let inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
                    return 0.5 * x * (1.0 + tanh(inner))
                }
                MetalTestHarness.assertFiniteMaxErr(got, expected, tol: 4e-3, label: "gemm_fp16_mpp(mode=1 tanhGELU)")
            case 2:
                let got = try MetalTestHarness.readBuf(bufOut32, as: Float.self, count: M * N)
                let expected = zip(baseRef, resid).map(+)
                MetalTestHarness.assertFiniteMaxErr(got, expected, tol: 2e-3, label: "gemm_fp16_mpp(mode=2 resid)")
            case 3:
                let got = try MetalTestHarness.readBuf(bufOut16, as: Float16.self, count: M * N)
                let expected = baseRef.map { x -> Float in 0.5 * x * (1.0 + erf(x * 0.7071067811865475)) }
                MetalTestHarness.assertFiniteMaxErr(got, expected, tol: 4e-3, label: "gemm_fp16_mpp(mode=3 erfGELU)")
            default:
                let got = try MetalTestHarness.readBuf(bufOut16, as: Float16.self, count: M * N)
                MetalTestHarness.assertFiniteMaxErr(got, baseRef, tol: 4e-3, label: "gemm_fp16_mpp(mode=4 FP16)")
            }
        }
    }

    // 3. Verify Quantized QMM (BM=64/32/16) + QMV + SwiGLU (int8_g32 & uint4_g32 including nibble 0xF) + qmvFP16!
    @Test func quantMatMulAndSwiGLUParity() throws {
        let ctx = try MetalTestHarness.context()
        let M = 73, N = 96, K = 128 // non-multiple-of-64 M!
        let nGroups = K / 32
        var rng = MetalTestHarness.RNG()
        let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
        let resid = (0..<(M * N)).map { _ in Float16(rng.nextUniform() * 0.2) }
        let wFP16 = (0..<(N * K)).map { _ in Float16(rng.nextUniform() * 0.3) }

        func makeI8() -> ([Int8], [Float16], [Float]) {
            var wq = [Int8](repeating: 0, count: N * K)
            var sc = [Float16](repeating: 0, count: N * nGroups)
            var ref = [Float](repeating: 0, count: N * K)
            for n in 0..<N {
                for g in 0..<nGroups {
                    let s = Float16(abs(rng.nextUniform()) * 0.02 + 0.005)
                    sc[n * nGroups + g] = s
                    for j in 0..<32 {
                        let q = Int8(max(-127, min(127, Int((rng.nextUniform() * 127.0).rounded()))))
                        wq[n * K + g * 32 + j] = q
                        ref[n * K + g * 32 + j] = Float(Float16(q) * s)
                    }
                }
            }
            return (wq, sc, ref)
        }
        let (wq8, sc8, w8Ref) = makeI8()
        let (wq8u, sc8u, w8uRef) = makeI8()

        // Ensure full [0, 15] nibble range including 0xF is covered!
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
                        let q0: UInt8 = (j == 0) ? 0 : (j == 2 ? 15 : UInt8(max(0, min(15, Int(((rng.nextUniform() * 0.5 + 0.5) * 15.0).rounded())))))
                        let q1: UInt8 = (j == 0) ? 15 : (j == 2 ? 0 : UInt8(max(0, min(15, Int(((rng.nextUniform() * 0.5 + 0.5) * 15.0).rounded())))))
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

        let bufA = try MetalTestHarness.makeBuf(ctx.device, a)
        let bufRes = try MetalTestHarness.makeBuf(ctx.device, resid)
        let bufWq8 = try MetalTestHarness.makeBuf(ctx.device, wq8)
        let bufSc8 = try MetalTestHarness.makeBuf(ctx.device, sc8)
        let bufWq8u = try MetalTestHarness.makeBuf(ctx.device, wq8u)
        let bufSc8u = try MetalTestHarness.makeBuf(ctx.device, sc8u)
        let bufWg4 = try MetalTestHarness.makeBuf(ctx.device, wg4)
        let bufSg4 = try MetalTestHarness.makeBuf(ctx.device, sg4)
        let bufWu4 = try MetalTestHarness.makeBuf(ctx.device, wu4)
        let bufSu4 = try MetalTestHarness.makeBuf(ctx.device, su4)
        let bufWFP16 = try MetalTestHarness.makeBuf(ctx.device, wFP16)

        var ref8 = [Float](repeating: 0, count: M * N)
        var ref4 = [Float](repeating: 0, count: M * N)
        var refSwi8 = [Float](repeating: 0, count: M * N)
        var refSwi4 = [Float](repeating: 0, count: M * N)
        var refFP16Row0 = [Float](repeating: 0, count: N)
        for m in 0..<M {
            for n in 0..<N {
                var acc8 = Float(resid[m * N + n]), acc4 = Float(resid[m * N + n])
                var g8: Float = 0, u8: Float = 0, g4: Float = 0, u4: Float = 0
                for k in 0..<K {
                    let av = Float(a[m * K + k])
                    let w8 = w8Ref[n * K + k]
                    let w4 = wg4Ref[n * K + k]
                    acc8 += av * w8; acc4 += av * w4
                    g8 += av * w8; u8 += av * w8uRef[n * K + k]
                    g4 += av * w4; u4 += av * wu4Ref[n * K + k]
                    if m == 0 { refFP16Row0[n] += av * Float(wFP16[n * K + k]) }
                }
                ref8[m * N + n] = acc8
                ref4[m * N + n] = acc4
                refSwi8[m * N + n] = (g8 / (1.0 + exp(-g8))) * u8
                refSwi4[m * N + n] = (g4 / (1.0 + exp(-g4))) * u4
            }
        }

        // Check BM=64, BM=32, BM=16 for int8 & uint4 QMM
        for (pso, bm, W, S, ref, label) in [
            (ctx.pipelines.qmmInt8G32, 64, bufWq8, bufSc8, ref8, "qmm_int8_g32"),
            (ctx.pipelines.qmmInt8G32M32, 32, bufWq8, bufSc8, ref8, "qmm_int8_g32_m32"),
            (ctx.pipelines.qmmInt8G32M16, 16, bufWq8, bufSc8, ref8, "qmm_int8_g32_m16"),
            (ctx.pipelines.qmmUInt4G32, 64, bufWg4, bufSg4, ref4, "qmm_uint4_g32"),
            (ctx.pipelines.qmmUInt4G32M32, 32, bufWg4, bufSg4, ref4, "qmm_uint4_g32_m32"),
            (ctx.pipelines.qmmUInt4G32M16, 16, bufWg4, bufSg4, ref4, "qmm_uint4_g32_m16"),
        ] {
            let out = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 1)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(W, offset: 0, index: 1)
            enc.setBuffer(S, offset: 0, index: 2); enc.setBuffer(bufRes, offset: 0, index: 3)
            enc.setBuffer(out, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: label)
            let got = try MetalTestHarness.readBuf(out, as: Float16.self, count: M * N)
            MetalTestHarness.assertFiniteMaxErr(got, ref, tol: 6e-3, label: label)
        }

        // SwiGLU QMM (int8 + uint4) + QMV (int8, uint4, SwiGLU int8, SwiGLU uint4, FP16)
        let outSwi8 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
        let outSwi4 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
        let outQmv8 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * 2, fillByte: 0xA5)
        let outQmv4 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * 2, fillByte: 0xA5)
        let outQmvSwi8 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * 2, fillByte: 0xA5)
        let outQmvSwi4 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * 2, fillByte: 0xA5)
        let outQmvFP32 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * 4, fillByte: 0xA5)
        let outQmvFP16 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * 2, fillByte: 0xA5)

        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        var pSwi = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        enc.setComputePipelineState(ctx.pipelines.qmmSwiGLUInt8G32)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWq8, offset: 0, index: 1)
        enc.setBuffer(bufSc8, offset: 0, index: 2); enc.setBuffer(bufWq8u, offset: 0, index: 3)
        enc.setBuffer(bufSc8u, offset: 0, index: 4); enc.setBuffer(outSwi8, offset: 0, index: 5)
        enc.setBytes(&pSwi, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(ctx.pipelines.qmmSwiGLUUInt4G32)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg4, offset: 0, index: 1)
        enc.setBuffer(bufSg4, offset: 0, index: 2); enc.setBuffer(bufWu4, offset: 0, index: 3)
        enc.setBuffer(bufSu4, offset: 0, index: 4); enc.setBuffer(outSwi4, offset: 0, index: 5)
        enc.setBytes(&pSwi, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pmvRes = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 1)
        enc.setComputePipelineState(ctx.pipelines.qmvInt8G32)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWq8, offset: 0, index: 1)
        enc.setBuffer(bufSc8, offset: 0, index: 2); enc.setBuffer(bufRes, offset: 0, index: 3)
        enc.setBuffer(outQmv8, offset: 0, index: 4); enc.setBytes(&pmvRes, length: MemoryLayout<QmmParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(ctx.pipelines.qmvUInt4G32)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg4, offset: 0, index: 1)
        enc.setBuffer(bufSg4, offset: 0, index: 2); enc.setBuffer(bufRes, offset: 0, index: 3)
        enc.setBuffer(outQmv4, offset: 0, index: 4); enc.setBytes(&pmvRes, length: MemoryLayout<QmmParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pmvSwi = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 0)
        enc.setComputePipelineState(ctx.pipelines.qmvSwiGLUInt8G32)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWq8, offset: 0, index: 1)
        enc.setBuffer(bufSc8, offset: 0, index: 2); enc.setBuffer(bufWq8u, offset: 0, index: 3)
        enc.setBuffer(bufSc8u, offset: 0, index: 4); enc.setBuffer(outQmvSwi8, offset: 0, index: 5)
        enc.setBytes(&pmvSwi, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(ctx.pipelines.qmvSwiGLUUInt4G32)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg4, offset: 0, index: 1)
        enc.setBuffer(bufSg4, offset: 0, index: 2); enc.setBuffer(bufWu4, offset: 0, index: 3)
        enc.setBuffer(bufSu4, offset: 0, index: 4); enc.setBuffer(outQmvSwi4, offset: 0, index: 5)
        enc.setBytes(&pmvSwi, length: MemoryLayout<QmmParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pmvFP32 = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 1)
        enc.setComputePipelineState(ctx.pipelines.qmvFP16)
        enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWFP16, offset: 0, index: 1)
        enc.setBuffer(outQmvFP32, offset: 0, index: 2); enc.setBuffer(outQmvFP16, offset: 0, index: 3)
        enc.setBytes(&pmvFP32, length: MemoryLayout<QmmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pmvFP16Only = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 0)
        enc.setBytes(&pmvFP16Only, length: MemoryLayout<QmmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        try MetalTestHarness.commitAndCheck(cb, stage: "quantMatMulAndSwiGLUParity")

        MetalTestHarness.assertFiniteRelErr(try MetalTestHarness.readBuf(outSwi8, as: Float16.self, count: M * N), refSwi8, tol: 2e-2, label: "qmm_swiglu_int8_g32")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outSwi4, as: Float16.self, count: M * N), refSwi4, tol: 6e-3, label: "qmm_swiglu_uint4_g32")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outQmv8, as: Float16.self, count: N), Array(ref8[0..<N]), tol: 5e-3, label: "qmv_int8_g32")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outQmv4, as: Float16.self, count: N), Array(ref4[0..<N]), tol: 5e-3, label: "qmv_uint4_g32")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outQmvSwi8, as: Float16.self, count: N), Array(refSwi8[0..<N]), tol: 8e-3, label: "qmv_swiglu_int8_g32")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outQmvSwi4, as: Float16.self, count: N), Array(refSwi4[0..<N]), tol: 5e-3, label: "qmv_swiglu_uint4_g32")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outQmvFP32, as: Float.self, count: N), refFP16Row0, tol: 2e-3, label: "qmv_fp16(FP32)")
        MetalTestHarness.assertFiniteMaxErr(try MetalTestHarness.readBuf(outQmvFP16, as: Float16.self, count: N), refFP16Row0, tol: 4e-3, label: "qmv_fp16(FP16)")
    }

    // 4. Verify Chunked WY Gated DeltaNet across ALL 32 heads (S=100) + 2-step `gdn_step_decode` output & `rec_state` writeback!
    @Test func chunkedWYGatedDeltaNetMatchesExactSerial() throws {
        let ctx = try MetalTestHarness.context()
        let S = 100
        var rng = MetalTestHarness.RNG()
        var qkv = (0..<(S * 8192)).map { _ in rng.nextUniform() * 0.25 }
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

        let bufQKV = try MetalTestHarness.makeBuf(ctx.device, qkv)
        let bufG = try MetalTestHarness.makeBuf(ctx.device, g)
        let bufBeta = try MetalTestHarness.makeBuf(ctx.device, beta)
        let bufGC = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 32 * 4)
        let bufW = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
        let bufU = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
        let bufQK = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: ((S + 63) / 64) * 32 * 64 * 64 * 4)
        let bufRec = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 32 * 128 * 128 * 4)
        let bufOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4, fillByte: 0xA5)

        var gp = GdnParams(S: UInt32(S), useCache: 1)
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(ctx.pipelines.gdnChunkWYPrepare)
        enc.setBuffer(bufQKV, offset: 0, index: 0); enc.setBuffer(bufG, offset: 0, index: 1)
        enc.setBuffer(bufBeta, offset: 0, index: 2); enc.setBuffer(bufGC, offset: 0, index: 3)
        enc.setBuffer(bufW, offset: 0, index: 4); enc.setBuffer(bufU, offset: 0, index: 5)
        enc.setBuffer(bufQK, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: Int(gp.numChunks), height: 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(ctx.pipelines.gdnChunkRecurrence)
        enc.setBuffer(bufQKV, offset: 0, index: 0); enc.setBuffer(bufGC, offset: 0, index: 1)
        enc.setBuffer(bufW, offset: 0, index: 2); enc.setBuffer(bufU, offset: 0, index: 3)
        enc.setBuffer(bufQK, offset: 0, index: 4); enc.setBuffer(bufRec, offset: 0, index: 5)
        enc.setBuffer(bufOut, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        try MetalTestHarness.commitAndCheck(cb, stage: "chunkedWYGatedDeltaNet")

        let gotOut = try MetalTestHarness.readBuf(bufOut, as: Float.self, count: S * 4096)
        let gotRec = try MetalTestHarness.readBuf(bufRec, as: Float.self, count: 32 * 128 * 128)
        let cpuRef = MetalTestHarness.cpuSerialGDN(qkv: qkv, g: g, beta: beta, S: S, heads: 0..<32)

        let maxOutErr = MetalTestHarness.assertFiniteMaxErr(gotOut, cpuRef.out, tol: 1e-4, label: "Chunked WY GDN all-32-head out")
        let maxStateErr = MetalTestHarness.assertFiniteMaxErr(gotRec, cpuRef.state, tol: 1e-4, label: "Chunked WY GDN all-32-head state")
        print(String(format: "[M1] Chunked WY GDN (S=100, C=64, 32 heads): maxOutErr=%.2e maxStateErr=%.2e", maxOutErr, maxStateErr))

        // Verify 2 consecutive `gdn_step_decode` steps (both core_out AND rec_state writeback across all 32 heads!)
        var refState = cpuRef.state
        for step in 0..<2 {
            let qkv1 = (0..<8192).map { _ in rng.nextUniform() * 0.1 }
            let g1 = (0..<32).map { _ in -abs(rng.nextUniform()) * 0.2 }
            let b1 = (0..<32).map { _ in abs(rng.nextUniform()) * 0.5 + 0.1 }
            let bufQKV1 = try MetalTestHarness.makeBuf(ctx.device, qkv1)
            let bufG1 = try MetalTestHarness.makeBuf(ctx.device, g1)
            let bufB1 = try MetalTestHarness.makeBuf(ctx.device, b1)
            let bufOut1 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4096 * 4, fillByte: 0xA5)

            let cb2 = ctx.queue.makeCommandBuffer()!
            let enc2 = cb2.makeComputeCommandEncoder()!
            enc2.setComputePipelineState(ctx.pipelines.gdnStepDecode)
            enc2.setBuffer(bufQKV1, offset: 0, index: 0); enc2.setBuffer(bufG1, offset: 0, index: 1)
            enc2.setBuffer(bufB1, offset: 0, index: 2); enc2.setBuffer(bufRec, offset: 0, index: 3)
            enc2.setBuffer(bufOut1, offset: 0, index: 4)
            enc2.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc2.endEncoding()
            try MetalTestHarness.commitAndCheck(cb2, stage: "gdn_step_decode[\(step)]")

            let got1 = try MetalTestHarness.readBuf(bufOut1, as: Float.self, count: 4096)
            let gotRec1 = try MetalTestHarness.readBuf(bufRec, as: Float.self, count: 32 * 128 * 128)
            let stepRef = MetalTestHarness.cpuSerialGDN(qkv: qkv1, g: g1, beta: b1, S: 1, heads: 0..<32, initState: refState)
            refState = stepRef.state
            MetalTestHarness.assertFiniteMaxErr(got1, stepRef.out, tol: 1e-4, label: "gdn_step_decode[\(step)] out")
            MetalTestHarness.assertFiniteMaxErr(gotRec1, stepRef.state, tol: 1e-4, label: "gdn_step_decode[\(step)] rec_state")
        }
    }

    // 5. Verify FlashAttention-2 (Backbone MPP bidirectional + causal + decode, and ViT MPP d=64)
    @Test func flashAttentionBackboneAndVitParity() throws {
        let ctx = try MetalTestHarness.context()
        let S = 73
        var rng = MetalTestHarness.RNG()
        let Q = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Gate = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let K = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let V = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }

        let bQ = try MetalTestHarness.makeBuf(ctx.device, Q)
        let bG = try MetalTestHarness.makeBuf(ctx.device, Gate)
        let bK = try MetalTestHarness.makeBuf(ctx.device, K)
        let bV = try MetalTestHarness.makeBuf(ctx.device, V)
        let bOutBi = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 16 * 256 * 2, fillByte: 0xA5)
        let bOutCa = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 16 * 256 * 2, fillByte: 0xA5)
        let bOutDec = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * 256 * 2, fillByte: 0xA5)

        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!

        var pBi = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), cacheOffset: 0, isBidirectional: 1, lastTokenOnly: 0)
        enc.setComputePipelineState(ctx.pipelines.flashAttn2Backbone)
        enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
        enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
        enc.setBuffer(bOutBi, offset: 0, index: 4); enc.setBytes(&pBi, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pCa = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), cacheOffset: 0, isBidirectional: 0, lastTokenOnly: 0)
        enc.setBuffer(bOutCa, offset: 0, index: 4); enc.setBytes(&pCa, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var pDec = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), cacheOffset: 0, isBidirectional: 0, lastTokenOnly: 1)
        enc.setComputePipelineState(ctx.pipelines.flashAttnDecodeGQA)
        enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
        enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
        enc.setBuffer(bOutDec, offset: 0, index: 4); enc.setBytes(&pDec, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        try MetalTestHarness.commitAndCheck(cb, stage: "flashAttnBackbone")

        let outBi = try MetalTestHarness.readBuf(bOutBi, as: Float16.self, count: S * 16 * 256)
        let outCa = try MetalTestHarness.readBuf(bOutCa, as: Float16.self, count: S * 16 * 256)
        let outDec = try MetalTestHarness.readBuf(bOutDec, as: Float16.self, count: 16 * 256)
        #expect(MetalTestHarness.allFinite(outBi) && MetalTestHarness.allFinite(outCa) && MetalTestHarness.allFinite(outDec))

        var actBi = [Float](), expBi = [Float]()
        var actCa = [Float](), expCa = [Float]()
        var actDec = [Float](), expDec = [Float]()
        for qh in [0, 5, 15] {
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
                        if isBi { actBi.append(got); expBi.append(ref) }
                        else {
                            actCa.append(got); expCa.append(ref)
                            if qi == S - 1 { actDec.append(Float(outDec[qh * 256 + x])); expDec.append(ref) }
                        }
                    }
                }
            }
        }
        let errBi = MetalTestHarness.assertFiniteMaxErr(actBi, expBi, tol: 3e-3, label: "FA2 bi")
        let errCa = MetalTestHarness.assertFiniteMaxErr(actCa, expCa, tol: 3e-3, label: "FA2 causal")
        let errDec = MetalTestHarness.assertFiniteMaxErr(actDec, expDec, tol: 3e-3, label: "FA2 decode")

        // ViT MMA FA2 (head_dim=64, N=70 non-multiple of 32!)
        let Nv = 70
        let Qv = (0..<(16 * Nv * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Kv = (0..<(16 * Nv * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Vv = (0..<(16 * Nv * 64)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let bQv = try MetalTestHarness.makeBuf(ctx.device, Qv)
        let bKv = try MetalTestHarness.makeBuf(ctx.device, Kv)
        let bVv = try MetalTestHarness.makeBuf(ctx.device, Vv)
        let bOv = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: Nv * 1024 * 2, fillByte: 0xA5)
        var vp = VitAttnParams(N: UInt32(Nv))
        let cbv = ctx.queue.makeCommandBuffer()!
        let encv = cbv.makeComputeCommandEncoder()!
        encv.setComputePipelineState(ctx.pipelines.flashAttn2VitMMA)
        encv.setBuffer(bQv, offset: 0, index: 0); encv.setBuffer(bKv, offset: 0, index: 1)
        encv.setBuffer(bVv, offset: 0, index: 2); encv.setBuffer(bOv, offset: 0, index: 3)
        encv.setBytes(&vp, length: MemoryLayout<VitAttnParams>.stride, index: 4)
        encv.dispatchThreadgroups(MTLSize(width: (Nv + 31) / 32, height: 16, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encv.endEncoding()
        try MetalTestHarness.commitAndCheck(cbv, stage: "flashAttn2VitMMA")

        let gotVit = try MetalTestHarness.readBuf(bOv, as: Float16.self, count: Nv * 1024)
        #expect(MetalTestHarness.allFinite(gotVit))
        var actVit = [Float](), expVit = [Float]()
        for h in [0, 9, 15] {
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
                    actVit.append(Float(gotVit[qi * 1024 + h * 64 + x]))
                    expVit.append(acc / l)
                }
            }
        }
        let errVit = MetalTestHarness.assertFiniteMaxErr(actVit, expVit, tol: 3e-3, label: "FA2 ViT MMA")
        print(String(format: "[M1] FlashAttn2: bi=%.2e causal=%.2e decode=%.2e vit_mma=%.2e", errBi, errCa, errDec, errVit))
    }

    // 6. Verify GPU BICUBIC + Merge-Block Pack is BIT-EXACT against CPU Pillow-exact ImagePreprocess!
    @Test func gpuBicubicPackMatchesPillowBitExact() throws {
        let ctx = try MetalTestHarness.context()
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

        let bSrc = try MetalTestHarness.makeBuf(ctx.device, rgb)
        let bHoriz = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: inH * bucket.width * 3, fillByte: 0xA5)
        let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: bucket.numPatches * 1536 * 2, fillByte: 0xA5)

        let bHXmin = try MetalTestHarness.makeBuf(ctx.device, hTab.xmins.map { Int32($0) })
        let bHCnt = try MetalTestHarness.makeBuf(ctx.device, hTab.counts.map { Int32($0) })
        let bHCoeff = try MetalTestHarness.makeBuf(ctx.device, hTab.coeffs)
        let bVXmin = try MetalTestHarness.makeBuf(ctx.device, vTab.xmins.map { Int32($0) })
        let bVCnt = try MetalTestHarness.makeBuf(ctx.device, vTab.counts.map { Int32($0) })
        let bVCoeff = try MetalTestHarness.makeBuf(ctx.device, vTab.coeffs)

        var hp = BicubicPassParams(inSize: UInt32(inW), outSize: UInt32(bucket.width), otherDim: UInt32(inH),
                                   ksize: UInt32(hTab.ksize), patchW: UInt32(bucket.patchW), patchH: UInt32(bucket.patchH))
        var vp = BicubicPassParams(inSize: UInt32(inH), outSize: UInt32(bucket.height), otherDim: UInt32(bucket.width),
                                   ksize: UInt32(vTab.ksize), patchW: UInt32(bucket.patchW), patchH: UInt32(bucket.patchH))

        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(ctx.pipelines.bicubicHorizPillow)
        enc.setBuffer(bSrc, offset: 0, index: 0); enc.setBuffer(bHXmin, offset: 0, index: 1)
        enc.setBuffer(bHCnt, offset: 0, index: 2); enc.setBuffer(bHCoeff, offset: 0, index: 3)
        enc.setBuffer(bHoriz, offset: 0, index: 4); enc.setBytes(&hp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: bucket.width, height: inH, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

        enc.setComputePipelineState(ctx.pipelines.bicubicVertPackPillow)
        enc.setBuffer(bHoriz, offset: 0, index: 0); enc.setBuffer(bVXmin, offset: 0, index: 1)
        enc.setBuffer(bVCnt, offset: 0, index: 2); enc.setBuffer(bVCoeff, offset: 0, index: 3)
        enc.setBuffer(bOut, offset: 0, index: 4); enc.setBytes(&vp, length: MemoryLayout<BicubicPassParams>.stride, index: 5)
        enc.dispatchThreads(MTLSize(width: bucket.width, height: bucket.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        try MetalTestHarness.commitAndCheck(cb, stage: "gpuBicubicPack")

        let gpuPatches = try MetalTestHarness.readBuf(bOut, as: Float16.self, count: bucket.numPatches * 1536)
        #expect(gpuPatches.count == cpuPatches.count)
        var maxDiff: Float = 0
        for i in 0..<cpuPatches.count {
            let g = gpuPatches[i]
            let e = Float16(cpuPatches[i])
            #expect(g.isFinite)
            if g != e {
                maxDiff = max(maxDiff, abs(Float(g) - Float(e)))
            }
        }
        #expect(maxDiff == 0, "GPU BICUBIC mismatch vs CPU Pillow: maxDiff=\(maxDiff)")
    }

    // 7. Real-Dimension Roofline Benchmark WITH Numerical Correctness Assertions (no zero-filled no-assertion test!)
    @Test func m4MaxRooflineMicrobenchmark() throws {
        let ctx = try MetalTestHarness.context()
        let M = 128, N = 9216, K = 2560
        let bufA = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * K * 2)
        let bufWg = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * (K / 2))
        let bufSg = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * (K / 32) * 4)
        let bufWu = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * (K / 2))
        let bufSu = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * (K / 32) * 4)
        let bufW8 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * K)
        let bufS8 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: N * (K / 32) * 2)
        let bufOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)

        // Populate row 0 of A and rows 0..<16 of Wg/Sg with non-zero deterministic values so qmv_uint4_g32 output is checked!
        let aPtr = bufA.contents().bindMemory(to: Float16.self, capacity: M * K)
        for k in 0..<K { aPtr[k] = Float16(Float((k % 17) - 8) * 0.05) }
        let wgPtr = bufWg.contents().bindMemory(to: UInt8.self, capacity: N * (K / 2))
        let sgPtr = bufSg.contents().bindMemory(to: Float16.self, capacity: N * (K / 32) * 2)
        for n in 0..<16 {
            for g in 0..<(K / 32) {
                sgPtr[(n * (K / 32) + g) * 2] = Float16(0.02)
                sgPtr[(n * (K / 32) + g) * 2 + 1] = Float16(-0.15)
            }
            for byteIdx in 0..<(K / 2) {
                let lo = UInt8((n + byteIdx) % 16)
                let hi = UInt8((n * 3 + byteIdx + 5) % 16)
                wgPtr[n * (K / 2) + byteIdx] = lo | (hi << 4)
            }
        }

        func bench(_ name: String, flops: Double, bytes: Double, iters: Int = 5, encode: (MTLComputeCommandEncoder) -> Void) throws {
            for _ in 0..<2 {
                let cb = ctx.queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                encode(enc); enc.endEncoding()
                try MetalTestHarness.commitAndCheck(cb, stage: "\(name) warmup")
            }
            var totalGPU = 0.0
            for _ in 0..<iters {
                let cb = ctx.queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                encode(enc); enc.endEncoding()
                try MetalTestHarness.commitAndCheck(cb, stage: name)
                totalGPU += cb.gpuEndTime - cb.gpuStartTime
            }
            let avgS = max(1e-9, totalGPU / Double(iters))
            print("[M1 ROOF] \(name): \(String(format: "%.3f", avgS * 1000.0)) ms | \(String(format: "%.2f", (flops / avgS) / 1e12)) TFLOPS | \(String(format: "%.1f", (bytes / avgS) / 1e9)) GB/s")
        }

        let bufVA = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 2040 * 1024 * 2)
        let bufVB = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4096 * 1024 * 2)
        let bufVBias = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 4096 * 4)
        let bufVOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 2040 * 4096 * 4)
        let bufVOut16 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 2040 * 4096 * 2, fillByte: 0xA5)
        let vaPtr = bufVA.contents().bindMemory(to: Float16.self, capacity: 2040 * 1024)
        let vbPtr = bufVB.contents().bindMemory(to: Float16.self, capacity: 4096 * 1024)
        let vBiasPtr = bufVBias.contents().bindMemory(to: Float.self, capacity: 4096)
        for k in 0..<1024 { vaPtr[k] = Float16(Float((k % 11) - 5) * 0.04) }
        for n in 0..<16 {
            vBiasPtr[n] = Float(n) * 0.02 - 0.1
            for k in 0..<1024 { vbPtr[n * 1024 + k] = Float16(Float(((n + k) % 13) - 6) * 0.03) }
        }

        var pVit = GemmParams(M: 2040, N: 4096, K: 1024, epilogueMode: 1)
        try bench("gemm_fp16_vit(2040x4096)", flops: 2.0 * 2040.0 * 4096.0 * 1024.0, bytes: Double(4096 * 1024 * 2)) { enc in
            enc.setComputePipelineState(ctx.pipelines.gemmFP16MPP)
            enc.setBuffer(bufVA, offset: 0, index: 0); enc.setBuffer(bufVB, offset: 0, index: 1)
            enc.setBuffer(bufVBias, offset: 0, index: 2); enc.setBuffer(bufVOut, offset: 0, index: 3)
            enc.setBuffer(bufVOut, offset: 0, index: 4); enc.setBuffer(bufVOut16, offset: 0, index: 5)
            enc.setBytes(&pVit, length: MemoryLayout<GemmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (4096 + 63) / 64, height: (2040 + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        let gotVitRow0 = try MetalTestHarness.readBuf(bufVOut16, as: Float16.self, count: 16)
        let expVitRow0: [Float] = (0..<16).map { n in
            var acc = vBiasPtr[n]
            for k in 0..<1024 { acc += Float(vaPtr[k]) * Float(vbPtr[n * 1024 + k]) }
            let inner = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
            return 0.5 * acc * (1.0 + tanh(inner))
        }
        MetalTestHarness.assertFiniteMaxErr(gotVitRow0, expVitRow0, tol: 5e-3, label: "roofline gemm_fp16_vit(mode=1)")

        var pSwi = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        try bench("qmm_swiglu_uint4(128)", flops: 2.0 * 2.0 * Double(M * N * K), bytes: Double(2 * (N * K / 2 + N * K / 8))) { enc in
            enc.setComputePipelineState(ctx.pipelines.qmmSwiGLUUInt4G32)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg, offset: 0, index: 1)
            enc.setBuffer(bufSg, offset: 0, index: 2); enc.setBuffer(bufWu, offset: 0, index: 3)
            enc.setBuffer(bufSu, offset: 0, index: 4); enc.setBuffer(bufOut, offset: 0, index: 5)
            enc.setBytes(&pSwi, length: MemoryLayout<QmmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        var p8 = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
        try bench("qmm_int8_g32(128)", flops: 2.0 * Double(M * N * K), bytes: Double(N * K + N * K / 16)) { enc in
            enc.setComputePipelineState(ctx.pipelines.qmmInt8G32)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufW8, offset: 0, index: 1)
            enc.setBuffer(bufS8, offset: 0, index: 2); enc.setBuffer(bufOut, offset: 0, index: 3)
            enc.setBuffer(bufOut, offset: 0, index: 4); enc.setBytes(&p8, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        MetalTestHarness.fillSentinel(bufOut)
        var pMv = QmmParams(M: 1, N: UInt32(N), K: UInt32(K), addResidual: 0)
        try bench("qmv_uint4_g32(M=1)", flops: 2.0 * Double(N * K), bytes: Double(N * K / 2 + N * K / 8)) { enc in
            enc.setComputePipelineState(ctx.pipelines.qmvUInt4G32)
            enc.setBuffer(bufA, offset: 0, index: 0); enc.setBuffer(bufWg, offset: 0, index: 1)
            enc.setBuffer(bufSg, offset: 0, index: 2); enc.setBuffer(bufOut, offset: 0, index: 3)
            enc.setBuffer(bufOut, offset: 0, index: 4); enc.setBytes(&pMv, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        let gotQmv = try MetalTestHarness.readBuf(bufOut, as: Float16.self, count: 16)
        let expQmv: [Float] = (0..<16).map { n in
            var acc: Float = 0
            for byteIdx in 0..<(K / 2) {
                let pk = wgPtr[n * (K / 2) + byteIdx]
                let w0 = Float(Float16(pk & 0x0F) * Float16(0.02) + Float16(-0.15))
                let w1 = Float(Float16(pk >> 4) * Float16(0.02) + Float16(-0.15))
                acc += Float(aPtr[byteIdx * 2]) * w0 + Float(aPtr[byteIdx * 2 + 1]) * w1
            }
            return acc
        }
        MetalTestHarness.assertFiniteMaxErr(gotQmv, expQmv, tol: 1e-2, label: "roofline qmv_uint4_g32(M=1)")
    }

    // 8. Phase M2 Gate M-G1: MetalVisionEncoder across all 6 buckets — finite, non-zero, deterministic, zero repo writes!
    @Test(.enabled(if: MetalTestHarness.hasLocalWeights)) func visionEncoderAll6BucketsBenchmarkAndDump() throws {
        let ctx = try MetalTestHarness.context()
        let store = try MetalWeightStore(url: MetalTestHarness.weightsURL, device: ctx.device)
        let encoder = try MetalVisionEncoder(device: ctx.device, queue: ctx.queue, store: store, pipelines: ctx.pipelines)
        let decoded = try MetalTestHarness.sampleImage()

        for bucket in VisionBucket.allBuckets {
            let run1 = try encoder.encode(rgb: decoded.rgb, width: decoded.width, height: decoded.height, bucket: bucket)
            let run2 = try encoder.encode(rgb: decoded.rgb, width: decoded.width, height: decoded.height, bucket: bucket)
            let count = bucket.numTokens * 2560
            #expect(run1.numTokens == bucket.numTokens)
            #expect(run2.buffer.length >= count * 2)

            let v1 = try MetalTestHarness.readBuf(run1.buffer, as: Float16.self, count: count)
            let v2 = try MetalTestHarness.readBuf(run2.buffer, as: Float16.self, count: count)
            var normSq: Double = 0
            for i in 0..<count {
                #expect(v1[i].isFinite && v2[i].isFinite, "Non-finite vision embedding in \(bucket.name)[\(i)]")
                #expect(v1[i] == v2[i], "Vision encoder not deterministic in \(bucket.name)[\(i)]")
                let fv = Double(v1[i])
                normSq += fv * fv
            }
            #expect(normSq > 100.0, "Vision embeddings unexpectedly near-zero in \(bucket.name) (normSq=\(normSq))")
            print("[M-G1] MetalVisionEncoder \(bucket.name) (N=\(bucket.numPatches), T=\(bucket.numTokens)): \(String(format: "%.2f", run2.gpuMs)) ms GPU | norm=\(String(format: "%.1f", sqrt(normSq)))")
        }
    }

    // 9. Verify PrefixSession matches full one-way `decide` (raw probs, calibrated probs, betaUsed, repeat invariance!)
    @Test(.enabled(if: MetalTestHarness.hasLocalBundle)) func prefixSessionMatchesOneWayDecide() throws {
        let decider = try H2OMetalDecider(modelDir: MetalTestHarness.modelDir, weightsURL: MetalTestHarness.weightsURL)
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
        let fromPrefix2 = try decider.decideWithPrefix(
            session: session, type: .choice, instructions: instr, options: opts, useCalibrator: true
        )

        #expect(fullOneWay.choice == fromPrefix1.choice)
        #expect(fromPrefix1.choice == fromPrefix2.choice)
        #expect(fullOneWay.seqLen == fromPrefix1.seqLen)
        let maxDP = MetalTestHarness.assertFiniteMaxErr(fromPrefix1.rawProbsT1, fullOneWay.rawProbsT1, tol: 5e-3, label: "PrefixSession rawProbsT1")
        let maxRepeat = MetalTestHarness.assertFiniteMaxErr(fromPrefix2.rawProbsT1, fromPrefix1.rawProbsT1, tol: 1e-12, label: "PrefixSession repeat")

        if let pFull = fullOneWay.probabilities, let pPref = fromPrefix1.probabilities {
            #expect(pFull.keys == pPref.keys)
            for k in pFull.keys {
                #expect(abs((pFull[k] ?? 0) - (pPref[k] ?? 0)) < 1e-2, "PrefixSession calibrated prob[\(k)] drift")
            }
        } else {
            Issue.record("Missing calibrated probabilities")
        }
        if let b1 = fullOneWay.betaUsed, let b2 = fromPrefix1.betaUsed {
            #expect(abs(b1 - b2) < 5e-2, "PrefixSession betaUsed drift \(b1) vs \(b2)")
        } else {
            Issue.record("Missing betaUsed")
        }
        print(String(format: "[M4] PrefixSession parity vs full one-way: maxDP=%.2e repeatDiff=%.2e (%.2f ms)",
                     maxDP, maxRepeat, fromPrefix2.backboneMs))
    }

    // 10. Verify packed multi-request decideBatch & decideWithPrefixBatch match single-item decide (including calibrated probs & .noul!)
    @Test(.enabled(if: MetalTestHarness.hasLocalBundle)) func packedBatchAndPrefixBatchParity() async throws {
        let decider = try H2OMetalDecider(modelDir: MetalTestHarness.modelDir, weightsURL: MetalTestHarness.weightsURL)
        let opts1 = [
            H2OMetalDecider.OptionItem(name: "payments", description: "Payments & checkout service"),
            H2OMetalDecider.OptionItem(name: "web", description: "Marketing website"),
            H2OMetalDecider.OptionItem(name: "support", description: "General customer FAQ"),
        ]
        let opts2 = [
            H2OMetalDecider.OptionItem(name: "true", description: "the statement holds"),
            H2OMetalDecider.OptionItem(name: "false", description: "it does not"),
        ]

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
        for (idx, (s, b)) in zip(singleResults, batchResults).enumerated() {
            #expect(s.choice == b.choice)
            maxBatchDP = max(maxBatchDP, MetalTestHarness.assertFiniteMaxErr(b.rawProbsT1, s.rawProbsT1, tol: 5e-3, label: "decideBatch[\(idx)] raw"))
            if let sn = s.noul, let bn = b.noul {
                #expect(abs(sn - bn) < 5e-3, "decideBatch[\(idx)] noul drift \(sn) vs \(bn)")
            }
            if let sp = s.probabilities, let bp = b.probabilities {
                #expect(sp.keys == bp.keys)
                for k in sp.keys { #expect(abs((sp[k] ?? 0) - (bp[k] ?? 0)) < 1e-2) }
            }
            if let sb = s.betaUsed, let bb = b.betaUsed {
                #expect(abs(sb - bb) < 5e-2)
            }
        }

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
        #expect(batchP.count == singleP.count)
        var maxPrefixBatchDP = 0.0
        for (idx, (s, b)) in zip(singleP, batchP).enumerated() {
            #expect(s.choice == b.choice)
            maxPrefixBatchDP = max(maxPrefixBatchDP, MetalTestHarness.assertFiniteMaxErr(b.rawProbsT1, s.rawProbsT1, tol: 5e-3, label: "prefixBatch[\(idx)] raw"))
            if let sn = s.noul, let bn = b.noul {
                #expect(abs(sn - bn) < 5e-3, "prefixBatch[\(idx)] noul drift \(sn) vs \(bn)")
            }
            if let sp = s.probabilities, let bp = b.probabilities {
                #expect(sp.keys == bp.keys)
                for k in sp.keys { #expect(abs((sp[k] ?? 0) - (bp[k] ?? 0)) < 1e-2) }
            }
        }
        print(String(format: "[M4] Packed Batch parity: decideBatch maxDP=%.2e | prefixBatch maxDP=%.2e",
                     maxBatchDP, maxPrefixBatchDP))
    }

    // 11. Verify GDN Chunk Recurrence hits exact <= 16,384 B static TG memory AND executes with numerical parity!
    @Test func gdnChunkRecurrenceOccupancyAndParity() throws {
        let ctx = try MetalTestHarness.context()
        let recTG = ctx.pipelines.gdnChunkRecurrence.staticThreadgroupMemoryLength
        let wyTG = ctx.pipelines.gdnChunkWYPrepare.staticThreadgroupMemoryLength
        let mppRecTG = ctx.pipelines.gdnChunkRecurrenceMPP.staticThreadgroupMemoryLength
        let splitKTG = ctx.pipelines.flashAttnDecodeSplitKPart.staticThreadgroupMemoryLength
        print("[XC1] staticTG: gdn_rec=\(recTG) B | gdn_wy=\(wyTG) B | gdn_rec_mpp=\(mppRecTG) B | splitk_part=\(splitKTG) B")
        #expect(recTG <= 16_384, "gdn_chunk_recurrence staticTG=\(recTG) exceeds 16,384 B 2x occupancy ceiling!")
        #expect(wyTG <= 28_672, "gdn_chunk_wy_prepare staticTG=\(wyTG) unexpectedly large")
        #expect(mppRecTG <= 30_720, "gdn_chunk_recurrence_mpp staticTG=\(mppRecTG) exceeds safe 30 KB margin")
        #expect(splitKTG <= 8_192, "flash_attn_decode_splitk_part staticTG=\(splitKTG) unexpectedly large")

        // Also run a quick 2-chunk (S=70) parity check so occupancy + execution are verified together
        let S = 70
        var rng = MetalTestHarness.RNG(state: 0xABCDEF0123456789)
        let qkv = (0..<(S * 8192)).map { _ in rng.nextUniform() * 0.08 }
        let g = (0..<(S * 32)).map { _ in -abs(rng.nextUniform()) * 0.25 }
        let beta = (0..<(S * 32)).map { _ in abs(rng.nextUniform()) * 0.4 + 0.1 }
        let bQKV = try MetalTestHarness.makeBuf(ctx.device, qkv)
        let bG = try MetalTestHarness.makeBuf(ctx.device, g)
        let bB = try MetalTestHarness.makeBuf(ctx.device, beta)
        let bGC = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 32 * 4)
        let bW = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
        let bU = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
        let bQK = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 2 * 32 * 64 * 64 * 4)
        let bRec = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 32 * 128 * 128 * 4)
        let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4, fillByte: 0xA5)
        var gp = GdnParams(S: UInt32(S), useCache: 0)
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(ctx.pipelines.gdnChunkWYPrepare)
        enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
        enc.setBuffer(bB, offset: 0, index: 2); enc.setBuffer(bGC, offset: 0, index: 3)
        enc.setBuffer(bW, offset: 0, index: 4); enc.setBuffer(bU, offset: 0, index: 5)
        enc.setBuffer(bQK, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 2, height: 32, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(ctx.pipelines.gdnChunkRecurrence)
        enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bGC, offset: 0, index: 1)
        enc.setBuffer(bW, offset: 0, index: 2); enc.setBuffer(bU, offset: 0, index: 3)
        enc.setBuffer(bQK, offset: 0, index: 4); enc.setBuffer(bRec, offset: 0, index: 5)
        enc.setBuffer(bOut, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        try MetalTestHarness.commitAndCheck(cb, stage: "gdnChunkRecurrenceOccupancyAndParity")
        let gotOut = try MetalTestHarness.readBuf(bOut, as: Float.self, count: S * 4096)
        let ref = MetalTestHarness.cpuSerialGDN(qkv: qkv, g: g, beta: beta, S: S, heads: 0..<32)
        MetalTestHarness.assertFiniteMaxErr(gotOut, ref.out, tol: 1e-4, label: "gdn_chunk_recurrence(useCache=0)")
    }

    // 12. Verify aliased GPU scratch arena + lazy caches + outlier shrink + lazy vision encoder budgets
    @Test(.enabled(if: MetalTestHarness.hasLocalWeights)) func scratchArenaMemoryBudget() throws {
        let ctx = try MetalTestHarness.context()
        let arena512 = try MetalScratchArena(device: ctx.device, initialMaxSeq: 512)
        let mb512 = Double(arena512.allocatedBytes) / 1_048_576.0
        #expect(!arena512.hasStatefulCaches)
        #expect(mb512 < 75.0, "8 GB Mac initialMaxSeq=512 scratch arena took \(mb512) MiB (expected < 75 MiB)")

        // Grow for an outlier prompt, then verify shrinkToBaselineIfNeeded reclaims memory back to baseline!
        try arena512.ensureSeqCapacity(2048)
        #expect(arena512.maxSeq >= 2048)
        #expect(Double(arena512.allocatedBytes) / 1_048_576.0 > 200.0)
        try arena512.shrinkToBaselineIfNeeded()
        #expect(arena512.maxSeq == 512)
        #expect(Double(arena512.allocatedBytes) / 1_048_576.0 < 75.0)

        let arena1024 = try MetalScratchArena(device: ctx.device, initialMaxSeq: 1024)
        let mb1024 = Double(arena1024.allocatedBytes) / 1_048_576.0
        #expect(!arena1024.hasStatefulCaches)
        #expect(mb1024 < 140.0, "16 GB Mac initialMaxSeq=1024 scratch arena took \(mb1024) MiB (expected < 140 MiB)")

        try arena1024.ensureStatefulCaches()
        #expect(arena1024.hasStatefulCaches)
        let mb1024WithCaches = Double(arena1024.allocatedBytes) / 1_048_576.0
        #expect(mb1024WithCaches < 325.0, "Scratch + stateful caches took \(mb1024WithCaches) MiB (expected < 325 MiB)")

        // Invalid capacities & ceiling enforcement throw cleanly
        #expect(throws: MetalScratchArena.ArenaError.self) {
            _ = try MetalScratchArena(device: ctx.device, initialMaxSeq: 0)
        }
        #expect(throws: MetalScratchArena.ArenaError.self) {
            try arena512.ensureSeqCapacity(arena512.maxSeqCeiling + 1)
        }

        let store = try MetalWeightStore(url: MetalTestHarness.weightsURL, device: ctx.device)
        let vis = try MetalVisionEncoder(device: ctx.device, queue: ctx.queue, store: store, pipelines: ctx.pipelines)
        #expect(vis.allocatedScratchBytes == 0, "MetalVisionEncoder allocated \(vis.allocatedScratchBytes) B eagerly before encode()!")
        print(String(format: "[XC2] Arena scratch: S=512 %.1f MiB | S=1024 %.1f MiB (+caches %.1f MiB) | lazy Vision=0 B",
                     mb512, mb1024, mb1024WithCaches))
    }

    // 13. Verify Split-K GQA decode (16B-aligned stride 260, sentinel-filled) matches single-TG decode AND exact CPU FP32 reference!
    @Test func splitKDecodeAttentionParity() throws {
        let ctx = try MetalTestHarness.context()
        let kvLen = 603
        let S = 17
        var rng = MetalTestHarness.RNG()
        let Q = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Gate = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let K = (0..<(4 * kvLen * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let V = (0..<(4 * kvLen * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }

        let bQ = try MetalTestHarness.makeBuf(ctx.device, Q)
        let bG = try MetalTestHarness.makeBuf(ctx.device, Gate)
        let bK = try MetalTestHarness.makeBuf(ctx.device, K)
        let bV = try MetalTestHarness.makeBuf(ctx.device, V)
        let bRefOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * 256 * 2, fillByte: 0xA5)
        let bPart = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * 8 * 260 * 4, fillByte: 0xA5)
        let bSplitOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 16 * 256 * 2, fillByte: 0xA5)

        // CPU FP32 reference on all 16 heads (lastTokenOnly -> query row S-1)
        var cpuRef = [Float](repeating: 0, count: 16 * 256)
        for qh in 0..<16 {
            let kvh = qh >> 2
            let qOff = (qh * S + (S - 1)) * 256
            var scores = [Float](repeating: 0, count: kvLen)
            var m: Float = -1e30
            for kj in 0..<kvLen {
                var d: Float = 0
                let kOff = (kvh * kvLen + kj) * 256
                for x in 0..<256 { d += Float(Q[qOff + x]) * Float(K[kOff + x]) }
                scores[kj] = d * 0.0625
                m = max(m, scores[kj])
            }
            var l: Float = 0
            for kj in 0..<kvLen { scores[kj] = exp(scores[kj] - m); l += scores[kj] }
            for x in 0..<256 {
                var acc: Float = 0
                for kj in 0..<kvLen { acc += scores[kj] * Float(V[(kvh * kvLen + kj) * 256 + x]) }
                let gVal = 1.0 / (1.0 + exp(-Float(Gate[qOff + x])))
                cpuRef[qh * 256 + x] = (acc / l) * gVal
            }
        }

        var apBase = AttnParams(S: UInt32(S), kvLen: UInt32(kvLen), kvStride: UInt32(kvLen),
                                cacheOffset: UInt32(kvLen - S), isBidirectional: 0, lastTokenOnly: 1, splitK: 1)
        let cb0 = ctx.queue.makeCommandBuffer()!
        let enc0 = cb0.makeComputeCommandEncoder()!
        enc0.setComputePipelineState(ctx.pipelines.flashAttnDecodeGQA)
        enc0.setBuffer(bQ, offset: 0, index: 0); enc0.setBuffer(bG, offset: 0, index: 1)
        enc0.setBuffer(bK, offset: 0, index: 2); enc0.setBuffer(bV, offset: 0, index: 3)
        enc0.setBuffer(bRefOut, offset: 0, index: 4); enc0.setBytes(&apBase, length: MemoryLayout<AttnParams>.stride, index: 5)
        enc0.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc0.endEncoding()
        try MetalTestHarness.commitAndCheck(cb0, stage: "flashAttnDecodeGQA")
        let refOut = try MetalTestHarness.readBuf(bRefOut, as: Float16.self, count: 16 * 256)
        MetalTestHarness.assertFiniteMaxErr(refOut, cpuRef, tol: 3e-3, label: "decode GQA vs CPU FP32")

        for splitK in [2, 4, 8] {
            MetalTestHarness.fillSentinel(bPart)
            MetalTestHarness.fillSentinel(bSplitOut)
            var ap = apBase
            ap.splitK = UInt32(splitK)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.flashAttnDecodeSplitKPart)
            enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bK, offset: 0, index: 1)
            enc.setBuffer(bV, offset: 0, index: 2); enc.setBuffer(bPart, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: splitK, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.flashAttnDecodeSplitKReduce)
            enc.setBuffer(bPart, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bSplitOut, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "splitK=\(splitK)")

            let got = try MetalTestHarness.readBuf(bSplitOut, as: Float16.self, count: 16 * 256)
            let maxErr = MetalTestHarness.assertFiniteMaxErr(got, refOut.map { Float($0) }, tol: 5e-4, label: "Split-K=\(splitK) vs GQA")
            MetalTestHarness.assertFiniteMaxErr(got, cpuRef, tol: 3e-3, label: "Split-K=\(splitK) vs CPU FP32")
            print(String(format: "[XC3] Split-K decode (kvLen=%d, splitK=%d): maxErr=%.2e", kvLen, splitK, maxErr))
        }
    }

    // 14. Verify M1/M2 Low-Register Backbone FA2 matches standard FA2 AND CPU FP32 reference (sentinel-filled!)
    @Test func lowRegBackboneFA2Parity() throws {
        let ctx = try MetalTestHarness.context()
        let S = 73
        var rng = MetalTestHarness.RNG()
        let Q = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let Gate = (0..<(16 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.5) }
        let K = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }
        let V = (0..<(4 * S * 256)).map { _ in Float16(rng.nextUniform() * 0.3) }

        let bQ = try MetalTestHarness.makeBuf(ctx.device, Q)
        let bG = try MetalTestHarness.makeBuf(ctx.device, Gate)
        let bK = try MetalTestHarness.makeBuf(ctx.device, K)
        let bV = try MetalTestHarness.makeBuf(ctx.device, V)
        let bStd = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 16 * 256 * 2, fillByte: 0xA5)
        let bLow = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 16 * 256 * 2, fillByte: 0xA5)

        for isBi: UInt32 in [1, 0] {
            MetalTestHarness.fillSentinel(bStd)
            MetalTestHarness.fillSentinel(bLow)
            var ap = AttnParams(S: UInt32(S), kvLen: UInt32(S), kvStride: UInt32(S), isBidirectional: isBi)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.flashAttn2Backbone)
            enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
            enc.setBuffer(bStd, offset: 0, index: 4); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(ctx.pipelines.flashAttn2BackboneLowReg)
            enc.setBuffer(bQ, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bK, offset: 0, index: 2); enc.setBuffer(bV, offset: 0, index: 3)
            enc.setBuffer(bLow, offset: 0, index: 4); enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (S + 31) / 32, height: 16, depth: 2),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "lowRegFA2(isBi=\(isBi))")

            let std = try MetalTestHarness.readBuf(bStd, as: Float16.self, count: S * 16 * 256)
            let low = try MetalTestHarness.readBuf(bLow, as: Float16.self, count: S * 16 * 256)
            let maxErr = MetalTestHarness.assertFiniteMaxErr(low, std.map { Float($0) }, tol: 5e-4, label: "Low-Reg FA2(isBi=\(isBi)) vs std")

            // Spot-check exact CPU FP32 reference on rows [0, 31, 32, S-1] across heads [0, 15]
            var actCPU = [Float](), expCPU = [Float]()
            for qh in [0, 15] {
                let kvh = qh >> 2
                for qi in [0, 31, 32, S - 1] {
                    let lim = (isBi != 0) ? S : (qi + 1)
                    var scores = [Float](repeating: 0, count: lim)
                    var m: Float = -1e30
                    for kj in 0..<lim {
                        var d: Float = 0
                        for x in 0..<256 { d += Float(Q[(qh * S + qi) * 256 + x]) * Float(K[(kvh * S + kj) * 256 + x]) }
                        scores[kj] = d * 0.0625; m = max(m, scores[kj])
                    }
                    var l: Float = 0
                    for kj in 0..<lim { scores[kj] = exp(scores[kj] - m); l += scores[kj] }
                    for x in 0..<256 {
                        var acc: Float = 0
                        for kj in 0..<lim { acc += scores[kj] * Float(V[(kvh * S + kj) * 256 + x]) }
                        let gVal = 1.0 / (1.0 + exp(-Float(Gate[(qh * S + qi) * 256 + x])))
                        actCPU.append(Float(low[(qi * 16 + qh) * 256 + x]))
                        expCPU.append((acc / l) * gVal)
                    }
                }
            }
            MetalTestHarness.assertFiniteMaxErr(actCPU, expCPU, tol: 3e-3, label: "Low-Reg FA2(isBi=\(isBi)) vs CPU FP32")
            print(String(format: "[XC4] Low-Reg Backbone FA2 (isBi=%u): maxErr=%.2e", isBi, maxErr))
        }
    }

    // 15. Verify M5/M6 NAX native quantized MPP (`K = 256` -> 128 B row stride for uint4b_format!) + BM=128 tiled kernels!
    @Test func naxNativeQuantMatMulAndTiledM128Parity() throws {
        let ctx = try MetalTestHarness.context()
        let M = 137, N = 96, K = 256 // K % 256 == 0 satisfies Metal 4 MPP uint4b_format 128-byte stride requirement!
        let nGroups = K / 32
        var rng = MetalTestHarness.RNG()
        let a = (0..<(M * K)).map { _ in Float16(rng.nextUniform() * 0.4) }
        let resid = (0..<(M * N)).map { _ in Float16(rng.nextUniform() * 0.2) }
        let bias = (0..<N).map { _ in rng.nextUniform() * 0.15 }
        let bDense = (0..<(N * K)).map { _ in Float16(rng.nextUniform() * 0.4) }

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

        // UInt4_g32 with deliberately asymmetric even (0..5) vs odd (10..15 incl 0xF) nibbles!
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
                    let q0: UInt8 = (j == 0) ? 0 : UInt8(min(5, Int(abs(rng.nextUniform()) * 5.99)))
                    let q1: UInt8 = (j == 0) ? 15 : UInt8(min(15, 10 + Int(abs(rng.nextUniform()) * 5.99)))
                    wq4[n * (K / 2) + (g * 32 + j) / 2] = q0 | (q1 << 4)
                    w4Ref[n * K + g * 32 + j] = Float(q0) * Float(sc) + Float(mn)
                    w4Ref[n * K + g * 32 + j + 1] = Float(q1) * Float(sc) + Float(mn)

                    let u0: UInt8 = (j == 0) ? 0 : UInt8(min(5, Int(abs(rng.nextUniform()) * 5.99)))
                    let u1: UInt8 = (j == 0) ? 15 : UInt8(min(15, 10 + Int(abs(rng.nextUniform()) * 5.99)))
                    wq4u[n * (K / 2) + (g * 32 + j) / 2] = u0 | (u1 << 4)
                    w4uRef[n * K + g * 32 + j] = Float(u0) * Float(scu) + Float(mnu)
                    w4uRef[n * K + g * 32 + j + 1] = Float(u1) * Float(scu) + Float(mnu)
                }
            }
        }

        let bA = try MetalTestHarness.makeBuf(ctx.device, a)
        let bRes = try MetalTestHarness.makeBuf(ctx.device, resid)
        let bBias = try MetalTestHarness.makeBuf(ctx.device, bias)
        let bDenseBuf = try MetalTestHarness.makeBuf(ctx.device, bDense)
        let bW8 = try MetalTestHarness.makeBuf(ctx.device, wq8)
        let bS8 = try MetalTestHarness.makeBuf(ctx.device, sc8)
        let bW8u = try MetalTestHarness.makeBuf(ctx.device, wq8u)
        let bS8u = try MetalTestHarness.makeBuf(ctx.device, sc8u)
        let bW4 = try MetalTestHarness.makeBuf(ctx.device, wq4)
        let bS4 = try MetalTestHarness.makeBuf(ctx.device, sm4)
        let bW4u = try MetalTestHarness.makeBuf(ctx.device, wq4u)
        let bS4u = try MetalTestHarness.makeBuf(ctx.device, sm4u)

        let aF32 = a.map { Float($0) }
        func refMatMul(_ W: [Float], addRes: Bool) -> [Float] {
            var wT = [Float](repeating: 0, count: K * N)
            vDSP_mtrans(W, 1, &wT, 1, vDSP_Length(K), vDSP_Length(N))
            var out = [Float](repeating: 0, count: M * N)
            vDSP_mmul(aF32, 1, wT, 1, &out, 1, vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))
            if addRes {
                for i in 0..<(M * N) { out[i] += Float(resid[i]) }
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

        func runQMM(_ pso: MTLComputePipelineState, bm: Int, W: MTLBuffer, S: MTLBuffer, expected: [Float], label: String) throws {
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 1)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(W, offset: 0, index: 1)
            enc.setBuffer(S, offset: 0, index: 2); enc.setBuffer(bRes, offset: 0, index: 3)
            enc.setBuffer(bOut, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: label)
            let got = try MetalTestHarness.readBuf(bOut, as: Float16.self, count: M * N)
            let (err, rel) = MetalTestHarness.assertFiniteRelErr(got, expected, tol: 5e-3, label: label)
            print("[XC5] \(label.padding(toLength: 28, withPad: " ", startingAt: 0)) maxErr=\(String(format: "%.2e", err)) rel=\(String(format: "%.2e", rel))")
        }

        func runSwi(_ pso: MTLComputePipelineState, bm: Int, Wg: MTLBuffer, Sg: MTLBuffer, Wu: MTLBuffer, Su: MTLBuffer, expected: [Float], tol: Float = 5e-3, label: String) throws {
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            var qp = QmmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), addResidual: 0)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(Wg, offset: 0, index: 1)
            enc.setBuffer(Sg, offset: 0, index: 2); enc.setBuffer(Wu, offset: 0, index: 3)
            enc.setBuffer(Su, offset: 0, index: 4); enc.setBuffer(bOut, offset: 0, index: 5)
            enc.setBytes(&qp, length: MemoryLayout<QmmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: label)
            let got = try MetalTestHarness.readBuf(bOut, as: Float16.self, count: M * N)
            let (err, rel) = MetalTestHarness.assertFiniteRelErr(got, expected, tol: tol, label: label)
            print("[XC5] \(label.padding(toLength: 28, withPad: " ", startingAt: 0)) maxErr=\(String(format: "%.2e", err)) rel=\(String(format: "%.2e", rel))")
        }

        do {
            let bOut32 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 4, fillByte: 0xA5)
            let bOut16 = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: M * N * 2, fillByte: 0xA5)
            var gp = GemmParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), epilogueMode: 0)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ctx.pipelines.gemmFP16MPPM128)
            enc.setBuffer(bA, offset: 0, index: 0); enc.setBuffer(bDenseBuf, offset: 0, index: 1)
            enc.setBuffer(bBias, offset: 0, index: 2); enc.setBuffer(bOut32, offset: 0, index: 3)
            enc.setBuffer(bOut32, offset: 0, index: 4); enc.setBuffer(bOut16, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GemmParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: (M + 127) / 128, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "gemm_fp16_mpp_m128")
            let got = try MetalTestHarness.readBuf(bOut32, as: Float.self, count: M * N)
            var expDense = refMatMul(bDense.map { Float($0) }, addRes: false)
            for m in 0..<M { for n in 0..<N { expDense[m * N + n] += bias[n] } }
            let err = MetalTestHarness.assertFiniteMaxErr(got, expDense, tol: 3e-3, label: "gemm_fp16_mpp_m128")
            print("[XC5] \("gemm_fp16_mpp_m128".padding(toLength: 28, withPad: " ", startingAt: 0)) maxErr=\(String(format: "%.2e", err))")
        }

        try runQMM(ctx.pipelines.qmmInt8G32M128, bm: 128, W: bW8, S: bS8, expected: exp8, label: "qmm_int8_g32_m128")
        try runQMM(ctx.pipelines.qmmUInt4G32M128, bm: 128, W: bW4, S: bS4, expected: exp4, label: "qmm_uint4_g32_m128")
        try runSwi(ctx.pipelines.qmmSwiGLUInt8G32M128, bm: 128, Wg: bW8, Sg: bS8, Wu: bW8u, Su: bS8u, expected: expSwi8, tol: 2.5e-2, label: "qmm_swiglu_int8_g32_m128")
        try runSwi(ctx.pipelines.qmmSwiGLUUInt4G32M128, bm: 128, Wg: bW4, Sg: bS4, Wu: bW4u, Su: bS4u, expected: expSwi4, tol: 5e-3, label: "qmm_swiglu_uint4_g32_m128")

        try runQMM(ctx.pipelines.qmmInt8G32NAX, bm: 64, W: bW8, S: bS8, expected: exp8, label: "qmm_int8_g32_nax")
        try runQMM(ctx.pipelines.qmmInt8G32NAXM128, bm: 128, W: bW8, S: bS8, expected: exp8, label: "qmm_int8_g32_nax_m128")
        try runQMM(ctx.pipelines.qmmUInt4G32NAX, bm: 64, W: bW4, S: bS4, expected: exp4, label: "qmm_uint4_g32_nax")
        try runQMM(ctx.pipelines.qmmUInt4G32NAXM128, bm: 128, W: bW4, S: bS4, expected: exp4, label: "qmm_uint4_g32_nax_m128")
        try runSwi(ctx.pipelines.qmmSwiGLUInt8G32NAX, bm: 64, Wg: bW8, Sg: bS8, Wu: bW8u, Su: bS8u, expected: expSwi8, label: "qmm_swiglu_int8_g32_nax")
        try runSwi(ctx.pipelines.qmmSwiGLUInt8G32NAXM128, bm: 128, Wg: bW8, Sg: bS8, Wu: bW8u, Su: bS8u, expected: expSwi8, label: "qmm_swiglu_int8_g32_nax_m128")
        try runSwi(ctx.pipelines.qmmSwiGLUUInt4G32NAX, bm: 64, Wg: bW4, Sg: bS4, Wu: bW4u, Su: bS4u, expected: expSwi4, label: "qmm_swiglu_uint4_g32_nax")
        try runSwi(ctx.pipelines.qmmSwiGLUUInt4G32NAXM128, bm: 128, Wg: bW4, Sg: bS4, Wu: bW4u, Su: bS4u, expected: expSwi4, label: "qmm_swiglu_uint4_g32_nax_m128")
    }

    // 16. Verify M5/M6 NAX MPP GatedDeltaNet matches simdgroup_matrix AND CPU FP32 reference + `useCache == 2` read-only invariance!
    @Test func naxMPPGatedDeltaNetParity() throws {
        let ctx = try MetalTestHarness.context()
        let S = 100
        var rng = MetalTestHarness.RNG()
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

        let bQKV = try MetalTestHarness.makeBuf(ctx.device, qkvAct)
        let bG = try MetalTestHarness.makeBuf(ctx.device, gIn)
        let bBeta = try MetalTestHarness.makeBuf(ctx.device, betaIn)
        let nChunks = (S + 63) / 64

        func runGDN(useMPP: Bool, useCache: UInt32) throws -> (out: [Float], state: [Float]) {
            let bGC = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 32 * 4)
            let bW = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
            let bU = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4)
            let bQK = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: nChunks * 32 * 64 * 64 * 4)
            let bRec = (useCache != 0)
                ? try MetalTestHarness.makeBuf(ctx.device, initRec)
                : try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: 32 * 128 * 128 * 4)
            let bOut = try MetalTestHarness.makeEmptyBuf(ctx.device, bytes: S * 4096 * 4, fillByte: 0xA5)
            var gp = GdnParams(S: UInt32(S), useCache: useCache)
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(useMPP ? ctx.pipelines.gdnChunkWYPrepareMPP : ctx.pipelines.gdnChunkWYPrepare)
            enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bG, offset: 0, index: 1)
            enc.setBuffer(bBeta, offset: 0, index: 2); enc.setBuffer(bGC, offset: 0, index: 3)
            enc.setBuffer(bW, offset: 0, index: 4); enc.setBuffer(bU, offset: 0, index: 5)
            enc.setBuffer(bQK, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: nChunks, height: 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(useMPP ? ctx.pipelines.gdnChunkRecurrenceMPP : ctx.pipelines.gdnChunkRecurrence)
            enc.setBuffer(bQKV, offset: 0, index: 0); enc.setBuffer(bGC, offset: 0, index: 1)
            enc.setBuffer(bW, offset: 0, index: 2); enc.setBuffer(bU, offset: 0, index: 3)
            enc.setBuffer(bQK, offset: 0, index: 4); enc.setBuffer(bRec, offset: 0, index: 5)
            enc.setBuffer(bOut, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GdnParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 4, height: 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            try MetalTestHarness.commitAndCheck(cb, stage: "gdn(mpp=\(useMPP),cache=\(useCache))")
            return (
                try MetalTestHarness.readBuf(bOut, as: Float.self, count: S * 4096),
                try MetalTestHarness.readBuf(bRec, as: Float.self, count: 32 * 128 * 128)
            )
        }

        for useCache: UInt32 in [0, 1, 2] {
            let ref = try runGDN(useMPP: false, useCache: useCache)
            let mpp = try runGDN(useMPP: true, useCache: useCache)
            let cpu = MetalTestHarness.cpuSerialGDN(
                qkv: qkvAct, g: gIn, beta: betaIn, S: S, heads: 0..<32,
                initState: (useCache != 0) ? initRec : nil
            )
            let maxOutErr = MetalTestHarness.assertFiniteMaxErr(mpp.out, ref.out, tol: 1e-4, label: "MPP GDN vs simdgroup (cache=\(useCache))")
            MetalTestHarness.assertFiniteMaxErr(mpp.out, cpu.out, tol: 1e-4, label: "MPP GDN vs CPU FP32 (cache=\(useCache))")

            var maxStateErr: Float = 0
            if useCache == 1 {
                maxStateErr = MetalTestHarness.assertFiniteMaxErr(mpp.state, ref.state, tol: 1e-4, label: "MPP GDN state vs simdgroup")
                MetalTestHarness.assertFiniteMaxErr(mpp.state, cpu.state, tol: 1e-4, label: "MPP GDN state vs CPU FP32")
            } else if useCache == 2 {
                // Read-only cache mode MUST NOT mutate rec_state!
                #expect(ref.state == initRec, "gdn_chunk_recurrence(useCache=2) mutated rec_state!")
                #expect(mpp.state == initRec, "gdn_chunk_recurrence_mpp(useCache=2) mutated rec_state!")
            }
            print(String(format: "[XC6] NAX MPP GDN (S=%d, useCache=%u): maxOutErr=%.2e maxStateErr=%.2e", S, useCache, maxOutErr, maxStateErr))
        }
    }

    // 17. End-to-End Cross-Chip Profile Parity (raw probs, calibrated probs, betaUsed across all 6 chip profiles!)
    @Test(.enabled(if: MetalTestHarness.hasLocalBundle)) func crossChipProfileEndToEndParity() throws {
        let opts = [
            H2OMetalDecider.OptionItem(name: "payments", description: "Payments & checkout service"),
            H2OMetalDecider.OptionItem(name: "web", description: "Marketing website"),
            H2OMetalDecider.OptionItem(name: "support", description: "General customer FAQ"),
        ]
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
            let decider = try H2OMetalDecider(modelDir: MetalTestHarness.modelDir, weightsURL: MetalTestHarness.weightsURL, profile: prof, naxMode: prof.naxMode)
            let res = try decider.decide(type: .choice, stateText: longState, instructions: instr, options: opts, bidirectional: true)
            let padName = name.padding(toLength: 14, withPad: " ", startingAt: 0)
            if let base = baseline {
                #expect(res.choice == base.choice, "Profile \(name) chose \(res.choice ?? "nil") vs baseline \(base.choice ?? "nil")")
                let maxDP = MetalTestHarness.assertFiniteMaxErr(res.rawProbsT1, base.rawProbsT1, tol: 5e-3, label: "Profile \(name) rawProbsT1")
                if let bp = base.probabilities, let rp = res.probabilities {
                    #expect(bp.keys == rp.keys)
                    for k in bp.keys { #expect(abs((bp[k] ?? 0) - (rp[k] ?? 0)) < 1e-2) }
                } else {
                    Issue.record("Missing calibrated probabilities for profile \(name)")
                }
                if let bb = base.betaUsed, let rb = res.betaUsed {
                    #expect(abs(bb - rb) < 5e-2)
                }
                print("[XC7] Profile \(padName) (S=\(res.seqLen)): choice=\(res.choice ?? "nil") maxDP=\(String(format: "%.2e", maxDP)) arena=\(String(format: "%.1f", Double(decider.arenaAllocatedBytes) / 1_048_576.0)) MiB")
            } else {
                baseline = res
                #expect(res.rawProbsT1.count == opts.count && MetalTestHarness.allFinite(res.rawProbsT1))
                print("[XC7] Profile \(padName) (S=\(res.seqLen)): choice=\(res.choice ?? "nil") [baseline] arena=\(String(format: "%.1f", Double(decider.arenaAllocatedBytes) / 1_048_576.0)) MiB")
            }
        }
    }
}
