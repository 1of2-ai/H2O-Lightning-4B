import Foundation
import Metal

/// Zero-allocation preallocated GPU scratch arena and persistent Box / PrefixSession state buffers.
public final class MetalScratchArena: @unchecked Sendable {
    public let device: MTLDevice
    public private(set) var maxSeq: Int
    public private(set) var maxBatch: Int
    public let boxCtx: Int

    // Host-shared tiny I/O staging buffers
    public private(set) var inputIds: MTLBuffer
    public private(set) var imgMap: MTLBuffer
    public private(set) var ropeCos: MTLBuffer
    public private(set) var ropeSin: MTLBuffer
    public var multiImgConcat: MTLBuffer
    public private(set) var logitsFP32: MTLBuffer     // [maxBatch * 288] float
    public private(set) var auxResFP16: MTLBuffer     // [maxBatch * 4 * 2560] half

    // GPU-private per-forward-pass activation buffers (grown automatically if S > maxSeq)
    public private(set) var resid: MTLBuffer       // [S, 2560] half
    public private(set) var normed: MTLBuffer      // [S, 2560] half
    public private(set) var blockDelta: MTLBuffer  // [S, 2560] half
    public private(set) var mlpMid: MTLBuffer      // [S, 9216] half
    public private(set) var mlpOut: MTLBuffer      // [S, 2560] half

    // Shared projection / attention / GDN scratch (reused cleanly across layers)
    public private(set) var qkvz: MTLBuffer        // [S, 12288] half (also holds Full-Attn qgkv [S, 10240])
    public private(set) var ab: MTLBuffer          // [S, 64] half
    public private(set) var qkvAct: MTLBuffer      // [S, 8192] float
    public private(set) var gdnG: MTLBuffer        // [S, 32] float
    public private(set) var gdnBeta: MTLBuffer     // [S, 32] float
    public private(set) var gdnGCum: MTLBuffer     // [S, 32] float
    public private(set) var gdnW: MTLBuffer        // [S, 4096] float
    public private(set) var gdnU: MTLBuffer        // [S, 4096] float
    public private(set) var gdnQK: MTLBuffer       // [ceil(S/64), 32, 64, 64] float
    public private(set) var gdnCoreOut: MTLBuffer  // [S, 4096] float
    public private(set) var attnOut: MTLBuffer     // [S, 4096] half
    public private(set) var attnQ: MTLBuffer       // [S, 16, 256] half
    public private(set) var attnGate: MTLBuffer    // [S, 16, 256] half
    public private(set) var attnKScratch: MTLBuffer // [S, 4, 256] half
    public private(set) var attnVScratch: MTLBuffer // [S, 4, 256] half

    // Persistent stateful caches for Box decode & PrefixSession (boxCtx = 4096)
    public let kCache: MTLBuffer       // 8 * [boxCtx, 4, 256] half
    public let vCache: MTLBuffer       // 8 * [boxCtx, 4, 256] half
    public let convStates: MTLBuffer   // 24 * [4, 8192] half
    public let recStates: MTLBuffer    // 24 * [32, 128, 128] float

    public let kLayerStride: Int
    public let convLayerStride: Int
    public let recLayerStride: Int

    public init(device: MTLDevice, initialMaxSeq: Int = 4096, boxCtx: Int = 4096, initialMaxBatch: Int = 32) {
        self.device = device
        self.maxSeq = initialMaxSeq
        self.maxBatch = initialMaxBatch
        self.boxCtx = boxCtx

        func priv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
        }
        func shared(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModeShared)!
        }

        let S = initialMaxSeq
        self.inputIds = shared(S * 4)
        self.imgMap = shared(S * 4)
        self.ropeCos = shared(S * 64 * 2)
        self.ropeSin = shared(S * 64 * 2)
        self.multiImgConcat = shared(4 * 920 * 2560 * 2)
        self.logitsFP32 = shared(initialMaxBatch * 288 * 4)
        self.auxResFP16 = shared(initialMaxBatch * 4 * 2560 * 2)

        self.resid = priv(S * 2560 * 2)
        self.normed = priv(S * 2560 * 2)
        self.blockDelta = priv(S * 2560 * 2)
        self.mlpMid = priv(S * 9216 * 2)
        self.mlpOut = priv(S * 2560 * 2)

        self.qkvz = priv(S * 12288 * 2)
        self.ab = priv(S * 64 * 2)
        self.qkvAct = priv(S * 8192 * 4)
        self.gdnG = priv(S * 32 * 4)
        self.gdnBeta = priv(S * 32 * 4)
        self.gdnGCum = priv(S * 32 * 4)
        self.gdnW = priv(S * 4096 * 4)
        self.gdnU = priv(S * 4096 * 4)
        self.gdnQK = priv(((S + 63) / 64) * 32 * 64 * 64 * 4)
        self.gdnCoreOut = priv(S * 4096 * 4)
        self.attnOut = priv(S * 4096 * 2)
        self.attnQ = priv(S * 16 * 256 * 2)
        self.attnGate = priv(S * 16 * 256 * 2)
        self.attnKScratch = priv(S * 4 * 256 * 2)
        self.attnVScratch = priv(S * 4 * 256 * 2)

        self.kLayerStride = boxCtx * 4 * 256 * 2
        self.convLayerStride = 4 * 8192 * 2
        self.recLayerStride = 32 * 128 * 128 * 4

        self.kCache = priv(8 * kLayerStride)
        self.vCache = priv(8 * kLayerStride)
        self.convStates = priv(24 * convLayerStride)
        self.recStates = priv(24 * recLayerStride)
    }

    public func ensureBatchCapacity(_ needed: Int) {
        guard needed > maxBatch else { return }
        let B = max(needed, maxBatch * 2)
        self.maxBatch = B
        self.logitsFP32 = device.makeBuffer(length: B * 288 * 4, options: .storageModeShared)!
        self.auxResFP16 = device.makeBuffer(length: B * 4 * 2560 * 2, options: .storageModeShared)!
    }

    public func ensureSeqCapacity(_ needed: Int) {
        guard needed > maxSeq else { return }
        let S = max(needed, maxSeq * 2)
        self.maxSeq = S
        func priv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModePrivate)!
        }
        func shared(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(bytes, 256), options: .storageModeShared)!
        }
        self.inputIds = shared(S * 4)
        self.imgMap = shared(S * 4)
        self.ropeCos = shared(S * 64 * 2)
        self.ropeSin = shared(S * 64 * 2)
        self.resid = priv(S * 2560 * 2)
        self.normed = priv(S * 2560 * 2)
        self.blockDelta = priv(S * 2560 * 2)
        self.mlpMid = priv(S * 9216 * 2)
        self.mlpOut = priv(S * 2560 * 2)
        self.qkvz = priv(S * 12288 * 2)
        self.ab = priv(S * 64 * 2)
        self.qkvAct = priv(S * 8192 * 4)
        self.gdnG = priv(S * 32 * 4)
        self.gdnBeta = priv(S * 32 * 4)
        self.gdnGCum = priv(S * 32 * 4)
        self.gdnW = priv(S * 4096 * 4)
        self.gdnU = priv(S * 4096 * 4)
        self.gdnQK = priv(((S + 63) / 64) * 32 * 64 * 64 * 4)
        self.gdnCoreOut = priv(S * 4096 * 4)
        self.attnOut = priv(S * 4096 * 2)
        self.attnQ = priv(S * 16 * 256 * 2)
        self.attnGate = priv(S * 16 * 256 * 2)
        self.attnKScratch = priv(S * 4 * 256 * 2)
        self.attnVScratch = priv(S * 4 * 256 * 2)
    }

    public func zeroCaches(commandBuffer cb: MTLCommandBuffer) {
        let blit = cb.makeBlitCommandEncoder()!
        blit.fill(buffer: kCache, range: 0..<kCache.length, value: 0)
        blit.fill(buffer: vCache, range: 0..<vCache.length, value: 0)
        blit.fill(buffer: convStates, range: 0..<convStates.length, value: 0)
        blit.fill(buffer: recStates, range: 0..<recStates.length, value: 0)
        blit.endEncoding()
    }
}
