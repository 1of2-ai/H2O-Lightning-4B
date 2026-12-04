import Foundation
import Metal

/// Zero-allocation, memory-aliased GPU scratch arena and lazily allocated stateful Box / PrefixSession caches.
///
/// Reduces eager GPU scratch footprint from ~910 MiB (unaliased S=4096 + eager caches) down to:
///   - ~68 MiB on 8 GB Macs (`initialMaxSeq = 512`, text-only)
///   - ~130 MiB on 16–32 GB Macs (`initialMaxSeq = 1024`, text-only)
/// while auto-growing cleanly for longer prompts and lazily allocating persistent caches on first
/// `makePrefixSession` or `localizeBox` call.
public final class MetalScratchArena: @unchecked Sendable {
    public struct BufferSlice: @unchecked Sendable {
        public let buffer: MTLBuffer
        public let offset: Int

        public init(buffer: MTLBuffer, offset: Int = 0) {
            self.buffer = buffer
            self.offset = offset
        }

        @inline(__always)
        public func shifted(by delta: Int) -> BufferSlice {
            BufferSlice(buffer: buffer, offset: offset + delta)
        }
    }

    public let device: MTLDevice
    public private(set) var maxSeq: Int
    public private(set) var maxBatch: Int
    public let boxCtx: Int

    // Host-shared tiny I/O staging buffers
    public private(set) var inputIds: MTLBuffer
    public private(set) var imgMap: MTLBuffer
    public private(set) var ropeCos: MTLBuffer
    public private(set) var ropeSin: MTLBuffer
    public var multiImgConcat: MTLBuffer              // 256 B dummy until multi-image (>1) call
    public private(set) var logitsFP32: MTLBuffer     // [maxBatch * 288] float
    public private(set) var auxResFP16: MTLBuffer     // [maxBatch * 4 * 2560] half

    // Always-live core activation buffers (mlpOut aliases blockDelta — disjoint live ranges!)
    public private(set) var resid: MTLBuffer          // [S, 2560] half
    public private(set) var normed: MTLBuffer         // [S, 2560] half
    public private(set) var blockDelta: MTLBuffer     // [S, 2560] half
    public var mlpOut: MTLBuffer { blockDelta }

    // Single 256-byte-aligned private workspace shared by mutually exclusive GDN, Full-Attn, and MLP subblocks!
    public private(set) var workspace: MTLBuffer

    // GDN subblock views inside `workspace`
    public private(set) var qkvz: BufferSlice         // [S, 12288] half
    public private(set) var ab: BufferSlice           // [S, 64] half
    public private(set) var qkvAct: BufferSlice       // [S, 8192] float
    public private(set) var gdnG: BufferSlice         // [S, 32] float
    public private(set) var gdnBeta: BufferSlice      // [S, 32] float
    public private(set) var gdnGCum: BufferSlice      // [S, 32] float
    public private(set) var gdnW: BufferSlice         // [S, 4096] float
    public private(set) var gdnU: BufferSlice         // [S, 4096] float
    public private(set) var gdnQK: BufferSlice        // [ceil(S/64), 32, 64, 64] float
    public private(set) var gdnCoreOut: BufferSlice   // [S, 4096] float
    public private(set) var gdnAttnOut: BufferSlice   // [S, 4096] half (aliases gdnW — live after recurrence!)

    // Full-Attention subblock views inside `workspace` (disjoint from GDN and MLP; qgkv preserved across batch loop!)
    public private(set) var attnQgkv: BufferSlice     // [S, 10240] half (offset 0)
    public private(set) var attnQ: BufferSlice        // [S, 16, 256] half
    public private(set) var attnGate: BufferSlice     // [S, 16, 256] half
    public private(set) var attnKScratch: BufferSlice // [S, 4, 256] half
    public private(set) var attnVScratch: BufferSlice // [S, 4, 256] half
    public private(set) var attnOut: BufferSlice      // [S, 4096] half
    public private(set) var splitKScratch: BufferSlice // [16, 8, 260] float (133 KB fixed, 16B-aligned for Split-K decode)

    // MLP subblock view inside `workspace` (offset 0 — disjoint from GDN and Full-Attn!)
    public private(set) var mlpMid: BufferSlice       // [S, 9216] half

    // Lazily allocated persistent stateful caches for Box decode & PrefixSession (177.5 MiB only when needed!)
    private var _kCache: MTLBuffer?
    private var _vCache: MTLBuffer?
    private var _convStates: MTLBuffer?
    private var _recStates: MTLBuffer?

    public var hasStatefulCaches: Bool { _kCache != nil }
    public var kCache: MTLBuffer { ensureStatefulCaches(); return _kCache! }
    public var vCache: MTLBuffer { ensureStatefulCaches(); return _vCache! }
    public var convStates: MTLBuffer { ensureStatefulCaches(); return _convStates! }
    public var recStates: MTLBuffer { ensureStatefulCaches(); return _recStates! }

    public let kLayerStride: Int
    public let convLayerStride: Int
    public let recLayerStride: Int

    private static func align256(_ n: Int) -> Int {
        (max(n, 256) + 255) & ~255
    }

    private static func buildWorkspace(device: MTLDevice, S: Int) -> (
        buf: MTLBuffer,
        qkvz: Int, ab: Int, qkvAct: Int, gdnG: Int, gdnBeta: Int, gdnGCum: Int,
        gdnW: Int, gdnU: Int, gdnQK: Int, gdnCoreOut: Int,
        attnQ: Int, attnGate: Int, attnK: Int, attnV: Int, attnOut: Int, splitK: Int
    ) {
        // 1. GDN layout
        var g = 0
        func gAlloc(_ bytes: Int) -> Int { let off = g; g += align256(bytes); return off }
        let qkvzOff = gAlloc(S * 12288 * 2)
        let abOff = gAlloc(S * 64 * 2)
        let qkvActOff = gAlloc(S * 8192 * 4)
        let gdnGOff = gAlloc(S * 32 * 4)
        let gdnBetaOff = gAlloc(S * 32 * 4)
        let gdnGCumOff = gAlloc(S * 32 * 4)
        let gdnWOff = gAlloc(S * 4096 * 4)
        let gdnUOff = gAlloc(S * 4096 * 4)
        let gdnQKOff = gAlloc(((S + 63) / 64) * 32 * 64 * 64 * 4)
        let gdnCoreOutOff = gAlloc(S * 4096 * 4)
        let gdnTotal = g

        // 2. Full-Attn layout (starts at 0 for qgkv, disjoint slices after qgkv so packed batch loop never overwrites qgkv!)
        var a = 0
        func aAlloc(_ bytes: Int) -> Int { let off = a; a += align256(bytes); return off }
        _ = aAlloc(S * 10240 * 2) // attnQgkv @ 0
        let attnQOff = aAlloc(S * 16 * 256 * 2)
        let attnGateOff = aAlloc(S * 16 * 256 * 2)
        let attnKOff = aAlloc(S * 4 * 256 * 2)
        let attnVOff = aAlloc(S * 4 * 256 * 2)
        let attnOutOff = aAlloc(S * 4096 * 2)
        let splitKOff = aAlloc(16 * 8 * 260 * 4) // max splitK=8: [16 heads, 8 splits, (m, l, pad, pad, O[256])] float (16B aligned)
        let attnTotal = a

        // 3. MLP layout: mlpMid [S, 9216] half @ 0
        let mlpTotal = align256(S * 9216 * 2)

        let totalBytes = max(gdnTotal, max(attnTotal, mlpTotal))
        let buf = device.makeBuffer(length: totalBytes, options: .storageModePrivate)!
        return (
            buf,
            qkvzOff, abOff, qkvActOff, gdnGOff, gdnBetaOff, gdnGCumOff,
            gdnWOff, gdnUOff, gdnQKOff, gdnCoreOutOff,
            attnQOff, attnGateOff, attnKOff, attnVOff, attnOutOff, splitKOff
        )
    }

    public init(device: MTLDevice, initialMaxSeq: Int = 1024, boxCtx: Int = 4096, initialMaxBatch: Int = 32) {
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
        self.multiImgConcat = priv(256) // lazily grown only when encodedImages.count > 1
        self.logitsFP32 = shared(initialMaxBatch * 288 * 4)
        self.auxResFP16 = shared(initialMaxBatch * 4 * 2560 * 2)

        self.resid = priv(S * 2560 * 2)
        self.normed = priv(S * 2560 * 2)
        self.blockDelta = priv(S * 2560 * 2)

        let ws = Self.buildWorkspace(device: device, S: S)
        self.workspace = ws.buf
        self.qkvz = BufferSlice(buffer: ws.buf, offset: ws.qkvz)
        self.ab = BufferSlice(buffer: ws.buf, offset: ws.ab)
        self.qkvAct = BufferSlice(buffer: ws.buf, offset: ws.qkvAct)
        self.gdnG = BufferSlice(buffer: ws.buf, offset: ws.gdnG)
        self.gdnBeta = BufferSlice(buffer: ws.buf, offset: ws.gdnBeta)
        self.gdnGCum = BufferSlice(buffer: ws.buf, offset: ws.gdnGCum)
        self.gdnW = BufferSlice(buffer: ws.buf, offset: ws.gdnW)
        self.gdnU = BufferSlice(buffer: ws.buf, offset: ws.gdnU)
        self.gdnQK = BufferSlice(buffer: ws.buf, offset: ws.gdnQK)
        self.gdnCoreOut = BufferSlice(buffer: ws.buf, offset: ws.gdnCoreOut)
        self.gdnAttnOut = BufferSlice(buffer: ws.buf, offset: ws.gdnW) // gdnW dead after recurrence!

        self.attnQgkv = BufferSlice(buffer: ws.buf, offset: 0)
        self.attnQ = BufferSlice(buffer: ws.buf, offset: ws.attnQ)
        self.attnGate = BufferSlice(buffer: ws.buf, offset: ws.attnGate)
        self.attnKScratch = BufferSlice(buffer: ws.buf, offset: ws.attnK)
        self.attnVScratch = BufferSlice(buffer: ws.buf, offset: ws.attnV)
        self.attnOut = BufferSlice(buffer: ws.buf, offset: ws.attnOut)
        self.splitKScratch = BufferSlice(buffer: ws.buf, offset: ws.splitK)
        self.mlpMid = BufferSlice(buffer: ws.buf, offset: 0)

        self.kLayerStride = boxCtx * 4 * 256 * 2
        self.convLayerStride = 4 * 8192 * 2
        self.recLayerStride = 32 * 128 * 128 * 4
    }

    /// Lazily allocate the 177.5 MiB persistent Box / PrefixSession KV + GDN state buffers on first use.
    public func ensureStatefulCaches() {
        guard _kCache == nil else { return }
        _kCache = device.makeBuffer(length: 8 * kLayerStride, options: .storageModePrivate)!
        _vCache = device.makeBuffer(length: 8 * kLayerStride, options: .storageModePrivate)!
        _convStates = device.makeBuffer(length: 24 * convLayerStride, options: .storageModePrivate)!
        _recStates = device.makeBuffer(length: 24 * recLayerStride, options: .storageModePrivate)!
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

        let ws = Self.buildWorkspace(device: device, S: S)
        self.workspace = ws.buf
        self.qkvz = BufferSlice(buffer: ws.buf, offset: ws.qkvz)
        self.ab = BufferSlice(buffer: ws.buf, offset: ws.ab)
        self.qkvAct = BufferSlice(buffer: ws.buf, offset: ws.qkvAct)
        self.gdnG = BufferSlice(buffer: ws.buf, offset: ws.gdnG)
        self.gdnBeta = BufferSlice(buffer: ws.buf, offset: ws.gdnBeta)
        self.gdnGCum = BufferSlice(buffer: ws.buf, offset: ws.gdnGCum)
        self.gdnW = BufferSlice(buffer: ws.buf, offset: ws.gdnW)
        self.gdnU = BufferSlice(buffer: ws.buf, offset: ws.gdnU)
        self.gdnQK = BufferSlice(buffer: ws.buf, offset: ws.gdnQK)
        self.gdnCoreOut = BufferSlice(buffer: ws.buf, offset: ws.gdnCoreOut)
        self.gdnAttnOut = BufferSlice(buffer: ws.buf, offset: ws.gdnW)

        self.attnQgkv = BufferSlice(buffer: ws.buf, offset: 0)
        self.attnQ = BufferSlice(buffer: ws.buf, offset: ws.attnQ)
        self.attnGate = BufferSlice(buffer: ws.buf, offset: ws.attnGate)
        self.attnKScratch = BufferSlice(buffer: ws.buf, offset: ws.attnK)
        self.attnVScratch = BufferSlice(buffer: ws.buf, offset: ws.attnV)
        self.attnOut = BufferSlice(buffer: ws.buf, offset: ws.attnOut)
        self.splitKScratch = BufferSlice(buffer: ws.buf, offset: ws.splitK)
        self.mlpMid = BufferSlice(buffer: ws.buf, offset: 0)
    }

    public func zeroCaches(commandBuffer cb: MTLCommandBuffer) {
        ensureStatefulCaches()
        let blit = cb.makeBlitCommandEncoder()!
        blit.fill(buffer: _kCache!, range: 0..<_kCache!.length, value: 0)
        blit.fill(buffer: _vCache!, range: 0..<_vCache!.length, value: 0)
        blit.fill(buffer: _convStates!, range: 0..<_convStates!.length, value: 0)
        blit.fill(buffer: _recStates!, range: 0..<_recStates!.length, value: 0)
        blit.endEncoding()
    }

    /// Total GPU bytes currently allocated by this scratch arena (excluding weights).
    public var allocatedBytes: Int {
        var total = inputIds.length + imgMap.length + ropeCos.length + ropeSin.length
            + multiImgConcat.length + logitsFP32.length + auxResFP16.length
            + resid.length + normed.length + blockDelta.length + workspace.length
        if let k = _kCache { total += k.length }
        if let v = _vCache { total += v.length }
        if let c = _convStates { total += c.length }
        if let r = _recStates { total += r.length }
        return total
    }
}
