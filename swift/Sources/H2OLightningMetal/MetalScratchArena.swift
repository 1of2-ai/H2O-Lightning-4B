import Foundation
import Metal
import os

/// Zero-allocation, memory-aliased GPU scratch arena and lazily allocated stateful Box / PrefixSession caches.
///
/// Reduces eager GPU scratch footprint from ~910 MiB (unaliased S=4096 + eager caches) down to:
///   - ~68 MiB on 8 GB Macs (`initialMaxSeq = 512`, text-only)
///   - ~130 MiB on 16–32 GB Macs (`initialMaxSeq = 1024`, text-only)
/// while auto-growing cleanly up to `maxSeqCeiling`, shrinking back to `baselineMaxSeq` after outlier prompts,
/// and lazily allocating persistent caches on first `makePrefixSession` or `localizeBox` call.
internal final class MetalScratchArena: @unchecked Sendable {
    internal enum ArenaError: Error, LocalizedError {
        case invalidCapacity(String)
        case allocationFailed(name: String, bytes: Int)
        case invalidCommandBuffer(String)
        case contextLengthExceeded(needed: Int, max: Int)

        internal var errorDescription: String? {
            switch self {
            case .invalidCapacity(let msg):
                return "Invalid MetalScratchArena capacity: \(msg)"
            case .allocationFailed(let name, let bytes):
                return "Failed to allocate Metal buffer '\(name)' (\(bytes) bytes)"
            case .invalidCommandBuffer(let msg):
                return "Invalid Metal command buffer: \(msg)"
            case .contextLengthExceeded(let needed, let max):
                return "Sequence/context length \(needed) exceeds maximum supported capacity \(max)"
            }
        }
    }

    internal struct BufferSlice: @unchecked Sendable {
        let buffer: MTLBuffer
        let offset: Int

        init(buffer: MTLBuffer, offset: Int = 0) {
            self.buffer = buffer
            self.offset = offset
        }

        @inline(__always)
        func shifted(by delta: Int) -> BufferSlice {
            BufferSlice(buffer: buffer, offset: offset + delta)
        }
    }

    internal struct StatefulCaches: @unchecked Sendable {
        let kCache: MTLBuffer
        let vCache: MTLBuffer
        let convStates: MTLBuffer
        let recStates: MTLBuffer
    }

    private struct WorkspaceLayout {
        let buf: MTLBuffer
        let qkvz: Int
        let ab: Int
        let qkvAct: Int
        let gdnG: Int
        let gdnBeta: Int
        let gdnGCum: Int
        let gdnW: Int
        let gdnU: Int
        let gdnQK: Int
        let gdnCoreOut: Int
        let attnQ: Int
        let attnGate: Int
        let attnK: Int
        let attnV: Int
        let attnOut: Int
        let splitK: Int
    }

    public let device: MTLDevice
    public let baselineMaxSeq: Int
    public let maxSeqCeiling: Int
    public private(set) var maxSeq: Int
    public private(set) var maxBatch: Int
    public let boxCtx: Int

    // Host-shared tiny I/O staging buffers
    public private(set) var inputIds: MTLBuffer
    public private(set) var imgMap: MTLBuffer
    public private(set) var ropeCos: MTLBuffer
    public private(set) var ropeSin: MTLBuffer
    public private(set) var multiImgConcat: MTLBuffer // 256 B dummy until multi-image (>1) call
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
    private var _statefulCaches: StatefulCaches?
    internal var hasStatefulCaches: Bool {
        _metricsLock.withLock { $0.hasStatefulCaches }
    }

    internal let kLayerStride: Int
    internal let convLayerStride: Int
    internal let recLayerStride: Int

    private static let multiImgRetainCapBytes = 32 * 1024 * 1024
    private struct Metrics: Sendable {
        var allocatedBytes: Int = 0
        var hasStatefulCaches: Bool = false
    }
    private let _metricsLock = OSAllocatedUnfairLock<Metrics>(initialState: Metrics())

    private static func checkedMul(_ a: Int, _ b: Int, label: String) throws -> Int {
        guard a >= 0, b >= 0 else {
            throw ArenaError.invalidCapacity("\(label): negative operand (\(a), \(b))")
        }
        let (res, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else {
            throw ArenaError.invalidCapacity("\(label): integer overflow (\(a) * \(b))")
        }
        return res
    }

    private static func checkedAdd(_ a: Int, _ b: Int, label: String) throws -> Int {
        let (res, overflow) = a.addingReportingOverflow(b)
        guard !overflow else {
            throw ArenaError.invalidCapacity("\(label): integer overflow (\(a) + \(b))")
        }
        return res
    }

    private static func align256(_ n: Int, label: String) throws -> Int {
        let clamped = max(n, 256)
        let rounded = try checkedAdd(clamped, 255, label: label)
        return rounded & ~255
    }

    private static func makeBuffer(
        device: MTLDevice,
        length: Int,
        options: MTLResourceOptions,
        name: String
    ) throws -> MTLBuffer {
        guard length >= 0 else {
            throw ArenaError.invalidCapacity("\(name): negative length \(length)")
        }
        let allocLen = max(length, 256)
        guard let buf = device.makeBuffer(length: allocLen, options: options) else {
            throw ArenaError.allocationFailed(name: name, bytes: allocLen)
        }
        return buf
    }

    private static func buildWorkspace(device: MTLDevice, S: Int) throws -> WorkspaceLayout {
        // 1. GDN layout
        var g = 0
        func gAlloc(_ bytes: Int, _ label: String) throws -> Int {
            let off = g
            let step = try align256(bytes, label: label)
            g = try checkedAdd(g, step, label: label)
            return off
        }
        let qkvzOff = try gAlloc(try checkedMul(S, 12288 * 2, label: "qkvz"), "qkvz")
        let abOff = try gAlloc(try checkedMul(S, 64 * 2, label: "ab"), "ab")
        let qkvActOff = try gAlloc(try checkedMul(S, 8192 * 4, label: "qkvAct"), "qkvAct")
        let gdnGOff = try gAlloc(try checkedMul(S, 32 * 4, label: "gdnG"), "gdnG")
        let gdnBetaOff = try gAlloc(try checkedMul(S, 32 * 4, label: "gdnBeta"), "gdnBeta")
        let gdnGCumOff = try gAlloc(try checkedMul(S, 32 * 4, label: "gdnGCum"), "gdnGCum")
        let gdnWOff = try gAlloc(try checkedMul(S, 4096 * 4, label: "gdnW"), "gdnW")
        let gdnUOff = try gAlloc(try checkedMul(S, 4096 * 4, label: "gdnU"), "gdnU")
        let numChunks = try checkedAdd(S, 63, label: "gdnChunks") / 64
        let gdnQKOff = try gAlloc(try checkedMul(numChunks, 32 * 64 * 64 * 4, label: "gdnQK"), "gdnQK")
        let gdnCoreOutOff = try gAlloc(try checkedMul(S, 4096 * 4, label: "gdnCoreOut"), "gdnCoreOut")
        let gdnTotal = g

        // 2. Full-Attn layout (starts at 0 for qgkv, disjoint slices after qgkv so packed batch loop never overwrites qgkv!)
        var a = 0
        func aAlloc(_ bytes: Int, _ label: String) throws -> Int {
            let off = a
            let step = try align256(bytes, label: label)
            a = try checkedAdd(a, step, label: label)
            return off
        }
        _ = try aAlloc(try checkedMul(S, 10240 * 2, label: "attnQgkv"), "attnQgkv") // @ 0
        let attnQOff = try aAlloc(try checkedMul(S, 16 * 256 * 2, label: "attnQ"), "attnQ")
        let attnGateOff = try aAlloc(try checkedMul(S, 16 * 256 * 2, label: "attnGate"), "attnGate")
        let attnKOff = try aAlloc(try checkedMul(S, 4 * 256 * 2, label: "attnK"), "attnK")
        let attnVOff = try aAlloc(try checkedMul(S, 4 * 256 * 2, label: "attnV"), "attnV")
        let attnOutOff = try aAlloc(try checkedMul(S, 4096 * 2, label: "attnOut"), "attnOut")
        let splitKOff = try aAlloc(16 * 8 * 260 * 4, "splitKScratch") // max splitK=8, 16B aligned
        let attnTotal = a

        // 3. MLP layout: mlpMid [S, 9216] half @ 0
        let mlpTotal = try align256(try checkedMul(S, 9216 * 2, label: "mlpMid"), label: "mlpMid")

        let totalBytes = max(gdnTotal, max(attnTotal, mlpTotal))
        let buf = try makeBuffer(device: device, length: totalBytes, options: .storageModePrivate, name: "workspace")
        return WorkspaceLayout(
            buf: buf,
            qkvz: qkvzOff, ab: abOff, qkvAct: qkvActOff, gdnG: gdnGOff, gdnBeta: gdnBetaOff, gdnGCum: gdnGCumOff,
            gdnW: gdnWOff, gdnU: gdnUOff, gdnQK: gdnQKOff, gdnCoreOut: gdnCoreOutOff,
            attnQ: attnQOff, attnGate: attnGateOff, attnK: attnKOff, attnV: attnVOff, attnOut: attnOutOff, splitK: splitKOff
        )
    }

    private func applyWorkspace(_ ws: WorkspaceLayout) {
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
    }

    private func computeAllocatedBytes() -> Int {
        var total = inputIds.length + imgMap.length + ropeCos.length + ropeSin.length
            + multiImgConcat.length + logitsFP32.length + auxResFP16.length
            + resid.length + normed.length + blockDelta.length + workspace.length
        if let c = _statefulCaches {
            total += c.kCache.length + c.vCache.length + c.convStates.length + c.recStates.length
        }
        return total
    }

    private func refreshAllocatedBytes() {
        let total = computeAllocatedBytes()
        let hasCaches = (_statefulCaches != nil)
        _metricsLock.withLock {
            $0.allocatedBytes = total
            $0.hasStatefulCaches = hasCaches
        }
    }

    public init(
        device: MTLDevice,
        initialMaxSeq: Int = 1024,
        boxCtx: Int = 4096,
        initialMaxBatch: Int = 32,
        maxSeqCeiling: Int = 32_768
    ) throws {
        guard initialMaxSeq > 0 else {
            throw ArenaError.invalidCapacity("initialMaxSeq must be > 0 (got \(initialMaxSeq))")
        }
        guard boxCtx > 0 else {
            throw ArenaError.invalidCapacity("boxCtx must be > 0 (got \(boxCtx))")
        }
        guard initialMaxBatch > 0 else {
            throw ArenaError.invalidCapacity("initialMaxBatch must be > 0 (got \(initialMaxBatch))")
        }
        guard maxSeqCeiling >= initialMaxSeq else {
            throw ArenaError.invalidCapacity("maxSeqCeiling (\(maxSeqCeiling)) must be >= initialMaxSeq (\(initialMaxSeq))")
        }

        let kStride = try Self.checkedMul(boxCtx, 4 * 256 * 2, label: "kLayerStride")
        _ = try Self.checkedMul(8, kStride, label: "kCache total")

        self.device = device
        self.baselineMaxSeq = initialMaxSeq
        self.maxSeqCeiling = maxSeqCeiling
        self.maxSeq = initialMaxSeq
        self.maxBatch = initialMaxBatch
        self.boxCtx = boxCtx

        let S = initialMaxSeq
        self.inputIds = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 4, label: "inputIds"), options: .storageModeShared, name: "inputIds")
        self.imgMap = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 4, label: "imgMap"), options: .storageModeShared, name: "imgMap")
        self.ropeCos = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 64 * 2, label: "ropeCos"), options: .storageModeShared, name: "ropeCos")
        self.ropeSin = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 64 * 2, label: "ropeSin"), options: .storageModeShared, name: "ropeSin")
        self.multiImgConcat = try Self.makeBuffer(device: device, length: 256, options: .storageModePrivate, name: "multiImgConcat")
        self.logitsFP32 = try Self.makeBuffer(device: device, length: try Self.checkedMul(initialMaxBatch, 288 * 4, label: "logitsFP32"), options: .storageModeShared, name: "logitsFP32")
        self.auxResFP16 = try Self.makeBuffer(device: device, length: try Self.checkedMul(initialMaxBatch, 4 * 2560 * 2, label: "auxResFP16"), options: .storageModeShared, name: "auxResFP16")

        self.resid = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 2560 * 2, label: "resid"), options: .storageModePrivate, name: "resid")
        self.normed = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 2560 * 2, label: "normed"), options: .storageModePrivate, name: "normed")
        self.blockDelta = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 2560 * 2, label: "blockDelta"), options: .storageModePrivate, name: "blockDelta")

        let ws = try Self.buildWorkspace(device: device, S: S)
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

        self.kLayerStride = kStride
        self.convLayerStride = 4 * 8192 * 2
        self.recLayerStride = 32 * 128 * 128 * 4

        refreshAllocatedBytes()
    }

    /// Lazily allocate the persistent Box / PrefixSession KV + GDN state buffers on first use (transactional).
    @discardableResult
    public func ensureStatefulCaches() throws -> StatefulCaches {
        if let existing = _statefulCaches { return existing }
        let kvBytes = try Self.checkedMul(8, kLayerStride, label: "kvCache")
        let convBytes = try Self.checkedMul(24, convLayerStride, label: "convStates")
        let recBytes = try Self.checkedMul(24, recLayerStride, label: "recStates")

        let k = try Self.makeBuffer(device: device, length: kvBytes, options: .storageModePrivate, name: "kCache")
        let v = try Self.makeBuffer(device: device, length: kvBytes, options: .storageModePrivate, name: "vCache")
        let c = try Self.makeBuffer(device: device, length: convBytes, options: .storageModePrivate, name: "convStates")
        let r = try Self.makeBuffer(device: device, length: recBytes, options: .storageModePrivate, name: "recStates")

        let caches = StatefulCaches(kCache: k, vCache: v, convStates: c, recStates: r)
        self._statefulCaches = caches
        refreshAllocatedBytes()
        return caches
    }

    public func ensureMultiImgCapacity(_ neededBytes: Int) throws -> MTLBuffer {
        guard neededBytes > 0 else {
            throw ArenaError.invalidCapacity("multiImgConcat bytes must be > 0 (got \(neededBytes))")
        }
        if neededBytes <= multiImgConcat.length {
            return multiImgConcat
        }
        let buf = try Self.makeBuffer(device: device, length: neededBytes, options: .storageModePrivate, name: "multiImgConcat")
        self.multiImgConcat = buf
        refreshAllocatedBytes()
        return buf
    }

    public func ensureBatchCapacity(_ needed: Int) throws {
        guard needed > 0 else {
            throw ArenaError.invalidCapacity("batch capacity must be > 0 (got \(needed))")
        }
        guard needed > maxBatch else { return }
        let doubled = (maxBatch <= Int.max / 2) ? (maxBatch * 2) : needed
        let B = max(needed, doubled)
        let logitsBytes = try Self.checkedMul(B, 288 * 4, label: "logitsFP32")
        let auxBytes = try Self.checkedMul(B, 4 * 2560 * 2, label: "auxResFP16")

        let newLogits = try Self.makeBuffer(device: device, length: logitsBytes, options: .storageModeShared, name: "logitsFP32")
        let newAux = try Self.makeBuffer(device: device, length: auxBytes, options: .storageModeShared, name: "auxResFP16")

        self.maxBatch = B
        self.logitsFP32 = newLogits
        self.auxResFP16 = newAux
        refreshAllocatedBytes()
    }

    private func reallocateSeqBuffers(to S: Int) throws {
        let newInputIds = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 4, label: "inputIds"), options: .storageModeShared, name: "inputIds")
        let newImgMap = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 4, label: "imgMap"), options: .storageModeShared, name: "imgMap")
        let newRopeCos = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 64 * 2, label: "ropeCos"), options: .storageModeShared, name: "ropeCos")
        let newRopeSin = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 64 * 2, label: "ropeSin"), options: .storageModeShared, name: "ropeSin")
        let newResid = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 2560 * 2, label: "resid"), options: .storageModePrivate, name: "resid")
        let newNormed = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 2560 * 2, label: "normed"), options: .storageModePrivate, name: "normed")
        let newBlockDelta = try Self.makeBuffer(device: device, length: try Self.checkedMul(S, 2560 * 2, label: "blockDelta"), options: .storageModePrivate, name: "blockDelta")

        // Release old large workspace before allocating the grown/shrunk workspace to avoid 2.88x transient RAM spike.
        // Mark `maxSeq = 0` until the replacement workspace succeeds so a failed allocation never leaves stale capacity.
        let placeholder = try Self.makeBuffer(device: device, length: 256, options: .storageModePrivate, name: "workspacePlaceholder")
        self.maxSeq = 0
        let emptyLayout = WorkspaceLayout(
            buf: placeholder,
            qkvz: 0, ab: 0, qkvAct: 0, gdnG: 0, gdnBeta: 0, gdnGCum: 0,
            gdnW: 0, gdnU: 0, gdnQK: 0, gdnCoreOut: 0,
            attnQ: 0, attnGate: 0, attnK: 0, attnV: 0, attnOut: 0, splitK: 0
        )
        applyWorkspace(emptyLayout)
        refreshAllocatedBytes()

        let ws = try Self.buildWorkspace(device: device, S: S)
        self.inputIds = newInputIds
        self.imgMap = newImgMap
        self.ropeCos = newRopeCos
        self.ropeSin = newRopeSin
        self.resid = newResid
        self.normed = newNormed
        self.blockDelta = newBlockDelta
        applyWorkspace(ws)
        self.maxSeq = S
        refreshAllocatedBytes()
    }

    public func ensureSeqCapacity(_ needed: Int) throws {
        guard needed > 0 else {
            throw ArenaError.invalidCapacity("sequence length must be > 0 (got \(needed))")
        }
        guard needed <= maxSeqCeiling else {
            throw ArenaError.contextLengthExceeded(needed: needed, max: maxSeqCeiling)
        }
        guard needed > maxSeq else { return }
        let doubled = (maxSeq > 0 && maxSeq <= maxSeqCeiling / 2) ? (maxSeq * 2) : maxSeqCeiling
        let S = min(maxSeqCeiling, max(needed, doubled))
        try reallocateSeqBuffers(to: S)
    }

    /// Reclaim oversized workspace/multi-image allocations back to `baselineMaxSeq` after outlier prompts finish.
    public func shrinkToBaselineIfNeeded() throws {
        if maxSeq > baselineMaxSeq * 2 {
            try reallocateSeqBuffers(to: baselineMaxSeq)
        }
        if multiImgConcat.length > Self.multiImgRetainCapBytes {
            self.multiImgConcat = try Self.makeBuffer(device: device, length: 256, options: .storageModePrivate, name: "multiImgConcat")
            refreshAllocatedBytes()
        }
    }

    /// Explicitly release transient scratch allocations (and optionally stateful KV/GDN caches) under caller's GPU gate.
    internal func releaseTransientMemory(includeStatefulCaches: Bool) throws {
        if maxSeq != baselineMaxSeq {
            try reallocateSeqBuffers(to: baselineMaxSeq)
        }
        if multiImgConcat.length > 256 {
            self.multiImgConcat = try Self.makeBuffer(device: device, length: 256, options: .storageModePrivate, name: "multiImgConcat")
        }
        if includeStatefulCaches {
            self._statefulCaches = nil
        }
        refreshAllocatedBytes()
    }

    internal func zeroCaches(commandBuffer cb: MTLCommandBuffer) throws {
        guard cb.device === self.device else {
            throw ArenaError.invalidCommandBuffer("Command buffer device '\(cb.device.name)' does not match arena device '\(device.name)'")
        }
        let caches = try ensureStatefulCaches()
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw ArenaError.invalidCommandBuffer("Failed to create blit command encoder for zeroCaches")
        }
        blit.fill(buffer: caches.kCache, range: 0..<caches.kCache.length, value: 0)
        blit.fill(buffer: caches.vCache, range: 0..<caches.vCache.length, value: 0)
        blit.fill(buffer: caches.convStates, range: 0..<caches.convStates.length, value: 0)
        blit.fill(buffer: caches.recStates, range: 0..<caches.recStates.length, value: 0)
        blit.endEncoding()
    }

    /// Total GPU bytes currently allocated by this scratch arena (excluding weights). Thread-safe.
    internal var allocatedBytes: Int {
        _metricsLock.withLock { $0.allocatedBytes }
    }

    /// Atomic snapshot of allocated bytes and stateful-cache presence for `H2OMetalDecider.memoryUsage`.
    internal var memoryMetrics: (allocatedBytes: Int, hasStatefulCaches: Bool) {
        _metricsLock.withLock { ($0.allocatedBytes, $0.hasStatefulCaches) }
    }
}
