import Foundation
import H2OLightningHost
import Metal

extension H2OMetalDecider {
    // MARK: - Throughput Multiplier: One-Way Cached Prefix Session (~15-22 ms / follow-up question!)

    public struct PrefixQuestion: Sendable {
        public let type: QuestionType
        public let instructions: String
        public let options: [OptionItem]
        public let useCalibrator: Bool
        public let applyIDK: Bool
        public let applyFloor: Bool
        public let trim: Bool

        public init(
            type: QuestionType, instructions: String, options: [OptionItem],
            useCalibrator: Bool = true, applyIDK: Bool = false, applyFloor: Bool = true, trim: Bool = true
        ) {
            self.type = type
            self.instructions = instructions
            self.options = options
            self.useCalibrator = useCalibrator
            self.applyIDK = applyIDK
            self.applyFloor = applyFloor
            self.trim = trim
        }
    }

    internal func buildPrefixSuffixText(
        session: PrefixSession,
        instructions: String,
        optionDescriptions: [String],
        trim: Bool
    ) -> String {
        let labels = serveConfig.wideLabels.map(\.label)
        let suffixBody: String
        if session.hasStateText {
            // Exact remainder of `buildUserTurn` + `buildChatText` after `"\(trimmedState)\n\n"`:
            // preserves leading whitespace/blank lines on `instructions` while rstripping trailing whitespace.
            var lines = [PromptContract.rstrip(instructions), ""]
            if !trim {
                lines.append("Options:")
            }
            for (i, d) in optionDescriptions.enumerated() {
                lines.append("\(labels[i]). \(d)")
            }
            if !serveConfig.ask.isEmpty {
                lines.append("")
                lines.append(serveConfig.ask)
            }
            suffixBody = PromptContract.rstrip(lines.joined(separator: "\n"))
        } else {
            suffixBody = PromptContract.buildUserTurn(
                stateText: "",
                instructions: instructions,
                optionDescriptions: optionDescriptions,
                wideLabels: labels,
                trim: trim,
                ask: serveConfig.ask
            ).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return "\(PromptContract.quoteControls(suffixBody))<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    internal func encodePrefixKVRestore(
        commandBuffer cb: MTLCommandBuffer,
        session: PrefixSession,
        caches: MetalScratchArena.StatefulCaches,
        stage: String
    ) throws {
        let kvHeadBytes = session.prefixLen * 256 * 2
        let headStride = arena.boxCtx * 256 * 2
        guard kvHeadBytes > 0 else { return }
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(\(stage))", bytes: 0)
        }
        for l in 0..<8 {
            let lOff = l * arena.kLayerStride
            for h in 0..<4 {
                let srcOff = (l * 4 + h) * kvHeadBytes
                let dstOff = lOff + h * headStride
                blit.copy(from: session.kCache, sourceOffset: srcOff, to: caches.kCache, destinationOffset: dstOff, size: kvHeadBytes)
                blit.copy(from: session.vCache, sourceOffset: srcOff, to: caches.vCache, destinationOffset: dstOff, size: kvHeadBytes)
            }
        }
        blit.endEncoding()
    }

    private func encodePrefixSnapshot(
        commandBuffer cb: MTLCommandBuffer,
        caches: MetalScratchArena.StatefulCaches,
        prefixLen: Int
    ) throws -> (kSnap: MTLBuffer, vSnap: MTLBuffer, cSnap: MTLBuffer, rSnap: MTLBuffer) {
        let kvHeadBytes = prefixLen * 256 * 2
        let kSnap = try makePrivateBuffer(length: 8 * 4 * kvHeadBytes, name: "prefixSession.kSnap")
        let vSnap = try makePrivateBuffer(length: 8 * 4 * kvHeadBytes, name: "prefixSession.vSnap")
        let cSnap = try makePrivateBuffer(length: caches.convStates.length, name: "prefixSession.cSnap")
        let rSnap = try makePrivateBuffer(length: caches.recStates.length, name: "prefixSession.rSnap")
        let headStride = arena.boxCtx * 256 * 2
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw EngineError.allocationFailed(name: "MTLBlitCommandEncoder(prefixSnapshot)", bytes: 0)
        }
        if kvHeadBytes > 0 {
            for l in 0..<8 {
                let lOff = l * arena.kLayerStride
                for h in 0..<4 {
                    let srcOff = lOff + h * headStride
                    let dstOff = (l * 4 + h) * kvHeadBytes
                    blit.copy(from: caches.kCache, sourceOffset: srcOff, to: kSnap, destinationOffset: dstOff, size: kvHeadBytes)
                    blit.copy(from: caches.vCache, sourceOffset: srcOff, to: vSnap, destinationOffset: dstOff, size: kvHeadBytes)
                }
            }
        }
        blit.copy(from: caches.convStates, sourceOffset: 0, to: cSnap, destinationOffset: 0, size: caches.convStates.length)
        blit.copy(from: caches.recStates, sourceOffset: 0, to: rSnap, destinationOffset: 0, size: caches.recStates.length)
        blit.endEncoding()
        return (kSnap, vSnap, cSnap, rSnap)
    }

    private struct PreparedPrefixPrompt {
        let ids: [Int]
        let cos16: [Float16]
        let sin16: [Float16]
        let nextPos: Int
        let hasState: Bool
    }

    private func preparePrefixPrompt(
        stateText: String,
        imageGrids: [(Int, Int, Int)]
    ) throws -> PreparedPrefixPrompt {
        // Exact prefix up through the rendered state block + `\n\n` boundary (preserves exact BPE merges vs `decide`!)
        let trimmedState = PromptContract.rstrip(stateText).trimmingCharacters(in: .whitespacesAndNewlines)
        let visionSlots = String(repeating: PromptContract.visionSlot, count: imageGrids.count)
        let escapedState = PromptContract.quoteControls(trimmedState)
        let sysPart = serveConfig.systemOverride.map { "<|im_start|>system\n\($0.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n" } ?? ""
        let hasState = !escapedState.isEmpty
        let stateBlock = hasState ? "\(escapedState)\n\n" : ""
        let prefixText = "\(sysPart)<|im_start|>user\n\(visionSlots)\(stateBlock)"
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: prefixText, tokenizer: tokenizer, imageGridsTHW: imageGrids
        )
        guard ids.count <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: ids.count, max: arena.boxCtx)
        }
        let (pT, pH, pW, nextPos) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imageGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)
        return PreparedPrefixPrompt(ids: ids, cos16: cos16, sin16: sin16, nextPos: nextPos, hasState: hasState)
    }

    /// Pre-compute all 32 layers' KV + GDN states for a shared `system + images + stateText` prefix (one-way causal).
    /// Follow-up questions via `decideWithPrefix(session:...)` evaluate ONLY the short question suffix (~30 tokens)!
    public func makePrefixSession(
        stateText: String,
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) throws -> PrefixSession {
        var encImgs = [EncodedImageBuffer]()
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try gpuGate.withLockSync {
                for img in images {
                    encImgs.append(try encodeImageLocked(img, preferHighRes: preferHighRes))
                }
            }
        }
        let prep = try preparePrefixPrompt(stateText: stateText, imageGrids: encImgs.map(\.gridTHW))

        return try gpuGate.withLockSync {
            try autoreleasepool {
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "makePrefixSession")
                let caches = try arena.ensureStatefulCaches()
                try arena.zeroCaches(commandBuffer: cb)
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: prep.ids,
                    encodedImages: encImgs,
                    cos16: prep.cos16,
                    sin16: prep.sin16,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: 0,
                    computeReadout: false
                )
                let snap = try encodePrefixSnapshot(commandBuffer: cb, caches: caches, prefixLen: prep.ids.count)
                let gpuMs = try commitAndCheck(cb, stage: "makePrefixSession")
                return PrefixSession(
                    kCache: snap.kSnap, vCache: snap.vSnap, convStates: snap.cSnap, recStates: snap.rSnap,
                    prefixLen: prep.ids.count, nextPosStart: prep.nextPos, isImage: !encImgs.isEmpty, prefixGpuMs: gpuMs,
                    hasStateText: prep.hasState, defaultTrim: trim, deviceRegistryID: device.registryID, boxCtx: arena.boxCtx
                )
            }
        }
    }

    /// Non-blocking Swift Concurrency variant of `makePrefixSession`.
    public func makePrefixSessionAsync(
        stateText: String,
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) async throws -> PrefixSession {
        try Task.checkCancellation()
        var encImgs = [EncodedImageBuffer]()
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try await gpuGate.withLockAsync {
                for img in images {
                    try Task.checkCancellation()
                    encImgs.append(try await encodeImageAsyncLocked(img, preferHighRes: preferHighRes))
                }
            }
        }
        let prep = try preparePrefixPrompt(stateText: stateText, imageGrids: encImgs.map(\.gridTHW))

        try Task.checkCancellation()
        return try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "makePrefixSessionAsync")
            let caches = try arena.ensureStatefulCaches()
            try arena.zeroCaches(commandBuffer: cb)
            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: prep.ids,
                encodedImages: encImgs,
                cos16: prep.cos16,
                sin16: prep.sin16,
                bidirectional: false,
                useCache: true,
                cacheOffset: 0,
                computeReadout: false
            )
            let snap = try encodePrefixSnapshot(commandBuffer: cb, caches: caches, prefixLen: prep.ids.count)
            let gpuMs = try await commitAndAwaitCheck(cb, stage: "makePrefixSessionAsync")
            return PrefixSession(
                kCache: snap.kSnap, vCache: snap.vSnap, convStates: snap.cSnap, recStates: snap.rSnap,
                prefixLen: prep.ids.count, nextPosStart: prep.nextPos, isImage: !encImgs.isEmpty, prefixGpuMs: gpuMs,
                hasStateText: prep.hasState, defaultTrim: trim, deviceRegistryID: device.registryID, boxCtx: arena.boxCtx
            )
        }
    }

    public func decideWithPrefix(
        session: PrefixSession,
        type qtype: QuestionType,
        instructions: String,
        options: [OptionItem],
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool? = nil
    ) throws -> DecideResult {
        try validateOptions(options, type: qtype)
        let effectiveTrim = trim ?? session.defaultTrim

        let names = options.map(\.name)
        let descs = options.map(\.description)
        let suffixText = buildPrefixSuffixText(
            session: session, instructions: instructions, optionDescriptions: descs, trim: effectiveTrim
        )
        let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
        try validateSession(session, suffixLen: ids.count)

        let pos = (0..<ids.count).map { session.nextPosStart + $0 }
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)

        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try gpuGate.withLockSync {
            try autoreleasepool {
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "decideWithPrefix")
                let caches = try arena.ensureStatefulCaches()
                try encodePrefixKVRestore(commandBuffer: cb, session: session, caches: caches, stage: "prefixRestore")
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: ids,
                    encodedImages: [],
                    cos16: cos16,
                    sin16: sin16,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: session.prefixLen,
                    computeReadout: true,
                    pruneLastLayer: true,
                    readOnlyGdnSession: session
                )
                let ms = try commitAndCheck(cb, stage: "decideWithPrefix")
                let (l, a) = readLogitsAndAux()
                return (ms, l, a)
            }
        }

        return formatDecision(
            qtype: qtype, names: names, descs: descs, logits: logits, aux: aux,
            seqLen: session.prefixLen + ids.count, isImage: session.isImage,
            visionMs: 0.0, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    /// Non-blocking Swift Concurrency variant of `decideWithPrefix`.
    public func decideWithPrefixAsync(
        session: PrefixSession,
        type qtype: QuestionType,
        instructions: String,
        options: [OptionItem],
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool? = nil
    ) async throws -> DecideResult {
        try Task.checkCancellation()
        try validateOptions(options, type: qtype)
        let effectiveTrim = trim ?? session.defaultTrim

        let names = options.map(\.name)
        let descs = options.map(\.description)
        let suffixText = buildPrefixSuffixText(
            session: session, instructions: instructions, optionDescriptions: descs, trim: effectiveTrim
        )
        let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
        try validateSession(session, suffixLen: ids.count)

        let pos = (0..<ids.count).map { session.nextPosStart + $0 }
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)

        try Task.checkCancellation()
        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "decideWithPrefixAsync")
            let caches = try arena.ensureStatefulCaches()
            try encodePrefixKVRestore(commandBuffer: cb, session: session, caches: caches, stage: "prefixRestore")
            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: ids,
                encodedImages: [],
                cos16: cos16,
                sin16: sin16,
                bidirectional: false,
                useCache: true,
                cacheOffset: session.prefixLen,
                computeReadout: true,
                pruneLastLayer: true,
                readOnlyGdnSession: session
            )
            let ms = try await commitAndAwaitCheck(cb, stage: "decideWithPrefixAsync")
            let (l, a) = readLogitsAndAux()
            return (ms, l, a)
        }

        return formatDecision(
            qtype: qtype, names: names, descs: descs, logits: logits, aux: aux,
            seqLen: session.prefixLen + ids.count, isImage: session.isImage,
            visionMs: 0.0, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    private struct PreparedPrefixBatch {
        let allNames: [[String]]
        let allDescs: [[String]]
        let allIds: [[Int]]
        let allCos: [[Float16]]
        let allSin: [[Float16]]
    }

    private func preparePrefixBatch(
        session: PrefixSession,
        questions: [PrefixQuestion]
    ) throws -> PreparedPrefixBatch {
        var allNames = [[String]]()
        var allDescs = [[String]]()
        var allIds = [[Int]]()
        var allCos = [[Float16]]()
        var allSin = [[Float16]]()
        allNames.reserveCapacity(questions.count)
        allDescs.reserveCapacity(questions.count)
        allIds.reserveCapacity(questions.count)
        allCos.reserveCapacity(questions.count)
        allSin.reserveCapacity(questions.count)

        for q in questions {
            try validateOptions(q.options, type: q.type)
            let names = q.options.map(\.name)
            let descs = q.options.map(\.description)
            let suffixText = buildPrefixSuffixText(
                session: session, instructions: q.instructions, optionDescriptions: descs, trim: q.trim
            )
            let (ids, _) = PromptContract.encodeMultimodalPrompt(chatText: suffixText, tokenizer: tokenizer, imageGridsTHW: [])
            try validateSession(session, suffixLen: ids.count)
            let pos = (0..<ids.count).map { session.nextPosStart + $0 }
            let (c16, s16) = MRoPE.computeCosSinFloat16(posT: pos, posH: pos, posW: pos)
            allNames.append(names); allDescs.append(descs); allIds.append(ids); allCos.append(c16); allSin.append(s16)
        }
        return PreparedPrefixBatch(allNames: allNames, allDescs: allDescs, allIds: allIds, allCos: allCos, allSin: allSin)
    }

    /// Evaluate multiple follow-up questions against one cached `PrefixSession` in a SINGLE packed weight pass!
    /// Hits ~40+ decisions/sec on M4 Max by sharing all 32 layers' weight reads across all questions.
    public func decideWithPrefixBatch(
        session: PrefixSession,
        questions: [PrefixQuestion],
        maxBatchTokens: Int = 1024
    ) throws -> [DecideResult] {
        guard !questions.isEmpty else { return [] }
        let effectiveMaxTokens = max(1, maxBatchTokens)
        let prep = try preparePrefixBatch(session: session, questions: questions)

        var results = [DecideResult]()
        results.reserveCapacity(questions.count)
        var cursor = 0
        while cursor < questions.count {
            var end = cursor
            var tokSum = 0
            while end < questions.count && (end == cursor || (tokSum + prep.allIds[end].count <= effectiveMaxTokens && (end - cursor) < 16)) {
                tokSum += prep.allIds[end].count
                end += 1
            }
            let sliceCount = end - cursor
            let (avgMs, batchOutputs): (Double, [([Float], [Float16])]) = try gpuGate.withLockSync {
                try autoreleasepool {
                    defer { try? arena.shrinkToBaselineIfNeeded() }
                    let cb = try makeCommandBuffer(stage: "decideWithPrefixBatch")
                    try encodePackedBatchForward(
                        commandBuffer: cb,
                        seqs: Array(prep.allIds[cursor..<end]),
                        cosList: Array(prep.allCos[cursor..<end]),
                        sinList: Array(prep.allSin[cursor..<end]),
                        bidirectionalFlags: [Bool](repeating: false, count: sliceCount),
                        prefixSession: session
                    )
                    let gpuMs = try commitAndCheck(cb, stage: "decideWithPrefixBatch")
                    var outs = [([Float], [Float16])]()
                    outs.reserveCapacity(sliceCount)
                    for localIdx in 0..<sliceCount {
                        outs.append(readBatchLogitsAndAux(batchIndex: localIdx))
                    }
                    return (gpuMs / Double(sliceCount), outs)
                }
            }
            for localIdx in 0..<sliceCount {
                let gi = cursor + localIdx
                let q = questions[gi]
                let (logits, aux) = batchOutputs[localIdx]
                results.append(formatDecision(
                    qtype: q.type, names: prep.allNames[gi], descs: prep.allDescs[gi], logits: logits, aux: aux,
                    seqLen: session.prefixLen + prep.allIds[gi].count, isImage: session.isImage,
                    visionMs: 0.0, backboneMs: avgMs,
                    useCalibrator: q.useCalibrator, applyIDK: q.applyIDK, applyFloor: q.applyFloor
                ))
            }
            cursor = end
        }
        return results
    }

    /// Non-blocking Swift Concurrency variant of `decideWithPrefixBatch`.
    public func decideWithPrefixBatchAsync(
        session: PrefixSession,
        questions: [PrefixQuestion],
        maxBatchTokens: Int = 1024
    ) async throws -> [DecideResult] {
        try Task.checkCancellation()
        guard !questions.isEmpty else { return [] }
        let effectiveMaxTokens = max(1, maxBatchTokens)
        let prep = try preparePrefixBatch(session: session, questions: questions)

        var results = [DecideResult]()
        results.reserveCapacity(questions.count)
        var cursor = 0
        while cursor < questions.count {
            try Task.checkCancellation()
            var end = cursor
            var tokSum = 0
            while end < questions.count && (end == cursor || (tokSum + prep.allIds[end].count <= effectiveMaxTokens && (end - cursor) < 16)) {
                tokSum += prep.allIds[end].count
                end += 1
            }
            let sliceCount = end - cursor
            let seqSlice = Array(prep.allIds[cursor..<end])
            let cosSlice = Array(prep.allCos[cursor..<end])
            let sinSlice = Array(prep.allSin[cursor..<end])
            let (avgMs, batchOutputs): (Double, [([Float], [Float16])]) = try await gpuGate.withLockAsync {
                try Task.checkCancellation()
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "decideWithPrefixBatchAsync")
                try encodePackedBatchForward(
                    commandBuffer: cb,
                    seqs: seqSlice,
                    cosList: cosSlice,
                    sinList: sinSlice,
                    bidirectionalFlags: [Bool](repeating: false, count: sliceCount),
                    prefixSession: session
                )
                let gpuMs = try await commitAndAwaitCheck(cb, stage: "decideWithPrefixBatchAsync")
                var outs = [([Float], [Float16])]()
                outs.reserveCapacity(sliceCount)
                for localIdx in 0..<sliceCount {
                    outs.append(readBatchLogitsAndAux(batchIndex: localIdx))
                }
                return (gpuMs / Double(sliceCount), outs)
            }
            for localIdx in 0..<sliceCount {
                let gi = cursor + localIdx
                let q = questions[gi]
                let (logits, aux) = batchOutputs[localIdx]
                results.append(formatDecision(
                    qtype: q.type, names: prep.allNames[gi], descs: prep.allDescs[gi], logits: logits, aux: aux,
                    seqLen: session.prefixLen + prep.allIds[gi].count, isImage: session.isImage,
                    visionMs: 0.0, backboneMs: avgMs,
                    useCalibrator: q.useCalibrator, applyIDK: q.applyIDK, applyFloor: q.applyFloor
                ))
            }
            cursor = end
        }
        return results
    }
}
