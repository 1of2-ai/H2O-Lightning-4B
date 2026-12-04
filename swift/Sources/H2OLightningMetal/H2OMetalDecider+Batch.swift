import Foundation
import H2OLightningHost
import Metal

extension H2OMetalDecider {
    // MARK: - True Packed Multi-Request Batching (Maximizes M4 Max Throughput!)

    public struct BatchRequest: Sendable {
        public let type: QuestionType
        public let stateText: String
        public let instructions: String
        public let options: [OptionItem]
        public let images: [ImageInput]
        public let encodedImages: [EncodedImageBuffer]?
        public let bidirectional: Bool
        public let useCalibrator: Bool
        public let applyIDK: Bool
        public let applyFloor: Bool
        public let trim: Bool
        public let preferHighRes: Bool

        internal var hasImages: Bool {
            !images.isEmpty || !(encodedImages?.isEmpty ?? true)
        }

        public init(
            type: QuestionType,
            stateText: String,
            instructions: String,
            options: [OptionItem],
            images: [ImageInput] = [],
            encodedImages: [EncodedImageBuffer]? = nil,
            bidirectional: Bool = true,
            useCalibrator: Bool = true,
            applyIDK: Bool = false,
            applyFloor: Bool = true,
            trim: Bool = true,
            preferHighRes: Bool = false
        ) {
            self.type = type
            self.stateText = stateText
            self.instructions = instructions
            self.options = options
            self.images = images
            self.encodedImages = encodedImages
            self.bidirectional = bidirectional
            self.useCalibrator = useCalibrator
            self.applyIDK = applyIDK
            self.applyFloor = applyFloor
            self.trim = trim
            self.preferHighRes = preferHighRes
        }
    }

    private struct PreparedBatchItem: Sendable {
        let index: Int
        let ids: [Int]
        let cos16: [Float16]
        let sin16: [Float16]
        let names: [String]
        let descs: [String]
    }

    private func decideImageRequestAsync(_ req: BatchRequest) async throws -> DecideResult {
        try await decideAsync(
            type: req.type,
            stateText: req.stateText,
            instructions: req.instructions,
            options: req.options,
            images: req.images,
            encodedImages: req.encodedImages,
            bidirectional: req.bidirectional,
            useCalibrator: req.useCalibrator,
            applyIDK: req.applyIDK,
            applyFloor: req.applyFloor,
            trim: req.trim,
            preferHighRes: req.preferHighRes
        )
    }

    /// Execute a batch of decisions with bounded parallel CPU tokenization + packed multi-request GPU weight sharing!
    /// Contiguous text-only runs are packed into shared `[sum(S_b), H]` GEMM passes (~13+ TFLOPS) for max throughput.
    public func decideBatch(_ requests: [BatchRequest], maxBatchTokens: Int? = nil) async throws -> [DecideResult] {
        guard !requests.isEmpty else { return [] }
        for req in requests {
            try validateOptions(req.options, type: req.type)
            if let pre = req.encodedImages, !pre.isEmpty {
                try validateEncodedImages(pre)
            }
        }
        let effectiveMaxTokens = max(1, maxBatchTokens ?? profile.defaultInitialMaxSeq)
        let maxWorkers = max(1, min(ProcessInfo.processInfo.activeProcessorCount, 8))
        let windowSize = 64

        let labels = serveConfig.wideLabels.map(\.label)
        let ask = serveConfig.ask
        let systemOverride = serveConfig.systemOverride
        let tok = tokenizer

        var results = [DecideResult]()
        results.reserveCapacity(requests.count)

        var windowStart = 0
        while windowStart < requests.count {
            try Task.checkCancellation()
            let windowEnd = min(requests.count, windowStart + windowSize)
            let windowSlice = Array(requests[windowStart..<windowEnd])

            let prepared: [PreparedBatchItem] = try await withThrowingTaskGroup(of: PreparedBatchItem.self) { group in
                var nextIdx = 0
                let initialCount = min(maxWorkers, windowSlice.count)
                func enqueue(_ localIdx: Int) {
                    let req = windowSlice[localIdx]
                    group.addTask {
                        try Task.checkCancellation()
                        let names = req.options.map(\.name)
                        let descs = req.options.map(\.description)
                        if !req.hasImages {
                            let user = PromptContract.buildUserTurn(
                                stateText: req.stateText, instructions: req.instructions,
                                optionDescriptions: descs, wideLabels: labels, trim: req.trim, ask: ask
                            )
                            let chat = PromptContract.buildChatText(
                                system: systemOverride, userText: user, numImages: 0, quote: true
                            )
                            let (ids, mm) = PromptContract.encodeMultimodalPrompt(chatText: chat, tokenizer: tok, imageGridsTHW: [])
                            let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mm, imageGridsTHW: [])
                            let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)
                            return PreparedBatchItem(index: localIdx, ids: ids, cos16: cos16, sin16: sin16, names: names, descs: descs)
                        }
                        return PreparedBatchItem(index: localIdx, ids: [], cos16: [], sin16: [], names: names, descs: descs)
                    }
                }
                while nextIdx < initialCount {
                    enqueue(nextIdx)
                    nextIdx += 1
                }
                var arr = [PreparedBatchItem]()
                arr.reserveCapacity(windowSlice.count)
                while let item = try await group.next() {
                    arr.append(item)
                    if nextIdx < windowSlice.count {
                        try Task.checkCancellation()
                        enqueue(nextIdx)
                        nextIdx += 1
                    }
                }
                return arr.sorted { $0.index < $1.index }
            }

            var cursor = 0
            while cursor < windowSlice.count {
                try Task.checkCancellation()
                if windowSlice[cursor].hasImages {
                    let res = try await decideImageRequestAsync(windowSlice[cursor])
                    results.append(res)
                    cursor += 1
                    continue
                }

                // Collect contiguous text-only requests up to effectiveMaxTokens / 16 items
                var end = cursor
                var tokSum = 0
                while end < windowSlice.count && !windowSlice[end].hasImages &&
                      (end == cursor || (tokSum + prepared[end].ids.count <= effectiveMaxTokens && (end - cursor) < 16)) {
                    tokSum += prepared[end].ids.count
                    end += 1
                }
                let sliceCount = end - cursor
                let seqs = (cursor..<end).map { prepared[$0].ids }
                let cosList = (cursor..<end).map { prepared[$0].cos16 }
                let sinList = (cursor..<end).map { prepared[$0].sin16 }
                let biFlags = (cursor..<end).map { windowSlice[$0].bidirectional }

                let (avgMs, batchOutputs): (Double, [([Float], [Float16])]) = try await gpuGate.withLockAsync {
                    try Task.checkCancellation()
                    defer { try? arena.shrinkToBaselineIfNeeded() }
                    let cb = try makeCommandBuffer(stage: "decideBatch.text")
                    try encodePackedBatchForward(
                        commandBuffer: cb, seqs: seqs, cosList: cosList, sinList: sinList,
                        bidirectionalFlags: biFlags, prefixSession: nil
                    )
                    let gpuMs = try await commitAndAwaitCheck(cb, stage: "decideBatch.text")
                    var outs = [([Float], [Float16])]()
                    outs.reserveCapacity(sliceCount)
                    for localIdx in 0..<sliceCount {
                        outs.append(readBatchLogitsAndAux(batchIndex: localIdx))
                    }
                    return (gpuMs / Double(sliceCount), outs)
                }

                for localIdx in 0..<sliceCount {
                    let gi = cursor + localIdx
                    let req = windowSlice[gi]
                    let (logits, aux) = batchOutputs[localIdx]
                    results.append(formatDecision(
                        qtype: req.type, names: prepared[gi].names, descs: prepared[gi].descs, logits: logits, aux: aux,
                        seqLen: seqs[localIdx].count, isImage: false, visionMs: 0, backboneMs: avgMs,
                        useCalibrator: req.useCalibrator, applyIDK: req.applyIDK, applyFloor: req.applyFloor
                    ))
                }
                cursor = end
            }

            windowStart = windowEnd
        }
        return results
    }
}
