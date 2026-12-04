import Foundation
import H2OLightningHost
import Metal

extension H2OMetalDecider {
    // MARK: - Vision Encoding (Reusable GPU Handle)

    internal func encodeImageLocked(_ input: ImageInput, preferHighRes: Bool) throws -> EncodedImageBuffer {
        let bucket = input.bucket ?? VisionBucket.select(
            width: input.width, height: input.height, available: availableVisionBuckets, preferHighRes: preferHighRes
        )
        return try visionEncoder.encode(rgb: input.rgb, width: input.width, height: input.height, bucket: bucket)
    }

    internal func encodeImageAsyncLocked(_ input: ImageInput, preferHighRes: Bool) async throws -> EncodedImageBuffer {
        let bucket = input.bucket ?? VisionBucket.select(
            width: input.width, height: input.height, available: availableVisionBuckets, preferHighRes: preferHighRes
        )
        return try await visionEncoder.encodeAsync(rgb: input.rgb, width: input.width, height: input.height, bucket: bucket)
    }

    public func encodeImage(_ input: ImageInput, preferHighRes: Bool = false) throws -> EncodedImageBuffer {
        try gpuGate.withLockSync {
            try encodeImageLocked(input, preferHighRes: preferHighRes)
        }
    }

    /// Non-blocking Swift Concurrency variant of `encodeImage` that awaits GPU completion without blocking cooperative threads.
    public func encodeImageAsync(_ input: ImageInput, preferHighRes: Bool = false) async throws -> EncodedImageBuffer {
        try Task.checkCancellation()
        return try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            return try await encodeImageAsyncLocked(input, preferHighRes: preferHighRes)
        }
    }

    // MARK: - High-Level Decide API (Accepts Raw Images OR Pre-Encoded GPU Image Buffers!)

    private struct PreparedDecidePrompt {
        let names: [String]
        let descs: [String]
        let ids: [Int]
        let cos16: [Float16]
        let sin16: [Float16]
    }

    private func prepareDecidePrompt(
        stateText: String,
        instructions: String,
        options: [OptionItem],
        imageGrids: [(Int, Int, Int)],
        trim: Bool
    ) -> PreparedDecidePrompt {
        let names = options.map(\.name)
        let descs = options.map(\.description)
        let labels = serveConfig.wideLabels.map(\.label)
        let userTurn = PromptContract.buildUserTurn(
            stateText: stateText,
            instructions: instructions,
            optionDescriptions: descs,
            wideLabels: labels,
            trim: trim,
            ask: serveConfig.ask
        )
        let chat = PromptContract.buildChatText(
            system: serveConfig.systemOverride,
            userText: userTurn,
            numImages: imageGrids.count,
            quote: true
        )
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: imageGrids
        )
        let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imageGrids)
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)
        return PreparedDecidePrompt(names: names, descs: descs, ids: ids, cos16: cos16, sin16: sin16)
    }

    public func decide(
        type qtype: QuestionType,
        stateText: String,
        instructions: String,
        options: [OptionItem],
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        bidirectional: Bool = true,
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) throws -> DecideResult {
        try validateOptions(options, type: qtype)

        var encImgs = [EncodedImageBuffer]()
        var visionMs = 0.0
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try gpuGate.withLockSync {
                for img in images {
                    let ei = try encodeImageLocked(img, preferHighRes: preferHighRes)
                    encImgs.append(ei)
                    visionMs += ei.gpuMs
                }
            }
        }

        // CPU prompt construction, tokenization, and MRoPE run outside the GPU gate
        let prep = prepareDecidePrompt(
            stateText: stateText, instructions: instructions, options: options,
            imageGrids: encImgs.map(\.gridTHW), trim: trim
        )

        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try gpuGate.withLockSync {
            try autoreleasepool {
                defer { try? arena.shrinkToBaselineIfNeeded() }
                let cb = try makeCommandBuffer(stage: "decide")
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: prep.ids,
                    encodedImages: encImgs,
                    cos16: prep.cos16,
                    sin16: prep.sin16,
                    bidirectional: bidirectional,
                    useCache: false,
                    cacheOffset: 0,
                    computeReadout: true,
                    pruneLastLayer: true
                )
                let ms = try commitAndCheck(cb, stage: "decide")
                let (l, a) = readLogitsAndAux()
                return (ms, l, a)
            }
        }

        return formatDecision(
            qtype: qtype, names: prep.names, descs: prep.descs, logits: logits, aux: aux,
            seqLen: prep.ids.count, isImage: !encImgs.isEmpty,
            visionMs: visionMs, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }

    /// Non-blocking Swift Concurrency variant of `decide` that never blocks Swift's cooperative thread pool.
    public func decideAsync(
        type qtype: QuestionType,
        stateText: String,
        instructions: String,
        options: [OptionItem],
        images: [ImageInput] = [],
        encodedImages preEncoded: [EncodedImageBuffer]? = nil,
        bidirectional: Bool = true,
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) async throws -> DecideResult {
        try Task.checkCancellation()
        try validateOptions(options, type: qtype)

        var encImgs = [EncodedImageBuffer]()
        var visionMs = 0.0
        if let pre = preEncoded, !pre.isEmpty {
            try validateEncodedImages(pre)
            encImgs = pre
        } else if !images.isEmpty {
            try await gpuGate.withLockAsync {
                for img in images {
                    try Task.checkCancellation()
                    let ei = try await encodeImageAsyncLocked(img, preferHighRes: preferHighRes)
                    encImgs.append(ei)
                    visionMs += ei.gpuMs
                }
            }
        }

        let prep = prepareDecidePrompt(
            stateText: stateText, instructions: instructions, options: options,
            imageGrids: encImgs.map(\.gridTHW), trim: trim
        )

        try Task.checkCancellation()
        let (backboneMs, logits, aux): (Double, [Float], [Float16]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }
            let cb = try makeCommandBuffer(stage: "decideAsync")
            try encodeBackboneForward(
                commandBuffer: cb,
                inputIds: prep.ids,
                encodedImages: encImgs,
                cos16: prep.cos16,
                sin16: prep.sin16,
                bidirectional: bidirectional,
                useCache: false,
                cacheOffset: 0,
                computeReadout: true,
                pruneLastLayer: true
            )
            let ms = try await commitAndAwaitCheck(cb, stage: "decideAsync")
            let (l, a) = readLogitsAndAux()
            return (ms, l, a)
        }

        return formatDecision(
            qtype: qtype, names: prep.names, descs: prep.descs, logits: logits, aux: aux,
            seqLen: prep.ids.count, isImage: !encImgs.isEmpty,
            visionMs: visionMs, backboneMs: backboneMs,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor
        )
    }
}
