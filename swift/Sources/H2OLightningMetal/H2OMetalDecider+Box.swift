import Foundation
import H2OLightningHost
import Metal

extension H2OMetalDecider {
    // MARK: - Box Localization (Single-Pass Prefill + ~7 ms/tok Constrained JSON Decode + Two-Way Present!)

    private struct PreparedBoxPrompts {
        let ids: [Int]
        let cos16: [Float16]
        let sin16: [Float16]
        let nextPosStart: Int
        let pIds: [Int]
        let pCos: [Float16]
        let pSin: [Float16]
    }

    private func prepareBoxPrompts(instructions: String, gridTHW: (Int, Int, Int)) throws -> PreparedBoxPrompts {
        let chat = BoxJSONGrammarFSM.buildGroundingChatText(instructions: instructions, numImages: 1)
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: [gridTHW]
        )
        guard ids.count <= arena.boxCtx else {
            throw EngineError.contextLengthExceeded(needed: ids.count, max: arena.boxCtx)
        }
        let (pT, pH, pW, nextPosStart) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: [gridTHW])
        let (cos16, sin16) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        let presUser = PromptContract.buildUserTurn(
            stateText: "",
            instructions: BoxJSONGrammarFSM.boxPresentQuestion(for: instructions),
            optionDescriptions: ["yes", "no"],
            wideLabels: serveConfig.wideLabels.map(\.label),
            trim: true,
            ask: serveConfig.ask
        )
        let presChat = PromptContract.buildChatText(
            system: serveConfig.systemOverride, userText: presUser, numImages: 1, quote: true
        )
        let (pIds, pMM) = PromptContract.encodeMultimodalPrompt(
            chatText: presChat, tokenizer: tokenizer, imageGridsTHW: [gridTHW]
        )
        let (ppT, ppH, ppW, _) = MRoPE.computePositions(mmTokenTypeIds: pMM, imageGridsTHW: [gridTHW])
        let (pCos, pSin) = MRoPE.computeCosSinFloat16(posT: ppT, posH: ppH, posW: ppW)

        return PreparedBoxPrompts(
            ids: ids, cos16: cos16, sin16: sin16, nextPosStart: nextPosStart,
            pIds: pIds, pCos: pCos, pSin: pSin
        )
    }

    private func finalizeBoxResult(steps: [BoxJSONGrammarFSM.StepRecord], presentLogits: [Float]) -> BoxResult {
        let pLps = YFRCalibrator.logitsToOptionLogprobs(
            readoutLogits: presentLogits,
            labelTokenIdGroups: [serveConfig.wideLabels[0].tokenIds, serveConfig.wideLabels[1].tokenIds],
            idToRow: serveConfig.idToRow
        )
        let pYes = YFRCalibrator.probabilities(logprobs: pLps, temperature: 1.0)[0]
        return BoxJSONGrammarFSM.parse(steps: steps, present: pYes, calA: serveConfig.boxCalA, calB: serveConfig.boxCalB)
    }

    public func localizeBox(
        instructions: String,
        image: ImageInput? = nil,
        encodedImage preEncoded: EncodedImageBuffer? = nil,
        preferHighRes: Bool = false
    ) throws -> BoxResult {
        let encImg: EncodedImageBuffer
        if let pre = preEncoded {
            try validateEncodedImages([pre])
            encImg = pre
        } else if let img = image {
            encImg = try gpuGate.withLockSync {
                try encodeImageLocked(img, preferHighRes: preferHighRes)
            }
        } else {
            throw EngineError.missingImage
        }

        let prep = try prepareBoxPrompts(instructions: instructions, gridTHW: encImg.gridTHW)
        let fsm = BoxJSONGrammarFSM(readoutTokenIds: serveConfig.readoutTokenIds, tokenizer: tokenizer)

        let (steps, pLogits): ([BoxJSONGrammarFSM.StepRecord], [Float]) = try gpuGate.withLockSync {
            defer { try? arena.shrinkToBaselineIfNeeded() }

            // 1. Single-pass full causal Box prompt prefill into persistent KV + GDN caches
            var logits: [Float] = try autoreleasepool {
                let cb0 = try makeCommandBuffer(stage: "localizeBox.prefill")
                try arena.zeroCaches(commandBuffer: cb0)
                try encodeBackboneForward(
                    commandBuffer: cb0,
                    inputIds: prep.ids,
                    encodedImages: [encImg],
                    cos16: prep.cos16,
                    sin16: prep.sin16,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: 0,
                    computeReadout: true
                )
                _ = try commitAndCheck(cb0, stage: "localizeBox.prefill")
                return readLogitsAndAux().logits
            }
            var curOff = prep.ids.count
            var textPos = prep.nextPosStart

            // 2. Autoregressive constrained JSON decode (S = 1 -> ~7 ms/token)
            var genText = ""
            var decodedSteps = [BoxJSONGrammarFSM.StepRecord]()
            decodedSteps.reserveCapacity(BoxJSONGrammarFSM.maxTokens)

            for stepIdx in 0..<BoxJSONGrammarFSM.maxTokens {
                let (rec, nextText, done) = fsm.step(generatedText: genText, readoutLogits: logits)
                if done || rec == nil { break }
                guard let record = rec else { break }
                decodedSteps.append(record)
                genText = nextText

                if BoxJSONGrammarFSM.isCompleteBoxJSON(genText) || stepIdx == BoxJSONGrammarFSM.maxTokens - 1 {
                    break
                }
                guard curOff + 1 <= arena.boxCtx else {
                    throw EngineError.contextLengthExceeded(needed: curOff + 1, max: arena.boxCtx)
                }

                logits = try autoreleasepool {
                    let (c1, s1) = MRoPE.singleTextStepCosSinFloat16(textPos: textPos)
                    let cb = try makeCommandBuffer(stage: "localizeBox.decode[\(stepIdx)]")
                    try encodeBackboneForward(
                        commandBuffer: cb,
                        inputIds: [record.tokenId],
                        encodedImages: [],
                        cos16: c1,
                        sin16: s1,
                        bidirectional: false,
                        useCache: true,
                        cacheOffset: curOff,
                        computeReadout: true
                    )
                    _ = try commitAndCheck(cb, stage: "localizeBox.decode[\(stepIdx)]")
                    return readLogitsAndAux().logits
                }
                curOff += 1
                textPos += 1
            }

            // 3. Two-way `present` check reusing already-encoded GPU `encImg` (0 ms vision cost)
            let presentLogits: [Float] = try autoreleasepool {
                let cbP = try makeCommandBuffer(stage: "localizeBox.present")
                try encodeBackboneForward(
                    commandBuffer: cbP,
                    inputIds: prep.pIds,
                    encodedImages: [encImg],
                    cos16: prep.pCos,
                    sin16: prep.pSin,
                    bidirectional: true,
                    useCache: false,
                    cacheOffset: 0,
                    computeReadout: true,
                    pruneLastLayer: true
                )
                _ = try commitAndCheck(cbP, stage: "localizeBox.present")
                return readLogitsAndAux().logits
            }
            return (decodedSteps, presentLogits)
        }

        return finalizeBoxResult(steps: steps, presentLogits: pLogits)
    }

    /// Non-blocking Swift Concurrency variant of `localizeBox`.
    public func localizeBoxAsync(
        instructions: String,
        image: ImageInput? = nil,
        encodedImage preEncoded: EncodedImageBuffer? = nil,
        preferHighRes: Bool = false
    ) async throws -> BoxResult {
        try Task.checkCancellation()
        let encImg: EncodedImageBuffer
        if let pre = preEncoded {
            try validateEncodedImages([pre])
            encImg = pre
        } else if let img = image {
            encImg = try await gpuGate.withLockAsync {
                try Task.checkCancellation()
                return try await encodeImageAsyncLocked(img, preferHighRes: preferHighRes)
            }
        } else {
            throw EngineError.missingImage
        }

        let prep = try prepareBoxPrompts(instructions: instructions, gridTHW: encImg.gridTHW)
        let fsm = BoxJSONGrammarFSM(readoutTokenIds: serveConfig.readoutTokenIds, tokenizer: tokenizer)

        try Task.checkCancellation()
        let (steps, pLogits): ([BoxJSONGrammarFSM.StepRecord], [Float]) = try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            defer { try? arena.shrinkToBaselineIfNeeded() }

            let cb0 = try makeCommandBuffer(stage: "localizeBoxAsync.prefill")
            try arena.zeroCaches(commandBuffer: cb0)
            try encodeBackboneForward(
                commandBuffer: cb0,
                inputIds: prep.ids,
                encodedImages: [encImg],
                cos16: prep.cos16,
                sin16: prep.sin16,
                bidirectional: false,
                useCache: true,
                cacheOffset: 0,
                computeReadout: true
            )
            _ = try await commitAndAwaitCheck(cb0, stage: "localizeBoxAsync.prefill")
            var logits = readLogitsAndAux().logits

            var curOff = prep.ids.count
            var textPos = prep.nextPosStart
            var genText = ""
            var decodedSteps = [BoxJSONGrammarFSM.StepRecord]()
            decodedSteps.reserveCapacity(BoxJSONGrammarFSM.maxTokens)

            for stepIdx in 0..<BoxJSONGrammarFSM.maxTokens {
                try Task.checkCancellation()
                let (rec, nextText, done) = fsm.step(generatedText: genText, readoutLogits: logits)
                if done || rec == nil { break }
                guard let record = rec else { break }
                decodedSteps.append(record)
                genText = nextText

                if BoxJSONGrammarFSM.isCompleteBoxJSON(genText) || stepIdx == BoxJSONGrammarFSM.maxTokens - 1 {
                    break
                }
                guard curOff + 1 <= arena.boxCtx else {
                    throw EngineError.contextLengthExceeded(needed: curOff + 1, max: arena.boxCtx)
                }

                let (c1, s1) = MRoPE.singleTextStepCosSinFloat16(textPos: textPos)
                let cb = try makeCommandBuffer(stage: "localizeBoxAsync.decode[\(stepIdx)]")
                try encodeBackboneForward(
                    commandBuffer: cb,
                    inputIds: [record.tokenId],
                    encodedImages: [],
                    cos16: c1,
                    sin16: s1,
                    bidirectional: false,
                    useCache: true,
                    cacheOffset: curOff,
                    computeReadout: true
                )
                _ = try await commitAndAwaitCheck(cb, stage: "localizeBoxAsync.decode[\(stepIdx)]")
                logits = readLogitsAndAux().logits
                curOff += 1
                textPos += 1
            }

            try Task.checkCancellation()
            let cbP = try makeCommandBuffer(stage: "localizeBoxAsync.present")
            try encodeBackboneForward(
                commandBuffer: cbP,
                inputIds: prep.pIds,
                encodedImages: [encImg],
                cos16: prep.pCos,
                sin16: prep.pSin,
                bidirectional: true,
                useCache: false,
                cacheOffset: 0,
                computeReadout: true,
                pruneLastLayer: true
            )
            _ = try await commitAndAwaitCheck(cbP, stage: "localizeBoxAsync.present")
            let presentLogits = readLogitsAndAux().logits
            return (decodedSteps, presentLogits)
        }

        return finalizeBoxResult(steps: steps, presentLogits: pLogits)
    }
}
