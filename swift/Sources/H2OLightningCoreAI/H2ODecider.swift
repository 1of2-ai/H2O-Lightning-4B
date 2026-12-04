@_exported import H2OLightningHost

#if canImport(CoreAI)
import CoreAI
import CoreGraphics
import Foundation

/// High-level Swift 6 Core AI runtime for H2O-Lightning-4B v2.0.3 (macOS 27.2+ Apple Silicon GPU).
///
/// Supports:
///   - Universal portable `.aimodel` bundles (runs on every Apple Silicon Mac via Core AI GPU
///     on-device specialization + `AIModelCache`), as well as precompiled `.aimodelc` closures.
///   - `decide(...)` for `choice` (up to 255 options), `noul` (`noul_floor = 0.801`), `score`,
///     `idk.cutoff = 0.80`, `Y_FR` residual calibration, true two-way bidirectional vs one-way attention,
///     and 0..4 aspect-bucketed images (up to 1280×736 / 736×1280 high-res desktop buckets).
///   - `localizeBox(...)` for stateful causal constrained JSON `{"bbox_2d":[x1,y1,x2,y2]}` decode
///     (4096-token KV context), Platt confidence calibration, and two-way `present` probability.
@available(macOS 27.0, *)
public final class H2ODecider: @unchecked Sendable {
    public enum QuestionType: String, Sendable, Codable {
        case choice
        case noul
        case score
    }

    public struct OptionItem: Sendable {
        public let name: String
        public let description: String
        public init(name: String, description: String) {
            self.name = name
            self.description = description
        }
    }

    public struct ImageInput: Sendable {
        public let rgb: [UInt8]
        public let width: Int
        public let height: Int
        public let bucket: VisionBucket?

        public init(rgb: [UInt8], width: Int, height: Int, bucket: VisionBucket? = nil) {
            self.rgb = rgb
            self.width = width
            self.height = height
            self.bucket = bucket
        }

        public init(url: URL, bucket: VisionBucket? = nil) throws {
            let decoded = try ImagePreprocess.loadRGB(from: url)
            self.rgb = decoded.rgb
            self.width = decoded.width
            self.height = decoded.height
            self.bucket = bucket
        }

        public init(cgImage: CGImage, bucket: VisionBucket? = nil) throws {
            let decoded = try ImagePreprocess.extractRGB(from: cgImage)
            self.rgb = decoded.rgb
            self.width = decoded.width
            self.height = decoded.height
            self.bucket = bucket
        }
    }

    public struct DecideResult: Sendable, Codable {
        public let type: String
        public let choice: String?
        public let probabilities: [String: Double]?
        public let noul: Double?
        public let score: Double?
        public let confidence: Double?
        public let rawProbsT1: [Double]
        public let seqLen: Int
        public let visionMs: Double
        public let backboneMs: Double
        public let betaUsed: Double?
        public let idkAbstained: Bool?
    }

    public enum RuntimeError: Error, LocalizedError {
        case missingFunction(String)
        case missingDescriptor(String)
        case visionNotConfigured

        public var errorDescription: String? {
            switch self {
            case .missingFunction(let n): return "Core AI model missing function '\(n)'"
            case .missingDescriptor(let n): return "Core AI function missing tensor descriptor '\(n)'"
            case .visionNotConfigured: return "Vision model URL was not provided"
            }
        }
    }

    public let config: H2OServeConfig
    public let tokenizer: Qwen35Tokenizer
    public let calibrator: YFRCalibrator

    private let backboneURL: URL
    private let visionURL: URL?

    private let backbone: AIModel
    private let embedFn: InferenceFunction
    private let embedDesc: InferenceFunctionDescriptor
    private let decideFn: InferenceFunction
    private let decideDesc: InferenceFunctionDescriptor
    private let boxFn: InferenceFunction?
    private let boxDesc: InferenceFunctionDescriptor?

    private var visionModel: AIModel?
    private var visionFns: [String: (InferenceFunction, InferenceFunctionDescriptor)] = [:]
    public private(set) var availableVisionBuckets: [VisionBucket] = VisionBucket.allBuckets

    /// Load an `.aimodel` (universal portable, specialized onto the local Mac's GPU and cached
    /// via `AIModelCache`) or a precompiled `.aimodelc`.
    private static func loadCoreAIModel(at url: URL) async throws -> AIModel {
        if url.pathExtension == "aimodelc" {
            return try await AIModel(contentsOf: url, options: .default)
        }
        let gpuOpts = SpecializationOptions(preferredComputeUnitKind: .gpu)
        do {
            return try await AIModel.specialize(
                contentsOf: url,
                options: gpuOpts,
                cache: .default,
                cachePolicy: .default
            )
        } catch {
            // Bare CLI binaries or sandboxed processes without an app cache container fall back
            // cleanly to direct in-process GPU specialization.
            return try await AIModel(contentsOf: url, options: gpuOpts)
        }
    }

    /// Convenience initializer for a packaged `H2O-Lightning-4B-CoreAI` release bundle directory.
    public convenience init(bundleDir: URL) async throws {
        let assets = bundleDir.appendingPathComponent("assets")
        let backboneURL = assets.appendingPathComponent("h2o_lightning_4b_backbone_q4km_attn6.aimodel")
        let metadataURL = bundleDir.appendingPathComponent("backbone_metadata.json")
        let visionCandidate = assets.appendingPathComponent("h2o_lightning_4b_vision_fp16w32.aimodel")
        let visionURL = FileManager.default.fileExists(atPath: visionCandidate.path) ? visionCandidate : nil
        try await self.init(
            modelDir: bundleDir,
            backboneURL: backboneURL,
            metadataURL: metadataURL,
            visionURL: visionURL
        )
    }

    public init(
        modelDir: URL,
        backboneURL: URL,
        metadataURL: URL,
        visionURL: URL? = nil
    ) async throws {
        self.backboneURL = backboneURL
        self.visionURL = visionURL

        let tokPath = modelDir.appendingPathComponent("tokenizer/tokenizer.json")
        let tokURL = FileManager.default.fileExists(atPath: tokPath.path)
            ? tokPath
            : modelDir.appendingPathComponent("tokenizer.json")
        self.tokenizer = try Qwen35Tokenizer(tokenizerJSONURL: tokURL)
        self.config = try H2OServeConfig(
            serveConfigURL: modelDir.appendingPathComponent("serve_config.json"),
            metadataURL: metadataURL
        )
        self.calibrator = try YFRCalibrator(modelDir: modelDir)

        self.backbone = try await Self.loadCoreAIModel(at: backboneURL)
        guard let eFn = try backbone.loadFunction(named: "embed"),
              let eDesc = backbone.functionDescriptor(for: "embed")
        else { throw RuntimeError.missingFunction("embed") }
        guard let dFn = try backbone.loadFunction(named: "decide"),
              let dDesc = backbone.functionDescriptor(for: "decide")
        else { throw RuntimeError.missingFunction("decide") }

        self.embedFn = eFn
        self.embedDesc = eDesc
        self.decideFn = dFn
        self.decideDesc = dDesc
        self.boxFn = try? backbone.loadFunction(named: "box_step")
        self.boxDesc = backbone.functionDescriptor(for: "box_step")

        if let vURL = visionURL {
            try await loadVisionIfNeeded(vURL)
        }
    }

    private func loadVisionIfNeeded(_ url: URL) async throws {
        if visionModel != nil { return }
        let vm = try await Self.loadCoreAIModel(at: url)
        self.visionModel = vm
        var buckets = [VisionBucket]()
        for b in VisionBucket.allBuckets {
            if let fn = try? vm.loadFunction(named: b.entrypointName),
               let desc = vm.functionDescriptor(for: b.entrypointName) {
                visionFns[b.entrypointName] = (fn, desc)
                buckets.append(b)
            }
        }
        if !buckets.isEmpty {
            self.availableVisionBuckets = buckets
        }
    }

    // MARK: - Stride-safe NDArray helpers

    private static func isContiguous(_ shape: Span<Int>, _ strides: Span<Int>) -> Bool {
        var expected = 1
        for d in (0..<shape.count).reversed() {
            if strides[d] != expected { return false }
            expected *= shape[d]
        }
        return true
    }

    private static func fillNDArray<T: BitwiseCopyable>(_ arr: inout NDArray, as type: T.Type, values: [T]) {
        arr.mutableRawView().view(as: type).withUnsafeMutablePointer { ptr, shape, strides in
            let n = values.count
            if isContiguous(shape, strides) {
                values.withUnsafeBufferPointer { src in
                    ptr.update(from: src.baseAddress!, count: n)
                }
                return
            }
            let rank = shape.count
            var idx = [Int](repeating: 0, count: rank)
            for i in 0..<n {
                var off = 0
                for d in 0..<rank { off += idx[d] * strides[d] }
                ptr[off] = values[i]
                var dim = rank - 1
                while dim >= 0 {
                    idx[dim] += 1
                    if idx[dim] < shape[dim] { break }
                    idx[dim] = 0
                    dim -= 1
                }
            }
        }
    }

    private static func readNDArray<T: BitwiseCopyable>(_ arr: NDArray, as type: T.Type, count: Int) -> [T] {
        arr.view(as: type).withUnsafePointer { ptr, shape, strides in
            if isContiguous(shape, strides) {
                return Array(UnsafeBufferPointer(start: ptr, count: count))
            }
            var out = [T]()
            out.reserveCapacity(count)
            let rank = shape.count
            var idx = [Int](repeating: 0, count: rank)
            for _ in 0..<count {
                var off = 0
                for d in 0..<rank { off += idx[d] * strides[d] }
                out.append(ptr[off])
                var dim = rank - 1
                while dim >= 0 {
                    idx[dim] += 1
                    if idx[dim] < shape[dim] { break }
                    idx[dim] = 0
                    dim -= 1
                }
            }
            return out
        }
    }

    private static func zeroNDArray(_ arr: inout NDArray) {
        arr.mutableRawView().view(as: Float16.self).withUnsafeMutablePointer { ptr, shape, strides in
            var maxOff = 0
            for d in 0..<shape.count where shape[d] > 0 {
                maxOff += (shape[d] - 1) * strides[d]
            }
            memset(ptr, 0, (maxOff + 1) * MemoryLayout<Float16>.stride)
        }
    }

    private static func ndDescriptor(_ desc: InferenceFunctionDescriptor, input name: String) throws -> NDArrayDescriptor {
        guard case .ndArray(let d) = desc.inputDescriptor(of: name) else {
            throw RuntimeError.missingDescriptor("input:\(name)")
        }
        return d
    }

    private static func ndDescriptor(_ desc: InferenceFunctionDescriptor, output name: String) throws -> NDArrayDescriptor {
        guard case .ndArray(let d) = desc.outputDescriptor(of: name) else {
            throw RuntimeError.missingDescriptor("output:\(name)")
        }
        return d
    }

    private static func ndDescriptor(_ desc: InferenceFunctionDescriptor, state name: String) throws -> NDArrayDescriptor {
        guard case .ndArray(let d) = desc.stateDescriptor(of: name) else {
            throw RuntimeError.missingDescriptor("state:\(name)")
        }
        return d
    }

    // MARK: - Core primitives: Vision, Embed, Decide, Box

    public func encodeImage(_ input: ImageInput, preferHighRes: Bool = false) async throws -> (embeds: [Float16], bucket: VisionBucket, ms: Double) {
        guard let vURL = visionURL else { throw RuntimeError.visionNotConfigured }
        try await loadVisionIfNeeded(vURL)
        let bucket = input.bucket ?? VisionBucket.select(
            width: input.width,
            height: input.height,
            available: availableVisionBuckets,
            preferHighRes: preferHighRes
        )
        guard let (vFn, vDesc) = visionFns[bucket.entrypointName] else {
            throw RuntimeError.missingFunction(bucket.entrypointName)
        }
        let patches = ImagePreprocess.preprocessToPatches(
            rgb: input.rgb, inWidth: input.width, inHeight: input.height, bucket: bucket
        )
        let inD = try Self.ndDescriptor(vDesc, input: "patches")
        let outD = try Self.ndDescriptor(vDesc, output: "image_embeds")
        var inArr = NDArray(descriptor: inD.resolvingDynamicDimensions([bucket.numPatches, 1536]))
        Self.fillNDArray(&inArr, as: Float.self, values: patches)
        var outArr = NDArray(descriptor: outD.resolvingDynamicDimensions([bucket.numTokens, 2560]))

        var outViews = InferenceFunction.MutableViews()
        outViews.insert(&outArr, for: "image_embeds")
        let t0 = ContinuousClock.now
        _ = try await vFn.run(
            inputs: ["patches": inArr],
            states: InferenceFunction.MutableViews(),
            outputViews: consume outViews
        )
        let ms = Self.elapsedMs(since: t0)
        let embeds = Self.readNDArray(outArr, as: Float16.self, count: bucket.numTokens * 2560)
        return (embeds, bucket, ms)
    }

    public func embedTokens(_ ids: [Int]) async throws -> [Float16] {
        let s = ids.count
        let inD = try Self.ndDescriptor(embedDesc, input: "input_ids")
        let outD = try Self.ndDescriptor(embedDesc, output: "inputs_embeds")
        var inArr = NDArray(descriptor: inD.resolvingDynamicDimensions([1, s]))
        Self.fillNDArray(&inArr, as: Int32.self, values: ids.map { Int32($0) })
        var outArr = NDArray(descriptor: outD.resolvingDynamicDimensions([1, s, 2560]))
        var outViews = InferenceFunction.MutableViews()
        outViews.insert(&outArr, for: "inputs_embeds")
        _ = try await embedFn.run(
            inputs: ["input_ids": inArr],
            states: InferenceFunction.MutableViews(),
            outputViews: consume outViews
        )
        return Self.readNDArray(outArr, as: Float16.self, count: s * 2560)
    }

    public static let defaultCacheBuckets: [Int] = [256, 768, 1536, 3072, 4096]

    private func pickCacheLen(_ seqLen: Int, useCacheBuckets: Bool) -> Int {
        guard useCacheBuckets else { return seqLen }
        for b in Self.defaultCacheBuckets where seqLen <= b {
            return b
        }
        return seqLen
    }

    private func runDecideCore(
        inputIds: [Int],
        mmTypes: [Int],
        imageEmbeds: [[Float16]],
        imageGridsTHW: [(Int, Int, Int)],
        bidirectional: Bool,
        useCacheBuckets: Bool = true
    ) async throws -> (logits: [Float], auxResiduals: [Float16], ms: Double) {
        let seqLen = inputIds.count
        let tLen = pickCacheLen(seqLen, useCacheBuckets: useCacheBuckets)

        var paddedIds = inputIds
        if tLen > seqLen {
            paddedIds.append(contentsOf: repeatElement(0, count: tLen - seqLen))
        }
        var x = try await embedTokens(paddedIds)
        if tLen > seqLen {
            let zeroStart = seqLen * 2560
            for i in zeroStart..<(tLen * 2560) { x[i] = 0 }
        }

        // Scatter vision embeddings into <|image_pad|> positions
        if !imageEmbeds.isEmpty {
            var flatImg = [Float16]()
            flatImg.reserveCapacity(imageEmbeds.reduce(0) { $0 + $1.count })
            for em in imageEmbeds { flatImg.append(contentsOf: em) }
            var imgTokIdx = 0
            for (pos, tid) in inputIds.enumerated() where tid == PromptContract.imagePadTokenId {
                let dst = pos * 2560
                let src = imgTokIdx * 2560
                for c in 0..<2560 {
                    x[dst + c] = flatImg[src + c]
                }
                imgTokIdx += 1
            }
            precondition(imgTokIdx * 2560 == flatImg.count, "Image pad token count mismatch")
        }

        let (pT, pH, pW, _) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: imageGridsTHW)
        let (rawCos, rawSin) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)
        var cos16 = [Float16](repeating: 1, count: tLen * 64)
        var sin16 = [Float16](repeating: 0, count: tLen * 64)
        for i in 0..<(seqLen * 64) {
            cos16[i] = rawCos[i]
            sin16[i] = rawSin[i]
        }

        let negInf = Float16(-65504.0)
        var mask = [Float16](repeating: negInf, count: tLen * tLen)
        if bidirectional {
            for row in 0..<seqLen {
                let rOff = row * tLen
                for col in 0..<seqLen {
                    mask[rOff + col] = 0
                }
            }
        } else {
            for row in 0..<seqLen {
                let rOff = row * tLen
                for col in 0...row {
                    mask[rOff + col] = 0
                }
            }
        }
        if tLen > seqLen {
            for idx in seqLen..<tLen {
                mask[idx * tLen + idx] = 0
            }
        }

        var lastSel = [Float16](repeating: 0, count: tLen)
        lastSel[seqLen - 1] = 1.0

        let rCount = config.readoutTokenIds.count
        var xArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, input: "inputs_embeds").resolvingDynamicDimensions([1, tLen, 2560]))
        var cArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, input: "rope_cos").resolvingDynamicDimensions([1, tLen, 64]))
        var sArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, input: "rope_sin").resolvingDynamicDimensions([1, tLen, 64]))
        var mArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, input: "attn_mask").resolvingDynamicDimensions([1, 1, tLen, tLen]))
        var selArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, input: "last_pos_selector").resolvingDynamicDimensions([1, 1, tLen]))
        Self.fillNDArray(&xArr, as: Float16.self, values: x)
        Self.fillNDArray(&cArr, as: Float16.self, values: cos16)
        Self.fillNDArray(&sArr, as: Float16.self, values: sin16)
        Self.fillNDArray(&mArr, as: Float16.self, values: mask)
        Self.fillNDArray(&selArr, as: Float16.self, values: lastSel)

        var logitsArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, output: "readout_logits").resolvingDynamicDimensions([1, rCount]))
        var auxArr = NDArray(descriptor: try Self.ndDescriptor(decideDesc, output: "aux_residuals").resolvingDynamicDimensions([4, 2560]))
        var outViews = InferenceFunction.MutableViews()
        outViews.insert(&logitsArr, for: "readout_logits")
        outViews.insert(&auxArr, for: "aux_residuals")

        let t0 = ContinuousClock.now
        _ = try await decideFn.run(
            inputs: [
                "inputs_embeds": xArr,
                "rope_cos": cArr,
                "rope_sin": sArr,
                "attn_mask": mArr,
                "last_pos_selector": selArr,
            ],
            states: InferenceFunction.MutableViews(),
            outputViews: consume outViews
        )
        let ms = Self.elapsedMs(since: t0)
        let logits = Self.readNDArray(logitsArr, as: Float.self, count: rCount)
        let aux = Self.readNDArray(auxArr, as: Float16.self, count: 4 * 2560)
        return (logits, aux, ms)
    }

    public func decide(
        type qtype: QuestionType,
        stateText: String,
        instructions: String,
        options: [OptionItem],
        images: [ImageInput] = [],
        bidirectional: Bool = true,
        useCalibrator: Bool = true,
        applyIDK: Bool = false,
        applyFloor: Bool = true,
        trim: Bool = true,
        preferHighRes: Bool = false
    ) async throws -> DecideResult {
        var names = options.map(\.name)
        var descs = options.map(\.description)

        var imgEmbeds = [[Float16]]()
        var imgGrids = [(Int, Int, Int)]()
        var visionMs = 0.0
        if !images.isEmpty {
            for img in images {
                let enc = try await encodeImage(img, preferHighRes: preferHighRes)
                imgEmbeds.append(enc.embeds)
                imgGrids.append(enc.bucket.gridTHW)
                visionMs += enc.ms
            }
        }

        let labels = config.wideLabels.map(\.label)
        let userTurn = PromptContract.buildUserTurn(
            stateText: stateText,
            instructions: instructions,
            optionDescriptions: descs,
            wideLabels: labels,
            trim: trim,
            ask: config.ask
        )
        let chat = PromptContract.buildChatText(
            system: config.systemOverride,
            userText: userTurn,
            numImages: images.count,
            quote: true
        )
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: imgGrids
        )
        let fwd = try await runDecideCore(
            inputIds: ids,
            mmTypes: mmTypes,
            imageEmbeds: imgEmbeds,
            imageGridsTHW: imgGrids,
            bidirectional: bidirectional
        )

        let labelGroups = (0..<names.count).map { config.wideLabels[$0].tokenIds }
        var lps = YFRCalibrator.logitsToOptionLogprobs(
            readoutLogits: fwd.logits, labelTokenIdGroups: labelGroups, idToRow: config.idToRow
        )
        let rawT1 = YFRCalibrator.probabilities(logprobs: lps, temperature: 1.0)

        if qtype == .noul {
            let low = names.map { $0.lowercased() }
            let tIdx = low.firstIndex(of: "true")
                ?? low.firstIndex(where: { PromptContract.noulPositiveNames.contains($0) })
                ?? 0
            let order = [tIdx] + (0..<names.count).filter { $0 != tIdx }
            names = order.map { names[$0] }
            descs = order.map { descs[$0] }
            lps = order.map { lps[$0] }
        }

        let tType = config.temperature(for: qtype.rawValue, nOptions: names.count, isImage: !images.isEmpty)
        var probs = YFRCalibrator.probabilities(logprobs: lps, temperature: tType)
        var betaUsed: Double? = nil

        if useCalibrator && (qtype == .choice || qtype == .noul) {
            let p1 = YFRCalibrator.toT1(probs, temperature: tType)
            let x16 = YFRCalibrator.buildFeatures(
                p1: p1, isYesNo: qtype == .noul, isImage: !images.isEmpty, inputTokens: ids.count
            )
            let calOut = calibrator.apply(p1: p1, x16: x16, residual4x2560FP16: fwd.auxResiduals)
            probs = calOut.probs
            betaUsed = calOut.beta
        }

        if qtype == .noul {
            let floor = applyFloor ? config.noulFloor : 0.0
            let py = YFRCalibrator.commitNoul(probs[0], floor: floor)
            return DecideResult(
                type: "noul", choice: nil, probabilities: nil, noul: py, score: nil,
                confidence: nil, rawProbsT1: rawT1, seqLen: ids.count,
                visionMs: visionMs, backboneMs: fwd.ms, betaUsed: betaUsed, idkAbstained: nil
            )
        }

        if qtype == .score {
            let scoreVal = probs.enumerated().reduce(0.0) { $0 + Double($1.offset) * $1.element }
            let pMap = Dictionary(uniqueKeysWithValues: probs.enumerated().map { (String($0.offset), $0.element) })
            return DecideResult(
                type: "score", choice: nil, probabilities: pMap, noul: nil, score: scoreVal,
                confidence: YFRCalibrator.confidenceScore(probs), rawProbsT1: rawT1, seqLen: ids.count,
                visionMs: visionMs, backboneMs: fwd.ms, betaUsed: betaUsed, idkAbstained: nil
            )
        }

        var pMap = Dictionary(uniqueKeysWithValues: zip(names, probs))
        var bestChoice = names[probs.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0]
        var conf = YFRCalibrator.confidenceScore(probs)
        var idkAbstained: Bool? = nil

        if applyIDK, let idkName = YFRCalibrator.idkOption(names: names, descriptions: descs), config.idkCutoff > 0 {
            let real = pMap.filter { $0.key != idkName }
            let sReal = real.values.reduce(0, +)
            let rn = real.mapValues { sReal > 0 ? ($0 / sReal) : (1.0 / Double(real.count)) }
            let topReal = rn.values.max() ?? 0.0
            let abstained = topReal < config.idkCutoff
            idkAbstained = abstained
            if abstained {
                for n in names {
                    pMap[n] = (n == idkName) ? config.idkCutoff : (1.0 - config.idkCutoff) * (rn[n] ?? 0.0)
                }
                bestChoice = idkName
                conf = YFRCalibrator.confidenceScore(names.map { pMap[$0]! })
            }
        }

        return DecideResult(
            type: "choice", choice: bestChoice, probabilities: pMap, noul: nil, score: nil,
            confidence: conf, rawProbsT1: rawT1, seqLen: ids.count,
            visionMs: visionMs, backboneMs: fwd.ms, betaUsed: betaUsed, idkAbstained: idkAbstained
        )
    }

    public func localizeBox(instructions: String, image: ImageInput, preferHighRes: Bool = false) async throws -> BoxResult {
        guard let bFn = boxFn, let bDesc = boxDesc else {
            throw RuntimeError.missingFunction("box_step")
        }
        let enc = try await encodeImage(image, preferHighRes: preferHighRes)

        let chat = BoxJSONGrammarFSM.buildGroundingChatText(instructions: instructions, numImages: 1)
        let (ids, mmTypes) = PromptContract.encodeMultimodalPrompt(
            chatText: chat, tokenizer: tokenizer, imageGridsTHW: [enc.bucket.gridTHW]
        )
        let seqLen = ids.count
        var promptX = try await embedTokens(ids)
        var imgTokIdx = 0
        for (pos, tid) in ids.enumerated() where tid == PromptContract.imagePadTokenId {
            let dst = pos * 2560
            let src = imgTokIdx * 2560
            for c in 0..<2560 { promptX[dst + c] = enc.embeds[src + c] }
            imgTokIdx += 1
        }

        let (pT, pH, pW, nextPosStart) = MRoPE.computePositions(mmTokenTypeIds: mmTypes, imageGridsTHW: [enc.bucket.gridTHW])
        let (cosAll, sinAll) = MRoPE.computeCosSinFloat16(posT: pT, posH: pH, posW: pW)

        // Allocate fresh zeroed mutable state tensors
        let kDesc = try Self.ndDescriptor(bDesc, state: "k_cache")
        let boxCtx = kDesc.shape[3]
        var kCache = NDArray(descriptor: kDesc)
        var vCache = NDArray(descriptor: try Self.ndDescriptor(bDesc, state: "v_cache"))
        var convStates = NDArray(descriptor: try Self.ndDescriptor(bDesc, state: "conv_states"))
        var recStates = NDArray(descriptor: try Self.ndDescriptor(bDesc, state: "rec_states"))
        Self.zeroNDArray(&kCache)
        Self.zeroNDArray(&vCache)
        Self.zeroNDArray(&convStates)
        Self.zeroNDArray(&recStates)

        let rCount = config.readoutTokenIds.count
        var logitsArr = NDArray(descriptor: try Self.ndDescriptor(bDesc, output: "readout_logits").resolvingDynamicDimensions([1, rCount]))
        let negInf = Float16(-65504.0)

        func runBoxStep(xVals: [Float16], cVals: [Float16], sVals: [Float16], sLen: Int, offset: Int) async throws -> [Float] {
            var xA = NDArray(descriptor: try Self.ndDescriptor(bDesc, input: "inputs_embeds").resolvingDynamicDimensions([1, sLen, 2560]))
            var cA = NDArray(descriptor: try Self.ndDescriptor(bDesc, input: "rope_cos").resolvingDynamicDimensions([1, sLen, 64]))
            var sA = NDArray(descriptor: try Self.ndDescriptor(bDesc, input: "rope_sin").resolvingDynamicDimensions([1, sLen, 64]))
            var oA = NDArray(descriptor: try Self.ndDescriptor(bDesc, input: "cache_offset"))
            var mA = NDArray(descriptor: try Self.ndDescriptor(bDesc, input: "kv_mask").resolvingDynamicDimensions([1, 1, sLen, boxCtx]))

            var kvMask = [Float16](repeating: negInf, count: sLen * boxCtx)
            for qi in 0..<sLen {
                let rOff = qi * boxCtx
                let valid = min(offset + qi + 1, boxCtx)
                for ki in 0..<valid { kvMask[rOff + ki] = 0 }
            }
            Self.fillNDArray(&xA, as: Float16.self, values: xVals)
            Self.fillNDArray(&cA, as: Float16.self, values: cVals)
            Self.fillNDArray(&sA, as: Float16.self, values: sVals)
            Self.fillNDArray(&oA, as: Int32.self, values: [Int32(offset)])
            Self.fillNDArray(&mA, as: Float16.self, values: kvMask)

            var states = InferenceFunction.MutableViews()
            states.insert(&kCache, for: "k_cache")
            states.insert(&vCache, for: "v_cache")
            states.insert(&convStates, for: "conv_states")
            states.insert(&recStates, for: "rec_states")
            var outViews = InferenceFunction.MutableViews()
            outViews.insert(&logitsArr, for: "readout_logits")
            _ = try await bFn.run(
                inputs: [
                    "inputs_embeds": xA,
                    "rope_cos": cA,
                    "rope_sin": sA,
                    "cache_offset": oA,
                    "kv_mask": mA,
                ],
                states: consume states,
                outputViews: consume outViews
            )
            return Self.readNDArray(logitsArr, as: Float.self, count: rCount)
        }

        // Prefill prompt in fixed chunk sizes (64, 16, 1) -> zero per-prompt shape recompiles!
        var curOff = 0
        var logits = [Float]()
        while curOff < seqLen {
            let rem = seqLen - curOff
            let chunk = rem >= 64 ? 64 : (rem >= 16 ? 16 : 1)
            let xChunk = Array(promptX[(curOff * 2560)..<((curOff + chunk) * 2560)])
            let cChunk = Array(cosAll[(curOff * 64)..<((curOff + chunk) * 64)])
            let sChunk = Array(sinAll[(curOff * 64)..<((curOff + chunk) * 64)])
            logits = try await runBoxStep(xVals: xChunk, cVals: cChunk, sVals: sChunk, sLen: chunk, offset: curOff)
            curOff += chunk
        }
        var textPos = nextPosStart

        let fsm = BoxJSONGrammarFSM(readoutTokenIds: config.readoutTokenIds, tokenizer: tokenizer)
        var genText = ""
        var steps = [BoxJSONGrammarFSM.StepRecord]()

        for _ in 0..<BoxJSONGrammarFSM.maxTokens {
            let (rec, nextText, done) = fsm.step(generatedText: genText, readoutLogits: logits)
            if done || rec == nil { break }
            steps.append(rec!)
            genText = nextText

            let tokX = try await embedTokens([rec!.tokenId])
            let (c1, s1) = MRoPE.singleTextStepCosSinFloat16(textPos: textPos)
            logits = try await runBoxStep(xVals: tokX, cVals: c1, sVals: s1, sLen: 1, offset: curOff)
            curOff += 1
            textPos += 1
        }

        // Two-way `present` check reusing already-encoded `enc.embeds` directly!
        let presUser = PromptContract.buildUserTurn(
            stateText: "",
            instructions: BoxJSONGrammarFSM.boxPresentQuestion(for: instructions),
            optionDescriptions: ["yes", "no"],
            wideLabels: config.wideLabels.map(\.label),
            trim: true,
            ask: config.ask
        )
        let presChat = PromptContract.buildChatText(
            system: config.systemOverride, userText: presUser, numImages: 1, quote: true
        )
        let (pIds, pMM) = PromptContract.encodeMultimodalPrompt(
            chatText: presChat, tokenizer: tokenizer, imageGridsTHW: [enc.bucket.gridTHW]
        )
        let pFwd = try await runDecideCore(
            inputIds: pIds, mmTypes: pMM, imageEmbeds: [enc.embeds],
            imageGridsTHW: [enc.bucket.gridTHW], bidirectional: true
        )
        let pLps = YFRCalibrator.logitsToOptionLogprobs(
            readoutLogits: pFwd.logits,
            labelTokenIdGroups: [config.wideLabels[0].tokenIds, config.wideLabels[1].tokenIds],
            idToRow: config.idToRow
        )
        let pYes = YFRCalibrator.probabilities(logprobs: pLps, temperature: 1.0)[0]
        return BoxJSONGrammarFSM.parse(steps: steps, present: pYes)
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = ContinuousClock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }
}
#endif
