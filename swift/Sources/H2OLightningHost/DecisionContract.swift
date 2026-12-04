import CoreGraphics
import Foundation

public enum H2OQuestionType: String, Sendable, Codable {
    case choice
    case noul
    case score
}

public struct H2OOptionItem: Sendable, Hashable, Codable {
    public let name: String
    public let description: String

    public init(name: String, description: String) {
        self.name = name
        self.description = description
    }
}

public struct H2OImageInput: Sendable {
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

public struct H2ODecideResult: Sendable, Codable {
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

    public init(
        type: String,
        choice: String?,
        probabilities: [String: Double]?,
        noul: Double?,
        score: Double?,
        confidence: Double?,
        rawProbsT1: [Double],
        seqLen: Int,
        visionMs: Double,
        backboneMs: Double,
        betaUsed: Double?,
        idkAbstained: Bool?
    ) {
        self.type = type
        self.choice = choice
        self.probabilities = probabilities
        self.noul = noul
        self.score = score
        self.confidence = confidence
        self.rawProbsT1 = rawProbsT1
        self.seqLen = seqLen
        self.visionMs = visionMs
        self.backboneMs = backboneMs
        self.betaUsed = betaUsed
        self.idkAbstained = idkAbstained
    }
}

public enum H2ODecisionValidationError: Error, LocalizedError, Sendable {
    case invalidOptions(String)

    public var errorDescription: String? {
        switch self {
        case .invalidOptions(let msg):
            return "Invalid decision options: \(msg)"
        }
    }
}

public enum H2ODecisionFormatter {
    public static func validateOptions(
        _ options: [H2OOptionItem],
        type qtype: H2OQuestionType,
        maxOptions: Int
    ) throws {
        guard !options.isEmpty else {
            throw H2ODecisionValidationError.invalidOptions("options must not be empty")
        }
        guard options.count <= maxOptions else {
            throw H2ODecisionValidationError.invalidOptions(
                "options count \(options.count) exceeds max wide_labels \(maxOptions)"
            )
        }
        if qtype == .noul {
            guard options.count == 2 else {
                throw H2ODecisionValidationError.invalidOptions(
                    "noul questions require exactly 2 options (got \(options.count))"
                )
            }
        }
        if qtype == .choice {
            var seen = Set<String>()
            seen.reserveCapacity(options.count)
            for opt in options {
                guard seen.insert(opt.name).inserted else {
                    throw H2ODecisionValidationError.invalidOptions(
                        "duplicate choice option name '\(opt.name)'"
                    )
                }
            }
        }
    }

    public static func formatDecision(
        qtype: H2OQuestionType,
        names: [String],
        descs: [String],
        logits: [Float],
        aux: [Float16],
        seqLen: Int,
        isImage: Bool,
        visionMs: Double,
        backboneMs: Double,
        serveConfig: H2OServeConfig,
        calibrator: YFRCalibrator,
        useCalibrator: Bool,
        applyIDK: Bool,
        applyFloor: Bool
    ) -> H2ODecideResult {
        var names = names
        var descs = descs
        let labelGroups = (0..<names.count).map { serveConfig.wideLabels[$0].tokenIds }
        var lps = YFRCalibrator.logitsToOptionLogprobs(
            readoutLogits: logits, labelTokenIdGroups: labelGroups, idToRow: serveConfig.idToRow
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

        let tType = serveConfig.temperature(for: qtype.rawValue, nOptions: names.count, isImage: isImage)
        var probs = YFRCalibrator.probabilities(logprobs: lps, temperature: tType)
        var betaUsed: Double? = nil

        if useCalibrator && (qtype == .choice || qtype == .noul) {
            let p1 = YFRCalibrator.toT1(probs, temperature: tType)
            let x16 = YFRCalibrator.buildFeatures(
                p1: p1, isYesNo: qtype == .noul, isImage: isImage, inputTokens: seqLen
            )
            let calOut = calibrator.apply(p1: p1, x16: x16, residual4x2560FP16: aux)
            probs = calOut.probs
            betaUsed = calOut.beta
        }

        if qtype == .noul {
            let floor = applyFloor ? serveConfig.noulFloor : 0.0
            let py = YFRCalibrator.commitNoul(probs[0], floor: floor)
            return H2ODecideResult(
                type: "noul", choice: nil, probabilities: nil, noul: py, score: nil,
                confidence: nil, rawProbsT1: rawT1, seqLen: seqLen,
                visionMs: visionMs, backboneMs: backboneMs, betaUsed: betaUsed, idkAbstained: nil
            )
        }

        if qtype == .score {
            let scoreVal = probs.enumerated().reduce(0.0) { $0 + Double($1.offset) * $1.element }
            let pMap = Dictionary(uniqueKeysWithValues: probs.enumerated().map { (String($0.offset), $0.element) })
            return H2ODecideResult(
                type: "score", choice: nil, probabilities: pMap, noul: nil, score: scoreVal,
                confidence: YFRCalibrator.confidenceScore(probs), rawProbsT1: rawT1, seqLen: seqLen,
                visionMs: visionMs, backboneMs: backboneMs, betaUsed: betaUsed, idkAbstained: nil
            )
        }

        var pMap = Dictionary(uniqueKeysWithValues: zip(names, probs))
        var bestChoice = names[probs.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0]
        var conf = YFRCalibrator.confidenceScore(probs)
        var idkAbstained: Bool? = nil

        if applyIDK, let idkName = YFRCalibrator.idkOption(names: names, descriptions: descs), serveConfig.idkCutoff > 0 {
            let real = pMap.filter { $0.key != idkName }
            if real.isEmpty {
                // Sole IDK option: keep normalized probability 1.0 instead of rescaling to idkCutoff!
                idkAbstained = true
                pMap = [idkName: 1.0]
                bestChoice = idkName
                conf = YFRCalibrator.confidenceScore([1.0])
            } else {
                let sReal = real.values.reduce(0, +)
                let rn = real.mapValues { sReal > 0 ? ($0 / sReal) : (1.0 / Double(real.count)) }
                let topReal = rn.values.max() ?? 0.0
                let abstained = topReal < serveConfig.idkCutoff
                idkAbstained = abstained
                if abstained {
                    for n in names {
                        pMap[n] = (n == idkName) ? serveConfig.idkCutoff : (1.0 - serveConfig.idkCutoff) * (rn[n] ?? 0.0)
                    }
                    bestChoice = idkName
                    conf = YFRCalibrator.confidenceScore(names.map { pMap[$0] ?? 0.0 })
                }
            }
        }

        return H2ODecideResult(
            type: "choice", choice: bestChoice, probabilities: pMap, noul: nil, score: nil,
            confidence: conf, rawProbsT1: rawT1, seqLen: seqLen,
            visionMs: visionMs, backboneMs: backboneMs, betaUsed: betaUsed, idkAbstained: idkAbstained
        )
    }
}
