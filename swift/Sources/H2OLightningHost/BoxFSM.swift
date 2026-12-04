import Foundation

/// Exact H2O-Lightning-4B v2.0.3 constrained JSON Box FSM, leading-digit confidence parser,
/// and Platt calibrator (`a = 0.7165`, `b = 2.1989`).
public struct BoxResult: Sendable, Codable {
    public struct Rect: Sendable, Codable {
        public let left: Double
        public let top: Double
        public let right: Double
        public let bottom: Double
    }

    public let found: Bool
    public let box: Rect
    public let confidence: Double
    public let rawConfidence: Double
    public let present: Double
    public let rawText: String
}

public final class BoxJSONGrammarFSM: @unchecked Sendable {
    public static let boxSystem = "You are a vision grounding engine. You locate the target named in the request in the image and reply with its bounding box as JSON."
    public static let maxTokens = 32
    public static let calA = 0.7165
    public static let calB = 2.1989

    private static let backtickRegex = try! NSRegularExpression(pattern: #"`([^`]+)`"#)
    private static let trailingInBacktickRegex = try! NSRegularExpression(pattern: #"\s+in\s+`[^`]+`\s*$"#)

    public static func boxTargetText(_ instructions: String) -> String {
        let trimmed = instructions.trimmingCharacters(in: .whitespacesAndNewlines)
        let r1 = NSRange(location: 0, length: (trimmed as NSString).length)
        let s1 = trailingInBacktickRegex.stringByReplacingMatches(in: trimmed, range: r1, withTemplate: "")
        let r2 = NSRange(location: 0, length: (s1 as NSString).length)
        let s2 = backtickRegex.stringByReplacingMatches(in: s1, range: r2, withTemplate: "$1")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return s2.isEmpty ? "the target" : s2
    }

    public static func boxPresentQuestion(for instructions: String) -> String {
        "Is \(boxTargetText(instructions)) visible in the image?"
    }

    public struct StepRecord: Sendable {
        public let tokenId: Int
        public let tokenText: String
        public let logprob: Double
        public let digitAlternatives: [(String, Double)]
    }

    private let readoutTokenIds: [Int]
    private let rowTexts: [String]
    private let stopRows: Set<Int>
    private let digitRows: [(Int, String)]
    private let candidateRows: [Int]

    private static let fullRegex = try! NSRegularExpression(
        pattern: #"^\{\s*"bbox_2d"\s*:\s*\[\s*(?:0|[1-9][0-9]{0,2}|1000)\s*,\s*(?:0|[1-9][0-9]{0,2}|1000)\s*,\s*(?:0|[1-9][0-9]{0,2}|1000)\s*,\s*(?:0|[1-9][0-9]{0,2}|1000)\s*\]\s*\}$"#
    )
    private static let jsonSearchRegex = try! NSRegularExpression(
        pattern: #"\{[^{}]*"bbox_2d"[^{}]*\[[^\]]*\][^{}]*\}"#
    )
    private static let digitsRegex = try! NSRegularExpression(pattern: #"\d+"#)

    public init(readoutTokenIds: [Int], tokenizer: Qwen35Tokenizer) {
        self.readoutTokenIds = readoutTokenIds
        var texts = [String]()
        texts.reserveCapacity(readoutTokenIds.count)
        var stops = Set<Int>()
        var digits = [(Int, String)]()
        var cands = [Int]()
        let legalChars = Set(#"{"bbox_2d": [],0123456789}"#)

        for (r, tid) in readoutTokenIds.enumerated() {
            let txt = tokenizer.decode([tid])
            texts.append(txt)
            if tid == PromptContract.imEndTokenId || tid == PromptContract.eosTokenId {
                stops.insert(r)
            } else {
                if txt.count == 1, let ch = txt.first, ch >= "0" && ch <= "9" {
                    digits.append((r, txt))
                }
                if !txt.isEmpty && txt.allSatisfy({ legalChars.contains($0) }) {
                    cands.append(r)
                }
            }
        }
        self.rowTexts = texts
        self.stopRows = stops
        self.digitRows = digits
        self.candidateRows = cands
    }

    public static func buildGroundingChatText(instructions: String, numImages: Int = 1) -> String {
        let userText = """
        \(instructions)

        Find it in the image and return exactly one bounding box. Reply with JSON only, no explanation.
        Format: {"bbox_2d": [x1, y1, x2, y2]} where the coordinates are integers from 0 to 1000, relative to the image width and height.
        """
        return PromptContract.buildChatText(system: boxSystem, userText: userText, numImages: numImages, quote: true)
    }

    public static func isCompleteBoxJSON(_ s: String) -> Bool {
        let ns = s as NSString
        return fullRegex.firstMatch(in: s, range: NSRange(location: 0, length: ns.length)) != nil
    }

    /// Exact prefix validator matching `box_grammar.py::_is_valid_box_prefix`.
    public static func isValidBoxPrefix(_ s: String) -> Bool {
        let chars = Array(s)
        var i = 0
        let n = chars.count
        func skipWS() {
            while i < n && chars[i] == " " { i += 1 }
        }
        func matchLiteral(_ lit: String) -> Bool {
            for ch in lit {
                if i == n { return true } // partial prefix valid
                if chars[i] != ch { return false }
                i += 1
            }
            return true
        }

        if !matchLiteral("{") { return false }
        if i == n { return true }
        skipWS()
        if i == n { return true }
        if !matchLiteral(#""bbox_2d""#) { return false }
        if i == n { return true }
        skipWS()
        if i == n { return true }
        if !matchLiteral(":") { return false }
        if i == n { return true }
        skipWS()
        if i == n { return true }
        if !matchLiteral("[") { return false }
        if i == n { return true }

        for numIdx in 0..<4 {
            skipWS()
            if i == n { return true }
            let start = i
            while i < n && chars[i] >= "0" && chars[i] <= "9" { i += 1 }
            let dLen = i - start
            if dLen == 0 { return false }
            let numStr = String(chars[start..<i])
            if dLen > 1 && chars[start] == "0" { return false }
            if dLen > 4 { return false }
            if let v = Int(numStr), v > 1000 { return false }
            if i == n { return true }
            skipWS()
            if i == n { return true }
            if numIdx < 3 {
                if chars[i] != "," { return false }
                i += 1
                if i == n { return true }
            }
        }

        skipWS()
        if i == n { return true }
        if chars[i] != "]" { return false }
        i += 1
        if i == n { return true }
        skipWS()
        if i == n { return true }
        if chars[i] != "}" { return false }
        i += 1
        return i == n
    }

    public func step(generatedText: String, readoutLogits: [Float]) -> (record: StepRecord?, nextText: String, done: Bool) {
        let allowed: [Int]
        if Self.isCompleteBoxJSON(generatedText) {
            allowed = Array(stopRows)
        } else {
            allowed = candidateRows.filter { Self.isValidBoxPrefix(generatedText + rowTexts[$0]) }
        }
        guard !allowed.isEmpty else { return (nil, generatedText, true) }

        var bestRow = allowed[0]
        var bestLogit = Double(readoutLogits[bestRow])
        var maxLogit = bestLogit
        for r in allowed.dropFirst() {
            let v = Double(readoutLogits[r])
            if v > bestLogit {
                bestLogit = v
                bestRow = r
            }
            if v > maxLogit { maxLogit = v }
        }
        if stopRows.contains(bestRow) {
            return (nil, generatedText, true)
        }

        let zAll = allowed.reduce(0.0) { $0 + exp(Double(readoutLogits[$1]) - maxLogit) }
        let logZ = maxLogit + log(zAll)
        let chosenLP = bestLogit - logZ
        let digitAlts = digitRows.map { (row, txt) in (txt, Double(readoutLogits[row]) - logZ) }
        let tokText = rowTexts[bestRow]
        let rec = StepRecord(
            tokenId: readoutTokenIds[bestRow],
            tokenText: tokText,
            logprob: chosenLP,
            digitAlternatives: digitAlts
        )
        return (rec, generatedText + tokText, false)
    }

    public static func plattCalibrate(_ raw: Double, a: Double = calA, b: Double = calB) -> Double {
        let eps = 1e-6
        let p = min(max(raw, eps), 1.0 - eps)
        let logit = log(p / (1.0 - p))
        let z = a * logit + b
        let val = z >= 0 ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)))
        return (val * 1_000_000.0).rounded() / 1_000_000.0
    }

    public static func parse(steps: [StepRecord], present: Double = 1.0, calA: Double = calA, calB: Double = calB) -> BoxResult {
        func round6(_ x: Double) -> Double { (x * 1_000_000.0).rounded() / 1_000_000.0 }
        let text = steps.map(\.tokenText).joined()
        let fallback = BoxResult(
            found: false,
            box: .init(left: 0, top: 0, right: 1, bottom: 1),
            confidence: 0,
            rawConfidence: 0,
            present: round6(present),
            rawText: text
        )
        let ns = text as NSString
        guard let m = jsonSearchRegex.firstMatch(in: text, range: NSRange(location: 0, length: ns.length)) else {
            return fallback
        }
        let matchedStr = ns.substring(with: m.range)
        guard let data = matchedStr.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawVals = obj["bbox_2d"] as? [Any],
              rawVals.count == 4
        else { return fallback }

        let vals: [Double] = rawVals.compactMap { v in
            if let d = v as? Double { return d }
            if let i = v as? Int { return Double(i) }
            return nil
        }
        guard vals.count == 4 else { return fallback }
        let scale = (vals.max() ?? 0.0) > 1.0 ? 1000.0 : 1.0
        let x1 = min(1.0, max(0.0, vals[0] / scale))
        let y1 = min(1.0, max(0.0, vals[1] / scale))
        let x2 = min(1.0, max(0.0, vals[2] / scale))
        let y2 = min(1.0, max(0.0, vals[3] / scale))
        let left = min(x1, x2), right = max(x1, x2)
        let top = min(y1, y2), bottom = max(y1, y2)
        guard right > left && bottom > top else { return fallback }

        // Leading-digit probability extraction matching `box_grammar.py`
        let keyRange = (matchedStr as NSString).range(of: "bbox_2d")
        let afterKeyStart = m.range.location + keyRange.location + keyRange.length
        let tailStr = ns.substring(from: afterKeyStart)
        let tailMatches = digitsRegex.matches(in: tailStr, range: NSRange(location: 0, length: (tailStr as NSString).length))
        let spans = tailMatches.prefix(4).map { (afterKeyStart + $0.range.location, afterKeyStart + $0.range.location + $0.range.length) }

        var offsets = [(Int, Int)]()
        var pos = 0
        for s in steps {
            let len = (s.tokenText as NSString).length
            offsets.append((pos, pos + len))
            pos += len
        }

        var rawConf = 1.0
        for (sa, sb) in spans {
            var leadProb = 1.0
            for ((ta, tb), s) in zip(offsets, steps) {
                if tb <= sa || ta >= sb { continue }
                let lo = max(ta, sa), hi = min(tb, sb)
                let pieceLen = hi - lo
                if (s.tokenText as NSString).length == pieceLen && s.tokenText.allSatisfy({ $0 >= "0" && $0 <= "9" }) {
                    var cands = [s.tokenText: exp(s.logprob)]
                    for (alt, alp) in s.digitAlternatives {
                        if (alt as NSString).length == pieceLen && alt.allSatisfy({ $0 >= "0" && $0 <= "9" }) && cands[alt] == nil {
                            cands[alt] = exp(alp)
                        }
                    }
                    let z = cands.values.reduce(0, +)
                    leadProb = z > 0 ? (cands[s.tokenText]! / z) : 1.0
                }
                break
            }
            rawConf *= leadProb
        }

        return BoxResult(
            found: true,
            box: .init(left: round6(left), top: round6(top), right: round6(right), bottom: round6(bottom)),
            confidence: plattCalibrate(rawConf, a: calA, b: calB),
            rawConfidence: round6(rawConf),
            present: round6(present),
            rawText: text
        )
    }
}
