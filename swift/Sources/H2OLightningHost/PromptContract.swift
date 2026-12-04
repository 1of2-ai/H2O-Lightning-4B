import CryptoKit
import Foundation

/// Exact H2O-Lightning-4B v2.0.3 Cygnet prompt contract, 33 control-token escaping,
/// serve_config.json schema, wide_labels (up to 255 options), and multimodal slot expansion.
public enum PromptContract {
    public static let visionStartTokenId = 248053
    public static let visionEndTokenId = 248054
    public static let imagePadTokenId = 248056
    public static let eosTokenId = 248044
    public static let imEndTokenId = 248046

    public static let visionSlot = "<|vision_start|><|image_pad|><|vision_end|>"
    public static let rereadBridge = "\n\nRead the same input again before answering:\n"
    public static let noulDefaults = ("the statement holds", "it does not")
    public static let noulPositiveNames: Set<String> = [
        "true", "yes", "valid", "accept", "correct", "supported", "entailed", "positive", "pass"
    ]

    public static let controlSpellings: [String] = [
        "</think>", "</tool_call>", "</tool_response>",
        "<think>", "<tool_call>", "<tool_response>",
        "<tts_pad>", "<tts_text_bos>", "<tts_text_bos_single>", "<tts_text_eod>",
        "<|audio_end|>", "<|audio_pad|>", "<|audio_start|>",
        "<|box_end|>", "<|box_start|>", "<|endoftext|>", "<|file_sep|>",
        "<|fim_middle|>", "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>",
        "<|im_end|>", "<|im_start|>", "<|image_pad|>",
        "<|object_ref_end|>", "<|object_ref_start|>",
        "<|quad_end|>", "<|quad_start|>", "<|repo_name|>",
        "<|video_pad|>", "<|vision_end|>", "<|vision_pad|>", "<|vision_start|>"
    ]

    private static let controlRegex: NSRegularExpression = {
        let pat = controlSpellings
            .sorted { $0.count > $1.count }
            .map { NSRegularExpression.escapedPattern(for: $0) }
            .joined(separator: "|")
        return try! NSRegularExpression(pattern: pat, options: [])
    }()

    /// Escape H2O's 33 reserved control spellings in untrusted user text.
    public static func quoteControls(_ text: String) -> String {
        let ns = text as NSString
        let matches = controlRegex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        if matches.isEmpty { return text }
        var out = ""
        out.reserveCapacity(text.count + matches.count * 12)
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                out.append(ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor)))
            }
            let hit = ns.substring(with: m.range)
                .replacingOccurrences(of: "<", with: #"\u003c"#)
                .replacingOccurrences(of: ">", with: #"\u003e"#)
            out.append(hit)
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            out.append(ns.substring(from: cursor))
        }
        return out
    }

    public static func rstrip(_ s: String) -> String {
        var end = s.endIndex
        while end > s.startIndex {
            let prev = s.index(before: end)
            if s[prev].isWhitespace || s[prev].isNewline {
                end = prev
            } else {
                break
            }
        }
        return String(s[..<end])
    }

    /// Build Cygnet user turn matching `host.py::build_user_turn`.
    public static func buildUserTurn(
        stateText: String,
        instructions: String,
        optionDescriptions: [String],
        wideLabels: [String],
        trim: Bool = true,
        ask: String = "Answer with exactly one letter:"
    ) -> String {
        var lines = [rstrip(stateText), "", rstrip(instructions), ""]
        if !trim {
            lines.append("Options:")
        }
        for (i, d) in optionDescriptions.enumerated() {
            lines.append("\(wideLabels[i]). \(d)")
        }
        if !ask.isEmpty {
            lines.append("")
            lines.append(ask)
        }
        return lines.joined(separator: "\n")
    }

    /// Build Qwen3.5 chat text matching `host.py::build_chat_text`.
    public static func buildChatText(
        system: String?,
        userText: String,
        numImages: Int = 0,
        rereadTwice: Bool = false,
        quote: Bool = true
    ) -> String {
        var body = userText.trimmingCharacters(in: .whitespacesAndNewlines)
        if quote {
            body = quoteControls(body)
        }
        if rereadTwice {
            body = body + rereadBridge + body
        }
        let slots = String(repeating: visionSlot, count: numImages)
        let userContent = (slots + body).trimmingCharacters(in: .whitespacesAndNewlines)
        var out = ""
        if let sys = system {
            out += "<|im_start|>system\n\(sys.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n"
        }
        out += "<|im_start|>user\n\(userContent)<|im_end|>\n"
        out += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return out
    }

    /// Tokenize `chatText` and expand each `<|image_pad|>` to `t * (ph/2) * (pw/2)` copies.
    public static func encodeMultimodalPrompt(
        chatText: String,
        tokenizer: Qwen35Tokenizer,
        imageGridsTHW: [(Int, Int, Int)] = []
    ) -> (inputIds: [Int], mmTokenTypeIds: [Int]) {
        let rawIds = tokenizer.encode(chatText)
        var expanded = [Int]()
        var mmTypes = [Int]()
        expanded.reserveCapacity(rawIds.count + imageGridsTHW.count * 512)
        mmTypes.reserveCapacity(rawIds.count + imageGridsTHW.count * 512)

        var imgIdx = 0
        for tid in rawIds {
            if tid == imagePadTokenId {
                precondition(imgIdx < imageGridsTHW.count, "More <|image_pad|> slots than imageGridsTHW")
                let (t, ph, pw) = imageGridsTHW[imgIdx]
                imgIdx += 1
                let nTok = t * (ph / VisionBucket.spatialMergeSize) * (pw / VisionBucket.spatialMergeSize)
                for _ in 0..<nTok {
                    expanded.append(imagePadTokenId)
                    mmTypes.append(1)
                }
            } else {
                expanded.append(tid)
                mmTypes.append(0)
            }
        }
        precondition(imgIdx == imageGridsTHW.count, "Unused imageGridsTHW entries")
        return (expanded, mmTypes)
    }
}

/// Loaded `serve_config.json` + `backbone_metadata.json` / `.h2ometal` readout contract.
public struct H2OServeConfig: Sendable {
    public enum ServeConfigError: Error, LocalizedError {
        case invalidJSON(String)
        case invalidValue(String)

        public var errorDescription: String? {
            switch self {
            case .invalidJSON(let msg): return "Invalid serve_config.json: \(msg)"
            case .invalidValue(let msg): return "Invalid serve_config.json value: \(msg)"
            }
        }
    }

    public struct WideLabel: Sendable {
        public let label: String
        public let tokenIds: [Int]
    }

    public struct TempBucket: Sendable {
        public let lo: Int
        public let hi: Int
        public let value: Double
    }

    public let systemOverride: String?
    public let ask: String
    public let wideLabels: [WideLabel]
    public let noulFloor: Double
    public let idkCutoff: Double
    public let textTemps: [String: [TempBucket]]
    public let imageTemps: [TempBucket]
    public let readoutTokenIds: [Int]
    public let idToRow: [Int: Int]
    public let serveConfigSha256: String
    public let boxCalA: Double
    public let boxCalB: Double

    public init(serveConfigURL: URL, metadataURL: URL) throws {
        let metaData = try Data(contentsOf: metadataURL)
        guard let meta = try JSONSerialization.jsonObject(with: metaData) as? [String: Any],
              let rids = meta["readout_token_ids"] as? [Int]
        else {
            throw ServeConfigError.invalidJSON("metadata JSON missing integer array 'readout_token_ids'")
        }
        try self.init(serveConfigURL: serveConfigURL, readoutTokenIds: rids)
    }

    public init(serveConfigURL: URL, readoutTokenIds rids: [Int]) throws {
        let rawData = try Data(contentsOf: serveConfigURL)
        self.serveConfigSha256 = SHA256.hash(data: rawData).map { String(format: "%02x", $0) }.joined()
        guard let raw = try JSONSerialization.jsonObject(with: rawData) as? [String: Any] else {
            throw ServeConfigError.invalidJSON("root value must be a JSON object")
        }
        let prompt = raw["prompt"] as? [String: Any] ?? [:]
        self.systemOverride = prompt["system_override"] as? String
        self.ask = (prompt["ask"] as? String) ?? "Answer with exactly one letter:"

        guard let rawLabels = raw["wide_labels"] as? [[Any]], !rawLabels.isEmpty else {
            throw ServeConfigError.invalidValue("missing or empty 'wide_labels'")
        }
        var parsedLabels = [WideLabel]()
        parsedLabels.reserveCapacity(rawLabels.count)
        for pair in rawLabels {
            guard pair.count == 2,
                  let lbl = pair[0] as? String,
                  let ids = pair[1] as? [Int],
                  !ids.isEmpty
            else {
                throw ServeConfigError.invalidValue("malformed entry in 'wide_labels'")
            }
            parsedLabels.append(WideLabel(label: lbl, tokenIds: ids))
        }
        guard parsedLabels.count >= 2 else {
            throw ServeConfigError.invalidValue("wide_labels must have at least 2 entries, got \(parsedLabels.count)")
        }
        self.wideLabels = parsedLabels

        let parsedFloor = Self.asDouble(raw["noul_floor"]) ?? 0.801
        guard parsedFloor.isFinite && parsedFloor >= 0.0 && parsedFloor <= 1.0 else {
            throw ServeConfigError.invalidValue("noul_floor \(parsedFloor) must be finite in [0, 1]")
        }
        self.noulFloor = parsedFloor

        let parsedIdkCutoff: Double
        if let idk = raw["idk"] as? [String: Any], let c = Self.asDouble(idk["cutoff"]) {
            parsedIdkCutoff = c
        } else {
            parsedIdkCutoff = 0.80
        }
        guard parsedIdkCutoff.isFinite && parsedIdkCutoff >= 0.0 && parsedIdkCutoff <= 1.0 else {
            throw ServeConfigError.invalidValue("idk.cutoff \(parsedIdkCutoff) must be finite in [0, 1]")
        }
        self.idkCutoff = parsedIdkCutoff

        let tempObj = raw["temperature"] as? [String: Any] ?? [:]
        var tMap = [String: [TempBucket]]()
        for (qtype, spec) in tempObj {
            let buckets = try Self.parseTempBuckets(spec, field: "temperature.\(qtype)")
            tMap[qtype] = buckets
        }
        self.textTemps = tMap

        let imgObj = raw["image"] as? [String: Any] ?? [:]
        self.imageTemps = try Self.parseTempBuckets(imgObj["temperature"] ?? 1.0, field: "image.temperature")

        var parsedBoxA = BoxJSONGrammarFSM.calA
        var parsedBoxB = BoxJSONGrammarFSM.calB
        if let boxObj = raw["box"] as? [String: Any],
           let genCal = boxObj["generation_calibration"] as? [String: Any] {
            if let a = Self.asDouble(genCal["a"]) { parsedBoxA = a }
            if let b = Self.asDouble(genCal["b"]) { parsedBoxB = b }
        }
        guard parsedBoxA.isFinite && parsedBoxB.isFinite else {
            throw ServeConfigError.invalidValue("box.generation_calibration must be finite")
        }
        self.boxCalA = parsedBoxA
        self.boxCalB = parsedBoxB

        guard !rids.isEmpty else {
            throw ServeConfigError.invalidValue("readout_token_ids must be non-empty")
        }
        self.readoutTokenIds = rids
        var map = [Int: Int](minimumCapacity: rids.count)
        for (row, tid) in rids.enumerated() {
            map[tid] = row
        }
        for wl in parsedLabels {
            for tid in wl.tokenIds {
                guard map[tid] != nil else {
                    throw ServeConfigError.invalidValue("wide_label '\(wl.label)' token ID \(tid) missing from readout_token_ids")
                }
            }
        }
        self.idToRow = map
    }

    private static func asDouble(_ v: Any?) -> Double? {
        if let d = v as? Double { return d }
        if let i = v as? Int { return Double(i) }
        return nil
    }

    public func temperature(for qtype: String, nOptions: Int, isImage: Bool) -> Double {
        let buckets = isImage ? imageTemps : (textTemps[qtype] ?? [TempBucket(lo: 1, hi: 255, value: 1.0)])
        for b in buckets where b.lo <= nOptions && nOptions <= b.hi {
            return b.value
        }
        return buckets.first?.value ?? 1.0
    }

    private static func parseTempBuckets(_ spec: Any, field: String) throws -> [TempBucket] {
        if let num = asDouble(spec) {
            guard num.isFinite && num > 0 else {
                throw ServeConfigError.invalidValue("\(field) must be finite and > 0, got \(num)")
            }
            return [TempBucket(lo: 1, hi: 255, value: num)]
        }
        guard let dict = spec as? [String: Any] else {
            throw ServeConfigError.invalidValue("\(field) must be a number or bucket object")
        }
        var out = [TempBucket]()
        for (k, v) in dict {
            guard let val = asDouble(v), val.isFinite && val > 0 else {
                throw ServeConfigError.invalidValue("\(field)[\(k)] must be finite and > 0")
            }
            let trimmed = k.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix(">="), let lo = Int(trimmed.dropFirst(2).trimmingCharacters(in: .whitespaces)) {
                out.append(TempBucket(lo: lo, hi: 255, value: val))
            } else if trimmed.hasSuffix("+"), let lo = Int(trimmed.dropLast().trimmingCharacters(in: .whitespaces)) {
                out.append(TempBucket(lo: lo, hi: 255, value: val))
            } else if trimmed.contains("-") {
                let parts = trimmed.split(separator: "-").map { $0.trimmingCharacters(in: .whitespaces) }
                if parts.count == 2, let lo = Int(parts[0]), let hi = Int(parts[1]) {
                    out.append(TempBucket(lo: lo, hi: hi, value: val))
                }
            } else if let exact = Int(trimmed) {
                out.append(TempBucket(lo: exact, hi: exact, value: val))
            }
        }
        return out.sorted { $0.lo < $1.lo }
    }
}
