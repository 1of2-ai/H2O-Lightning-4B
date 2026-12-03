import Foundation

/// Pure-Swift Qwen3.5 Byte-Level BPE tokenizer reading H2O-Lightning-4B's bundled
/// `tokenizer/tokenizer.json` verbatim (NFC normalizer + ICU regex pre-tokenizer + ByteLevel + BPE).
public final class Qwen35Tokenizer: @unchecked Sendable {
    public enum TokenizerError: Error, LocalizedError {
        case invalidJSON(String)
        public var errorDescription: String? {
            switch self {
            case .invalidJSON(let msg): return "Invalid tokenizer.json: \(msg)"
            }
        }
    }

    public let vocab: [String: Int]
    public let idToToken: [Int: String]
    private let mergeRanks: [String: Int]
    private let addedTokens: [String: Int]
    private let addedPattern: NSRegularExpression?
    private let splitRegex: NSRegularExpression
    private let byteToUnicode: [String]
    private let unicodeToByte: [Character: UInt8]
    private var bpeCache: [String: [String]] = [:]
    private let cacheLock = NSLock()

    public init(tokenizerJSONURL: URL) throws {
        let data = try Data(contentsOf: tokenizerJSONURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [String: Any],
              let rawMerges = model["merges"] as? [Any]
        else {
            throw TokenizerError.invalidJSON("Missing model.vocab or model.merges")
        }

        var vMap = [String: Int](minimumCapacity: rawVocab.count + 32)
        var invMap = [Int: String](minimumCapacity: rawVocab.count + 32)
        for (k, v) in rawVocab {
            if let id = v as? Int {
                vMap[k] = id
                invMap[id] = k
            }
        }

        var aMap = [String: Int]()
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let content = item["content"] as? String, let id = item["id"] as? Int {
                    aMap[content] = id
                    vMap[content] = id
                    invMap[id] = content
                }
            }
        }

        var mMap = [String: Int](minimumCapacity: rawMerges.count)
        for (rank, entry) in rawMerges.enumerated() {
            if let s = entry as? String {
                mMap[s] = rank
            } else if let pair = entry as? [String], pair.count == 2 {
                mMap["\(pair[0]) \(pair[1])"] = rank
            }
        }

        // Extract pre-tokenizer regex from tokenizer.json (or fall back to Qwen3.5 default)
        var pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        if let pt = root["pre_tokenizer"] as? [String: Any],
           let subs = pt["pretokenizers"] as? [[String: Any]] {
            for sub in subs {
                if (sub["type"] as? String) == "Split",
                   let patObj = sub["pattern"] as? [String: Any],
                   let rx = patObj["Regex"] as? String {
                    pattern = rx
                    break
                }
            }
        }

        self.vocab = vMap
        self.idToToken = invMap
        self.mergeRanks = mMap
        self.addedTokens = aMap
        self.splitRegex = try NSRegularExpression(pattern: pattern, options: [])

        if !aMap.isEmpty {
            let escaped = aMap.keys.sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
            self.addedPattern = try NSRegularExpression(pattern: escaped.joined(separator: "|"), options: [])
        } else {
            self.addedPattern = nil
        }

        // Standard GPT-2 ByteLevel byte -> unicode char table
        let (b2u, u2b) = Self.buildByteTables()
        self.byteToUnicode = b2u
        self.unicodeToByte = u2b
    }

    private static func buildByteTables() -> ([String], [Character: UInt8]) {
        var bs = [Int]()
        bs.append(contentsOf: 33...126)   // '!'...'~'
        bs.append(contentsOf: 161...172)  // '¡'...'¬'
        bs.append(contentsOf: 174...255)  // '®'...'ÿ'
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var b2u = [String](repeating: "", count: 256)
        var u2b = [Character: UInt8](minimumCapacity: 256)
        for i in 0..<256 {
            let scalar = UnicodeScalar(cs[i])!
            let s = String(scalar)
            b2u[bs[i]] = s
            u2b[Character(scalar)] = UInt8(bs[i])
        }
        return (b2u, u2b)
    }

    private func bpe(_ token: String) -> [String] {
        cacheLock.lock()
        if let cached = bpeCache[token] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()

        var word = token.map { String($0) }
        if word.count <= 1 {
            return word
        }

        while word.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(word.count - 1) {
                let key = "\(word[i]) \(word[i + 1])"
                if let rank = mergeRanks[key], rank < bestRank {
                    bestRank = rank
                    bestIdx = i
                }
            }
            if bestIdx == -1 {
                break
            }
            let first = word[bestIdx]
            let second = word[bestIdx + 1]
            let merged = first + second
            var nextWord = [String]()
            nextWord.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i < word.count - 1 && word[i] == first && word[i + 1] == second {
                    nextWord.append(merged)
                    i += 2
                } else {
                    nextWord.append(word[i])
                    i += 1
                }
            }
            word = nextWord
        }

        cacheLock.lock()
        if bpeCache.count < 65_536 {
            bpeCache[token] = word
        }
        cacheLock.unlock()
        return word
    }

    private func encodeNormalChunk(_ chunk: String, into out: inout [Int]) {
        guard !chunk.isEmpty else { return }
        let normalized = chunk.precomposedStringWithCanonicalMapping
        let ns = normalized as NSString
        let matches = splitRegex.matches(in: normalized, options: [], range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let piece = ns.substring(with: m.range)
            var encoded = ""
            encoded.reserveCapacity(piece.utf8.count * 2)
            for b in piece.utf8 {
                encoded.append(byteToUnicode[Int(b)])
            }
            for sub in bpe(encoded) {
                if let id = vocab[sub] {
                    out.append(id)
                }
            }
        }
    }

    /// Encode text with `add_special_tokens=false` (matching HF `Tokenizer.encode(text, add_special_tokens=False)`).
    public func encode(_ text: String) -> [Int] {
        var ids = [Int]()
        guard !text.isEmpty else { return ids }
        guard let addedRx = addedPattern else {
            encodeNormalChunk(text, into: &ids)
            return ids
        }
        let ns = text as NSString
        let matches = addedRx.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let normal = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                encodeNormalChunk(normal, into: &ids)
            }
            let special = ns.substring(with: m.range)
            if let sid = addedTokens[special] {
                ids.append(sid)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            let tail = ns.substring(from: cursor)
            encodeNormalChunk(tail, into: &ids)
        }
        return ids
    }

    /// Decode token IDs back to UTF-8 text (preserving special tokens verbatim, matching skip_special_tokens=False).
    public func decode(_ ids: [Int]) -> String {
        var bytes = [UInt8]()
        var result = ""
        func flushBytes() {
            if !bytes.isEmpty {
                result.append(String(decoding: bytes, as: UTF8.self))
                bytes.removeAll(keepingCapacity: true)
            }
        }
        for id in ids {
            guard let tok = idToToken[id] else { continue }
            if addedTokens[tok] != nil {
                flushBytes()
                result.append(tok)
            } else {
                for ch in tok {
                    if let b = unicodeToByte[ch] {
                        bytes.append(b)
                    }
                }
            }
        }
        flushBytes()
        return result
    }
}
