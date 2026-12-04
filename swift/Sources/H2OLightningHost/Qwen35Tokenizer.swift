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
    private var bpeCacheBytes: Int = 0
    private static let maxBpeCacheEntries = 65_536
    private static let maxBpeCacheBytes = 16 * 1024 * 1024
    private static let maxCacheableTokenBytes = 256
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
                guard id >= 0 else {
                    throw TokenizerError.invalidJSON("Negative token ID \(id) for vocab token '\(k)'")
                }
                vMap[k] = id
                invMap[id] = k
            }
        }

        var aMap = [String: Int]()
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let content = item["content"] as? String, let id = item["id"] as? Int {
                    guard id >= 0 else {
                        throw TokenizerError.invalidJSON("Negative added token ID \(id) for '\(content)'")
                    }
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

    private struct MergeEntry {
        let rank: Int
        let left: Int
        let leftVer: Int
        let rightVer: Int

        @inline(__always)
        static func < (lhs: MergeEntry, rhs: MergeEntry) -> Bool {
            lhs.rank != rhs.rank ? (lhs.rank < rhs.rank) : (lhs.left < rhs.left)
        }
    }

    private struct MinHeap {
        var data: [MergeEntry] = []

        mutating func reserveCapacity(_ n: Int) { data.reserveCapacity(n) }
        var isEmpty: Bool { data.isEmpty }

        mutating func push(_ entry: MergeEntry) {
            data.append(entry)
            var idx = data.count - 1
            while idx > 0 {
                let parent = (idx - 1) >> 1
                if data[idx] < data[parent] {
                    data.swapAt(idx, parent)
                    idx = parent
                } else {
                    break
                }
            }
        }

        mutating func pop() -> MergeEntry? {
            guard !data.isEmpty else { return nil }
            let top = data[0]
            let last = data.removeLast()
            if !data.isEmpty {
                data[0] = last
                var idx = 0
                let n = data.count
                while true {
                    let l = (idx << 1) + 1
                    let r = l + 1
                    var smallest = idx
                    if l < n && data[l] < data[smallest] { smallest = l }
                    if r < n && data[r] < data[smallest] { smallest = r }
                    if smallest == idx { break }
                    data.swapAt(idx, smallest)
                    idx = smallest
                }
            }
            return top
        }
    }

    private func bpe(_ token: String) -> [String] {
        let cacheable = token.utf8.count <= Self.maxCacheableTokenBytes
        if cacheable {
            cacheLock.lock()
            if let cached = bpeCache[token] {
                cacheLock.unlock()
                return cached
            }
            cacheLock.unlock()
        }

        var pieces = token.map { String($0) }
        let n = pieces.count
        if n <= 1 {
            return pieces
        }

        // O(L log L) doubly-linked-list + min-heap BPE merge (exact tie-break on smallest left index).
        var prev = Array(-1..<(n - 1))
        var next = Array(1...n)
        next[n - 1] = -1
        var alive = [Bool](repeating: true, count: n)
        var ver = [Int](repeating: 0, count: n)
        var heap = MinHeap()
        heap.reserveCapacity(n * 2)

        for i in 0..<(n - 1) {
            if let rank = mergeRanks["\(pieces[i]) \(pieces[i + 1])"] {
                heap.push(MergeEntry(rank: rank, left: i, leftVer: 0, rightVer: 0))
            }
        }

        while let top = heap.pop() {
            let l = top.left
            guard alive[l], ver[l] == top.leftVer else { continue }
            let r = next[l]
            guard r != -1, alive[r], ver[r] == top.rightVer else { continue }

            pieces[l] += pieces[r]
            ver[l] &+= 1
            alive[r] = false
            let nr = next[r]
            next[l] = nr
            if nr != -1 {
                prev[nr] = l
            }

            let pl = prev[l]
            if pl != -1, let rank = mergeRanks["\(pieces[pl]) \(pieces[l])"] {
                heap.push(MergeEntry(rank: rank, left: pl, leftVer: ver[pl], rightVer: ver[l]))
            }
            if nr != -1, let rank = mergeRanks["\(pieces[l]) \(pieces[nr])"] {
                heap.push(MergeEntry(rank: rank, left: l, leftVer: ver[l], rightVer: ver[nr]))
            }
        }

        var word = [String]()
        var cur = 0
        while cur != -1 {
            word.append(pieces[cur])
            cur = next[cur]
        }

        if cacheable {
            let estBytes = token.utf8.count + word.reduce(0) { $0 + $1.utf8.count + 16 } + 32
            cacheLock.lock()
            if bpeCache.count >= Self.maxBpeCacheEntries || (bpeCacheBytes + estBytes) > Self.maxBpeCacheBytes {
                bpeCache.removeAll(keepingCapacity: true)
                bpeCacheBytes = 0
            }
            bpeCache[token] = word
            bpeCacheBytes += estBytes
            cacheLock.unlock()
        }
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
