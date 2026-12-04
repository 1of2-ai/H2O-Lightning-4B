import Accelerate
import CryptoKit
import Foundation

/// Byte-exact Swift implementation of H2O-Lightning-4B v2.0.3's `Y_FR` residual calibrator
/// (parses H2O's uncompressed `calhead_4b_yfr.npz` directly with MD5 verification),
/// plus `noul_floor = 0.801`, `idk.cutoff = 0.80`, and temperature buckets.
public final class YFRCalibrator: Sendable {
    public static let resLayers = [10, 16, 21, 26]
    public static let resDim = 2560
    public static let resTotal = 4 * 2560
    public static let featureIndex = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
    public static let probFloor = 1e-12
    public static let idkLabels: Set<String> = [
        "i don't know", "i do not know", "don't know", "do not know",
        "dont know", "idk", "not sure", "i'm not sure", "i am not sure",
        "unsure", "no idea"
    ]

    public enum CalHeadError: Error, LocalizedError {
        case invalidManifest(String)
        case checksumMismatch(expected: String, got: String)
        case invalidNPZ(String)

        public var errorDescription: String? {
            switch self {
            case .invalidManifest(let s): return "Y_FR manifest error: \(s)"
            case .checksumMismatch(let e, let g): return "Y_FR MD5 mismatch: expected \(e), got \(g)"
            case .invalidNPZ(let s): return "Y_FR NPZ parse error: \(s)"
            }
        }
    }

    public struct LinearLayer: Sendable {
        public let outDim: Int
        public let inDim: Int
        public let weight: [Double] // row-major [outDim * inDim]
        public let bias: [Double]   // [outDim]
    }

    public let d: Int
    public let ep: Int
    public let zlo: Double
    public let zhi: Double
    public let pcaMu: [Float]      // [10240]
    public let pcaSd: [Float]      // [10240]
    public let pcaMean: [Double]   // [10240]
    public let pcaComp: [Double]   // [d * 10240]
    public let scaleMu: [Double]   // [12 + d]
    public let scaleSd: [Double]   // [12 + d]
    public let baseMu: [Double]    // [12 + d]
    public let baseSd: [Double]    // [12 + d]
    public let baseTh: [Double]    // [1 + 12 + d]
    public let nets: [[LinearLayer]]

    public init(modelDir: URL) throws {
        let manifestURL = modelDir.appendingPathComponent("calhead_4b_yfr.json")
        let manifestData = try Data(contentsOf: manifestURL)
        guard let manifest = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any],
              (manifest["kind"] as? String) == "Y_FR",
              let weightsRel = manifest["weights"] as? String,
              let expectedMD5 = manifest["weights_md5"] as? String
        else {
            throw CalHeadError.invalidManifest("Unexpected calhead_4b_yfr.json format")
        }

        let baseDir = modelDir.standardizedFileURL.resolvingSymlinksInPath()
        let basePrefix = baseDir.path.hasSuffix("/") ? baseDir.path : baseDir.path + "/"
        let npzURL = modelDir.appendingPathComponent(weightsRel).standardizedFileURL.resolvingSymlinksInPath()
        guard npzURL.path.hasPrefix(basePrefix) else {
            throw CalHeadError.invalidManifest("Y_FR weights path '\(weightsRel)' escapes model directory")
        }
        let npzData = try Data(contentsOf: npzURL)
        let digest = Insecure.MD5.hash(data: npzData).map { String(format: "%02x", $0) }.joined()
        if digest != expectedMD5 {
            throw CalHeadError.checksumMismatch(expected: expectedMD5, got: digest)
        }

        let arrays = try Self.parseUncompressedNPZ(npzData)
        func reqInt64(_ k: String) throws -> Int {
            guard let a = arrays[k], a.dtype == "<i8", a.rawBytes.count >= 8 else {
                throw CalHeadError.invalidNPZ("Missing int64 scalar \(k)")
            }
            return Int(a.rawBytes.withUnsafeBytes { $0.loadUnaligned(as: Int64.self) })
        }
        func reqFloat64Scalar(_ k: String) throws -> Double {
            guard let a = arrays[k], a.dtype == "<f8", a.rawBytes.count >= 8 else {
                throw CalHeadError.invalidNPZ("Missing float64 scalar \(k)")
            }
            return a.rawBytes.withUnsafeBytes { $0.loadUnaligned(as: Double.self) }
        }
        func reqFloat32(_ k: String) throws -> [Float] {
            guard let a = arrays[k], a.dtype == "<f4" else {
                throw CalHeadError.invalidNPZ("Missing float32 array \(k)")
            }
            let n = a.rawBytes.count / 4
            return a.rawBytes.withUnsafeBytes { raw in
                let ptr = raw.bindMemory(to: Float.self)
                return Array(ptr.prefix(n))
            }
        }
        func reqFloat64(_ k: String) throws -> [Double] {
            guard let a = arrays[k], a.dtype == "<f8" else {
                throw CalHeadError.invalidNPZ("Missing float64 array \(k)")
            }
            let n = a.rawBytes.count / 8
            return a.rawBytes.withUnsafeBytes { raw in
                let ptr = raw.bindMemory(to: Double.self)
                return Array(ptr.prefix(n))
            }
        }

        let dVal = try reqInt64("d")
        self.d = dVal
        self.ep = try reqInt64("ep")
        self.zlo = try reqFloat64Scalar("zlo")
        self.zhi = try reqFloat64Scalar("zhi")
        self.pcaMu = try reqFloat32("pca_mu")
        self.pcaSd = try reqFloat32("pca_sd")
        self.pcaMean = try reqFloat64("pca_mean")
        let fullComp = try reqFloat64("pca_comp")
        self.pcaComp = Array(fullComp.prefix(dVal * Self.resTotal))
        self.scaleMu = try reqFloat64("scale_mu")
        self.scaleSd = try reqFloat64("scale_sd")
        self.baseMu = try reqFloat64("base_mu")
        self.baseSd = try reqFloat64("base_sd")
        self.baseTh = try reqFloat64("base_th")

        let nLayers = try reqInt64("n_layers")
        let nNets = try reqInt64("n_nets")
        var builtNets = [[LinearLayer]]()
        for n in 0..<nNets {
            var layers = [LinearLayer]()
            for k in 0..<nLayers {
                guard let wArr = arrays["net\(n)_W\(k)"], wArr.shape.count == 2 else {
                    throw CalHeadError.invalidNPZ("Missing or malformed 2D array net\(n)_W\(k)")
                }
                let w = try reqFloat64("net\(n)_W\(k)")
                let b = try reqFloat64("net\(n)_b\(k)")
                layers.append(LinearLayer(outDim: wArr.shape[0], inDim: wArr.shape[1], weight: w, bias: b))
            }
            builtNets.append(layers)
        }
        self.nets = builtNets
    }

    private struct NPYArray {
        let dtype: String
        let shape: [Int]
        let rawBytes: Data
    }

    /// Minimal ZIP-stored (method=0) + NumPy `.npy` v1/v2 parser reading the ZIP Central Directory
    /// (handles data descriptors / ZIP64 written by NumPy `np.savez` cleanly).
    private static func parseUncompressedNPZ(_ data: Data) throws -> [String: NPYArray] {
        let count = data.count
        // Locate End of Central Directory (0x06054b50) scanning backwards from end
        var eocd = -1
        let minPos = max(0, count - 65_557)
        if count >= 22 {
            for pos in stride(from: count - 22, through: minPos, by: -1) {
                let sig = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: pos, as: UInt32.self) }
                if sig == 0x06054b50 {
                    eocd = pos
                    break
                }
            }
        }
        guard eocd >= 0 else { throw CalHeadError.invalidNPZ("ZIP EOCD not found") }
        let cdCount = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: eocd + 10, as: UInt16.self) })
        let cdOffset = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: eocd + 16, as: UInt32.self) })

        var result = [String: NPYArray]()
        var off = cdOffset
        for _ in 0..<cdCount {
            guard off + 46 <= count else { break }
            let sig = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off, as: UInt32.self) }
            guard sig == 0x02014b50 else { throw CalHeadError.invalidNPZ("Bad CD signature") }
            let method = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off + 10, as: UInt16.self) }
            let compSize = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off + 20, as: UInt32.self) })
            let nameLen = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off + 28, as: UInt16.self) })
            let extraLen = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off + 30, as: UInt16.self) })
            let commentLen = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off + 32, as: UInt16.self) })
            let localOff = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: off + 42, as: UInt32.self) })
            let fileName = String(decoding: data[(off + 46)..<(off + 46 + nameLen)], as: UTF8.self)
            off += 46 + nameLen + extraLen + commentLen

            guard method == 0 else {
                throw CalHeadError.invalidNPZ("Compressed entry \(fileName) (method=\(method)) not supported")
            }
            let lNameLen = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: localOff + 26, as: UInt16.self) })
            let lExtraLen = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: localOff + 28, as: UInt16.self) })
            let payloadStart = localOff + 30 + lNameLen + lExtraLen
            let payloadEnd = payloadStart + compSize
            guard payloadEnd <= count else {
                throw CalHeadError.invalidNPZ("Truncated payload for \(fileName)")
            }
            if fileName.hasSuffix(".npy") {
                let key = String(fileName.dropLast(4))
                result[key] = try parseNPY(data.subdata(in: payloadStart..<payloadEnd))
            }
        }
        return result
    }

    private static func parseNPY(_ npy: Data) throws -> NPYArray {
        guard npy.count >= 10,
              npy[0] == 0x93, npy[1] == 0x4E, npy[2] == 0x55, npy[3] == 0x4D, npy[4] == 0x50, npy[5] == 0x59
        else {
            throw CalHeadError.invalidNPZ("Bad NPY magic")
        }
        let major = npy[6]
        let headerLen: Int
        let headerStart: Int
        if major == 1 {
            headerLen = Int(npy.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt16.self) })
            headerStart = 10
        } else {
            headerLen = Int(npy.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) })
            headerStart = 12
        }
        let headerEnd = headerStart + headerLen
        let header = String(decoding: npy[headerStart..<headerEnd], as: UTF8.self)

        // Parse `'descr': '<f8'` and `'shape': (32, 44)`
        let descrRx = try NSRegularExpression(pattern: #"'descr'\s*:\s*'([^']+)'"#)
        let shapeRx = try NSRegularExpression(pattern: #"'shape'\s*:\s*\(([^)]*)\)"#)
        let ns = header as NSString
        guard let dm = descrRx.firstMatch(in: header, range: NSRange(location: 0, length: ns.length)),
              let sm = shapeRx.firstMatch(in: header, range: NSRange(location: 0, length: ns.length))
        else {
            throw CalHeadError.invalidNPZ("Cannot parse NPY header: \(header)")
        }
        let dtype = ns.substring(with: dm.range(at: 1))
        let shapeStr = ns.substring(with: sm.range(at: 1))
        let shape = shapeStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        return NPYArray(dtype: dtype, shape: shape, rawBytes: npy.subdata(in: headerEnd..<npy.count))
    }

    /// Evaluate exact `z(x16, residual_4x2560_fp16)` matching `calhead.py::YFRCalibrator.z`.
    public func z(x16: [Double], residual4x2560FP16: [Float16]) -> Double {
        precondition(residual4x2560FP16.count == Self.resTotal)
        precondition(x16.count == 16)

        // Step 1: zs = (float32(r) - pca_mu) / pca_sd, then (double(zs) - pca_mean)
        var centered = [Double](repeating: 0, count: Self.resTotal)
        for i in 0..<Self.resTotal {
            let zs = (Float(residual4x2560FP16[i]) - pcaMu[i]) / pcaSd[i]
            centered[i] = Double(zs) - pcaMean[i]
        }

        // Step 2: pc = centered @ pca_comp.T  (shape [d]) using Accelerate vDSP_dotprD
        var pc = [Double](repeating: 0, count: d)
        centered.withUnsafeBufferPointer { cPtr in
            pcaComp.withUnsafeBufferPointer { pPtr in
                for row in 0..<d {
                    var dot: Double = 0
                    vDSP_dotprD(cPtr.baseAddress!, 1, pPtr.baseAddress! + row * Self.resTotal, 1, &dot, vDSP_Length(Self.resTotal))
                    pc[row] = dot
                }
            }
        }

        // Step 3: x = [f(12), pc(d)] (length 12 + d = 44)
        let dim = Self.featureIndex.count + d
        var x = [Double](repeating: 0, count: dim)
        for (i, fi) in Self.featureIndex.enumerated() {
            x[i] = x16[fi]
        }
        for i in 0..<d {
            x[Self.featureIndex.count + i] = pc[i]
        }

        // Step 4: linear base prediction zb = clip([1, (x - bmu)/bsd] @ bth, zlo, zhi)
        var zbRaw = baseTh[0]
        for i in 0..<dim {
            zbRaw += ((x[i] - baseMu[i]) / baseSd[i]) * baseTh[i + 1]
        }
        let zb = min(max(zbRaw, zlo), zhi)
        if ep <= 0 {
            return zb
        }

        // Step 5: 3-net tanh MLP residual ensemble
        var xs = [Double](repeating: 0, count: dim)
        for i in 0..<dim {
            xs[i] = (x[i] - scaleMu[i]) / scaleSd[i]
        }
        var sumOut = 0.0
        for layers in nets {
            var h = xs
            for (k, layer) in layers.enumerated() {
                var nextH = [Double](repeating: 0, count: layer.outDim)
                let isHidden = k < layers.count - 1
                for o in 0..<layer.outDim {
                    var acc = layer.bias[o]
                    let rowBase = o * layer.inDim
                    for j in 0..<layer.inDim {
                        acc += h[j] * layer.weight[rowBase + j]
                    }
                    nextH[o] = isHidden ? tanh(acc) : acc
                }
                h = nextH
            }
            sumOut += h[0]
        }
        let meanOut = sumOut / Double(nets.count)
        return min(max(zb + meanOut, zlo), zhi)
    }

    public func apply(
        p1: [Double],
        x16: [Double],
        residual4x2560FP16: [Float16]
    ) -> (probs: [Double], beta: Double) {
        let beta = exp(z(x16: x16, residual4x2560FP16: residual4x2560FP16))
        let q = p1.map { pow(max($0, 1e-300), beta) }
        let s = q.reduce(0, +)
        return (q.map { $0 / s }, beta)
    }

    // MARK: - Option Logprobs, Softmax, Features, noul_floor, IDK

    public static func logitsToOptionLogprobs(
        readoutLogits: [Float],
        labelTokenIdGroups: [[Int]],
        idToRow: [Int: Int]
    ) -> [Double] {
        var rawGroups = [[Double]]()
        var maxVal = -Double.infinity
        for grp in labelTokenIdGroups {
            var gvals = [Double]()
            for tid in grp {
                guard let row = idToRow[tid], row >= 0, row < readoutLogits.count else {
                    preconditionFailure("Token ID \(tid) missing from readoutLogits map (count=\(readoutLogits.count))")
                }
                let v = Double(readoutLogits[row])
                gvals.append(v)
                if v > maxVal { maxVal = v }
            }
            rawGroups.append(gvals)
        }
        var exps = [[Double]]()
        var total = 0.0
        for g in rawGroups {
            let eg = g.map { exp($0 - maxVal) }
            total += eg.reduce(0, +)
            exps.append(eg)
        }
        var probs = exps.map { max($0.reduce(0, +) / total, probFloor) }
        let s = probs.reduce(0, +)
        probs = probs.map { $0 / s }
        return probs.map { log(max($0, 1e-300)) }
    }

    public static func probabilities(logprobs: [Double], temperature: Double) -> [Double] {
        let t = max(temperature, 1e-3)
        let v = logprobs.map { $0 / t }
        let m = v.max() ?? 0.0
        let e = v.map { exp($0 - m) }
        let s = e.reduce(0, +)
        return e.map { $0 / s }
    }

    public static func toT1(_ p: [Double], temperature t: Double) -> [Double] {
        let safeT = max(t, 1e-3)
        let q = p.map { pow(max($0, 1e-300), safeT) }
        let s = q.reduce(0, +)
        return q.map { $0 / s }
    }

    public static func confidenceScore(_ p: [Double]) -> Double {
        let n = p.count
        if n < 2 { return 1.0 }
        let mx = p.max() ?? 0.0
        return (mx - 1.0 / Double(n)) / (1.0 - 1.0 / Double(n))
    }

    public static func commitNoul(_ pYes: Double, floor: Double) -> Double {
        if floor <= 0 { return pYes }
        if max(pYes, 1.0 - pYes) >= floor { return pYes }
        return pYes >= 0.5 ? floor : (1.0 - floor)
    }

    public static func buildFeatures(
        p1: [Double],
        isYesNo: Bool,
        isImage: Bool,
        inputTokens: Int
    ) -> [Double] {
        let k = p1.count
        let srt = p1.sorted(by: >)
        let ent = -p1.reduce(0.0) { $0 + $1 * log(max($1, 1e-300)) }
        let top1 = srt[0]
        let top2 = k > 1 ? srt[1] : 0.0
        return [
            log(max(top1, 1e-300)),
            top1 - top2,
            ent,
            k > 1 ? ent / log(Double(k)) : 0.0,
            log(Double(k)),
            isYesNo ? 1.0 : 0.0,
            isImage ? 1.0 : 0.0,
            inputTokens >= 0 ? log1p(Double(inputTokens)) : -1.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0
        ]
    }

    public static func idkOption(names: [String], descriptions: [String]) -> String? {
        let trimSet = CharacterSet(charactersIn: " .!?\"'()[]")
        func norm(_ s: String) -> String {
            let replaced = s.replacingOccurrences(of: "’", with: "'").lowercased()
            let collapsed = replaced.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
            return collapsed.trimmingCharacters(in: trimSet)
        }
        var hits = [String]()
        for (n, d) in zip(names, descriptions) {
            if idkLabels.contains(norm(d)) || idkLabels.contains(norm(n)) {
                hits.append(n)
            }
        }
        return hits.count == 1 ? hits[0] : nil
    }
}
