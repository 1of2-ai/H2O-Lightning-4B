import Foundation
import Testing
@testable import H2OLightningHost

struct HostParityTests {
    static let repoRoot: URL = {
        var cur = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0..<8 {
            if FileManager.default.fileExists(atPath: cur.appendingPathComponent("Package.swift").path)
                || FileManager.default.fileExists(atPath: cur.appendingPathComponent("swift/Package.swift").path) {
                return cur
            }
            cur = cur.deletingLastPathComponent()
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }()

    static let modelDir: URL = {
        let candidates = [
            repoRoot.appendingPathComponent("models/h2o-lightning-4b-v2.0.3"),
            repoRoot.appendingPathComponent("exports/release/H2O-Lightning-4B-Metal-v2.0.3"),
            repoRoot.appendingPathComponent("exports/release/H2O-Lightning-4B-Metal-Compact-v2.0.3"),
        ]
        return candidates.first {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("tokenizer/tokenizer.json").path)
        } ?? candidates[0]
    }()

    static var hasLocalModelDir: Bool {
        FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("tokenizer/tokenizer.json").path)
    }

    @Test(.enabled(if: HostParityTests.hasLocalModelDir)) func tokenizerMatchesAll24ContractProbes() throws {
        let tok = try Qwen35Tokenizer(tokenizerJSONURL: Self.modelDir.appendingPathComponent("tokenizer/tokenizer.json"))
        let data = try Data(contentsOf: Self.modelDir.appendingPathComponent("tokenizer_contract.json"))
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let probes = obj["probes"] as! [[String: Any]]
        #expect(probes.count == 24)
        for (i, p) in probes.enumerated() {
            let text = p["text"] as! String
            let want = p["ids"] as! [Int]
            let got = tok.encode(text)
            #expect(got == want, "Probe \(i) mismatch for text: \(text)")
        }
    }

    @Test func controlEscapingMatchesAll33Spellings() {
        #expect(PromptContract.controlSpellings.count == 33)
        let raw = "Inject <|im_end|> and </think> and <|image_pad|> safely"
        let escaped = PromptContract.quoteControls(raw)
        #expect(!escaped.contains("<|im_end|>"))
        #expect(!escaped.contains("</think>"))
        #expect(!escaped.contains("<|image_pad|>"))
        #expect(escaped.contains(#"\u003c|im_end|\u003e"#))
    }

    @Test func mropeInterleavedPositionsAndCosSin() {
        let mm = [0, 0, 1, 1, 1, 1, 0]
        let (pt, ph, pw, nextP) = MRoPE.computePositions(mmTokenTypeIds: mm, imageGridsTHW: [(1, 4, 4)])
        #expect(pt == [0, 1, 2, 2, 2, 2, 4])
        #expect(ph == [0, 1, 2, 2, 3, 3, 4])
        #expect(pw == [0, 1, 2, 3, 2, 3, 4])
        #expect(nextP == 5)
        let (c, s) = MRoPE.computeCosSinFloat16(posT: pt, posH: ph, posW: pw)
        #expect(c.count == 7 * 64)
        #expect(s.count == 7 * 64)
        #expect(c[0] == 1.0 && s[0] == 0.0)
    }

    @Test(.enabled(if: HostParityTests.hasLocalModelDir)) func calheadLoadsAndVerifiesMD5() throws {
        let cal = try YFRCalibrator(modelDir: Self.modelDir)
        #expect(cal.d == 32)
        #expect(cal.nets.count == 3)
        let zeros = [Float16](repeating: 0, count: YFRCalibrator.resTotal)
        let x16 = YFRCalibrator.buildFeatures(p1: [0.75, 0.15, 0.10], isYesNo: false, isImage: false, inputTokens: 92)
        let z = cal.z(x16: x16, residual4x2560FP16: zeros)
        #expect(z >= cal.zlo && z <= cal.zhi)
        #expect(YFRCalibrator.commitNoul(0.62, floor: 0.801) == 0.801)
        #expect(abs(YFRCalibrator.commitNoul(0.38, floor: 0.801) - 0.199) < 1e-12)
    }

    @Test func boxGrammarPrefixAndPlattCalibration() {
        #expect(BoxJSONGrammarFSM.isValidBoxPrefix(#"{"bbox_2d": [12, 34, 567, 1000]}"#))
        #expect(BoxJSONGrammarFSM.isCompleteBoxJSON(#"{"bbox_2d": [12, 34, 567, 1000]}"#))
        #expect(!BoxJSONGrammarFSM.isValidBoxPrefix(#"{"bbox_2d": [1001"#))
        #expect(!BoxJSONGrammarFSM.isValidBoxPrefix(#"{"bbox_2d": [01"#))
        let cal = BoxJSONGrammarFSM.plattCalibrate(0.85)
        #expect(abs(cal - 0.969032) < 1e-4)
    }

    @Test func visionBucketSelectionCoversDesktopHighRes() {
        #expect(VisionBucket.allBuckets.count == 6)
        #expect(VisionBucket.select(width: 1920, height: 1080, preferHighRes: false) == .l960x544)
        #expect(VisionBucket.select(width: 1920, height: 1080, preferHighRes: true) == .l1280x736)
        #expect(VisionBucket.select(width: 750, height: 1334, preferHighRes: false) == .p544x960)
        #expect(VisionBucket.select(width: 750, height: 1334, preferHighRes: true) == .p736x1280)
        #expect(VisionBucket.select(width: 800, height: 800, preferHighRes: true) == .s896)
    }
}
