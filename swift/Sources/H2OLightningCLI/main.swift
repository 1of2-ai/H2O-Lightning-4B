import Foundation
import H2OLightningCoreAI

@main
struct H2OLightningCLI {
    static func main() async {
        do {
            try await run(args: Array(CommandLine.arguments.dropFirst()))
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }

    static func argValue(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    static func run(args: [String]) async throws {
        guard let cmd = args.first else {
            print("Usage: h2o-lightning-cli <probe|gate-g5> (--bundle <dir> | --model-dir <dir> --backbone <path> --metadata <path> [--vision <path>]) [--high-res] [--manifest <path>] [--out <path>]")
            exit(0)
        }
        let highRes = args.contains("--high-res")
        let decider: H2ODecider
        if let bundlePath = argValue("--bundle", in: args) {
            decider = try await H2ODecider(bundleDir: URL(fileURLWithPath: bundlePath))
        } else {
            let modelDir = URL(fileURLWithPath: argValue("--model-dir", in: args) ?? "models/h2o-lightning-4b-v2.0.3")
            let backboneURL = URL(fileURLWithPath: argValue("--backbone", in: args)!)
            let metadataURL = URL(fileURLWithPath: argValue("--metadata", in: args)!)
            let visionURL = argValue("--vision", in: args).map { URL(fileURLWithPath: $0) }
            decider = try await H2ODecider(
                modelDir: modelDir,
                backboneURL: backboneURL,
                metadataURL: metadataURL,
                visionURL: visionURL
            )
        }

        if cmd == "probe" {
            let stateText = #"{"probe":"Müller — ü","lines":["first","second"],"note":"  padded\n"}"#
            let opts = [
                H2ODecider.OptionItem(name: "x", description: "the first"),
                H2ODecider.OptionItem(name: "y", description: "{'k': [1, 2]}"),
                H2ODecider.OptionItem(name: "z", description: "the third"),
            ]
            let rTwo = try await decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ",
                options: opts, bidirectional: true
            )
            let rOne = try await decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ",
                options: opts, bidirectional: false
            )
            let rTwoRepeat = try await decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ",
                options: opts, bidirectional: true
            )
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            let out: [String: Any] = [
                "two_way_raw_t1": rTwo.rawProbsT1,
                "one_way_raw_t1": rOne.rawProbsT1,
                "two_way_yfr": rTwo.probabilities ?? [:],
                "repeat_bit_equal": rTwo.rawProbsT1 == rTwoRepeat.rawProbsT1,
                "backbone_ms": rTwo.backboneMs,
                "repeat_ms": rTwoRepeat.backboneMs,
            ]
            let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
            print(String(decoding: data, as: UTF8.self))
            return
        }

        if cmd == "gate-g5" {
            let manifestURL = URL(fileURLWithPath: argValue("--manifest", in: args) ?? "work/fixtures/manifest.json")
            let fixturesDir = manifestURL.deletingLastPathComponent()
            let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as! [String: Any]

            var results = [[String: Any]]()
            for split in ["dev", "heldout"] {
                guard let items = manifest[split] as? [[String: Any]] else { continue }
                for item in items {
                    let id = item["id"] as! String
                    let kind = item["kind"] as! String
                    if kind == "decide" {
                        let q = item["question"] as! [String: Any]
                        let qtype = H2ODecider.QuestionType(rawValue: (q["type"] as? String) ?? "choice") ?? .choice
                        let instr = (q["instructions"] as? String) ?? ""
                        let stateStr = (item["state_text"] as? String) ?? Self.renderStateJSON(item["state"]!)
                        let opts: [H2ODecider.OptionItem]
                        if let ordered = item["ordered_options"] as? [[String]] {
                            opts = ordered.map { H2ODecider.OptionItem(name: $0[0], description: $0[1]) }
                        } else {
                            opts = Self.parseOptions(question: q, type: qtype)
                        }
                        var imgs = [H2ODecider.ImageInput]()
                        if let rawImgs = item["images"] as? [[String: Any]] {
                            for entry in rawImgs {
                                let rel = entry["path"] as! String
                                let b = (entry["bucket"] as? String).flatMap { VisionBucket.byName($0) }
                                imgs.append(try H2ODecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: b))
                            }
                        }
                        let applyIDK = (item["apply_idk"] as? Bool) ?? false
                        let res = try await decider.decide(
                            type: qtype, stateText: stateStr, instructions: instr,
                            options: opts, images: imgs, bidirectional: true,
                            useCalibrator: true, applyIDK: applyIDK, applyFloor: true, trim: true,
                            preferHighRes: highRes
                        )
                        var rec: [String: Any] = [
                            "id": id, "split": split, "kind": "decide",
                            "raw_probs_t1": res.rawProbsT1, "seq_len": res.seqLen,
                            "vision_ms": res.visionMs, "backbone_ms": res.backboneMs,
                        ]
                        if let c = res.choice { rec["choice"] = c }
                        if let p = res.probabilities { rec["probabilities"] = p }
                        if let n = res.noul { rec["noul"] = n }
                        if let s = res.score { rec["score"] = s }
                        if let conf = res.confidence { rec["confidence"] = conf }
                        results.append(rec)
                    } else if kind == "box" {
                        let rawImgs = item["images"] as! [[String: Any]]
                        let rel = rawImgs[0]["path"] as! String
                        let b = (rawImgs[0]["bucket"] as? String).flatMap { VisionBucket.byName($0) }
                        let img = try H2ODecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: b)
                        let instr = item["instructions"] as! String
                        let box = try await decider.localizeBox(instructions: instr, image: img, preferHighRes: highRes)
                        results.append([
                            "id": id, "split": split, "kind": "box",
                            "found": box.found,
                            "box": ["left": box.box.left, "top": box.box.top, "right": box.box.right, "bottom": box.box.bottom],
                            "confidence": box.confidence,
                            "present": box.present,
                            "raw_text": box.rawText,
                        ])
                    }
                }
            }

            // Also run startup probe + repeat check
            let stateText = #"{"probe":"Müller — ü","lines":["first","second"],"note":"  padded\n"}"#
            let pOpts = [
                H2ODecider.OptionItem(name: "x", description: "the first"),
                H2ODecider.OptionItem(name: "y", description: "{'k': [1, 2]}"),
                H2ODecider.OptionItem(name: "z", description: "the third"),
            ]
            let pTwo = try await decider.decide(type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: pOpts, bidirectional: true)
            let pTwo2 = try await decider.decide(type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: pOpts, bidirectional: true)
            let pOne = try await decider.decide(type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: pOpts, bidirectional: false)

            let payload: [String: Any] = [
                "probe_two_way_raw_t1": pTwo.rawProbsT1,
                "probe_one_way_raw_t1": pOne.rawProbsT1,
                "probe_two_way_yfr": pTwo.probabilities ?? [:],
                "repeat_bit_equal": pTwo.rawProbsT1 == pTwo2.rawProbsT1,
                "items": results,
            ]
            let outData = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
            if let outPath = argValue("--out", in: args) {
                try outData.write(to: URL(fileURLWithPath: outPath))
                print("Wrote Swift Gate G5 output to \(outPath) (\(results.count) items)")
            } else {
                print(String(decoding: outData, as: UTF8.self))
            }
        }
    }

    /// Render state matching Python `json.dumps(state, ensure_ascii=False, separators=(",", ":"))`
    /// Note: JSONSerialization sorts or preserves object order differently from Python dict insertion order;
    /// for manifest items we serialize compact JSON cleanly.
    static func renderStateJSON(_ state: Any) -> String {
        if let s = state as? String { return s }
        let data = try! JSONSerialization.data(withJSONObject: state, options: [.withoutEscapingSlashes])
        return String(decoding: data, as: UTF8.self)
    }

    static func parseOptions(question: [String: Any], type: H2ODecider.QuestionType) -> [H2ODecider.OptionItem] {
        if type == .score, let list = question["criteria"] as? [Any] {
            return list.enumerated().map { H2ODecider.OptionItem(name: String($0.offset), description: "\($0.element)") }
        }
        if let dict = question["criteria"] as? [String: Any] {
            // Preserve deterministic key ordering (note: for parity test we pass ordered criteria or sorted keys)
            return dict.keys.sorted().map { k in
                let v = dict[k]
                let desc: String
                if let s = v as? String, !s.isEmpty { desc = s }
                else if let v = v, !(v is NSNull) { desc = "\(v)" }
                else { desc = k }
                return H2ODecider.OptionItem(name: k, description: desc)
            }
        }
        return [
            H2ODecider.OptionItem(name: "true", description: PromptContract.noulDefaults.0),
            H2ODecider.OptionItem(name: "false", description: PromptContract.noulDefaults.1),
        ]
    }
}
