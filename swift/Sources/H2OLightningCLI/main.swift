import Foundation
import H2OLightningCoreAI
import H2OLightningMetal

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
            print("""
            Usage:
              h2o-lightning-cli <probe|gate-g5|bench> --backend metal (--bundle <dir> | --model-dir <dir> --weights <path.h2ometal>) [--profile auto|m1-base|m1-max|m4-base|m4-max|m5-base|m5-max|m5-ultra|m6-base] [--nax-mode auto|native|tiled] [--high-res] [--manifest <path>] [--out <path>]
              h2o-lightning-cli <probe|gate-g5> --backend coreai (--bundle <dir> | --model-dir <dir> --backbone <path> --metadata <path> [--vision <path>]) [--high-res] [--manifest <path>] [--out <path>]
            """)
            exit(0)
        }
        let backend = argValue("--backend", in: args) ?? (argValue("--weights", in: args) != nil ? "metal" : "coreai")
        if backend == "metal" {
            try await runMetal(cmd: cmd, args: args)
        } else {
            if #available(macOS 27.0, *) {
                try await runCoreAI(cmd: cmd, args: args)
            } else {
                throw NSError(
                    domain: "H2OLightningCLI", code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "The --backend coreai reference engine requires macOS 27.0+. Use --backend metal on macOS 26.2+."]
                )
            }
        }
    }

    // MARK: - Pure Metal Backend

    static func runMetal(cmd: String, args: [String]) async throws {
        let tInit = ContinuousClock.now
        let highRes = args.contains("--high-res")
        let naxModeStr = argValue("--nax-mode", in: args) ?? "auto"
        guard let naxMode = MetalDeviceProfile.NAXKernelMode(rawValue: naxModeStr) else {
            throw NSError(domain: "H2OLightningCLI", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid --nax-mode '\(naxModeStr)' (expected auto|native|tiled)"])
        }
        var overrideProfile: MetalDeviceProfile? = nil
        if let profStr = argValue("--profile", in: args), profStr != "auto" {
            guard let preset = MetalDeviceProfile.Preset(rawValue: profStr) else {
                throw NSError(domain: "H2OLightningCLI", code: 4, userInfo: [NSLocalizedDescriptionKey: "Invalid --profile '\(profStr)'"])
            }
            overrideProfile = MetalDeviceProfile.preset(preset, naxMode: naxMode)
        }
        let decider: H2OMetalDecider
        if let bundlePath = argValue("--bundle", in: args) {
            decider = try H2OMetalDecider(
                bundleDir: URL(fileURLWithPath: bundlePath),
                profile: overrideProfile,
                naxMode: naxMode
            )
        } else {
            let modelDir = URL(fileURLWithPath: argValue("--model-dir", in: args) ?? "models/h2o-lightning-4b-v2.0.3")
            let weightsURL = URL(fileURLWithPath: argValue("--weights", in: args) ?? "exports/metal/h2o_lightning_4b_q4q8.h2ometal")
            decider = try H2OMetalDecider(
                modelDir: modelDir,
                weightsURL: weightsURL,
                profile: overrideProfile,
                naxMode: naxMode
            )
        }
        let initMs = elapsedMs(since: tInit)

        if cmd == "probe" {
            let stateText = #"{"probe":"Müller — ü","lines":["first","second"],"note":"  padded\n"}"#
            let opts = [
                H2OMetalDecider.OptionItem(name: "x", description: "the first"),
                H2OMetalDecider.OptionItem(name: "y", description: "{'k': [1, 2]}"),
                H2OMetalDecider.OptionItem(name: "z", description: "the third"),
            ]
            let rTwo = try decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ",
                options: opts, bidirectional: true
            )
            let rOne = try decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ",
                options: opts, bidirectional: false
            )
            let rTwoRepeat = try decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ",
                options: opts, bidirectional: true
            )
            let out: [String: Any] = [
                "backend": "metal",
                "gpu_profile": decider.profile.jsonDictionary,
                "weights_recipe": decider.store.manifest.recipe,
                "arena_scratch_mib": Double(decider.arena.allocatedBytes) / 1_048_576.0,
                "vision_scratch_mib": Double(decider.visionEncoder.allocatedScratchBytes) / 1_048_576.0,
                "init_ms": initMs,
                "mmap_ms": decider.store.loadSeconds * 1000.0,
                "two_way_raw_t1": rTwo.rawProbsT1,
                "one_way_raw_t1": rOne.rawProbsT1,
                "two_way_yfr": rTwo.probabilities ?? [:],
                "repeat_bit_equal": rTwo.rawProbsT1 == rTwoRepeat.rawProbsT1,
                "first_call_ms": rTwo.backboneMs,
                "warm_ms": rTwoRepeat.backboneMs,
            ]
            let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
            print(String(decoding: data, as: UTF8.self))
            return
        }

        if cmd == "gate-g5" {
            let manifestURL = URL(fileURLWithPath: argValue("--manifest", in: args) ?? "work/fixtures/manifest_ordered.json")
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
                        let qtype = H2OMetalDecider.QuestionType(rawValue: (q["type"] as? String) ?? "choice") ?? .choice
                        let instr = (q["instructions"] as? String) ?? ""
                        let stateStr = (item["state_text"] as? String) ?? Self.renderStateJSON(item["state"]!)
                        let opts: [H2OMetalDecider.OptionItem]
                        if let ordered = item["ordered_options"] as? [[String]] {
                            opts = ordered.map { H2OMetalDecider.OptionItem(name: $0[0], description: $0[1]) }
                        } else {
                            opts = Self.parseOptionsMetal(question: q, type: qtype)
                        }
                        var imgs = [H2OMetalDecider.ImageInput]()
                        if let rawImgs = item["images"] as? [[String: Any]] {
                            for entry in rawImgs {
                                let rel = entry["path"] as! String
                                let b = (entry["bucket"] as? String).flatMap { VisionBucket.byName($0) }
                                imgs.append(try H2OMetalDecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: b))
                            }
                        }
                        let applyIDK = (item["apply_idk"] as? Bool) ?? false
                        let res = try decider.decide(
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
                        let img = try H2OMetalDecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: b)
                        let instr = item["instructions"] as! String
                        let tB = ContinuousClock.now
                        let box = try decider.localizeBox(instructions: instr, image: img, preferHighRes: highRes)
                        let boxMs = elapsedMs(since: tB)
                        results.append([
                            "id": id, "split": split, "kind": "box",
                            "found": box.found,
                            "box": ["left": box.box.left, "top": box.box.top, "right": box.box.right, "bottom": box.box.bottom],
                            "confidence": box.confidence,
                            "present": box.present,
                            "raw_text": box.rawText,
                            "total_ms": boxMs,
                        ])
                    }
                }
            }

            // Startup probe + repeat determinism check
            let stateText = #"{"probe":"Müller — ü","lines":["first","second"],"note":"  padded\n"}"#
            let pOpts = [
                H2OMetalDecider.OptionItem(name: "x", description: "the first"),
                H2OMetalDecider.OptionItem(name: "y", description: "{'k': [1, 2]}"),
                H2OMetalDecider.OptionItem(name: "z", description: "the third"),
            ]
            let pTwo = try decider.decide(type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: pOpts, bidirectional: true)
            let pTwo2 = try decider.decide(type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: pOpts, bidirectional: true)
            let pOne = try decider.decide(type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: pOpts, bidirectional: false)

            let payload: [String: Any] = [
                "backend": "metal",
                "gpu_profile": decider.profile.jsonDictionary,
                "weights_recipe": decider.store.manifest.recipe,
                "arena_scratch_mib": Double(decider.arena.allocatedBytes) / 1_048_576.0,
                "vision_scratch_mib": Double(decider.visionEncoder.allocatedScratchBytes) / 1_048_576.0,
                "init_ms": initMs,
                "mmap_ms": decider.store.loadSeconds * 1000.0,
                "probe_two_way_raw_t1": pTwo.rawProbsT1,
                "probe_one_way_raw_t1": pOne.rawProbsT1,
                "probe_two_way_yfr": pTwo.probabilities ?? [:],
                "repeat_bit_equal": pTwo.rawProbsT1 == pTwo2.rawProbsT1,
                "items": results,
            ]
            let outData = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
            if let outPath = argValue("--out", in: args) {
                try outData.write(to: URL(fileURLWithPath: outPath))
                print("Wrote Metal Gate output to \(outPath) (\(results.count) items, init=\(String(format: "%.1f", initMs)) ms)")
            } else {
                print(String(decoding: outData, as: UTF8.self))
            }
            return
        }

        if cmd == "bench" {
            let stateText = "Checkout returns HTTP 500 for every customer since 09:12 UTC after deploy #4821."
            let opts = [
                H2OMetalDecider.OptionItem(name: "payments", description: "Payments & checkout service"),
                H2OMetalDecider.OptionItem(name: "web", description: "Marketing website"),
                H2OMetalDecider.OptionItem(name: "support", description: "General customer FAQ"),
            ]
            // Warmup + 10 timed text calls
            let cold = try decider.decide(type: .choice, stateText: stateText, instructions: "Which team owns this incident?", options: opts)
            var textMs = [Double]()
            for _ in 0..<10 {
                let r = try decider.decide(type: .choice, stateText: stateText, instructions: "Which team owns this incident?", options: opts)
                textMs.append(r.backboneMs)
            }
            textMs.sort()

            // Image benchmarks (s448, l960x544, l1280x736) + PrefixSession multi-question + Box
            let imgPath = argValue("--image", in: args) ?? "work/fixtures/images/dev_checkout_ui.png"
            let imgBase = try H2OMetalDecider.ImageInput(url: URL(fileURLWithPath: imgPath))
            var imgBench = [String: Any]()
            for b in [VisionBucket.s448, .l960x544, .l1280x736] {
                let im = H2OMetalDecider.ImageInput(rgb: imgBase.rgb, width: imgBase.width, height: imgBase.height, bucket: b)
                _ = try decider.decide(type: .choice, stateText: "", instructions: "Is there a retry button visible?", options: opts, images: [im])
                let r = try decider.decide(type: .choice, stateText: "", instructions: "Is there a retry button visible?", options: opts, images: [im])
                imgBench[b.name] = [
                    "seq_len": r.seqLen,
                    "vision_ms": r.visionMs,
                    "backbone_ms": r.backboneMs,
                    "total_ms": r.visionMs + r.backboneMs,
                ]
            }

            // Shared image + PrefixSession benchmark (one-way cached prefix on 960x544 screenshot)
            let im960 = H2OMetalDecider.ImageInput(rgb: imgBase.rgb, width: imgBase.width, height: imgBase.height, bucket: .l960x544)
            let enc960 = try decider.encodeImage(im960)
            let session = try decider.makePrefixSession(stateText: stateText, encodedImages: [enc960])
            var prefixMs = [Double]()
            for _ in 0..<5 {
                let r = try decider.decideWithPrefix(session: session, type: .choice, instructions: "Which team owns this incident?", options: opts)
                prefixMs.append(r.backboneMs)
            }
            prefixMs.sort()

            // Box localization warm benchmark
            _ = try decider.localizeBox(instructions: "the blue Retry Payment button", encodedImage: enc960)
            let tBox = ContinuousClock.now
            let box = try decider.localizeBox(instructions: "the blue Retry Payment button", image: im960)
            let boxWallMs = elapsedMs(since: tBox)

            // Batched throughput: 20 packed text decisions via decideBatch + 8 packed PrefixSession questions
            let batchReqs = (0..<20).map { _ in
                H2OMetalDecider.BatchRequest(type: .choice, stateText: stateText, instructions: "Which team owns this incident?", options: opts)
            }
            let tBatch = ContinuousClock.now
            _ = try await decider.decideBatch(batchReqs)
            let batchWallS = elapsedMs(since: tBatch) / 1000.0

            let pQuestions = (0..<8).map { _ in
                H2OMetalDecider.PrefixQuestion(type: .choice, instructions: "Which team owns this incident?", options: opts)
            }
            _ = try decider.decideWithPrefixBatch(session: session, questions: pQuestions)
            let tPBatch = ContinuousClock.now
            _ = try decider.decideWithPrefixBatch(session: session, questions: pQuestions)
            let pBatchWallS = elapsedMs(since: tPBatch) / 1000.0

            let summary: [String: Any] = [
                "backend": "metal",
                "gpu_profile": decider.profile.jsonDictionary,
                "weights_recipe": decider.store.manifest.recipe,
                "arena_scratch_mib": Double(decider.arena.allocatedBytes) / 1_048_576.0,
                "vision_scratch_mib": Double(decider.visionEncoder.allocatedScratchBytes) / 1_048_576.0,
                "init_ms": initMs,
                "mmap_ms": decider.store.loadSeconds * 1000.0,
                "text_seq_len": cold.seqLen,
                "text_cold_first_ms": cold.backboneMs,
                "text_warm_p50_ms": textMs[textMs.count / 2],
                "text_warm_min_ms": textMs.first!,
                "text_batch_20_decisions_per_sec": 20.0 / batchWallS,
                "text_batch_20_ms_per_decision": (batchWallS * 1000.0) / 20.0,
                "images": imgBench,
                "prefix_session_setup_ms": session.prefixGpuMs,
                "prefix_followup_p50_ms": prefixMs[prefixMs.count / 2],
                "prefix_batch_8_decisions_per_sec": 8.0 / pBatchWallS,
                "prefix_batch_8_ms_per_decision": (pBatchWallS * 1000.0) / 8.0,
                "box_960x544_warm_wall_ms": boxWallMs,
                "box_raw_text": box.rawText,
            ]
            let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
            print(String(decoding: data, as: UTF8.self))
        }
    }

    // MARK: - Core AI Reference Backend

    @available(macOS 27.0, *)
    static func runCoreAI(cmd: String, args: [String]) async throws {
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
                modelDir: modelDir, backboneURL: backboneURL, metadataURL: metadataURL, visionURL: visionURL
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
                type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: opts, bidirectional: true
            )
            let rOne = try await decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: opts, bidirectional: false
            )
            let rTwoRepeat = try await decider.decide(
                type: .choice, stateText: stateText, instructions: "Which option fits?  ", options: opts, bidirectional: true
            )
            let out: [String: Any] = [
                "backend": "coreai",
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
                            opts = Self.parseOptionsCoreAI(question: q, type: qtype)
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
                "backend": "coreai",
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

    static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = ContinuousClock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }

    static func renderStateJSON(_ state: Any) -> String {
        if let s = state as? String { return s }
        let data = try! JSONSerialization.data(withJSONObject: state, options: [.withoutEscapingSlashes])
        return String(decoding: data, as: UTF8.self)
    }

    @available(macOS 27.0, *)
    static func parseOptionsCoreAI(question: [String: Any], type: H2ODecider.QuestionType) -> [H2ODecider.OptionItem] {
        parseOptionsMetal(question: question, type: H2OMetalDecider.QuestionType(rawValue: type.rawValue) ?? .choice)
            .map { H2ODecider.OptionItem(name: $0.name, description: $0.description) }
    }

    static func parseOptionsMetal(question: [String: Any], type: H2OMetalDecider.QuestionType) -> [H2OMetalDecider.OptionItem] {
        if type == .score, let list = question["criteria"] as? [Any] {
            return list.enumerated().map { H2OMetalDecider.OptionItem(name: String($0.offset), description: "\($0.element)") }
        }
        if let dict = question["criteria"] as? [String: Any] {
            return dict.keys.sorted().map { k in
                let v = dict[k]
                let desc: String
                if let s = v as? String, !s.isEmpty { desc = s }
                else if let v = v, !(v is NSNull) { desc = "\(v)" }
                else { desc = k }
                return H2OMetalDecider.OptionItem(name: k, description: desc)
            }
        }
        return [
            H2OMetalDecider.OptionItem(name: "true", description: PromptContract.noulDefaults.0),
            H2OMetalDecider.OptionItem(name: "false", description: PromptContract.noulDefaults.1),
        ]
    }
}
