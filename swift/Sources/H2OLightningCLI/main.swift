import Foundation
import H2OLightningMetal
#if canImport(CoreAI)
import H2OLightningCoreAI
#endif

@main
struct H2OLightningCLI {
    enum CLIError: Error, LocalizedError {
        case invalidArguments(String)
        case invalidManifest(String)
        case unsupportedBackend(String)
        case ioError(String)

        var errorDescription: String? {
            switch self {
            case .invalidArguments(let msg): return msg
            case .invalidManifest(let msg): return "Invalid manifest: \(msg)"
            case .unsupportedBackend(let msg): return msg
            case .ioError(let msg): return msg
            }
        }
    }

    struct ParsedArgs {
        let command: String
        let backend: String
        let bundlePath: String?
        let modelDirPath: String?
        let weightsPath: String?
        let profileName: String?
        let naxModeName: String
        let manifestPath: String?
        let outPath: String?
        let imagePath: String?
        let backbonePath: String?
        let metadataPath: String?
        let visionPath: String?
        let highRes: Bool
    }

    static let usageText = """
    Usage:
      h2o-lightning-cli <probe|gate-g5|bench> [--backend metal] (--bundle <dir> | --model-dir <dir> --weights <path.h2ometal>)
                        [--profile auto|\(MetalDeviceProfile.Preset.allCases.map(\.rawValue).joined(separator: "|"))]
                        [--nax-mode auto|native|tiled] [--high-res] [--manifest <path>] [--image <path>] [--out <path>]
      h2o-lightning-cli <probe|gate-g5> --backend coreai (--bundle <dir> | --model-dir <dir> --backbone <path> --metadata <path> [--vision <path>])
                        [--high-res] [--manifest <path>] [--out <path>]
    """

    static func main() async {
        do {
            try await run(args: Array(CommandLine.arguments.dropFirst()))
        } catch {
            fputs("ERROR: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    static func parseArgs(_ args: [String]) throws -> ParsedArgs? {
        if args.isEmpty || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
            return nil
        }
        let cmd = args[0]
        guard cmd == "probe" || cmd == "gate-g5" || cmd == "bench" else {
            throw CLIError.invalidArguments("Unknown command '\(cmd)'. Expected one of: probe, gate-g5, bench.\n\n\(usageText)")
        }

        let valueFlags: Set<String> = [
            "--backend", "--bundle", "--model-dir", "--weights", "--profile",
            "--nax-mode", "--manifest", "--out", "--image",
            "--backbone", "--metadata", "--vision",
        ]
        var values = [String: String]()
        var highRes = false

        var i = 1
        while i < args.count {
            let tok = args[i]
            if tok == "--help" || tok == "-h" {
                return nil
            }
            if tok == "--high-res" {
                highRes = true
                i += 1
                continue
            }

            let flag: String
            let val: String
            if let eq = tok.firstIndex(of: "=") {
                flag = String(tok[..<eq])
                val = String(tok[tok.index(after: eq)...])
                guard valueFlags.contains(flag) else {
                    throw CLIError.invalidArguments("Unknown flag '\(flag)'.\n\n\(usageText)")
                }
                guard !val.isEmpty else {
                    throw CLIError.invalidArguments("Flag '\(flag)' requires a non-empty value.")
                }
                i += 1
            } else if valueFlags.contains(tok) {
                flag = tok
                guard i + 1 < args.count else {
                    throw CLIError.invalidArguments("Flag '\(flag)' requires a value.")
                }
                let nextTok = args[i + 1]
                if nextTok == "--help" || nextTok == "-h" || nextTok == "--high-res" || valueFlags.contains(nextTok) {
                    throw CLIError.invalidArguments("Flag '\(flag)' requires a value (got flag '\(nextTok)').")
                }
                val = nextTok
                i += 2
            } else {
                throw CLIError.invalidArguments("Unknown argument '\(tok)'.\n\n\(usageText)")
            }

            guard values[flag] == nil else {
                throw CLIError.invalidArguments("Duplicate flag '\(flag)'.")
            }
            values[flag] = val
        }

        let backend: String
        if let explicit = values["--backend"] {
            backend = explicit
        } else if values["--weights"] != nil {
            backend = "metal"
        } else if values["--backbone"] != nil || values["--metadata"] != nil {
            backend = "coreai"
        } else if let bundlePath = values["--bundle"] {
            backend = detectBundleBackend(bundlePath)
        } else {
            backend = "metal"
        }

        guard backend == "metal" || backend == "coreai" else {
            throw CLIError.invalidArguments("Invalid --backend '\(backend)' (expected 'metal' or 'coreai').")
        }
        if backend == "coreai" && cmd == "bench" {
            throw CLIError.invalidArguments("Subcommand 'bench' is only supported with --backend metal.")
        }

        // Pre-flight output directory and input file validation before initializing GPU
        if let outPath = values["--out"] {
            let parent = URL(fileURLWithPath: outPath).deletingLastPathComponent()
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: parent.path, isDirectory: &isDir), isDir.boolValue else {
                throw CLIError.ioError("Output directory does not exist: \(parent.path)")
            }
        }
        if cmd == "gate-g5" {
            let mPath = values["--manifest"] ?? (backend == "metal" ? "work/fixtures/manifest_ordered.json" : "work/fixtures/manifest.json")
            guard FileManager.default.fileExists(atPath: mPath) else {
                throw CLIError.ioError("Manifest file not found: \(mPath)")
            }
        }
        if cmd == "bench" {
            let imgPath = values["--image"] ?? "work/fixtures/images/dev_checkout_ui.png"
            guard FileManager.default.fileExists(atPath: imgPath) else {
                throw CLIError.ioError("Benchmark image not found: \(imgPath)")
            }
        }

        return ParsedArgs(
            command: cmd,
            backend: backend,
            bundlePath: values["--bundle"],
            modelDirPath: values["--model-dir"],
            weightsPath: values["--weights"],
            profileName: values["--profile"],
            naxModeName: values["--nax-mode"] ?? "auto",
            manifestPath: values["--manifest"],
            outPath: values["--out"],
            imagePath: values["--image"],
            backbonePath: values["--backbone"],
            metadataPath: values["--metadata"],
            visionPath: values["--vision"],
            highRes: highRes
        )
    }

    private static func detectBundleBackend(_ bundlePath: String) -> String {
        let fm = FileManager.default
        if let items = try? fm.contentsOfDirectory(atPath: bundlePath) {
            if items.contains(where: { $0.hasSuffix(".h2ometal") }) {
                return "metal"
            }
            if items.contains("backbone_metadata.json") || items.contains("assets") {
                return "coreai"
            }
        }
        return "metal"
    }

    static func run(args: [String]) async throws {
        guard let parsed = try parseArgs(args) else {
            print(usageText)
            exit(0)
        }
        if parsed.backend == "metal" {
            try await runMetal(parsed: parsed)
        } else {
            #if canImport(CoreAI)
            if #available(macOS 27.0, *) {
                try await runCoreAI(parsed: parsed)
            } else {
                throw CLIError.unsupportedBackend("The --backend coreai reference engine requires macOS 27.0+. Use --backend metal on macOS 26.2+.")
            }
            #else
            throw CLIError.unsupportedBackend("This binary was built without CoreAI.framework (macOS 26.2 SDK). Use --backend metal.")
            #endif
        }
    }

    // MARK: - JSON Sanitization & Atomic Emission

    static func sanitizeJSON(_ value: Any) -> Any {
        if let d = value as? Double {
            return d.isFinite ? d : NSNull()
        }
        if let f = value as? Float {
            return f.isFinite ? Double(f) : NSNull()
        }
        if let dict = value as? [String: Any] {
            var out = [String: Any](minimumCapacity: dict.count)
            for (k, v) in dict {
                out[k] = sanitizeJSON(v)
            }
            return out
        }
        if let arr = value as? [Any] {
            return arr.map { sanitizeJSON($0) }
        }
        return value
    }

    static func emitJSON(_ object: Any, to outPath: String?, summary: String? = nil) throws {
        let sanitized = sanitizeJSON(object)
        let data = try JSONSerialization.data(withJSONObject: sanitized, options: [.prettyPrinted, .sortedKeys])
        if let outPath = outPath {
            try data.write(to: URL(fileURLWithPath: outPath), options: .atomic)
            if let summary = summary {
                print(summary)
            } else {
                print("Wrote JSON output to \(outPath)")
            }
        } else {
            print(String(decoding: data, as: UTF8.self))
        }
    }

    // MARK: - Pure Metal Backend

    static func runMetal(parsed: ParsedArgs) async throws {
        guard let naxMode = MetalDeviceProfile.NAXKernelMode(rawValue: parsed.naxModeName) else {
            throw CLIError.invalidArguments("Invalid --nax-mode '\(parsed.naxModeName)' (expected auto|native|tiled).")
        }
        var overrideProfile: MetalDeviceProfile? = nil
        if let profStr = parsed.profileName, profStr != "auto" {
            guard let preset = MetalDeviceProfile.Preset(rawValue: profStr) else {
                let valid = MetalDeviceProfile.Preset.allCases.map(\.rawValue).joined(separator: ", ")
                throw CLIError.invalidArguments("Invalid --profile '\(profStr)' (expected auto or one of: \(valid)).")
            }
            overrideProfile = MetalDeviceProfile.preset(preset, naxMode: naxMode)
        }

        let tInit = ContinuousClock.now
        let decider: H2OMetalDecider
        if let bundlePath = parsed.bundlePath {
            decider = try H2OMetalDecider(
                bundleDir: URL(fileURLWithPath: bundlePath),
                profile: overrideProfile,
                naxMode: naxMode
            )
        } else {
            let modelDir = URL(fileURLWithPath: parsed.modelDirPath ?? "models/h2o-lightning-4b-v2.0.3")
            let weightsURL = URL(fileURLWithPath: parsed.weightsPath ?? "exports/metal/h2o_lightning_4b_q4q8.h2ometal")
            decider = try H2OMetalDecider(
                modelDir: modelDir,
                weightsURL: weightsURL,
                profile: overrideProfile,
                naxMode: naxMode
            )
        }
        let initMs = elapsedMs(since: tInit)

        switch parsed.command {
        case "probe":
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
                "arena_scratch_mib": Double(decider.arenaAllocatedBytes) / 1_048_576.0,
                "vision_scratch_mib": Double(decider.visionScratchBytes) / 1_048_576.0,
                "init_ms": initMs,
                "mmap_ms": decider.store.loadSeconds * 1000.0,
                "two_way_raw_t1": rTwo.rawProbsT1,
                "one_way_raw_t1": rOne.rawProbsT1,
                "two_way_yfr": rTwo.probabilities ?? [:],
                "repeat_bit_equal": rTwo.rawProbsT1 == rTwoRepeat.rawProbsT1,
                "first_call_ms": rTwo.backboneMs,
                "warm_ms": rTwoRepeat.backboneMs,
            ]
            try emitJSON(out, to: parsed.outPath)

        case "gate-g5":
            let manifestURL = URL(fileURLWithPath: parsed.manifestPath ?? "work/fixtures/manifest_ordered.json")
            let fixturesDir = manifestURL.deletingLastPathComponent()
            let rawObj = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL))
            guard let manifest = rawObj as? [String: Any] else {
                throw CLIError.invalidManifest("Root JSON in '\(manifestURL.path)' must be an object.")
            }

            var results = [[String: Any]]()
            for split in ["dev", "heldout"] {
                guard let items = manifest[split] as? [[String: Any]] else { continue }
                for (itemIdx, item) in items.enumerated() {
                    let ctx = "\(split)[\(itemIdx)]"
                    guard let id = item["id"] as? String else {
                        throw CLIError.invalidManifest("\(ctx) missing string 'id'.")
                    }
                    let itemCtx = "\(split)/\(id)"
                    guard let kind = item["kind"] as? String else {
                        throw CLIError.invalidManifest("\(itemCtx) missing string 'kind'.")
                    }
                    if kind == "decide" {
                        guard let q = item["question"] as? [String: Any] else {
                            throw CLIError.invalidManifest("\(itemCtx) missing object 'question'.")
                        }
                        let rawType = (q["type"] as? String) ?? "choice"
                        guard let qtype = H2OMetalDecider.QuestionType(rawValue: rawType) else {
                            throw CLIError.invalidManifest("\(itemCtx) has unsupported question.type '\(rawType)'.")
                        }
                        let instr = (q["instructions"] as? String) ?? ""
                        let stateStr: String
                        if let st = item["state_text"] as? String {
                            stateStr = st
                        } else if let stObj = item["state"] {
                            stateStr = try Self.renderStateJSON(stObj)
                        } else {
                            stateStr = ""
                        }
                        let opts: [H2OMetalDecider.OptionItem]
                        if let orderedRaw = item["ordered_options"] {
                            guard let ordered = orderedRaw as? [[String]], ordered.allSatisfy({ $0.count == 2 }) else {
                                throw CLIError.invalidManifest("\(itemCtx) has malformed 'ordered_options' (expected [[name, desc]]).")
                            }
                            opts = ordered.map { H2OMetalDecider.OptionItem(name: $0[0], description: $0[1]) }
                        } else {
                            opts = try Self.parseOptionsMetal(question: q, type: qtype, context: itemCtx)
                        }
                        var imgs = [H2OMetalDecider.ImageInput]()
                        if let rawImgsAny = item["images"] {
                            guard let rawImgs = rawImgsAny as? [[String: Any]] else {
                                throw CLIError.invalidManifest("\(itemCtx) field 'images' must be an array of objects.")
                            }
                            for (imgIdx, entry) in rawImgs.enumerated() {
                                guard let rel = entry["path"] as? String else {
                                    throw CLIError.invalidManifest("\(itemCtx) images[\(imgIdx)] missing string 'path'.")
                                }
                                let bucket = try Self.parseBucket(entry["bucket"], context: "\(itemCtx) images[\(imgIdx)]")
                                imgs.append(try H2OMetalDecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: bucket))
                            }
                        }
                        let applyIDK = (item["apply_idk"] as? Bool) ?? false
                        let res = try decider.decide(
                            type: qtype, stateText: stateStr, instructions: instr,
                            options: opts, images: imgs, bidirectional: true,
                            useCalibrator: true, applyIDK: applyIDK, applyFloor: true, trim: true,
                            preferHighRes: parsed.highRes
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
                        guard let rawImgs = item["images"] as? [[String: Any]], let firstImg = rawImgs.first else {
                            throw CLIError.invalidManifest("\(itemCtx) box item missing non-empty 'images' array.")
                        }
                        guard let rel = firstImg["path"] as? String else {
                            throw CLIError.invalidManifest("\(itemCtx) images[0] missing string 'path'.")
                        }
                        let bucket = try Self.parseBucket(firstImg["bucket"], context: "\(itemCtx) images[0]")
                        let img = try H2OMetalDecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: bucket)
                        guard let instr = item["instructions"] as? String else {
                            throw CLIError.invalidManifest("\(itemCtx) box item missing string 'instructions'.")
                        }
                        let tB = ContinuousClock.now
                        let box = try decider.localizeBox(instructions: instr, image: img, preferHighRes: parsed.highRes)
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
                    } else {
                        throw CLIError.invalidManifest("\(itemCtx) has unsupported kind '\(kind)' (expected 'decide' or 'box').")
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
                "arena_scratch_mib": Double(decider.arenaAllocatedBytes) / 1_048_576.0,
                "vision_scratch_mib": Double(decider.visionScratchBytes) / 1_048_576.0,
                "init_ms": initMs,
                "mmap_ms": decider.store.loadSeconds * 1000.0,
                "probe_two_way_raw_t1": pTwo.rawProbsT1,
                "probe_one_way_raw_t1": pOne.rawProbsT1,
                "probe_two_way_yfr": pTwo.probabilities ?? [:],
                "repeat_bit_equal": pTwo.rawProbsT1 == pTwo2.rawProbsT1,
                "items": results,
            ]
            let msg = parsed.outPath.map {
                "Wrote Metal Gate output to \($0) (\(results.count) items, init=\(String(format: "%.1f", initMs)) ms)"
            }
            try emitJSON(payload, to: parsed.outPath, summary: msg)

        case "bench":
            let stateText = "Checkout returns HTTP 500 for every customer since 09:12 UTC after deploy #4821."
            let opts = [
                H2OMetalDecider.OptionItem(name: "payments", description: "Payments & checkout service"),
                H2OMetalDecider.OptionItem(name: "web", description: "Marketing website"),
                H2OMetalDecider.OptionItem(name: "support", description: "General customer FAQ"),
            ]
            // Warmup + 10 timed text calls
            let cold = try decider.decide(type: .choice, stateText: stateText, instructions: "Which team owns this incident?", options: opts)
            var textMs = [Double]()
            textMs.reserveCapacity(10)
            for _ in 0..<10 {
                let r = try decider.decide(type: .choice, stateText: stateText, instructions: "Which team owns this incident?", options: opts)
                textMs.append(r.backboneMs)
            }
            textMs.sort()

            // Image benchmarks (s448, l960x544, l1280x736) + PrefixSession multi-question + Box
            let imgPath = parsed.imagePath ?? "work/fixtures/images/dev_checkout_ui.png"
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
            prefixMs.reserveCapacity(5)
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
            let batchWallS = max(1e-9, elapsedMs(since: tBatch) / 1000.0)

            let pQuestions = (0..<8).map { _ in
                H2OMetalDecider.PrefixQuestion(type: .choice, instructions: "Which team owns this incident?", options: opts)
            }
            _ = try decider.decideWithPrefixBatch(session: session, questions: pQuestions)
            let tPBatch = ContinuousClock.now
            _ = try decider.decideWithPrefixBatch(session: session, questions: pQuestions)
            let pBatchWallS = max(1e-9, elapsedMs(since: tPBatch) / 1000.0)

            let summary: [String: Any] = [
                "backend": "metal",
                "gpu_profile": decider.profile.jsonDictionary,
                "weights_recipe": decider.store.manifest.recipe,
                "arena_scratch_mib": Double(decider.arenaAllocatedBytes) / 1_048_576.0,
                "vision_scratch_mib": Double(decider.visionScratchBytes) / 1_048_576.0,
                "init_ms": initMs,
                "mmap_ms": decider.store.loadSeconds * 1000.0,
                "text_seq_len": cold.seqLen,
                "text_cold_first_ms": cold.backboneMs,
                "text_warm_p50_ms": textMs[textMs.count / 2],
                "text_warm_min_ms": textMs.first ?? cold.backboneMs,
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
            try emitJSON(summary, to: parsed.outPath)

        default:
            throw CLIError.invalidArguments("Unknown command '\(parsed.command)'.")
        }
    }

    // MARK: - Core AI Reference Backend

    #if canImport(CoreAI)
    @available(macOS 27.0, *)
    static func runCoreAI(parsed: ParsedArgs) async throws {
        let decider: H2ODecider
        if let bundlePath = parsed.bundlePath {
            decider = try await H2ODecider(bundleDir: URL(fileURLWithPath: bundlePath))
        } else {
            guard let bbPath = parsed.backbonePath, let mdPath = parsed.metadataPath else {
                throw CLIError.invalidArguments("--backend coreai without --bundle requires both --backbone and --metadata.")
            }
            let modelDir = URL(fileURLWithPath: parsed.modelDirPath ?? "models/h2o-lightning-4b-v2.0.3")
            let backboneURL = URL(fileURLWithPath: bbPath)
            let metadataURL = URL(fileURLWithPath: mdPath)
            let visionURL = parsed.visionPath.map { URL(fileURLWithPath: $0) }
            decider = try await H2ODecider(
                modelDir: modelDir, backboneURL: backboneURL, metadataURL: metadataURL, visionURL: visionURL
            )
        }

        switch parsed.command {
        case "probe":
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
            try emitJSON(out, to: parsed.outPath)

        case "gate-g5":
            let manifestURL = URL(fileURLWithPath: parsed.manifestPath ?? "work/fixtures/manifest.json")
            let fixturesDir = manifestURL.deletingLastPathComponent()
            let rawObj = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL))
            guard let manifest = rawObj as? [String: Any] else {
                throw CLIError.invalidManifest("Root JSON in '\(manifestURL.path)' must be an object.")
            }

            var results = [[String: Any]]()
            for split in ["dev", "heldout"] {
                guard let items = manifest[split] as? [[String: Any]] else { continue }
                for (itemIdx, item) in items.enumerated() {
                    let ctx = "\(split)[\(itemIdx)]"
                    guard let id = item["id"] as? String else {
                        throw CLIError.invalidManifest("\(ctx) missing string 'id'.")
                    }
                    let itemCtx = "\(split)/\(id)"
                    guard let kind = item["kind"] as? String else {
                        throw CLIError.invalidManifest("\(itemCtx) missing string 'kind'.")
                    }
                    if kind == "decide" {
                        guard let q = item["question"] as? [String: Any] else {
                            throw CLIError.invalidManifest("\(itemCtx) missing object 'question'.")
                        }
                        let rawType = (q["type"] as? String) ?? "choice"
                        guard let qtype = H2ODecider.QuestionType(rawValue: rawType) else {
                            throw CLIError.invalidManifest("\(itemCtx) has unsupported question.type '\(rawType)'.")
                        }
                        let instr = (q["instructions"] as? String) ?? ""
                        let stateStr: String
                        if let st = item["state_text"] as? String {
                            stateStr = st
                        } else if let stObj = item["state"] {
                            stateStr = try Self.renderStateJSON(stObj)
                        } else {
                            stateStr = ""
                        }
                        let opts: [H2ODecider.OptionItem]
                        if let orderedRaw = item["ordered_options"] {
                            guard let ordered = orderedRaw as? [[String]], ordered.allSatisfy({ $0.count == 2 }) else {
                                throw CLIError.invalidManifest("\(itemCtx) has malformed 'ordered_options'.")
                            }
                            opts = ordered.map { H2ODecider.OptionItem(name: $0[0], description: $0[1]) }
                        } else {
                            opts = try Self.parseOptionsCoreAI(question: q, type: qtype, context: itemCtx)
                        }
                        var imgs = [H2ODecider.ImageInput]()
                        if let rawImgsAny = item["images"] {
                            guard let rawImgs = rawImgsAny as? [[String: Any]] else {
                                throw CLIError.invalidManifest("\(itemCtx) field 'images' must be an array of objects.")
                            }
                            for (imgIdx, entry) in rawImgs.enumerated() {
                                guard let rel = entry["path"] as? String else {
                                    throw CLIError.invalidManifest("\(itemCtx) images[\(imgIdx)] missing string 'path'.")
                                }
                                let bucket = try Self.parseBucket(entry["bucket"], context: "\(itemCtx) images[\(imgIdx)]")
                                imgs.append(try H2ODecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: bucket))
                            }
                        }
                        let applyIDK = (item["apply_idk"] as? Bool) ?? false
                        let res = try await decider.decide(
                            type: qtype, stateText: stateStr, instructions: instr,
                            options: opts, images: imgs, bidirectional: true,
                            useCalibrator: true, applyIDK: applyIDK, applyFloor: true, trim: true,
                            preferHighRes: parsed.highRes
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
                        guard let rawImgs = item["images"] as? [[String: Any]], let firstImg = rawImgs.first else {
                            throw CLIError.invalidManifest("\(itemCtx) box item missing non-empty 'images' array.")
                        }
                        guard let rel = firstImg["path"] as? String else {
                            throw CLIError.invalidManifest("\(itemCtx) images[0] missing string 'path'.")
                        }
                        let bucket = try Self.parseBucket(firstImg["bucket"], context: "\(itemCtx) images[0]")
                        let img = try H2ODecider.ImageInput(url: fixturesDir.appendingPathComponent(rel), bucket: bucket)
                        guard let instr = item["instructions"] as? String else {
                            throw CLIError.invalidManifest("\(itemCtx) box item missing string 'instructions'.")
                        }
                        let box = try await decider.localizeBox(instructions: instr, image: img, preferHighRes: parsed.highRes)
                        results.append([
                            "id": id, "split": split, "kind": "box",
                            "found": box.found,
                            "box": ["left": box.box.left, "top": box.box.top, "right": box.box.right, "bottom": box.box.bottom],
                            "confidence": box.confidence,
                            "present": box.present,
                            "raw_text": box.rawText,
                        ])
                    } else {
                        throw CLIError.invalidManifest("\(itemCtx) has unsupported kind '\(kind)'.")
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
            let msg = parsed.outPath.map { "Wrote Swift Gate G5 output to \($0) (\(results.count) items)" }
            try emitJSON(payload, to: parsed.outPath, summary: msg)

        default:
            throw CLIError.invalidArguments("Unknown command '\(parsed.command)'.")
        }
    }

    @available(macOS 27.0, *)
    static func parseOptionsCoreAI(question: [String: Any], type: H2ODecider.QuestionType, context: String) throws -> [H2ODecider.OptionItem] {
        let metalType = H2OMetalDecider.QuestionType(rawValue: type.rawValue) ?? .choice
        return try parseOptionsMetal(question: question, type: metalType, context: context)
            .map { H2ODecider.OptionItem(name: $0.name, description: $0.description) }
    }
    #endif

    // MARK: - Helpers

    static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = ContinuousClock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }

    static func parseBucket(_ raw: Any?, context: String) throws -> VisionBucket? {
        guard let raw = raw, !(raw is NSNull) else { return nil }
        guard let name = raw as? String else {
            throw CLIError.invalidManifest("\(context) field 'bucket' must be a string.")
        }
        guard let bucket = VisionBucket.byName(name) else {
            throw CLIError.invalidManifest("\(context) has unknown vision bucket '\(name)'.")
        }
        return bucket
    }

    static func renderStateJSON(_ state: Any) throws -> String {
        if let s = state as? String { return s }
        if state is NSNull { return "null" }
        if JSONSerialization.isValidJSONObject(state) {
            let data = try JSONSerialization.data(withJSONObject: state, options: [.sortedKeys, .withoutEscapingSlashes])
            return String(decoding: data, as: UTF8.self)
        }
        let wrapped = [state]
        guard JSONSerialization.isValidJSONObject(wrapped) else {
            throw CLIError.invalidManifest("State value is not JSON-serializable.")
        }
        let data = try JSONSerialization.data(withJSONObject: wrapped, options: [.withoutEscapingSlashes])
        let s = String(decoding: data, as: UTF8.self)
        return String(s.dropFirst().dropLast())
    }

    /// Fallback option parser when a manifest does not provide `ordered_options`.
    /// Note: `Foundation.JSONSerialization` does not preserve JSON dictionary key insertion order,
    /// so `.choice` falls back to deterministic sorted keys (while `gate_metal_all.py` passes `ordered_options`),
    /// and `.noul` always enforces exact `["true", "false"]` ordering with `PromptContract.noulDefaults`.
    static func parseOptionsMetal(question: [String: Any], type: H2OMetalDecider.QuestionType, context: String) throws -> [H2OMetalDecider.OptionItem] {
        if type == .score {
            if let list = question["criteria"] as? [Any], !list.isEmpty {
                return list.enumerated().map { H2OMetalDecider.OptionItem(name: String($0.offset), description: "\($0.element)") }
            }
            throw CLIError.invalidManifest("\(context) score question missing non-empty list 'criteria'.")
        }
        if type == .noul {
            var trueDesc = PromptContract.noulDefaults.0
            var falseDesc = PromptContract.noulDefaults.1
            if let dict = question["criteria"] as? [String: Any] {
                for (k, v) in dict {
                    let s: String?
                    if let str = v as? String, !str.isEmpty { s = str }
                    else if !(v is NSNull) { s = "\(v)" }
                    else { s = nil }
                    guard let desc = s else { continue }
                    let lk = k.lowercased()
                    if lk == "true" || PromptContract.noulPositiveNames.contains(lk) {
                        trueDesc = desc
                    } else {
                        falseDesc = desc
                    }
                }
            }
            return [
                H2OMetalDecider.OptionItem(name: "true", description: trueDesc),
                H2OMetalDecider.OptionItem(name: "false", description: falseDesc),
            ]
        }
        if let dict = question["criteria"] as? [String: Any], !dict.isEmpty {
            return dict.keys.sorted().map { k in
                let v = dict[k]
                let desc: String
                if let s = v as? String, !s.isEmpty { desc = s }
                else if let v = v, !(v is NSNull) { desc = "\(v)" }
                else { desc = k }
                return H2OMetalDecider.OptionItem(name: k, description: desc)
            }
        }
        throw CLIError.invalidManifest("\(context) choice question missing non-empty 'criteria' object.")
    }
}
