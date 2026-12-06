import Foundation
import H2OLightningMetal
#if canImport(CoreAI)
import H2OLightningCoreAI
#endif

// MARK: - Backend Abstraction & Typed Codable DTOs

private struct CLIBackendDiagnostics: Sendable {
    let gpuProfile: MetalDeviceProfile
    let weightsRecipe: String
    let arenaScratchMiB: Double
    let visionScratchMiB: Double
    let initMs: Double
    let mmapMs: Double
}

private protocol CLIInferenceBackend {
    var backendName: String { get }
    var defaultManifestRelPath: String { get }
    var includeBoxTiming: Bool { get }
    var currentDiagnostics: CLIBackendDiagnostics? { get }

    func decide(
        type: H2OQuestionType,
        stateText: String,
        instructions: String,
        options: [H2OOptionItem],
        images: [H2OImageInput],
        bidirectional: Bool,
        useCalibrator: Bool,
        applyIDK: Bool,
        applyFloor: Bool,
        trim: Bool,
        preferHighRes: Bool
    ) async throws -> H2ODecideResult

    func localizeBox(
        instructions: String,
        image: H2OImageInput,
        preferHighRes: Bool
    ) async throws -> BoxResult
}

private struct MetalBackend: CLIInferenceBackend {
    let decider: H2OMetalDecider
    let initMs: Double

    var backendName: String { "metal" }
    var defaultManifestRelPath: String { "work/fixtures/manifest_ordered.json" }
    var includeBoxTiming: Bool { true }
    var currentDiagnostics: CLIBackendDiagnostics? {
        let mem = decider.memoryUsage
        return CLIBackendDiagnostics(
            gpuProfile: decider.profile,
            weightsRecipe: decider.weightsRecipe,
            arenaScratchMiB: Double(mem.arenaScratchBytes) / 1_048_576.0,
            visionScratchMiB: Double(mem.visionScratchBytes) / 1_048_576.0,
            initMs: initMs,
            mmapMs: decider.weightsLoadSeconds * 1000.0
        )
    }

    func decide(
        type: H2OQuestionType,
        stateText: String,
        instructions: String,
        options: [H2OOptionItem],
        images: [H2OImageInput],
        bidirectional: Bool,
        useCalibrator: Bool,
        applyIDK: Bool,
        applyFloor: Bool,
        trim: Bool,
        preferHighRes: Bool
    ) async throws -> H2ODecideResult {
        try decider.decide(
            type: type, stateText: stateText, instructions: instructions,
            options: options, images: images, bidirectional: bidirectional,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor,
            trim: trim, preferHighRes: preferHighRes
        )
    }

    func localizeBox(
        instructions: String,
        image: H2OImageInput,
        preferHighRes: Bool
    ) async throws -> BoxResult {
        try decider.localizeBox(instructions: instructions, image: image, preferHighRes: preferHighRes)
    }
}

#if canImport(CoreAI)
@available(macOS 27.0, *)
private struct CoreAIBackend: CLIInferenceBackend {
    let decider: H2ODecider

    var backendName: String { "coreai" }
    var defaultManifestRelPath: String { "work/fixtures/manifest.json" }
    var includeBoxTiming: Bool { false }
    var currentDiagnostics: CLIBackendDiagnostics? { nil }

    func decide(
        type: H2OQuestionType,
        stateText: String,
        instructions: String,
        options: [H2OOptionItem],
        images: [H2OImageInput],
        bidirectional: Bool,
        useCalibrator: Bool,
        applyIDK: Bool,
        applyFloor: Bool,
        trim: Bool,
        preferHighRes: Bool
    ) async throws -> H2ODecideResult {
        try await decider.decide(
            type: type, stateText: stateText, instructions: instructions,
            options: options, images: images, bidirectional: bidirectional,
            useCalibrator: useCalibrator, applyIDK: applyIDK, applyFloor: applyFloor,
            trim: trim, preferHighRes: preferHighRes
        )
    }

    func localizeBox(
        instructions: String,
        image: H2OImageInput,
        preferHighRes: Bool
    ) async throws -> BoxResult {
        try await decider.localizeBox(instructions: instructions, image: image, preferHighRes: preferHighRes)
    }
}
#endif

/// Encodes finite doubles as JSON numbers and non-finite doubles (`NaN`/`Inf`) as JSON `null`.
private struct SafeDouble: Encodable, Sendable {
    let value: Double
    init(_ value: Double) { self.value = value }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        if value.isFinite {
            try c.encode(value)
        } else {
            try c.encodeNil()
        }
    }
}

/// Arbitrary JSON value decoder for manifest `state` and `question.criteria` fields.
private enum AnyJSONValue: Decodable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([AnyJSONValue])
    case object([String: AnyJSONValue])

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            self = .null
        } else if let b = try? c.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? c.decode(Int64.self) {
            self = .int(i)
        } else if let d = try? c.decode(Double.self) {
            self = .double(d)
        } else if let s = try? c.decode(String.self) {
            self = .string(s)
        } else if let arr = try? c.decode([AnyJSONValue].self) {
            self = .array(arr)
        } else if let obj = try? c.decode([String: AnyJSONValue].self) {
            self = .object(obj)
        } else {
            throw DecodingError.dataCorruptedError(in: c, debugDescription: "Unsupported JSON value")
        }
    }

    var foundationObject: Any {
        switch self {
        case .null: return NSNull()
        case .bool(let b): return b
        case .int(let i): return i
        case .double(let d): return d
        case .string(let s): return s
        case .array(let a): return a.map(\.foundationObject)
        case .object(let o): return o.mapValues(\.foundationObject)
        }
    }

    var descriptionString: String? {
        switch self {
        case .null: return nil
        case .string(let s): return s.isEmpty ? nil : s
        case .bool(let b): return b ? "true" : "false"
        case .int(let i): return String(i)
        case .double(let d): return String(d)
        case .array, .object: return String(describing: foundationObject)
        }
    }
}

private struct ManifestFile: Decodable {
    let dev: [ManifestItem]?
    let heldout: [ManifestItem]?
}

private struct ManifestImageEntry: Decodable {
    let path: String
    let bucket: String?
}

private struct ManifestQuestion: Decodable {
    let type: String?
    let instructions: String?
    let criteria: AnyJSONValue?
}

private struct ManifestItem: Decodable {
    let id: String
    let kind: String
    let question: ManifestQuestion?
    let stateText: String?
    let state: AnyJSONValue?
    let orderedOptions: [[String]]?
    let images: [ManifestImageEntry]?
    let applyIDK: Bool?
    let instructions: String?

    enum CodingKeys: String, CodingKey {
        case id, kind, question, state, images, instructions
        case stateText = "state_text"
        case orderedOptions = "ordered_options"
        case applyIDK = "apply_idk"
    }
}

private struct BoxRectDTO: Encodable {
    let left: Double
    let top: Double
    let right: Double
    let bottom: Double
}

private struct GateItemOutput: Encodable {
    let id: String
    let split: String
    let kind: String
    // Decide fields
    let rawProbsT1: [SafeDouble]?
    let seqLen: Int?
    let visionMs: SafeDouble?
    let backboneMs: SafeDouble?
    let choice: String?
    let probabilities: [String: SafeDouble]?
    let noul: SafeDouble?
    let score: SafeDouble?
    let confidence: SafeDouble?
    // Box fields
    let found: Bool?
    let box: BoxRectDTO?
    let present: SafeDouble?
    let rawText: String?
    let totalMs: SafeDouble?

    enum CodingKeys: String, CodingKey {
        case id, split, kind, choice, probabilities, noul, score, confidence, found, box, present
        case rawProbsT1 = "raw_probs_t1"
        case seqLen = "seq_len"
        case visionMs = "vision_ms"
        case backboneMs = "backbone_ms"
        case rawText = "raw_text"
        case totalMs = "total_ms"
    }
}

private struct ProbeOutput: Encodable {
    let backend: String
    let gpuProfile: MetalDeviceProfile?
    let weightsRecipe: String?
    let arenaScratchMiB: SafeDouble?
    let visionScratchMiB: SafeDouble?
    let initMs: SafeDouble?
    let mmapMs: SafeDouble?
    let twoWayRawT1: [SafeDouble]
    let oneWayRawT1: [SafeDouble]
    let twoWayYFR: [String: SafeDouble]
    let repeatBitEqual: Bool
    let firstCallMs: SafeDouble?
    let warmMs: SafeDouble?
    let backboneMs: SafeDouble?
    let repeatMs: SafeDouble?

    enum CodingKeys: String, CodingKey {
        case backend
        case gpuProfile = "gpu_profile"
        case weightsRecipe = "weights_recipe"
        case arenaScratchMiB = "arena_scratch_mib"
        case visionScratchMiB = "vision_scratch_mib"
        case initMs = "init_ms"
        case mmapMs = "mmap_ms"
        case twoWayRawT1 = "two_way_raw_t1"
        case oneWayRawT1 = "one_way_raw_t1"
        case twoWayYFR = "two_way_yfr"
        case repeatBitEqual = "repeat_bit_equal"
        case firstCallMs = "first_call_ms"
        case warmMs = "warm_ms"
        case backboneMs = "backbone_ms"
        case repeatMs = "repeat_ms"
    }
}

private struct GateOutput: Encodable {
    let backend: String
    let gpuProfile: MetalDeviceProfile?
    let weightsRecipe: String?
    let arenaScratchMiB: SafeDouble?
    let visionScratchMiB: SafeDouble?
    let initMs: SafeDouble?
    let mmapMs: SafeDouble?
    let probeTwoWayRawT1: [SafeDouble]
    let probeOneWayRawT1: [SafeDouble]
    let probeTwoWayYFR: [String: SafeDouble]
    let repeatBitEqual: Bool
    let items: [GateItemOutput]

    enum CodingKeys: String, CodingKey {
        case backend, items
        case gpuProfile = "gpu_profile"
        case weightsRecipe = "weights_recipe"
        case arenaScratchMiB = "arena_scratch_mib"
        case visionScratchMiB = "vision_scratch_mib"
        case initMs = "init_ms"
        case mmapMs = "mmap_ms"
        case probeTwoWayRawT1 = "probe_two_way_raw_t1"
        case probeOneWayRawT1 = "probe_one_way_raw_t1"
        case probeTwoWayYFR = "probe_two_way_yfr"
        case repeatBitEqual = "repeat_bit_equal"
    }
}

private struct ImageBenchDTO: Encodable {
    let seqLen: Int
    let visionMs: SafeDouble
    let backboneMs: SafeDouble
    let totalMs: SafeDouble

    enum CodingKeys: String, CodingKey {
        case seqLen = "seq_len"
        case visionMs = "vision_ms"
        case backboneMs = "backbone_ms"
        case totalMs = "total_ms"
    }
}

private struct BenchOutput: Encodable {
    let backend: String
    let gpuProfile: MetalDeviceProfile
    let weightsRecipe: String
    let arenaScratchMiB: SafeDouble
    let visionScratchMiB: SafeDouble
    let initMs: SafeDouble
    let mmapMs: SafeDouble
    let textSeqLen: Int
    let textColdFirstMs: SafeDouble
    let textWarmP50Ms: SafeDouble
    let textWarmMinMs: SafeDouble
    let textBatch20DecisionsPerSec: SafeDouble
    let textBatch20MsPerDecision: SafeDouble
    let images: [String: ImageBenchDTO]
    let prefixSessionSetupMs: SafeDouble
    let prefixFollowupP50Ms: SafeDouble
    let prefixBatch8DecisionsPerSec: SafeDouble
    let prefixBatch8MsPerDecision: SafeDouble
    let box960x544WarmWallMs: SafeDouble
    let boxRawText: String

    enum CodingKeys: String, CodingKey {
        case backend, images
        case gpuProfile = "gpu_profile"
        case weightsRecipe = "weights_recipe"
        case arenaScratchMiB = "arena_scratch_mib"
        case visionScratchMiB = "vision_scratch_mib"
        case initMs = "init_ms"
        case mmapMs = "mmap_ms"
        case textSeqLen = "text_seq_len"
        case textColdFirstMs = "text_cold_first_ms"
        case textWarmP50Ms = "text_warm_p50_ms"
        case textWarmMinMs = "text_warm_min_ms"
        case textBatch20DecisionsPerSec = "text_batch_20_decisions_per_sec"
        case textBatch20MsPerDecision = "text_batch_20_ms_per_decision"
        case prefixSessionSetupMs = "prefix_session_setup_ms"
        case prefixFollowupP50Ms = "prefix_followup_p50_ms"
        case prefixBatch8DecisionsPerSec = "prefix_batch_8_decisions_per_sec"
        case prefixBatch8MsPerDecision = "prefix_batch_8_ms_per_decision"
        case box960x544WarmWallMs = "box_960x544_warm_wall_ms"
        case boxRawText = "box_raw_text"
    }
}

// MARK: - CLI Entry Point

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

    /// Resolve a default relative dev fixture/model path against CWD first, then walk parent directories
    /// (and the source repo root) so invoking `h2o-lightning-cli` from `swift/` works seamlessly.
    static func resolveDefaultPath(_ relPath: String) -> String {
        let fm = FileManager.default
        if fm.fileExists(atPath: relPath) {
            return relPath
        }
        var cur = URL(fileURLWithPath: fm.currentDirectoryPath)
        for _ in 0..<6 {
            let candidate = cur.appendingPathComponent(relPath)
            if fm.fileExists(atPath: candidate.path) {
                return candidate.path
            }
            let parent = cur.deletingLastPathComponent()
            if parent.path == cur.path { break }
            cur = parent
        }
        var srcCur = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0..<8 {
            if fm.fileExists(atPath: srcCur.appendingPathComponent("Package.swift").path)
                || fm.fileExists(atPath: srcCur.appendingPathComponent("swift/Package.swift").path) {
                let candidate = srcCur.appendingPathComponent(relPath)
                if fm.fileExists(atPath: candidate.path) {
                    return candidate.path
                }
                break
            }
            srcCur = srcCur.deletingLastPathComponent()
        }
        return relPath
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
        let resolvedManifest: String?
        if cmd == "gate-g5" {
            let mPath = values["--manifest"] ?? resolveDefaultPath(
                backend == "metal" ? "work/fixtures/manifest_ordered.json" : "work/fixtures/manifest.json"
            )
            guard FileManager.default.fileExists(atPath: mPath) else {
                throw CLIError.ioError("Manifest file not found: \(mPath)")
            }
            resolvedManifest = mPath
        } else {
            resolvedManifest = values["--manifest"]
        }

        let resolvedImage: String?
        if cmd == "bench" {
            let imgPath = values["--image"] ?? resolveDefaultPath("work/fixtures/images/dev_checkout_ui.png")
            guard FileManager.default.fileExists(atPath: imgPath) else {
                throw CLIError.ioError("Benchmark image not found: \(imgPath)")
            }
            resolvedImage = imgPath
        } else {
            resolvedImage = values["--image"]
        }

        return ParsedArgs(
            command: cmd,
            backend: backend,
            bundlePath: values["--bundle"],
            modelDirPath: values["--model-dir"],
            weightsPath: values["--weights"],
            profileName: values["--profile"],
            naxModeName: values["--nax-mode"] ?? "auto",
            manifestPath: resolvedManifest,
            outPath: values["--out"],
            imagePath: resolvedImage,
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
            let metalBackend = try makeMetalBackend(parsed: parsed)
            switch parsed.command {
            case "probe":
                try await runProbe(backend: metalBackend, outPath: parsed.outPath)
            case "gate-g5":
                try await runGateG5(backend: metalBackend, parsed: parsed)
            case "bench":
                try await runMetalBench(backend: metalBackend, parsed: parsed)
            default:
                throw CLIError.invalidArguments("Unknown command '\(parsed.command)'.")
            }
        } else {
            #if canImport(CoreAI)
            if #available(macOS 27.0, *) {
                let coreAIBackend = try await makeCoreAIBackend(parsed: parsed)
                switch parsed.command {
                case "probe":
                    try await runProbe(backend: coreAIBackend, outPath: parsed.outPath)
                case "gate-g5":
                    try await runGateG5(backend: coreAIBackend, parsed: parsed)
                default:
                    throw CLIError.invalidArguments("Unknown command '\(parsed.command)'.")
                }
            } else {
                throw CLIError.unsupportedBackend("The --backend coreai reference engine requires macOS 27.0+. Use --backend metal on macOS 26.2+.")
            }
            #else
            throw CLIError.unsupportedBackend("This binary was built without CoreAI.framework (macOS 26.2 SDK). Use --backend metal.")
            #endif
        }
    }

    // MARK: - Backend Factories

    private static func makeMetalBackend(parsed: ParsedArgs) throws -> MetalBackend {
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
            let modelDir = URL(fileURLWithPath: parsed.modelDirPath ?? resolveDefaultPath("models/h2o-lightning-4b-v2.0.3"))
            let weightsURL = URL(fileURLWithPath: parsed.weightsPath ?? resolveDefaultPath("exports/metal/h2o_lightning_4b_q4q8.h2ometal"))
            decider = try H2OMetalDecider(
                modelDir: modelDir,
                weightsURL: weightsURL,
                profile: overrideProfile,
                naxMode: naxMode
            )
        }
        return MetalBackend(decider: decider, initMs: elapsedMs(since: tInit))
    }

    #if canImport(CoreAI)
    @available(macOS 27.0, *)
    private static func makeCoreAIBackend(parsed: ParsedArgs) async throws -> CoreAIBackend {
        let decider: H2ODecider
        if let bundlePath = parsed.bundlePath {
            decider = try await H2ODecider(bundleDir: URL(fileURLWithPath: bundlePath))
        } else {
            guard let bbPath = parsed.backbonePath, let mdPath = parsed.metadataPath else {
                throw CLIError.invalidArguments("--backend coreai without --bundle requires both --backbone and --metadata.")
            }
            let modelDir = URL(fileURLWithPath: parsed.modelDirPath ?? resolveDefaultPath("models/h2o-lightning-4b-v2.0.3"))
            let backboneURL = URL(fileURLWithPath: bbPath)
            let metadataURL = URL(fileURLWithPath: mdPath)
            let visionURL = parsed.visionPath.map { URL(fileURLWithPath: $0) }
            decider = try await H2ODecider(
                modelDir: modelDir, backboneURL: backboneURL, metadataURL: metadataURL, visionURL: visionURL
            )
        }
        return CoreAIBackend(decider: decider)
    }
    #endif

    // MARK: - Unified Commands (Probe & Gate G5)

    private static let startupProbeState = #"{"probe":"Müller — ü","lines":["first","second"],"note":"  padded\n"}"#
    private static let startupProbeInstructions = "Which option fits?  "
    private static let startupProbeOptions = [
        H2OOptionItem(name: "x", description: "the first"),
        H2OOptionItem(name: "y", description: "{'k': [1, 2]}"),
        H2OOptionItem(name: "z", description: "the third"),
    ]

    private static func runProbe(backend: any CLIInferenceBackend, outPath: String?) async throws {
        let rTwo = try await backend.decide(
            type: .choice, stateText: startupProbeState, instructions: startupProbeInstructions,
            options: startupProbeOptions, images: [], bidirectional: true,
            useCalibrator: true, applyIDK: false, applyFloor: true, trim: true, preferHighRes: false
        )
        let rOne = try await backend.decide(
            type: .choice, stateText: startupProbeState, instructions: startupProbeInstructions,
            options: startupProbeOptions, images: [], bidirectional: false,
            useCalibrator: true, applyIDK: false, applyFloor: true, trim: true, preferHighRes: false
        )
        let rTwoRepeat = try await backend.decide(
            type: .choice, stateText: startupProbeState, instructions: startupProbeInstructions,
            options: startupProbeOptions, images: [], bidirectional: true,
            useCalibrator: true, applyIDK: false, applyFloor: true, trim: true, preferHighRes: false
        )

        let diag = backend.currentDiagnostics
        let output = ProbeOutput(
            backend: backend.backendName,
            gpuProfile: diag?.gpuProfile,
            weightsRecipe: diag?.weightsRecipe,
            arenaScratchMiB: diag.map { SafeDouble($0.arenaScratchMiB) },
            visionScratchMiB: diag.map { SafeDouble($0.visionScratchMiB) },
            initMs: diag.map { SafeDouble($0.initMs) },
            mmapMs: diag.map { SafeDouble($0.mmapMs) },
            twoWayRawT1: rTwo.rawProbsT1.map(SafeDouble.init),
            oneWayRawT1: rOne.rawProbsT1.map(SafeDouble.init),
            twoWayYFR: (rTwo.probabilities ?? [:]).mapValues(SafeDouble.init),
            repeatBitEqual: rTwo.rawProbsT1 == rTwoRepeat.rawProbsT1,
            firstCallMs: (diag != nil) ? SafeDouble(rTwo.backboneMs) : nil,
            warmMs: (diag != nil) ? SafeDouble(rTwoRepeat.backboneMs) : nil,
            backboneMs: (diag == nil) ? SafeDouble(rTwo.backboneMs) : nil,
            repeatMs: (diag == nil) ? SafeDouble(rTwoRepeat.backboneMs) : nil
        )
        try emitEncodableJSON(output, to: outPath)
    }

    private static func runGateG5(backend: any CLIInferenceBackend, parsed: ParsedArgs) async throws {
        let manifestPath = parsed.manifestPath ?? resolveDefaultPath(backend.defaultManifestRelPath)
        let manifestURL = URL(fileURLWithPath: manifestPath)
        let fixturesDir = manifestURL.deletingLastPathComponent()
        let manifest: ManifestFile
        do {
            manifest = try JSONDecoder().decode(ManifestFile.self, from: Data(contentsOf: manifestURL))
        } catch {
            throw CLIError.invalidManifest("Failed to parse '\(manifestURL.path)': \(error.localizedDescription)")
        }

        let splits: [(String, [ManifestItem])] = [
            ("dev", manifest.dev ?? []),
            ("heldout", manifest.heldout ?? []),
        ]

        var results = [GateItemOutput]()
        for (split, items) in splits {
            for item in items {
                let itemCtx = "\(split)/\(item.id)"
                if item.kind == "decide" {
                    guard let q = item.question else {
                        throw CLIError.invalidManifest("\(itemCtx) missing object 'question'.")
                    }
                    let rawType = q.type ?? "choice"
                    guard let qtype = H2OQuestionType(rawValue: rawType) else {
                        throw CLIError.invalidManifest("\(itemCtx) has unsupported question.type '\(rawType)'.")
                    }
                    let instr = q.instructions ?? ""
                    let stateStr: String
                    if let st = item.stateText {
                        stateStr = st
                    } else if let stVal = item.state {
                        stateStr = try renderStateJSON(stVal.foundationObject)
                    } else {
                        stateStr = ""
                    }
                    let opts: [H2OOptionItem]
                    if let ordered = item.orderedOptions {
                        guard ordered.allSatisfy({ $0.count == 2 }) else {
                            throw CLIError.invalidManifest("\(itemCtx) has malformed 'ordered_options' (expected [[name, desc]]).")
                        }
                        opts = ordered.map { H2OOptionItem(name: $0[0], description: $0[1]) }
                    } else {
                        opts = try parseOptions(question: q, type: qtype, context: itemCtx)
                    }

                    var imgs = [H2OImageInput]()
                    if let rawImgs = item.images {
                        for (imgIdx, entry) in rawImgs.enumerated() {
                            let bucket = try parseBucketName(entry.bucket, context: "\(itemCtx) images[\(imgIdx)]")
                            imgs.append(try H2OImageInput(url: fixturesDir.appendingPathComponent(entry.path), bucket: bucket))
                        }
                    }

                    let res = try await backend.decide(
                        type: qtype, stateText: stateStr, instructions: instr,
                        options: opts, images: imgs, bidirectional: true,
                        useCalibrator: true, applyIDK: item.applyIDK ?? false,
                        applyFloor: true, trim: true, preferHighRes: parsed.highRes
                    )
                    results.append(GateItemOutput(
                        id: item.id, split: split, kind: "decide",
                        rawProbsT1: res.rawProbsT1.map(SafeDouble.init),
                        seqLen: res.seqLen,
                        visionMs: SafeDouble(res.visionMs),
                        backboneMs: SafeDouble(res.backboneMs),
                        choice: res.choice,
                        probabilities: res.probabilities?.mapValues(SafeDouble.init),
                        noul: res.noul.map(SafeDouble.init),
                        score: res.score.map(SafeDouble.init),
                        confidence: res.confidence.map(SafeDouble.init),
                        found: nil, box: nil, present: nil, rawText: nil, totalMs: nil
                    ))
                } else if item.kind == "box" {
                    guard let firstImg = item.images?.first else {
                        throw CLIError.invalidManifest("\(itemCtx) box item missing non-empty 'images' array.")
                    }
                    let bucket = try parseBucketName(firstImg.bucket, context: "\(itemCtx) images[0]")
                    let img = try H2OImageInput(url: fixturesDir.appendingPathComponent(firstImg.path), bucket: bucket)
                    guard let instr = item.instructions else {
                        throw CLIError.invalidManifest("\(itemCtx) box item missing string 'instructions'.")
                    }
                    let tB = ContinuousClock.now
                    let box = try await backend.localizeBox(instructions: instr, image: img, preferHighRes: parsed.highRes)
                    let boxMs = elapsedMs(since: tB)
                    results.append(GateItemOutput(
                        id: item.id, split: split, kind: "box",
                        rawProbsT1: nil, seqLen: nil, visionMs: nil, backboneMs: nil,
                        choice: nil, probabilities: nil, noul: nil, score: nil,
                        confidence: SafeDouble(box.confidence),
                        found: box.found,
                        box: BoxRectDTO(left: box.box.left, top: box.box.top, right: box.box.right, bottom: box.box.bottom),
                        present: SafeDouble(box.present),
                        rawText: box.rawText,
                        totalMs: backend.includeBoxTiming ? SafeDouble(boxMs) : nil
                    ))
                } else {
                    throw CLIError.invalidManifest("\(itemCtx) has unsupported kind '\(item.kind)' (expected 'decide' or 'box').")
                }
            }
        }

        // Startup probe + repeat determinism check
        let pTwo = try await backend.decide(
            type: .choice, stateText: startupProbeState, instructions: startupProbeInstructions,
            options: startupProbeOptions, images: [], bidirectional: true,
            useCalibrator: true, applyIDK: false, applyFloor: true, trim: true, preferHighRes: false
        )
        let pTwo2 = try await backend.decide(
            type: .choice, stateText: startupProbeState, instructions: startupProbeInstructions,
            options: startupProbeOptions, images: [], bidirectional: true,
            useCalibrator: true, applyIDK: false, applyFloor: true, trim: true, preferHighRes: false
        )
        let pOne = try await backend.decide(
            type: .choice, stateText: startupProbeState, instructions: startupProbeInstructions,
            options: startupProbeOptions, images: [], bidirectional: false,
            useCalibrator: true, applyIDK: false, applyFloor: true, trim: true, preferHighRes: false
        )

        let diag = backend.currentDiagnostics
        let output = GateOutput(
            backend: backend.backendName,
            gpuProfile: diag?.gpuProfile,
            weightsRecipe: diag?.weightsRecipe,
            arenaScratchMiB: diag.map { SafeDouble($0.arenaScratchMiB) },
            visionScratchMiB: diag.map { SafeDouble($0.visionScratchMiB) },
            initMs: diag.map { SafeDouble($0.initMs) },
            mmapMs: diag.map { SafeDouble($0.mmapMs) },
            probeTwoWayRawT1: pTwo.rawProbsT1.map(SafeDouble.init),
            probeOneWayRawT1: pOne.rawProbsT1.map(SafeDouble.init),
            probeTwoWayYFR: (pTwo.probabilities ?? [:]).mapValues(SafeDouble.init),
            repeatBitEqual: pTwo.rawProbsT1 == pTwo2.rawProbsT1,
            items: results
        )
        let msg: String? = parsed.outPath.map { out in
            if let d = diag {
                return "Wrote Metal Gate output to \(out) (\(results.count) items, init=\(String(format: "%.1f", d.initMs)) ms)"
            }
            return "Wrote Swift Gate G5 output to \(out) (\(results.count) items)"
        }
        try emitEncodableJSON(output, to: parsed.outPath, summary: msg)
    }

    // MARK: - Metal Benchmark Suite

    private static func runMetalBench(backend: MetalBackend, parsed: ParsedArgs) async throws {
        let decider = backend.decider
        let stateText = "Checkout returns HTTP 500 for every customer since 09:12 UTC after deploy #4821."
        let opts = [
            H2OOptionItem(name: "payments", description: "Payments & checkout service"),
            H2OOptionItem(name: "web", description: "Marketing website"),
            H2OOptionItem(name: "support", description: "General customer FAQ"),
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

        // Image benchmarks (s448, l960x544, l1280x736)
        let imgPath = parsed.imagePath ?? resolveDefaultPath("work/fixtures/images/dev_checkout_ui.png")
        let imgBase = try H2OImageInput(url: URL(fileURLWithPath: imgPath))
        var imgBench = [String: ImageBenchDTO]()
        for b in [VisionBucket.s448, .l960x544, .l1280x736] {
            let im = H2OImageInput(rgb: imgBase.rgb, width: imgBase.width, height: imgBase.height, bucket: b)
            _ = try decider.decide(type: .choice, stateText: "", instructions: "Is there a retry button visible?", options: opts, images: [im])
            let r = try decider.decide(type: .choice, stateText: "", instructions: "Is there a retry button visible?", options: opts, images: [im])
            imgBench[b.name] = ImageBenchDTO(
                seqLen: r.seqLen,
                visionMs: SafeDouble(r.visionMs),
                backboneMs: SafeDouble(r.backboneMs),
                totalMs: SafeDouble(r.visionMs + r.backboneMs)
            )
        }

        // Shared image + PrefixSession benchmark (one-way cached prefix on 960x544 screenshot)
        let im960 = H2OImageInput(rgb: imgBase.rgb, width: imgBase.width, height: imgBase.height, bucket: .l960x544)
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

        let mem = decider.memoryUsage
        let output = BenchOutput(
            backend: "metal",
            gpuProfile: decider.profile,
            weightsRecipe: decider.weightsRecipe,
            arenaScratchMiB: SafeDouble(Double(mem.arenaScratchBytes) / 1_048_576.0),
            visionScratchMiB: SafeDouble(Double(mem.visionScratchBytes) / 1_048_576.0),
            initMs: SafeDouble(backend.initMs),
            mmapMs: SafeDouble(decider.weightsLoadSeconds * 1000.0),
            textSeqLen: cold.seqLen,
            textColdFirstMs: SafeDouble(cold.backboneMs),
            textWarmP50Ms: SafeDouble(textMs[textMs.count / 2]),
            textWarmMinMs: SafeDouble(textMs.first ?? cold.backboneMs),
            textBatch20DecisionsPerSec: SafeDouble(20.0 / batchWallS),
            textBatch20MsPerDecision: SafeDouble((batchWallS * 1000.0) / 20.0),
            images: imgBench,
            prefixSessionSetupMs: SafeDouble(session.prefixGpuMs),
            prefixFollowupP50Ms: SafeDouble(prefixMs[prefixMs.count / 2]),
            prefixBatch8DecisionsPerSec: SafeDouble(8.0 / pBatchWallS),
            prefixBatch8MsPerDecision: SafeDouble((pBatchWallS * 1000.0) / 8.0),
            box960x544WarmWallMs: SafeDouble(boxWallMs),
            boxRawText: box.rawText
        )
        try emitEncodableJSON(output, to: parsed.outPath)
    }

    // MARK: - JSON Emission & Manifest Helpers

    private static func emitEncodableJSON<T: Encodable>(_ value: T, to outPath: String?, summary: String? = nil) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try enc.encode(value)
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

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = ContinuousClock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }

    private static func parseBucketName(_ name: String?, context: String) throws -> VisionBucket? {
        guard let name = name else { return nil }
        guard let bucket = VisionBucket.byName(name) else {
            throw CLIError.invalidManifest("\(context) has unknown vision bucket '\(name)'.")
        }
        return bucket
    }

    private static func renderStateJSON(_ state: Any) throws -> String {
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
    private static func parseOptions(question: ManifestQuestion, type: H2OQuestionType, context: String) throws -> [H2OOptionItem] {
        if type == .score {
            if case .array(let list) = question.criteria, !list.isEmpty {
                return list.enumerated().map {
                    H2OOptionItem(name: String($0.offset), description: $0.element.descriptionString ?? "")
                }
            }
            throw CLIError.invalidManifest("\(context) score question missing non-empty list 'criteria'.")
        }
        if type == .noul {
            var trueDesc = PromptContract.noulDefaults.0
            var falseDesc = PromptContract.noulDefaults.1
            if case .object(let dict) = question.criteria {
                for (k, v) in dict {
                    guard let desc = v.descriptionString else { continue }
                    let lk = k.lowercased()
                    if lk == "true" || PromptContract.noulPositiveNames.contains(lk) {
                        trueDesc = desc
                    } else {
                        falseDesc = desc
                    }
                }
            }
            return [
                H2OOptionItem(name: "true", description: trueDesc),
                H2OOptionItem(name: "false", description: falseDesc),
            ]
        }
        if case .object(let dict) = question.criteria, !dict.isEmpty {
            return dict.keys.sorted().map { k in
                H2OOptionItem(name: k, description: dict[k]?.descriptionString ?? k)
            }
        }
        throw CLIError.invalidManifest("\(context) choice question missing non-empty 'criteria' object.")
    }
}
