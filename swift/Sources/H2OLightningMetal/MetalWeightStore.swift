import Darwin
import Foundation
@_exported import H2OLightningHost
import Metal

/// Zero-copy `mmap`-backed `.h2ometal` weight store mapped directly into a single unified-memory `MTLBuffer`.
public final class MetalWeightStore: @unchecked Sendable {
    public struct TensorEntry: Sendable, Codable {
        public let dtype: String
        public let shape: [Int]
        public let offset: Int
        public let bytes: Int
        public let scalesOffset: Int?
        public let scalesBytes: Int?

        enum CodingKeys: String, CodingKey {
            case dtype, shape, offset, bytes
            case scalesOffset = "scales_offset"
            case scalesBytes = "scales_bytes"
        }
    }

    public struct TextConfig: Sendable, Codable {
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let numKeyValueHeads: Int
        public let headDim: Int
        public let rotaryDim: Int
        public let rmsNormEps: Float
        public let vocabSize: Int
        public let linearConvKernelDim: Int
        public let linearKeyHeadDim: Int
        public let linearValueHeadDim: Int
        public let linearNumKeyHeads: Int
        public let linearNumValueHeads: Int
        public let layerTypes: [String]

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case rotaryDim = "rotary_dim"
            case rmsNormEps = "rms_norm_eps"
            case vocabSize = "vocab_size"
            case linearConvKernelDim = "linear_conv_kernel_dim"
            case linearKeyHeadDim = "linear_key_head_dim"
            case linearValueHeadDim = "linear_value_head_dim"
            case linearNumKeyHeads = "linear_num_key_heads"
            case linearNumValueHeads = "linear_num_value_heads"
            case layerTypes = "layer_types"
        }
    }

    public struct VisionConfig: Sendable, Codable {
        public let depth: Int
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let numHeads: Int
        public let headDim: Int
        public let outHiddenSize: Int
        public let patchSize: Int
        public let spatialMergeSize: Int
        public let temporalPatchSize: Int
        public let inChannels: Int

        enum CodingKeys: String, CodingKey {
            case depth
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHeads = "num_heads"
            case headDim = "head_dim"
            case outHiddenSize = "out_hidden_size"
            case patchSize = "patch_size"
            case spatialMergeSize = "spatial_merge_size"
            case temporalPatchSize = "temporal_patch_size"
            case inChannels = "in_channels"
        }
    }

    public struct Manifest: Sendable, Codable {
        public let format: String
        public let sourceVersion: String
        public let recipe: String
        public let groupSize: Int
        public let serveConfigSha256: String
        public let readoutVocabSize: Int
        public let readoutPaddedSize: Int
        public let readoutTokenIds: [Int]
        public let resTapLayers: [Int]
        public let textConfig: TextConfig
        public let visionConfig: VisionConfig
        public let tensors: [String: TensorEntry]

        enum CodingKeys: String, CodingKey {
            case format
            case sourceVersion = "source_version"
            case recipe
            case groupSize = "group_size"
            case serveConfigSha256 = "serve_config_sha256"
            case readoutVocabSize = "readout_vocab_size"
            case readoutPaddedSize = "readout_padded_size"
            case readoutTokenIds = "readout_token_ids"
            case resTapLayers = "res_tap_layers"
            case textConfig = "text_config"
            case visionConfig = "vision_config"
            case tensors
        }
    }

    public enum StoreError: Error, LocalizedError {
        case invalidURL(String)
        case openFailed(String, Int32)
        case fstatFailed(String, Int32)
        case notRegularFile(String)
        case mmapFailed(Int32)
        case truncatedFile(expected: Int, actual: Int)
        case exceedsMaxBufferLength(size: Int, max: Int)
        case invalidMagic(String)
        case invalidHeader(String)
        case invalidManifest(String)
        case metalBufferFailed(size: Int, max: Int)
        case missingTensor(String)

        public var errorDescription: String? {
            switch self {
            case .invalidURL(let u): return "Expected a local file URL for .h2ometal weights, got '\(u)'"
            case .openFailed(let p, let e): return "Failed to open \(p): errno=\(e)"
            case .fstatFailed(let p, let e): return "Failed to stat \(p): errno=\(e)"
            case .notRegularFile(let p): return "Weights path '\(p)' is not a regular file"
            case .mmapFailed(let e): return "mmap failed: errno=\(e)"
            case .truncatedFile(let exp, let act): return "Truncated .h2ometal file: expected at least \(exp) bytes, got \(act)"
            case .exceedsMaxBufferLength(let sz, let mx): return ".h2ometal size (\(sz) B) exceeds MTLDevice.maxBufferLength (\(mx) B)"
            case .invalidMagic(let m): return "Invalid .h2ometal magic: \(m)"
            case .invalidHeader(let s): return "Invalid .h2ometal header: \(s)"
            case .invalidManifest(let s): return "Invalid .h2ometal manifest: \(s)"
            case .metalBufferFailed(let sz, let mx): return "MTLDevice.makeBuffer(bytesNoCopy:) returned nil (size=\(sz) B, maxBufferLength=\(mx) B)"
            case .missingTensor(let k): return "Missing tensor '\(k)' in .h2ometal"
            }
        }
    }

    public static let maxHeaderBytes: UInt64 = 64 * 1024 * 1024

    public let manifest: Manifest
    public let buffer: MTLBuffer
    public let fileSize: Int
    public let loadSeconds: Double

    public init(url: URL, device: MTLDevice) throws {
        let t0 = ContinuousClock.now
        guard url.isFileURL else { throw StoreError.invalidURL(url.absoluteString) }
        let path = url.path
        let fd = open(path, O_RDONLY | O_NONBLOCK)
        if fd < 0 {
            let err = errno
            throw StoreError.openFailed(path, err)
        }
        defer { close(fd) }

        var st = stat()
        if fstat(fd, &st) != 0 {
            let err = errno
            throw StoreError.fstatFailed(path, err)
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw StoreError.notRegularFile(path)
        }
        guard st.st_size >= 32 else {
            throw StoreError.truncatedFile(expected: 32, actual: Int(max(0, st.st_size)))
        }
        guard UInt64(st.st_size) <= UInt64(Int.max) else {
            throw StoreError.invalidHeader("File size \(st.st_size) exceeds Int.max")
        }
        let size = Int(st.st_size)
        guard size <= device.maxBufferLength else {
            throw StoreError.exceedsMaxBufferLength(size: size, max: device.maxBufferLength)
        }

        // MAP_PRIVATE + PROT_READ is page-aligned and maps zero-copy directly to Apple Silicon GPU!
        // Bind munmap to MTLBuffer's deallocator so the mapping outlives MetalWeightStore if any
        // caller or in-flight GPU command buffer still retains `buffer`.
        guard let ptr = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
            let err = errno
            throw StoreError.mmapFailed(err)
        }
        var ownedByMetal = false
        defer {
            if !ownedByMetal {
                munmap(ptr, size)
            }
        }

        let magicBytes = Data(bytes: ptr, count: 8)
        let magic = String(decoding: magicBytes, as: UTF8.self)
        guard magic == "H2OMETL1" else {
            throw StoreError.invalidMagic(magic)
        }

        let headerLen = ptr.loadUnaligned(fromByteOffset: 8, as: UInt64.self)
        let dataOffset = ptr.loadUnaligned(fromByteOffset: 16, as: UInt64.self)
        let totalFileBytes = ptr.loadUnaligned(fromByteOffset: 24, as: UInt64.self)

        guard headerLen > 0, headerLen <= Self.maxHeaderBytes else {
            throw StoreError.invalidHeader("headerLen \(headerLen) out of allowed range 1...\(Self.maxHeaderBytes)")
        }
        let uSize = UInt64(size)
        guard headerLen <= uSize - 32 else {
            throw StoreError.truncatedFile(expected: Int(min(UInt64(Int.max), 32 + headerLen)), actual: size)
        }
        guard dataOffset >= 32 + headerLen, dataOffset <= uSize else {
            throw StoreError.invalidHeader("dataOffset \(dataOffset) invalid for headerLen \(headerLen) and fileSize \(size)")
        }
        guard totalFileBytes == uSize else {
            throw StoreError.truncatedFile(expected: Int(min(UInt64(Int.max), totalFileBytes)), actual: size)
        }

        let jsonData = Data(bytesNoCopy: ptr.advanced(by: 32), count: Int(headerLen), deallocator: .none)
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: jsonData)
        } catch {
            throw StoreError.invalidManifest("JSON decode failed: \(error.localizedDescription)")
        }
        try Self.validateManifest(manifest, dataOffset: Int(dataOffset), fileSize: size)

        guard let mtlBuf = device.makeBuffer(
            bytesNoCopy: ptr,
            length: size,
            options: [.storageModeShared],
            deallocator: { p, len in
                munmap(p, len)
            }
        ) else {
            throw StoreError.metalBufferFailed(size: size, max: device.maxBufferLength)
        }
        ownedByMetal = true

        self.fileSize = size
        self.manifest = manifest
        self.buffer = mtlBuf
        let d = ContinuousClock.now - t0
        self.loadSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }

    private static func validateManifest(_ m: Manifest, dataOffset: Int, fileSize: Int) throws {
        guard m.format == "H2OMETL1" else {
            throw StoreError.invalidManifest("Unsupported format '\(m.format)' (expected H2OMETL1)")
        }
        guard m.groupSize == 32 else {
            throw StoreError.invalidManifest("Unsupported group_size \(m.groupSize) (expected 32)")
        }
        guard m.textConfig.rmsNormEps.isFinite && m.textConfig.rmsNormEps > 0 else {
            throw StoreError.invalidManifest("Invalid rms_norm_eps \(m.textConfig.rmsNormEps)")
        }
        guard m.textConfig.vocabSize > 0 else {
            throw StoreError.invalidManifest("Invalid vocab_size \(m.textConfig.vocabSize)")
        }
        guard m.textConfig.numHiddenLayers > 0 && m.textConfig.numHiddenLayers == m.textConfig.layerTypes.count else {
            throw StoreError.invalidManifest("num_hidden_layers (\(m.textConfig.numHiddenLayers)) != layer_types.count (\(m.textConfig.layerTypes.count))")
        }
        guard m.visionConfig.depth >= 0 else {
            throw StoreError.invalidManifest("Invalid vision_config.depth \(m.visionConfig.depth)")
        }
        guard m.readoutVocabSize > 0, m.readoutPaddedSize >= m.readoutVocabSize else {
            throw StoreError.invalidManifest("Invalid readout sizes vocab=\(m.readoutVocabSize) padded=\(m.readoutPaddedSize)")
        }
        guard m.readoutTokenIds.count == m.readoutVocabSize else {
            throw StoreError.invalidManifest("readout_token_ids.count (\(m.readoutTokenIds.count)) != readout_vocab_size (\(m.readoutVocabSize))")
        }
        for tid in m.readoutTokenIds {
            guard tid >= 0 && tid < m.textConfig.vocabSize else {
                throw StoreError.invalidManifest("readout_token_id \(tid) out of [0, \(m.textConfig.vocabSize))")
            }
        }

        let quantizedDtypes: Set<String> = ["int8_g32", "uint4_g32", "int8_row"]
        for (name, t) in m.tensors {
            guard !t.shape.isEmpty && t.shape.allSatisfy({ $0 > 0 }) else {
                throw StoreError.invalidManifest("Tensor '\(name)' has invalid shape \(t.shape)")
            }
            guard t.offset >= dataOffset, t.bytes > 0, t.offset % 16 == 0 else {
                throw StoreError.invalidManifest("Tensor '\(name)' has invalid offset/bytes (\(t.offset)/\(t.bytes))")
            }
            let (end, ov) = t.offset.addingReportingOverflow(t.bytes)
            guard !ov && end <= fileSize else {
                throw StoreError.invalidManifest("Tensor '\(name)' range [\(t.offset), +\(t.bytes)) exceeds fileSize \(fileSize)")
            }
            if quantizedDtypes.contains(t.dtype) || t.scalesOffset != nil || t.scalesBytes != nil {
                guard let sOff = t.scalesOffset, let sBytes = t.scalesBytes,
                      sOff >= dataOffset, sBytes > 0, sOff % 16 == 0
                else {
                    throw StoreError.invalidManifest("Quantized tensor '\(name)' missing or invalid scales metadata")
                }
                let (sEnd, sOv) = sOff.addingReportingOverflow(sBytes)
                guard !sOv && sEnd <= fileSize else {
                    throw StoreError.invalidManifest("Tensor '\(name)' scales range [\(sOff), +\(sBytes)) exceeds fileSize \(fileSize)")
                }
            }
        }
    }

    public func tensor(_ name: String) throws -> TensorEntry {
        guard let t = manifest.tensors[name] else { throw StoreError.missingTensor(name) }
        return t
    }
}
