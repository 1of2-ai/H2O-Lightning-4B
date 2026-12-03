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
        case openFailed(String, Int32)
        case mmapFailed(Int32)
        case invalidMagic(String)
        case metalBufferFailed
        case missingTensor(String)

        public var errorDescription: String? {
            switch self {
            case .openFailed(let p, let e): return "Failed to open \(p): errno=\(e)"
            case .mmapFailed(let e): return "mmap failed: errno=\(e)"
            case .invalidMagic(let m): return "Invalid .h2ometal magic: \(m)"
            case .metalBufferFailed: return "MTLDevice.makeBuffer(bytesNoCopy:) returned nil"
            case .missingTensor(let k): return "Missing tensor '\(k)' in .h2ometal"
            }
        }
    }

    public let manifest: Manifest
    public let buffer: MTLBuffer
    public let fileSize: Int
    public let loadSeconds: Double

    private let mappedPtr: UnsafeMutableRawPointer

    public init(url: URL, device: MTLDevice) throws {
        let t0 = ContinuousClock.now
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw StoreError.openFailed(url.path, errno) }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else { throw StoreError.openFailed(url.path, errno) }
        let size = Int(st.st_size)

        // MAP_PRIVATE + PROT_READ is page-aligned and maps zero-copy directly to Apple Silicon GPU!
        guard let ptr = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
            throw StoreError.mmapFailed(errno)
        }

        let magicBytes = Data(bytes: ptr, count: 8)
        let magic = String(decoding: magicBytes, as: UTF8.self)
        guard magic == "H2OMETL1" else {
            munmap(ptr, size)
            throw StoreError.invalidMagic(magic)
        }

        let headerLen = ptr.load(fromByteOffset: 8, as: UInt64.self)
        let jsonData = Data(bytesNoCopy: ptr.advanced(by: 32), count: Int(headerLen), deallocator: .none)
        let manifest = try JSONDecoder().decode(Manifest.self, from: jsonData)

        guard let mtlBuf = device.makeBuffer(
            bytesNoCopy: ptr,
            length: size,
            options: [.storageModeShared],
            deallocator: nil
        ) else {
            munmap(ptr, size)
            throw StoreError.metalBufferFailed
        }

        self.mappedPtr = ptr
        self.fileSize = size
        self.manifest = manifest
        self.buffer = mtlBuf
        let d = ContinuousClock.now - t0
        self.loadSeconds = Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }

    deinit {
        munmap(mappedPtr, fileSize)
    }

    public func tensor(_ name: String) throws -> TensorEntry {
        guard let t = manifest.tensors[name] else { throw StoreError.missingTensor(name) }
        return t
    }
}
