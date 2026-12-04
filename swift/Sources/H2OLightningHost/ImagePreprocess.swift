import CoreGraphics
import Foundation
import ImageIO

/// Fixed aspect-ratio vision tile bucket for Qwen3.5 / H2O-Lightning-4B (patch=16, merge=2, stride=32).
public struct VisionBucket: Sendable, Hashable, Codable {
    public let name: String
    public let width: Int
    public let height: Int

    public static let patchSize = 16
    public static let spatialMergeSize = 2
    public static let temporalPatchSize = 2

    public init(name: String, width: Int, height: Int) {
        precondition(width % 32 == 0 && height % 32 == 0)
        self.name = name
        self.width = width
        self.height = height
    }

    public var gridH: Int { height / 32 }
    public var gridW: Int { width / 32 }
    public var patchH: Int { height / 16 }
    public var patchW: Int { width / 16 }
    public var numPatches: Int { patchH * patchW }
    public var numTokens: Int { gridH * gridW }
    public var aspect: Double { Double(width) / Double(height) }
    public var gridTHW: (Int, Int, Int) { (1, patchH, patchW) }
    public var entrypointName: String { "encode_\(name)" }

    public static let s448 = VisionBucket(name: "s448", width: 448, height: 448)
    public static let l960x544 = VisionBucket(name: "l960x544", width: 960, height: 544)
    public static let p544x960 = VisionBucket(name: "p544x960", width: 544, height: 960)
    public static let s896 = VisionBucket(name: "s896", width: 896, height: 896)
    public static let l1280x736 = VisionBucket(name: "l1280x736", width: 1280, height: 736)
    public static let p736x1280 = VisionBucket(name: "p736x1280", width: 736, height: 1280)

    public static let allBuckets: [VisionBucket] = [
        .s448, .l960x544, .p544x960, .s896, .l1280x736, .p736x1280
    ]
    public static let baseBucketNames: Set<String> = ["s448", "l960x544", "p544x960", "s896"]

    public static func byName(_ name: String) -> VisionBucket? {
        allBuckets.first { $0.name == name }
    }

    public static func validated(_ bucket: VisionBucket) -> VisionBucket? {
        allBuckets.first { $0 == bucket }
    }

    public static func select(
        width: Int,
        height: Int,
        available: [VisionBucket] = VisionBucket.allBuckets,
        maxTokens: Int = 920,
        preferHighRes: Bool = false
    ) -> VisionBucket {
        var cands = available.filter { $0.numTokens <= maxTokens }
        if cands.isEmpty {
            cands = [available.min(by: { $0.numTokens < $1.numTokens }) ?? .s448]
        }
        if !preferHighRes {
            let base = cands.filter { baseBucketNames.contains($0.name) }
            if !base.isEmpty { cands = base }
        }
        let imgAspect = Double(max(width, 1)) / Double(max(height, 1))
        let imgArea = width * height

        if preferHighRes {
            let errs = cands.map { b -> (VisionBucket, Double) in
                (b, max(imgAspect / b.aspect, b.aspect / imgAspect))
            }
            let minErr = errs.map(\.1).min() ?? 1.0
            let nearBest = errs.filter { $0.1 <= minErr * 1.05 }
            return nearBest.min { lhs, rhs in
                if lhs.0.numTokens != rhs.0.numTokens { return lhs.0.numTokens > rhs.0.numTokens }
                return lhs.1 < rhs.1
            }?.0 ?? .s448
        }

        func score(_ b: VisionBucket) -> (Double, Double) {
            let aspectErr = max(imgAspect / b.aspect, b.aspect / imgAspect)
            let roundedErr = (aspectErr * 100.0).rounded() / 100.0
            var sizePen = (b.width * b.height >= min(imgArea, 448 * 448)) ? 0.0 : 0.25
            if b.name == "s896" && imgArea <= 512 * 512 {
                sizePen += 0.15
            }
            return (roundedErr + sizePen, Double(abs(b.width * b.height - min(imgArea, 1_638_400))))
        }

        return cands.min { score($0) < score($1) } ?? .s448
    }
}

/// Bit-exact Swift mirror of Pillow `Resample.c` 22-bit fixed-point BICUBIC resizer
/// and Qwen3.5 merge-block-major patch packer (`[4*Gh*Gw, 1536]` Float32).
public enum ImagePreprocess {
    public enum ImageError: Error, LocalizedError {
        case cannotLoadImage(String)
        case cannotExtractRGB

        public var errorDescription: String? {
            switch self {
            case .cannotLoadImage(let p): return "Failed to load image at \(p)"
            case .cannotExtractRGB: return "Failed to extract RGBA/RGB pixels from CGImage"
            }
        }
    }

    @inline(__always)
    private static func bicubicFilter(_ xIn: Double) -> Double {
        let x = abs(xIn)
        if x < 1.0 {
            return ((1.5 * x - 2.5) * x) * x + 1.0
        }
        if x < 2.0 {
            return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
        }
        return 0.0
    }

    public struct CoeffTable: Sendable {
        public let xmins: [Int]
        public let counts: [Int]
        public let ksize: Int
        public let coeffs: [Int32] // [outSize * ksize]
    }

    public static func precomputeCoeffs(inSize: Int, outSize: Int) -> CoeffTable {
        let scale = Double(inSize) / Double(outSize)
        let fscale = max(scale, 1.0)
        let support = 2.0 * fscale
        let ksize = Int(ceil(support)) * 2 + 1
        var xmins = [Int](repeating: 0, count: outSize)
        var counts = [Int](repeating: 0, count: outSize)
        var coeffs = [Int32](repeating: 0, count: outSize * ksize)
        let scaleFixed = Double(1 << 22)

        var ww = [Double](repeating: 0, count: ksize)
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            let xmin = max(Int(floor(center - support + 0.5)), 0)
            let xmax = min(Int(floor(center + support + 0.5)), inSize)
            let count = xmax - xmin
            xmins[xx] = xmin
            counts[xx] = count
            var ss = 0.0
            for i in 0..<count {
                let w = bicubicFilter((Double(i + xmin) - center + 0.5) / fscale)
                ww[i] = w
                ss += w
            }
            let base = xx * ksize
            for i in 0..<count {
                let v = ss != 0.0 ? (ww[i] / ss) : 0.0
                if v >= 0.0 {
                    coeffs[base + i] = Int32((v * scaleFixed).rounded(.toNearestOrEven))
                } else {
                    coeffs[base + i] = -Int32((-v * scaleFixed).rounded(.toNearestOrEven))
                }
            }
        }
        return CoeffTable(xmins: xmins, counts: counts, ksize: ksize, coeffs: coeffs)
    }

    /// Resize interleaved uint8 RGB `[inH * inW * 3]` to `[outH * outW * 3]` bit-exact with Pillow BICUBIC.
    public static func resizeBicubicPillowExact(
        rgb: [UInt8],
        inWidth: Int,
        inHeight: Int,
        outWidth: Int,
        outHeight: Int
    ) -> [UInt8] {
        precondition(rgb.count == inWidth * inHeight * 3)
        let half: Int64 = 1 << 21

        // Horizontal pass -> uint8 [inHeight, outWidth, 3]
        let inter: [UInt8]
        if inWidth != outWidth {
            let h = precomputeCoeffs(inSize: inWidth, outSize: outWidth)
            var buf = [UInt8](repeating: 0, count: inHeight * outWidth * 3)
            rgb.withUnsafeBufferPointer { srcPtr in
                buf.withUnsafeMutableBufferPointer { dstPtr in
                    for yy in 0..<inHeight {
                        let srcRow = yy * inWidth * 3
                        let dstRow = yy * outWidth * 3
                        for xx in 0..<outWidth {
                            let xmin = h.xmins[xx]
                            let cnt = h.counts[xx]
                            let cBase = xx * h.ksize
                            var rAcc: Int64 = half
                            var gAcc: Int64 = half
                            var bAcc: Int64 = half
                            for i in 0..<cnt {
                                let w = Int64(h.coeffs[cBase + i])
                                let p = srcRow + (xmin + i) * 3
                                rAcc &+= Int64(srcPtr[p]) &* w
                                gAcc &+= Int64(srcPtr[p + 1]) &* w
                                bAcc &+= Int64(srcPtr[p + 2]) &* w
                            }
                            let d = dstRow + xx * 3
                            dstPtr[d] = UInt8(clamping: rAcc >> 22)
                            dstPtr[d + 1] = UInt8(clamping: gAcc >> 22)
                            dstPtr[d + 2] = UInt8(clamping: bAcc >> 22)
                        }
                    }
                }
            }
            inter = buf
        } else {
            inter = rgb
        }

        // Vertical pass -> uint8 [outHeight, outWidth, 3]
        if inHeight != outHeight {
            let v = precomputeCoeffs(inSize: inHeight, outSize: outWidth == inWidth ? outHeight : outHeight)
            var out = [UInt8](repeating: 0, count: outHeight * outWidth * 3)
            inter.withUnsafeBufferPointer { srcPtr in
                out.withUnsafeMutableBufferPointer { dstPtr in
                    let rowStride = outWidth * 3
                    for yy in 0..<outHeight {
                        let ymin = v.xmins[yy]
                        let cnt = v.counts[yy]
                        let cBase = yy * v.ksize
                        let dstRow = yy * rowStride
                        for xx in 0..<outWidth {
                            let xOff = xx * 3
                            var rAcc: Int64 = half
                            var gAcc: Int64 = half
                            var bAcc: Int64 = half
                            for i in 0..<cnt {
                                let w = Int64(v.coeffs[cBase + i])
                                let p = (ymin + i) * rowStride + xOff
                                rAcc &+= Int64(srcPtr[p]) &* w
                                gAcc &+= Int64(srcPtr[p + 1]) &* w
                                bAcc &+= Int64(srcPtr[p + 2]) &* w
                            }
                            let d = dstRow + xOff
                            dstPtr[d] = UInt8(clamping: rAcc >> 22)
                            dstPtr[d + 1] = UInt8(clamping: gAcc >> 22)
                            dstPtr[d + 2] = UInt8(clamping: bAcc >> 22)
                        }
                    }
                }
            }
            return out
        }
        return inter
    }

    /// Decode an image file (PNG/JPEG/WebP/HEIC) into interleaved uint8 sRGB `(pixels, width, height)`
    /// honoring EXIF orientation and preserving un-premultiplied RGB on transparent PNGs.
    public static func loadRGB(from url: URL) throws -> (rgb: [UInt8], width: Int, height: Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil)
        else {
            throw ImageError.cannotLoadImage(url.path)
        }
        var orientation: UInt32 = 1
        if let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
           let raw = props[kCGImagePropertyOrientation] as? NSNumber {
            orientation = raw.uint32Value
        }
        return try extractRGB(from: cgImage, orientation: orientation)
    }

    public static func extractRGB(from cgImage: CGImage, orientation: UInt32 = 1) throws -> (rgb: [UInt8], width: Int, height: Int) {
        let srcW = cgImage.width
        let srcH = cgImage.height
        guard srcW > 0, srcH > 0 else {
            throw ImageError.cannotExtractRGB
        }
        let swapped = (orientation >= 5 && orientation <= 8)
        let w = swapped ? srcH : srcW
        let h = swapped ? srcW : srcH

        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw ImageError.cannotExtractRGB
        }
        let hasAlpha: Bool
        switch cgImage.alphaInfo {
        case .none, .noneSkipFirst, .noneSkipLast:
            hasAlpha = false
        default:
            hasAlpha = true
        }
        let alphaMode: CGImageAlphaInfo = hasAlpha ? .premultipliedLast : .noneSkipLast
        let bitmapInfo = alphaMode.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        guard let ctx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw ImageError.cannotExtractRGB
        }
        ctx.interpolationQuality = .none
        let wf = CGFloat(w)
        let hf = CGFloat(h)
        var transform = CGAffineTransform.identity
        switch orientation {
        case 2: // flip horizontal: (w - x, y)
            transform = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: wf, ty: 0)
        case 3: // rotate 180: (w - x, h - y)
            transform = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: wf, ty: hf)
        case 4: // flip vertical: (x, h - y)
            transform = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: hf)
        case 5: // transpose: (w - y, h - x)
            transform = CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: wf, ty: hf)
        case 6: // rotate 90 CW: (y, h - x)
            transform = CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: hf)
        case 7: // transverse: (y, x)
            transform = CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
        case 8: // rotate 90 CCW: (w - y, x)
            transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: wf, ty: 0)
        default:
            break
        }
        ctx.concatenate(transform)
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: srcW, height: srcH))

        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        if hasAlpha {
            for i in 0..<(w * h) {
                let a = Int(rgba[i * 4 + 3])
                if a == 255 || a == 0 {
                    rgb[i * 3] = rgba[i * 4]
                    rgb[i * 3 + 1] = rgba[i * 4 + 1]
                    rgb[i * 3 + 2] = rgba[i * 4 + 2]
                } else {
                    rgb[i * 3] = UInt8(min(255, (Int(rgba[i * 4]) * 255 + a / 2) / a))
                    rgb[i * 3 + 1] = UInt8(min(255, (Int(rgba[i * 4 + 1]) * 255 + a / 2) / a))
                    rgb[i * 3 + 2] = UInt8(min(255, (Int(rgba[i * 4 + 2]) * 255 + a / 2) / a))
                }
            }
        } else {
            for i in 0..<(w * h) {
                rgb[i * 3] = rgba[i * 4]
                rgb[i * 3 + 1] = rgba[i * 4 + 1]
                rgb[i * 3 + 2] = rgba[i * 4 + 2]
            }
        }
        return (rgb, w, h)
    }

    /// Resize RGB image and pack Qwen3.5 merge-block-major Float32 patches `[numPatches * 1536]`.
    public static func preprocessToPatches(
        rgb: [UInt8],
        inWidth: Int,
        inHeight: Int,
        bucket: VisionBucket
    ) -> [Float] {
        let resized = resizeBicubicPillowExact(
            rgb: rgb,
            inWidth: inWidth,
            inHeight: inHeight,
            outWidth: bucket.width,
            outHeight: bucket.height
        )
        let gh = bucket.gridH
        let gw = bucket.gridW
        let ms = VisionBucket.spatialMergeSize // 2
        let ps = VisionBucket.patchSize        // 16
        let tp = VisionBucket.temporalPatchSize // 2
        let patchDim = 3 * tp * ps * ps         // 1536
        var out = [Float](repeating: 0, count: bucket.numPatches * patchDim)
        let inv255: Float = 1.0 / 255.0

        // Order: (gh, gw, ms_h, ms_w, C=3, tp=2, ps_h=16, ps_w=16)
        var patchIdx = 0
        for bh in 0..<gh {
            for bw in 0..<gw {
                for mh in 0..<ms {
                    for mw in 0..<ms {
                        let baseOut = patchIdx * patchDim
                        let y0 = (bh * ms + mh) * ps
                        let x0 = (bw * ms + mw) * ps
                        for c in 0..<3 {
                            // Both temporal frames are identical copies of the still image
                            let cBase0 = baseOut + (c * tp + 0) * (ps * ps)
                            let cBase1 = baseOut + (c * tp + 1) * (ps * ps)
                            for py in 0..<ps {
                                let rowStart = ((y0 + py) * bucket.width + x0) * 3 + c
                                let dstRow0 = cBase0 + py * ps
                                let dstRow1 = cBase1 + py * ps
                                for px in 0..<ps {
                                    let val = (Float(resized[rowStart + px * 3]) * inv255 - 0.5) * 2.0
                                    out[dstRow0 + px] = val
                                    out[dstRow1 + px] = val
                                }
                            }
                        }
                        patchIdx += 1
                    }
                }
            }
        }
        return out
    }
}
