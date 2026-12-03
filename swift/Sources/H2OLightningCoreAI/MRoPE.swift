import Foundation

/// Exact 3-plane interleaved Multimodal RoPE (T/H/W) matching Hugging Face `Qwen3_5TextRotaryEmbedding`
/// (`mrope_section = [11, 11, 10]`, `rotary_dim = 64`, `rope_theta = 1e7`).
public enum MRoPE {
    public static let rotaryDim = 64
    public static let halfRotary = 32
    public static let ropeTheta: Double = 10_000_000.0
    public static let mropeSection: (Int, Int, Int) = (11, 11, 10)

    /// Compute 3-plane positions `(posT, posH, posW)` and `nextTextPos` for 0..4 interleaved images.
    /// `mmTokenTypeIds`: 0 for text tokens, 1 for `<|image_pad|>` tokens.
    public static func computePositions(
        mmTokenTypeIds: [Int],
        imageGridsTHW: [(Int, Int, Int)] = []
    ) -> (posT: [Int], posH: [Int], posW: [Int], nextTextPos: Int) {
        let seqLen = mmTokenTypeIds.count
        var posT = [Int](repeating: 0, count: seqLen)
        var posH = [Int](repeating: 0, count: seqLen)
        var posW = [Int](repeating: 0, count: seqLen)

        var imgIdx = 0
        var curPos = 0
        var i = 0
        while i < seqLen {
            let mtype = mmTokenTypeIds[i]
            var j = i + 1
            while j < seqLen && mmTokenTypeIds[j] == mtype {
                j += 1
            }
            if mtype == 0 {
                let n = j - i
                for k in 0..<n {
                    let p = curPos + k
                    posT[i + k] = p
                    posH[i + k] = p
                    posW[i + k] = p
                }
                curPos += n
            } else {
                var k = i
                while k < j {
                    precondition(imgIdx < imageGridsTHW.count, "More image spans than imageGridsTHW")
                    let (t, ph, pw) = imageGridsTHW[imgIdx]
                    imgIdx += 1
                    let gh = ph / VisionBucket.spatialMergeSize
                    let gw = pw / VisionBucket.spatialMergeSize
                    let nTok = t * gh * gw
                    precondition(k + nTok <= j, "Image token span mismatch")
                    var idx = k
                    for ti in 0..<t {
                        for hi in 0..<gh {
                            for wi in 0..<gw {
                                posT[idx] = curPos + ti
                                posH[idx] = curPos + hi
                                posW[idx] = curPos + wi
                                idx += 1
                            }
                        }
                    }
                    curPos += max(gh, gw)
                    k += nTok
                }
            }
            i = j
        }
        return (posT, posH, posW, curPos)
    }

    /// Precompute interleaved M-RoPE `cos` and `sin` as flat Float16 `[seqLen * 64]` arrays.
    public static func computeCosSinFloat16(
        posT: [Int],
        posH: [Int],
        posW: [Int]
    ) -> (cos: [Float16], sin: [Float16]) {
        let seqLen = posT.count
        precondition(posH.count == seqLen && posW.count == seqLen)

        // Exact FP32 inv_freq matching PyTorch: 1.0 / (theta ** (arange(0, 64, 2) / 64))
        var invFreq = [Float](repeating: 0, count: halfRotary)
        for f in 0..<halfRotary {
            let expVal = Float(2 * f) / Float(rotaryDim)
            invFreq[f] = Float(1.0 / pow(ropeTheta, Double(expVal)))
        }

        // Precompute which plane (0=T, 1=H, 2=W) supplies each of the 32 frequency slots:
        // Interleaved [T, H, W, T, H, W, ... T, T] for sections (11, 11, 10)
        var planeForSlot = [Int](repeating: 0, count: halfRotary)
        for f in stride(from: 1, to: mropeSection.1 * 3, by: 3) where f < halfRotary {
            planeForSlot[f] = 1
        }
        for f in stride(from: 2, to: mropeSection.2 * 3, by: 3) where f < halfRotary {
            planeForSlot[f] = 2
        }

        var cosOut = [Float16](repeating: 1, count: seqLen * rotaryDim)
        var sinOut = [Float16](repeating: 0, count: seqLen * rotaryDim)

        for s in 0..<seqLen {
            let pt = Float(posT[s])
            let ph = Float(posH[s])
            let pw = Float(posW[s])
            let base = s * rotaryDim
            for f in 0..<halfRotary {
                let p: Float
                switch planeForSlot[f] {
                case 1: p = ph
                case 2: p = pw
                default: p = pt
                }
                let angle = p * invFreq[f]
                let c = Float16(cosf(angle))
                let sn = Float16(sinf(angle))
                cosOut[base + f] = c
                cosOut[base + halfRotary + f] = c
                sinOut[base + f] = sn
                sinOut[base + halfRotary + f] = sn
            }
        }
        return (cosOut, sinOut)
    }

    /// Convenience for a single pure-text decode step at position `textPos`.
    public static func singleTextStepCosSinFloat16(textPos: Int) -> (cos: [Float16], sin: [Float16]) {
        computeCosSinFloat16(posT: [textPos], posH: [textPos], posW: [textPos])
    }
}
