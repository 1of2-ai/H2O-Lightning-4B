# H2O-Lightning-4B (`v2.0.3`) — Native Metal 4 / MPP & Core AI Engine (macOS 27.2+)

Bare-metal **Swift 6.4 + Metal 4.0 / `MetalPerformancePrimitives` (`MPP`)** inference engine (`H2OLightningMetal`) and reference Apple Core AI port (`H2OLightningCoreAI`) for **[h2oai/H2O-Lightning-4B](https://huggingface.co/h2oai/H2O-Lightning-4B) (`v2.0.3`, Apache-2.0)** with 100% `/v1/systemone` contract parity on Apple Silicon Macs (M1–M6+, macOS 27.2+).

## Measured Performance — Pure Metal 4 (`H2OLightningMetal`) vs Apple Core AI (M4 Max, 40-Core GPU)

| Metric / Workload | Apple Core AI (`.aimodel`) | Pure Metal 4 (`H2OLightningMetal`) | Speedup |
|---|---:|---:|---:|
| **Cold Start (Init / Weight Load)** | 15–53 s | **0.56–0.60 s** (`mmap`: **2–21 ms**) | **25–90× faster** |
| **Full 22-Item Gate Suite + Probe (Cold)** | 144.95 s | **11.95 s** | **12.1× faster** |
| **Text `S = 93` (warm)** | ~165 ms | **64.4 ms** | **2.56× faster** |
| **Text `S = 109` (warm p50)** | 165.4 ms (`6.0 dec/s`) | **80.3 ms** (`12.5 dec/s`) | **2.06× faster** |
| **Packed Batch Text (`20× S = 109`, `decideBatch`)** | 165.4 ms/dec (`6.0 dec/s`) | **65.6 ms/dec** (**15.25 dec/s**) | **2.52× faster** |
| **Cached Prefix Follow-Up (`PrefixSession`, `S ≈ 40`)** | N/A | **43.6 ms** (`22.9 dec/s`) | **NEW** |
| **Packed Prefix Batch (`8×` Qs on cached `960×544` image)** | N/A (`~4,966 ms` uncached) | **26.7 ms/dec** (**37.48 dec/s**) | **23× vs Core AI** |
| **Image `s448` (`S = 281`, total)** | 409.5 ms (`70–127` vis) | **221.4 ms** (`48.3` vis + `173.2` bb) | **1.85× faster** |
| **Image `l960x544` (`S = 595`, total)** | 620.8 ms (`182–253` vis) | **477.5 ms** (`130.8` vis + `346.7` bb) | **1.30× faster** |
| **Image `l1280x736` (`S = 1005`, total)** | ~1,150 ms (`650+` vis) | **866.2 ms** (`289.7` vis + `576.5` bb) | **1.33× faster** |
| **`Box` Localization (`960×544`, warm wall)** | 1,910 ms | **1,077.1 ms** (absent: `624.7 ms`) | **1.77× faster** |
| **Sustained End-to-End Backbone FLOP Rate** | — | **12.7–13.3 TFLOPS** (`92–96%` of `MPSMatrixMultiplication`) | Hardware floor |

## Engine Architecture (`H2OLightningMetal`)

- **Zero-Copy `mmap` Binary Archive (`h2o_lightning_4b_q4q8.h2ometal`, `4.075 GiB`):** Single 16 KB page-aligned `H2OMETL1` archive (`684` 256-byte-aligned tensors) mapped via `makeBuffer(bytesNoCopy:)` in **~2–20 ms**, with pre-fused `gdn.qkvz`, `gdn.ab`, `attn.qgkv`, pre-baked `1 + w` RMSNorm weights, and precomputed 6-bucket bilinear pos/rotary tables.
- **Hardware-Native Affine Quantization (`affine_q4_q8_g32`):** `128×` symmetric `int8_g32` on all Gated DeltaNet / Full-Attention projections, boundary MLPs (`0, 1, 30, 31`), and sensitive `mlp.down_proj` layers; `72×` asymmetric `uint4_g32` on bulk MLPs; `49×` FP16 on `in_proj_a`/`in_proj_b` + padded `readout_lm_head`; per-row `int8` embeddings. Tighter BF16 calibration parity than Core AI (`heldout` mean `raw_dp = 0.0036` vs `0.0144`).
- **Custom Precompiled Metal 4.0 + `MPP` Shaders (`H2OLightningShaders.metallib`, zero runtime compilation):**
  - **Adaptive Quantized MPP MatMuls (`QuantMatMul.metal`):** `BM ∈ {16, 32, 64}, BN=64, BK=64` FP32-accumulating `mpp::tensor_ops::matmul2d` kernels with fused single-barrier SwiGLU (`bGate` + `bUp`), narrow `16×16` MPP for `GDN ab`, and bandwidth-saturated vectorized `qmv` (`480 GB/s`, 88% of M4 Max peak) for `M ≤ 4` / `Box` decode.
  - **Chunked WY Parallel FP32-MMA Gated DeltaNet (`GatedDeltaNet.metal`):** Full-FP32 `simdgroup_matrix<float, 8, 8>` chunked WY (`C=64`) with parallel 16×16 block triangular inversion, single-pass causal `QK`, register-resident `S` state, read-only cache mode (`useCache = 2`) for zero-blit `PrefixSession`, and dedicated `S=1` `gdn_step_decode` (`maxOutErr = 2.79e-09` vs exact serial recurrence).
  - **Metal 4 MPP FlashAttention-2 (`FlashAttention.metal`):** `32×64` cooperative-tensor FlashAttention-2 with in-register `exp2` online softmax and head-major KV layout for both Backbone (`D=256`, GQA 4:1, bidirectional & causal) and 24-block ViT (`D=64`, 8 KB shared memory), plus coalesced split-K `flash_attn_decode_gqa` for `S=1` decode & Layer-31 last-token pruning.
  - **Single-Command-Buffer GPU Vision (`MetalVisionEncoder.swift`):** Bit-exact GPU Pillow 22-bit fixed-point BICUBIC resize + merge-block packing + 24-block ViT with FP16 MPP GEMMs, direct FP16 GELU epilogues, and FP32 residuals/LayerNorm returning a reusable GPU-resident `EncodedImageBuffer` across all 6 buckets (`s448`, `l960x544`, `p544x960`, `s896`, `l1280x736`, `p736x1280`).
- **Full H2O `v2.0.3` Serving Contract Parity (`H2OLightningHost`):** Two-way bidirectional attention, `Y_FR` residual-stream calibrator (`calhead_4b_yfr.npz`, MD5-verified), `choice` (up to 255 `wide_labels`), `noul` (`noul_floor = 0.801`), `score`, `idk.cutoff = 0.80`, all 33 control-token escapes, up to 4 interleaved images, 3-plane interleaved M-RoPE (`[11, 11, 10]`, `θ = 1e7`), and `Box` constrained JSON decode (`box_ctx = 4096`) with Platt calibration + two-way `present`.

## Verified Gate Summary (M4 Max, macOS 27.2.1, Xcode 27.2)

| Gate | Scope | Pure Metal 4 (`H2OLightningMetal`) | Core AI Reference (`H2OLightningCoreAI`) | Receipt |
|---|---|---|---|---|
| **M0 / M1** | Affine quant + 16 Swift kernel/host/batch unit tests | **16/16 Swift PASS** (`GDN 2.79e-9`, `FA2 1.1e-5`, Pillow BICUBIC `0.000`, `PrefixSession 7.75e-5`, packed batch `0.00e+00`) | 8/8 pytest + 6/6 Swift Host PASS | `work/gate_m0_affine_q4q8.json` |
| **G1 / M-G1** | 6-bucket Vision Tower vs HF FP32 | Worst img cos **`0.999980`**, worst row **`0.9972`**, `48.3 ms` (`s448`) / `130.8 ms` (`960×544`) / `289.7 ms` (`1280×736`) | Worst img cos `1.000000`, `70–127` / `182–253` / `650` ms | `receipts/gate_metal_vision_g1.json` |
| **G2 / M-G2** | Official H2O two-way startup probe | `sep = 0.2270`, **`drift_raw = 0.0158`**, **`drift_yfr = 0.0167`**, `repeat_bit_equal = true` | `sep = 0.2067`, `drift_raw = 0.0187`, `drift_yfr = 0.0265` | `receipts/gate_metal_all.json` |
| **G3 / M-G3 (`dev`)** | 10 text + 16:9/9:16 + 4-image + 2,681-tok + IDK + escape | **`10/10`** argmax, mean `raw_dp = 0.0058`, mean `yfr_dp = 0.0057` | `10/10` argmax, mean `raw_dp = 0.0072` | `receipts/gate_metal_all.json` |
| **G3 / M-G3 (`heldout`)** | 7 untouched held-out text + single/multi-image items | **`7/7`** argmax, mean **`raw_dp = 0.0036`**, mean **`yfr_dp = 0.0026`** | `7/7` argmax, mean `raw_dp = 0.0144` | `receipts/gate_metal_all.json` |
| **G4 / M-G4 (`Box`)** | 5 localization items (`dev` + `heldout`, incl. absent) | **`5/5`** valid JSON, GT IoU **`0.968` (`dev`) / `0.965` (`heldout`)**, absent `present = 0.043` (BF16 `0.034`), **`1.08 s`** | `5/5` valid JSON, GT IoU `0.968` / `0.977`, `1.91 s` | `receipts/gate_metal_all.json` |
| **G5 / M-G5** | End-to-end Swift 6.4 CLI + latency & throughput bench | **`11.95 s`** all 22 items, **`80.3 ms`** text, **`15.25 dec/s`** batch, **`37.48 dec/s`** prefix batch | `144.95 s` all 22 items, `165.4 ms` text | `receipts/bench_metal.json` |

## Quick Usage (Swift 6.4, Pure Metal 4, macOS 27.2+)

```swift
import H2OLightningMetal

// Zero-copy mmap load (~2-20 ms) + precompiled .metallib (<10 ms)
let decider = try H2OMetalDecider(bundleDir: metalBundleDir)

// 1. Two-way text decision (~64-80 ms warm on M4 Max)
let result = try decider.decide(
    type: .choice,
    stateText: "Checkout returns HTTP 500 for every customer since 09:12 UTC.",
    instructions: "Which team owns this incident?",
    options: [
        .init(name: "payments", description: "Payments & checkout service"),
        .init(name: "web", description: "Marketing website"),
        .init(name: "support", description: "General customer FAQ"),
    ]
)

// 2. Shared GPU vision buffer + PrefixSession + packed multi-question batching (~26.7 ms/question!)
let img = try H2OMetalDecider.ImageInput(url: screenshotURL)
let encoded = try decider.encodeImage(img, preferHighRes: false)
let session = try decider.makePrefixSession(stateText: "", encodedImages: [encoded])
let answers = try decider.decideWithPrefixBatch(session: session, questions: [
    .init(type: .noul, instructions: "An error banner is visible.", options: [.init(name: "true", description: "the statement holds"), .init(name: "false", description: "it does not")]),
    .init(type: .noul, instructions: "A retry button is enabled.", options: [.init(name: "true", description: "the statement holds"), .init(name: "false", description: "it does not")]),
])

// 3. Reusing the exact same GPU-resident `encoded` image buffer for Box localization (0 ms vision cost!)
let box = try decider.localizeBox(instructions: "the blue Retry Payment button", encodedImage: encoded)
```

## Build, Test & Benchmark CLI

```bash
# Recompile Metal 4.0 + MPP shader library (only needed after editing .metal files)
cd swift && ./build_metallib.sh

# Run all 16 Swift unit/kernel/parity tests
swift test

# Build release CLI and run M4 Max latency & throughput benchmarks
swift build -c release
.build/release/h2o-lightning-cli bench \
  --backend metal \
  --model-dir ../models/h2o-lightning-4b-v2.0.3 \
  --weights ../exports/metal/h2o_lightning_4b_q4q8.h2ometal \
  --image ../work/fixtures/images/dev_checkout_ui.png
```

## Repository Layout

- `swift/Sources/H2OLightningHost/` — Shared zero-dependency Swift host modules (`Qwen35Tokenizer`, `PromptContract`, `MRoPE`, `VisionBucket`, `ImagePreprocess`, `YFRCalibrator`, `BoxJSONGrammarFSM`).
- `swift/Sources/H2OLightningMetal/` — Bare-metal Metal 4 + MPP inference engine (`MetalWeightStore`, `MetalPipelineLibrary`, `MetalScratchArena`, `MetalVisionEncoder`, `H2OMetalDecider`), precompiled `Resources/H2OLightningShaders.metallib`, and MSL kernels (`Shaders/{QuantMatMul,GatedDeltaNet,FlashAttention,NormAndPreprocess}.metal`).
- `swift/Sources/H2OLightningCoreAI/` — Sibling Apple Core AI reference SDK (`H2ODecider`, universal portable `.aimodel`).
- `swift/Sources/H2OLightningCLI/` — Unified CLI supporting `--backend metal|coreai` for `probe`, `gate-g5`, and `bench`.
- `scripts/pack_metal_weights.py` & `scripts/package_release.py` — Packs `h2o_lightning_4b_q4q8.h2ometal` and assembles `exports/release/H2O-Lightning-4B-{Metal,CoreAI}-v2.0.3/` bundles with SHA256SUMS.
- `gates/` & `receipts/` — Authoritative BF16/FP32 oracle, affine quant gate (`quant_affine_eval.py`), end-to-end Metal gate (`gate_metal_all.py`), and JSON verification receipts.

## License

Apache-2.0, matching upstream `h2oai/H2O-Lightning-4B` (`v2.0.3`). Upstream `LICENSE` and `NOTICE` are preserved verbatim in both release bundles.
