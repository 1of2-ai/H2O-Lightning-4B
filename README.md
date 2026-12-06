# H2O-Lightning-4B (`v2.0.3`) — Native Metal 4 / MPP & Core AI Engine (macOS 26.2+)

Bare-metal **Swift 6.4 + Metal 4.0 / `MetalPerformancePrimitives` (`MPP`)** inference engine (`H2OLightningMetal`, **macOS 26.2+** across **M1–M6+**) and reference Apple Core AI port (`H2OLightningCoreAI`, macOS 27.0+) for **[h2oai/H2O-Lightning-4B](https://huggingface.co/h2oai/H2O-Lightning-4B) (`v2.0.3`, Apache-2.0)** with 100% `/v1/systemone` contract parity.

## Measured Performance — Pure Metal 4 (`H2OLightningMetal`) vs Apple Core AI (M4 Max, 40-Core GPU)

| Metric / Workload | Apple Core AI (`.aimodel`) | Metal Standard (`q4q8`, `2.85 GiB` active) | Metal Compact (`q4_compact`, `2.17 GiB` active) | Speedup vs Core AI |
|---|---:|---:|---:|---:|
| **Cold Start (Init / Weight Load)** | 15–53 s | **579 ms** (`mmap`: **2–10 ms**) | **606 ms** (`mmap`: **2.1 ms**) | **25–90× faster** |
| **Full 22-Item Gate Suite + Probe (Cold)** | 144.95 s | **12.08 s** | **12.90 s** | **11.2–12.0× faster** |
| **Text `S = 93` (warm)** | ~165 ms | **64.2 ms** | **63.9 ms** | **2.58× faster** |
| **Text `S = 109` (warm p50)** | 165.4 ms (`6.0 dec/s`) | **80.6 ms** (`12.4 dec/s`) | **81.9 ms** (`12.2 dec/s`) | **2.05× faster** |
| **Packed Batch Text (`20× S = 109`, `decideBatch`)** | 165.4 ms/dec (`6.0 dec/s`) | **63.0 ms/dec** (**15.86 dec/s**) | **63.3 ms/dec** (**15.79 dec/s**) | **2.62× faster** |
| **Cached Prefix Follow-Up (`PrefixSession`, `S ≈ 40`)** | N/A | **43.3 ms** (`23.1 dec/s`) | **42.2 ms** (`23.7 dec/s`) | **NEW** |
| **Packed Prefix Batch (`8×` Qs on cached `960×544` image)** | N/A (`~4,966 ms` uncached) | **26.4 ms/dec** (**37.94 dec/s**) | **25.9 ms/dec** (**38.62 dec/s**) | **23× vs Core AI** |
| **Image `s448` (`S = 281`, total)** | 409.5 ms (`70–127` vis) | **220.1 ms** (`48.0` vis + `172.1` bb) | **226.7 ms** (`49.5` vis + `177.2` bb) | **1.86× faster** |
| **Image `l960x544` (`S = 595`, total)** | 620.8 ms (`182–253` vis) | **479.3 ms** (`130.6` vis + `348.7` bb) | **486.4 ms** (`131.7` vis + `354.7` bb) | **1.30× faster** |
| **Image `l1280x736` (`S = 1005`, total)** | ~1,150 ms (`650+` vis) | **851.9 ms** (`289.1` vis + `562.7` bb) | **928.1 ms** (`297.7` vis + `630.5` bb) | **1.35× faster** |
| **`Box` Localization (`960×544`, warm wall)** | 1,910 ms | **1,070.6 ms** (absent: `621.1 ms`) | **1,037.5 ms** (absent: `591.5 ms`) | **1.84× faster** |
| **Text-Only Scratch RAM (`S=512` / `S=1024`)** | — | **64.5 MiB** (8 GB Mac) / **128.4 MiB** (16 GB+) | **64.5 MiB** (8 GB Mac) / **128.4 MiB** (16 GB+) | **17.4× smaller** vs unaliased |

## Cross-Chip Apple Silicon Architecture (M1–M6+, macOS 26.2+)

`H2OLightningMetal` compiles a single precompiled `.metallib` (`-std=metal4.0 -mmacosx-version-min=26.2`, verified offline via `metal-tt` across `applegpu_g13s` M1 through `applegpu_g18g` M6) and auto-profiles the active GPU at runtime via `MetalDeviceProfile`:

- **Memory Diet for 8 GB & 16 GB Macs:** Single 256B-aligned aliased GPU scratch workspace (`MetalScratchArena`) + lazy `PrefixSession`/`Box` stateful caches (`177.5 MiB` deferred until first stateful call) + lazy bucket-sized `MetalVisionEncoder` scratch (`0 MiB` for text-only, `95.2 MiB` peak at `l1280x736` after FP16 ViT QKV aliasing). Total resident footprint on an 8 GB MacBook Air with `q4_compact` is **~2.26 GiB** (`2.174 GiB` active backbone + `64.5 MiB` scratch + demand-paged embeddings).
- **Universal GDN 2× Occupancy & Split-K Decode:** `gdn_chunk_recurrence` uses **exact `16,384 B` (16.0 KB)** static threadgroup memory — doubling threadgroup occupancy on every 32 KB Apple GPU (M1–M6). Split-K GQA decode (`splitK = 1 / 2 / 4 / 8` for Base / Pro / Max / Ultra) saturates wide GPUs during `Box` decode and Layer-31 pruning.
- **M1 / M2 (`Apple7` / `Apple8`, static register file):** Automatically dispatches 2-half `flash_attn2_backbone_lowreg` (50% accumulator register footprint, bit-exact `0.00e+00`) and caps fused SwiGLU at `BM ≤ 32` to prevent register spilling. Base chips (`7–12` cores) keep `BM = 64` on narrow-`N` projections to halve DRAM traffic.
- **M3 / M4 (`Apple9`, Dynamic Caching):** Dispatches adaptive `BM ∈ {16, 32, 64}` quantized MPP matmuls + FP32-MMA Chunked WY GDN + full `D = 256` MPP FlashAttention-2, sustaining **12.7–13.3 TFLOPS** (`92–96%` of `MPSMatrixMultiplication`) on M4 Max.
- **M5 / M6+ (`Apple10+`, GPU Neural Accelerators / NAX):** Automatically activates native `half × int8_t` and `half × uint4b_format` `mpp::tensor_ops::matmul2d` (`BK = 32`, zero threadgroup dequant, `BM ∈ {64, 128}`), `BM = 128` ViT FP16 MPP, and zero-`simdgroup_matrix` MPP GatedDeltaNet (`gdn_chunk_wy_prepare_mpp` + `gdn_chunk_recurrence_mpp`), with `qmvMaxM = 8` matching the higher NAX ridge point. Supports `--nax-mode auto|native|tiled` and `--profile <preset>` for deterministic A/B benchmarking.

## Choosing Between the Two Metal Weight Profiles

Pre-packed release bundles (weights, tokenizer, calibrator, serving contract, receipts, and `SHA256SUMS`) are published on Hugging Face:

| Bundle / Hugging Face Repo | Recipe | File Size | Active Backbone | Heldout Mean `raw_dp` | Heldout `Box` GT IoU | Best For |
|---|---|---:|---:|---:|---:|---|
| **[`1of2/h2o-lightning-4b-metal-q4q8`](https://huggingface.co/1of2/h2o-lightning-4b-metal-q4q8)** (`H2O-Lightning-4B-Metal-v2.0.3`) | `affine_q4_q8_g32` (`128` `int8`, `72` `uint4`) | `4.075 GiB` | `2.848 GiB` | **`0.0036`** (4× tighter than Core AI) | **`0.965`** | 16 GB+ Macs, M3/M4 Max & Ultra (peak prefill speed + tightest parity) |
| **[`1of2/h2o-lightning-4b-metal-q4`](https://huggingface.co/1of2/h2o-lightning-4b-metal-q4)** (`H2O-Lightning-4B-Metal-Compact-v2.0.3`) | `affine_q4_all_g32` (`13` `int8` L0/L31, `187` `uint4`) | `3.404 GiB` | **`2.174 GiB`** | **`0.0044`** (3.3× tighter than Core AI) | **`0.956`** | **8 GB Macs**, bandwidth-bound Base/Pro chips (**-24% weight traffic**), and M5/M6 NAX (`uint4b_format`) |

```bash
# Standard Q4/Q8 (16 GB+ Macs)
hf download 1of2/h2o-lightning-4b-metal-q4q8 --local-dir exports/release/H2O-Lightning-4B-Metal-v2.0.3

# Compact Q4 (8 GB+ Macs / bandwidth-bound Base & Pro / M5+ NAX)
hf download 1of2/h2o-lightning-4b-metal-q4 --local-dir exports/release/H2O-Lightning-4B-Metal-Compact-v2.0.3
```

## Verified Gate Summary (M4 Max, macOS 27.2.1, Xcode 27.2)

| Gate | Scope | Metal Standard (`q4q8`) | Metal Compact (`q4_compact`) | Core AI Reference | Receipt |
|---|---|---|---|---|---|
| **M0 / M1 / XC** | Affine quant + 34 Swift kernel, SDK, hardening, occupancy, memory & M1–M6 profile tests | **34/34 Swift PASS** (`GDN 3.03e-9`, `GDN MPP 0.00e+00`, `FA2 LowReg 0.00e+00`, `Split-K 2.38e-7`, `NAX uint4b < 9.8e-4`, cross-chip `maxDP ≤ 3.5e-5`) | **Gate M0 PASS** (`dev 9/9`, `mean_raw_dp = 0.0049`) | 12/12 pytest + 6/6 Swift Host PASS | `work/gate_m0_affine_q4_all.json` |
| **G1 / M-G1** | 6-bucket Vision Tower vs HF FP32 | Worst img cos **`0.999971`**, worst row **`0.9973`**, `48.0 / 130.6 / 289.1 ms` | Shared identical FP16 vision tower | Worst img cos `1.000000` | `receipts/gate_metal_vision_g1.json` |
| **G2 / M-G2** | Official H2O two-way startup probe | `sep = 0.2270`, `drift_raw = 0.0158`, `drift_yfr = 0.0167`, `repeat_bit_equal = true` | `sep = 0.2175`, `drift_raw = 0.0287`, `drift_yfr = 0.0349`, `repeat_bit_equal = true` | `sep = 0.2067`, `drift_raw = 0.0187` | `receipts/gate_metal_all.json` / `gate_metal_compact_all.json` |
| **G3 / M-G3 (`dev`)** | 10 text + 16:9/9:16 + 4-image + 2,681-tok + IDK + escape | **`10/10`** argmax, mean `raw_dp = 0.0058` | **`10/10`** argmax, mean **`raw_dp = 0.0049`** | `10/10` argmax, mean `raw_dp = 0.0072` | `receipts/gate_metal_*all.json` |
| **G3 / M-G3 (`heldout`)** | 7 untouched held-out text + single/multi-image items | **`7/7`** argmax, mean **`raw_dp = 0.0036`**, mean `yfr_dp = 0.0026` | **`7/7`** argmax, mean **`raw_dp = 0.0044`**, mean `yfr_dp = 0.0024` | `7/7` argmax, mean `raw_dp = 0.0144` | `receipts/gate_metal_*all.json` |
| **G4 / M-G4 (`Box`)** | 5 localization items (`dev` + `heldout`, incl. absent) | **`5/5`** valid JSON, GT IoU **`0.968` / `0.965`**, absent `0.043` | **`5/5`** valid JSON, GT IoU **`0.962` / `0.956`**, absent `0.053` | `5/5` valid JSON, GT IoU `0.968` / `0.977` | `receipts/gate_metal_*all.json` |
| **G5 / M-G5** | End-to-end Swift 6.4 CLI + latency & throughput bench | **`80.6 ms`** text, **`15.86 dec/s`** batch, **`37.94 dec/s`** prefix batch | **`81.9 ms`** text, **`15.79 dec/s`** batch, **`38.62 dec/s`** prefix batch, **`1.04 s`** Box | `165.4 ms` text, `1.91 s` Box | `receipts/bench_metal*.json` |

## Quick Usage (Swift 6.4, Pure Metal 4, macOS 26.2+)

Add the SwiftPM dependency in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/1of2-ai/H2O-Lightning-4B", from: "1.0.0"),
]
```

```swift
import H2OLightningMetal

// Auto-detects M1..M6 GPU tier & picks q4q8 or q4_compact inside bundleDir (<20 ms mmap!)
// Also available non-blocking off MainActor: `try await H2OMetalDecider.loadAsync(bundleDir: ...)`
let decider = try H2OMetalDecider(bundleDir: metalBundleDir)

// 1. Two-way text decision (~64-81 ms warm on M4 Max)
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

// 2. Shared GPU vision buffer + PrefixSession + packed multi-question batching (~26 ms/question!)
let img = try H2OMetalDecider.ImageInput(url: screenshotURL)
let encoded = try decider.encodeImage(img, preferHighRes: false)
let session = try decider.makePrefixSession(stateText: "", encodedImages: [encoded])
let answers = try decider.decideWithPrefixBatch(session: session, questions: [
    .init(type: .noul, instructions: "An error banner is visible.", options: [.init(name: "true", description: "the statement holds"), .init(name: "false", description: "it does not")]),
    .init(type: .noul, instructions: "A retry button is enabled.", options: [.init(name: "true", description: "the statement holds"), .init(name: "false", description: "it does not")]),
])

// 3. Reusing the exact same GPU-resident `encoded` image buffer for Box localization (0 ms vision cost!)
let box = try decider.localizeBox(instructions: "the blue Retry Payment button", encodedImage: encoded)

// 4. Non-blocking Swift Concurrency (`*Async`) and explicit memory release for macOS apps
let asyncResult = try await decider.decideAsync(type: .choice, stateText: "...", instructions: "...", options: [...])
try decider.releaseTransientMemory(includeStatefulCaches: true)
```

## Build, Test & Benchmark CLI

```bash
# Recompile Metal 4.0 + MPP shader library (macOS 26.2+) and verify M1..M6 offline translation
./swift/build_metallib.sh --verify-archs

# Run all Swift unit, kernel, SDK, hardening, occupancy, memory-budget & cross-chip parity tests
swift test

# Build release CLI and benchmark either bundle (optional --profile & --nax-mode flags)
swift build -c release
.build/release/h2o-lightning-cli bench \
  --backend metal \
  --bundle exports/release/H2O-Lightning-4B-Metal-v2.0.3 \
  --image work/fixtures/images/dev_checkout_ui.png

# Simulate 8 GB M1 Base or M5 Max native NAX profile
.build/release/h2o-lightning-cli probe \
  --backend metal \
  --bundle exports/release/H2O-Lightning-4B-Metal-Compact-v2.0.3 \
  --profile m1-base
```

## Repository Layout

- `swift/Sources/H2OLightningHost/` — Shared zero-dependency Swift host modules (`DecisionContract`, `Qwen35Tokenizer`, `PromptContract`, `MRoPE`, `VisionBucket`, `ImagePreprocess`, `YFRCalibrator`, `BoxJSONGrammarFSM`).
- `swift/Sources/CH2OMetalShaderABI/` — Single-source-of-truth C/MSL shader parameter header (`H2OMetalShaderABI.h`) with compile-time size assertions, imported privately by `H2OLightningMetal`.
- `swift/Sources/H2OLightningMetal/` — Bare-metal Metal 4 + MPP inference SDK (`H2OMetalDecider` split across 6 focused files, `MetalDeviceProfile`, `MetalWeightStore`, internal `MetalPipelineLibrary` / `MetalScratchArena` / `MetalVisionEncoder`), precompiled `Resources/H2OLightningShaders.metallib` + SHA-256 freshness manifest, and MSL 4.0 template kernels (`Shaders/{QuantMatMul,GatedDeltaNet,FlashAttention,NormAndPreprocess}.metal`).
- `swift/Sources/H2OLightningCoreAI/` — Sibling Apple Core AI reference SDK (`@available(macOS 27.0, *)`, universal portable `.aimodel`).
- `swift/Sources/H2OLightningCLI/` — Unified `Codable` CLI supporting `--backend metal|coreai`, `--profile`, and `--nax-mode` for `probe`, `gate-g5`, and `bench`.
- `src/h2o_coreai/quant_recipes.py`, `scripts/pack_metal_weights.py` & `scripts/package_release.py` — Shared quantization recipes, streaming low-RAM `.h2ometal` packer, and relative-symlink `exports/release/` bundle packager with SHA256SUMS.
- `gates/` & `receipts/` — Authoritative BF16/FP32 oracle, affine quant gate (`quant_affine_eval.py`), end-to-end Metal gate (`gate_metal_all.py`), and JSON verification receipts.

## License

Apache-2.0, matching upstream `h2oai/H2O-Lightning-4B` (`v2.0.3`). Upstream `LICENSE` and `NOTICE` are preserved verbatim in all release bundles.
