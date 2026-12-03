# H2O-Lightning-4B (`v2.0.3`) — Apple Core AI Port (iOS 27.2+ & macOS 27.2+)

Native Apple Core AI (`.aimodel` + precompiled `.aimodelc`) port and zero-dependency Swift 6.4 SDK for **[h2oai/H2O-Lightning-4B](https://huggingface.co/h2oai/H2O-Lightning-4B) (`v2.0.3`, Apache-2.0)** with full feature parity to H2O's `/v1/systemone` serving contract.

## Highlights

- **Per-device footprint (`3.325 GiB` total):**
  - Unified dynamic backbone (`q4_km_attn6`): **`2.701 GB`** (`128×` 6-bit k-means on all Gated DeltaNet + Full-Attention mixing layers & critical MLP down-projections, `72×` 4-bit k-means on remaining MLPs, `49×` FP16 on `in_proj_a`/`in_proj_b` + ~300-row exact `readout_lm_head`, per-row symmetric `int8` input embeddings).
  - Multi-bucket vision tower (`fp16w32`, FP16 storage / FP32 compute): **`669.4 MB`** sharing weights across 4 aspect-ratio buckets (`s448`, `l960x544`, `p544x960`, `s896`) with zero weight duplication (+1.4 MB over single bucket).
- **Zero-duplication unified dynamic graph:** Uses `nn.Linear` + Apple's native fused `GatedDeltaUpdate()` (FP32 delta rule) + `RMSNormImpl` (FP32 variance) across 3 weight-shared entrypoints (`embed`, `decide`, `box_step`) compiling to **10 AOT GPU closures** (`macOS h16c`, `iOS h16p`–`h19p`) in ~1.5s each.
- **Full H2O `v2.0.3` parity:**
  - True **two-way bidirectional** prompt attention on the 8 full-attention layers (plus selectable one-way causal mode).
  - **`Y_FR` residual-stream calibrator** (`calhead_4b_yfr.npz` tapping residual stream entering layers `[10, 16, 21, 26]`, MD5-verified directly in Swift and Python).
  - `choice` (up to 255 `wide_labels`), `noul` (`noul_floor = 0.801` applied last), `score`, `idk.cutoff = 0.80`, and all 33 control-token escapes.
  - **`Box` localization:** Stateful causal constrained JSON `{"bbox_2d":[x1,y1,x2,y2]}` decode + leading-digit Platt calibration (`a = 0.7165`, `b = 2.1989`) + two-way `present` probability.
  - Up to **4 interleaved images** with Pillow-exact 22-bit fixed-point BICUBIC resizing, merge-block patch packing, and host-computed 3-plane interleaved M-RoPE (`[11, 11, 10]`, `theta = 1e7`).
  - Low-RAM iPhone option (`unloadVisionAfterEncode: true`) to unload the 669 MB vision tower immediately after encoding images into ~2.6 MB FP16 embeddings (pairs with `com.apple.developer.kernel.increased-memory-limit` on 8 GB iPhones).

## Verified Gate Summary (M4 Max `h16c`, macOS 27.2.1, Xcode 27.2)

| Gate | Scope | Measured Result | Receipt |
|---|---|---|---|
| **G0** | Host contract (24/24 `tokenizer_contract.json`, 33 escapes, 0–4 img M-RoPE, Pillow BICUBIC, `Y_FR`, Box FSM) | **7/7 pytest PASS**; **5/5 Swift tests PASS** | `gates/test_phase0_host.py` |
| **G1** | 4-bucket Vision Tower AOT `.aimodelc` vs HF FP32 `Qwen3_5VisionModel` | Worst img cos **`1.0000000`**, worst row **`1.000000`**, red-arm raster **`0.410`**, `60 ms` (`s448`) / `162 ms` (`960×544`) | `receipts/gate_vision_g1.json` |
| **G2** | Official H2O two-way startup probe on live Core AI backbone | Two-way vs one-way `sep = 0.2067`, **`drift_raw = 0.0187`**, **`drift_yfr = 0.0265`** (bar `< 0.05`) | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G3 (`dev`)** | 10 text + 16:9/9:16 + 4-image + 2,681-token + IDK + control-escape items | **`10/10`** argmax, mean `raw_dp = 0.0072`, mean `yfr_dp = 0.0085`; zeroed-image red-arm shift `0.385` | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G3 (`heldout`)** | 7 untouched held-out text + single/multi-image items | **`7/7`** argmax, mean `raw_dp = 0.0144`, mean `yfr_dp = 0.0094`, max `yfr_dp = 0.0306` | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G4 (`Box`)** | 5 localization items (`dev` + untouched `heldout`, incl. absent target) | **`5/5`** valid JSON, mean IoU vs GT **`0.968` (`dev`) / `0.977` (`heldout`)**, absent `present = 0.044` (BF16 `0.034`), `1.5–2.8 s` warm | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G5 (`Swift`)** | Release Swift 6.4 CLI vs Python Core AI across all 22 items + repeat determinism | **`17/17`** decide, **`5/5`** exact Box coords (`0.00` `present` diff on 4/5), `repeat_bit_equal = true`, warm median **`166 ms`** text / **`170 + 449 ms`** vision; iOS 27.0 arm64 Release build PASS | `receipts/gate_swift_g5.json` |

## Repository Layout

- `configs/dynamic_q4_km_attn6.yaml` — Locked mixed 4/6-bit k-means palettization recipe (`q4_km_attn6`).
- `src/h2o_coreai/` — Host preprocessing (`host.py`), `Y_FR` calibrator (`calhead.py`), Box FSM (`box_grammar.py`), Vision encoder (`vision_model.py`, `export_vision.py`), Unified dynamic backbone (`backbone_dynamic.py`, `export_backbone.py`), Core AI async runtime (`runtime.py`), and fast dev quant evaluator (`bisect_quant.py`).
- `gates/` — Authoritative BF16/FP32 oracle (`oracle_bf16.py`, `record_oracle.py`), synthetic fixtures (`make_fixtures.py`), and Gates `G0`–`G5`.
- `swift/` — Zero-dependency Swift 6.4 package (`H2OLightningCoreAI` for macOS 27.0+ & iOS 27.0+, `h2o-lightning-cli`, and `H2OLightningCoreAITests`).
- `scripts/package_release.py` — Assembles `exports/release/H2O-Lightning-4B-CoreAI-v2.0.3/` with `descriptor.json`, AOT closures, verbatim `v2.0.3` tokenizer/calibrator/license files, receipts, and `SHA256SUMS`.

## Quick Usage (Swift 6.4)

```swift
import H2OLightningCoreAI

let decider = try await H2ODecider(
    modelDir: bundleDir,
    backboneURL: bundleDir.appendingPathComponent("assets/h2o_lightning_4b_backbone_q4km_attn6.h16p.aimodelc"),
    metadataURL: bundleDir.appendingPathComponent("backbone_metadata.json"),
    visionURL: bundleDir.appendingPathComponent("assets/h2o_lightning_4b_vision_fp16w32.h16p.aimodelc"),
    unloadVisionAfterEncode: true // recommended on 8 GB iPhones
)

let result = try await decider.decide(
    type: .choice,
    stateText: "Checkout returns HTTP 500 for every customer since 09:12.",
    instructions: "Which team should take this ticket?",
    options: [
        .init(name: "payments", description: "Payments & checkout"),
        .init(name: "web", description: "Marketing website"),
        .init(name: "support", description: "General FAQ"),
    ]
)

let box = try await decider.localizeBox(
    instructions: "the blue Retry Payment button",
    image: try .init(url: screenshotURL)
)
```

## CLI Quick Run (macOS 27.2+)

```bash
cd swift && swift build -c release
./.build/release/h2o-lightning-cli probe \
  --model-dir ../models/h2o-lightning-4b-v2.0.3 \
  --backbone ../exports/backbone/aot_macos_h16c/h2o_lightning_4b_backbone_q4km_attn6.h16c.aimodelc \
  --metadata ../exports/backbone/h2o_lightning_4b_backbone_q4km_attn6_metadata.json
```

## License

Apache-2.0, matching upstream `h2oai/H2O-Lightning-4B` (`v2.0.3`). Upstream `LICENSE` and `NOTICE` are preserved verbatim in the release bundle.
