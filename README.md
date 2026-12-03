# H2O-Lightning-4B (`v2.0.3`) — Apple Core AI Port (macOS 27.2+)

Native Apple Core AI (universal portable `.aimodel`) port and zero-dependency Swift 6.4 SDK for **[h2oai/H2O-Lightning-4B](https://huggingface.co/h2oai/H2O-Lightning-4B) (`v2.0.3`, Apache-2.0)** with full feature parity to H2O's `/v1/systemone` serving contract on Apple Silicon Macs (M1–M6+).

## Highlights

- **Single universal macOS bundle (`3.386 GiB` total):**
  - Unified dynamic backbone (`q4_km_attn6`): **`2.701 GiB`** (`128×` 6-bit k-means on all Gated DeltaNet + Full-Attention mixing layers & critical MLP down-projections, `72×` 4-bit k-means on remaining MLPs, `49×` FP16 on `in_proj_a`/`in_proj_b` + ~300-row exact `readout_lm_head`, per-row symmetric `int8` input embeddings, `box_ctx = 4096`).
  - Multi-bucket vision tower (`fp16w32`, FP16 storage / FP32 compute): **`700.9 MB`** (`0.685 GiB`) sharing one set of ViT weights across **6 aspect-ratio buckets**: `s448`, `l960x544`, `p544x960`, `s896`, plus desktop high-res `l1280x736` and `p736x1280` (920 tokens).
  - Ships as **universal portable `.aimodel`** assets (instead of 22 chip-specific `.aimodelc` copies): `H2ODecider` specializes onto the local Mac's Apple Silicon GPU via `AIModel.specialize(..., options: SpecializationOptions(preferredComputeUnitKind: .gpu), cache: .default)` and caches automatically per machine.
- **Zero-duplication unified dynamic graph:** Uses `nn.Linear` + Apple's native fused `GatedDeltaUpdate()` (FP32 delta rule) + `RMSNormImpl` (FP32 variance) across 3 weight-shared entrypoints (`embed`, `decide`, `box_step`).
- **Full H2O `v2.0.3` parity:**
  - True **two-way bidirectional** prompt attention on the 8 full-attention layers (plus selectable one-way causal mode).
  - **`Y_FR` residual-stream calibrator** (`calhead_4b_yfr.npz` tapping residual stream entering layers `[10, 16, 21, 26]`, MD5-verified directly in Swift and Python).
  - `choice` (up to 255 `wide_labels`), `noul` (`noul_floor = 0.801` applied last), `score`, `idk.cutoff = 0.80`, and all 33 control-token escapes.
  - **`Box` localization (`box_ctx = 4096`):** Stateful causal constrained JSON `{"bbox_2d":[x1,y1,x2,y2]}` decode + leading-digit Platt calibration (`a = 0.7165`, `b = 2.1989`) + two-way `present` probability.
  - Up to **4 interleaved images** with Pillow-exact 22-bit fixed-point BICUBIC resizing, merge-block patch packing, `preferHighRes` desktop bucket upgrade (`l1280x736` / `p736x1280`), and host-computed 3-plane interleaved M-RoPE (`[11, 11, 10]`, `theta = 1e7`).

## Verified Gate Summary (M4 Max, macOS 27.2.1, Xcode 27.2, Portable `.aimodel`)

| Gate | Scope | Measured Result | Receipt |
|---|---|---|---|
| **G0** | Host contract (24/24 `tokenizer_contract.json`, 33 escapes, 0–4 img M-RoPE, Pillow BICUBIC, `Y_FR`, Box FSM, 6-bucket high-res selection) | **8/8 pytest PASS**; **6/6 Swift tests PASS** | `gates/test_phase0_host.py` |
| **G1** | 6-bucket Vision Tower portable `.aimodel` vs HF FP32 `Qwen3_5VisionModel` | Worst img cos **`1.0000000`**, worst row **`1.000000`**, red-arm raster **`0.410`**, `70 ms` (`s448`) / `182 ms` (`960×544`) / `650 ms` (`1280×736`) | `receipts/gate_vision_g1.json` |
| **G2** | Official H2O two-way startup probe on portable Core AI backbone | Two-way vs one-way `sep = 0.2067`, **`drift_raw = 0.0187`**, **`drift_yfr = 0.0265`** (bar `< 0.05`) | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G3 (`dev`)** | 10 text + 16:9/9:16 + 4-image + 2,681-token + IDK + control-escape items | **`10/10`** argmax, mean `raw_dp = 0.0072`, mean `yfr_dp = 0.0085`; zeroed-image red-arm shift `0.385` | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G3 (`heldout`)** | 7 untouched held-out text + single/multi-image items | **`7/7`** argmax, mean `raw_dp = 0.0144`, mean `yfr_dp = 0.0094`, max `yfr_dp = 0.0306` | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G4 (`Box`, `4096`)** | 5 localization items (`dev` + untouched `heldout`, incl. absent target) | **`5/5`** valid JSON, mean IoU vs GT **`0.968` (`dev`) / `0.977` (`heldout`)**, absent `present = 0.044` (BF16 `0.034`), `1.6–2.3 s` warm | `receipts/gate_g2_g3_g4_q4km_attn6.json` |
| **G5 (`Swift`)** | Release Swift 6.4 CLI loading portable `.aimodel` vs Python Core AI across all 22 items + determinism | **`17/17`** decide, **`5/5`** exact Box coords (`0.00` `present` diff on 4/5), `max\|Δp\| = 1.94e-3`, `repeat_bit_equal = true`, warm median **`167.1 ms`** | `receipts/gate_swift_g5.json` |

## Repository Layout

- `configs/dynamic_q4_km_attn6.yaml` — Locked mixed 4/6-bit k-means palettization recipe (`q4_km_attn6`).
- `src/h2o_coreai/` — Host preprocessing (`host.py`), `Y_FR` calibrator (`calhead.py`), Box FSM (`box_grammar.py`), 6-bucket Vision encoder (`vision_model.py`, `export_vision.py`), Unified dynamic backbone (`backbone_dynamic.py`, `export_backbone.py`), Core AI async runtime (`runtime.py`), and dev quant evaluator (`bisect_quant.py`).
- `gates/` — Authoritative BF16/FP32 oracle (`oracle_bf16.py`, `record_oracle.py`), synthetic fixtures (`make_fixtures.py`), and Gates `G0`–`G5`.
- `swift/` — Zero-dependency Swift 6.4 package (`H2OLightningCoreAI` for macOS 27.0+, `h2o-lightning-cli`, and `H2OLightningCoreAITests`).
- `scripts/package_release.py` — Assembles `exports/release/H2O-Lightning-4B-CoreAI-v2.0.3/` with universal portable `.aimodel` assets, `descriptor.json`, verbatim `v2.0.3` tokenizer/calibrator/license files, receipts, and `SHA256SUMS`.

## Quick Usage (Swift 6.4, macOS 27.2+)

```swift
import H2OLightningCoreAI

// Loads universal portable .aimodel assets and caches local Apple Silicon GPU specialization
let decider = try await H2ODecider(bundleDir: bundleDir)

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

// Desktop high-res (1280×736, 920 tokens) UI localization with 4096-token Box context
let box = try await decider.localizeBox(
    instructions: "the blue Retry Payment button",
    image: try .init(url: screenshotURL),
    preferHighRes: true
)
```

## CLI Quick Run (macOS 27.2+)

```bash
cd swift && swift build -c release
./.build/out/Products/Release/h2o-lightning-cli probe \
  --bundle ../exports/release/H2O-Lightning-4B-CoreAI-v2.0.3
```

## License

Apache-2.0, matching upstream `h2oai/H2O-Lightning-4B` (`v2.0.3`). Upstream `LICENSE` and `NOTICE` are preserved verbatim in the release bundle.
