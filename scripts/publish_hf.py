"""Stage, audit, and publish all three H2O-Lightning-4B v2.0.3 Apple Silicon bundles
to Hugging Face Hub under `1of2/`:
  - 1of2/h2o-lightning-4b-metal-q4q8  (H2OMETL1, affine_q4_q8_g32, 4.08 GiB, macOS 26.2+)
  - 1of2/h2o-lightning-4b-metal-q4    (H2OMETL1, affine_q4_all_g32, 3.40 GiB / 2.17 GiB active, macOS 26.2+)
  - 1of2/h2o-lightning-4b-coreai-q4km (Core AI .aimodel, q4_km_attn6, 3.39 GiB, macOS 27.0+)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import package_release as pr  # noqa: E402

NAMESPACE = "1of2"
TAG_NAME = "v2.0.3"
UPSTREAM_REPO = pr.UPSTREAM_REPO
UPSTREAM_REV = pr.UPSTREAM_REVISION
UPSTREAM_VER = pr.UPSTREAM_VERSION

TARGETS = {
    "metal-q4q8": f"{NAMESPACE}/h2o-lightning-4b-metal-q4q8",
    "metal-q4": f"{NAMESPACE}/h2o-lightning-4b-metal-q4",
    "coreai-q4km": f"{NAMESPACE}/h2o-lightning-4b-coreai-q4km",
}

SIBLING_TABLE = """\
| Repository | Format & Quantization | Download | Active Backbone | Min OS | Best For |
| --- | --- | ---: | ---: | --- | --- |
| [`1of2/h2o-lightning-4b-metal-q4q8`](https://huggingface.co/1of2/h2o-lightning-4b-metal-q4q8) | `H2OMETL1` (`affine_q4_q8_g32`) | 4.08 GiB | 2.85 GiB | macOS 26.2+ | 16 GB+ Macs, M3/M4 Max & Ultra (peak prefill speed, tightest parity) |
| [`1of2/h2o-lightning-4b-metal-q4`](https://huggingface.co/1of2/h2o-lightning-4b-metal-q4) | `H2OMETL1` (`affine_q4_all_g32`) | 3.40 GiB | 2.17 GiB | macOS 26.2+ | 8 GB Macs, Base/Pro bandwidth-bound chips, M5/M6 NAX |
| [`1of2/h2o-lightning-4b-coreai-q4km`](https://huggingface.co/1of2/h2o-lightning-4b-coreai-q4km) | Core AI `.aimodel` (`q4_km_attn6`) | 3.39 GiB | ~2.7 GiB | macOS 27.0+ | Reference Apple Core AI universal portable runtime |
"""

LICENSE_SECTION = f"""\
## License

Apache 2.0, matching the upstream checkpoint [{UPSTREAM_REPO}](https://huggingface.co/{UPSTREAM_REPO}) (`{UPSTREAM_VER}`, revision `{UPSTREAM_REV}`) by H2O.ai, a fine-tune of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Upstream third-party notices and MIT/Apache-2.0 sub-licenses (`LICENSE-APACHE-2.0`, `LICENSE-cygnet`, `LICENSE-flexdm`, `LICENSE-wcole3`) are preserved verbatim alongside the derivative conversion notice in `NOTICE`.
"""


def build_metal_card(compact: bool) -> str:
    if compact:
        repo_id = TARGETS["metal-q4"]
        local_dir = "h2o-lightning-4b-metal-q4"
        weights_file = "h2o_lightning_4b_q4_compact.h2ometal"
        title = "H2O-Lightning-4B, Metal 4 / MPP Compact (Q4, macOS 26.2+)"
        recipe = "affine_q4_all_g32"
        dl_gib = "3.40 GiB"
        active_gib = "2.17 GiB"
        quant_lead = (
            "Boundary layers `0` and `31` (13 projections) are symmetric per-group-32 INT8 (`int8_g32`); "
            "all 30 interior layers (187 Gated DeltaNet, Full-Attention, and MLP projections) are asymmetric "
            "per-group-32 UINT4 (`uint4_g32`); `in_proj_a`/`in_proj_b` and the exact 283-row `readout_lm_head` "
            "(49 tensors) are FP16; token embeddings are per-row symmetric INT8 (`int8_row`, demand-paged via `mmap`); "
            "the 24-block vision tower is FP16 storage with FP32 LayerNorm and residuals."
        )
        quality_table = """\
| Benchmark | Result | Max / Mean Drift vs BF16 Oracle |
| --- | --- | --- |
| Startup two-way probe (`M-G2`) | `sep = 0.2175` (≥ 0.15), `repeat_bit_equal = true` | `raw_dp = 0.0287`, `yfr_dp = 0.0349` |
| `dev` decide split (`10` items: text, 16:9/9:16, 4-image, 2,681-tok, IDK, control-escape) | **10 / 10** top-1 match | mean `raw_dp = 0.0049` (max `0.0145`), mean `yfr_dp = 0.0054` |
| Untouched `heldout` decide split (`7` items: text + single/multi-image) | **7 / 7** top-1 match | mean `raw_dp = 0.0044` (max `0.0081`), mean `yfr_dp = 0.0024` |
| `Box` localization (`5` items, `box_ctx = 4096`, incl. absent target) | **5 / 5** valid JSON | `dev` GT IoU **0.9617**, `heldout` GT IoU **0.9558**, absent `present = 0.053` (BF16 `0.034`) |
| 6-bucket Vision Tower (`M-G1` vs HF FP32) | **6 / 6** pass | worst image cosine **0.999971**, worst token row **0.9973** |
"""
        speed_table = """\
| Workload | Latency / Throughput | Notes |
| --- | ---: | --- |
| Cold load (`init` / `mmap`) | 606 ms (`mmap`: 2.1 ms) | Single 16 KB-aligned file, zero runtime graph compilation |
| Text `S = 93` (warm) | 63.9 ms | Two-way bidirectional |
| Text `S = 109` (warm p50) | 81.9 ms (12.2 dec/s) | Two-way bidirectional |
| Packed batch text (`20 × S = 109`) | 63.3 ms/dec (15.79 dec/s) | Shared weight pass across packed batch |
| Cached prefix follow-up (`PrefixSession`, `S ≈ 40`) | 42.2 ms (23.7 dec/s) | Zero-blit read-only GDN + compact KV snapshot |
| Packed prefix batch (`8×` Qs on cached `960×544` image) | 25.9 ms/dec (38.62 dec/s) | Shared weight pass on cached prefix |
| Image `s448` (`S = 281`, total) | 226.7 ms | 49.5 ms vision + 177.2 ms backbone |
| Image `l960x544` (`S = 595`, total) | 486.4 ms | 131.7 ms vision + 354.7 ms backbone |
| Image `l1280x736` (`S = 1005`, total) | 928.1 ms | 297.7 ms vision + 630.5 ms backbone |
| `Box` localization (`960×544`, warm wall) | 1,037.5 ms | Absent target: 591.5 ms |
| Text-only GPU scratch (`S = 512` / `S = 1024`) | 64.5 MiB / 128.4 MiB | ~2.26 GiB total resident RAM on an 8 GB Mac |
"""
        receipts_bullets = """\
- `receipts/gate_metal_vision_g1.json`: 6-bucket Vision Tower cosine parity against HF FP32.
- `receipts/gate_metal_compact_all.json`: full M-G2 probe, M-G3 `dev` + untouched `heldout`, and M-G4 `Box` verification vs BF16 PyTorch.
- `receipts/bench_metal_compact.json`: M4 Max warm latency, batch throughput, and scratch memory telemetry."""
    else:
        repo_id = TARGETS["metal-q4q8"]
        local_dir = "h2o-lightning-4b-metal-q4q8"
        weights_file = "h2o_lightning_4b_q4q8.h2ometal"
        title = "H2O-Lightning-4B, Metal 4 / MPP Standard (Q4/Q8, macOS 26.2+)"
        recipe = "affine_q4_q8_g32"
        dl_gib = "4.08 GiB"
        active_gib = "2.85 GiB"
        quant_lead = (
            "All 24 Gated DeltaNet and 8 Full-Attention projections, boundary MLPs (`0, 1, 30, 31`), and 16 sensitive "
            "`down_proj` layers (128 tensors total) are symmetric per-group-32 INT8 (`int8_g32`); the remaining 72 "
            "interior MLP projections are asymmetric per-group-32 UINT4 (`uint4_g32`); `in_proj_a`/`in_proj_b` and "
            "the exact 283-row `readout_lm_head` (49 tensors) are FP16; token embeddings are per-row symmetric INT8 "
            "(`int8_row`, demand-paged via `mmap`); the 24-block vision tower is FP16 storage with FP32 LayerNorm and residuals."
        )
        quality_table = """\
| Benchmark | Result | Max / Mean Drift vs BF16 Oracle |
| --- | --- | --- |
| Startup two-way probe (`M-G2`) | `sep = 0.2270` (≥ 0.15), `repeat_bit_equal = true` | `raw_dp = 0.0158`, `yfr_dp = 0.0167` |
| `dev` decide split (`10` items: text, 16:9/9:16, 4-image, 2,681-tok, IDK, control-escape) | **10 / 10** top-1 match | mean `raw_dp = 0.0058` (max `0.0238`), mean `yfr_dp = 0.0057` |
| Untouched `heldout` decide split (`7` items: text + single/multi-image) | **7 / 7** top-1 match | mean `raw_dp = 0.0036` (max `0.0074`), mean `yfr_dp = 0.0026` |
| `Box` localization (`5` items, `box_ctx = 4096`, incl. absent target) | **5 / 5** valid JSON | `dev` GT IoU **0.9677**, `heldout` GT IoU **0.9648**, absent `present = 0.043` (BF16 `0.034`) |
| 6-bucket Vision Tower (`M-G1` vs HF FP32) | **6 / 6** pass | worst image cosine **0.999971**, worst token row **0.9973** |
"""
        speed_table = """\
| Workload | Latency / Throughput | Notes |
| --- | ---: | --- |
| Cold load (`init` / `mmap`) | 579 ms (`mmap`: 10.2 ms) | Single 16 KB-aligned file, zero runtime graph compilation |
| Text `S = 93` (warm) | 64.2 ms | Two-way bidirectional |
| Text `S = 109` (warm p50) | 80.6 ms (12.4 dec/s) | Two-way bidirectional |
| Packed batch text (`20 × S = 109`) | 63.0 ms/dec (15.86 dec/s) | Shared weight pass across packed batch |
| Cached prefix follow-up (`PrefixSession`, `S ≈ 40`) | 43.3 ms (23.1 dec/s) | Zero-blit read-only GDN + compact KV snapshot |
| Packed prefix batch (`8×` Qs on cached `960×544` image) | 26.4 ms/dec (37.94 dec/s) | Shared weight pass on cached prefix |
| Image `s448` (`S = 281`, total) | 220.1 ms | 48.0 ms vision + 172.1 ms backbone |
| Image `l960x544` (`S = 595`, total) | 479.3 ms | 130.6 ms vision + 348.7 ms backbone |
| Image `l1280x736` (`S = 1005`, total) | 851.9 ms | 289.1 ms vision + 562.7 ms backbone |
| `Box` localization (`960×544`, warm wall) | 1,070.6 ms | Absent target: 621.1 ms |
| Text-only GPU scratch (`S = 512` / `S = 1024`) | 64.5 MiB / 128.4 MiB | Zero vision scratch until first image encode |
"""
        receipts_bullets = """\
- `receipts/gate_metal_vision_g1.json`: 6-bucket Vision Tower cosine parity against HF FP32.
- `receipts/gate_metal_all.json`: full M-G2 probe, M-G3 `dev` + untouched `heldout`, and M-G4 `Box` verification vs BF16 PyTorch.
- `receipts/bench_metal.json`: M4 Max warm latency, batch throughput, and scratch memory telemetry."""

    extra_tag = "q4-compact" if compact else "q4q8"
    return f"""---
license: apache-2.0
base_model: {UPSTREAM_REPO}
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- apple-silicon
- metal
- metal-4
- macos
- decision-model
- multimodal
- calibration
- h2o-lightning
- {extra_tag}
---

# {title}

H2O-Lightning-4B is a calibrated multimodal decision model answering typed queries over text and up to four images: named-option classification (`choice`, up to 255 `wide_labels`), binary verification (`noul`), discrete scales (`score`), and constrained JSON bounding-box localization (`box`), with two-way bidirectional attention and a four-layer residual calibrator (`Y_FR`).

This repository packages [{UPSTREAM_REPO}](https://huggingface.co/{UPSTREAM_REPO}) (`{UPSTREAM_VER}`, revision `{UPSTREAM_REV}`) as a single 16 KB page-aligned zero-copy `mmap` archive (`{weights_file}`, **{dl_gib}** on disk, **{active_gib}** active backbone weights) for native Swift + Metal 4 / `MetalPerformancePrimitives` (`MPP`) inference on Apple Silicon Macs (M1–M6+).

{quant_lead}

This is not an official H2O.ai, Qwen, or Apple release.

## Sibling Variants

{SIBLING_TABLE}
## Requirements

- An Apple Silicon Mac (M1–M6+) running **macOS 26.2 or later** (Metal 4 + MPP v2 `matmul2d` ABI). Validation ran on an Apple M4 Max on macOS 27.2.1; M1–M6 GPU codegen was verified offline (`metal-tt` `applegpu_g13s`–`g18g`) and via simulated chip-profile parity tests, while physical measurements on non-M4 chips are not yet qualified.
- A host runtime implementing the `H2OMETL1` binary and H2O `/v1/systemone` serving contract below. **This repository holds the model artifact, not a runtime.**

## Download

```sh
hf download {repo_id} --local-dir {local_dir}
```

Pin a revision or the `{TAG_NAME}` tag in production rather than following `main`. Verify file integrity before loading:

```sh
cd {local_dir} && shasum -a 256 -c SHA256SUMS
```

## Binary Format & Execution Contract (`H2OMETL1`)

- **Container (`{weights_file}`):**
  - `[0..8)`: ASCII magic `H2OMETL1`
  - `[8..32)`: three little-endian `uint64` fields (`header_json_len`, `data_offset` aligned to 16,384 B, `total_file_bytes` aligned to 16,384 B)
  - `[32..32+header_json_len)`: UTF-8 JSON manifest (`recipe: "{recipe}"`, `group_size: 32`, `readout_token_ids`, `res_tap_layers: [10, 16, 21, 26]`, `text_config`, `vision_config`, `vision_buckets`, and `684` tensor descriptors with absolute 256-byte-aligned byte offsets)
  - `[data_offset..total_file_bytes)`: raw tensor payloads intended for direct `mmap` / `MTLDevice.makeBuffer(bytesNoCopy:)`
- **Weight representations (`group_size = 32` along `K`):**
  - `int8_g32`: symmetric `int8` `[-127, 127]` + FP16 scale `[N, K/32]` → `w = half(q) * scale`
  - `uint4_g32`: asymmetric `uint4` `[0, 15]` packed two nibbles per byte (`lo = even`, `hi = odd`, matching `metal::uint4b_format`) + FP16 `half2(scale, w_min)` `[N, K/32, 2]` → `w = fma(half(q), scale, w_min)`
  - `int8_row`: per-row symmetric `int8` token embeddings `[248320, 2560]` + FP16 row scale `[248320]`
  - `fp16`: vision linear projections, GDN `in_proj_ab` (`[64, 2560]`), and padded 288-row `readout_lm_head` (`283` exact readout tokens)
  - `fp32`: RMSNorm weights with `1.0 + w` pre-baked (except GDN `RMSNormGated`, which uses plain `w`), GDN `conv_w` (`[4, 8192]`), `-exp(A_log)`, `dt_bias`, and ViT LayerNorms/biases/position tables
- **Pre-fused projections:** Each Gated DeltaNet layer stores fused `L{{i}}.gdn.qkvz` (`[12288, 2560]`) and `L{{i}}.gdn.ab` (`[64, 2560]`); each Full-Attention layer (`3, 7, 11, 15, 19, 23, 27, 31`) stores fused `L{{i}}.attn.qgkv` (`[10240, 2560]`).
- **Vision buckets:** Six precomputed aspect-preserving buckets (`s448`, `l960x544`, `p544x960`, `s896`, `l1280x736`, `p736x1280`) with pre-transposed bilinear index/weight tables (`[N, 4]`) and 2D rotary tables (`[N, 64]`). Images are resized with Pillow-exact 22-bit fixed-point BICUBIC and packed in spatial 2×2 merge-block order.
- **Serving contract:** Render prompts with `tokenizer/` and `serve_config.json` (all 33 control-token escapes, thinking off, two-way bidirectional mask for `decide`, causal mask for `PrefixSession` and `Box` at `box_ctx = 4096`). Tap post-residual states entering layers `[10, 16, 21, 26]` for `calhead_4b_yfr.npz` (MD5-verified), apply `noul_floor = 0.801` and `idk.cutoff = 0.80` per `serve_config.json`, and constrain `Box` decode with the JSON bounding-box FSM + Platt calibration.

## Quality

Evaluated directly against the authoritative upstream BF16 / FP32 PyTorch model on the same fixtures (`receipts/`):

{quality_table}
## Speed & Memory

Measured on an Apple M4 Max (40-core GPU, macOS 27.2.1) with the native Swift 6.4 + Metal 4 / MPP release binary:

{speed_table}
## Files

- `{weights_file}`: single 16 KB-aligned `H2OMETL1` archive (`{dl_gib}`, 684 tensors).
- `descriptor.json`: machine-readable bundle descriptor, OS floor, quantization metadata, and upstream revision.
- `serve_config.json`, `tokenizer_contract.json`, `calhead_4b_yfr.json`, `calhead_4b_yfr.npz`, `tokenizer/`: verbatim upstream H2O `{UPSTREAM_VER}` serving contract, tokenizer, and residual calibrator.
{receipts_bullets}
- `SHA256SUMS`: SHA-256 digests of every file in this repository.
- `LICENSE`, `LICENSE-APACHE-2.0`, `LICENSE-cygnet`, `LICENSE-flexdm`, `LICENSE-wcole3`, `NOTICE`.

{LICENSE_SECTION}"""


def build_coreai_card() -> str:
    repo_id = TARGETS["coreai-q4km"]
    local_dir = "h2o-lightning-4b-coreai-q4km"
    return f"""---
license: apache-2.0
base_model: {UPSTREAM_REPO}
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- apple-silicon
- coreai
- aimodel
- macos
- decision-model
- multimodal
- calibration
- h2o-lightning
- q4km
---

# H2O-Lightning-4B, Apple Core AI Reference (`.aimodel`, Q4/Q6 K-Means, macOS 27.0+)

Reference universal portable **Apple Core AI (`.aimodel`)** export of [{UPSTREAM_REPO}](https://huggingface.co/{UPSTREAM_REPO}) (`{UPSTREAM_VER}`, revision `{UPSTREAM_REV}`), carrying full `/v1/systemone` parity (`choice`, `noul`, `score`, `box`, two-way bidirectional attention, `Y_FR` four-layer residual calibrator, and 6-bucket multimodal vision).

Backbone weights use mixed k-means palettization (`q4_km_attn6`: 128 attention, boundary MLP, and sensitive `down_proj` layers in 6-bit k-means; 72 interior MLP layers in 4-bit k-means; 49 projections in FP16; per-row INT8 embeddings; FP16 300-row `readout_lm_head`). The 24-block vision tower is exported as a single shared-weight FP16-storage / FP32-compute `.aimodel` with six aspect-bucket entrypoints.

This is not an official H2O.ai, Qwen, or Apple release.

## Sibling Variants

{SIBLING_TABLE}
> For substantially faster cold starts (~0.6 s vs 15–53 s), 1.3–2.6× lower latency, packed batching, and macOS 26.2+ compatibility across M1–M6+, prefer one of the two native Metal 4 bundles above.

## Requirements

- An Apple Silicon Mac running **macOS 27.0 or later** with Apple Core AI (`.aimodel` runtime). Validation ran on an Apple M4 Max on macOS 27.2.1.
- A host runtime implementing the H2O `/v1/systemone` serving contract and `.aimodel` execution contract below. **This repository holds the model artifact, not a runtime.**
- First-load specialization compiles the universal `.aimodel` graphs for the local GPU (15–53 s on M4 Max; subsequent runs reuse the compiled cache).

## Download

```sh
hf download {repo_id} --local-dir {local_dir}
```

Pin a revision or the `{TAG_NAME}` tag in production rather than following `main`. Verify file integrity before loading:

```sh
cd {local_dir} && shasum -a 256 -c SHA256SUMS
```

## Execution Contract

- **Assets (`assets/`):**
  - `assets/h2o_lightning_4b_backbone_q4km_attn6.aimodel`: dynamic-shape Qwen3.5-4B hybrid backbone (`max_decide_seq = 16384`, `box_ctx = 4096`, `res_tap_layers = [10, 16, 21, 26]`). See `backbone_metadata.json` for exact entrypoint signatures and `readout_token_ids`.
  - `assets/h2o_lightning_4b_vision_fp16w32.aimodel`: shared-weight 24-block ViT exposing six bucket entrypoints (`encode_s448`, `encode_l960x544`, `encode_p544x960`, `encode_s896`, `encode_l1280x736`, `encode_p736x1280`). See `vision_metadata.json` for exact patch/token dimensions.
- **Serving contract:** Render prompts with `tokenizer/` and `serve_config.json`, apply 3-plane interleaved M-RoPE (`[11, 11, 10]`, `theta = 1e7`), pass the four residual taps into `calhead_4b_yfr.npz` (MD5-verified), and apply `noul_floor = 0.801`, `idk.cutoff = 0.80`, and `Box` JSON FSM + Platt calibration per `serve_config.json`.

## Quality

Evaluated against the authoritative upstream BF16 / FP32 PyTorch model (`receipts/`):

| Benchmark | Result | Max / Mean Drift vs BF16 Oracle |
| --- | --- | --- |
| Startup two-way probe (`G2`) | `sep = 0.2067` (≥ 0.15), `repeat_bit_equal = true` | `raw_dp = 0.0187`, `yfr_dp = 0.0265` |
| `dev` decide split (`10` items) | **10 / 10** top-1 match | mean `raw_dp = 0.0072` (max `0.0238`), mean `yfr_dp = 0.0085` |
| Untouched `heldout` decide split (`7` items) | **7 / 7** top-1 match | mean `raw_dp = 0.0144` (max `0.0417`), mean `yfr_dp = 0.0094` |
| `Box` localization (`5` items, `box_ctx = 4096`, incl. absent target) | **5 / 5** valid JSON | `dev` GT IoU **0.9677**, `heldout` GT IoU **0.9765**, absent `present = 0.044` (BF16 `0.034`) |
| 6-bucket Vision Tower (`G1` vs HF FP32) | **6 / 6** pass | worst image cosine **0.99999998**, worst token row **0.9999997** |
| Swift vs Python Core AI parity (`G5`) | **17 / 17** decide, **5 / 5** Box exact | max `raw_dp = 0.0019` |

## Speed

Measured on an Apple M4 Max (macOS 27.2.1):

| Workload | Latency | Notes |
| --- | ---: | --- |
| Cold load / specialization | 15–53 s | Universal `.aimodel` local GPU specialization |
| Full 22-item gate suite + probe | 144.95 s | End-to-end Swift CLI (`gate-g5`) |
| Text `S ≈ 109` (warm median) | 167.1 ms | Min 163.0 ms |
| Image `s448` / `l960x544` / `l1280x736` total | 409.5 / 620.8 / ~1,150 ms | Vision: 70 / 182 / 650+ ms |
| `Box` localization (`960×544`, warm) | 1,910 ms | `box_ctx = 4096` |

## Files

- `assets/h2o_lightning_4b_backbone_q4km_attn6.aimodel/` & `assets/h2o_lightning_4b_vision_fp16w32.aimodel/`: portable Apple Core AI model packages (`3.39 GiB` combined).
- `backbone_metadata.json`, `vision_metadata.json`, `quant_config.yaml`, `descriptor.json`: entrypoint metadata, quantization recipe, and upstream revision.
- `serve_config.json`, `tokenizer_contract.json`, `calhead_4b_yfr.json`, `calhead_4b_yfr.npz`, `tokenizer/`: verbatim upstream H2O `{UPSTREAM_VER}` serving contract, tokenizer, and residual calibrator.
- `receipts/gate_vision_g1.json`, `receipts/gate_g2_g3_g4_q4km_attn6.json`, `receipts/gate_swift_g5.json`: full oracle parity receipts.
- `SHA256SUMS`: SHA-256 digests of every file in this repository.
- `LICENSE`, `LICENSE-APACHE-2.0`, `LICENSE-cygnet`, `LICENSE-flexdm`, `LICENSE-wcole3`, `NOTICE`.

{LICENSE_SECTION}"""


def run_preflight_audit(stage_dir: Path, repo_id: str) -> None:
    print(f"=== Pre-flight audit: {repo_id} ({stage_dir}) ===", flush=True)
    required = [
        "README.md",
        "LICENSE",
        "LICENSE-APACHE-2.0",
        "LICENSE-cygnet",
        "LICENSE-flexdm",
        "LICENSE-wcole3",
        "NOTICE",
        "descriptor.json",
        "SHA256SUMS",
        "serve_config.json",
        "tokenizer_contract.json",
        "calhead_4b_yfr.json",
        "calhead_4b_yfr.npz",
        "tokenizer/tokenizer.json",
    ]
    for rel in required:
        p = stage_dir / rel
        if not p.exists():
            raise RuntimeError(f"[{repo_id}] Missing required file: {rel}")

    # 1. Zero symlinks
    symlinks = [p for p in stage_dir.rglob("*") if p.is_symlink()]
    if symlinks:
        raise RuntimeError(f"[{repo_id}] Found symlinks in staged dir: {symlinks}")

    # 2. Zero leaked local paths across text/json/md files
    forbidden = re.compile(r"(/Users/|/home/|C:\\Users\\)")
    for p in stage_dir.rglob("*"):
        if p.is_file() and p.suffix in (".md", ".json", ".yaml", ".yml", ".txt", "") and p.stat().st_size < 2_000_000:
            if p.name in ("LICENSE", "LICENSE-APACHE-2.0", "LICENSE-cygnet", "LICENSE-flexdm", "LICENSE-wcole3", "NOTICE", "SHA256SUMS") or p.suffix in (".md", ".json", ".yaml", ".yml"):
                text = p.read_text(encoding="utf-8", errors="replace")
                m = forbidden.search(text)
                if m:
                    raise RuntimeError(f"[{repo_id}] Leaked local path '{m.group(0)}' in {p.relative_to(stage_dir)}")

    # 3. Validate YAML frontmatter basics
    readme_text = (stage_dir / "README.md").read_text(encoding="utf-8")
    if not readme_text.startswith("---\n"):
        raise RuntimeError(f"[{repo_id}] README.md missing YAML frontmatter")
    fm = readme_text.split("---\n", 2)[1]
    for needle in ("license: apache-2.0", f"base_model: {UPSTREAM_REPO}", "base_model_relation: quantized"):
        if needle not in fm:
            raise RuntimeError(f"[{repo_id}] README.md frontmatter missing '{needle}'")

    # 4. Verify every SHA256SUMS line matches disk AND every file is listed
    recorded: dict[str, str] = {}
    for line in (stage_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        recorded[rel] = digest

    actual_files = {
        p.relative_to(stage_dir).as_posix()
        for p in stage_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    if set(recorded.keys()) != actual_files:
        missing = actual_files - set(recorded.keys())
        extra = set(recorded.keys()) - actual_files
        raise RuntimeError(f"[{repo_id}] SHA256SUMS mismatch! missing={missing} extra={extra}")

    for rel, expected_digest in recorded.items():
        actual_digest = pr.sha256_file(stage_dir / rel)
        if actual_digest != expected_digest:
            raise RuntimeError(f"[{repo_id}] Checksum mismatch on {rel}")

    total_bytes = sum((stage_dir / rel).stat().st_size for rel in actual_files)
    print(
        f"  [PASS] {len(actual_files)} files ({total_bytes / (1024**3):.3f} GiB), "
        f"0 symlinks, 0 local paths, all {len(recorded)} SHA-256 digests verified.",
        flush=True,
    )


def run_cmd(cmd: list[str]) -> str:
    print(f"  $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return proc.stdout.strip()


def stage_target(key: str, staging_root: Path, model_dir: Path) -> Path:
    if key == "metal-q4q8":
        stage_dir = pr.package_metal(model_dir, compact=False, out_dir=staging_root, materialize=True)
        (stage_dir / "README.md").write_text(build_metal_card(compact=False), encoding="utf-8")
    elif key == "metal-q4":
        stage_dir = pr.package_metal(model_dir, compact=True, out_dir=staging_root, materialize=True)
        (stage_dir / "README.md").write_text(build_metal_card(compact=True), encoding="utf-8")
    elif key == "coreai-q4km":
        stage_dir = pr.package_coreai(model_dir, out_dir=staging_root, materialize=True)
        (stage_dir / "README.md").write_text(build_coreai_card(), encoding="utf-8")
    else:
        raise ValueError(f"Unknown target key: {key}")

    # Recompute SHA256SUMS so README.md is included and verified too
    pr.write_sha256sums(stage_dir)
    return stage_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--targets",
        nargs="+",
        choices=list(TARGETS.keys()) + ["all"],
        default=["all"],
    )
    ap.add_argument("--staging-root", type=Path, default=ROOT / "work/hf_staging")
    ap.add_argument("--dry-run", action="store_true", help="Stage and audit only; do not contact Hugging Face Hub")
    ap.add_argument("--keep-staging", action="store_true", help="Keep work/hf_staging after upload")
    args = ap.parse_args()

    keys = list(TARGETS.keys()) if "all" in args.targets else args.targets
    model_dir = ROOT / "models" / "h2o-lightning-4b-v2.0.3"
    args.staging_root.mkdir(parents=True, exist_ok=True)

    staged: list[tuple[str, str, Path]] = []
    for k in keys:
        repo_id = TARGETS[k]
        sdir = stage_target(k, args.staging_root, model_dir)
        run_preflight_audit(sdir, repo_id)
        staged.append((k, repo_id, sdir))

    if args.dry_run:
        print("\nDry run complete — all staged repos passed pre-flight audit.")
        return

    hf_bin = shutil.which("hf")
    if not hf_bin:
        raise RuntimeError("`hf` CLI not found in PATH")

    for k, repo_id, sdir in staged:
        print(f"\n=== Publishing {repo_id} (private) ===", flush=True)
        run_cmd([hf_bin, "repos", "create", repo_id, "--type", "model", "--private", "--exist-ok"])
        run_cmd([
            hf_bin, "upload", repo_id, str(sdir), ".",
            "--commit-message", f"Initial {UPSTREAM_VER} Apple Silicon release ({k})",
        ])
        run_cmd([
            hf_bin, "repos", "tag", "create", repo_id, TAG_NAME,
            "--message", f"H2O-Lightning-4B {UPSTREAM_VER} (upstream {UPSTREAM_REV[:8]})",
        ])

    if not args.keep_staging and args.staging_root.exists():
        shutil.rmtree(args.staging_root)
        print(f"\nCleaned up staging directory {args.staging_root}")

    print("\nAll selected repos published privately and tagged! Flip to public after review with:")
    for _, repo_id, _ in staged:
        print(f"  hf repos settings {repo_id} --public")


if __name__ == "__main__":
    main()
