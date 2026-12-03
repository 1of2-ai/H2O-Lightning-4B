"""Assemble final macOS shipping bundles under `exports/release/`:
  1. `H2O-Lightning-4B-Metal-v2.0.3/`         — Primary bare-metal Metal 4 / MPP bundle (macOS 26.2+,
     4.075 GiB `affine_q4_q8_g32` zero-copy `mmap` `.h2ometal` + verbatim H2O assets + receipts + SHA256SUMS).
  2. `H2O-Lightning-4B-Metal-Compact-v2.0.3/` — Compact 8 GB-friendly Metal 4 / MPP bundle (macOS 26.2+,
     3.404 GiB `affine_q4_all_g32`, ~2.17 GiB active backbone + verbatim H2O assets + receipts + SHA256SUMS).
  3. `H2O-Lightning-4B-CoreAI-v2.0.3/`        — Reference universal portable `.aimodel` Core AI bundle (macOS 27.0+).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VERBATIM_H2O_FILES = (
    "serve_config.json",
    "tokenizer_contract.json",
    "calhead_4b_yfr.json",
    "calhead_4b_yfr.npz",
    "LICENSE",
    "NOTICE",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def copy_verbatim_h2o(model_dir: Path, dst: Path) -> None:
    for fname in VERBATIM_H2O_FILES:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, dst / fname)
    shutil.copytree(model_dir / "tokenizer", dst / "tokenizer")


def package_metal(model_dir: Path, compact: bool = False) -> None:
    if compact:
        weights_src = ROOT / "exports/metal/h2o_lightning_4b_q4_compact.h2ometal"
        rel = ROOT / "exports/release/H2O-Lightning-4B-Metal-Compact-v2.0.3"
        bundle_name = "H2O-Lightning-4B-Metal-Compact"
        receipt_files = (
            "receipts/gate_metal_vision_g1.json",
            "receipts/gate_metal_compact_all.json",
            "receipts/bench_metal_compact.json",
        )
        quant_desc = (
            "affine_q4_all_g32 (13x int8_g32 boundary layers 0 & 31, 187x uint4_g32 interior GDN/Full-Attn/MLP, "
            "49x FP16, per-row int8 embeddings, exact 283-row readout_lm_head; ~2.17 GiB active backbone for 8 GB+ Macs)"
        )
    else:
        weights_src = ROOT / "exports/metal/h2o_lightning_4b_q4q8.h2ometal"
        rel = ROOT / "exports/release/H2O-Lightning-4B-Metal-v2.0.3"
        bundle_name = "H2O-Lightning-4B-Metal"
        receipt_files = (
            "receipts/gate_metal_vision_g1.json",
            "receipts/gate_metal_all.json",
            "receipts/bench_metal.json",
        )
        quant_desc = (
            "affine_q4_q8_g32 (128x int8_g32, 72x uint4_g32, 49x FP16, per-row int8 embeddings, "
            "exact 283-row readout_lm_head; ~2.85 GiB active backbone)"
        )

    if not weights_src.exists():
        raise FileNotFoundError(f"Missing Metal weights archive: {weights_src}")

    if rel.exists():
        shutil.rmtree(rel)
    rel.mkdir(parents=True)

    copy_verbatim_h2o(model_dir, rel)

    # Copy Metal receipts
    (rel / "receipts").mkdir()
    for rname in receipt_files:
        p = ROOT / rname
        if p.exists():
            shutil.copy2(p, rel / "receipts" / p.name)

    # Symlink the single zero-copy mmap payload directly at bundle root for H2OMetalDecider(bundleDir:)
    (rel / weights_src.name).symlink_to(weights_src)
    w_bytes = weights_src.stat().st_size

    descriptor = {
        "name": bundle_name,
        "source_repo": "h2oai/H2O-Lightning-4B",
        "source_version": "v2.0.3",
        "license": "Apache-2.0",
        "min_os": {"macOS": "26.2"},
        "engine": "H2OLightningMetal (Swift 6.4 + Metal 4.0 + MetalPerformancePrimitives, zero third-party deps)",
        "hardware": "Apple Silicon Mac M1-M6+ (auto-profiled runtime dispatch: M1/M2 low-reg, M3/M4 Dynamic Caching, M5/M6 NAX)",
        "architecture": {
            "backbone": "Qwen3.5-4B hybrid (24x Chunked WY FP32-MMA/MPP GatedDeltaNet + 8x Metal 4 MPP FlashAttention-2 + Split-K GQA decode)",
            "quantization": quant_desc,
            "vision": "Qwen3.5 ViT FP16-GEMM / FP32-LN-residual + FP16 QKV + MPP FlashAttention-2 + GPU bit-exact Pillow BICUBIC across 6 buckets (s448, l960x544, p544x960, s896, l1280x736, p736x1280)",
            "box_ctx": 4096,
            "features": [
                "zero_copy_mmap_2ms_load",
                "aliased_lazy_gpu_scratch_65mib_8gb_mac",
                "runtime_m1_to_m6_chip_profiling",
                "m1_m2_low_register_fa2_and_swiglu_fallback",
                "m5_m6_nax_native_int8_uint4_mpp_and_mpp_gdn",
                "splitk_gqa_decode_attention",
                "two_way_bidirectional",
                "yfr_residual_calibrator",
                "noul_floor_0.801",
                "idk_cutoff_0.80",
                "wide_labels_255",
                "box_constrained_json_platt",
                "multi_image_up_to_4",
                "reusable_gpu_encoded_image_buffer",
                "zero_blit_prefix_session",
                "packed_multi_request_batching",
            ],
        },
        "total_bundle_bytes": w_bytes,
        "total_bundle_gib": round(w_bytes / (1024**3), 3),
        "weights_file": weights_src.name,
    }
    (rel / "descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n")

    lines = []
    for f in sorted(rel.rglob("*")):
        if f.is_file() and not f.is_symlink() and f.name != "SHA256SUMS":
            lines.append(f"{sha256_file(f)}  {f.relative_to(rel)}")
    lines.append(f"{sha256_file(weights_src)}  {weights_src.name}")
    (rel / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(
        f"Packaged {bundle_name} macOS release bundle at {rel} "
        f"({descriptor['total_bundle_gib']} GiB single .h2ometal payload, {len(lines)} SHA256 entries)"
    )


def package_coreai(model_dir: Path) -> None:
    rel = ROOT / "exports/release/H2O-Lightning-4B-CoreAI-v2.0.3"
    if rel.exists():
        shutil.rmtree(rel)
    rel.mkdir(parents=True)

    copy_verbatim_h2o(model_dir, rel)

    (rel / "receipts").mkdir()
    for rname in (
        "receipts/gate_vision_g1.json",
        "receipts/gate_g2_g3_g4_q4km_attn6.json",
        "receipts/gate_swift_g5.json",
    ):
        p = ROOT / rname
        if p.exists():
            shutil.copy2(p, rel / "receipts" / p.name)

    backbone_meta = json.loads((ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6_metadata.json").read_text())
    vision_meta = json.loads((ROOT / "exports/vision/vision_metadata.json").read_text())
    shutil.copy2(
        ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6_metadata.json",
        rel / "backbone_metadata.json",
    )
    shutil.copy2(ROOT / "exports/vision/vision_metadata.json", rel / "vision_metadata.json")
    shutil.copy2(ROOT / "configs/dynamic_q4_km_attn6.yaml", rel / "quant_config.yaml")

    assets_dir = rel / "assets"
    assets_dir.mkdir()
    vision_aimodel = ROOT / "exports/vision/h2o_lightning_4b_vision_fp16w32.aimodel"
    backbone_aimodel = ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6.aimodel"
    asset_map = {
        vision_aimodel.name: vision_aimodel,
        backbone_aimodel.name: backbone_aimodel,
    }
    asset_inventory = []
    for name, src in asset_map.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing portable model asset: {src}")
        (assets_dir / name).symlink_to(src)
        sz = dir_size(src)
        asset_inventory.append({
            "name": name,
            "format": "portable_aimodel",
            "bytes": sz,
            "gib": round(sz / (1024**3), 3),
        })

    total_bytes = sum(a["bytes"] for a in asset_inventory)
    descriptor = {
        "name": "H2O-Lightning-4B-CoreAI",
        "source_repo": "h2oai/H2O-Lightning-4B",
        "source_version": "v2.0.3",
        "license": "Apache-2.0",
        "min_os": {"macOS": "27.2"},
        "hardware": "Apple Silicon Mac (universal portable .aimodel — specializes onto local GPU via Core AI)",
        "architecture": {
            "backbone": "Qwen3.5-4B hybrid (24x GatedDeltaNet + 8x Full-Attn), dynamic nn.Linear + native GatedDeltaUpdate",
            "quantization": "q4_km_attn6 (128x 6-bit k-means, 72x 4-bit k-means, 49x FP16, int8 embeddings, FP16 300-row readout_lm_head)",
            "vision": (
                f"Qwen3.5 ViT FP16-storage / FP32-compute, {len(vision_meta['buckets'])} shared-weight aspect buckets "
                f"({', '.join(b['name'] for b in vision_meta['buckets'])})"
            ),
            "max_decide_seq": backbone_meta.get("max_decide_seq", 16384),
            "box_ctx": backbone_meta.get("box_ctx", 4096),
        },
        "total_bundle_bytes": total_bytes,
        "total_bundle_gib": round(total_bytes / (1024**3), 3),
        "assets": asset_inventory,
    }
    (rel / "descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n")

    lines = []
    for f in sorted(rel.rglob("*")):
        if f.is_file() and not f.is_symlink() and f.name != "SHA256SUMS":
            lines.append(f"{sha256_file(f)}  {f.relative_to(rel)}")
    for label, p in asset_map.items():
        for inner in sorted(p.rglob("*")):
            if inner.is_file():
                lines.append(f"{sha256_file(inner)}  assets/{label}/{inner.relative_to(p)}")
    (rel / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(
        f"Packaged Core AI macOS release bundle at {rel} "
        f"({descriptor['total_bundle_gib']} GiB across {len(asset_inventory)} universal .aimodel assets, {len(lines)} SHA256 entries)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("metal", "metal-compact", "coreai", "all"), default="all")
    args = ap.parse_args()
    model_dir = ROOT / "models" / "h2o-lightning-4b-v2.0.3"
    if args.target in ("metal", "all"):
        package_metal(model_dir, compact=False)
    if args.target in ("metal-compact", "all"):
        package_metal(model_dir, compact=True)
    if args.target in ("coreai", "all"):
        package_coreai(model_dir)


if __name__ == "__main__":
    main()
