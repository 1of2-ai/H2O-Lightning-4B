"""Assemble final macOS shipping bundles under `exports/release/` (or a custom staging dir):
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
import os
import shutil
import struct
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_REPO = "h2oai/h2o-lightning-4b"
UPSTREAM_REVISION = "6caf07cd88248400333048bf02f91953c0b453f9"
UPSTREAM_VERSION = "v2.0.3"

VERBATIM_H2O_FILES = (
    "serve_config.json",
    "tokenizer_contract.json",
    "calhead_4b_yfr.json",
    "calhead_4b_yfr.npz",
    "LICENSE",
    "LICENSE-APACHE-2.0",
    "LICENSE-cygnet",
    "LICENSE-flexdm",
    "LICENSE-wcole3",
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


def link_or_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialize_tree(src: Path, dst: Path) -> None:
    if src.is_file():
        link_or_copy_file(src, dst)
        return
    dst.mkdir(parents=True, exist_ok=True)
    for inner in sorted(src.rglob("*")):
        rel = inner.relative_to(src)
        target = dst / rel
        if inner.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif inner.is_file():
            link_or_copy_file(inner, target)


def copy_verbatim_h2o(model_dir: Path, dst: Path, derivative_notice_header: str) -> None:
    for fname in VERBATIM_H2O_FILES:
        src = model_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required upstream file: {src}")
        shutil.copy2(src, dst / fname)
    shutil.copytree(model_dir / "tokenizer", dst / "tokenizer")

    upstream_notice = (model_dir / "NOTICE").read_text(encoding="utf-8")
    combined_notice = (
        derivative_notice_header.rstrip()
        + "\n\n"
        + "=" * 72
        + "\nUpstream NOTICE (h2oai/h2o-lightning-4b, verbatim):\n"
        + "=" * 72
        + "\n\n"
        + upstream_notice
    )
    (dst / "NOTICE").write_text(combined_notice, encoding="utf-8")


def write_sha256sums(bundle_dir: Path, symlink_extras: list[tuple[Path, str]] | None = None) -> int:
    entries: list[tuple[str, str]] = []
    for f in sorted(bundle_dir.rglob("*")):
        if f.is_file() and not f.is_symlink() and f.name != "SHA256SUMS":
            rel = f.relative_to(bundle_dir).as_posix()
            entries.append((rel, sha256_file(f)))
    if symlink_extras:
        for real_path, rel_label in symlink_extras:
            entries.append((rel_label, sha256_file(real_path)))
    entries.sort(key=lambda x: x[0])
    lines = [f"{digest}  {rel}" for rel, digest in entries]
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def read_h2ometal_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        prefix = f.read(32)
        if len(prefix) != 32 or prefix[:8] != b"H2OMETL1":
            raise ValueError(f"Invalid .h2ometal magic in {path}")
        header_len, data_offset, total_bytes = struct.unpack("<QQQ", prefix[8:32])
        if header_len == 0 or 32 + header_len > data_offset:
            raise ValueError(f"Corrupt .h2ometal header framing in {path}")
        raw_header = f.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"Truncated .h2ometal header in {path}")
    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Non-object .h2ometal header in {path}")
    actual_size = path.stat().st_size
    if total_bytes != actual_size:
        raise ValueError(f".h2ometal total_bytes={total_bytes} != file size {actual_size} in {path}")
    return header


def copy_sanitized_receipt(src: Path, dst: Path) -> None:
    if src.name == "gate_vision_g1.json":
        data = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(data.get("asset"), str):
            data["asset"] = f"assets/{Path(data['asset']).name}"
        dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    elif src.name.startswith("gate_metal") and src.suffix == ".json":
        data = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(data.get("weights"), str):
            w_path = Path(data["weights"])
            if w_path.is_absolute():
                data["weights"] = w_path.name
        dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    else:
        shutil.copy2(src, dst)


def package_metal(
    model_dir: Path,
    compact: bool = False,
    out_dir: Path | None = None,
    materialize: bool = False,
) -> Path:
    base_out = out_dir or (ROOT / "exports/release")
    if compact:
        weights_src = ROOT / "exports/metal/h2o_lightning_4b_q4_compact.h2ometal"
        rel = base_out / ("h2o-lightning-4b-metal-q4" if out_dir else "H2O-Lightning-4B-Metal-Compact-v2.0.3")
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
        notice_header = (
            f"H2O-Lightning-4B Compact (Metal 4 / MPP, affine_q4_all_g32)\n"
            f"Copyright 2026. Licensed under the Apache License, Version 2.0.\n\n"
            f"Converted from {UPSTREAM_REPO} ({UPSTREAM_VERSION}, revision {UPSTREAM_REVISION})\n"
            f"by H2O.ai (Apache-2.0), a fine-tune of Qwen/Qwen3.5-4B (Apache-2.0).\n"
            f"Weights in {weights_src.name} are requantized (13 boundary layer-0/31 projections in symmetric\n"
            f"per-group-32 int8, 187 interior projections in asymmetric per-group-32 uint4, 49 projections in FP16,\n"
            f"per-row int8 embeddings, FP16 vision tower) and re-laid out into the single-file H2OMETL1 archive\n"
            f"for a native Swift + Metal 4 runtime. Tokenizer, serve_config.json, tokenizer_contract.json, and\n"
            f"calhead_4b_yfr.{{json,npz}} are carried verbatim from upstream.\n\n"
            f"Not an official H2O.ai, Qwen, or Apple release and not endorsed by those organizations."
        )
    else:
        weights_src = ROOT / "exports/metal/h2o_lightning_4b_q4q8.h2ometal"
        rel = base_out / ("h2o-lightning-4b-metal-q4q8" if out_dir else "H2O-Lightning-4B-Metal-v2.0.3")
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
        notice_header = (
            f"H2O-Lightning-4B Standard (Metal 4 / MPP, affine_q4_q8_g32)\n"
            f"Copyright 2026. Licensed under the Apache License, Version 2.0.\n\n"
            f"Converted from {UPSTREAM_REPO} ({UPSTREAM_VERSION}, revision {UPSTREAM_REVISION})\n"
            f"by H2O.ai (Apache-2.0), a fine-tune of Qwen/Qwen3.5-4B (Apache-2.0).\n"
            f"Weights in {weights_src.name} are requantized (128 attention, boundary MLP, and sensitive down_proj\n"
            f"layers in symmetric per-group-32 int8, 72 interior MLP layers in asymmetric per-group-32 uint4,\n"
            f"49 projections in FP16, per-row int8 embeddings, FP16 vision tower) and re-laid out into the\n"
            f"single-file H2OMETL1 archive for a native Swift + Metal 4 runtime. Tokenizer, serve_config.json,\n"
            f"tokenizer_contract.json, and calhead_4b_yfr.{{json,npz}} are carried verbatim from upstream.\n\n"
            f"Not an official H2O.ai, Qwen, or Apple release and not endorsed by those organizations."
        )

    if not weights_src.exists():
        raise FileNotFoundError(f"Missing Metal weights archive: {weights_src}")

    expected_recipe = "affine_q4_all_g32" if compact else "affine_q4_q8_g32"
    header = read_h2ometal_header(weights_src)
    actual_recipe = header.get("recipe")
    if actual_recipe != expected_recipe:
        raise ValueError(
            f"Weights recipe mismatch for {bundle_name}: {weights_src.name} has "
            f"recipe='{actual_recipe}' (expected '{expected_recipe}')"
        )

    if rel.exists():
        shutil.rmtree(rel)
    rel.mkdir(parents=True)

    copy_verbatim_h2o(model_dir, rel, notice_header)

    (rel / "receipts").mkdir()
    for rname in receipt_files:
        p = ROOT / rname
        if p.exists():
            copy_sanitized_receipt(p, rel / "receipts" / p.name)

    symlink_extras: list[tuple[Path, str]] = []
    if materialize:
        link_or_copy_file(weights_src, rel / weights_src.name)
    else:
        (rel / weights_src.name).symlink_to(os.path.relpath(weights_src, rel))
        symlink_extras.append((weights_src, weights_src.name))
    w_bytes = weights_src.stat().st_size

    descriptor = {
        "name": bundle_name,
        "source_repo": UPSTREAM_REPO,
        "source_version": UPSTREAM_VERSION,
        "source_revision": UPSTREAM_REVISION,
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
    (rel / "descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")

    n_hashes = write_sha256sums(rel, symlink_extras)
    print(
        f"Packaged {bundle_name} macOS release bundle at {rel} "
        f"({descriptor['total_bundle_gib']} GiB single .h2ometal payload, {n_hashes} SHA256 entries, materialize={materialize})"
    )
    return rel


def package_coreai(
    model_dir: Path,
    out_dir: Path | None = None,
    materialize: bool = False,
) -> Path:
    base_out = out_dir or (ROOT / "exports/release")
    rel = base_out / ("h2o-lightning-4b-coreai-q4km" if out_dir else "H2O-Lightning-4B-CoreAI-v2.0.3")
    if rel.exists():
        shutil.rmtree(rel)
    rel.mkdir(parents=True)

    notice_header = (
        f"H2O-Lightning-4B Reference (Apple Core AI .aimodel, q4_km_attn6)\n"
        f"Copyright 2026. Licensed under the Apache License, Version 2.0.\n\n"
        f"Converted from {UPSTREAM_REPO} ({UPSTREAM_VERSION}, revision {UPSTREAM_REVISION})\n"
        f"by H2O.ai (Apache-2.0), a fine-tune of Qwen/Qwen3.5-4B (Apache-2.0).\n"
        f"Weights in assets/ are exported as universal Apple Core AI .aimodel bundles (128 projections in\n"
        f"6-bit k-means, 72 interior MLP projections in 4-bit k-means, 49 projections in FP16, per-row int8\n"
        f"embeddings, FP16/W32 6-bucket vision tower). Tokenizer, serve_config.json, tokenizer_contract.json,\n"
        f"and calhead_4b_yfr.{{json,npz}} are carried verbatim from upstream.\n\n"
        f"Not an official H2O.ai, Qwen, or Apple release and not endorsed by those organizations.\n"
        f"Core AI: Apple; see its terms."
    )
    copy_verbatim_h2o(model_dir, rel, notice_header)

    (rel / "receipts").mkdir()
    for rname in (
        "receipts/gate_vision_g1.json",
        "receipts/gate_g2_g3_g4_q4km_attn6.json",
        "receipts/gate_swift_g5.json",
    ):
        p = ROOT / rname
        if p.exists():
            copy_sanitized_receipt(p, rel / "receipts" / p.name)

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
    symlink_extras: list[tuple[Path, str]] = []
    for name, src in asset_map.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing portable model asset: {src}")
        if materialize:
            materialize_tree(src, assets_dir / name)
        else:
            (assets_dir / name).symlink_to(os.path.relpath(src, assets_dir))
            for inner in sorted(src.rglob("*")):
                if inner.is_file():
                    symlink_extras.append((inner, f"assets/{name}/{inner.relative_to(src).as_posix()}"))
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
        "source_repo": UPSTREAM_REPO,
        "source_version": UPSTREAM_VERSION,
        "source_revision": UPSTREAM_REVISION,
        "license": "Apache-2.0",
        "min_os": {"macOS": "27.0"},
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
    (rel / "descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")

    n_hashes = write_sha256sums(rel, symlink_extras)
    print(
        f"Packaged Core AI macOS release bundle at {rel} "
        f"({descriptor['total_bundle_gib']} GiB across {len(asset_inventory)} universal .aimodel assets, {n_hashes} SHA256 entries, materialize={materialize})"
    )
    return rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("metal", "metal-compact", "coreai", "all"), default="all")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional staging output directory")
    ap.add_argument(
        "--materialize",
        action="store_true",
        help="Hardlink/copy large assets instead of symlinking (required for Hugging Face uploads)",
    )
    args = ap.parse_args()
    model_dir = ROOT / "models" / "h2o-lightning-4b-v2.0.3"
    if args.target in ("metal", "all"):
        package_metal(model_dir, compact=False, out_dir=args.out_dir, materialize=args.materialize)
    if args.target in ("metal-compact", "all"):
        package_metal(model_dir, compact=True, out_dir=args.out_dir, materialize=args.materialize)
    if args.target in ("coreai", "all"):
        package_coreai(model_dir, out_dir=args.out_dir, materialize=args.materialize)


if __name__ == "__main__":
    main()
