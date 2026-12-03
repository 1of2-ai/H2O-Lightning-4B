"""Assemble final shipping bundle under `exports/release/H2O-Lightning-4B-CoreAI-v2.0.3/`
with descriptor.json, verbatim H2O v2.0.3 assets, gate receipts G0-G5, and SHA256SUMS."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def main() -> None:
    model_dir = ROOT / "models" / "h2o-lightning-4b-v2.0.3"
    rel = ROOT / "exports" / "release" / "H2O-Lightning-4B-CoreAI-v2.0.3"
    if rel.exists():
        shutil.rmtree(rel)
    rel.mkdir(parents=True)

    # 1. Copy verbatim H2O v2.0.3 contract, tokenizer, calibrator, and license files
    for fname in (
        "serve_config.json",
        "tokenizer_contract.json",
        "calhead_4b_yfr.json",
        "calhead_4b_yfr.npz",
        "LICENSE",
        "NOTICE",
    ):
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, rel / fname)
    shutil.copytree(model_dir / "tokenizer", rel / "tokenizer")

    # 2. Copy metadata + configs + gate receipts
    (rel / "receipts").mkdir()
    for rname in (
        "work/gate_vision_g1.json",
        "work/gate_g2_g3_g4_q4km_attn6.json",
        "work/gate_swift_g5.json",
        "work/dev_eval_q4_km.json",
        "work/dev_eval_q4_km_attn6.json",
    ):
        p = ROOT / rname
        if p.exists():
            shutil.copy2(p, rel / "receipts" / p.name)

    shutil.copy2(
        ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6_metadata.json",
        rel / "backbone_metadata.json",
    )
    shutil.copy2(
        ROOT / "exports/vision/vision_metadata.json",
        rel / "vision_metadata.json",
    )
    shutil.copy2(ROOT / "configs/dynamic_q4_km_attn6.yaml", rel / "quant_config.yaml")

    # 3. Record portable + AOT closure inventory (symlinked locally to avoid duplicating ~15 GB on disk,
    #    with exact byte sizes and SHA256 hashes of every key payload!)
    assets_dir = rel / "assets"
    assets_dir.mkdir()
    asset_map = {
        "h2o_lightning_4b_vision_fp16w32.aimodel": ROOT / "exports/vision/h2o_lightning_4b_vision_fp16w32.aimodel",
        "h2o_lightning_4b_backbone_q4km_attn6.aimodel": ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6.aimodel",
    }
    aot_inventory = []
    for plat_arch, p in (
        ("macOS_h16c_vision", ROOT / "exports/vision/aot_mac/h2o_lightning_4b_vision_fp16w32.h16c.aimodelc"),
        ("iOS_h16p_vision", ROOT / "exports/vision/aot_ios_h16p/h2o_lightning_4b_vision_fp16w32.h16p.aimodelc"),
        ("iOS_h17p_vision", ROOT / "exports/vision/aot_ios_h17p/h2o_lightning_4b_vision_fp16w32.h17p.aimodelc"),
        ("iOS_h18p_vision", ROOT / "exports/vision/aot_ios_h18p/h2o_lightning_4b_vision_fp16w32.h18p.aimodelc"),
        ("iOS_h19p_vision", ROOT / "exports/vision/aot_ios_h19p/h2o_lightning_4b_vision_fp16w32.h19p.aimodelc"),
        ("macOS_h16c_backbone", ROOT / "exports/backbone/aot_macos_h16c/h2o_lightning_4b_backbone_q4km_attn6.h16c.aimodelc"),
        ("iOS_h16p_backbone", ROOT / "exports/backbone/aot_ios_h16p/h2o_lightning_4b_backbone_q4km_attn6.h16p.aimodelc"),
        ("iOS_h17p_backbone", ROOT / "exports/backbone/aot_ios_h17p/h2o_lightning_4b_backbone_q4km_attn6.h17p.aimodelc"),
        ("iOS_h18p_backbone", ROOT / "exports/backbone/aot_ios_h18p/h2o_lightning_4b_backbone_q4km_attn6.h18p.aimodelc"),
        ("iOS_h19p_backbone", ROOT / "exports/backbone/aot_ios_h19p/h2o_lightning_4b_backbone_q4km_attn6.h19p.aimodelc"),
    ):
        if p.exists():
            link = assets_dir / p.name
            if not link.exists():
                link.symlink_to(p)
            aot_inventory.append({"tag": plat_arch, "name": p.name, "bytes": dir_size(p), "gb": round(dir_size(p) / (1024**3), 3)})

    for name, src in asset_map.items():
        if src.exists():
            (assets_dir / name).symlink_to(src)

    # 4. Write descriptor.json
    descriptor = {
        "name": "H2O-Lightning-4B-CoreAI",
        "source_repo": "h2oai/H2O-Lightning-4B",
        "source_version": "v2.0.3",
        "license": "Apache-2.0",
        "min_os": {"iOS": "27.2", "macOS": "27.2"},
        "architecture": {
            "backbone": "Qwen3.5-4B hybrid (24x GatedDeltaNet + 8x Full-Attn), dynamic nn.Linear + native GatedDeltaUpdate",
            "quantization": "q4_km_attn6 (128x 6-bit k-means, 72x 4-bit k-means, 49x FP16, int8 embeddings, FP16 300-row readout_lm_head)",
            "vision": "Qwen3.5 ViT FP16-storage / FP32-compute, 4 shared-weight aspect buckets (s448, l960x544, p544x960, s896)",
            "features": ["two_way_bidirectional", "yfr_residual_calibrator", "noul_floor_0.801", "idk_cutoff_0.80", "wide_labels_255", "box_constrained_json_platt", "multi_image_up_to_4"],
        },
        "total_per_device_bytes": (
            dir_size(ROOT / "exports/backbone/aot_ios_h16p/h2o_lightning_4b_backbone_q4km_attn6.h16p.aimodelc")
            + dir_size(ROOT / "exports/vision/aot_ios_h16p/h2o_lightning_4b_vision_fp16w32.h16p.aimodelc")
        ),
        "total_per_device_gib": round(
            (
                dir_size(ROOT / "exports/backbone/aot_ios_h16p/h2o_lightning_4b_backbone_q4km_attn6.h16p.aimodelc")
                + dir_size(ROOT / "exports/vision/aot_ios_h16p/h2o_lightning_4b_vision_fp16w32.h16p.aimodelc")
            )
            / (1024**3),
            3,
        ),
        "aot_closures": aot_inventory,
    }
    (rel / "descriptor.json").write_text(json.dumps(descriptor, indent=2))

    # 5. Generate SHA256SUMS over all regular metadata/contract/receipt files + portable model hashes
    lines = []
    for f in sorted(rel.rglob("*")):
        if f.is_file() and not f.is_symlink() and f.name != "SHA256SUMS":
            lines.append(f"{sha256_file(f)}  {f.relative_to(rel)}")
    for label, p in asset_map.items():
        if p.exists():
            for inner in sorted(p.rglob("*")):
                if inner.is_file():
                    lines.append(f"{sha256_file(inner)}  assets/{label}/{inner.relative_to(p)}")
    (rel / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"Packaged release bundle at {rel} ({len(aot_inventory)} AOT closures, {len(lines)} SHA256 entries)")


if __name__ == "__main__":
    main()
