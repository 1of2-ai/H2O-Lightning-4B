"""Assemble final macOS 27.2+ shipping bundle under `exports/release/H2O-Lightning-4B-CoreAI-v2.0.3/`
with universal portable `.aimodel` assets (runs on all Apple Silicon Macs via on-device GPU specialization),
descriptor.json, verbatim H2O v2.0.3 assets, gate receipts G0-G5, and SHA256SUMS."""

from __future__ import annotations

import hashlib
import json
import shutil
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

    backbone_meta = json.loads((ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6_metadata.json").read_text())
    vision_meta = json.loads((ROOT / "exports/vision/vision_metadata.json").read_text())
    shutil.copy2(
        ROOT / "exports/backbone/h2o_lightning_4b_backbone_q4km_attn6_metadata.json",
        rel / "backbone_metadata.json",
    )
    shutil.copy2(
        ROOT / "exports/vision/vision_metadata.json",
        rel / "vision_metadata.json",
    )
    shutil.copy2(ROOT / "configs/dynamic_q4_km_attn6.yaml", rel / "quant_config.yaml")

    # 3. Link universal portable `.aimodel` assets (single bundle for all Apple Silicon Macs M1-M6+)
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

    # 4. Write descriptor.json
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
            "features": [
                "two_way_bidirectional",
                "yfr_residual_calibrator",
                "noul_floor_0.801",
                "idk_cutoff_0.80",
                "wide_labels_255",
                "box_constrained_json_platt",
                "multi_image_up_to_4",
                "desktop_high_res_vision_buckets",
            ],
        },
        "total_bundle_bytes": total_bytes,
        "total_bundle_gib": round(total_bytes / (1024**3), 3),
        "assets": asset_inventory,
    }
    (rel / "descriptor.json").write_text(json.dumps(descriptor, indent=2))

    # 5. Generate SHA256SUMS over all regular metadata/contract/receipt files + portable model payloads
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
        f"Packaged macOS release bundle at {rel} "
        f"({descriptor['total_bundle_gib']} GiB across {len(asset_inventory)} universal .aimodel assets, {len(lines)} SHA256 entries)"
    )


if __name__ == "__main__":
    main()
