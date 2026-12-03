"""Export shared-weight multi-bucket Qwen3.5 Vision Encoder (`vision.aimodel`) for Core AI."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Sequence

import torch
from coreai.authoring import AIProgram
from coreai_models.export.mlir_ops import register_custom_torch_lowering, remove_functionalization
from coreai_torch import TorchConverter

from .host import VISION_BUCKETS, VISION_BUCKETS_BY_NAME, VisionBucket
from .vision_model import Qwen35VisionEncoderFP16W32


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def export_vision_aimodel(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    bucket_names: Sequence[str] | None = None,
    name: str = "h2o_lightning_4b_vision_fp16w32",
) -> Path:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    buckets: list[VisionBucket] = (
        [VISION_BUCKETS_BY_NAME[b] for b in bucket_names]
        if bucket_names is not None
        else list(VISION_BUCKETS)
    )

    t0 = time.time()
    model = Qwen35VisionEncoderFP16W32.from_local_checkpoint(model_dir)
    print(f"Loaded Qwen35VisionEncoderFP16W32 in {time.time() - t0:.2f}s")

    decomp = torch.export.default_decompositions()
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    register_custom_torch_lowering(converter)

    with torch.no_grad():
        for b in buckets:
            print(f"Tracing encode_{b.name} ({b.width}x{b.height} -> {b.num_patches} patches -> {b.num_tokens} tokens)...")
            model.bake_bucket(b)
            sample = torch.zeros(b.num_patches, 1536, dtype=torch.float32)
            prog = torch.export.export(model, args=(sample,), dynamic_shapes=None)
            prog = prog.run_decompositions(decomp)
            remove_functionalization(prog)
            converter.add_exported_program(
                prog,
                input_names=["patches"],
                output_names=["image_embeds"],
                entrypoint_name=f"encode_{b.name}",
            )

    print("Converting multi-bucket vision tower to Core AI AIProgram...")
    ai_prog: AIProgram = converter.to_coreai()
    aimodel_path = out_root / f"{name}.aimodel"
    if aimodel_path.exists():
        import shutil
        shutil.rmtree(aimodel_path)
    ai_prog.save_asset(aimodel_path)
    sz = dir_size_bytes(aimodel_path)
    print(f"Saved {aimodel_path} -> {sz / (1024**2):.1f} MB ({sz:,} bytes)")

    meta = {
        "name": name,
        "dtype": "fp16w32",
        "preferred_compute": "gpu",
        "aimodel": aimodel_path.name,
        "size_bytes": sz,
        "buckets": [
            {
                "name": b.name,
                "entrypoint": f"encode_{b.name}",
                "width": b.width,
                "height": b.height,
                "grid_h": b.grid_h,
                "grid_w": b.grid_w,
                "patch_h": b.patch_h,
                "patch_w": b.patch_w,
                "num_patches": b.num_patches,
                "num_tokens": b.num_tokens,
            }
            for b in buckets
        ],
    }
    (out_root / "vision_metadata.json").write_text(json.dumps(meta, indent=2))
    return aimodel_path


def compile_vision_aot(aimodel_path: Path, out_dir: Path, platform: str, arch: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "xcrun",
        "coreai-build",
        "compile",
        str(aimodel_path),
        "--output",
        str(out_dir),
        "--platform",
        platform,
        "--min-deployment-version",
        "27.2",
        "--preferred-compute",
        "gpu",
        "--architecture",
        arch,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"coreai-build vision failed ({platform}/{arch}): {proc.stderr[-500:]}")
    out_c = out_dir / f"{aimodel_path.stem}.{arch}.aimodelc"
    print(f"Compiled {out_c} -> {dir_size_bytes(out_c) / (1024**2):.1f} MB")
    return out_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--out-dir", default="exports/vision")
    ap.add_argument("--buckets", default="s448,l960x544,p544x960,s896")
    ap.add_argument("--aot-mac", action="store_true")
    ap.add_argument("--aot-ios", default="")
    args = ap.parse_args()

    bnames = [x.strip() for x in args.buckets.split(",") if x.strip()]
    aimodel = export_vision_aimodel(args.model_dir, args.out_dir, bucket_names=bnames)
    if args.aot_mac:
        compile_vision_aot(aimodel, Path(args.out_dir) / "aot_mac", "macOS", "h16c")
    if args.aot_ios:
        for arch in [x.strip() for x in args.aot_ios.split(",") if x.strip()]:
            compile_vision_aot(aimodel, Path(args.out_dir) / f"aot_ios_{arch}", "iOS", arch)


if __name__ == "__main__":
    main()
