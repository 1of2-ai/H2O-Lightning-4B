"""Gate G1: Multi-bucket Vision Tower parity vs HF FP32 Qwen3_5VisionModel + Red Arm."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import coreai.runtime as crt
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3_5ForConditionalGeneration

from h2o_coreai.host import (
    PATCH_SIZE,
    TEMPORAL_PATCH_SIZE,
    VISION_BUCKETS_BY_NAME,
    VisionBucket,
    preprocess_image_to_patches,
)
from h2o_coreai.vision_model import Qwen35VisionEncoderFP16W32


def make_test_images() -> dict[str, Image.Image]:
    imgs: dict[str, Image.Image] = {}

    # 1. Desktop UI mockup (16:9, 1440x900)
    im = Image.new("RGB", (1440, 900), (245, 247, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1440, 64], fill=(28, 35, 49))
    d.rectangle([24, 96, 320, 860], fill=(255, 255, 255), outline=(210, 216, 224), width=2)
    d.rectangle([360, 96, 1400, 320], fill=(255, 255, 255), outline=(210, 216, 224), width=2)
    d.rectangle([1180, 240, 1360, 290], fill=(37, 99, 235))  # Submit button
    d.ellipse([420, 420, 680, 680], fill=(220, 38, 38))
    d.rectangle([760, 440, 1120, 740], fill=(16, 185, 129))
    imgs["desktop_ui_16x9"] = im

    # 2. Mobile receipt / portrait mockup (9:16, 750x1334)
    im2 = Image.new("RGB", (750, 1334), (252, 250, 245))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([40, 60, 710, 220], fill=(20, 20, 20))
    for y in range(280, 1000, 90):
        d2.line([60, y, 690, y], fill=(180, 180, 180), width=2)
        d2.rectangle([60, y - 36, 420, y - 12], fill=(60, 60, 60))
        d2.rectangle([540, y - 36, 690, y - 12], fill=(30, 100, 200))
    d2.rectangle([80, 1120, 670, 1240], fill=(22, 163, 74))
    imgs["mobile_receipt_9x16"] = im2

    # 3. Square dense chart (800x800)
    im3 = Image.new("RGB", (800, 800), (255, 255, 255))
    d3 = ImageDraw.Draw(im3)
    colors = [(239, 68, 68), (59, 130, 246), (16, 185, 129), (245, 158, 11), (139, 92, 246)]
    for i, h in enumerate([220, 480, 350, 610, 290]):
        x0 = 90 + i * 130
        d3.rectangle([x0, 700 - h, x0 + 90, 700], fill=colors[i])
    d3.line([60, 700, 760, 700], fill=(0, 0, 0), width=4)
    d3.line([60, 80, 60, 700], fill=(0, 0, 0), width=4)
    imgs["square_chart_1x1"] = im3
    return imgs


def make_raster_patches_red_arm(image: Image.Image, bucket: VisionBucket) -> np.ndarray:
    """Deliberately WRONG raster-order patches (red arm: must fail cosine gate)."""
    rgb = np.asarray(image.convert("RGB").resize((bucket.width, bucket.height), Image.Resampling.BICUBIC), dtype=np.uint8)
    pix = (rgb.astype(np.float32) * (1.0 / 255.0) - 0.5) * 2.0
    pix = np.transpose(pix, (2, 0, 1))
    frames = np.stack([pix, pix], axis=0)  # [2, 3, H, W]
    # Wrong raster ordering (ph, pw) without spatial merge block grouping!
    ph, pw, ps, tp = bucket.patch_h, bucket.patch_w, PATCH_SIZE, TEMPORAL_PATCH_SIZE
    bad = frames.reshape(tp, 3, ph, ps, pw, ps).transpose(2, 4, 1, 0, 3, 5)
    return np.ascontiguousarray(bad.reshape(bucket.num_patches, 3 * tp * ps * ps), dtype=np.float32)


def row_and_global_cosine(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    global_cos = float(np.dot(af.ravel(), bf.ravel()) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    dots = (af * bf).sum(axis=-1)
    norms = np.linalg.norm(af, axis=-1) * np.linalg.norm(bf, axis=-1) + 1e-12
    worst_row = float((dots / norms).min())
    return global_cos, worst_row


@torch.no_grad()
async def run_gate(args: argparse.Namespace) -> None:
    bnames = [x.strip() for x in args.buckets.split(",") if x.strip()]
    buckets = [VISION_BUCKETS_BY_NAME[b] for b in bnames]
    images = make_test_images()

    # 1. Load HF FP32 reference vision model on MPS
    hf_full = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    hf_vis = hf_full.model.visual.to("mps")
    del hf_full
    torch.mps.empty_cache()

    # 2. Load eager Qwen35VisionEncoderFP16W32 on MPS
    ours_vis = Qwen35VisionEncoderFP16W32.from_local_checkpoint(args.model_dir).to("mps")

    # 3. Load Core AI vision model (AOT if provided, else JIT .aimodel)
    asset_path = (Path(args.aot) if args.aot else Path(args.aimodel)).resolve()
    opts = (
        crt.SpecializationOptions.default()
        if asset_path.suffix == ".aimodelc"
        else crt.SpecializationOptions.from_preferred_compute_unit_kind(crt.ComputeUnitKind.gpu())
    )
    print(f"Loading Core AI vision asset: {asset_path}", flush=True)
    t0 = time.time()
    ai_model = await crt.AIModel.load(str(asset_path), specialization_options=opts)
    load_s = time.time() - t0
    print(f"Loaded Core AI vision asset in {load_s:.2f}s (functions={ai_model.function_names})", flush=True)

    records = []
    worst_img_all = 1.0
    worst_row_all = 1.0

    for b in buckets:
        ours_vis.bake_bucket(b)
        fn = ai_model.load_function(f"encode_{b.name}")
        for img_name, img in images.items():
            patches = preprocess_image_to_patches(img, b, use_pillow_native=True)

            # HF FP32 reference
            with torch.no_grad():
                pv = torch.from_numpy(patches).to("mps")
                grid = torch.tensor([b.grid_thw], dtype=torch.long, device="mps")
                ref_out = hf_vis(pv, grid_thw=grid)
                ref = (ref_out.pooler_output if hasattr(ref_out, "pooler_output") else ref_out).detach().cpu().numpy()

                # Eager fp16w32
                eager = ours_vis(pv).float().detach().cpu().numpy()
            eg_cos, eg_row = row_and_global_cosine(eager, ref)

            # Core AI runtime
            in_arr = crt.NDArray(np.ascontiguousarray(patches, dtype=np.float32))
            # Warmup + timed
            _ = await fn(inputs={"patches": in_arr})
            t1 = time.time()
            out_dict = await fn(inputs={"patches": in_arr})
            ms = (time.time() - t1) * 1000.0
            out_buf = out_dict["image_embeds"].numpy()
            ca_cos, ca_row = row_and_global_cosine(out_buf.astype(np.float32), ref)

            worst_img_all = min(worst_img_all, ca_cos)
            worst_row_all = min(worst_row_all, ca_row)
            rec = {
                "bucket": b.name,
                "image": img_name,
                "eager_cos": eg_cos,
                "eager_worst_row": eg_row,
                "coreai_cos": ca_cos,
                "coreai_worst_row": ca_row,
                "latency_ms": round(ms, 2),
            }
            records.append(rec)
            print(
                f"[{b.name:8s} | {img_name:20s}] eager={eg_cos:.7f}/{eg_row:.6f} "
                f"coreai={ca_cos:.7f}/{ca_row:.6f} ({ms:.1f} ms)",
                flush=True,
            )

    # Red arm: raster-order patches must fail badly!
    b0 = buckets[0]
    fn0 = ai_model.load_function(f"encode_{b0.name}")
    im0 = images["desktop_ui_16x9"]
    good_p = preprocess_image_to_patches(im0, b0)
    bad_p = make_raster_patches_red_arm(im0, b0)
    with torch.no_grad():
        ref0 = hf_vis(torch.from_numpy(good_p).to("mps"), grid_thw=torch.tensor([b0.grid_thw], dtype=torch.long, device="mps"))
        ref0 = (ref0.pooler_output if hasattr(ref0, "pooler_output") else ref0).detach().cpu().numpy()
    bad_dict = await fn0(inputs={"patches": crt.NDArray(np.ascontiguousarray(bad_p, dtype=np.float32))})
    bad_out = bad_dict["image_embeds"].numpy()
    red_cos, red_row = row_and_global_cosine(bad_out.astype(np.float32), ref0)
    print(f"[RED ARM raster patches | {b0.name}] cos={red_cos:.6f}, worst_row={red_row:.6f}", flush=True)

    passed = worst_img_all >= 0.9999 and worst_row_all >= 0.9995 and red_cos < 0.95
    report = {
        "asset": str(asset_path),
        "load_seconds": round(load_s, 2),
        "worst_image_cosine": worst_img_all,
        "worst_row_cosine": worst_row_all,
        "red_arm_raster_cosine": red_cos,
        "red_arm_raster_worst_row": red_row,
        "passed": passed,
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Gate G1 {'PASS' if passed else 'FAIL'}! Worst img={worst_img_all:.7f}, worst row={worst_row_all:.6f}", flush=True)
    assert passed, "Gate G1 FAILED!"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--aimodel", default="exports/vision/h2o_lightning_4b_vision_fp16w32.aimodel")
    ap.add_argument("--aot", default="")
    ap.add_argument("--buckets", default="s448,l960x544,p544x960,s896,l1280x736,p736x1280")
    ap.add_argument("--out", default="work/gate_vision_g1.json")
    args = ap.parse_args()
    asyncio.run(run_gate(args))


if __name__ == "__main__":
    main()
