"""Record authoritative BF16 PyTorch Oracle outputs for all dev & heldout fixtures.

Generates `work/fixtures/oracle_bf16.json` (with full raw/Y_FR probabilities, logprobs,
residual taps [4, 2560] saved as `.npz`, Box coords/confidence/present, and H2O's official
two-way startup probe in both BF16 and FP32).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from gates.oracle_bf16 import H2OOracle
from h2o_coreai.host import (
    PROBE_QUESTION,
    PROBE_STATE,
    VISION_BUCKETS_BY_NAME,
    select_vision_bucket,
)

DEFAULT_VISION_BUCKETS = [VISION_BUCKETS_BY_NAME[n] for n in ("s448", "l960x544", "p544x960", "s896")]


def _load_item_images(item: dict[str, Any], fixtures_dir: Path) -> tuple[list[tuple[Image.Image, Any]], list[str]]:
    images = []
    chosen_buckets = []
    for entry in item.get("images", []):
        rel = entry["path"] if isinstance(entry, dict) else entry
        bname = entry.get("bucket") if isinstance(entry, dict) else None
        img = Image.open(fixtures_dir / rel).convert("RGB")
        bucket = (
            VISION_BUCKETS_BY_NAME[bname]
            if bname
            else select_vision_bucket(*img.size, available=DEFAULT_VISION_BUCKETS)
        )
        images.append((img, bucket))
        chosen_buckets.append(bucket.name)
    return images, chosen_buckets


def eval_item(oracle: H2OOracle, item: dict[str, Any], fixtures_dir: Path) -> tuple[dict[str, Any], np.ndarray | None]:
    kind = item["kind"]
    if kind == "decide":
        images, chosen_buckets = _load_item_images(item, fixtures_dir)
        res = oracle.decide(
            item["state"],
            item["question"],
            images=images,
            bidirectional=True,
            use_calibrator=True,
            apply_idk=bool(item.get("apply_idk", False)),
            apply_floor=True,
            trim=True,
        )
        # Also record one-way (causal) for the red arm on the first vision/text items
        res_causal = None
        if item.get("record_one_way", False):
            rc = oracle.decide(
                item["state"],
                item["question"],
                images=images,
                bidirectional=False,
                use_calibrator=True,
                apply_idk=bool(item.get("apply_idk", False)),
                apply_floor=True,
                trim=True,
            )
            res_causal = {
                "raw_probs_t1": [float(x) for x in rc["raw_probs_t1"]],
                "answer": rc["answer"],
            }
        rec = {
            "id": item["id"],
            "split": item["split"],
            "kind": "decide",
            "buckets": chosen_buckets,
            "seq_len": int(res["seq_len"]),
            "raw_probs_t1": [float(x) for x in res["raw_probs_t1"]],
            "logprobs": [float(x) for x in res["logprobs"]],
            "answer": res["answer"],
            "one_way": res_causal,
        }
        return rec, res["aux_residuals"]

    if kind == "box":
        images, chosen_buckets = _load_item_images(item, fixtures_dir)
        img, bucket = images[0]
        parsed = oracle.localize_box(item["instructions"], img, bucket)
        rec = {
            "id": item["id"],
            "split": item["split"],
            "kind": "box",
            "bucket": bucket.name,
            "gt_box": item.get("gt_box"),
            "gt_present": bool(item.get("gt_present", True)),
            "found": bool(parsed["found"]),
            "box": parsed["box"],
            "present": parsed["present"],
            "confidence": parsed["confidence"],
            "raw_confidence": parsed["raw_confidence"],
            "raw_text": parsed["raw_text"],
        }
        return rec, None

    raise ValueError(f"Unknown fixture kind: {kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--out-json", default="work/fixtures/oracle_bf16.json")
    ap.add_argument("--out-residuals", default="work/fixtures/oracle_bf16_residuals.npz")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest_path = root / args.manifest
    fixtures_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    oracle = H2OOracle(root / args.model_dir, device="mps", dtype=dt, vision_fp32=True)
    print(f"Loaded oracle ({args.dtype}) in {oracle.load_seconds:.2f}s", flush=True)

    # Record official H2O two-way startup probe (both trim=True and trim=False)
    probes = {}
    for trim_flag in (True, False):
        r2 = oracle.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=True, trim=trim_flag)
        r1 = oracle.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=False, trim=trim_flag)
        sep = max(abs(a - b) for a, b in zip(r2["raw_probs_t1"], r1["raw_probs_t1"]))
        probes[f"trim_{trim_flag}"] = {
            "two_way_raw_probs_t1": [float(x) for x in r2["raw_probs_t1"]],
            "one_way_raw_probs_t1": [float(x) for x in r1["raw_probs_t1"]],
            "two_way_answer": r2["answer"],
            "one_way_answer": r1["answer"],
            "separation_max_abs": float(sep),
            "seq_len": int(r2["seq_len"]),
        }
        print(
            f"[PROBE trim={trim_flag}] two-way={[round(x, 5) for x in r2['raw_probs_t1']]} "
            f"one-way={[round(x, 5) for x in r1['raw_probs_t1']]} sep={sep:.5f}",
            flush=True,
        )

    out_splits: dict[str, list[dict[str, Any]]] = {"dev": [], "heldout": []}
    residuals: dict[str, np.ndarray] = {}
    t0 = time.time()
    for split in ("dev", "heldout"):
        for item in manifest[split]:
            t_item = time.time()
            rec, aux = eval_item(oracle, item, fixtures_dir)
            out_splits[split].append(rec)
            if aux is not None:
                residuals[item["id"]] = aux.astype(np.float16)
            dt_item = time.time() - t_item
            if rec["kind"] == "decide":
                ans = rec["answer"]
                print(
                    f"[{split:7s} | {rec['id']:26s}] seq={rec['seq_len']:4d} "
                    f"choice={ans.get('choice')!r} conf={ans.get('confidence', ans.get('score'))} "
                    f"raw_max={max(rec['raw_probs_t1']):.4f} ({dt_item:.2f}s)",
                    flush=True,
                )
            else:
                print(
                    f"[{split:7s} | {rec['id']:26s}] box={rec['box']} gt={rec['gt_box']} "
                    f"conf={rec['confidence']} present={rec['present']} ({dt_item:.2f}s)",
                    flush=True,
                )

    payload = {
        "dtype": args.dtype,
        "model_dir": args.model_dir,
        "elapsed_seconds": round(time.time() - t0, 2),
        "probes": probes,
        "dev": out_splits["dev"],
        "heldout": out_splits["heldout"],
    }
    out_j = root / args.out_json
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(payload, indent=2))
    np.savez(root / args.out_residuals, **residuals)
    print(f"Wrote {out_j} and {root / args.out_residuals} ({len(residuals)} residual taps)", flush=True)


if __name__ == "__main__":
    main()
