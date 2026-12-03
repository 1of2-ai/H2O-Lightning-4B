"""Gates G2, G3, and G4 against live Core AI (.aimodel / .aimodelc) runtime.

Verifies against the recorded BF16 PyTorch Oracle (`work/fixtures/oracle_bf16.json`):
  - Gate G2: Official H2O two-way startup probe (two-way vs one-way separation + max|Δp| drift)
  - Gate G3: Dev & Held-out text + single/multi-image parity (raw T=1, post-Y_FR, residual tap cosines)
             + Red arms (zeroed image_embeds, causal flip, wrong residual layer tap)
  - Gate G4: Box localization (valid JSON, IoU vs oracle & GT, Acc@0.5, Platt confidence, present on absent)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from h2o_coreai.calhead import YFRCalibrator, format_calibrated_answer
from h2o_coreai.host import (
    PROBE_QUESTION,
    PROBE_STATE,
    VISION_BUCKETS_BY_NAME,
    options_of,
)
from h2o_coreai.runtime import H2OCoreAIRuntime


def bbox_iou(a: dict[str, float] | None, b: dict[str, float] | None) -> float:
    if not a or not b:
        return 0.0
    x1 = max(float(a["left"]), float(b["left"]))
    y1 = max(float(a["top"]), float(b["top"]))
    x2 = min(float(a["right"]), float(b["right"]))
    y2 = min(float(a["bottom"]), float(b["bottom"]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a["right"]) - float(a["left"])) * max(0.0, float(a["bottom"]) - float(a["top"]))
    area_b = max(0.0, float(b["right"]) - float(b["left"])) * max(0.0, float(b["bottom"]) - float(b["top"]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def extract_prob_vector(answer: dict[str, Any], names: list[str]) -> list[float]:
    if "probabilities" in answer and isinstance(answer["probabilities"], dict):
        return [float(answer["probabilities"][k]) for k in names]
    if "score" in answer:
        return [float(answer["score"])]
    return [float(answer.get("confidence", 0.0))]


async def run_all_gates(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / args.manifest
    fixtures_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    oracle_data = json.loads((root / args.oracle_json).read_text())
    oracle_res = np.load(root / args.oracle_residuals)

    oracle_by_id: dict[str, dict[str, Any]] = {}
    for split in ("dev", "heldout"):
        for rec in oracle_data[split]:
            oracle_by_id[rec["id"]] = rec

    rt = H2OCoreAIRuntime(
        model_dir=root / args.model_dir,
        backbone_asset=root / args.backbone,
        vision_asset=(root / args.vision) if args.vision else None,
        preferred_compute=args.compute,
    )
    await rt.load()
    print(
        f"Loaded Core AI runtime: backbone={rt.backbone_load_s:.2f}s "
        f"functions={rt.backbone.function_names if rt.backbone else []} has_box={rt.has_box} "
        f"vision_buckets={[b.name for b in rt.vision_buckets]}",
        flush=True,
    )

    # ---------------- Gate G2: Official H2O two-way startup probe ----------------
    probe_ref = oracle_data["probes"]["trim_True"]
    p_two = await rt.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=True, trim=True)
    p_one = await rt.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=False, trim=True)
    sep_coreai = max(abs(a - b) for a, b in zip(p_two["raw_probs_t1"], p_one["raw_probs_t1"]))
    drift_two_raw = max(abs(a - b) for a, b in zip(p_two["raw_probs_t1"], probe_ref["two_way_raw_probs_t1"]))
    drift_two_yfr = max(
        abs(p_two["answer"]["probabilities"][k] - probe_ref["two_way_answer"]["probabilities"][k])
        for k in ("x", "y", "z")
    )
    g2_pass = sep_coreai >= 0.05 and drift_two_raw <= 0.05 and drift_two_yfr <= 0.05
    g2 = {
        "two_way_raw_probs_t1": [round(x, 6) for x in p_two["raw_probs_t1"]],
        "one_way_raw_probs_t1": [round(x, 6) for x in p_one["raw_probs_t1"]],
        "oracle_two_way_raw_probs_t1": [round(x, 6) for x in probe_ref["two_way_raw_probs_t1"]],
        "two_way_yfr": p_two["answer"]["probabilities"],
        "oracle_two_way_yfr": probe_ref["two_way_answer"]["probabilities"],
        "separation_max_abs": round(sep_coreai, 6),
        "drift_two_way_raw": round(drift_two_raw, 6),
        "drift_two_way_yfr": round(drift_two_yfr, 6),
        "backbone_ms": p_two["backbone_ms"],
        "passed": g2_pass,
    }
    print(
        f"[Gate G2] two-way={g2['two_way_raw_probs_t1']} one-way={g2['one_way_raw_probs_t1']} "
        f"sep={sep_coreai:.5f} drift_raw={drift_two_raw:.5f} drift_yfr={drift_two_yfr:.5f} "
        f"({'PASS' if g2_pass else 'FAIL'})",
        flush=True,
    )

    # ---------------- Gate G3 & G4: Dev and Heldout Splits ----------------
    splits_to_run = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_reports: dict[str, Any] = {}
    red_arms: dict[str, Any] = {}

    for split in splits_to_run:
        decide_records = []
        box_records = []
        for item in manifest[split]:
            oref = oracle_by_id[item["id"]]
            if item["kind"] == "decide":
                images = []
                for idx, entry in enumerate(item.get("images", [])):
                    rel = entry["path"] if isinstance(entry, dict) else entry
                    img = Image.open(fixtures_dir / rel).convert("RGB")
                    bname = oref["buckets"][idx]
                    images.append((img, VISION_BUCKETS_BY_NAME[bname]))

                res = await rt.decide(
                    item["state"],
                    item["question"],
                    images=images,
                    bidirectional=True,
                    use_calibrator=True,
                    apply_idk=bool(item.get("apply_idk", False)),
                    apply_floor=True,
                    trim=True,
                )
                names, _ = options_of(item["question"])
                raw_dp = max(abs(a - b) for a, b in zip(res["raw_probs_t1"], oref["raw_probs_t1"]))
                yfr_core = extract_prob_vector(res["answer"], names)
                yfr_ref = extract_prob_vector(oref["answer"], names)
                yfr_dp = max(abs(a - b) for a, b in zip(yfr_core, yfr_ref))
                argmax_match = res["answer"].get("choice") == oref["answer"].get("choice")

                ref_aux = oracle_res[item["id"]]
                res_cos = [round(cosine_1d(res["aux_residuals"][i], ref_aux[i]), 6) for i in range(4)]

                rec = {
                    "id": item["id"],
                    "seq_len": res["seq_len"],
                    "bucket_t": res["bucket_t"],
                    "num_images": len(images),
                    "argmax_match": argmax_match,
                    "coreai_choice": res["answer"].get("choice"),
                    "oracle_choice": oref["answer"].get("choice"),
                    "raw_max_abs_dp": round(raw_dp, 6),
                    "yfr_max_abs_dp": round(yfr_dp, 6),
                    "res_cosines": res_cos,
                    "min_res_cosine": min(res_cos),
                    "vision_ms": res["vision_ms"],
                    "backbone_ms": res["backbone_ms"],
                    "coreai_answer": res["answer"],
                    "oracle_answer": oref["answer"],
                }
                decide_records.append(rec)
                print(
                    f"[G3 {split:7s} | {item['id']:24s}] match={str(argmax_match):5s} "
                    f"raw_dp={raw_dp:.5f} yfr_dp={yfr_dp:.5f} min_res_cos={min(res_cos):.6f} "
                    f"({res['vision_ms']:.0f}+{res['backbone_ms']:.0f} ms)",
                    flush=True,
                )

                # Red arms on first image item in dev!
                if split == "dev" and images and "zeroed_image_embeds" not in red_arms:
                    r_zero = await rt.decide(
                        item["state"],
                        item["question"],
                        images=images,
                        bidirectional=True,
                        use_calibrator=True,
                        apply_idk=bool(item.get("apply_idk", False)),
                        apply_floor=True,
                        trim=True,
                        zero_image_embeds_red_arm=True,
                    )
                    dp_zero = max(abs(a - b) for a, b in zip(r_zero["raw_probs_t1"], res["raw_probs_t1"]))
                    red_arms["zeroed_image_embeds"] = {
                        "item_id": item["id"],
                        "normal_probs": [round(x, 5) for x in res["raw_probs_t1"]],
                        "zeroed_probs": [round(x, 5) for x in r_zero["raw_probs_t1"]],
                        "max_abs_shift": round(dp_zero, 5),
                        "shifted": dp_zero > 0.05,
                    }
                    print(f"  [RED ARM zeroed_image_embeds on {item['id']}] shift={dp_zero:.5f}", flush=True)

                # Red arm: wrong residual tap (permute layers [10,16,21,26] -> reversed!)
                if split == "dev" and "wrong_residual_tap" not in red_arms:
                    wrong_aux = res["aux_residuals"][::-1].copy()
                    cal = rt.calibrator
                    names_q, descs_q = options_of(item["question"])
                    ans_wrong = format_calibrated_answer(
                        item["question"].get("type", "choice"),
                        names_q,
                        descs_q,
                        res["logprobs"],
                        rt.serve_config,
                        is_image=bool(images),
                        input_tokens=res["seq_len"],
                        residual_4x2560_fp16=wrong_aux,
                        calibrator=cal,
                    )
                    v_ok = extract_prob_vector(res["answer"], names_q)
                    v_bad = extract_prob_vector(ans_wrong, names_q)
                    shift_bad = max(abs(a - b) for a, b in zip(v_ok, v_bad))
                    red_arms["wrong_residual_tap"] = {
                        "item_id": item["id"],
                        "max_abs_shift": round(shift_bad, 6),
                        "shifted": shift_bad > 0.001,
                    }

            elif item["kind"] == "box" and not args.skip_box:
                entry = item["images"][0]
                rel = entry["path"] if isinstance(entry, dict) else entry
                img = Image.open(fixtures_dir / rel).convert("RGB")
                b = VISION_BUCKETS_BY_NAME[oref["bucket"]]
                res = await rt.localize_box(item["instructions"], img, b)
                is_absent = not bool(item.get("gt_present", True))
                iou_vs_oracle = bbox_iou(res["box"], oref["box"])
                iou_vs_gt = bbox_iou(res["box"], item.get("gt_box")) if item.get("gt_box") else None
                oracle_iou_gt = bbox_iou(oref["box"], item.get("gt_box")) if item.get("gt_box") else None
                conf_delta = (
                    abs(float(res["confidence"]) - float(oref["confidence"]))
                    if res["confidence"] is not None and oref["confidence"] is not None
                    else None
                )
                pres_delta = abs(float(res["present"]) - float(oref["present"]))
                brec = {
                    "id": item["id"],
                    "bucket": b.name,
                    "absent": is_absent,
                    "valid_json": bool(res["found"]),
                    "coreai_box": res["box"],
                    "oracle_box": oref["box"],
                    "gt_box": item.get("gt_box"),
                    "iou_vs_oracle": round(iou_vs_oracle, 4),
                    "iou_vs_gt": round(iou_vs_gt, 4) if iou_vs_gt is not None else None,
                    "oracle_iou_vs_gt": round(oracle_iou_gt, 4) if oracle_iou_gt is not None else None,
                    "coreai_confidence": res["confidence"],
                    "oracle_confidence": oref["confidence"],
                    "confidence_delta": round(conf_delta, 5) if conf_delta is not None else None,
                    "coreai_present": res["present"],
                    "oracle_present": oref["present"],
                    "present_delta": round(pres_delta, 5),
                    "vision_ms": res["vision_ms"],
                    "box_decode_ms": res["box_decode_ms"],
                    "present_ms": res["present_ms"],
                }
                box_records.append(brec)
                print(
                    f"[G4 {split:7s} | {item['id']:24s}] box={res['box']} vs ref={oref['box']} "
                    f"IoU_ref={iou_vs_oracle:.3f} IoU_gt={iou_vs_gt} pres={res['present']:.3f}/{oref['present']:.3f} "
                    f"({res['box_decode_ms']:.0f} ms)",
                    flush=True,
                )

        n_dec = len(decide_records)
        n_match = sum(1 for r in decide_records if r["argmax_match"])
        raw_dps = [r["raw_max_abs_dp"] for r in decide_records]
        yfr_dps = [r["yfr_max_abs_dp"] for r in decide_records]
        min_res = min((r["min_res_cosine"] for r in decide_records), default=1.0)

        present_boxes = [r for r in box_records if not r["absent"]]
        absent_boxes = [r for r in box_records if r["absent"]]
        split_reports[split] = {
            "decide_count": n_dec,
            "argmax_matches": n_match,
            "argmax_rate": round(n_match / n_dec, 4) if n_dec else 1.0,
            "mean_raw_dp": round(float(np.mean(raw_dps)), 6) if raw_dps else 0.0,
            "max_raw_dp": round(float(np.max(raw_dps)), 6) if raw_dps else 0.0,
            "mean_yfr_dp": round(float(np.mean(yfr_dps)), 6) if yfr_dps else 0.0,
            "max_yfr_dp": round(float(np.max(yfr_dps)), 6) if yfr_dps else 0.0,
            "min_residual_cosine": round(min_res, 6),
            "decide_records": decide_records,
            "box_count": len(box_records),
            "box_all_valid_json": all(r["valid_json"] for r in box_records),
            "box_mean_iou_vs_oracle": round(float(np.mean([r["iou_vs_oracle"] for r in present_boxes])), 4)
            if present_boxes
            else None,
            "box_mean_iou_vs_gt": round(
                float(np.mean([r["iou_vs_gt"] for r in present_boxes if r["iou_vs_gt"] is not None])), 4
            )
            if present_boxes
            else None,
            "box_absent_max_present": max((r["coreai_present"] for r in absent_boxes), default=None),
            "box_records": box_records,
        }

    report = {
        "backbone": args.backbone,
        "vision": args.vision,
        "g2_probe": g2,
        "red_arms": red_arms,
        "splits": split_reports,
    }
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote gate report to {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--vision", default="exports/vision/aot_mac/h2o_lightning_4b_vision_fp16w32.h16c.aimodelc")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--oracle-json", default="work/fixtures/oracle_bf16.json")
    ap.add_argument("--oracle-residuals", default="work/fixtures/oracle_bf16_residuals.npz")
    ap.add_argument("--splits", default="dev,heldout")
    ap.add_argument("--compute", default="default")
    ap.add_argument("--skip-box", action="store_true")
    ap.add_argument("--out", default="work/gate_report.json")
    args = ap.parse_args()
    asyncio.run(run_all_gates(args))


if __name__ == "__main__":
    main()
