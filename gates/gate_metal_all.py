"""Gates M-G2, M-G3 (`dev` + untouched `heldout`), M-G4 (`Box` 4096), and M-G5 (determinism + latency)
for the pure-Metal `H2OMetalDecider` engine directly against the authoritative BF16 PyTorch oracle."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from h2o_coreai.host import options_of, render_state

ROOT = Path(__file__).resolve().parents[1]


def iou_box(a: dict[str, float], b: dict[str, float]) -> float:
    x1 = max(a["left"], b["left"])
    y1 = max(a["top"], b["top"])
    x2 = min(a["right"], b["right"])
    y2 = min(a["bottom"], b["bottom"])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a["right"] - a["left"]) * max(0.0, a["bottom"] - a["top"])
    area_b = max(0.0, b["right"] - b["left"]) * max(0.0, b["bottom"] - b["top"])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def build_ordered_manifest(manifest_path: Path, out_path: Path) -> Path:
    data = json.loads(manifest_path.read_text())
    out = {"dev": [], "heldout": []}
    for split in ("dev", "heldout"):
        for item in data[split]:
            copy_item = dict(item)
            if item["kind"] == "decide":
                copy_item["state_text"] = render_state(item["state"], trim=True)
                names, descs = options_of(item["question"])
                copy_item["ordered_options"] = [[n, d] for n, d in zip(names, descs)]
            out[split].append(copy_item)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--weights", default="exports/metal/h2o_lightning_4b_q4q8.h2ometal")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--oracle-json", default="work/fixtures/oracle_bf16.json")
    ap.add_argument("--out", default="receipts/gate_metal_all.json")
    args = ap.parse_args()

    candidates = [
        ROOT / "swift/.build/out/Products/Release/h2o-lightning-cli",
        ROOT / "swift/.build/release/h2o-lightning-cli",
        ROOT / "swift/.build/arm64-apple-macosx/release/h2o-lightning-cli",
    ]
    cli = next((p for p in candidates if p.exists()), candidates[0])
    ordered = build_ordered_manifest(ROOT / args.manifest, ROOT / "work/fixtures/manifest_ordered.json")
    raw_out = ROOT / "work/metal_gate_raw.json"

    t0 = time.time()
    proc = subprocess.run(
        [
            str(cli),
            "gate-g5",
            "--backend", "metal",
            "--model-dir", str(ROOT / args.model_dir),
            "--weights", str(ROOT / args.weights),
            "--manifest", str(ordered),
            "--out", str(raw_out),
        ],
        capture_output=True,
        text=True,
    )
    wall_s = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit(f"Metal CLI failed rc={proc.returncode}")
    print(f"Metal CLI finished all 22 items + probe in {wall_s:.2f}s: {proc.stdout.strip()}", flush=True)

    sw = json.loads(raw_out.read_text())
    oracle = json.loads((ROOT / args.oracle_json).read_text())
    manifest = json.loads((ROOT / args.manifest).read_text())
    manifest_by_id = {it["id"]: it for split in ("dev", "heldout") for it in manifest[split]}

    # 1. Gate M-G2: Two-way startup probe vs BF16 oracle
    op = oracle["probes"]["trim_True"]
    sep = max(abs(a - b) for a, b in zip(sw["probe_two_way_raw_t1"], sw["probe_one_way_raw_t1"]))
    drift_raw = max(abs(a - b) for a, b in zip(sw["probe_two_way_raw_t1"], op["two_way_raw_probs_t1"]))
    drift_yfr = max(abs(sw["probe_two_way_yfr"][k] - op["two_way_answer"]["probabilities"][k]) for k in ("x", "y", "z"))
    g2_pass = sep >= 0.15 and drift_raw < 0.05 and drift_yfr < 0.05
    print(
        f"[M-G2 PROBE] sep={sep:.5f} drift_raw={drift_raw:.5f} drift_yfr={drift_yfr:.5f} "
        f"repeat_bit_equal={sw['repeat_bit_equal']} ({'PASS' if g2_pass else 'FAIL'})",
        flush=True,
    )

    # 2. Gates M-G3 (decide) and M-G4 (box) vs BF16 oracle
    oracle_by_id = {it["id"]: it for split in ("dev", "heldout") for it in oracle[split]}
    split_reports: dict[str, Any] = {}

    for split in ("dev", "heldout"):
        decide_recs = []
        box_recs = []
        for it in sw["items"]:
            if it["split"] != split:
                continue
            iid = it["id"]
            o_it = oracle_by_id[iid]
            if it["kind"] == "decide":
                o_ans = o_it["answer"]
                qtype = o_ans["type"]
                raw_dp = max(abs(a - b) for a, b in zip(it["raw_probs_t1"], o_it["raw_probs_t1"]))
                if qtype == "choice":
                    yfr_dp = max(abs(it["probabilities"][k] - o_ans["probabilities"][k]) for k in o_ans["probabilities"])
                    match = it["choice"] == o_ans["choice"]
                elif qtype == "noul":
                    yfr_dp = abs(it["noul"] - o_ans["noul"])
                    match = (it["noul"] >= 0.5) == (o_ans["noul"] >= 0.5)
                else:
                    yfr_dp = abs(it["score"] - o_ans["score"])
                    match = round(it["score"]) == round(o_ans["score"])
                rec = {
                    "id": iid, "seq_len": it["seq_len"], "match": match,
                    "raw_dp": raw_dp, "yfr_dp": yfr_dp,
                    "vision_ms": round(it["vision_ms"], 2), "backbone_ms": round(it["backbone_ms"], 2),
                }
                decide_recs.append(rec)
                print(
                    f"  [M-G3 {split:7s} | {iid:22s}] seq={it['seq_len']:4d} match={str(match):5s} "
                    f"raw_dp={raw_dp:.5f} yfr_dp={yfr_dp:.5f} ({it['vision_ms']:.1f}+{it['backbone_ms']:.1f} ms)",
                    flush=True,
                )
            else:
                o_box = o_it
                gt = manifest_by_id[iid].get("gt_box")
                iou_ref = iou_box(it["box"], o_box["box"])
                iou_gt = iou_box(it["box"], gt) if gt is not None else None
                rec = {
                    "id": iid,
                    "valid_json": bool(it["found"] or it["raw_text"].startswith("{")),
                    "box": it["box"],
                    "oracle_box": o_box["box"],
                    "iou_vs_oracle": round(iou_ref, 4),
                    "iou_vs_gt": round(iou_gt, 4) if iou_gt is not None else None,
                    "present": round(it["present"], 4),
                    "oracle_present": round(o_box["present"], 4),
                    "confidence": round(it["confidence"], 4),
                    "total_ms": round(it["total_ms"], 2),
                }
                box_recs.append(rec)
                print(
                    f"  [M-G4 {split:7s} | {iid:22s}] IoU_ref={iou_ref:.3f} IoU_gt={iou_gt} "
                    f"pres={it['present']:.3f}/{o_box['present']:.3f} ({it['total_ms']:.1f} ms)",
                    flush=True,
                )

        present_boxes = [b for b in box_recs if b["iou_vs_gt"] is not None]
        absent_boxes = [b for b in box_recs if b["iou_vs_gt"] is None]
        split_reports[split] = {
            "decide_count": len(decide_recs),
            "argmax_matches": sum(r["match"] for r in decide_recs),
            "mean_raw_dp": round(float(np.mean([r["raw_dp"] for r in decide_recs])), 6),
            "max_raw_dp": round(float(np.max([r["raw_dp"] for r in decide_recs])), 6),
            "mean_yfr_dp": round(float(np.mean([r["yfr_dp"] for r in decide_recs])), 6),
            "max_yfr_dp": round(float(np.max([r["yfr_dp"] for r in decide_recs])), 6),
            "box_count": len(box_recs),
            "box_all_valid_json": all(b["valid_json"] for b in box_recs),
            "box_mean_iou_vs_oracle": round(float(np.mean([b["iou_vs_oracle"] for b in present_boxes])), 4) if present_boxes else None,
            "box_mean_iou_vs_gt": round(float(np.mean([b["iou_vs_gt"] for b in present_boxes])), 4) if present_boxes else None,
            "box_absent_max_present": max((b["present"] for b in absent_boxes), default=None),
            "decide_records": decide_recs,
            "box_records": box_recs,
        }

    all_decide_match = all(
        split_reports[s]["argmax_matches"] == split_reports[s]["decide_count"] for s in ("dev", "heldout")
    )
    all_box_pass = (
        split_reports["dev"]["box_all_valid_json"]
        and split_reports["heldout"]["box_all_valid_json"]
        and split_reports["dev"]["box_mean_iou_vs_gt"] >= 0.94
        and split_reports["heldout"]["box_mean_iou_vs_gt"] >= 0.94
        and split_reports["heldout"]["box_absent_max_present"] < 0.10
    )
    passed = g2_pass and all_decide_match and all_box_pass and bool(sw["repeat_bit_equal"])

    report = {
        "backend": "metal",
        "weights": args.weights,
        "init_ms": round(sw["init_ms"], 2),
        "mmap_ms": round(sw["mmap_ms"], 2),
        "wall_seconds_all_22_items": round(wall_s, 2),
        "repeat_bit_equal": sw["repeat_bit_equal"],
        "g2_probe": {
            "sep": round(sep, 6),
            "drift_raw": round(drift_raw, 6),
            "drift_yfr": round(drift_yfr, 6),
            "passed": g2_pass,
        },
        "splits": split_reports,
        "passed": passed,
    }
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(
        f"\nMETAL GATES M-G2..M-G5 {'PASS' if passed else 'FAIL'}! "
        f"init={sw['init_ms']:.1f}ms wall_all_22={wall_s:.2f}s "
        f"dev={split_reports['dev']['argmax_matches']}/{split_reports['dev']['decide_count']} "
        f"heldout={split_reports['heldout']['argmax_matches']}/{split_reports['heldout']['decide_count']} "
        f"dev_box_gt={split_reports['dev']['box_mean_iou_vs_gt']} ho_box_gt={split_reports['heldout']['box_mean_iou_vs_gt']}",
        flush=True,
    )
    assert passed, "Metal Gates FAILED!"


if __name__ == "__main__":
    main()
