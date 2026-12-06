"""Gates M-G2, M-G3 (`dev` + untouched `heldout`), M-G4 (`Box` 4096), and M-G5 (determinism + latency)
for the pure-Metal `H2OMetalDecider` engine directly against the authoritative BF16 PyTorch oracle."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from h2o_coreai.host import options_of, render_state

ROOT = Path(__file__).resolve().parents[1]

# Quantitative release-gate thresholds
MAX_G2_DRIFT_RAW = 0.05
MAX_G2_DRIFT_YFR = 0.05
MAX_G2_DRIFT_ONEWAY_RAW = 0.06
MIN_G2_SEP = 0.15

MAX_SPLIT_MEAN_RAW_DP = 0.015
MAX_SPLIT_MAX_RAW_DP = 0.05
MAX_SPLIT_MEAN_YFR_DP = 0.02
MAX_SPLIT_MAX_YFR_DP = 0.06

MIN_BOX_IOU_VS_GT = 0.94
MIN_BOX_IOU_VS_ORACLE = 0.94
MAX_BOX_ABSENT_PRESENT = 0.10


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


def is_valid_box_json(found: Any, raw_text: Any) -> bool:
    if not bool(found) or not isinstance(raw_text, str):
        return False
    try:
        parsed = json.loads(raw_text)
    except (ValueError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    coords = parsed.get("bbox_2d")
    if not isinstance(coords, list) or len(coords) != 4:
        return False
    return all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and 0.0 <= float(v) <= 1000.0
        for v in coords
    )


def all_finite(*values: Any) -> bool:
    for v in values:
        if isinstance(v, (list, tuple)):
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in v):
                return False
        elif isinstance(v, dict):
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in v.values()):
                return False
        else:
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))):
                return False
    return True


def build_ordered_manifest(manifest_path: Path, out_path: Path) -> Path:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    out = {"dev": [], "heldout": []}
    for split in ("dev", "heldout"):
        for item in data[split]:
            copy_item = dict(item)
            if item["kind"] == "decide":
                copy_item["state_text"] = render_state(item["state"], trim=True)
                names, descs = options_of(item["question"])
                copy_item["ordered_options"] = [[n, d] for n, d in zip(names, descs)]
            out[split].append(copy_item)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def resolve_input_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if (ROOT / p).exists():
        return ROOT / p
    return p.resolve()


def resolve_cli(cli_arg: str | None, allow_stale: bool) -> Path:
    if cli_arg is not None:
        cli = resolve_input_path(cli_arg)
    else:
        candidates = [
            ROOT / ".build/release/h2o-lightning-cli",
            ROOT / ".build/arm64-apple-macosx/release/h2o-lightning-cli",
            ROOT / ".build/out/Products/Release/h2o-lightning-cli",
            ROOT / "swift/.build/release/h2o-lightning-cli",
            ROOT / "swift/.build/arm64-apple-macosx/release/h2o-lightning-cli",
            ROOT / "swift/.build/out/Products/Release/h2o-lightning-cli",
        ]
        existing = [p for p in candidates if p.exists()]
        if not existing:
            raise SystemExit(
                "No release h2o-lightning-cli binary found. Build with: swift build -c release"
            )
        cli = max(existing, key=lambda p: p.stat().st_mtime)

    if not cli.exists():
        raise SystemExit(f"CLI binary not found: {cli}")

    if not allow_stale:
        cli_mtime = cli.stat().st_mtime
        sources_root = ROOT / "swift/Sources"
        newest_src: Path | None = None
        newest_mtime = 0.0
        for p in sources_root.rglob("*"):
            if p.is_file() and p.suffix in (".swift", ".metallib", ".metal"):
                mt = p.stat().st_mtime
                if mt > newest_mtime:
                    newest_mtime = mt
                    newest_src = p
        if newest_src is not None and newest_mtime > cli_mtime + 1.0:
            raise SystemExit(
                f"Refusing to run gate with stale CLI binary '{cli}' (older than '{newest_src.relative_to(ROOT)}'). "
                f"Rebuild with 'swift build -c release' or pass --allow-stale-cli."
            )
    return cli


def sanitize_weights_label(weights_path: Path) -> str:
    try:
        return weights_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return weights_path.name


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--weights", default="exports/metal/h2o_lightning_4b_q4q8.h2ometal")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--oracle-json", default="work/fixtures/oracle_bf16.json")
    ap.add_argument("--out", default="receipts/gate_metal_all.json")
    ap.add_argument("--cli", default=None, help="Explicit path to h2o-lightning-cli release binary")
    ap.add_argument("--timeout", type=int, default=600, help="CLI subprocess timeout in seconds")
    ap.add_argument("--allow-stale-cli", action="store_true", help="Skip source-vs-binary mtime staleness check")
    args = ap.parse_args()

    cli = resolve_cli(args.cli, allow_stale=args.allow_stale_cli)
    model_dir = resolve_input_path(args.model_dir)
    weights_path = resolve_input_path(args.weights)
    manifest_path = resolve_input_path(args.manifest)
    oracle_path = resolve_input_path(args.oracle_json)
    out_p = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)

    with tempfile.TemporaryDirectory(prefix="h2o_metal_gate_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        images_src = manifest_path.parent / "images"
        if images_src.exists():
            (tmp_path / "images").symlink_to(images_src.resolve())
        ordered = build_ordered_manifest(manifest_path, tmp_path / "manifest_ordered.json")
        raw_out = tmp_path / "metal_gate_raw.json"

        t0 = time.time()
        try:
            proc = subprocess.run(
                [
                    str(cli),
                    "gate-g5",
                    "--backend", "metal",
                    "--model-dir", str(model_dir),
                    "--weights", str(weights_path),
                    "--manifest", str(ordered),
                    "--out", str(raw_out),
                ],
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            print(f"ERROR: Metal CLI timed out after {args.timeout}s", file=sys.stderr)
            if exc.stderr:
                print(exc.stderr, file=sys.stderr)
            raise SystemExit(1) from exc

        wall_s = time.time() - t0
        if proc.returncode != 0:
            if proc.stdout:
                print(proc.stdout, file=sys.stderr)
            if proc.stderr:
                print(proc.stderr, file=sys.stderr)
            raise SystemExit(f"Metal CLI failed rc={proc.returncode}")
        print(f"Metal CLI finished in {wall_s:.2f}s: {proc.stdout.strip()}", flush=True)

        sw = json.loads(raw_out.read_text(encoding="utf-8"))

    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_by_id = {it["id"]: it for split in ("dev", "heldout") for it in manifest[split]}
    oracle_by_id = {it["id"]: it for split in ("dev", "heldout") for it in oracle[split]}

    # 1. Gate M-G2: Two-way + one-way startup probe vs BF16 oracle
    op = oracle["probes"]["trim_True"]
    p2 = sw["probe_two_way_raw_t1"]
    p1 = sw["probe_one_way_raw_t1"]
    pyfr = sw["probe_two_way_yfr"]
    g2_finite = all_finite(p2, p1, pyfr) and len(p2) == len(op["two_way_raw_probs_t1"]) and len(p1) == len(op["one_way_raw_probs_t1"])
    sep = max(abs(a - b) for a, b in zip(p2, p1)) if g2_finite else float("nan")
    drift_raw = max(abs(a - b) for a, b in zip(p2, op["two_way_raw_probs_t1"])) if g2_finite else float("nan")
    drift_one_way = max(abs(a - b) for a, b in zip(p1, op["one_way_raw_probs_t1"])) if g2_finite else float("nan")
    drift_yfr = (
        max(abs(pyfr[k] - op["two_way_answer"]["probabilities"][k]) for k in ("x", "y", "z"))
        if g2_finite and all(k in pyfr for k in ("x", "y", "z"))
        else float("nan")
    )
    g2_pass = (
        g2_finite
        and all_finite(sep, drift_raw, drift_one_way, drift_yfr)
        and sep >= MIN_G2_SEP
        and drift_raw < MAX_G2_DRIFT_RAW
        and drift_yfr < MAX_G2_DRIFT_YFR
        and drift_one_way < MAX_G2_DRIFT_ONEWAY_RAW
    )
    print(
        f"[M-G2 PROBE] sep={sep:.5f} drift_raw={drift_raw:.5f} drift_1way={drift_one_way:.5f} "
        f"drift_yfr={drift_yfr:.5f} repeat_bit_equal={sw['repeat_bit_equal']} ({'PASS' if g2_pass else 'FAIL'})",
        flush=True,
    )

    # 2. Gates M-G3 (decide) and M-G4 (box) vs BF16 oracle — with strict completeness & finite checks
    split_reports: dict[str, Any] = {}
    all_items_complete = True
    all_values_finite = g2_finite

    for split in ("dev", "heldout"):
        expected_ids = [it["id"] for it in manifest[split]]
        expected_decide_ids = [it["id"] for it in manifest[split] if it["kind"] == "decide"]
        expected_box_ids = [it["id"] for it in manifest[split] if it["kind"] == "box"]

        split_items = [it for it in sw["items"] if it["split"] == split]
        got_ids = [it["id"] for it in split_items]
        if len(got_ids) != len(expected_ids) or set(got_ids) != set(expected_ids):
            all_items_complete = False
            print(
                f"  [ERROR] Split '{split}' item mismatch: got {len(got_ids)} ({sorted(got_ids)}) vs expected {len(expected_ids)}",
                file=sys.stderr,
            )

        decide_recs = []
        box_recs = []
        for it in split_items:
            iid = it["id"]
            if iid not in oracle_by_id or iid not in manifest_by_id:
                all_items_complete = False
                continue
            o_it = oracle_by_id[iid]
            if it["kind"] == "decide":
                o_ans = o_it["answer"]
                qtype = o_ans["type"]
                raw_ok = (
                    all_finite(it["raw_probs_t1"])
                    and len(it["raw_probs_t1"]) == len(o_it["raw_probs_t1"])
                    and len(it["raw_probs_t1"]) > 0
                )
                raw_dp = max(abs(a - b) for a, b in zip(it["raw_probs_t1"], o_it["raw_probs_t1"])) if raw_ok else float("nan")
                if qtype == "choice":
                    probs_ok = (
                        isinstance(it.get("probabilities"), dict)
                        and all(k in it["probabilities"] for k in o_ans["probabilities"])
                        and all_finite(it["probabilities"])
                    )
                    yfr_dp = (
                        max(abs(it["probabilities"][k] - o_ans["probabilities"][k]) for k in o_ans["probabilities"])
                        if probs_ok
                        else float("nan")
                    )
                    match = probs_ok and (it.get("choice") == o_ans["choice"])
                elif qtype == "noul":
                    noul_ok = all_finite(it.get("noul"))
                    yfr_dp = abs(it["noul"] - o_ans["noul"]) if noul_ok else float("nan")
                    match = noul_ok and ((it["noul"] >= 0.5) == (o_ans["noul"] >= 0.5))
                else:
                    score_ok = all_finite(it.get("score"))
                    yfr_dp = abs(it["score"] - o_ans["score"]) if score_ok else float("nan")
                    match = score_ok and (round(it["score"]) == round(o_ans["score"]))

                item_finite = raw_ok and all_finite(raw_dp, yfr_dp, it.get("vision_ms", 0.0), it.get("backbone_ms", 0.0))
                if not item_finite:
                    all_values_finite = False

                rec = {
                    "id": iid, "seq_len": it["seq_len"], "match": bool(match and item_finite),
                    "raw_dp": raw_dp, "yfr_dp": yfr_dp,
                    "vision_ms": round(float(it["vision_ms"]), 2), "backbone_ms": round(float(it["backbone_ms"]), 2),
                }
                decide_recs.append(rec)
                print(
                    f"  [M-G3 {split:7s} | {iid:22s}] seq={it['seq_len']:4d} match={str(rec['match']):5s} "
                    f"raw_dp={raw_dp:.5f} yfr_dp={yfr_dp:.5f} ({it['vision_ms']:.1f}+{it['backbone_ms']:.1f} ms)",
                    flush=True,
                )
            else:
                o_box = o_it
                gt = manifest_by_id[iid].get("gt_box")
                box_finite = all_finite(it.get("box"), it.get("present"), it.get("confidence"), it.get("total_ms"))
                if not box_finite:
                    all_values_finite = False
                iou_ref = iou_box(it["box"], o_box["box"]) if box_finite else 0.0
                iou_gt = iou_box(it["box"], gt) if (gt is not None and box_finite) else None
                valid_json = box_finite and is_valid_box_json(it.get("found"), it.get("raw_text"))
                rec = {
                    "id": iid,
                    "valid_json": valid_json,
                    "box": it["box"],
                    "oracle_box": o_box["box"],
                    "iou_vs_oracle": round(iou_ref, 4),
                    "iou_vs_gt": round(iou_gt, 4) if iou_gt is not None else None,
                    "present": round(float(it["present"]), 4),
                    "oracle_present": round(float(o_box["present"]), 4),
                    "confidence": round(float(it["confidence"]), 4),
                    "total_ms": round(float(it["total_ms"]), 2),
                }
                box_recs.append(rec)
                print(
                    f"  [M-G4 {split:7s} | {iid:22s}] valid={str(valid_json):5s} IoU_ref={iou_ref:.3f} IoU_gt={iou_gt} "
                    f"pres={it['present']:.3f}/{o_box['present']:.3f} ({it['total_ms']:.1f} ms)",
                    flush=True,
                )

        if len(decide_recs) != len(expected_decide_ids) or len(box_recs) != len(expected_box_ids):
            all_items_complete = False

        present_boxes = [b for b in box_recs if b["iou_vs_gt"] is not None]
        absent_boxes = [b for b in box_recs if b["iou_vs_gt"] is None]
        mean_raw = round(float(np.mean([r["raw_dp"] for r in decide_recs])), 6) if decide_recs else float("nan")
        max_raw = round(float(np.max([r["raw_dp"] for r in decide_recs])), 6) if decide_recs else float("nan")
        mean_yfr = round(float(np.mean([r["yfr_dp"] for r in decide_recs])), 6) if decide_recs else float("nan")
        max_yfr = round(float(np.max([r["yfr_dp"] for r in decide_recs])), 6) if decide_recs else float("nan")
        mean_iou_oracle = round(float(np.mean([b["iou_vs_oracle"] for b in present_boxes])), 4) if present_boxes else None
        mean_iou_gt = round(float(np.mean([b["iou_vs_gt"] for b in present_boxes])), 4) if present_boxes else None
        absent_max_pres = max((b["present"] for b in absent_boxes), default=None)

        split_reports[split] = {
            "decide_count": len(decide_recs),
            "expected_decide_count": len(expected_decide_ids),
            "argmax_matches": sum(1 for r in decide_recs if r["match"]),
            "mean_raw_dp": mean_raw,
            "max_raw_dp": max_raw,
            "mean_yfr_dp": mean_yfr,
            "max_yfr_dp": max_yfr,
            "box_count": len(box_recs),
            "expected_box_count": len(expected_box_ids),
            "box_all_valid_json": bool(box_recs) and all(b["valid_json"] for b in box_recs),
            "box_mean_iou_vs_oracle": mean_iou_oracle,
            "box_mean_iou_vs_gt": mean_iou_gt,
            "box_absent_max_present": absent_max_pres,
            "decide_records": decide_recs,
            "box_records": box_recs,
        }

    all_decide_pass = all(
        split_reports[s]["decide_count"] == split_reports[s]["expected_decide_count"]
        and split_reports[s]["argmax_matches"] == split_reports[s]["decide_count"]
        and all_finite(
            split_reports[s]["mean_raw_dp"],
            split_reports[s]["max_raw_dp"],
            split_reports[s]["mean_yfr_dp"],
            split_reports[s]["max_yfr_dp"],
        )
        and split_reports[s]["mean_raw_dp"] <= MAX_SPLIT_MEAN_RAW_DP
        and split_reports[s]["max_raw_dp"] <= MAX_SPLIT_MAX_RAW_DP
        and split_reports[s]["mean_yfr_dp"] <= MAX_SPLIT_MEAN_YFR_DP
        and split_reports[s]["max_yfr_dp"] <= MAX_SPLIT_MAX_YFR_DP
        for s in ("dev", "heldout")
    )
    all_box_pass = (
        split_reports["dev"]["box_count"] == split_reports["dev"]["expected_box_count"]
        and split_reports["heldout"]["box_count"] == split_reports["heldout"]["expected_box_count"]
        and split_reports["dev"]["box_all_valid_json"]
        and split_reports["heldout"]["box_all_valid_json"]
        and split_reports["dev"]["box_mean_iou_vs_gt"] is not None
        and split_reports["dev"]["box_mean_iou_vs_gt"] >= MIN_BOX_IOU_VS_GT
        and split_reports["dev"]["box_mean_iou_vs_oracle"] is not None
        and split_reports["dev"]["box_mean_iou_vs_oracle"] >= MIN_BOX_IOU_VS_ORACLE
        and split_reports["heldout"]["box_mean_iou_vs_gt"] is not None
        and split_reports["heldout"]["box_mean_iou_vs_gt"] >= MIN_BOX_IOU_VS_GT
        and split_reports["heldout"]["box_mean_iou_vs_oracle"] is not None
        and split_reports["heldout"]["box_mean_iou_vs_oracle"] >= MIN_BOX_IOU_VS_ORACLE
        and split_reports["heldout"]["box_absent_max_present"] is not None
        and split_reports["heldout"]["box_absent_max_present"] < MAX_BOX_ABSENT_PRESENT
    )
    passed = (
        g2_pass
        and all_items_complete
        and all_values_finite
        and all_decide_pass
        and all_box_pass
        and bool(sw.get("repeat_bit_equal"))
    )

    report = {
        "backend": "metal",
        "weights": sanitize_weights_label(weights_path),
        "weights_recipe": sw.get("weights_recipe"),
        "gpu_profile": sw.get("gpu_profile"),
        "init_ms": round(float(sw["init_ms"]), 2),
        "mmap_ms": round(float(sw["mmap_ms"]), 2),
        "wall_seconds_all_22_items": round(wall_s, 2),
        "repeat_bit_equal": bool(sw.get("repeat_bit_equal")),
        "g2_probe": {
            "sep": round(sep, 6),
            "drift_raw": round(drift_raw, 6),
            "drift_one_way_raw": round(drift_one_way, 6),
            "drift_yfr": round(drift_yfr, 6),
            "passed": g2_pass,
        },
        "splits": split_reports,
        "passed": passed,
    }
    write_json_atomic(out_p, report)
    print(
        f"\nMETAL GATES M-G2..M-G5 {'PASS' if passed else 'FAIL'}! "
        f"init={sw['init_ms']:.1f}ms wall_all_22={wall_s:.2f}s "
        f"dev={split_reports['dev']['argmax_matches']}/{split_reports['dev']['decide_count']} "
        f"(raw={split_reports['dev']['mean_raw_dp']:.4f}/{split_reports['dev']['max_raw_dp']:.4f}) "
        f"heldout={split_reports['heldout']['argmax_matches']}/{split_reports['heldout']['decide_count']} "
        f"(raw={split_reports['heldout']['mean_raw_dp']:.4f}/{split_reports['heldout']['max_raw_dp']:.4f}) "
        f"dev_box_gt={split_reports['dev']['box_mean_iou_vs_gt']} ho_box_gt={split_reports['heldout']['box_mean_iou_vs_gt']}",
        flush=True,
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
