"""Gate G5: End-to-End Swift 6.4 Release CLI vs Python Core AI Runtime Parity + Determinism + Latency."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from h2o_coreai.host import options_of, render_state


def build_ordered_manifest(manifest_path: Path, out_path: Path) -> Path:
    """Annotate manifest.json items with exact Python `state_text` and `ordered_options`
    so Swift and Python feed byte-identical prompt strings."""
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
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--vision", required=True)
    ap.add_argument("--py-report", default="work/gate_g2_g3_g4_q4km_attn6.json")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--cli", default="")
    ap.add_argument("--out", default="work/gate_swift_g5.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.cli:
        cli_path = root / args.cli
    else:
        candidates = [
            root / ".build/out/Products/Release/h2o-lightning-cli",
            root / ".build/release/h2o-lightning-cli",
            root / ".build/arm64-apple-macosx/release/h2o-lightning-cli",
            root / "swift/.build/out/Products/Release/h2o-lightning-cli",
            root / "swift/.build/release/h2o-lightning-cli",
            root / "swift/.build/arm64-apple-macosx/release/h2o-lightning-cli",
        ]
        cli_path = next((p for p in candidates if p.exists()), candidates[0])
    ordered_manifest = build_ordered_manifest(root / args.manifest, root / "work/fixtures/manifest_ordered.json")
    swift_raw_out = root / "work/swift_g5_raw.json"

    cmd = [
        str(cli_path),
        "gate-g5",
        "--model-dir", str(root / args.model_dir),
        "--backbone", str(root / args.backbone),
        "--metadata", str(root / args.metadata),
        "--vision", str(root / args.vision),
        "--manifest", str(ordered_manifest),
        "--out", str(swift_raw_out),
    ]
    print("Running Swift Release CLI Gate G5...", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit(f"Swift CLI failed with rc={proc.returncode}")
    print(f"Swift CLI finished in {dt:.2f}s: {proc.stdout.strip()}", flush=True)

    sw = json.loads(swift_raw_out.read_text())
    py = json.loads((root / args.py_report).read_text())

    # 1. Compare startup probe (two-way + one-way + Y_FR)
    py_g2 = py["g2_probe"]
    probe_two_diff = max(abs(a - b) for a, b in zip(sw["probe_two_way_raw_t1"], py_g2["two_way_raw_probs_t1"]))
    probe_one_diff = max(abs(a - b) for a, b in zip(sw["probe_one_way_raw_t1"], py_g2["one_way_raw_probs_t1"]))
    probe_yfr_diff = max(
        abs(sw["probe_two_way_yfr"][k] - py_g2["two_way_yfr"][k]) for k in ("x", "y", "z")
    )
    print(
        f"[G5 PROBE] two_way_diff={probe_two_diff:.2e} one_way_diff={probe_one_diff:.2e} "
        f"yfr_diff={probe_yfr_diff:.2e} repeat_bit_equal={sw['repeat_bit_equal']}",
        flush=True,
    )

    # 2. Index Python items by ID
    py_decide: dict[str, dict[str, Any]] = {}
    py_box: dict[str, dict[str, Any]] = {}
    for split in ("dev", "heldout"):
        if split not in py["splits"]:
            continue
        for r in py["splits"][split]["decide_records"]:
            py_decide[r["id"]] = r
        for r in py["splits"][split]["box_records"]:
            py_box[r["id"]] = r

    max_dp = max(probe_two_diff, probe_one_diff, probe_yfr_diff)
    decide_diffs = []
    box_diffs = []
    warm_latencies_ms = []

    for item in sw["items"]:
        iid = item["id"]
        if item["kind"] == "decide":
            pr = py_decide[iid]
            p_ans = pr["coreai_answer"]
            dp = 0.0
            if "probabilities" in item and isinstance(p_ans.get("probabilities"), dict):
                dp = max(abs(float(item["probabilities"][k]) - float(p_ans["probabilities"][k])) for k in p_ans["probabilities"])
            elif "noul" in item and "noul" in p_ans:
                dp = abs(float(item["noul"]) - float(p_ans["noul"]))
            elif "score" in item and "score" in p_ans:
                dp = abs(float(item["score"]) - float(p_ans["score"]))
            max_dp = max(max_dp, dp)
            choice_match = item.get("choice") == p_ans.get("choice")
            if item["backbone_ms"] < 2000:
                warm_latencies_ms.append(float(item["backbone_ms"]))
            decide_diffs.append({
                "id": iid,
                "split": item["split"],
                "choice_match": choice_match,
                "swift_vs_python_dp": dp,
                "vision_ms": round(float(item["vision_ms"]), 2),
                "backbone_ms": round(float(item["backbone_ms"]), 2),
            })
            print(
                f"  [G5 decide | {iid:24s}] choice_match={choice_match} diff={dp:.2e} "
                f"({item['vision_ms']:.0f}+{item['backbone_ms']:.0f} ms)",
                flush=True,
            )
        elif item["kind"] == "box":
            pr = py_box[iid]
            box_match = item["box"] == pr["coreai_box"]
            pres_diff = abs(float(item["present"]) - float(pr["coreai_present"]))
            conf_diff = abs(float(item["confidence"]) - float(pr["coreai_confidence"]))
            max_dp = max(max_dp, pres_diff, conf_diff)
            box_diffs.append({
                "id": iid,
                "split": item["split"],
                "box_exact_match": box_match,
                "swift_box": item["box"],
                "python_box": pr["coreai_box"],
                "present_diff": pres_diff,
                "confidence_diff": conf_diff,
            })
            print(
                f"  [G5 box    | {iid:24s}] exact={box_match} pres_diff={pres_diff:.2e} conf_diff={conf_diff:.2e}",
                flush=True,
            )

    all_choice_match = all(r["choice_match"] for r in decide_diffs)
    all_box_match = all(r["box_exact_match"] for r in box_diffs)
    max_decide_dp = max((r["swift_vs_python_dp"] for r in decide_diffs), default=0.0)
    passed = bool(sw["repeat_bit_equal"]) and all_choice_match and all_box_match and max_decide_dp <= 1e-3 and max_dp <= 2.5e-3

    report = {
        "passed": passed,
        "repeat_bit_equal": bool(sw["repeat_bit_equal"]),
        "max_swift_vs_python_dp": max_dp,
        "probe_two_way_diff": probe_two_diff,
        "probe_one_way_diff": probe_one_diff,
        "probe_yfr_diff": probe_yfr_diff,
        "decide_matches": f"{sum(r['choice_match'] for r in decide_diffs)}/{len(decide_diffs)}",
        "box_exact_matches": f"{sum(r['box_exact_match'] for r in box_diffs)}/{len(box_diffs)}",
        "warm_backbone_ms_median": round(sorted(warm_latencies_ms)[len(warm_latencies_ms) // 2], 2) if warm_latencies_ms else None,
        "warm_backbone_ms_min": round(min(warm_latencies_ms), 2) if warm_latencies_ms else None,
        "elapsed_seconds": round(dt, 2),
        "decide_diffs": decide_diffs,
        "box_diffs": box_diffs,
    }
    out_p = root / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(
        f"\nGate G5 {'PASS' if passed else 'FAIL'}! max|Δp|={max_dp:.2e}, "
        f"decide={report['decide_matches']}, box={report['box_exact_matches']}, "
        f"repeat_bit_equal={report['repeat_bit_equal']}, warm_median={report['warm_backbone_ms_median']} ms",
        flush=True,
    )
    assert passed, "Gate G5 FAILED!"


if __name__ == "__main__":
    main()
