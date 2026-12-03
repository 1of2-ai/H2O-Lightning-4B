"""Phase M0 Gate: Evaluate `affine_q4_q8_g32` (symmetric int8_g32 on 128 sensitive layers,
asymmetric uint4_g32 on 72 bulk MLP layers, FP16 on in_proj_a/b & 283-row readout_lm_head,
per-row symmetric int8 embeddings) on H2O two-way startup probe + `dev` split (never touches `heldout`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from h2o_coreai.backbone_dynamic import H2ODynamicBackbone
from h2o_coreai.calhead import (
    YFRCalibrator,
    format_calibrated_answer,
    logits_to_option_logprobs,
    probabilities,
)
from h2o_coreai.host import (
    IMAGE_PAD_TOKEN_ID,
    PROBE_QUESTION,
    PROBE_STATE,
    VISION_BUCKETS_BY_NAME,
    build_chat_text,
    build_readout_vocab,
    build_user_turn,
    compute_mrope_cos_sin,
    compute_mrope_positions,
    encode_multimodal_prompt,
    load_h2o_tokenizer,
    options_of,
    preprocess_image_to_patches,
    render_instructions,
    render_state,
)
from h2o_coreai.vision_model import Qwen35VisionEncoderFP16W32

ROOT = Path(__file__).resolve().parents[1]

SENSITIVE_DOWN_LAYERS = {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31}
BOUNDARY_MLP_LAYERS = {0, 1, 30, 31}
COMPACT_TAP_DOWN_LAYERS = {0, 10, 16, 21, 26, 31}


def quantize_dequantize_int8_g32(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Exact mirror of `.h2ometal` symmetric per-group-32 int8 quantization."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8)
    dq = (q.to(torch.float16) * scale).reshape(orig_shape)
    return dq


def quantize_dequantize_uint4_g32(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Exact mirror of `.h2ometal` asymmetric per-group-32 uint4 quantization."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=-1, keepdim=True).to(torch.float16)
    w_max = wf.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((w_max.float() - w_min.float()) / 15.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round((wf - w_min.float()) / scale.float()).clamp(0, 15).to(torch.uint8)
    dq = (q.to(torch.float16) * scale + w_min).reshape(orig_shape)
    return dq


def classify_linear_layer(name: str, recipe: str = "affine_q4_q8_g32") -> str:
    """Return 'fp16', 'int8_g32', or 'uint4_g32' for the requested weight recipe."""
    if name.endswith("readout_lm_head") or name.endswith("in_proj_a") or name.endswith("in_proj_b"):
        return "fp16"
    parts = name.split(".")
    idx = int(parts[parts.index("layers") + 1]) if "layers" in parts else -1
    proj = parts[-1]

    if recipe == "affine_q4_q8_g32":
        if ".linear_attn." in name or ".self_attn." in name:
            return "int8_g32"
        if ".mlp." in name:
            if proj == "down_proj" and idx in SENSITIVE_DOWN_LAYERS:
                return "int8_g32"
            if proj in ("gate_proj", "up_proj") and idx in BOUNDARY_MLP_LAYERS:
                return "int8_g32"
            return "uint4_g32"
        return "fp16"

    if recipe == "affine_q4_compact_g32":
        # Keep Full-Attn, GDN out_proj, boundary layers 0/31, and YFR tap-adjacent down_proj in int8_g32;
        # pack GDN qkvz and all interior MLPs in uint4_g32 (~2.38 GiB active backbone).
        if ".self_attn." in name:
            return "int8_g32"
        if ".linear_attn." in name:
            return "int8_g32" if (proj == "out_proj" or idx == 0) else "uint4_g32"
        if ".mlp." in name:
            if idx in (0, 31):
                return "int8_g32"
            if proj == "down_proj" and idx in COMPACT_TAP_DOWN_LAYERS:
                return "int8_g32"
            return "uint4_g32"
        return "fp16"

    if recipe == "affine_q4_ultracompact_g32":
        # Keep only Full-Attn + boundary layers 0/31 in int8_g32; all interior GDN + MLP in uint4_g32 (~2.28 GiB).
        if ".self_attn." in name:
            return "int8_g32"
        if idx in (0, 31):
            return "int8_g32"
        return "uint4_g32"

    if recipe == "affine_q4_all_g32":
        # Maximum uint4_g32 density: keep only boundary layers 0 and 31 in int8_g32 (~2.17 GiB active backbone).
        if idx in (0, 31):
            return "int8_g32"
        return "uint4_g32"

    raise ValueError(f"Unknown recipe: {recipe}")


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--oracle-json", default="work/fixtures/oracle_bf16.json")
    ap.add_argument("--oracle-residuals", default="work/fixtures/oracle_bf16_residuals.npz")
    ap.add_argument(
        "--recipe",
        choices=("affine_q4_q8_g32", "affine_q4_compact_g32", "affine_q4_ultracompact_g32", "affine_q4_all_g32"),
        default="affine_q4_q8_g32",
    )
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-seq", type=int, default=1200)
    ap.add_argument("--out", default="work/gate_m0_affine_q4q8.json")
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    serve_cfg = json.loads((model_dir / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(model_dir)
    cal = YFRCalibrator(model_dir)
    rv = build_readout_vocab(serve_cfg, tok)
    wide_labels = [(lbl, [int(i) for i in ids]) for lbl, ids in serve_cfg["wide_labels"]]

    t0 = time.time()
    model = H2ODynamicBackbone.from_local_checkpoint(
        model_dir, target_dtype=torch.float16, quantize_embeddings_int8=True
    )
    print(f"Loaded dynamic FP16 backbone in {time.time() - t0:.2f}s", flush=True)

    counts = {"fp16": 0, "int8_g32": 0, "uint4_g32": 0}
    embed_bytes = sum(b.numel() * b.element_size() for b in model.embedder.buffers())
    active_bytes = 0
    tq = time.time()
    for name, mod in model.core.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        kind = classify_linear_layer(name, args.recipe)
        counts[kind] += 1
        n_el = mod.weight.numel()
        if kind == "int8_g32":
            mod.weight.copy_(quantize_dequantize_int8_g32(mod.weight))
            active_bytes += n_el + (n_el // 32) * 2
        elif kind == "uint4_g32":
            mod.weight.copy_(quantize_dequantize_uint4_g32(mod.weight))
            active_bytes += n_el // 2 + (n_el // 32) * 4
        else:
            active_bytes += n_el * 2
    total_bytes = embed_bytes + active_bytes
    print(
        f"Quantized {args.recipe} in {time.time() - tq:.2f}s -> {counts}, "
        f"active_backbone={active_bytes / (1024**3):.3f} GiB, with_embed={total_bytes / (1024**3):.3f} GiB",
        flush=True,
    )

    device = torch.device(args.device)
    model = model.to(device).eval()

    vis = Qwen35VisionEncoderFP16W32.from_local_checkpoint(model_dir).to(device).eval()
    oracle = json.loads((ROOT / args.oracle_json).read_text())
    oracle_res = np.load(ROOT / args.oracle_residuals)
    manifest = json.loads((ROOT / args.manifest).read_text())

    def run_decide(ids: list[int], mm_types: list[int], img_embeds: list[torch.Tensor], img_grids: list[tuple[int, int, int]], bidir: bool):
        S = len(ids)
        ids_t = torch.tensor([ids], dtype=torch.int32, device=device)
        emb = model.embedder(ids_t)
        if img_embeds:
            emb = emb.clone()
            flat_vis = torch.cat(img_embeds, dim=0).to(device=device, dtype=torch.float16)
            img_mask = [i for i, tid in enumerate(ids) if tid == IMAGE_PAD_TOKEN_ID]
            assert len(img_mask) == flat_vis.shape[0]
            emb[0, torch.tensor(img_mask, dtype=torch.long, device=device), :] = flat_vis
        pos_3d, _ = compute_mrope_positions(mm_types, img_grids)
        cos16, sin16 = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
        cos16, sin16 = cos16.to(device), sin16.to(device)
        neg_inf = torch.finfo(torch.float16).min
        mask = (
            torch.zeros((1, 1, S, S), dtype=torch.float16, device=device)
            if bidir
            else torch.triu(torch.full((S, S), neg_inf, dtype=torch.float16, device=device), diagonal=1).view(1, 1, S, S)
        )
        sel = torch.zeros((1, 1, S), dtype=torch.float16, device=device)
        sel[0, 0, S - 1] = 1.0
        logits, aux = model.core.forward_decide(emb, cos16, sin16, mask, sel)
        return logits.float().cpu().numpy()[0], aux.to(torch.float16).cpu().numpy()

    # 1. Official two-way probe
    names, descs = options_of(PROBE_QUESTION)
    user = build_user_turn(
        render_state(PROBE_STATE, trim=True),
        render_instructions(PROBE_QUESTION["instructions"]),
        descs,
        [lbl for lbl, _ in wide_labels],
        trim=True,
        ask=serve_cfg["prompt"]["ask"],
    )
    chat = build_chat_text(serve_cfg["prompt"]["system_override"], user, num_images=0, quote=True)
    ids, mm = encode_multimodal_prompt(chat, tok)
    lg_two, aux_two = run_decide(ids, mm, [], [], True)
    lg_one, _ = run_decide(ids, mm, [], [], False)
    lps_two = logits_to_option_logprobs(lg_two, [wide_labels[i][1] for i in range(len(names))], rv["id_to_row"])
    lps_one = logits_to_option_logprobs(lg_one, [wide_labels[i][1] for i in range(len(names))], rv["id_to_row"])
    p_two = probabilities(lps_two, 1.0)
    p_one = probabilities(lps_one, 1.0)
    ans_two = format_calibrated_answer(
        "choice", names, descs, lps_two, serve_cfg, input_tokens=len(ids), residual_4x2560_fp16=aux_two, calibrator=cal
    )
    o_probe = oracle["probes"]["trim_True"]
    drift_raw = max(abs(a - b) for a, b in zip(p_two, o_probe["two_way_raw_probs_t1"]))
    drift_yfr = max(abs(ans_two["probabilities"][k] - o_probe["two_way_answer"]["probabilities"][k]) for k in names)
    sep = max(abs(a - b) for a, b in zip(p_two, p_one))
    print(f"[M0 PROBE] sep={sep:.5f} drift_raw={drift_raw:.5f} drift_yfr={drift_yfr:.5f}", flush=True)

    # 2. Dev decide fixtures (strictly dev only!)
    oracle_by_id = {it["id"]: it for it in oracle["dev"]}
    fixtures_dir = (ROOT / args.manifest).parent
    records = []
    for item in manifest["dev"]:
        if item["kind"] != "decide":
            continue
        q = item["question"]
        qtype = q["type"]
        names, descs = options_of(q)
        imgs = item.get("images", [])
        img_embeds = []
        img_grids = []
        for entry in imgs:
            b = VISION_BUCKETS_BY_NAME[entry["bucket"]]
            vis.bake_bucket(b)
            im = Image.open(fixtures_dir / entry["path"]).convert("RGB")
            patches = preprocess_image_to_patches(im, b, use_pillow_native=True)
            img_embeds.append(vis(torch.from_numpy(patches).to(device)))
            img_grids.append(b.grid_thw)
        user = build_user_turn(
            render_state(item["state"], trim=True),
            render_instructions(q.get("instructions", "")),
            descs,
            [lbl for lbl, _ in wide_labels],
            trim=True,
            ask=serve_cfg["prompt"]["ask"],
        )
        chat = build_chat_text(serve_cfg["prompt"]["system_override"], user, num_images=len(imgs), quote=True)
        ids, mm = encode_multimodal_prompt(chat, tok, image_grids_thw=img_grids)
        if len(ids) > args.max_seq:
            print(f"  [SKIP >max_seq] {item['id']} seq={len(ids)}", flush=True)
            continue
        lg, aux = run_decide(ids, mm, img_embeds, img_grids, True)
        lps = logits_to_option_logprobs(lg, [wide_labels[i][1] for i in range(len(names))], rv["id_to_row"])
        p1 = probabilities(lps, 1.0)
        ans = format_calibrated_answer(
            qtype, names, descs, lps, serve_cfg,
            input_tokens=len(ids), residual_4x2560_fp16=aux, calibrator=cal,
            is_image=bool(imgs), apply_idk=bool(item.get("apply_idk", False)),
        )
        o_it = oracle_by_id[item["id"]]
        raw_dp = max(abs(a - b) for a, b in zip(p1, o_it["raw_probs_t1"]))
        o_ans = o_it["answer"]
        if qtype == "choice":
            yfr_dp = max(abs(ans["probabilities"][k] - o_ans["probabilities"][k]) for k in names)
            match = ans["choice"] == o_ans["choice"]
        elif qtype == "noul":
            yfr_dp = abs(ans["noul"] - o_ans["noul"])
            match = (ans["noul"] >= 0.5) == (o_ans["noul"] >= 0.5)
        else:
            yfr_dp = abs(ans["score"] - o_ans["score"])
            match = round(ans["score"]) == round(o_ans["score"])
        res_cos = min(cosine_1d(aux[k], oracle_res[item["id"]][k]) for k in range(4))
        records.append({
            "id": item["id"], "seq_len": len(ids), "match": match,
            "raw_dp": raw_dp, "yfr_dp": yfr_dp, "min_res_cos": res_cos,
        })
        print(
            f"  [M0 dev | {item['id']:22s}] seq={len(ids):4d} match={str(match):5s} "
            f"raw_dp={raw_dp:.5f} yfr_dp={yfr_dp:.5f} min_res_cos={res_cos:.6f}",
            flush=True,
        )

    summary = {
        "recipe": args.recipe,
        "counts": counts,
        "active_backbone_est_gib": round(active_bytes / (1024**3), 3),
        "backbone_est_gib": round(total_bytes / (1024**3), 3),
        "probe": {"sep": sep, "drift_raw": drift_raw, "drift_yfr": drift_yfr},
        "dev_matches": f"{sum(r['match'] for r in records)}/{len(records)}",
        "dev_mean_raw_dp": float(np.mean([r["raw_dp"] for r in records])),
        "dev_max_raw_dp": float(np.max([r["raw_dp"] for r in records])),
        "dev_mean_yfr_dp": float(np.mean([r["yfr_dp"] for r in records])),
        "dev_max_yfr_dp": float(np.max([r["yfr_dp"] for r in records])),
        "passed": (
            sep >= 0.15
            and drift_raw < 0.05
            and drift_yfr < 0.05
            and all(r["match"] for r in records)
        ),
        "records": records,
    }
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(
        f"\nGate M0 {'PASS' if summary['passed'] else 'FAIL'}! "
        f"dev={summary['dev_matches']} mean_raw_dp={summary['dev_mean_raw_dp']:.5f} "
        f"mean_yfr_dp={summary['dev_mean_yfr_dp']:.5f} probe_drift_raw={drift_raw:.5f}",
        flush=True,
    )
    assert summary["passed"], "Gate M0 FAILED!"


if __name__ == "__main__":
    main()
