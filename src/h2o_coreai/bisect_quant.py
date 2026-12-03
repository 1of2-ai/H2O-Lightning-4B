"""Fast eager palettization evaluator for `H2ODynamicBackbone` on the `dev` split (never touches `heldout`)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from coreai_models.export.compression import palettize_pytorch_model
from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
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

ROOT = Path(__file__).resolve().parents[2]


def ensure_venv_ninja_on_path() -> None:
    venv_bin = str(ROOT / ".venv" / "bin")
    if venv_bin not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
    from coreai_opt.deps._kmeans1d.core import _dll

    _dll()


def estimate_backbone_bytes(model: H2ODynamicBackbone) -> dict[str, float]:
    emb_bytes = sum(b.numel() * b.element_size() for b in model.embedder.buffers())
    lut_bytes = 0
    fp16_bytes = 0
    n_4 = n_6 = n_8 = n_fp16 = 0

    for name, mod in model.core.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        fq = None
        for sub in mod.modules():
            if sub is not mod and hasattr(sub, "lut") and sub.lut is not None:
                fq = sub
                break
        if fq is not None:
            lut = fq.lut
            n_entries = int(lut.shape[-2]) if lut.ndim >= 2 else int(lut.shape[-1])
            nbits = int(round(np.log2(n_entries)))
            if nbits == 4:
                n_4 += 1
            elif nbits == 6:
                n_6 += 1
            elif nbits == 8:
                n_8 += 1
            lut_bytes += int(lut.numel()) * 2 + int((mod.weight.numel() * nbits + 7) // 8)
        else:
            n_fp16 += 1
            fp16_bytes += int(mod.weight.numel()) * 2

    # Norms + conv_weight + A_log/dt_bias (~2 MB)
    misc_bytes = 2_000_000
    total = emb_bytes + lut_bytes + fp16_bytes + misc_bytes
    return {
        "n_4bit": n_4,
        "n_6bit": n_6,
        "n_8bit": n_8,
        "n_fp16_linear": n_fp16,
        "emb_gb": round(emb_bytes / (1024**3), 3),
        "lut_gb": round(lut_bytes / (1024**3), 3),
        "fp16_gb": round(fp16_bytes / (1024**3), 3),
        "backbone_est_gb": round(total / (1024**3), 3),
        "total_with_vision_est_gb": round((total + 702_000_000) / (1024**3), 3),
    }


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--manifest", default="work/fixtures/manifest.json")
    ap.add_argument("--oracle-json", default="work/fixtures/oracle_bf16.json")
    ap.add_argument("--oracle-residuals", default="work/fixtures/oracle_bf16_residuals.npz")
    ap.add_argument("--emb-fp16", action="store_true")
    ap.add_argument("--max-seq", type=int, default=1200, help="Skip eager items longer than max-seq (tested on compiled AOT instead)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ensure_venv_ninja_on_path()
    model_dir = ROOT / args.model_dir
    manifest_path = ROOT / args.manifest
    fixtures_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    oracle_data = json.loads((ROOT / args.oracle_json).read_text())
    oracle_res = np.load(ROOT / args.oracle_residuals)
    oracle_by_id = {r["id"]: r for r in oracle_data["dev"]}

    t0 = time.time()
    model = H2ODynamicBackbone.from_local_checkpoint(
        model_dir, target_dtype=torch.float16, quantize_embeddings_int8=not args.emb_fp16
    )
    pal_cfg = KMeansPalettizerConfig.from_dict(yaml.safe_load((ROOT / args.config).read_text()))
    ex_s = 16
    ex_inputs = (
        torch.randn(1, ex_s, model.config.hidden_size, dtype=torch.float16),
        torch.ones(1, ex_s, 64, dtype=torch.float16),
        torch.zeros(1, ex_s, 64, dtype=torch.float16),
        torch.zeros(1, 1, ex_s, ex_s, dtype=torch.float16),
    )
    model = palettize_pytorch_model(model, ex_inputs, pal_cfg)
    pal_s = time.time() - t0
    est = estimate_backbone_bytes(model)
    print(f"Palettized {args.config} in {pal_s:.1f}s -> {est}", flush=True)

    dev = torch.device(args.device)
    model.to(dev)
    vis = Qwen35VisionEncoderFP16W32.from_local_checkpoint(model_dir).to(dev)

    serve_cfg = json.loads((model_dir / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(model_dir)
    rv = build_readout_vocab(serve_cfg, tok)
    cal = YFRCalibrator(model_dir)
    wide_labels = [(lbl, [int(i) for i in ids]) for lbl, ids in serve_cfg["wide_labels"]]

    def eval_decide_eager(state, question, images=(), bidirectional=True, apply_idk=False):
        names, descs = options_of(question)
        user = build_user_turn(
            render_state(state, trim=True),
            render_instructions(question.get("instructions")),
            descs,
            [lbl for lbl, _ in wide_labels],
            trim=True,
            ask=serve_cfg["prompt"]["ask"],
        )
        chat = build_chat_text(serve_cfg["prompt"]["system_override"], user, num_images=len(images), quote=True)
        img_embeds = []
        grids = []
        for img, b in images:
            vis.bake_bucket(b)
            patches = preprocess_image_to_patches(img, b, use_pillow_native=True)
            em = vis(torch.from_numpy(patches).to(dev)).to(torch.float16)
            img_embeds.append(em)
            grids.append(b.grid_thw)
        ids, mm_types = encode_multimodal_prompt(chat, tok, grids)
        pos_3d, _ = compute_mrope_positions(mm_types, grids)
        cos16, sin16 = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
        ids_t = torch.tensor([ids], dtype=torch.int32, device=dev)
        emb = model.embedder(ids_t)
        if img_embeds:
            cat = torch.cat(img_embeds, dim=0)
            pad_pos = [i for i, tid in enumerate(ids) if tid == IMAGE_PAD_TOKEN_ID]
            emb = emb.clone()
            emb[0, pad_pos, :] = cat
        S = len(ids)
        if bidirectional:
            mask = torch.zeros((1, 1, S, S), dtype=torch.float16, device=dev)
        else:
            neg_inf = torch.finfo(torch.float16).min
            mask = torch.triu(torch.full((S, S), neg_inf, dtype=torch.float16, device=dev), diagonal=1).view(1, 1, S, S)
        logits, aux = model.core.forward_decide(emb, cos16.to(dev), sin16.to(dev), mask)
        lps = logits_to_option_logprobs(
            logits.float().cpu().numpy()[0], [wide_labels[i][1] for i in range(len(names))], rv["id_to_row"]
        )
        raw_p = probabilities(lps, 1.0)
        aux_np = aux.to(torch.float16).cpu().numpy()
        ans = format_calibrated_answer(
            question.get("type", "choice"),
            names,
            descs,
            lps,
            serve_cfg,
            is_image=bool(images),
            input_tokens=S,
            residual_4x2560_fp16=aux_np,
            calibrator=cal,
            threshold=question.get("threshold"),
            apply_idk=apply_idk,
            apply_floor=True,
        )
        return raw_p, ans, aux_np

    # 1. Official two-way probe
    pref = oracle_data["probes"]["trim_True"]
    p2_raw, p2_ans, _ = eval_decide_eager(PROBE_STATE, PROBE_QUESTION, bidirectional=True)
    p1_raw, _, _ = eval_decide_eager(PROBE_STATE, PROBE_QUESTION, bidirectional=False)
    probe_sep = max(abs(a - b) for a, b in zip(p2_raw, p1_raw))
    probe_drift_raw = max(abs(a - b) for a, b in zip(p2_raw, pref["two_way_raw_probs_t1"]))
    probe_drift_yfr = max(
        abs(p2_ans["probabilities"][k] - pref["two_way_answer"]["probabilities"][k]) for k in ("x", "y", "z")
    )
    print(
        f"[PROBE] two={[round(x, 5) for x in p2_raw]} one={[round(x, 5) for x in p1_raw]} "
        f"sep={probe_sep:.5f} drift_raw={probe_drift_raw:.5f} drift_yfr={probe_drift_yfr:.5f}",
        flush=True,
    )

    # 2. All dev decide items
    recs = []
    for item in manifest["dev"]:
        if item["kind"] != "decide":
            continue
        oref = oracle_by_id[item["id"]]
        if oref["seq_len"] > args.max_seq:
            print(f"  [dev | {item['id']:24s}] skipped in eager sweep (seq={oref['seq_len']} > {args.max_seq})", flush=True)
            continue
        images = [
            (
                Image.open(fixtures_dir / (entry["path"] if isinstance(entry, dict) else entry)).convert("RGB"),
                VISION_BUCKETS_BY_NAME[oref["buckets"][i]],
            )
            for i, entry in enumerate(item.get("images", []))
        ]
        raw_p, ans, aux = eval_decide_eager(
            item["state"], item["question"], images=images, bidirectional=True, apply_idk=bool(item.get("apply_idk", False))
        )
        names, _ = options_of(item["question"])
        raw_dp = max(abs(a - b) for a, b in zip(raw_p, oref["raw_probs_t1"]))
        if "probabilities" in ans and isinstance(ans["probabilities"], dict):
            yfr_dp = max(abs(ans["probabilities"][k] - oref["answer"]["probabilities"][k]) for k in names)
        elif "score" in ans:
            yfr_dp = abs(float(ans["score"]) - float(oref["answer"]["score"]))
        else:
            yfr_dp = abs(float(ans.get("confidence", 0.0)) - float(oref["answer"].get("confidence", 0.0)))
        match = ans.get("choice") == oref["answer"].get("choice")
        rcos = [cosine_1d(aux[i], oracle_res[item["id"]][i]) for i in range(4)]
        recs.append({
            "id": item["id"],
            "match": match,
            "raw_dp": round(raw_dp, 5),
            "yfr_dp": round(yfr_dp, 5),
            "min_res_cos": round(min(rcos), 6),
        })
        print(
            f"  [dev | {item['id']:24s}] match={str(match):5s} raw_dp={raw_dp:.5f} "
            f"yfr_dp={yfr_dp:.5f} min_res_cos={min(rcos):.6f}",
            flush=True,
        )

    summary = {
        "config": args.config,
        "emb_fp16": args.emb_fp16,
        "size_est": est,
        "probe_sep": round(probe_sep, 5),
        "probe_drift_raw": round(probe_drift_raw, 5),
        "probe_drift_yfr": round(probe_drift_yfr, 5),
        "dev_matches": f"{sum(r['match'] for r in recs)}/{len(recs)}",
        "dev_mean_raw_dp": round(float(np.mean([r["raw_dp"] for r in recs])), 5),
        "dev_max_raw_dp": round(float(np.max([r["raw_dp"] for r in recs])), 5),
        "dev_mean_yfr_dp": round(float(np.mean([r["yfr_dp"] for r in recs])), 5),
        "dev_max_yfr_dp": round(float(np.max([r["yfr_dp"] for r in recs])), 5),
        "dev_min_res_cos": round(min(r["min_res_cos"] for r in recs), 6),
        "records": recs,
    }
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    if args.out:
        out_p = ROOT / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
