"""Verify eager FP16 parity of `H2ODynamicBackbone` (decide two-way/one-way + stateful box_step)
against the recorded BF16 PyTorch Oracle (`work/fixtures/oracle_bf16.json`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from h2o_coreai.backbone_dynamic import H2ODynamicBackbone
from h2o_coreai.calhead import YFRCalibrator, format_calibrated_answer, logits_to_option_logprobs, probabilities
from h2o_coreai.host import (
    PROBE_QUESTION,
    PROBE_STATE,
    build_chat_text,
    build_readout_vocab,
    build_user_turn,
    compute_mrope_cos_sin,
    compute_mrope_positions,
    encode_multimodal_prompt,
    load_h2o_tokenizer,
    options_of,
    render_instructions,
    render_state,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "h2o-lightning-4b-v2.0.3"


@torch.no_grad()
def main() -> None:
    oracle = json.loads((ROOT / "work/fixtures/oracle_bf16.json").read_text())
    pref = oracle["probes"]["trim_True"]

    serve_cfg = json.loads((MODEL_DIR / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(MODEL_DIR)
    rv = build_readout_vocab(serve_cfg, tok)
    cal = YFRCalibrator(MODEL_DIR)
    wide_labels = [(lbl, [int(i) for i in ids]) for lbl, ids in serve_cfg["wide_labels"]]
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
    ids, mm_types = encode_multimodal_prompt(chat, tok)
    pos_3d, _ = compute_mrope_positions(mm_types)
    cos16, sin16 = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
    label_groups = [wide_labels[i][1] for i in range(len(names))]
    S = len(ids)

    dev = torch.device("mps")
    model = H2ODynamicBackbone.from_local_checkpoint(
        MODEL_DIR, target_dtype=torch.float16, quantize_embeddings_int8=True
    ).to(dev)

    ids_t = torch.tensor([ids], dtype=torch.int32, device=dev)
    emb = model.embedder(ids_t)  # [1, S, 2560] fp16
    cos_d = cos16.to(dev)
    sin_d = sin16.to(dev)

    # 1. Two-way decide
    mask_2way = torch.zeros((1, 1, S, S), dtype=torch.float16, device=dev)
    logits_2, aux_2 = model.core.forward_decide(emb, cos_d, sin_d, mask_2way)
    lps_2 = logits_to_option_logprobs(logits_2.float().cpu().numpy()[0], label_groups, rv["id_to_row"])
    p_2 = probabilities(lps_2, 1.0)
    ans_2 = format_calibrated_answer(
        "choice", names, descs, lps_2, serve_cfg,
        input_tokens=S, residual_4x2560_fp16=aux_2.cpu().numpy(), calibrator=cal
    )
    dp_2 = max(abs(a - b) for a, b in zip(p_2, pref["two_way_raw_probs_t1"]))
    dp_2_yfr = max(abs(ans_2["probabilities"][k] - pref["two_way_answer"]["probabilities"][k]) for k in ("x", "y", "z"))
    print(f"[Dynamic FP16 two-way] T=1={[round(x, 6) for x in p_2]} vs BF16={[round(x, 6) for x in pref['two_way_raw_probs_t1']]} max|Δp|={dp_2:.6f} yfr_Δp={dp_2_yfr:.6f}")

    # 2. One-way decide
    neg_inf = torch.finfo(torch.float16).min
    mask_1way = torch.triu(torch.full((S, S), neg_inf, dtype=torch.float16, device=dev), diagonal=1).view(1, 1, S, S)
    logits_1, aux_1 = model.core.forward_decide(emb, cos_d, sin_d, mask_1way)
    lps_1 = logits_to_option_logprobs(logits_1.float().cpu().numpy()[0], label_groups, rv["id_to_row"])
    p_1 = probabilities(lps_1, 1.0)
    dp_1 = max(abs(a - b) for a, b in zip(p_1, pref["one_way_raw_probs_t1"]))
    print(f"[Dynamic FP16 one-way] T=1={[round(x, 6) for x in p_1]} vs BF16={[round(x, 6) for x in pref['one_way_raw_probs_t1']]} max|Δp|={dp_1:.6f}")

    # 3. Stateful box_step: prefill S-1 tokens + decode 1 token -> must match one-way decide!
    shapes = model.cache_shapes(box_ctx=256)
    kc = torch.zeros(shapes["k_cache"], dtype=torch.float16, device=dev)
    vc = torch.zeros(shapes["v_cache"], dtype=torch.float16, device=dev)
    cs = torch.zeros(shapes["conv_states"], dtype=torch.float16, device=dev)
    rs = torch.zeros(shapes["rec_states"], dtype=torch.float16, device=dev)

    # Prefill first S-1 tokens
    _ = model.core.forward_box_step(
        emb[:, : S - 1, :], cos_d[:, : S - 1, :], sin_d[:, : S - 1, :],
        torch.arange(S - 1, dtype=torch.int32, device=dev).unsqueeze(0),
        kc, vc, cs, rs,
    )
    # Decode last token (position S-1, total len S)
    logits_box = model.core.forward_box_step(
        emb[:, S - 1 : S, :], cos_d[:, S - 1 : S, :], sin_d[:, S - 1 : S, :],
        torch.arange(S, dtype=torch.int32, device=dev).unsqueeze(0),
        kc, vc, cs, rs,
    )
    lps_b = logits_to_option_logprobs(logits_box.float().cpu().numpy()[0], label_groups, rv["id_to_row"])
    p_b = probabilities(lps_b, 1.0)
    dp_box = max(abs(a - b) for a, b in zip(p_b, p_1))
    print(f"[Dynamic FP16 box_step S-1 + 1] T=1={[round(x, 6) for x in p_b]} vs one-way max|Δp|={dp_box:.6f}")

    assert dp_2 < 0.01 and dp_1 < 0.01 and dp_box < 0.002, "Dynamic eager parity FAILED!"
    print("ALL DYNAMIC BACKBONE EAGER PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
