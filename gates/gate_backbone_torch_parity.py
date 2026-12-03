"""Gate P1a: Eager PyTorch parity of H2OBackboneForCoreAI against H2OOracle.

Checks BEFORE any Core AI tracing or palettization:
  1. FP32 unquantized two-way & one-way readout probabilities match H2OOracle (< 1e-4)
  2. Padded bucket (real_len -> 128) matches unpadded exactly (padding isolation proof)
  3. Residual taps at layers [10, 16, 21, 26] match H2OOracle (cosine >= 0.999999)
  4. FP16 graph (Apple iOS compute dtype) + int8 vs fp16 embeddings drift measurement
  5. Stateful causal box_prefill_q64 + box_decode_q1 matches stateless causal forward exactly
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from gates.oracle_bf16 import H2OOracle
from h2o_coreai.backbone_ios import H2OBackboneForCoreAI, build_decide_inputs
from h2o_coreai.calhead import (
    YFRCalibrator,
    format_calibrated_answer,
    logits_to_option_logprobs,
    probabilities,
)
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
from coreai_models.primitives.ios.ssm_cache import SSMStateHandler

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "h2o-lightning-4b-v2.0.3"


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


@torch.no_grad()
def main() -> None:
    serve_cfg = json.loads((MODEL_DIR / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(MODEL_DIR)
    rv = build_readout_vocab(serve_cfg, tok)
    cal = YFRCalibrator(MODEL_DIR)
    wide_labels = [(lbl, [int(i) for i in ids]) for lbl, ids in serve_cfg["wide_labels"]]

    # Build exact H2O startup probe ids (matching serve_config.json prompt.trim = true)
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
    label_groups = [wide_labels[i][1] for i in range(len(names))]
    pos_3d, _ = compute_mrope_positions(mm_types)
    real_len = len(ids)
    bucket_len = 128
    print(f"Probe prompt length: {real_len} tokens (padded bucket: {bucket_len})")

    # 1. Reference FP32 Oracle (MPS)
    oracle_f32 = H2OOracle(MODEL_DIR, device="mps", dtype=torch.float32)
    ref_two = oracle_f32.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=True, trim=True)
    ref_one = oracle_f32.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=False, trim=True)
    print(f"[Oracle FP32] two-way T=1 : {[round(x, 6) for x in ref_two['raw_probs_t1']]}")
    print(f"[Oracle FP32] one-way T=1 : {[round(x, 6) for x in ref_one['raw_probs_t1']]}")
    print(f"[Oracle FP32] Y_FR probs  : {ref_two['answer']['probabilities']} (beta={ref_two['answer']['_beta']:.6f})")
    del oracle_f32
    torch.mps.empty_cache()

    # 2. H2OBackboneForCoreAI in FP32 (unquantized embeddings)
    t0 = time.time()
    m_f32 = H2OBackboneForCoreAI.from_local_checkpoint(
        MODEL_DIR, target_dtype=torch.float32, quantize_embeddings_int8=False
    ).to("mps")
    print(f"Loaded H2OBackboneForCoreAI FP32 in {time.time() - t0:.2f}s")

    ids_t = torch.tensor([ids], dtype=torch.int32, device="mps")
    embeds = m_f32.gather_embeddings(ids_t, m_f32.load_embeddings.embedding_table)  # (1, S, 1, 2560)
    cos_f32, sin_f32 = compute_mrope_cos_sin(pos_3d, dtype=torch.float32)
    cos_f32, sin_f32 = cos_f32.to("mps"), sin_f32.to("mps")

    for mode_name, bidir, ref in (("two-way", True, ref_two), ("one-way", False, ref_one)):
        # Padded to bucket_len=128!
        x_p, c_p, s_p, mask_p, flag_p, sel_p = build_decide_inputs(
            embeds, cos_f32, sin_f32, bucket_len, bidirectional=bidir
        )
        logits_p, aux_p = m_f32.extend.forward_decide(x_p, c_p, s_p, mask_p, flag_p, sel_p)
        logits_np = logits_p.float().cpu().numpy()[0]
        aux_np = aux_p.to(torch.float16).cpu().numpy()

        lps = logits_to_option_logprobs(logits_np, label_groups, rv["id_to_row"])
        probs_t1 = probabilities(lps, 1.0)
        dp = max(abs(a - b) for a, b in zip(probs_t1, ref["raw_probs_t1"]))
        cos_layers = [cosine(aux_np[i], ref["aux_residuals"][i]) for i in range(4)]

        ans = format_calibrated_answer(
            "choice", names, descs, lps, serve_cfg,
            input_tokens=real_len, residual_4x2560_fp16=aux_np, calibrator=cal
        )
        dp_yfr = max(
            abs(ans["probabilities"][n] - ref["answer"]["probabilities"][n]) for n in names
        )
        print(
            f"[Backbone FP32 padded {mode_name}] max|dp_raw|={dp:.2e}, max|dp_YFR|={dp_yfr:.2e}, "
            f"res_cos={[round(c, 7) for c in cos_layers]}"
        )
        assert dp < 1e-4, f"FP32 raw prob mismatch ({mode_name}): {dp}"
        assert dp_yfr < 1e-4, f"FP32 Y_FR prob mismatch ({mode_name}): {dp_yfr}"
        assert min(cos_layers) > 0.999999, f"Residual tap cosine too low: {cos_layers}"

    # 3. Verify stateful causal box_prefill (chunk 64) + box_decode (1 token) matches one-way stateless!
    ctx = 256
    dims = m_f32.extend._deltanet_dims(m_f32.config)
    kv_c = torch.zeros(dims["n_attn"], 1, m_f32.extend._kv_embed_size(m_f32.config), 1, ctx, dtype=torch.float32, device="mps")
    v_c = kv_c.clone()
    conv_s = SSMStateHandler.get_conv_state(dims["n_delta"], dims["conv_dim"], dims["ring_width"], dtype=torch.float32).to("mps")
    rec_s = SSMStateHandler.get_recurrent_state(dims["n_delta"], dims["num_v_heads"], dims["head_k_dim"], dims["head_v_dim"], dtype=torch.float32).to("mps")

    # Prefill first 64 tokens, then remaining (real_len - 64 - 1) tokens in a block, then last token in decode q=1
    def run_stateful_block(start: int, stop: int, decode: bool) -> torch.Tensor | None:
        q = stop - start
        sub_emb = embeds[:, start:stop, :, :]
        sub_cos = cos_f32[:, start:stop, :]
        sub_sin = sin_f32[:, start:stop, :]
        keys = torch.arange(ctx, device="mps").view(1, -1, 1, 1)
        queries = torch.arange(start, stop, device="mps").view(1, 1, 1, -1)
        cmask = torch.where(keys <= queries, torch.zeros((), dtype=torch.float32, device="mps"), torch.full((), -40000.0, dtype=torch.float32, device="mps"))
        in_step = torch.tensor([start], dtype=torch.int32, device="mps")
        c_step = torch.tensor([start % dims["ring_width"]], dtype=torch.int32, device="mps")
        c_sel = SSMStateHandler.build_seed_selector(dims["ring_width"], dims["kernel_window"], start, q, dtype=torch.float32).to("mps")
        flag = torch.ones(1, q, dtype=torch.float32, device="mps")
        if decode:
            return m_f32.extend.forward_box_decode(sub_emb, sub_cos, sub_sin, in_step, cmask, flag, c_step, c_sel, kv_c, v_c, conv_s, rec_s)
        m_f32.extend.forward_box_prefill(sub_emb, sub_cos, sub_sin, in_step, cmask, flag, c_step, c_sel, kv_c, v_c, conv_s, rec_s)
        return None

    run_stateful_block(0, 64, decode=False)
    if real_len - 1 > 64:
        run_stateful_block(64, real_len - 1, decode=False)
    box_logits = run_stateful_block(real_len - 1, real_len, decode=True)
    assert box_logits is not None
    box_lps = logits_to_option_logprobs(box_logits[0, 0].cpu().numpy(), label_groups, rv["id_to_row"])
    box_probs = probabilities(box_lps, 1.0)
    dp_box = max(abs(a - b) for a, b in zip(box_probs, ref_one["raw_probs_t1"]))
    print(f"[Backbone FP32 stateful Box causal] max|dp_vs_oneway|={dp_box:.2e}")
    assert dp_box < 1e-4, f"Stateful causal Box mismatch: {dp_box}"

    del m_f32
    torch.mps.empty_cache()

    # 4. Measure FP16 + int8 per-tensor embeddings vs FP16 + fp16 embeddings (Apple iOS dtype!)
    for q_emb in (False, True):
        m_f16 = H2OBackboneForCoreAI.from_local_checkpoint(
            MODEL_DIR, target_dtype=torch.float16, quantize_embeddings_int8=q_emb
        ).to("mps")
        embeds16 = m_f16.gather_embeddings(ids_t, m_f16.load_embeddings.embedding_table)
        cos16, sin16 = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
        cos16, sin16 = cos16.to("mps"), sin16.to("mps")
        x_p, c_p, s_p, mask_p, flag_p, sel_p = build_decide_inputs(embeds16, cos16, sin16, bucket_len, bidirectional=True)
        logits16, aux16 = m_f16.extend.forward_decide(x_p, c_p, s_p, mask_p, flag_p, sel_p)
        lps16 = logits_to_option_logprobs(logits16.float().cpu().numpy()[0], label_groups, rv["id_to_row"])
        p16 = probabilities(lps16, 1.0)
        aux16_np = aux16.to(torch.float16).cpu().numpy()
        ans16 = format_calibrated_answer(
            "choice", names, descs, lps16, serve_cfg,
            input_tokens=real_len, residual_4x2560_fp16=aux16_np, calibrator=cal
        )
        dp_raw = max(abs(a - b) for a, b in zip(p16, ref_two["raw_probs_t1"]))
        dp_yfr = max(abs(ans16["probabilities"][n] - ref_two["answer"]["probabilities"][n]) for n in names)
        cos_l = [cosine(aux16_np[i], ref_two["aux_residuals"][i]) for i in range(4)]
        tag = "FP16 + int8_emb" if q_emb else "FP16 + fp16_emb"
        print(f"[{tag}] max|dp_raw|={dp_raw:.5f}, max|dp_YFR|={dp_yfr:.5f}, res_cos={[round(c, 6) for c in cos_l]}")
        del m_f16
        torch.mps.empty_cache()

    print("ALL EAGER TORCH PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
