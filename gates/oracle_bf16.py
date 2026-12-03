"""Reference BF16/FP32 PyTorch Oracle for H2O-Lightning-4B v2.0.3.

Runs Hugging Face Qwen3_5ForConditionalGeneration with:
  - Explicit two-way (bidirectional) vs one-way (causal) attention on the 8 full-attention layers
  - Exact residual-stream capture entering layers [10, 16, 21, 26] at the last prompt token
    (matching h2oai/vllm commit a36449a's `layer_idx + 1` aux hidden state hook)
  - Exact vision encoder output in FP32 (for Gate G1 vision tower parity)
  - Exact constrained Box causal generation + Platt confidence + two-way `present` readout
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import Qwen3_5ForConditionalGeneration

from h2o_coreai.box_grammar import (
    BOX_MAX_TOKENS,
    BOX_PRESENT_QUESTION,
    BoxJSONGrammarFSM,
    box_target_text,
    build_box_grounding_chat_text,
    parse_box_and_confidence,
)
from h2o_coreai.calhead import (
    RES_LAYERS,
    YFRCalibrator,
    format_calibrated_answer,
    logits_to_option_logprobs,
    probabilities,
)
from h2o_coreai.host import (
    IMAGE_PAD_TOKEN_ID,
    PROBE_QUESTION,
    PROBE_STATE,
    VisionBucket,
    build_chat_text,
    build_interleaved_chat_text,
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


class H2OOracle:
    """Authoritative PyTorch oracle for H2O-Lightning-4B v2.0.3."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        vision_fp32: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.serve_config = json.loads((self.model_dir / "serve_config.json").read_text())
        self.tokenizer = load_h2o_tokenizer(self.model_dir)
        self.calibrator = YFRCalibrator(self.model_dir)
        self.readout_vocab = build_readout_vocab(self.serve_config, self.tokenizer)
        self.wide_labels: list[tuple[str, list[int]]] = [
            (lbl, [int(i) for i in ids]) for lbl, ids in self.serve_config["wide_labels"]
        ]

        t0 = time.time()
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(self.model_dir),
            dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).eval()
        self.model.to(self.device)
        if vision_fp32:
            # Keep vision tower in fp32 for exact reference embeddings (Gate G1)
            self.model.model.visual.to(torch.float32)
        self.vision_fp32 = vision_fp32
        self.load_seconds = time.time() - t0

        # Pre-extract exact FP32 readout lm_head rows (matching H2O vLLM output head in float32)
        emb_w = self.model.model.language_model.embed_tokens.weight.detach()
        readout_idx = torch.tensor(self.readout_vocab["token_ids"], dtype=torch.long, device=self.device)
        self.readout_head_fp32 = emb_w.index_select(0, readout_idx).to(torch.float32)  # [R, 2560]

    @torch.no_grad()
    def encode_image(self, image: Image.Image, bucket: VisionBucket) -> np.ndarray:
        """Encode one image through HF Qwen3_5VisionModel -> float32 [Gh*Gw, 2560]."""
        patches = preprocess_image_to_patches(image, bucket, use_pillow_native=True)
        vdtype = torch.float32 if self.vision_fp32 else self.dtype
        pv = torch.from_numpy(patches).to(device=self.device, dtype=vdtype)
        grid = torch.tensor([bucket.grid_thw], dtype=torch.long, device=self.device)
        vis_out = self.model.model.visual(pv, grid_thw=grid)
        # transformers 5.12 returns BaseModelOutputWithPooling or tensor depending on config
        embeds = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out
        if isinstance(embeds, tuple):
            embeds = embeds[0]
        return embeds.detach().to(torch.float32).cpu().numpy()

    @torch.no_grad()
    def forward_prompt(
        self,
        input_ids: Sequence[int],
        mm_token_type_ids: Sequence[int],
        *,
        image_embeds_list: Sequence[np.ndarray] = (),
        image_grids_thw: Sequence[tuple[int, int, int]] = (),
        bidirectional: bool = True,
    ) -> dict[str, Any]:
        """Run full prompt forward pass; return readout logits [R] fp32, aux residuals [4, 2560] fp16,
        last hidden [2560] fp32, and M-RoPE positions [3, S]."""
        lm = self.model.model.language_model
        seq_len = len(input_ids)
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        inputs_embeds = lm.embed_tokens(ids_t)  # [1, S, 2560]

        if image_embeds_list:
            cat_img = np.concatenate(image_embeds_list, axis=0)
            img_t = torch.from_numpy(cat_img).to(device=self.device, dtype=inputs_embeds.dtype)
            img_mask = ids_t[0] == IMAGE_PAD_TOKEN_ID
            assert int(img_mask.sum().item()) == img_t.shape[0], (
                f"Image token count mismatch: {int(img_mask.sum().item())} vs {img_t.shape[0]}"
            )
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[0, img_mask] = img_t

        pos_3d, next_pos = compute_mrope_positions(mm_token_type_ids, image_grids_thw)
        cos, sin = compute_mrope_cos_sin(pos_3d, dtype=inputs_embeds.dtype)
        cos, sin = cos.to(self.device), sin.to(self.device)

        # Explicit 4D additive mask: all zeros for bidirectional, upper-tri -inf for causal
        if bidirectional:
            attn_mask = torch.zeros((1, 1, seq_len, seq_len), dtype=inputs_embeds.dtype, device=self.device)
        else:
            neg_inf = torch.finfo(inputs_embeds.dtype).min
            tri = torch.triu(
                torch.full((seq_len, seq_len), neg_inf, dtype=inputs_embeds.dtype, device=self.device),
                diagonal=1,
            )
            attn_mask = tri.view(1, 1, seq_len, seq_len)

        aux_list: list[np.ndarray] = []
        h = inputs_embeds
        for idx, layer in enumerate(lm.layers):
            if idx in RES_LAYERS:
                # Residual stream ENTERING layer `idx` (= post-block output of layer `idx - 1`)
                aux_list.append(h[0, -1, :].detach().to(torch.float16).cpu().numpy())
            ltype = lm.config.layer_types[idx]
            if ltype == "linear_attention":
                h = layer(h, position_embeddings=(cos, sin), attention_mask=None)
            else:
                # Explicitly set is_causal=False so SDPA uses our 4D attn_mask verbatim
                old_causal = layer.self_attn.is_causal
                layer.self_attn.is_causal = False
                try:
                    h = layer(h, position_embeddings=(cos, sin), attention_mask=attn_mask)
                finally:
                    layer.self_attn.is_causal = old_causal

        h_norm = lm.norm(h)
        last_h = h_norm[0, -1, :].detach().to(torch.float32)  # [2560]
        readout_logits = (self.readout_head_fp32 @ last_h).cpu().numpy()  # [R]
        aux_residuals = np.stack(aux_list, axis=0)  # [4, 2560] fp16

        return {
            "readout_logits": readout_logits,
            "aux_residuals": aux_residuals,
            "last_hidden": last_h.cpu().numpy(),
            "position_ids_3d": pos_3d,
            "next_pos": next_pos,
            "seq_len": seq_len,
        }

    @torch.no_grad()
    def decide(
        self,
        state: Any,
        question: dict[str, Any],
        *,
        images: Sequence[tuple[Image.Image, VisionBucket]] = (),
        bidirectional: bool = True,
        use_calibrator: bool = True,
        apply_idk: bool = False,
        apply_floor: bool = True,
        trim: bool = True,
    ) -> dict[str, Any]:
        names, descs = options_of(question)
        labels = [lbl for lbl, _ in self.wide_labels]
        state_text = render_state(state, trim=trim)
        user = build_user_turn(
            state_text,
            render_instructions(question.get("instructions")),
            descs,
            labels,
            trim=trim,
            ask=self.serve_config["prompt"]["ask"],
        )
        chat = build_chat_text(
            self.serve_config["prompt"]["system_override"],
            user,
            num_images=len(images),
            quote=True,
        )
        grids = [b.grid_thw for _, b in images]
        img_embeds = [self.encode_image(img, b) for img, b in images]
        ids, mm_types = encode_multimodal_prompt(chat, self.tokenizer, grids)

        fwd = self.forward_prompt(
            ids,
            mm_types,
            image_embeds_list=img_embeds,
            image_grids_thw=grids,
            bidirectional=bidirectional,
        )
        label_groups = [self.wide_labels[i][1] for i in range(len(names))]
        lps = logits_to_option_logprobs(
            fwd["readout_logits"],
            label_groups,
            self.readout_vocab["id_to_row"],
        )
        raw_probs_t1 = probabilities(lps, 1.0)
        answer = format_calibrated_answer(
            question.get("type", "choice"),
            names,
            descs,
            lps,
            self.serve_config,
            is_image=bool(images),
            input_tokens=fwd["seq_len"],
            residual_4x2560_fp16=fwd["aux_residuals"] if use_calibrator else None,
            calibrator=self.calibrator if use_calibrator else None,
            threshold=question.get("threshold"),
            apply_idk=apply_idk,
            apply_floor=apply_floor,
        )
        return {
            "answer": answer,
            "raw_probs_t1": raw_probs_t1,
            "logprobs": lps,
            "seq_len": fwd["seq_len"],
            "aux_residuals": fwd["aux_residuals"],
            "readout_logits": fwd["readout_logits"],
        }

    @torch.no_grad()
    def localize_box(
        self,
        instructions: str,
        image: Image.Image,
        bucket: VisionBucket,
    ) -> dict[str, Any]:
        """Causal constrained JSON Box decode + two-way `present` yes/no readout."""
        chat = build_box_grounding_chat_text(instructions, num_images=1)
        img_embed = self.encode_image(image, bucket)
        ids, mm_types = encode_multimodal_prompt(chat, self.tokenizer, [bucket.grid_thw])

        fsm = BoxJSONGrammarFSM(self.readout_vocab["token_ids"], self.tokenizer)
        gen_text = ""
        steps = []
        cur_ids = list(ids)
        cur_mm = list(mm_types)

        # Simple exact causal recompute loop for oracle (<= 32 short steps, guaranteed exact with GDN)
        for _ in range(BOX_MAX_TOKENS):
            fwd = self.forward_prompt(
                cur_ids,
                cur_mm,
                image_embeds_list=[img_embed],
                image_grids_thw=[bucket.grid_thw],
                bidirectional=False,
            )
            step_rec, gen_text, done = fsm.step(gen_text, fwd["readout_logits"])
            if done or step_rec is None:
                break
            steps.append(step_rec)
            cur_ids.append(step_rec.token_id)
            cur_mm.append(0)

        parsed = parse_box_and_confidence(steps)
        # Two-way presence check at T = 1.0 (no calhead, no noul_floor)
        target = box_target_text(instructions)
        pres_q = {
            "type": "noul",
            "instructions": BOX_PRESENT_QUESTION.format(target=target),
            "criteria": {"true": "yes", "false": "no"},
        }
        pres_res = self.decide(
            "",
            pres_q,
            images=[(image, bucket)],
            bidirectional=True,
            use_calibrator=False,
            apply_floor=False,
        )
        parsed["present"] = round(float(pres_res["raw_probs_t1"][0]), 6)
        return parsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = ap.parse_args()

    dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    oracle = H2OOracle(args.model_dir, device=args.device, dtype=dt)
    print(f"Loaded H2OOracle ({args.dtype} on {args.device}) in {oracle.load_seconds:.2f}s")

    # H2O's official two-way startup probe!
    r_two = oracle.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=True, trim=False)
    r_one = oracle.decide(PROBE_STATE, PROBE_QUESTION, bidirectional=False, trim=False)
    sep = max(abs(a - b) for a, b in zip(r_two["raw_probs_t1"], r_one["raw_probs_t1"]))
    print(f"Two-way probe T=1 probs : {[round(x, 6) for x in r_two['raw_probs_t1']]}")
    print(f"One-way probe T=1 probs : {[round(x, 6) for x in r_one['raw_probs_t1']]}")
    print(f"Two-way vs One-way sep  : {sep:.6f}")
    print(f"Two-way Y_FR answer     : {r_two['answer']}")
    print(f"Aux residual shape/norm : {r_two['aux_residuals'].shape}, {[round(float(np.linalg.norm(r_two['aux_residuals'][i].astype(np.float32))), 2) for i in range(4)]}")


if __name__ == "__main__":
    main()
