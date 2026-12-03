"""End-to-end Core AI Python runtime driver for H2O-Lightning-4B v2.0.3 (Dynamic Backbone).

Drives:
  - Vision Tower (`h2o_lightning_4b_vision_fp16w32.aimodel[c]`)
  - Unified Dynamic Backbone (`embed`, `decide`, `box_step` — zero padding, arbitrary S!)
  - Host multimodal scatter, 3-plane interleaved M-RoPE, Y_FR calibration,
    `noul_floor=0.801`, `idk.cutoff=0.80`, conditional text/image re-reads,
    and constrained JSON Box decode + Platt calibration + two-way `present`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("USE_OS_COREAI", "1")

import coreai.runtime as crt
import numpy as np
import torch
from PIL import Image

from h2o_coreai.box_grammar import (
    BOX_MAX_TOKENS,
    BOX_PRESENT_QUESTION,
    BoxJSONGrammarFSM,
    box_target_text,
    build_box_grounding_chat_text,
    parse_box_and_confidence,
)
from h2o_coreai.calhead import (
    YFRCalibrator,
    format_calibrated_answer,
    logits_to_option_logprobs,
    probabilities,
)
from h2o_coreai.host import (
    IMAGE_PAD_TOKEN_ID,
    VISION_BUCKETS_BY_NAME,
    VisionBucket,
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
    select_vision_bucket,
)


def _spec_opts(path: Path, preferred: str = "gpu") -> crt.SpecializationOptions:
    if path.suffix == ".aimodelc":
        return crt.SpecializationOptions.default()
    if preferred == "gpu":
        return crt.SpecializationOptions.from_preferred_compute_unit_kind(crt.ComputeUnitKind.gpu())
    if preferred == "cpu":
        return crt.SpecializationOptions.cpu_only()
    return crt.SpecializationOptions.default()


class H2OCoreAIRuntime:
    """Async Core AI runtime for H2O-Lightning-4B v2.0.3 (dynamic `embed` + `decide` + `box_step`)."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        backbone_asset: str | Path,
        vision_asset: str | Path | None = None,
        metadata_path: str | Path | None = None,
        preferred_compute: str = "gpu",
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.backbone_asset = Path(backbone_asset).resolve()
        self.vision_asset = Path(vision_asset).resolve() if vision_asset else None
        self.preferred_compute = preferred_compute

        self.serve_config = json.loads((self.model_dir / "serve_config.json").read_text())
        self.tokenizer = load_h2o_tokenizer(self.model_dir)
        self.calibrator = YFRCalibrator(self.model_dir)
        self.readout_vocab = build_readout_vocab(self.serve_config, self.tokenizer)
        self.wide_labels: list[tuple[str, list[int]]] = [
            (lbl, [int(i) for i in ids]) for lbl, ids in self.serve_config["wide_labels"]
        ]
        self.metadata = json.loads(Path(metadata_path).read_text()) if metadata_path else {}

        self.backbone: crt.AIModel | None = None
        self.vision: crt.AIModel | None = None
        self._fn_cache: dict[str, crt.InferenceFunction] = {}
        self._vis_fn_cache: dict[str, crt.InferenceFunction] = {}

        self.vision_buckets: list[VisionBucket] = []
        self.has_box: bool = False
        self.backbone_load_s: float = 0.0
        self.vision_load_s: float = 0.0

    async def load(self) -> None:
        t0 = time.time()
        self.backbone = await crt.AIModel.load(
            self.backbone_asset,
            specialization_options=_spec_opts(self.backbone_asset, self.preferred_compute),
        )
        self.backbone_load_s = time.time() - t0
        self.has_box = "box_step" in self.backbone.function_names

        if self.vision_asset is not None:
            t1 = time.time()
            self.vision = await crt.AIModel.load(
                self.vision_asset,
                specialization_options=_spec_opts(self.vision_asset, "gpu"),
            )
            self.vision_load_s = time.time() - t1
            for name in self.vision.function_names:
                if name.startswith("encode_"):
                    bname = name[len("encode_") :]
                    if bname in VISION_BUCKETS_BY_NAME:
                        self.vision_buckets.append(VISION_BUCKETS_BY_NAME[bname])

    def _get_fn(self, name: str) -> crt.InferenceFunction:
        assert self.backbone is not None, "Call await runtime.load() first"
        if name not in self._fn_cache:
            self._fn_cache[name] = self.backbone.load_function(name)
        return self._fn_cache[name]

    def _get_vis_fn(self, name: str) -> crt.InferenceFunction:
        assert self.vision is not None, "Vision asset not loaded"
        if name not in self._vis_fn_cache:
            self._vis_fn_cache[name] = self.vision.load_function(name)
        return self._vis_fn_cache[name]

    async def encode_image(self, image: Image.Image, bucket: VisionBucket) -> tuple[np.ndarray, float]:
        patches = preprocess_image_to_patches(image, bucket, use_pillow_native=True)
        fn = self._get_vis_fn(f"encode_{bucket.name}")
        t0 = time.time()
        out = await fn(inputs={"patches": crt.NDArray(np.ascontiguousarray(patches, dtype=np.float32))})
        ms = (time.time() - t0) * 1000.0
        embeds = out["image_embeds"].numpy()  # [Gh*Gw, 2560] fp16
        return np.array(embeds, dtype=np.float16, copy=True), ms

    async def embed_tokens(self, token_ids: Sequence[int]) -> np.ndarray:
        """Dynamic-length `embed(input_ids [1, S]) -> [1, S, 2560] fp16`."""
        arr = np.asarray(token_ids, dtype=np.int32).reshape(1, len(token_ids))
        fn = self._get_fn("embed")
        out = await fn(inputs={"input_ids": crt.NDArray(np.ascontiguousarray(arr))})
        return np.array(out["inputs_embeds"].numpy(), dtype=np.float16, copy=True)

    DECIDE_CACHE_BUCKETS: tuple[int, ...] = (256, 768, 1536, 3072, 4096)

    def _pick_cache_len(self, seq_len: int, *, use_cache_buckets: bool = True) -> int:
        if not use_cache_buckets:
            return seq_len
        for b in self.DECIDE_CACHE_BUCKETS:
            if seq_len <= b:
                return b
        return seq_len

    async def forward_decide(
        self,
        input_ids: Sequence[int],
        mm_token_type_ids: Sequence[int],
        *,
        image_embeds_list: Sequence[np.ndarray] = (),
        image_grids_thw: Sequence[tuple[int, int, int]] = (),
        bidirectional: bool = True,
        use_cache_buckets: bool = True,
    ) -> dict[str, Any]:
        seq_len = len(input_ids)
        t_len = self._pick_cache_len(seq_len, use_cache_buckets=use_cache_buckets)

        # 1. Embed padded length + scatter vision embeddings into <|image_pad|>
        padded_ids = list(input_ids) + [0] * (t_len - seq_len)
        x = await self.embed_tokens(padded_ids)  # [1, T, 2560] fp16
        if seq_len < t_len:
            x[:, seq_len:, :] = 0.0
        if image_embeds_list:
            cat_img = np.concatenate(image_embeds_list, axis=0).astype(np.float16, copy=False)
            pad_positions = [i for i, tid in enumerate(input_ids) if tid == IMAGE_PAD_TOKEN_ID]
            assert len(pad_positions) == cat_img.shape[0], (
                f"Image token mismatch: {len(pad_positions)} vs {cat_img.shape[0]}"
            )
            x[0, pad_positions, :] = cat_img

        # 2. Precompute 3-plane interleaved M-RoPE cos/sin on host -> [1, T, 64] fp16
        pos_3d, next_pos = compute_mrope_positions(mm_token_type_ids, image_grids_thw)
        cos_t, sin_t = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
        rope_cos = np.ones((1, t_len, 64), dtype=np.float16)
        rope_sin = np.zeros((1, t_len, 64), dtype=np.float16)
        rope_cos[:, :seq_len, :] = cos_t.numpy()
        rope_sin[:, :seq_len, :] = sin_t.numpy()

        # 3. 4D additive mask [1, 1, T, T]: trailing padded keys masked to -inf!
        neg_val = np.float16(-65504.0)
        attn_mask = np.full((1, 1, t_len, t_len), neg_val, dtype=np.float16)
        if bidirectional:
            attn_mask[0, 0, :seq_len, :seq_len] = 0.0
        else:
            tri = np.triu(np.full((seq_len, seq_len), neg_val, dtype=np.float16), k=1)
            attn_mask[0, 0, :seq_len, :seq_len] = tri
        if seq_len < t_len:
            idx = np.arange(seq_len, t_len)
            attn_mask[0, 0, idx, idx] = 0.0

        last_sel = np.zeros((1, 1, t_len), dtype=np.float16)
        last_sel[0, 0, seq_len - 1] = 1.0

        fn = self._get_fn("decide")
        t0 = time.time()
        out = await fn(
            inputs={
                "inputs_embeds": crt.NDArray(np.ascontiguousarray(x)),
                "rope_cos": crt.NDArray(np.ascontiguousarray(rope_cos)),
                "rope_sin": crt.NDArray(np.ascontiguousarray(rope_sin)),
                "attn_mask": crt.NDArray(np.ascontiguousarray(attn_mask)),
                "last_pos_selector": crt.NDArray(np.ascontiguousarray(last_sel)),
            }
        )
        ms = (time.time() - t0) * 1000.0
        logits = np.array(out["readout_logits"].numpy(), dtype=np.float32, copy=True)[0]  # [R]
        aux_res = np.array(out["aux_residuals"].numpy(), dtype=np.float16, copy=True)  # [4, 2560]
        return {
            "readout_logits": logits,
            "aux_residuals": aux_res,
            "seq_len": seq_len,
            "bucket_t": t_len,
            "backbone_ms": ms,
            "next_pos": next_pos,
        }

    async def decide(
        self,
        state: Any,
        question: dict[str, Any],
        *,
        images: Sequence[tuple[Image.Image, VisionBucket | None]] = (),
        bidirectional: bool = True,
        use_calibrator: bool = True,
        apply_idk: bool = False,
        apply_floor: bool = True,
        trim: bool = True,
        zero_image_embeds_red_arm: bool = False,
    ) -> dict[str, Any]:
        names, descs = options_of(question)
        labels = [lbl for lbl, _ in self.wide_labels]
        user = build_user_turn(
            render_state(state, trim=trim),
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

        img_embeds = []
        grids = []
        vision_ms = 0.0
        chosen_buckets = []
        for img, maybe_bucket in images:
            b = maybe_bucket or select_vision_bucket(*img.size, available=self.vision_buckets)
            emb, ms = await self.encode_image(img, b)
            if zero_image_embeds_red_arm:
                emb = np.zeros_like(emb)
            img_embeds.append(emb)
            grids.append(b.grid_thw)
            chosen_buckets.append(b.name)
            vision_ms += ms

        ids, mm_types = encode_multimodal_prompt(chat, self.tokenizer, grids)
        fwd = await self.forward_decide(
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
            "bucket_t": fwd["bucket_t"],
            "buckets": chosen_buckets,
            "aux_residuals": fwd["aux_residuals"],
            "readout_logits": fwd["readout_logits"],
            "vision_ms": round(vision_ms, 2),
            "backbone_ms": round(fwd["backbone_ms"], 2),
        }

    async def localize_box(
        self,
        instructions: str,
        image: Image.Image,
        bucket: VisionBucket | None = None,
    ) -> dict[str, Any]:
        """One-shot causal Box prefill + 1-token stateful decode via `box_step`
        + constrained JSON FSM + Platt scaling + two-way `present` readout."""
        assert self.has_box, "box_step entrypoint not exported in backbone"
        b = bucket or select_vision_bucket(*image.size, available=self.vision_buckets)
        img_embed, vis_ms = await self.encode_image(image, b)

        chat = build_box_grounding_chat_text(instructions, num_images=1)
        ids, mm_types = encode_multimodal_prompt(chat, self.tokenizer, [b.grid_thw])
        seq_len = len(ids)

        pos_3d, next_pos = compute_mrope_positions(mm_types, [b.grid_thw])
        cos_all, sin_all = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
        cos_np = np.ascontiguousarray(cos_all.numpy(), dtype=np.float16)
        sin_np = np.ascontiguousarray(sin_all.numpy(), dtype=np.float16)

        # Embed entire prompt in one dynamic call + scatter vision tokens
        prompt_x = await self.embed_tokens(ids)  # [1, seq_len, 2560] fp16
        pad_positions = [i for i, tid in enumerate(ids) if tid == IMAGE_PAD_TOKEN_ID]
        assert len(pad_positions) == img_embed.shape[0]
        prompt_x[0, pad_positions, :] = img_embed

        # Allocate fresh zeroed mutable states
        box_fn = self._get_fn("box_step")
        state = {
            name: crt.NDArray.from_descriptor(box_fn.desc.state_descriptor(name))
            for name in box_fn.desc.state_names
        }
        for arr in state.values():
            arr.numpy().fill(0)
        box_ctx = int(state["k_cache"].shape[3])
        neg_val = np.float16(-65504.0)

        t_box0 = time.time()
        fsm = BoxJSONGrammarFSM(self.readout_vocab["token_ids"], self.tokenizer)
        gen_text = ""
        steps = []

        # Prefill prompt using fixed chunk sizes (64, 16, 1) -> ONLY 3 cached Metal shapes ever!
        cur_off = 0
        last_out = None
        while cur_off < seq_len:
            rem = seq_len - cur_off
            chunk = 64 if rem >= 64 else (16 if rem >= 16 else 1)
            kv_mask = np.full((1, 1, chunk, box_ctx), neg_val, dtype=np.float16)
            for qi in range(chunk):
                kv_mask[0, 0, qi, : cur_off + qi + 1] = 0.0
            last_out = await box_fn(
                inputs={
                    "inputs_embeds": crt.NDArray(np.ascontiguousarray(prompt_x[:, cur_off : cur_off + chunk, :])),
                    "rope_cos": crt.NDArray(np.ascontiguousarray(cos_np[:, cur_off : cur_off + chunk, :])),
                    "rope_sin": crt.NDArray(np.ascontiguousarray(sin_np[:, cur_off : cur_off + chunk, :])),
                    "cache_offset": crt.NDArray(np.array([cur_off], dtype=np.int32)),
                    "kv_mask": crt.NDArray(np.ascontiguousarray(kv_mask)),
                },
                state=state,
            )
            cur_off += chunk

        text_pos = next_pos
        out = last_out
        assert out is not None

        for _ in range(BOX_MAX_TOKENS):
            logits_r = np.array(out["readout_logits"].numpy(), dtype=np.float32, copy=True)[0]
            step_rec, gen_text, done = fsm.step(gen_text, logits_r)
            if done or step_rec is None:
                break
            steps.append(step_rec)

            # Decode 1 token at cur_off (ALWAYS fixed shape S=1 -> zero MPSGraph re-compile!)
            tok_x = await self.embed_tokens([step_rec.token_id])  # [1, 1, 2560]
            p3 = np.array([[text_pos], [text_pos], [text_pos]], dtype=np.int64)
            c1, s1 = compute_mrope_cos_sin(p3, dtype=torch.float16)
            kv_mask = np.full((1, 1, 1, box_ctx), neg_val, dtype=np.float16)
            kv_mask[0, 0, 0, : cur_off + 1] = 0.0
            out = await box_fn(
                inputs={
                    "inputs_embeds": crt.NDArray(np.ascontiguousarray(tok_x)),
                    "rope_cos": crt.NDArray(np.ascontiguousarray(c1.numpy(), dtype=np.float16)),
                    "rope_sin": crt.NDArray(np.ascontiguousarray(s1.numpy(), dtype=np.float16)),
                    "cache_offset": crt.NDArray(np.array([cur_off], dtype=np.int32)),
                    "kv_mask": crt.NDArray(np.ascontiguousarray(kv_mask)),
                },
                state=state,
            )
            cur_off += 1
            text_pos += 1

        box_ms = (time.time() - t_box0) * 1000.0
        parsed = parse_box_and_confidence(steps)

        # Two-way `present` readout at T = 1.0 (reuse encoded image embeddings directly!)
        target = box_target_text(instructions)
        pres_q = {
            "type": "noul",
            "instructions": BOX_PRESENT_QUESTION.format(target=target),
            "criteria": {"true": "yes", "false": "no"},
        }
        names, descs = options_of(pres_q)
        labels = [lbl for lbl, _ in self.wide_labels]
        user = build_user_turn(
            render_state("", trim=True),
            render_instructions(pres_q["instructions"]),
            descs,
            labels,
            trim=True,
            ask=self.serve_config["prompt"]["ask"],
        )
        pchat = build_chat_text(self.serve_config["prompt"]["system_override"], user, num_images=1, quote=True)
        pids, pmm = encode_multimodal_prompt(pchat, self.tokenizer, [b.grid_thw])
        pfwd = await self.forward_decide(
            pids, pmm, image_embeds_list=[img_embed], image_grids_thw=[b.grid_thw], bidirectional=True
        )
        plps = logits_to_option_logprobs(
            pfwd["readout_logits"],
            [self.wide_labels[i][1] for i in range(len(names))],
            self.readout_vocab["id_to_row"],
        )
        parsed["present"] = round(float(probabilities(plps, 1.0)[0]), 6)
        parsed["vision_ms"] = round(vis_ms, 2)
        parsed["box_decode_ms"] = round(box_ms, 2)
        parsed["present_ms"] = round(pfwd["backbone_ms"], 2)
        parsed["bucket"] = b.name
        return parsed
