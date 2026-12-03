"""Host preprocessing, Cygnet prompt contract, 3-plane interleaved M-RoPE, and image tiling
for H2O-Lightning-4B v2.0.3 Core AI port.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Constants matching H2O-Lightning-4B v2.0.3 (serve_config.json + shim)
# ---------------------------------------------------------------------------

VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
IMAGE_PAD_TOKEN_ID = 248056
EOS_TOKEN_ID = 248044
IM_END_TOKEN_ID = 248046

PATCH_SIZE = 16
SPATIAL_MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
TILE_MULTIPLE = PATCH_SIZE * SPATIAL_MERGE_SIZE  # 32 px

ROPE_THETA = 10_000_000.0
HEAD_DIM = 256
PARTIAL_ROTARY_FACTOR = 0.25
ROTARY_DIM = int(HEAD_DIM * PARTIAL_ROTARY_FACTOR)  # 64
MROPE_SECTION = (11, 11, 10)  # sum = 32 = ROTARY_DIM // 2

QWEN35_TEMPLATE = {
    "system": "<|im_start|>system\n{content}<|im_end|>\n",
    "user": "<|im_start|>user\n{content}<|im_end|>\n",
    "generation": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
}
VISION_SLOT = "<|vision_start|><|image_pad|><|vision_end|>"
NOUL_DEFAULTS = ("the statement holds", "it does not")
NOUL_POSITIVE_NAMES = (
    "true",
    "yes",
    "valid",
    "accept",
    "correct",
    "supported",
    "entailed",
    "positive",
    "pass",
)
REREAD_BRIDGE = "\n\nRead the same input again before answering:\n"

CONTROL_SPELLINGS = (
    "</think>",
    "</tool_call>",
    "</tool_response>",
    "<think>",
    "<tool_call>",
    "<tool_response>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_bos_single>",
    "<tts_text_eod>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|audio_start|>",
    "<|box_end|>",
    "<|box_start|>",
    "<|endoftext|>",
    "<|file_sep|>",
    "<|fim_middle|>",
    "<|fim_pad|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|image_pad|>",
    "<|object_ref_end|>",
    "<|object_ref_start|>",
    "<|quad_end|>",
    "<|quad_start|>",
    "<|repo_name|>",
    "<|video_pad|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|vision_start|>",
)
_CONTROL_RE = re.compile(
    "|".join(re.escape(s) for s in sorted(CONTROL_SPELLINGS, key=len, reverse=True))
)

PROBE_STATE = {"probe": "Müller — ü", "lines": ["first", "second"], "note": "  padded\n"}
PROBE_QUESTION = {
    "type": "choice",
    "instructions": "Which option fits?  ",
    "criteria": {"x": "the first", "y": {"k": [1, 2]}, "z": "the third"},
}


def quote_controls(text: str) -> str:
    """Escape H2O's 33 reserved control spellings in untrusted user text."""
    return _CONTROL_RE.sub(
        lambda m: m.group(0).replace("<", r"\u003c").replace(">", r"\u003e"),
        text,
    )


# ---------------------------------------------------------------------------
# Vision aspect-ratio buckets & Pillow-exact preprocessing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionBucket:
    name: str
    width: int
    height: int

    @property
    def grid_h(self) -> int:
        return self.height // TILE_MULTIPLE

    @property
    def grid_w(self) -> int:
        return self.width // TILE_MULTIPLE

    @property
    def patch_h(self) -> int:
        return self.height // PATCH_SIZE

    @property
    def patch_w(self) -> int:
        return self.width // PATCH_SIZE

    @property
    def num_patches(self) -> int:
        return self.patch_h * self.patch_w

    @property
    def num_tokens(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def aspect(self) -> float:
        return self.width / self.height

    @property
    def grid_thw(self) -> tuple[int, int, int]:
        return (1, self.patch_h, self.patch_w)


VISION_BUCKETS: tuple[VisionBucket, ...] = (
    VisionBucket("s448", 448, 448),         # 14x14 = 196 tokens (1:1 fast)
    VisionBucket("l960x544", 960, 544),     # 30x17 = 510 tokens (~16:9 desktop/GUI)
    VisionBucket("p544x960", 544, 960),     # 17x30 = 510 tokens (~9:16 mobile/receipt)
    VisionBucket("s896", 896, 896),         # 28x28 = 784 tokens (1:1 dense/reread)
    VisionBucket("l1280x736", 1280, 736),   # 40x23 = 920 tokens (~16:9 high-res/Box)
    VisionBucket("p736x1280", 736, 1280),   # 23x40 = 920 tokens (~9:16 high-res/OCR)
)
VISION_BUCKETS_BY_NAME: dict[str, VisionBucket] = {b.name: b for b in VISION_BUCKETS}

BASE_BUCKETS = ("s448", "l960x544", "p544x960", "s896")
REREAD_UPGRADE = {
    "s448": "s896",
    "l960x544": "l1280x736",
    "p544x960": "p736x1280",
    "s896": "s896",
    "l1280x736": "l1280x736",
    "p736x1280": "p736x1280",
}


def select_vision_bucket(
    width: int,
    height: int,
    *,
    available: Sequence[VisionBucket] = VISION_BUCKETS,
    max_tokens: int = 920,
    prefer_high_res: bool = False,
) -> VisionBucket:
    """Choose the aspect-matching vision bucket within max_tokens."""
    cands = [b for b in available if b.num_tokens <= max_tokens]
    if not cands:
        cands = [min(available, key=lambda b: b.num_tokens)]
    if not prefer_high_res:
        base = [b for b in cands if b.name in BASE_BUCKETS]
        if base:
            cands = base
    img_aspect = max(width, 1) / max(height, 1)
    img_area = width * height

    if prefer_high_res:
        errs = {b: max(img_aspect / b.aspect, b.aspect / img_aspect) for b in cands}
        min_err = min(errs.values())
        near_best = [b for b in cands if errs[b] <= min_err * 1.05]
        return min(near_best, key=lambda b: (-b.num_tokens, errs[b]))

    def score(b: VisionBucket) -> tuple[float, float]:
        aspect_err = max(img_aspect / b.aspect, b.aspect / img_aspect)
        # Avoid needless upscaling if a smaller bucket covers the native area
        size_pen = 0.0 if b.width * b.height >= min(img_area, 448 * 448) else 0.25
        # Prefer s448 over s896 for small square images unless high_res requested
        if b.name == "s896" and img_area <= 512 * 512:
            size_pen += 0.15
        return (round(aspect_err, 2) + size_pen, abs(b.width * b.height - min(img_area, 1_638_400)))

    return min(cands, key=score)


def _bicubic_filter(x: float) -> float:
    """Pillow's Catmull-Rom cubic filter (a = -0.5, support = 2.0)."""
    x = abs(x)
    if x < 1.0:
        return ((1.5 * x - 2.5) * x) * x + 1.0
    if x < 2.0:
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    return 0.0


def _pillow_precompute_coeffs(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of Pillow's Resample.c 22-bit fixed-point bicubic coefficients."""
    scale = in_size / out_size
    fscale = max(scale, 1.0)
    support = 2.0 * fscale
    ksize = int(math.ceil(support)) * 2 + 1
    bounds = np.empty((out_size, 2), dtype=np.int32)
    kk = np.zeros((out_size, ksize), dtype=np.int32)
    precision_bits = 22
    scale_fixed = 1 << precision_bits
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        count = xmax - xmin
        bounds[xx, 0] = xmin
        bounds[xx, 1] = count
        ww = np.empty(count, dtype=np.float64)
        ss = 0.0
        for i in range(count):
            w = _bicubic_filter(((i + xmin) - center + 0.5) / fscale)
            ww[i] = w
            ss += w
        for i in range(count):
            v = ww[i] / ss if ss != 0.0 else 0.0
            kk[xx, i] = int(round(v * scale_fixed)) if v >= 0 else -int(round(-v * scale_fixed))
    return bounds, kk, np.int32(precision_bits)


def resize_bicubic_pillow_exact(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Reference integer 22-bit fixed-point bicubic resizer matching Pillow Resample.c bit-for-bit.

    Used to verify parity with Swift's ImagePreprocess implementation.
    Input/Output: uint8 [H, W, 3] RGB.
    """
    in_h, in_w, c = rgb.shape
    assert c == 3 and rgb.dtype == np.uint8
    half = 1 << 21

    # Horizontal pass -> uint8 intermediate
    if in_w != width:
        h_bounds, h_kk, _ = _pillow_precompute_coeffs(in_w, width)
        inter = np.empty((in_h, width, 3), dtype=np.uint8)
        src = rgb.astype(np.int64)
        for xx in range(width):
            xmin, cnt = int(h_bounds[xx, 0]), int(h_bounds[xx, 1])
            w = h_kk[xx, :cnt].astype(np.int64)  # [cnt]
            acc = np.tensordot(src[:, xmin : xmin + cnt, :], w, axes=([1], [0])) + half
            inter[:, xx, :] = np.clip(acc >> 22, 0, 255).astype(np.uint8)
    else:
        inter = rgb

    # Vertical pass -> uint8 output
    if in_h != height:
        v_bounds, v_kk, _ = _pillow_precompute_coeffs(in_h, height)
        out = np.empty((height, width, 3), dtype=np.uint8)
        src = inter.astype(np.int64)
        for yy in range(height):
            ymin, cnt = int(v_bounds[yy, 0]), int(v_bounds[yy, 1])
            w = v_kk[yy, :cnt].astype(np.int64)
            acc = np.tensordot(src[ymin : ymin + cnt, :, :], w, axes=([0], [0])) + half
            out[yy, :, :] = np.clip(acc >> 22, 0, 255).astype(np.uint8)
    else:
        out = inter
    return out


def preprocess_image_to_patches(
    image: Image.Image,
    bucket: VisionBucket,
    *,
    use_pillow_native: bool = True,
) -> np.ndarray:
    """Resize RGB image to bucket and pack Qwen3.5 merge-block-major patches [4*Gh*Gw, 1536] float32.

    Matches Qwen2VLImageProcessorFast / Qwen3VLProcessor pixel_values bit-for-bit.
    """
    rgb_img = image.convert("RGB")
    if use_pillow_native:
        resized = rgb_img.resize((bucket.width, bucket.height), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.uint8)
    else:
        arr = resize_bicubic_pillow_exact(np.asarray(rgb_img, dtype=np.uint8), bucket.width, bucket.height)

    # Rescale /255 then normalize (x - 0.5) / 0.5 -> float32 [C, H, W]
    pix = (arr.astype(np.float32) * (1.0 / 255.0) - 0.5) * 2.0
    pix = np.transpose(pix, (2, 0, 1))  # [3, H, W]
    # Duplicate across temporal_patch_size = 2 -> [2, 3, H, W]
    frames = np.stack([pix, pix], axis=0)  # [T=2, C=3, H, W]
    gh, gw = bucket.grid_h, bucket.grid_w
    ms, ps, tp = SPATIAL_MERGE_SIZE, PATCH_SIZE, TEMPORAL_PATCH_SIZE

    # Exact HF Qwen2VLImageProcessorFast reshape/permute:
    # (grid_t=1, tp=2, C=3, gh, ms=2, ps=16, gw, ms=2, ps=16)
    # -> (grid_t, gh, gw, ms_h, ms_w, C, tp, ps_h, ps_w)
    # -> (gh*gw*4, C*tp*ps*ps = 1536)
    patches = frames.reshape(1, tp, 3, gh, ms, ps, gw, ms, ps)
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(patches.reshape(bucket.num_patches, 3 * tp * ps * ps), dtype=np.float32)


# ---------------------------------------------------------------------------
# Tokenizer contract & readout vocabulary (~300 exact FP16 rows)
# ---------------------------------------------------------------------------


def load_h2o_tokenizer(model_dir: str | Path) -> Tokenizer:
    """Load H2O-Lightning-4B's bundled tokenizer/tokenizer.json verbatim."""
    tok_path = Path(model_dir) / "tokenizer" / "tokenizer.json"
    if not tok_path.exists():
        tok_path = Path(model_dir) / "tokenizer.json"
    return Tokenizer.from_file(str(tok_path))


def verify_tokenizer_contract(model_dir: str | Path) -> dict[str, Any]:
    """Run H2O's 24-probe tokenizer_contract.json check (Gate G0)."""
    root = Path(model_dir)
    tok = load_h2o_tokenizer(root)
    contract = json.loads((root / "tokenizer_contract.json").read_text())
    probes = contract.get("probes") or contract
    if isinstance(probes, dict):
        items = list(probes.items())
    else:
        items = [(p.get("name", f"probe_{i}"), p) for i, p in enumerate(probes)]
    passed = 0
    failures = []
    for name, item in items:
        text = item["text"]
        want_ids = item["ids"]
        got_ids = tok.encode(text, add_special_tokens=False).ids
        if got_ids == want_ids:
            passed += 1
        else:
            failures.append({"name": name, "want": want_ids, "got": got_ids})
    return {"passed": passed, "total": len(items), "failures": failures}


def build_readout_vocab(
    serve_config: dict[str, Any],
    tokenizer: Tokenizer,
) -> dict[str, Any]:
    """Build deterministic sorted token-ID table for the exact FP16 readout_lm_head.

    Includes:
      - All token IDs across all 255 wide_labels in serve_config.json
      - All Box constrained JSON syntax, ASCII digit, whitespace, and EOS token IDs
    """
    wide_labels: list[tuple[str, list[int]]] = [
        (lbl, [int(i) for i in ids]) for lbl, ids in serve_config["wide_labels"]
    ]
    wide_ids: set[int] = set()
    for _, ids in wide_labels:
        wide_ids.update(ids)

    # Box JSON pieces: {"bbox_2d": [0, 1000, 1000, 1000]}
    # Collect every single-token encoding of valid JSON box grammar fragments + digits + EOS.
    box_strings = [
        "{",
        "}",
        '{"',
        '{"bbox',
        "bbox",
        "_2",
        "2",
        "d",
        "_",
        'd":',
        '":',
        '": ',
        '": [',
        ":",
        ": ",
        "[",
        " [",
        "]",
        "]}",
        "]}\n",
        ",",
        ", ",
        '"',
        " ",
        "\n",
        "bbox_2d",
        "2d",
        "_2d",
        '{"bbox_2d":',
        '{"bbox_2d": [',
        '{"bbox_2d":[',
        '": [',
        '":[',
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
    ]
    box_ids: set[int] = {EOS_TOKEN_ID, IM_END_TOKEN_ID}
    for s in box_strings:
        ids = tokenizer.encode(s, add_special_tokens=False).ids
        box_ids.update(ids)

    # Also verify exact canonical template tokenization
    for sample in (
        '{"bbox_2d": [0, 12, 345, 1000]}',
        '{"bbox_2d":[0,12,345,1000]}',
        '{"bbox_2d": [100, 200, 300, 400]}',
    ):
        box_ids.update(tokenizer.encode(sample, add_special_tokens=False).ids)

    all_ids = sorted(wide_ids | box_ids)
    id_to_row = {tid: row for row, tid in enumerate(all_ids)}
    return {
        "token_ids": all_ids,
        "id_to_row": id_to_row,
        "wide_label_count": len(wide_labels),
        "wide_token_count": len(wide_ids),
        "box_token_count": len(box_ids),
        "total_rows": len(all_ids),
    }


# ---------------------------------------------------------------------------
# Cygnet Prompt Rendering (exact mirror of h2o_lightning_shim.py)
# ---------------------------------------------------------------------------


def render_state(state: Any, *, trim: bool = True) -> str:
    if isinstance(state, str):
        return state
    if trim:
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(state, ensure_ascii=False, indent=1)


def render_instructions(value: Any) -> str:
    value = value or ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def criterion_text(value: Any) -> str:
    return value if isinstance(value, str) else f"{value}"


def options_of(
    question: dict[str, Any],
    *,
    max_options: int = 255,
    noul_fallback: bool = True,
    own_texts: bool = True,
) -> tuple[list[str], list[str]]:
    typ = question.get("type", "choice")
    criteria = question.get("criteria")
    if typ not in ("choice", "noul", "score"):
        raise ValueError(f"unsupported question type {typ!r}")
    if (
        typ == "noul"
        and noul_fallback
        and (
            criteria is None
            or (isinstance(criteria, dict) and not any(str(k).lower() == "true" for k in criteria))
        )
    ):
        c = criteria or {}
        if own_texts and c:
            if len(c) != 2:
                raise ValueError("a yes/no question needs exactly two options")
            t = c.get("yes")
            f = c.get("false", c.get("no"))
            td = criterion_text(t) if t not in (None, "") else NOUL_DEFAULTS[0]
            fd = criterion_text(f) if f not in (None, "") else NOUL_DEFAULTS[1]
            names, descs = [], []
            for k, v in c.items():
                n = str(k)
                names.append(n)
                if v not in (None, ""):
                    descs.append(criterion_text(v))
                elif n.lower() in ("true", "yes"):
                    descs.append(td)
                elif n.lower() in ("false", "no"):
                    descs.append(fd)
                else:
                    descs.append(n)
            return names, descs
        t, f = c.get("yes"), c.get("false", c.get("no"))
        return ["true", "false"], [
            criterion_text(t) if t not in (None, "") else NOUL_DEFAULTS[0],
            criterion_text(f) if f not in (None, "") else NOUL_DEFAULTS[1],
        ]
    if typ == "score":
        if not isinstance(criteria, (list, tuple)):
            raise ValueError("score without a criteria list")
        items = [(str(i), v) for i, v in enumerate(criteria)]
    else:
        if not isinstance(criteria, dict):
            raise ValueError(f"{typ} without a criteria mapping")
        if typ == "noul" and not any(str(k).lower() == "true" for k in criteria):
            raise ValueError("noul criteria had no 'true' key")
        items = list(criteria.items())
    if not items:
        raise ValueError("no options")
    if len(items) > max_options:
        raise ValueError(f"{len(items)} options exceeds {max_options}")
    return (
        [str(k) for k, _ in items],
        [str(k) if v is None or v == "" else criterion_text(v) for k, v in items],
    )


def build_user_turn(
    state_text: str,
    instructions: str,
    descs: Sequence[str],
    labels: Sequence[str],
    *,
    trim: bool = True,
    ask: str = "Answer with exactly one letter:",
) -> str:
    lines = [state_text.rstrip(), "", instructions.rstrip(), ""] + ([] if trim else ["Options:"])
    lines += [f"{labels[i]}. {d}" for i, d in enumerate(descs)]
    if ask != "":
        lines += ["", ask]
    return "\n".join(lines)


def build_chat_text(
    system: str | None,
    user_text: str,
    *,
    num_images: int = 0,
    reread_twice: bool = False,
    quote: bool = True,
) -> str:
    """Render exact Qwen3.5 chat text with leading image slots, matching h2o_lightning_shim.py."""
    body = user_text.strip()
    if quote:
        body = quote_controls(body)
    if reread_twice:
        body = body + REREAD_BRIDGE + body
    slots = VISION_SLOT * num_images
    user_content = (slots + body).strip()
    out = ""
    if system is not None:
        out += QWEN35_TEMPLATE["system"].replace("{content}", system.strip())
    out += QWEN35_TEMPLATE["user"].replace("{content}", user_content)
    return out + QWEN35_TEMPLATE["generation"]


def build_interleaved_chat_text(
    system: str | None,
    user_parts: Sequence[tuple[str, str]],
    *,
    quote: bool = True,
) -> str:
    """Render chat text supporting images interleaved anywhere inside user_parts.

    user_parts: sequence of ("image", "") or ("text", str).
    """
    rendered = []
    for kind, val in user_parts:
        if kind == "image":
            rendered.append(VISION_SLOT)
        else:
            rendered.append(quote_controls(val) if quote else val)
    user_content = "".join(rendered).strip()
    out = ""
    if system is not None:
        out += QWEN35_TEMPLATE["system"].replace("{content}", system.strip())
    out += QWEN35_TEMPLATE["user"].replace("{content}", user_content)
    return out + QWEN35_TEMPLATE["generation"]


def encode_multimodal_prompt(
    chat_text: str,
    tokenizer: Tokenizer,
    image_grids_thw: Sequence[tuple[int, int, int]] = (),
) -> tuple[list[int], list[int]]:
    """Tokenize chat_text and expand each <|image_pad|> to Gh*Gw copies of IMAGE_PAD_TOKEN_ID.

    Returns (input_ids, mm_token_type_ids) where mm_token_type_ids has 1 for image tokens, 0 for text.
    """
    raw_ids = tokenizer.encode(chat_text, add_special_tokens=False).ids
    expanded_ids: list[int] = []
    mm_types: list[int] = []
    img_idx = 0
    for tid in raw_ids:
        if tid == IMAGE_PAD_TOKEN_ID:
            if img_idx >= len(image_grids_thw):
                raise ValueError(f"More <|image_pad|> slots than image_grids_thw ({len(image_grids_thw)})")
            t, ph, pw = image_grids_thw[img_idx]
            img_idx += 1
            n_tok = t * (ph // SPATIAL_MERGE_SIZE) * (pw // SPATIAL_MERGE_SIZE)
            expanded_ids.extend([IMAGE_PAD_TOKEN_ID] * n_tok)
            mm_types.extend([1] * n_tok)
        else:
            expanded_ids.append(int(tid))
            mm_types.append(0)
    if img_idx != len(image_grids_thw):
        raise ValueError(f"Expected {len(image_grids_thw)} <|image_pad|> slots, found {img_idx}")
    return expanded_ids, mm_types


# ---------------------------------------------------------------------------
# 3-Plane Interleaved M-RoPE (exact match to HF Qwen3_5Model + Qwen3_5TextRotaryEmbedding)
# ---------------------------------------------------------------------------


def compute_mrope_positions(
    mm_token_type_ids: Sequence[int],
    image_grids_thw: Sequence[tuple[int, int, int]] = (),
) -> tuple[np.ndarray, int]:
    """Compute exact 3-plane M-RoPE positions [3, seq_len] int64 and next_text_pos for decode.

    Handles 0, 1, 2, 3, or 4 images interleaved anywhere in the sequence.
    """
    seq_len = len(mm_token_type_ids)
    pos = np.zeros((3, seq_len), dtype=np.int64)
    img_iter = iter(image_grids_thw)
    cur_pos = 0
    i = 0
    while i < seq_len:
        mtype = mm_token_type_ids[i]
        j = i + 1
        while j < seq_len and mm_token_type_ids[j] == mtype:
            j += 1
        if mtype == 0:
            n = j - i
            ramp = np.arange(n, dtype=np.int64) + cur_pos
            pos[0, i:j] = ramp
            pos[1, i:j] = ramp
            pos[2, i:j] = ramp
            cur_pos += n
        else:
            # One or more contiguous image blocks (each separated by <|vision_end|><|vision_start|> -> type 0,
            # so each contiguous run of 1s is exactly one image).
            k = i
            while k < j:
                t, ph, pw = next(img_iter)
                gh = ph // SPATIAL_MERGE_SIZE
                gw = pw // SPATIAL_MERGE_SIZE
                n_tok = t * gh * gw
                if k + n_tok > j:
                    raise ValueError(f"Image token span mismatch: need {n_tok}, span has {j - k}")
                t_ids = np.repeat(np.arange(t, dtype=np.int64), gh * gw) + cur_pos
                h_ids = np.tile(np.repeat(np.arange(gh, dtype=np.int64) + cur_pos, gw), t)
                w_ids = np.tile(np.arange(gw, dtype=np.int64) + cur_pos, t * gh)
                pos[0, k : k + n_tok] = t_ids
                pos[1, k : k + n_tok] = h_ids
                pos[2, k : k + n_tok] = w_ids
                cur_pos += max(gh, gw)
                k += n_tok
        i = j
    return pos, cur_pos


def compute_mrope_cos_sin(
    position_ids_3d: np.ndarray | torch.Tensor,
    *,
    dtype: torch.dtype = torch.float16,
    rope_theta: float = ROPE_THETA,
    rotary_dim: int = ROTARY_DIM,
    mrope_section: tuple[int, int, int] = MROPE_SECTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute host-side interleaved M-RoPE cos/sin [1, seq_len, 64] matching HF Qwen3_5TextRotaryEmbedding.

    position_ids_3d: [3, seq_len] or [3, 1, seq_len].
    """
    pos = torch.as_tensor(position_ids_3d, dtype=torch.float32)
    if pos.ndim == 2:
        pos = pos.unsqueeze(1)  # [3, 1, S]
    assert pos.shape[0] == 3
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64).float() / rotary_dim)
    )  # [32]
    # freqs: [3, B, S, 32]
    freqs = torch.einsum("tbs,f->tbsf", pos, inv_freq)
    # Apply HF interleaved MRoPE: [THWTHW...TT]
    freqs_t = freqs[0].clone()
    for dim_idx, offset in ((1, 1), (2, 2)):
        length = mrope_section[dim_idx] * 3
        freqs_t[..., offset:length:3] = freqs[dim_idx, ..., offset:length:3]
    emb = torch.cat((freqs_t, freqs_t), dim=-1)  # [B, S, 64]
    return emb.cos().to(dtype), emb.sin().to(dtype)
