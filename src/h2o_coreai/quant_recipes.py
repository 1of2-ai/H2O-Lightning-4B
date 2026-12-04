"""Shared quantization recipes and affine/symmetric group-32 quantizers for H2O-Lightning-4B Metal.

Single source of truth imported by both `scripts/pack_metal_weights.py` (`.h2ometal` writer)
and `gates/quant_affine_eval.py` (Gate M0 evaluator) so recipe classification and rounding
cannot drift.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

GROUP_SIZE = 32
TILED_K_ALIGN = 64
FP16_MAX = 65504.0

RECIPES: tuple[str, ...] = (
    "affine_q4_q8_g32",
    "affine_q4_compact_g32",
    "affine_q4_ultracompact_g32",
    "affine_q4_all_g32",
)

DEFAULT_OUT_BY_RECIPE: dict[str, str] = {
    "affine_q4_q8_g32": "exports/metal/h2o_lightning_4b_q4q8.h2ometal",
    "affine_q4_all_g32": "exports/metal/h2o_lightning_4b_q4_compact.h2ometal",
    "affine_q4_compact_g32": "exports/metal/h2o_lightning_4b_q4_compact_tier.h2ometal",
    "affine_q4_ultracompact_g32": "exports/metal/h2o_lightning_4b_q4_ultracompact.h2ometal",
}

SENSITIVE_DOWN_LAYERS = frozenset({0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31})
BOUNDARY_MLP_LAYERS = frozenset({0, 1, 30, 31})
COMPACT_TAP_DOWN_LAYERS = frozenset({0, 10, 16, 21, 26, 31})


def use_int8_for_proj(recipe: str, layer_idx: int, proj: str) -> bool:
    """Return True for symmetric `int8_g32`, False for asymmetric `uint4_g32`."""
    if recipe == "affine_q4_q8_g32":
        if proj in ("gdn.qkvz", "gdn.out", "attn.qgkv", "attn.o"):
            return True
        if proj == "mlp.down":
            return layer_idx in SENSITIVE_DOWN_LAYERS
        return layer_idx in BOUNDARY_MLP_LAYERS

    if recipe == "affine_q4_compact_g32":
        if proj in ("attn.qgkv", "attn.o"):
            return True
        if proj == "gdn.out":
            return True
        if proj == "gdn.qkvz":
            return layer_idx == 0
        if proj == "mlp.down":
            return layer_idx in COMPACT_TAP_DOWN_LAYERS
        return layer_idx in (0, 31)

    if recipe == "affine_q4_ultracompact_g32":
        if proj in ("attn.qgkv", "attn.o"):
            return True
        return layer_idx in (0, 31)

    if recipe == "affine_q4_all_g32":
        return layer_idx in (0, 31)

    raise ValueError(f"Unknown recipe: {recipe}")


def classify_linear_layer(name: str, recipe: str = "affine_q4_q8_g32") -> str:
    """Return 'fp16', 'int8_g32', or 'uint4_g32' for a PyTorch module name under `recipe`."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe: {recipe}")
    if name.endswith("readout_lm_head") or name.endswith("in_proj_a") or name.endswith("in_proj_b"):
        return "fp16"

    parts = name.split(".")
    idx = int(parts[parts.index("layers") + 1]) if "layers" in parts else -1
    leaf = parts[-1]

    proj: str | None = None
    if ".linear_attn." in name:
        proj = "gdn.out" if leaf == "out_proj" else "gdn.qkvz"
    elif ".self_attn." in name:
        proj = "attn.o" if leaf == "o_proj" else "attn.qgkv"
    elif ".mlp." in name:
        if leaf == "down_proj":
            proj = "mlp.down"
        elif leaf == "gate_proj":
            proj = "mlp.gate"
        elif leaf == "up_proj":
            proj = "mlp.up"

    if proj is None:
        return "fp16"
    return "int8_g32" if use_int8_for_proj(recipe, idx, proj) else "uint4_g32"


def check_finite(name: str, wf: torch.Tensor) -> None:
    if not bool(torch.isfinite(wf).all()):
        raise ValueError(f"Tensor '{name}' contains NaN or Inf values")


def check_fp16_range(name: str, wf: torch.Tensor) -> None:
    check_finite(name, wf)
    if wf.numel() > 0:
        max_abs = float(wf.abs().amax().item())
        if max_abs > FP16_MAX:
            raise ValueError(f"Tensor '{name}' max |val|={max_abs:.2f} overflows FP16 range (+/-{FP16_MAX})")


def quant_int8_g32(w: torch.Tensor, name: str = "<tensor>") -> tuple[bytes, bytes, list[int]]:
    """Pack [N, K] into symmetric int8 [N, K] + FP16 scales [N, K/32]."""
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0 or (w.shape[1] % TILED_K_ALIGN) != 0:
        raise ValueError(
            f"quant_int8_g32('{name}'): expected 2D shape with K > 0 and K % {TILED_K_ALIGN} == 0, got {tuple(w.shape)}"
        )
    N, K = int(w.shape[0]), int(w.shape[1])
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    check_finite(name, wf)
    scale_f = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7)
    check_fp16_range(f"{name}.scales", scale_f)
    scale = scale_f.to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8).reshape(N, K).contiguous()
    s = scale.squeeze(-1).contiguous()
    return q.numpy().tobytes(), s.numpy().tobytes(), [N, K]


def quant_uint4_g32(w: torch.Tensor, name: str = "<tensor>") -> tuple[bytes, bytes, list[int]]:
    """Pack [N, K] into uint4 [N, K/2] (lo=even, hi=odd) + FP16 (scale, w_min) [N, K/32, 2]."""
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0 or (w.shape[1] % TILED_K_ALIGN) != 0:
        raise ValueError(
            f"quant_uint4_g32('{name}'): expected 2D shape with K > 0 and K % {TILED_K_ALIGN} == 0, got {tuple(w.shape)}"
        )
    N, K = int(w.shape[0]), int(w.shape[1])
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    check_finite(name, wf)
    w_min_f = wf.amin(dim=-1, keepdim=True)
    w_max_f = wf.amax(dim=-1, keepdim=True)
    check_fp16_range(f"{name}.w_min", w_min_f)
    check_fp16_range(f"{name}.w_max", w_max_f)
    w_min = w_min_f.to(torch.float16)
    w_max = w_max_f.to(torch.float16)
    scale_f = ((w_max.float() - w_min.float()) / 15.0).clamp(min=1e-7)
    check_fp16_range(f"{name}.scales", scale_f)
    scale = scale_f.to(torch.float16)
    q = torch.round((wf - w_min.float()) / scale.float()).clamp(0, 15).to(torch.uint8).reshape(N, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    sm = torch.cat([scale, w_min], dim=-1).contiguous()
    return packed.numpy().tobytes(), sm.numpy().tobytes(), [N, K]


def quant_int8_row(w: torch.Tensor, name: str = "<tensor>") -> tuple[bytes, bytes, list[int]]:
    """Pack [V, H] into per-row symmetric int8 + FP16 row scales [V]."""
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"quant_int8_row('{name}'): expected non-empty 2D shape, got {tuple(w.shape)}")
    V, H = int(w.shape[0]), int(w.shape[1])
    wf = w.float()
    check_finite(name, wf)
    scale_f = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    check_fp16_range(f"{name}.scales", scale_f)
    scale = scale_f.to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8).contiguous()
    s = scale.squeeze(-1).contiguous()
    return q.numpy().tobytes(), s.numpy().tobytes(), [V, H]


def iter_quant_int8_row_chunks(
    w: torch.Tensor,
    name: str = "<tensor>",
    chunk_rows: int = 16384,
) -> Iterator[tuple[bytes, bytes]]:
    """Stream-quantize [V, H] in `chunk_rows` slices (bit-identical to `quant_int8_row`, <1.5 GiB RSS)."""
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"iter_quant_int8_row_chunks('{name}'): expected non-empty 2D shape, got {tuple(w.shape)}")
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be > 0, got {chunk_rows}")
    V = int(w.shape[0])
    for start in range(0, V, chunk_rows):
        end = min(V, start + chunk_rows)
        qb, sb, _ = quant_int8_row(w[start:end], name=f"{name}[{start}:{end}]")
        yield qb, sb


def quantize_dequantize_int8_g32(w: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Exact mirror of `.h2ometal` symmetric per-group-32 int8 quantization."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8)
    dq = (q.to(torch.float16) * scale).reshape(orig_shape)
    return dq


def quantize_dequantize_uint4_g32(w: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Exact mirror of `.h2ometal` asymmetric per-group-32 uint4 quantization."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=-1, keepdim=True).to(torch.float16)
    w_max = wf.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((w_max.float() - w_min.float()) / 15.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round((wf - w_min.float()) / scale.float()).clamp(0, 15).to(torch.uint8)
    dq = (q.to(torch.float16) * scale + w_min).reshape(orig_shape)
    return dq
