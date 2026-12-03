"""Pack `h2oai/H2O-Lightning-4B` (v2.0.3) into a single 16 KB page-aligned zero-copy
`.h2ometal` memory-mapped binary for `H2OLightningMetal` (Swift 6.4 + Metal 4 / MPP).

Format (`H2OMETL1`):
  [0..8)    magic = b"H2OMETL1"
  [8..16)   uint64 LE header_json_len
  [16..24)  uint64 LE data_offset (multiple of 16,384)
  [24..32)  uint64 LE total_file_bytes (multiple of 16,384)
  [32..32+header_json_len) UTF-8 JSON manifest with exact tensor offsets/dtypes/shapes
  [data_offset..total_file_bytes) 256-byte-aligned raw binary tensor payloads

Quantization (`affine_q4_q8_g32`, group_size=32):
  - `int8_g32`: symmetric int8 [-127, 127] + FP16 scale [N, K/32] -> w = half(q) * scale
  - `uint4_g32`: asymmetric uint4 [0, 15] packed 2/byte (lo | hi<<4) + FP16 half2(scale, w_min) [N, K/32, 2]
                 -> w = fma(half(q), scale, w_min)
  - `int8_row`: per-row symmetric int8 embeddings [248320, 2560] + FP16 scale [248320]
  - `fp16`: Vision linear weights, GDN `in_proj_ab`, padded `readout_lm_head` [288, 2560]
  - `fp32`: Norms (with `1.0 + w` pre-baked for RMSNormPlusOne!), ViT biases/norms/pos_embed, GDN conv/A/dt_bias
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_position_ids,
)

from h2o_coreai.host import VISION_BUCKETS, build_readout_vocab, load_h2o_tokenizer

ROOT = Path(__file__).resolve().parents[1]
PAGE_SIZE = 16384
TENSOR_ALIGN = 256
GROUP_SIZE = 32

SENSITIVE_DOWN_LAYERS = {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31}
BOUNDARY_MLP_LAYERS = {0, 1, 30, 31}
COMPACT_TAP_DOWN_LAYERS = {0, 10, 16, 21, 26, 31}


def use_int8_for_proj(recipe: str, layer_idx: int, proj: str) -> bool:
    """Return True for symmetric int8_g32, False for asymmetric uint4_g32."""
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


def align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quant_int8_g32(w: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    """Pack [N, K] into symmetric int8 [N, K] + FP16 scales [N, K/32]."""
    assert w.ndim == 2 and w.shape[1] % GROUP_SIZE == 0, f"bad shape {w.shape}"
    N, K = w.shape
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8).reshape(N, K).contiguous()
    s = scale.squeeze(-1).contiguous()  # [N, K/32] fp16
    return q.numpy().tobytes(), s.numpy().tobytes(), [N, K]


def quant_uint4_g32(w: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    """Pack [N, K] into uint4 [N, K/2] (lo=even, hi=odd) + FP16 (scale, w_min) [N, K/32, 2]."""
    assert w.ndim == 2 and w.shape[1] % GROUP_SIZE == 0, f"bad shape {w.shape}"
    N, K = w.shape
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    w_min = wf.amin(dim=-1, keepdim=True).to(torch.float16)
    w_max = wf.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((w_max.float() - w_min.float()) / 15.0).clamp(min=1e-7).to(torch.float16)
    q = torch.round((wf - w_min.float()) / scale.float()).clamp(0, 15).to(torch.uint8).reshape(N, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()  # [N, K/2] uint8
    sm = torch.cat([scale, w_min], dim=-1).contiguous()  # [N, K/32, 2] fp16 (half2!)
    return packed.numpy().tobytes(), sm.numpy().tobytes(), [N, K]


def quant_int8_row(w: torch.Tensor) -> tuple[bytes, bytes, list[int]]:
    """Pack [V, H] into per-row symmetric int8 + FP16 row scales [V]."""
    V, H = w.shape
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int8).contiguous()
    s = scale.squeeze(-1).contiguous()
    return q.numpy().tobytes(), s.numpy().tobytes(), [V, H]


class SafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.weight_map: dict[str, str] = idx
        self._handles: dict[str, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        if fn not in self._handles:
            self._handles[fn] = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
        return self._handles[fn].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


class BinaryPacker:
    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        self.blobs: list[tuple[int, bytes]] = []
        self.cursor: int = 0

    def _alloc(self, data: bytes) -> tuple[int, int]:
        self.cursor = align_up(self.cursor, TENSOR_ALIGN)
        off = self.cursor
        self.blobs.append((off, data))
        self.cursor += len(data)
        return off, len(data)

    def add_fp32(self, name: str, t: torch.Tensor) -> None:
        arr = t.to(torch.float32).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "fp32", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_int32(self, name: str, t: torch.Tensor) -> None:
        arr = t.to(torch.int32).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "int32", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_fp16(self, name: str, t: torch.Tensor) -> None:
        arr = t.to(torch.float16).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "fp16", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_int8_g32(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_int8_g32(t)
        q_off, q_bytes = self._alloc(qb)
        s_off, s_bytes = self._alloc(sb)
        self.entries[name] = {
            "dtype": "int8_g32",
            "shape": shape,
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def add_uint4_g32(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_uint4_g32(t)
        q_off, q_bytes = self._alloc(qb)
        s_off, s_bytes = self._alloc(sb)
        self.entries[name] = {
            "dtype": "uint4_g32",
            "shape": shape,
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def add_int8_row(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_int8_row(t)
        q_off, q_bytes = self._alloc(qb)
        s_off, s_bytes = self._alloc(sb)
        self.entries[name] = {
            "dtype": "int8_row",
            "shape": shape,
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def write(self, out_path: Path, meta: dict[str, Any]) -> int:
        # First compute header size with relative offsets, then finalize absolute offsets!
        # Since data_offset depends only on header length, solve in 2 passes cleanly.
        tmp_meta = dict(meta)
        tmp_meta["tensors"] = self.entries
        header_len_est = len(json.dumps(tmp_meta, separators=(",", ":")).encode("utf-8"))
        # Reserve generous room (rounded to 16 KB) so absolute offsets fit inside same data_offset
        data_offset = align_up(32 + header_len_est + 4096, PAGE_SIZE)

        abs_entries = {}
        for k, v in self.entries.items():
            nv = dict(v)
            nv["offset"] = v["offset"] + data_offset
            if "scales_offset" in v:
                nv["scales_offset"] = v["scales_offset"] + data_offset
            abs_entries[k] = nv

        final_meta = dict(meta)
        final_meta["data_offset"] = data_offset
        final_meta["tensors"] = abs_entries
        header_bytes = json.dumps(final_meta, separators=(",", ":")).encode("utf-8")
        assert 32 + len(header_bytes) <= data_offset, "Header overflowed reserved data_offset!"

        total_bytes = align_up(data_offset + self.cursor, PAGE_SIZE)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(b"H2OMETL1")
            f.write(struct.pack("<QQQ", len(header_bytes), data_offset, total_bytes))
            f.write(header_bytes)
            f.write(b"\x00" * (data_offset - (32 + len(header_bytes))))
            cur_rel = 0
            for rel_off, blob in self.blobs:
                if rel_off > cur_rel:
                    f.write(b"\x00" * (rel_off - cur_rel))
                    cur_rel = rel_off
                f.write(blob)
                cur_rel += len(blob)
            rem = total_bytes - (data_offset + cur_rel)
            if rem > 0:
                f.write(b"\x00" * rem)
        return total_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument(
        "--recipe",
        choices=("affine_q4_q8_g32", "affine_q4_compact_g32", "affine_q4_ultracompact_g32", "affine_q4_all_g32"),
        default="affine_q4_q8_g32",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = (
            "exports/metal/h2o_lightning_4b_q4q8.h2ometal"
            if args.recipe == "affine_q4_q8_g32"
            else "exports/metal/h2o_lightning_4b_q4_compact.h2ometal"
        )

    t0 = time.time()
    model_dir = ROOT / args.model_dir
    out_path = ROOT / args.out
    cfg = AutoConfig.from_pretrained(str(model_dir))
    tc = cfg.text_config
    vc = cfg.vision_config
    serve_cfg = json.loads((model_dir / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(model_dir)
    rv = build_readout_vocab(serve_cfg, tok)

    reader = SafetensorsReader(model_dir)
    packer = BinaryPacker()

    # 1. Embeddings + exact 283-row readout_lm_head (padded to multiple of 32 -> 288 rows)
    print("Packing embeddings & readout_lm_head...", flush=True)
    emb_w = reader.get("model.language_model.embed_tokens.weight")
    packer.add_int8_row("embed.weight", emb_w)
    readout_ids = torch.tensor(rv["token_ids"], dtype=torch.long)
    readout_w = emb_w[readout_ids].to(torch.float16)
    r_exact = readout_w.shape[0]
    r_pad = align_up(r_exact, 32)
    if r_pad > r_exact:
        pad = torch.zeros((r_pad - r_exact, readout_w.shape[1]), dtype=torch.float16)
        readout_w = torch.cat([readout_w, pad], dim=0)
    packer.add_fp16("readout_lm_head.weight", readout_w)
    del emb_w

    final_norm = reader.get("model.language_model.norm.weight").float() + 1.0
    packer.add_fp32("final_norm.weight", final_norm)

    # 2. Backbone layers (32 layers: 24 GDN + 8 Full-Attn)
    print(f"Packing 32 backbone layers ({args.recipe})...", flush=True)
    def add_quant(name: str, tensor: torch.Tensor, layer_idx: int, proj: str) -> None:
        if use_int8_for_proj(args.recipe, layer_idx, proj):
            packer.add_int8_g32(name, tensor)
        else:
            packer.add_uint4_g32(name, tensor)

    for i, ltype in enumerate(tc.layer_types):
        p = f"model.language_model.layers.{i}"
        packer.add_fp32(f"L{i}.input_norm", reader.get(f"{p}.input_layernorm.weight").float() + 1.0)
        packer.add_fp32(f"L{i}.post_attn_norm", reader.get(f"{p}.post_attention_layernorm.weight").float() + 1.0)

        if ltype == "linear_attention":
            qkv = reader.get(f"{p}.linear_attn.in_proj_qkv.weight")  # [8192, 2560]
            z = reader.get(f"{p}.linear_attn.in_proj_z.weight")      # [4096, 2560]
            add_quant(f"L{i}.gdn.qkvz", torch.cat([qkv, z], dim=0), i, "gdn.qkvz")
            a = reader.get(f"{p}.linear_attn.in_proj_a.weight")      # [32, 2560]
            b = reader.get(f"{p}.linear_attn.in_proj_b.weight")      # [32, 2560]
            packer.add_fp16(f"L{i}.gdn.ab", torch.cat([a, b], dim=0))
            add_quant(f"L{i}.gdn.out", reader.get(f"{p}.linear_attn.out_proj.weight"), i, "gdn.out")
            # conv1d.weight is [8192, 1, 4] -> transpose to [4, 8192] for coalesced channel reads!
            conv_w = reader.get(f"{p}.linear_attn.conv1d.weight").squeeze(1).transpose(0, 1).contiguous()
            packer.add_fp32(f"L{i}.gdn.conv_w", conv_w)
            neg_exp_a = -reader.get(f"{p}.linear_attn.A_log").float().exp()
            packer.add_fp32(f"L{i}.gdn.neg_exp_a", neg_exp_a)
            packer.add_fp32(f"L{i}.gdn.dt_bias", reader.get(f"{p}.linear_attn.dt_bias").float())
            # Note: RMSNormGated uses plain weight (NO +1!)
            packer.add_fp32(f"L{i}.gdn.norm", reader.get(f"{p}.linear_attn.norm.weight").float())
        else:
            q = reader.get(f"{p}.self_attn.q_proj.weight")  # [8192, 2560] (interleaved q,gate per head!)
            k = reader.get(f"{p}.self_attn.k_proj.weight")  # [1024, 2560]
            v = reader.get(f"{p}.self_attn.v_proj.weight")  # [1024, 2560]
            add_quant(f"L{i}.attn.qgkv", torch.cat([q, k, v], dim=0), i, "attn.qgkv")
            add_quant(f"L{i}.attn.o", reader.get(f"{p}.self_attn.o_proj.weight"), i, "attn.o")
            packer.add_fp32(f"L{i}.attn.q_norm", reader.get(f"{p}.self_attn.q_norm.weight").float() + 1.0)
            packer.add_fp32(f"L{i}.attn.k_norm", reader.get(f"{p}.self_attn.k_norm.weight").float() + 1.0)

        gate_w = reader.get(f"{p}.mlp.gate_proj.weight")  # [9216, 2560]
        up_w = reader.get(f"{p}.mlp.up_proj.weight")      # [9216, 2560]
        down_w = reader.get(f"{p}.mlp.down_proj.weight")  # [2560, 9216]
        add_quant(f"L{i}.mlp.gate", gate_w, i, "mlp.gate")
        add_quant(f"L{i}.mlp.up", up_w, i, "mlp.up")
        add_quant(f"L{i}.mlp.down", down_w, i, "mlp.down")

    # 3. Vision Tower (24 ViT blocks + patch_embed + pos_embed + 6 bucket tables + merger)
    print("Packing 24-block Vision Tower + 6 aspect bucket tables...", flush=True)
    vp = "model.visual"
    packer.add_fp16("V.patch_embed.w", reader.get(f"{vp}.patch_embed.proj.weight").reshape(vc.hidden_size, -1))
    packer.add_fp32("V.patch_embed.b", reader.get(f"{vp}.patch_embed.proj.bias"))
    pos_raw = reader.get(f"{vp}.pos_embed.weight").float()
    packer.add_fp32("V.pos_embed.raw", pos_raw)

    num_grid_per_side = int(vc.num_position_embeddings ** 0.5)
    head_dim_v = vc.hidden_size // vc.num_heads
    rotary = Qwen3_5VisionRotaryEmbedding(head_dim_v // 2)
    bucket_meta = []
    for b in VISION_BUCKETS:
        grid_thw = torch.tensor([b.grid_thw], dtype=torch.long)
        bi_idx, bi_w = get_vision_bilinear_indices_and_weights(
            grid_thw, num_grid_per_side=num_grid_per_side, spatial_merge_size=vc.spatial_merge_size
        )
        # Transpose from [4, N] -> [N, 4] for single coalesced 16-byte thread read!
        packer.add_int32(f"V.B_{b.name}.bi_idx", bi_idx.transpose(0, 1).contiguous())
        packer.add_fp32(f"V.B_{b.name}.bi_w", bi_w.transpose(0, 1).contiguous())
        pos_ids = get_vision_position_ids(grid_thw, vc.spatial_merge_size)
        rot = rotary(pos_ids).reshape(b.num_patches, -1)
        emb = torch.cat((rot, rot), dim=-1)
        packer.add_fp32(f"V.B_{b.name}.rot_cos", emb.cos().contiguous())
        packer.add_fp32(f"V.B_{b.name}.rot_sin", emb.sin().contiguous())
        bucket_meta.append({
            "name": b.name, "width": b.width, "height": b.height,
            "num_patches": b.num_patches, "num_tokens": b.num_tokens,
            "grid_h": b.grid_h, "grid_w": b.grid_w, "patch_h": b.patch_h, "patch_w": b.patch_w,
        })

    for j in range(vc.depth):
        bp = f"{vp}.blocks.{j}"
        packer.add_fp32(f"V.B{j}.norm1.w", reader.get(f"{bp}.norm1.weight"))
        packer.add_fp32(f"V.B{j}.norm1.b", reader.get(f"{bp}.norm1.bias"))
        packer.add_fp16(f"V.B{j}.qkv.w", reader.get(f"{bp}.attn.qkv.weight"))
        packer.add_fp32(f"V.B{j}.qkv.b", reader.get(f"{bp}.attn.qkv.bias"))
        packer.add_fp16(f"V.B{j}.proj.w", reader.get(f"{bp}.attn.proj.weight"))
        packer.add_fp32(f"V.B{j}.proj.b", reader.get(f"{bp}.attn.proj.bias"))
        packer.add_fp32(f"V.B{j}.norm2.w", reader.get(f"{bp}.norm2.weight"))
        packer.add_fp32(f"V.B{j}.norm2.b", reader.get(f"{bp}.norm2.bias"))
        packer.add_fp16(f"V.B{j}.fc1.w", reader.get(f"{bp}.mlp.linear_fc1.weight"))
        packer.add_fp32(f"V.B{j}.fc1.b", reader.get(f"{bp}.mlp.linear_fc1.bias"))
        packer.add_fp16(f"V.B{j}.fc2.w", reader.get(f"{bp}.mlp.linear_fc2.weight"))
        packer.add_fp32(f"V.B{j}.fc2.b", reader.get(f"{bp}.mlp.linear_fc2.bias"))

    packer.add_fp32("V.merger.norm.w", reader.get(f"{vp}.merger.norm.weight"))
    packer.add_fp32("V.merger.norm.b", reader.get(f"{vp}.merger.norm.bias"))
    packer.add_fp16("V.merger.fc1.w", reader.get(f"{vp}.merger.linear_fc1.weight"))
    packer.add_fp32("V.merger.fc1.b", reader.get(f"{vp}.merger.linear_fc1.bias"))
    packer.add_fp16("V.merger.fc2.w", reader.get(f"{vp}.merger.linear_fc2.weight"))
    packer.add_fp32("V.merger.fc2.b", reader.get(f"{vp}.merger.linear_fc2.bias"))
    reader.close()

    meta = {
        "format": "H2OMETL1",
        "source_version": "v2.0.3",
        "recipe": args.recipe,
        "group_size": GROUP_SIZE,
        "serve_config_sha256": sha256_file(model_dir / "serve_config.json"),
        "readout_vocab_size": r_exact,
        "readout_padded_size": r_pad,
        "readout_token_ids": rv["token_ids"],
        "res_tap_layers": [10, 16, 21, 26],
        "text_config": {
            "hidden_size": tc.hidden_size,
            "intermediate_size": tc.intermediate_size,
            "num_hidden_layers": tc.num_hidden_layers,
            "num_attention_heads": tc.num_attention_heads,
            "num_key_value_heads": tc.num_key_value_heads,
            "head_dim": tc.head_dim,
            "rotary_dim": int(tc.head_dim * tc.rope_parameters.get("partial_rotary_factor", 0.25)),
            "rms_norm_eps": tc.rms_norm_eps,
            "vocab_size": tc.vocab_size,
            "linear_conv_kernel_dim": tc.linear_conv_kernel_dim,
            "linear_key_head_dim": tc.linear_key_head_dim,
            "linear_value_head_dim": tc.linear_value_head_dim,
            "linear_num_key_heads": tc.linear_num_key_heads,
            "linear_num_value_heads": tc.linear_num_value_heads,
            "layer_types": list(tc.layer_types),
        },
        "vision_config": {
            "depth": vc.depth,
            "hidden_size": vc.hidden_size,
            "intermediate_size": vc.intermediate_size,
            "num_heads": vc.num_heads,
            "head_dim": head_dim_v,
            "out_hidden_size": vc.out_hidden_size,
            "patch_size": vc.patch_size,
            "spatial_merge_size": vc.spatial_merge_size,
            "temporal_patch_size": vc.temporal_patch_size,
            "in_channels": vc.in_channels,
        },
        "vision_buckets": bucket_meta,
    }
    total_bytes = packer.write(out_path, meta)
    print(
        f"Packed {out_path} in {time.time() - t0:.2f}s -> "
        f"{total_bytes / (1024**3):.3f} GiB ({total_bytes:,} B, {len(packer.entries)} tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
