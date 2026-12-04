"""Pack `h2oai/H2O-Lightning-4B` (v2.0.3) into a single 16 KB page-aligned zero-copy
`.h2ometal` memory-mapped binary for `H2OLightningMetal` (Swift 6.4 + Metal 4 / MPP).

Format (`H2OMETL1`):
  [0..8)    magic = b"H2OMETL1"
  [8..16)   uint64 LE header_json_len
  [16..24)  uint64 LE data_offset (multiple of 16,384)
  [24..32)  uint64 LE total_file_bytes (multiple of 16,384)
  [32..32+header_json_len) UTF-8 JSON manifest with exact tensor offsets/dtypes/shapes
  [data_offset..total_file_bytes) 256-byte-aligned raw binary tensor payloads

Streaming low-RAM writer:
  Streams every tensor directly to a temporary file after reserving `HEADER_RESERVE` (256 KiB)
  and quantizes `embed.weight` in 16,384-row chunks, keeping peak RSS < 1.5 GiB (vs ~9.8 GiB in-RAM)
  while producing bit-identical weights and scales.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_position_ids,
)

from h2o_coreai.host import (
    VISION_BUCKETS,
    build_readout_vocab,
    load_h2o_tokenizer,
    verify_tokenizer_contract,
)
from h2o_coreai.quant_recipes import (
    DEFAULT_OUT_BY_RECIPE,
    GROUP_SIZE,
    RECIPES,
    check_finite,
    check_fp16_range,
    iter_quant_int8_row_chunks,
    quant_int8_g32,
    quant_int8_row,
    quant_uint4_g32,
    use_int8_for_proj,
)

ROOT = Path(__file__).resolve().parents[1]
PAGE_SIZE = 16384
TENSOR_ALIGN = 256
HEADER_RESERVE = 256 * 1024  # 16 pages (actual 4B header JSON is ~45 KiB)
MAX_READOUT_PADDED = 288
EMBED_CHUNK_ROWS = 16384


def align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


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
    """Streaming `.h2ometal` archive writer that never holds the full 4 GiB payload in RAM."""

    def __init__(self, out_path: Path, header_reserve: int = HEADER_RESERVE) -> None:
        if header_reserve <= 0 or (header_reserve % PAGE_SIZE) != 0:
            raise ValueError(f"header_reserve must be a positive multiple of {PAGE_SIZE}, got {header_reserve}")
        self.out_path = out_path
        self.header_reserve = header_reserve
        self.entries: dict[str, dict[str, Any]] = {}
        self.cursor: int = 0
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
        self._fh = self.tmp_path.open("w+b")
        try:
            self._fh.write(b"\x00" * self.header_reserve)
        except BaseException:
            self.abort()
            raise

    def __enter__(self) -> BinaryPacker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.abort()

    def abort(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        self.tmp_path.unlink(missing_ok=True)

    def _pad_to_align(self) -> int:
        aligned = align_up(self.cursor, TENSOR_ALIGN)
        if aligned > self.cursor:
            self._fh.write(b"\x00" * (aligned - self.cursor))
            self.cursor = aligned
        return self.cursor

    def _alloc(self, data: bytes) -> tuple[int, int]:
        off = self._pad_to_align()
        self._fh.write(data)
        self.cursor += len(data)
        return off, len(data)

    def add_fp32(self, name: str, t: torch.Tensor) -> None:
        tf = t.to(torch.float32).contiguous()
        check_finite(name, tf)
        off, nbytes = self._alloc(tf.numpy().tobytes())
        self.entries[name] = {"dtype": "fp32", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_int32(self, name: str, t: torch.Tensor) -> None:
        arr = t.to(torch.int32).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "int32", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_fp16(self, name: str, t: torch.Tensor) -> None:
        check_fp16_range(name, t.float())
        arr = t.to(torch.float16).contiguous().numpy()
        off, nbytes = self._alloc(arr.tobytes())
        self.entries[name] = {"dtype": "fp16", "shape": list(t.shape), "offset": off, "bytes": nbytes}

    def add_int8_g32(self, name: str, t: torch.Tensor) -> None:
        qb, sb, shape = quant_int8_g32(t, name=name)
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
        qb, sb, shape = quant_uint4_g32(t, name=name)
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

    def add_int8_row(self, name: str, t: torch.Tensor, chunk_rows: int = EMBED_CHUNK_ROWS) -> None:
        """Stream-quantize [V, H] rows in chunks directly to disk (bit-identical to `quant_int8_row`)."""
        if t.ndim != 2 or t.shape[0] <= 0 or t.shape[1] <= 0:
            raise ValueError(f"add_int8_row('{name}'): expected non-empty 2D shape, got {tuple(t.shape)}")
        V, H = int(t.shape[0]), int(t.shape[1])
        q_off = self._pad_to_align()
        q_bytes = 0
        scale_chunks: list[bytes] = []
        for qb, sb in iter_quant_int8_row_chunks(t, name=name, chunk_rows=chunk_rows):
            self._fh.write(qb)
            q_bytes += len(qb)
            self.cursor += len(qb)
            scale_chunks.append(sb)
        scales_blob = b"".join(scale_chunks)
        s_off, s_bytes = self._alloc(scales_blob)
        self.entries[name] = {
            "dtype": "int8_row",
            "shape": [V, H],
            "offset": q_off,
            "bytes": q_bytes,
            "scales_offset": s_off,
            "scales_bytes": s_bytes,
        }

    def _build_header(self, meta: dict[str, Any], data_offset: int) -> bytes:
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
        return json.dumps(final_meta, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def finalize(self, meta: dict[str, Any]) -> int:
        try:
            header_bytes = self._build_header(meta, self.header_reserve)
            if 32 + len(header_bytes) <= self.header_reserve:
                # Fast in-place header write (zero extra disk copy!)
                data_offset = self.header_reserve
                total_bytes = align_up(data_offset + self.cursor, PAGE_SIZE)
                rem = total_bytes - (data_offset + self.cursor)
                if rem > 0:
                    self._fh.write(b"\x00" * rem)
                self._fh.seek(0)
                self._fh.write(b"H2OMETL1")
                self._fh.write(struct.pack("<QQQ", len(header_bytes), data_offset, total_bytes))
                self._fh.write(header_bytes)
                pad = data_offset - (32 + len(header_bytes))
                if pad > 0:
                    self._fh.write(b"\x00" * pad)
                self._fh.flush()
                os.fsync(self._fh.fileno())
                self._fh.close()
                os.replace(self.tmp_path, self.out_path)
                return total_bytes

            # Fallback: header exceeded reserved space -> solve exact page-aligned data_offset & stream copy
            data_offset = align_up(32 + len(header_bytes), PAGE_SIZE)
            for _ in range(16):
                header_bytes = self._build_header(meta, data_offset)
                needed = align_up(32 + len(header_bytes), PAGE_SIZE)
                if needed == data_offset:
                    break
                data_offset = needed
            else:
                raise ValueError("Header data_offset failed to converge")

            total_bytes = align_up(data_offset + self.cursor, PAGE_SIZE)
            self._fh.flush()
            self._fh.seek(self.header_reserve)
            alt_tmp = self.out_path.with_name(f".{self.out_path.name}.{os.getpid()}.rewrite.tmp")
            try:
                with alt_tmp.open("wb") as dst:
                    dst.write(b"H2OMETL1")
                    dst.write(struct.pack("<QQQ", len(header_bytes), data_offset, total_bytes))
                    dst.write(header_bytes)
                    dst.write(b"\x00" * (data_offset - (32 + len(header_bytes))))
                    remaining = self.cursor
                    while remaining > 0:
                        chunk = self._fh.read(min(4 * 1024 * 1024, remaining))
                        if not chunk:
                            raise IOError("Unexpected EOF while copying streamed payload")
                        dst.write(chunk)
                        remaining -= len(chunk)
                    rem = total_bytes - (data_offset + self.cursor)
                    if rem > 0:
                        dst.write(b"\x00" * rem)
                    dst.flush()
                    os.fsync(dst.fileno())
                self._fh.close()
                self.tmp_path.unlink(missing_ok=True)
                os.replace(alt_tmp, self.out_path)
            except BaseException:
                alt_tmp.unlink(missing_ok=True)
                raise
            return total_bytes
        except BaseException:
            self.abort()
            raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--recipe", choices=RECIPES, default="affine_q4_q8_g32")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    model_dir = Path(args.model_dir).resolve() if args.model_dir is not None else (ROOT / "models/h2o-lightning-4b-v2.0.3")
    out_path = Path(args.out).resolve() if args.out is not None else (ROOT / DEFAULT_OUT_BY_RECIPE[args.recipe])

    # Fail fast on upstream tokenizer drift before writing gigabytes to disk
    verify_tokenizer_contract(model_dir)

    cfg = AutoConfig.from_pretrained(str(model_dir))
    tc = cfg.text_config
    vc = cfg.vision_config

    # Read serve_config.json bytes once so hash and parsed config come from the exact same snapshot (no TOCTOU)
    serve_bytes = (model_dir / "serve_config.json").read_bytes()
    serve_sha256 = hashlib.sha256(serve_bytes).hexdigest()
    serve_cfg = json.loads(serve_bytes.decode("utf-8"))

    calhead_path = model_dir / "calhead_4b_yfr.json"
    calhead_cfg = json.loads(calhead_path.read_text(encoding="utf-8"))
    res_tap_layers = [int(x) for x in calhead_cfg["residual"]["layers"]]
    if not res_tap_layers or len(res_tap_layers) > 4:
        raise ValueError(f"Expected 1..4 residual tap layers in {calhead_path}, got {res_tap_layers}")

    tok = load_h2o_tokenizer(model_dir)
    rv = build_readout_vocab(serve_cfg, tok)

    reader = SafetensorsReader(model_dir)
    try:
        with BinaryPacker(out_path) as packer:
            # 1. Embeddings (streamed in 16,384-row chunks) + exact readout_lm_head (padded to multiple of 32 <= 288 rows)
            print("Packing embeddings & readout_lm_head (streaming)...", flush=True)
            emb_w = reader.get("model.language_model.embed_tokens.weight")
            packer.add_int8_row("embed.weight", emb_w, chunk_rows=EMBED_CHUNK_ROWS)

            if getattr(tc, "tie_word_embeddings", True):
                head_src = emb_w
            elif "model.language_model.lm_head.weight" in reader.weight_map:
                head_src = reader.get("model.language_model.lm_head.weight")
            elif "lm_head.weight" in reader.weight_map:
                head_src = reader.get("lm_head.weight")
            else:
                raise ValueError("tie_word_embeddings is False, but no lm_head.weight tensor was found")

            vocab_rows = int(head_src.shape[0])
            bad_ids = [tid for tid in rv["token_ids"] if not (0 <= int(tid) < vocab_rows)]
            if bad_ids:
                raise ValueError(f"Readout token IDs out of vocab range [0, {vocab_rows}): {bad_ids[:8]}")

            readout_ids = torch.tensor(rv["token_ids"], dtype=torch.long)
            readout_w = head_src[readout_ids].clone()
            del emb_w, head_src
            check_fp16_range("readout_lm_head.weight", readout_w.float())
            readout_w = readout_w.to(torch.float16)
            r_exact = int(readout_w.shape[0])
            r_pad = align_up(r_exact, 32)
            if r_exact <= 0 or r_pad > MAX_READOUT_PADDED:
                raise ValueError(f"Readout vocab size {r_exact} (padded {r_pad}) exceeds engine limit {MAX_READOUT_PADDED}")
            if r_pad > r_exact:
                pad = torch.zeros((r_pad - r_exact, readout_w.shape[1]), dtype=torch.float16)
                readout_w = torch.cat([readout_w, pad], dim=0)
            packer.add_fp16("readout_lm_head.weight", readout_w)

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
                    # conv1d.weight is [8192, 1, 4] -> transpose to [4, 8192] for coalesced channel reads
                    conv_w = reader.get(f"{p}.linear_attn.conv1d.weight").squeeze(1).transpose(0, 1).contiguous()
                    packer.add_fp32(f"L{i}.gdn.conv_w", conv_w)
                    neg_exp_a = -reader.get(f"{p}.linear_attn.A_log").float().exp()
                    packer.add_fp32(f"L{i}.gdn.neg_exp_a", neg_exp_a)
                    packer.add_fp32(f"L{i}.gdn.dt_bias", reader.get(f"{p}.linear_attn.dt_bias").float())
                    # RMSNormGated uses plain weight (no +1)
                    packer.add_fp32(f"L{i}.gdn.norm", reader.get(f"{p}.linear_attn.norm.weight").float())
                elif ltype == "full_attention":
                    q = reader.get(f"{p}.self_attn.q_proj.weight")  # [8192, 2560]
                    k = reader.get(f"{p}.self_attn.k_proj.weight")  # [1024, 2560]
                    v = reader.get(f"{p}.self_attn.v_proj.weight")  # [1024, 2560]
                    add_quant(f"L{i}.attn.qgkv", torch.cat([q, k, v], dim=0), i, "attn.qgkv")
                    add_quant(f"L{i}.attn.o", reader.get(f"{p}.self_attn.o_proj.weight"), i, "attn.o")
                    packer.add_fp32(f"L{i}.attn.q_norm", reader.get(f"{p}.self_attn.q_norm.weight").float() + 1.0)
                    packer.add_fp32(f"L{i}.attn.k_norm", reader.get(f"{p}.self_attn.k_norm.weight").float() + 1.0)
                else:
                    raise ValueError(f"Unsupported layer_type '{ltype}' at layer {i}")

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

            meta = {
                "format": "H2OMETL1",
                "source_version": "v2.0.3",
                "recipe": args.recipe,
                "group_size": GROUP_SIZE,
                "serve_config_sha256": serve_sha256,
                "readout_vocab_size": r_exact,
                "readout_padded_size": r_pad,
                "readout_token_ids": rv["token_ids"],
                "res_tap_layers": res_tap_layers,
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
            total_bytes = packer.finalize(meta)
            n_tensors = len(packer.entries)
    finally:
        reader.close()

    print(
        f"Packed {out_path} in {time.time() - t0:.2f}s -> "
        f"{total_bytes / (1024**3):.3f} GiB ({total_bytes:,} B, {n_tensors} tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
