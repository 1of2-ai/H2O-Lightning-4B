"""Unit and round-trip tests for shared quantization recipes and streaming `BinaryPacker`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from h2o_coreai.quant_recipes import (
    RECIPES,
    classify_linear_layer,
    iter_quant_int8_row_chunks,
    quant_int8_g32,
    quant_int8_row,
    quant_uint4_g32,
    use_int8_for_proj,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shared_recipe_classification_parity() -> None:
    """`classify_linear_layer` and `use_int8_for_proj` must agree across every recipe and layer."""
    mapping = [
        ("linear_attn.in_proj_qkv", "gdn.qkvz"),
        ("linear_attn.in_proj_z", "gdn.qkvz"),
        ("linear_attn.out_proj", "gdn.out"),
        ("self_attn.q_proj", "attn.qgkv"),
        ("self_attn.o_proj", "attn.o"),
        ("mlp.gate_proj", "mlp.gate"),
        ("mlp.up_proj", "mlp.up"),
        ("mlp.down_proj", "mlp.down"),
    ]
    for recipe in RECIPES:
        assert classify_linear_layer("readout_lm_head", recipe) == "fp16"
        assert classify_linear_layer("model.layers.3.linear_attn.in_proj_a", recipe) == "fp16"
        assert classify_linear_layer("model.layers.3.linear_attn.in_proj_b", recipe) == "fp16"
        for idx in range(32):
            for suffix, proj in mapping:
                got = classify_linear_layer(f"model.language_model.layers.{idx}.{suffix}", recipe)
                expected = "int8_g32" if use_int8_for_proj(recipe, idx, proj) else "uint4_g32"
                assert got == expected, f"Mismatch for {recipe} L{idx} {suffix}: {got} != {expected}"


def test_chunked_int8_row_bit_identical() -> None:
    """Chunked streaming `iter_quant_int8_row_chunks` must be bit-identical to `quant_int8_row`."""
    g = torch.Generator().manual_seed(42)
    w = torch.randn((37, 128), generator=g, dtype=torch.bfloat16) * 0.5
    ref_q, ref_s, ref_shape = quant_int8_row(w, name="embed")
    assert ref_shape == [37, 128]

    q_parts = []
    s_parts = []
    for qb, sb in iter_quant_int8_row_chunks(w, name="embed", chunk_rows=10):
        q_parts.append(qb)
        s_parts.append(sb)
    assert b"".join(q_parts) == ref_q
    assert b"".join(s_parts) == ref_s


def test_streaming_binary_packer_roundtrip_and_overflow_fallback(tmp_path: Path) -> None:
    """Verify streaming BinaryPacker writes valid 16KB-aligned H2OMETL1 archives in both fast and overflow modes."""
    pack_mod = _load_script_module("scripts/pack_metal_weights.py", "pack_metal_weights_test")
    pkg_mod = _load_script_module("scripts/package_release.py", "package_release_test")

    g = torch.Generator().manual_seed(1234)
    emb = torch.randn((45, 64), generator=g, dtype=torch.float32) * 0.2
    w8 = torch.randn((16, 64), generator=g, dtype=torch.float32) * 0.3
    w4 = torch.randn((16, 64), generator=g, dtype=torch.float32) * 0.3
    norm = torch.randn((64,), generator=g, dtype=torch.float32)

    ref_emb_q, ref_emb_s, _ = quant_int8_row(emb, name="embed")
    ref_w8_q, ref_w8_s, _ = quant_int8_g32(w8, name="w8")
    ref_w4_q, ref_w4_s, _ = quant_uint4_g32(w4, name="w4")

    for mode, reserve, extra_pad in [
        ("fast_inplace", pack_mod.HEADER_RESERVE, ""),
        ("overflow_rewrite", pack_mod.PAGE_SIZE, "x" * (pack_mod.PAGE_SIZE + 1024)),
    ]:
        out_file = tmp_path / f"{mode}.h2ometal"
        with pack_mod.BinaryPacker(out_file, header_reserve=reserve) as packer:
            packer.add_int8_row("embed.weight", emb, chunk_rows=13)
            packer.add_int8_g32("L0.w8", w8)
            packer.add_uint4_g32("L0.w4", w4)
            packer.add_fp32("final_norm.weight", norm)
            meta = {"format": "H2OMETL1", "recipe": "affine_q4_q8_g32", "pad_note": extra_pad}
            total_bytes = packer.finalize(meta)

        assert out_file.exists()
        assert total_bytes == out_file.stat().st_size
        assert total_bytes % pack_mod.PAGE_SIZE == 0

        header = pkg_mod.read_h2ometal_header(out_file)
        assert header["data_offset"] % pack_mod.PAGE_SIZE == 0
        raw = out_file.read_bytes()

        e_emb = header["tensors"]["embed.weight"]
        assert e_emb["offset"] % pack_mod.TENSOR_ALIGN == 0
        assert e_emb["scales_offset"] % pack_mod.TENSOR_ALIGN == 0
        assert raw[e_emb["offset"] : e_emb["offset"] + e_emb["bytes"]] == ref_emb_q
        assert raw[e_emb["scales_offset"] : e_emb["scales_offset"] + e_emb["scales_bytes"]] == ref_emb_s

        e_w8 = header["tensors"]["L0.w8"]
        assert raw[e_w8["offset"] : e_w8["offset"] + e_w8["bytes"]] == ref_w8_q
        assert raw[e_w8["scales_offset"] : e_w8["scales_offset"] + e_w8["scales_bytes"]] == ref_w8_s

        e_w4 = header["tensors"]["L0.w4"]
        assert raw[e_w4["offset"] : e_w4["offset"] + e_w4["bytes"]] == ref_w4_q
        assert raw[e_w4["scales_offset"] : e_w4["scales_offset"] + e_w4["scales_bytes"]] == ref_w4_s

        # Verify no stale temp files remain
        assert [p.name for p in tmp_path.glob(f".{out_file.name}.*")] == []


def test_streaming_binary_packer_cleans_temp_on_error(tmp_path: Path) -> None:
    pack_mod = _load_script_module("scripts/pack_metal_weights.py", "pack_metal_weights_err_test")
    out_file = tmp_path / "fail.h2ometal"
    with pytest.raises(ValueError, match="NaN or Inf"):
        with pack_mod.BinaryPacker(out_file) as packer:
            bad = torch.tensor([1.0, float("nan")], dtype=torch.float32)
            packer.add_fp32("bad", bad)
    assert not out_file.exists()
    assert list(tmp_path.iterdir()) == []
