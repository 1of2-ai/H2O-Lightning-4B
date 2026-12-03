"""Unified Dynamic-Shape Core AI Backbone for H2O-Lightning-4B v2.0.3 (iOS 27.2+ & macOS 27.2+).

Architecture (verified zero-duplication on iOS h16p/h19p GPU and macOS h16c GPU):
  - `nn.Linear` projections (supports native `UInt4` + `UInt6` + `UInt8` k-means LUTs in MPSGraph)
  - Apple's native fused `GatedDeltaUpdate()` composite op (FP32 internal delta-rule recurrence!)
  - Apple's native `RMSNormPlusOne` & `RMSNormGated` composite ops (FP32 variance, zero FP16 overflow!)
  - Host-computed 3-plane interleaved M-RoPE (`rope_cos`, `rope_sin [1, S, 64]`) applied cleanly to
    partial rotary slice `[..., :64]` (zero RoPECache crash, zero partial-RoPE lowering bugs)
  - 3 weight-shared dynamic-shape entrypoints in ONE `.aimodel` / `.aimodelc`:
      1. `embed(input_ids [1, S]) -> inputs_embeds [1, S, 2560]` (per-row symmetric int8 or FP16)
      2. `decide(inputs_embeds [1, S, 2560], rope_cos [1, S, 64], rope_sin [1, S, 64], attn_mask [1, 1, S, S])`
         -> `(readout_logits [1, R] fp32, aux_residuals [4, 2560] fp16)`
         (handles arbitrary `S`, true two-way bidirectional OR one-way causal!)
      3. `box_step(inputs_embeds [1, S, 2560], rope_cos [1, S, 64], rope_sin [1, S, 64], cache_pos [1, T])`
         + mutable states `(k_cache, v_cache, conv_states, rec_states)`
         -> `readout_logits [1, R] fp32`
         (handles BOTH full Box prefill `S = prompt_len` AND 1-token constrained JSON decode `S = 1`!)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch.composite_ops import GatedDeltaUpdate
from safetensors.torch import load_file as load_safetensors
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig

from coreai_models.primitives._ops import mutable_slice_update
from coreai_models.primitives.macos.cache import DeltaNetCache
from coreai_models.primitives.macos.rms_norm import RMSNormGated, RMSNormPlusOne
from h2o_coreai.calhead import RES_LAYERS
from h2o_coreai.host import build_readout_vocab, load_h2o_tokenizer


def _apply_partial_mrope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 64,
) -> torch.Tensor:
    """Apply host-precomputed 3-plane M-RoPE to the leading `rotary_dim` channels of `x`.

    Args:
        x:   [B, H, S, head_dim]
        cos: [B, S, rotary_dim]
        sin: [B, S, rotary_dim]
    """
    half = rotary_dim // 2
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    c = cos.unsqueeze(1).to(x.dtype)  # [B, 1, S, rotary_dim]
    s = sin.unsqueeze(1).to(x.dtype)
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    y_rot = x_rot * c + rot * s
    return torch.cat((y_rot, x_pass), dim=-1)


class DynamicEmbedder(nn.Module):
    """Per-row symmetric int8 (or FP16) dynamic-length token embedding table."""

    def __init__(self, vocab_size: int, hidden_size: int, *, int8: bool = True) -> None:
        super().__init__()
        self.int8 = int8
        if int8:
            self.register_buffer("weight_q", torch.zeros(vocab_size, hidden_size, dtype=torch.int8))
            self.register_buffer("weight_scale", torch.ones(vocab_size, 1, dtype=torch.float16))
        else:
            self.register_buffer("weight_fp16", torch.zeros(vocab_size, hidden_size, dtype=torch.float16))

    @torch.no_grad()
    def load_from_fp32(self, weight: torch.Tensor) -> None:
        w = weight.to(torch.float32)
        if self.int8:
            scale = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
            q = torch.round(w / scale.to(torch.float32)).clamp(-127, 127).to(torch.int8)
            self.weight_q.copy_(q)
            self.weight_scale.copy_(scale)
        else:
            self.weight_fp16.copy_(w.to(torch.float16))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.int8:
            return F.embedding(input_ids, self.weight_q).to(torch.float16) * F.embedding(
                input_ids, self.weight_scale
            )
        return F.embedding(input_ids, self.weight_fp16)


class DynamicMLP(nn.Module):
    """Unfused SwiGLU MLP so `q4_km_mix6` can target `mlp.down_proj` at 6-bit independently."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DynamicAttention(nn.Module):
    """Full Gated Attention with unfused q/k/v/o projections (matching Q4_K_M v_proj 6-bit map)
    and support for BOTH stateless masked two-way/one-way (`decide`) and stateful causal (`box_step`)."""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int, cache_layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cache_layer_idx = cache_layer_idx

        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", dim // self.n_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        partial = config.rope_parameters.get("partial_rotary_factor", 0.25)
        self.rotary_dim = int(self.head_dim * partial)
        has_bias = bool(getattr(config, "attention_bias", False))

        # Keep q_proj (query+gate interleaved per HF), k_proj, v_proj, o_proj distinct so
        # `self_attn.v_proj` can be promoted to 6-bit exactly matching H2O Q4_K_M!
        self.q_proj = nn.Linear(dim, 2 * self.n_heads * self.head_dim, bias=has_bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=has_bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=has_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=has_bias)

        self.q_norm = RMSNormPlusOne(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNormPlusOne(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        cache_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape

        # HF Qwen3.5 packs [query, gate] as (n_heads, 2 * head_dim) -> split on last dim!
        qg = self.q_proj(x).reshape(B, S, self.n_heads, 2 * self.head_dim)
        q, gate = torch.chunk(qg, 2, dim=-1)  # each [B, S, n_heads, head_dim]
        k = self.k_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, n_heads, S, head_dim]
        k = self.k_norm(k).transpose(1, 2)  # [B, n_kv_heads, S, head_dim]
        v = v.transpose(1, 2)  # [B, n_kv_heads, S, head_dim]
        gate = gate.transpose(1, 2)  # [B, n_heads, S, head_dim]

        q = _apply_partial_mrope(q, rope_cos, rope_sin, self.rotary_dim)
        k = _apply_partial_mrope(k, rope_cos, rope_sin, self.rotary_dim)

        if k_cache is not None and v_cache is not None:
            assert cache_offset is not None
            dev = x.device
            li = torch.tensor((self.cache_layer_idx,), dtype=torch.int32, device=dev)
            li_end = torch.tensor((self.cache_layer_idx + 1,), dtype=torch.int32, device=dev)
            z0 = torch.tensor((0,), dtype=torch.int32, device=dev)
            b_idx = torch.cat([li, z0, z0, cache_offset, z0])
            e_idx = torch.cat([
                li_end,
                torch.tensor((1,), dtype=torch.int32, device=dev),
                torch.tensor((self.n_kv_heads,), dtype=torch.int32, device=dev),
                cache_offset + S,
                torch.tensor((self.head_dim,), dtype=torch.int32, device=dev),
            ])
            mutable_slice_update(k_cache, k.unsqueeze(0), b_idx, e_idx)
            mutable_slice_update(v_cache, v.unsqueeze(0), b_idx, e_idx)
            k_full = k_cache[self.cache_layer_idx]  # [1, n_kv_heads, box_ctx, head_dim]
            v_full = v_cache[self.cache_layer_idx]
        else:
            k_full, v_full = k, v

        if self.n_rep > 1:
            k_rep = k_full.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_full.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k_full, v_full

        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False)
        gated = attn_out * torch.sigmoid(gate)
        return self.o_proj(gated.transpose(1, 2).reshape(B, S, self.n_heads * self.head_dim))


class DynamicGatedDeltaNet(nn.Module):
    """Gated DeltaNet using native fused `GatedDeltaUpdate()` (FP32 recurrence!) and unfused
    projections so `in_proj_a`/`in_proj_b` stay FP16 and `in_proj_qkv` matches Q4_K_M 6-bit map."""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int, cache_layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cache_layer_idx = cache_layer_idx

        hidden = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.head_ratio = self.num_v_heads // self.num_k_heads

        # Keep qkv, z, b, a distinct so `in_proj_a`/`in_proj_b` remain FP16 (~8 MB total)
        # and `in_proj_qkv` can be targeted at 6-bit / 8-bit independently!
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden, self.num_v_heads, bias=False)
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)

        # Bare Parameter (kernel, conv_dim) so quantizer never tries to block-quantize depthwise conv1d
        self.conv_weight = nn.Parameter(torch.zeros(self.conv_kernel_size, self.conv_dim))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self._gated_delta_update = GatedDeltaUpdate()

    def forward(
        self,
        x: torch.Tensor,
        delta_cache: DeltaNetCache | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        K = self.conv_kernel_size

        mixed_qkv = self.in_proj_qkv(x)  # [B, S, conv_dim]
        z = self.in_proj_z(x).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)  # [B, S, num_v_heads]
        a = self.in_proj_a(x)  # [B, S, num_v_heads]

        if delta_cache is not None:
            conv_state = delta_cache.conv_states[self.cache_layer_idx].narrow(1, 1, K - 1)
            recurrent_state = delta_cache.recurrent_states[self.cache_layer_idx]
        else:
            conv_state = torch.zeros(B, K - 1, self.conv_dim, dtype=x.dtype, device=x.device)
            recurrent_state = torch.zeros(
                B, self.num_v_heads, self.head_k_dim, self.head_v_dim, dtype=x.dtype, device=x.device
            )

        conv_input = torch.cat([conv_state, mixed_qkv], dim=1)  # [B, K - 1 + S, conv_dim]
        if delta_cache is not None:
            delta_cache.update_conv_state(self.cache_layer_idx, conv_input.narrow(1, -K, K))

        # Causal depthwise conv via K shifted multiply-adds
        conv_out = conv_input.narrow(1, 0, S) * self.conv_weight[0]
        for tap in range(1, K):
            conv_out = conv_out + conv_input.narrow(1, tap, S) * self.conv_weight[tap]
        qkv_act = F.silu(conv_out)

        q, k, v = torch.split(qkv_act, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)
        if self.head_ratio > 1:
            q = q.repeat_interleave(self.head_ratio, dim=2)
            k = k.repeat_interleave(self.head_ratio, dim=2)

        beta = torch.sigmoid(b)
        g = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())).to(q.dtype)

        core_out, new_state = self._gated_delta_update(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            g.transpose(1, 2),
            beta.transpose(1, 2),
            recurrent_state,
        )
        if delta_cache is not None:
            delta_cache.update_recurrent_state(self.cache_layer_idx, new_state)

        out = self.norm(core_out, z)
        return self.out_proj(out.reshape(B, S, self.value_dim))


class DynamicTransformerBlock(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        cache_layer_idx = config.layer_types[:layer_idx].count(self.layer_type)
        if self.layer_type == "linear_attention":
            self.linear_attn = DynamicGatedDeltaNet(config, layer_idx, cache_layer_idx)
        else:
            self.self_attn = DynamicAttention(config, layer_idx, cache_layer_idx)
        self.input_layernorm = RMSNormPlusOne(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormPlusOne(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = DynamicMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        delta_cache: DeltaNetCache | None = None,
        cache_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            r = self.linear_attn(normed, delta_cache=delta_cache)
        else:
            r = self.self_attn(
                normed,
                rope_cos,
                rope_sin,
                attn_mask=attn_mask,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_offset=cache_offset,
            )
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class DynamicDecoderCore(nn.Module):
    """32-layer hybrid Qwen3.5 decoder + exact FP16 ~300-row readout head."""

    def __init__(self, config: Qwen3_5TextConfig, readout_vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [DynamicTransformerBlock(config, idx) for idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNormPlusOne(config.hidden_size, eps=config.rms_norm_eps)
        self.readout_lm_head = nn.Linear(config.hidden_size, readout_vocab_size, bias=False)

    def forward_decide(
        self,
        inputs_embeds: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        last_pos_selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateless dynamic-S forward (two-way OR causal via `attn_mask [1, 1, S, S]`).

        `last_pos_selector [1, 1, S]` is a one-hot selector at `seq_len - 1`, allowing optional
        host-side bucket padding (e.g. 256/768/1536/4096) with zero MPSGraph re-compiles!

        Returns:
            readout_logits: [1, R] float32 at `seq_len - 1`
            aux_residuals:  [4, 2560] float16 entering layers [10, 16, 21, 26] at `seq_len - 1`
        """
        h = inputs_embeds
        aux_taps: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            if idx in RES_LAYERS:
                tap = torch.matmul(last_pos_selector, h)[0, 0, :].to(torch.float16)
                aux_taps.append(tap)
            h = layer(h, rope_cos, rope_sin, attn_mask=attn_mask)
        h_last = torch.matmul(last_pos_selector, self.norm(h))[:, 0, :]  # [1, 2560]
        logits = self.readout_lm_head(h_last).to(torch.float32)  # [1, R]
        aux = torch.stack(aux_taps, dim=0)  # [4, 2560] fp16
        return logits, aux

    def forward_box_step(
        self,
        inputs_embeds: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        cache_offset: torch.Tensor,
        kv_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        conv_states: torch.Tensor,
        rec_states: torch.Tensor,
    ) -> torch.Tensor:
        """Stateful causal forward for Box prefill (`S = 64` chunks) AND decode (`S = 1`).

        Because `cache_offset` is static `[1]` and `kv_mask` is `[1, 1, S, box_ctx]`,
        ALL decode tokens share ONE fixed shape (`S = 1`) -> zero MPSGraph re-compiles!
        """
        dc = DeltaNetCache(conv_states, rec_states)
        h = inputs_embeds
        for layer in self.layers:
            h = layer(
                h,
                rope_cos,
                rope_sin,
                attn_mask=kv_mask,
                k_cache=k_cache,
                v_cache=v_cache,
                delta_cache=dc,
                cache_offset=cache_offset,
            )
        h_last = self.norm(h)[:, -1, :]  # [1, 2560]
        return self.readout_lm_head(h_last).to(torch.float32)


class _DecideEntrypoint(nn.Module):
    def __init__(self, core: DynamicDecoderCore) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        last_pos_selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core.forward_decide(inputs_embeds, rope_cos, rope_sin, attn_mask, last_pos_selector)


class _BoxStepEntrypoint(nn.Module):
    def __init__(self, core: DynamicDecoderCore) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        cache_offset: torch.Tensor,
        kv_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        conv_states: torch.Tensor,
        rec_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.core.forward_box_step(
            inputs_embeds, rope_cos, rope_sin, cache_offset, kv_mask, k_cache, v_cache, conv_states, rec_states
        )


class H2ODynamicBackbone(nn.Module):
    """Top-level H2O-Lightning-4B dynamic backbone owning `embedder` + `core`."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        readout_token_ids: list[int],
        *,
        quantize_embeddings_int8: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.readout_token_ids = list(readout_token_ids)
        self.embedder = DynamicEmbedder(
            config.vocab_size, config.hidden_size, int8=quantize_embeddings_int8
        )
        self.core = DynamicDecoderCore(config, len(readout_token_ids))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        last_pos_selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Default forward = `decide` (used by `coreai-opt` palettization trace)."""
        return self.core.forward_decide(inputs_embeds, rope_cos, rope_sin, attn_mask, last_pos_selector)

    def decide_entrypoint(self) -> nn.Module:
        return _DecideEntrypoint(self.core)

    def box_step_entrypoint(self) -> nn.Module:
        return _BoxStepEntrypoint(self.core)

    def cache_shapes(self, box_ctx: int = 2048) -> dict[str, tuple[int, ...]]:
        cfg = self.config
        n_attn = cfg.layer_types.count("full_attention")
        n_delta = cfg.layer_types.count("linear_attention")
        conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        return {
            "k_cache": (n_attn, 1, cfg.num_key_value_heads, box_ctx, cfg.head_dim),
            "v_cache": (n_attn, 1, cfg.num_key_value_heads, box_ctx, cfg.head_dim),
            "conv_states": (n_delta, 1, cfg.linear_conv_kernel_dim, conv_dim),
            "rec_states": (n_delta, 1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
        }

    @classmethod
    def from_local_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        target_dtype: torch.dtype = torch.float16,
        quantize_embeddings_int8: bool = True,
    ) -> "H2ODynamicBackbone":
        model_dir = Path(model_dir)
        raw_cfg = json.loads((model_dir / "config.json").read_text())
        full_cfg = Qwen3_5Config(**raw_cfg)
        text_cfg = full_cfg.text_config

        serve_cfg = json.loads((model_dir / "serve_config.json").read_text())
        tok = load_h2o_tokenizer(model_dir)
        rv = build_readout_vocab(serve_cfg, tok)
        readout_ids: list[int] = rv["token_ids"]

        inst = cls(text_cfg, readout_ids, quantize_embeddings_int8=quantize_embeddings_int8)

        # Load safetensors directly from local checkpoint
        sd: dict[str, torch.Tensor] = {}
        for sf in sorted(model_dir.glob("*.safetensors")):
            sd.update(load_safetensors(str(sf), device="cpu"))

        def get_t(key: str) -> torch.Tensor:
            for cand in (f"model.language_model.{key}", f"model.{key}", key):
                if cand in sd:
                    return sd[cand]
            raise KeyError(f"Missing weight key: {key}")

        with torch.no_grad():
            emb_w = get_t("embed_tokens.weight")
            inst.embedder.load_from_fp32(emb_w)

            # Exact ~300-row FP16 readout head (never quantized!)
            ridx = torch.tensor(readout_ids, dtype=torch.long)
            inst.core.readout_lm_head.weight.copy_(emb_w.index_select(0, ridx).to(target_dtype))
            inst.core.norm.weight.copy_(get_t("norm.weight").to(target_dtype))

            for idx, blk in enumerate(inst.core.layers):
                p = f"layers.{idx}"
                blk.input_layernorm.weight.copy_(get_t(f"{p}.input_layernorm.weight").to(target_dtype))
                blk.post_attention_layernorm.weight.copy_(
                    get_t(f"{p}.post_attention_layernorm.weight").to(target_dtype)
                )
                blk.mlp.gate_proj.weight.copy_(get_t(f"{p}.mlp.gate_proj.weight").to(target_dtype))
                blk.mlp.up_proj.weight.copy_(get_t(f"{p}.mlp.up_proj.weight").to(target_dtype))
                blk.mlp.down_proj.weight.copy_(get_t(f"{p}.mlp.down_proj.weight").to(target_dtype))

                if blk.layer_type == "linear_attention":
                    gdn = blk.linear_attn
                    gdn.in_proj_qkv.weight.copy_(get_t(f"{p}.linear_attn.in_proj_qkv.weight").to(target_dtype))
                    gdn.in_proj_z.weight.copy_(get_t(f"{p}.linear_attn.in_proj_z.weight").to(target_dtype))
                    gdn.in_proj_b.weight.copy_(get_t(f"{p}.linear_attn.in_proj_b.weight").to(target_dtype))
                    gdn.in_proj_a.weight.copy_(get_t(f"{p}.linear_attn.in_proj_a.weight").to(target_dtype))
                    gdn.out_proj.weight.copy_(get_t(f"{p}.linear_attn.out_proj.weight").to(target_dtype))
                    # HF conv1d.weight is [conv_dim, 1, kernel] -> transpose to [kernel, conv_dim]
                    cw = get_t(f"{p}.linear_attn.conv1d.weight").squeeze(1).transpose(0, 1).contiguous()
                    gdn.conv_weight.copy_(cw.to(target_dtype))
                    gdn.A_log.copy_(get_t(f"{p}.linear_attn.A_log").to(torch.float32))
                    gdn.dt_bias.copy_(get_t(f"{p}.linear_attn.dt_bias").to(torch.float32))
                    gdn.norm.weight.copy_(get_t(f"{p}.linear_attn.norm.weight").to(target_dtype))
                else:
                    att = blk.self_attn
                    att.q_proj.weight.copy_(get_t(f"{p}.self_attn.q_proj.weight").to(target_dtype))
                    att.k_proj.weight.copy_(get_t(f"{p}.self_attn.k_proj.weight").to(target_dtype))
                    att.v_proj.weight.copy_(get_t(f"{p}.self_attn.v_proj.weight").to(target_dtype))
                    att.o_proj.weight.copy_(get_t(f"{p}.self_attn.o_proj.weight").to(target_dtype))
                    att.q_norm.weight.copy_(get_t(f"{p}.self_attn.q_norm.weight").to(target_dtype))
                    att.k_norm.weight.copy_(get_t(f"{p}.self_attn.k_norm.weight").to(target_dtype))

        # Cast core parameters to target_dtype while preserving A_log / dt_bias in FP32
        inst.core.to(target_dtype)
        for blk in inst.core.layers:
            if blk.layer_type == "linear_attention":
                blk.linear_attn.A_log.data = blk.linear_attn.A_log.data.to(torch.float32)
                blk.linear_attn.dt_bias.data = blk.linear_attn.dt_bias.data.to(torch.float32)
        inst.eval()
        return inst
