"""Unified iOS 27.2+ & macOS 27.2+ Core AI backbone for H2O-Lightning-4B v2.0.3.

Extends Apple's `coreai_models.models.ios.qwen3_5` static-ladder Conv2d/BC1S implementation with:
  1. Host-supplied 3-plane interleaved M-RoPE (`rope_cos`, `rope_sin` [1, q_len, 64]) to avoid
     iOS delegate specialization crash #280 and support 0–4 interleaved images anywhere in prompt.
  2. Stateless two-way decision entrypoint (`decide_t{T}`) with full-prompt bidirectional BlockedSDPA
     (block_size=2048), zero KV/SSM state I/O, and static one-hot gather (`last_pos_selector`) before
     the head.
  3. Exact 4-layer residual taps entering 0-indexed layers [10, 16, 21, 26] (post-block outputs of
     layers 9, 15, 20, 25) gathered at `last_pos` -> `aux_residuals [4, 2560]` fp16 for Y_FR.
  4. Exact FP16 ~300-row `readout_lm_head` covering all 255 wide_labels + Box JSON/digit/EOS tokens.
  5. Weight-shared causal stateful Box entrypoints (`box_prefill_t{ctx}_q64`, `box_decode_t{ctx}_q{1|8}`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig

from coreai_models.models.base import BaseForCausalLMForiOS
from coreai_models.models.ios.qwen3_5 import (
    _NORM_PLUS_ONE,
    _apply_partial_rope,
    _chunk_gated_delta_rule,
    _exp,
    _layer_maps,
    _l2norm,
    _rotary_dim,
    _scalar,
    _softplus,
)
from coreai_models.primitives.ios.cache import KVCacheHandler
from coreai_models.primitives.ios.embedding import GatherEmbeddings, LoadEmbeddings
from coreai_models.primitives.ios.mlp import MLP
from coreai_models.primitives.ios.quantization import quantize_per_tensor
from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm
from coreai_models.primitives.ios.sdpa import BlockedSDPA
from coreai_models.primitives.ios.ssm_cache import MAX_QUERY_LEN, SSMStateHandler

from .calhead import RES_LAYERS
from .host import build_readout_vocab, load_h2o_tokenizer

# BlockedSDPA block size capped at 2048 to avoid the macOS GPU >=4032-key softmax bug.
SDPA_BLOCK_SIZE = 2048


class H2OGatedDeltaNet(nn.Module):
    """Apple iOS pure-FP16 Conv2d GatedDeltaNet supporting both stateless (full-prompt) and stateful modes."""

    def __init__(self, config: Any, delta_idx: int) -> None:
        super().__init__()
        self.delta_idx = delta_idx
        hidden = config.hidden_size

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.n_rep = self.num_v_heads // self.num_k_heads
        self._eps = config.rms_norm_eps

        self.in_proj_qkv = nn.Conv2d(hidden, self.conv_dim, 1, bias=False)
        self.in_proj_z = nn.Conv2d(hidden, self.value_dim, 1, bias=False)
        self.in_proj_b = nn.Conv2d(hidden, self.num_v_heads, 1, bias=False)
        self.in_proj_a = nn.Conv2d(hidden, self.num_v_heads, 1, bias=False)

        self.conv_weight = nn.Parameter(torch.zeros(self.conv_kernel, self.conv_dim, 1, 1))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm_weight = nn.Parameter(torch.ones(self.head_v_dim))
        self.out_proj = nn.Conv2d(self.value_dim, hidden, 1, bias=False)

    def _to_heads(self, x: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
        b, _, _, s = x.shape
        return x.squeeze(2).transpose(1, 2).reshape(b, s, n_heads, head_dim)

    def _depthwise_conv(self, x: torch.Tensor) -> torch.Tensor:
        k = self.conv_kernel
        s = x.shape[-1] - (k - 1)
        out = self.conv_weight[0] * x[:, :, :, 0:s]
        for j in range(1, k):
            out = out + self.conv_weight[j] * x[:, :, :, j : j + s]
        return out

    def forward(
        self,
        x: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        delta_state: SSMStateHandler | None = None,
        conv_step: torch.Tensor | None = None,
        conv_seed_selector: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _, _ = x.shape
        xt = x.transpose(-3, -1)  # (B, hidden, 1, S)
        qkv = self.in_proj_qkv(xt)  # (B, conv_dim, 1, S)
        z = self.in_proj_z(xt)  # (B, value_dim, 1, S)
        a = self.in_proj_a(xt)  # (B, num_v_heads, 1, S)
        bproj = self.in_proj_b(xt)  # (B, num_v_heads, 1, S)

        if delta_state is not None:
            assert conv_step is not None and conv_seed_selector is not None
            recurrent_state = delta_state.recurrent_slot(self.delta_idx)
            ring = delta_state.conv_update_and_fetch(self.delta_idx, conv_step, qkv, s)
            conv_in = ring @ conv_seed_selector
        else:
            # Stateless full-prompt pass: prepend K-1 zero taps and start recurrent state at 0
            pad = torch.zeros(b, self.conv_dim, 1, self.conv_kernel - 1, dtype=qkv.dtype, device=qkv.device)
            conv_in = torch.cat([pad, qkv], dim=-1)
            recurrent_state = torch.zeros(
                b, self.num_v_heads, self.head_k_dim, self.head_v_dim, dtype=qkv.dtype, device=qkv.device
            )

        conv_out = torch.nn.functional.silu(self._depthwise_conv(conv_in))

        query = self._to_heads(conv_out[:, : self.key_dim], self.num_k_heads, self.head_k_dim)
        key = self._to_heads(
            conv_out[:, self.key_dim : self.key_dim * 2], self.num_k_heads, self.head_k_dim
        )
        value = self._to_heads(conv_out[:, self.key_dim * 2 :], self.num_v_heads, self.head_v_dim)

        beta = bproj.squeeze(2).transpose(1, 2).sigmoid()
        a = a.squeeze(2).transpose(1, 2)
        g = -_exp(self.A_log).to(a.dtype) * _softplus(a + self.dt_bias)

        query = _l2norm(query)
        key = _l2norm(key)

        if self.n_rep > 1:
            query = query.repeat_interleave(self.n_rep, dim=2)
            key = key.repeat_interleave(self.n_rep, dim=2)

        g_eff = (g * ssm_update_flag.unsqueeze(-1)).transpose(1, 2)
        beta_eff = (beta * ssm_update_flag.unsqueeze(-1)).transpose(1, 2)
        core, new_recurrent_state = _chunk_gated_delta_rule(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            g_eff,
            beta_eff,
            recurrent_state,
        )
        core = core * _scalar(self.head_k_dim**-0.5, core)
        core = core.transpose(1, 2)

        z_heads = self._to_heads(z, self.num_v_heads, self.head_v_dim)
        # Max-abs-scaled RMSNorm (FP16 overflow safe when |core| > 256)
        m = core.abs().amax(dim=-1, keepdim=True) + _scalar(1e-4, core)
        core_n = core / m
        eps_s = _scalar(self._eps**0.5, core) / m
        inv = torch.rsqrt((core_n * core_n).mean(-1, keepdim=True) + eps_s * eps_s)
        core = core_n * inv * self.norm_weight
        core = core * torch.nn.functional.silu(z_heads)
        core = core.reshape(b, s, 1, self.value_dim)

        out = self.out_proj(core.transpose(-3, -1)).transpose(-3, -1)

        if delta_state is not None:
            delta_state.update_recurrent(self.delta_idx, new_recurrent_state)
        return out


class H2OAttention(nn.Module):
    """Full attention with host-fed M-RoPE cos/sin, output gate, and BlockedSDPA (block_size=2048)."""

    def __init__(self, config: Any, attn_idx: int) -> None:
        super().__init__()
        self.attn_idx = attn_idx
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = BaseForCausalLMForiOS._head_dim(config)
        self.rotary_dim = _rotary_dim(config)

        self.q_proj = nn.Conv2d(dim, self.n_heads * self.head_dim * 2, 1, bias=False)
        self.k_proj = nn.Conv2d(dim, self.n_kv_heads * self.head_dim, 1, bias=False)
        self.v_proj = nn.Conv2d(dim, self.n_kv_heads * self.head_dim, 1, bias=False)
        self.o_proj = nn.Conv2d(self.n_heads * self.head_dim, dim, 1, bias=False)

        self.q_norm = MaxAbsRMSNorm(self.head_dim, eps=config.rms_norm_eps, floor="add")
        self.k_norm = MaxAbsRMSNorm(self.head_dim, eps=config.rms_norm_eps, floor="add")
        self.sdpa = BlockedSDPA(head_dim=self.head_dim, block_size=SDPA_BLOCK_SIZE)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        in_step: torch.Tensor | None = None,
        cache: KVCacheHandler | None = None,
    ) -> torch.Tensor:
        b, q, _, _ = x.shape
        n_heads, n_kv_heads, hd = self.n_heads, self.n_kv_heads, self.head_dim

        xt = x.transpose(-3, -1)
        qg = self.q_proj(xt).transpose(-3, -1).reshape(b, q, n_heads, hd * 2)
        query, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(b, q, n_heads * hd)

        key = self.k_proj(xt).transpose(-3, -1).reshape(b, q, n_kv_heads, hd)
        value = self.v_proj(xt).transpose(-3, -1).reshape(b, q, n_kv_heads, hd)

        query = self.q_norm(query).transpose(-2, -3)  # (B, n_heads, q, hd)
        key = self.k_norm(key).transpose(-2, -3)
        value = value.transpose(-2, -3)

        query = _apply_partial_rope(query, rope_cos, rope_sin, self.rotary_dim)
        key = _apply_partial_rope(key, rope_cos, rope_sin, self.rotary_dim)

        query = query.transpose(-2, -3).reshape(b, q, 1, n_heads * hd).transpose(-3, -1)
        key = key.transpose(-2, -3).reshape(b, q, 1, n_kv_heads * hd).transpose(-3, -1)
        value = value.transpose(-2, -3).reshape(b, q, 1, n_kv_heads * hd).transpose(-3, -1)

        if cache is not None:
            assert in_step is not None
            key, value = cache.update_and_fetch(self.attn_idx, in_step, key, value, q)

        output = self.sdpa(query, key, value, attn_mask)
        gate_t = gate.reshape(b, q, 1, n_heads * hd).transpose(-3, -1)
        output = output * torch.sigmoid(gate_t)
        return self.o_proj(output).transpose(-3, -1)


class H2ODecoderLayer(nn.Module):
    def __init__(self, config: Any, layer_idx: int, attn_idx: int, delta_idx: int) -> None:
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = H2OGatedDeltaNet(config, delta_idx)
        else:
            self.self_attn = H2OAttention(config, attn_idx)
        self.mlp = MLP(dim=config.hidden_size, hidden_dim=config.intermediate_size)
        self.input_layernorm = MaxAbsRMSNorm(config.hidden_size, eps=config.rms_norm_eps, floor="add")
        self.post_attention_layernorm = MaxAbsRMSNorm(config.hidden_size, eps=config.rms_norm_eps, floor="add")

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        in_step: torch.Tensor | None = None,
        conv_step: torch.Tensor | None = None,
        conv_seed_selector: torch.Tensor | None = None,
        cache: KVCacheHandler | None = None,
        delta_state: SSMStateHandler | None = None,
    ) -> torch.Tensor:
        h = self.input_layernorm(x)
        if self.block_type == "linear_attention":
            r = self.linear_attn(h, ssm_update_flag, delta_state, conv_step, conv_seed_selector)
        else:
            r = self.self_attn(h, rope_cos, rope_sin, attn_mask, in_step, cache)
        x = x + r
        r = self.mlp(self.post_attention_layernorm(x))
        return x + r


class H2OQwen3_5Model(nn.Module):
    def __init__(self, config: Any, tap_layers: tuple[int, ...] = RES_LAYERS) -> None:
        super().__init__()
        attn_idx, delta_idx, self.n_attn, self.n_delta = _layer_maps(config)
        self.tap_layers = tuple(i for i in tap_layers if i < config.num_hidden_layers)
        self.layers = nn.ModuleList(
            [
                H2ODecoderLayer(config, i, attn_idx[i], delta_idx[i])
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = MaxAbsRMSNorm(config.hidden_size, eps=config.rms_norm_eps, floor="add")

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        *,
        in_step: torch.Tensor | None = None,
        conv_step: torch.Tensor | None = None,
        conv_seed_selector: torch.Tensor | None = None,
        cache: KVCacheHandler | None = None,
        delta_state: SSMStateHandler | None = None,
        last_pos_selector: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run all 32 layers; when last_pos_selector is given, tap residual stream entering tap_layers."""
        taps: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            if last_pos_selector is not None and idx in self.tap_layers:
                # x: (1, T, 1, D) -> transpose to (1, D, 1, T) @ (1, 1, T, 1) -> (1, D, 1, 1) -> (1, D)
                tapped = (x.transpose(-3, -1) @ last_pos_selector).reshape(1, -1)
                taps.append(tapped)
            x = layer(
                x,
                rope_cos,
                rope_sin,
                attn_mask,
                ssm_update_flag,
                in_step=in_step,
                conv_step=conv_step,
                conv_seed_selector=conv_seed_selector,
                cache=cache,
                delta_state=delta_state,
            )
        out = self.norm(x)
        aux = torch.cat(taps, dim=0) if taps else None  # (4, D)
        return out, aux


class H2OQwen3_5Extend(nn.Module):
    """Shared-weight core module exposing stateless two-way `decide` and stateful causal `box` modes."""

    def __init__(self, config: Any, readout_size: int) -> None:
        super().__init__()
        self.config = config
        self.readout_size = readout_size
        self.model = H2OQwen3_5Model(config)
        # Exact FP16 ~300-row readout LM head (kept unquantized in configs/q4_km_mix6.yaml)
        self.readout_lm_head = nn.Conv2d(config.hidden_size, readout_size, 1, bias=False)

        self.kv_cache = KVCacheHandler(self.model.n_attn, self._kv_embed_size(config))
        dims = self._deltanet_dims(config)
        self.delta_state = SSMStateHandler(
            n_delta=dims["n_delta"],
            conv_dim=dims["conv_dim"],
            ring_width=dims["ring_width"],
            num_v_heads=dims["num_v_heads"],
            head_k_dim=dims["head_k_dim"],
            head_v_dim=dims["head_v_dim"],
        )

    @staticmethod
    def _kv_embed_size(config: Any) -> int:
        return config.num_key_value_heads * BaseForCausalLMForiOS._head_dim(config)

    @staticmethod
    def _deltanet_dims(config: Any) -> dict[str, int]:
        _, _, n_attn, n_delta = _layer_maps(config)
        nk, nv = config.linear_num_key_heads, config.linear_num_value_heads
        dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
        return {
            "n_attn": n_attn,
            "n_delta": n_delta,
            "num_v_heads": nv,
            "head_k_dim": dk,
            "head_v_dim": dv,
            "conv_dim": dk * nk * 2 + dv * nv,
            "kernel_window": config.linear_conv_kernel_dim - 1,
            "ring_width": SSMStateHandler.ring_width(config.linear_conv_kernel_dim),
        }

    def forward_decide(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        last_pos_selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateless full-prompt two-way (or causal via attn_mask) decision readout.

        Args:
            transformer_input: (1, T, 1, 2560) fp16
            rope_cos, rope_sin: (1, T, 64) fp16
            attn_mask: (1, T, 1, T) fp16 (0 for valid keys, -40000 for padding/masked)
            ssm_update_flag: (1, T) fp16 (1.0 for real tokens, 0.0 for padding)
            last_pos_selector: (1, 1, T, 1) fp16 one-hot selecting last real token
        Returns:
            readout_logits: (1, R) fp16
            aux_residuals: (4, 2560) fp16
        """
        out, aux = self.model(
            transformer_input,
            rope_cos,
            rope_sin,
            attn_mask,
            ssm_update_flag,
            last_pos_selector=last_pos_selector,
        )
        # Gather single last real token BEFORE projecting through readout_lm_head!
        last_h = out.transpose(-3, -1) @ last_pos_selector  # (1, 2560, 1, 1)
        logits = self.readout_lm_head(last_h).reshape(1, self.readout_size)
        assert aux is not None
        return logits, aux

    def forward_box_prefill(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        conv_step: torch.Tensor,
        conv_seed_selector: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> torch.Tensor:
        """Causal stateful chunked prefill for Box grounding (skips readout head)."""
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        self.delta_state.register_state(conv_state, recurrent_state)
        self.model(
            transformer_input,
            rope_cos,
            rope_sin,
            causal_mask,
            ssm_update_flag,
            in_step=in_step,
            conv_step=conv_step,
            conv_seed_selector=conv_seed_selector,
            cache=self.kv_cache,
            delta_state=self.delta_state,
        )
        return (
            self.kv_cache.k_cache[0, 0, 0, 0, 0]
            + self.kv_cache.v_cache[0, 0, 0, 0, 0]
            + self.delta_state.recurrent_state[0, 0, 0, 0]
            + self.delta_state.conv_state[0, 0, 0, 0]
        )

    def forward_box_decode(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        conv_step: torch.Tensor,
        conv_seed_selector: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> torch.Tensor:
        """Causal stateful decode step (q=1 or q=8) returning readout_logits (1, q, R)."""
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        self.delta_state.register_state(conv_state, recurrent_state)
        out, _ = self.model(
            transformer_input,
            rope_cos,
            rope_sin,
            causal_mask,
            ssm_update_flag,
            in_step=in_step,
            conv_step=conv_step,
            conv_seed_selector=conv_seed_selector,
            cache=self.kv_cache,
            delta_state=self.delta_state,
        )
        # out: (1, q, 1, 2560) -> (1, 2560, 1, q) -> readout_lm_head -> (1, R, 1, q) -> (1, q, R)
        logits = self.readout_lm_head(out.transpose(-3, -1)).squeeze(2).transpose(1, 2)
        return logits


class _DecideWrapper(nn.Module):
    def __init__(self, extend: H2OQwen3_5Extend) -> None:
        super().__init__()
        self.extend = extend

    def forward(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        last_pos_selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.extend.forward_decide(
            transformer_input, rope_cos, rope_sin, attn_mask, ssm_update_flag, last_pos_selector
        )


class _BoxPrefillWrapper(nn.Module):
    def __init__(self, extend: H2OQwen3_5Extend) -> None:
        super().__init__()
        self.extend = extend

    def forward(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        conv_step: torch.Tensor,
        conv_seed_selector: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> torch.Tensor:
        return self.extend.forward_box_prefill(
            transformer_input,
            rope_cos,
            rope_sin,
            in_step,
            causal_mask,
            ssm_update_flag,
            conv_step,
            conv_seed_selector,
            key_cache,
            value_cache,
            conv_state,
            recurrent_state,
        )


class _BoxDecodeWrapper(nn.Module):
    def __init__(self, extend: H2OQwen3_5Extend) -> None:
        super().__init__()
        self.extend = extend

    def forward(
        self,
        transformer_input: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        in_step: torch.Tensor,
        causal_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        conv_step: torch.Tensor,
        conv_seed_selector: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> torch.Tensor:
        return self.extend.forward_box_decode(
            transformer_input,
            rope_cos,
            rope_sin,
            in_step,
            causal_mask,
            ssm_update_flag,
            conv_step,
            conv_seed_selector,
            key_cache,
            value_cache,
            conv_state,
            recurrent_state,
        )


class H2OBackboneForCoreAI(nn.Module):
    """Top-level export container holding shared embeddings + 32-layer hybrid backbone."""

    def __init__(
        self,
        config: Any,
        readout_token_ids: Sequence[int],
        *,
        embedding_dtype: torch.dtype = torch.int8,
    ) -> None:
        super().__init__()
        self.config = config
        self.readout_token_ids = list(readout_token_ids)
        self.load_embeddings = LoadEmbeddings(config, embedding_table_dtype=embedding_dtype)
        self.gather_embeddings = GatherEmbeddings()
        self.extend = H2OQwen3_5Extend(config, readout_size=len(self.readout_token_ids))

    def decide_wrapper(self) -> nn.Module:
        return _DecideWrapper(self.extend)

    def box_prefill_wrapper(self) -> nn.Module:
        return _BoxPrefillWrapper(self.extend)

    def box_decode_wrapper(self) -> nn.Module:
        return _BoxDecodeWrapper(self.extend)

    def forward(
        self,
        input_ids: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
        ssm_update_flag: torch.Tensor,
        last_pos_selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Default eager forward used by coreai-opt KMeansPalettizer discovery."""
        embeds = self.gather_embeddings(input_ids, self.load_embeddings.embedding_table)
        return self.extend.forward_decide(
            embeds, rope_cos, rope_sin, attn_mask, ssm_update_flag, last_pos_selector
        )

    @classmethod
    def from_local_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        target_dtype: torch.dtype = torch.float16,
        quantize_embeddings_int8: bool = True,
        num_layers: int | None = None,
    ) -> "H2OBackboneForCoreAI":
        root = Path(model_dir)
        hf_cfg = AutoConfig.from_pretrained(str(root))
        tc = hf_cfg.get_text_config() if hasattr(hf_cfg, "get_text_config") else hf_cfg
        if num_layers is not None:
            tc.num_hidden_layers = num_layers
            tc.layer_types = list(tc.layer_types[:num_layers])

        serve_cfg = json.loads((root / "serve_config.json").read_text())
        tok = load_h2o_tokenizer(root)
        rv = build_readout_vocab(serve_cfg, tok)
        readout_ids: list[int] = rv["token_ids"]

        emb_dtype = torch.int8 if quantize_embeddings_int8 else target_dtype
        model = cls(tc, readout_ids, embedding_dtype=emb_dtype)

        lm_sd: dict[str, torch.Tensor] = {}
        prefix = "model.language_model."
        shard_paths = sorted(root.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {root}")
        for sp in shard_paths:
            shard = load_file(str(sp), device="cpu")
            for k, v in shard.items():
                if k.startswith(prefix):
                    sub = k[len(prefix) :]
                    if num_layers is not None and sub.startswith("layers."):
                        if int(sub.split(".")[1]) >= num_layers:
                            continue
                    lm_sd["model." + sub] = v
                elif k.startswith("model.") and not k.startswith(("model.visual", "model.mtp")):
                    lm_sd[k] = v
            del shard

        # Extract exact readout_lm_head BEFORE quantizing embed_tokens!
        emb_full = lm_sd.pop("model.embed_tokens.weight")  # [248320, 2560]
        readout_w = emb_full.index_select(0, torch.tensor(readout_ids, dtype=torch.long)).to(target_dtype)
        state_dict: dict[str, torch.Tensor] = {
            "extend.readout_lm_head.weight": readout_w.unsqueeze(-1).unsqueeze(-1)
        }

        # Input embedding table: int8 symmetric per-tensor (Apple iOS LoadEmbeddings contract) or target_dtype
        emb_3d = emb_full.to(target_dtype).unsqueeze(1)  # [248320, 1, 2560]
        if quantize_embeddings_int8:
            emb_q, scale, zp = quantize_per_tensor(emb_3d, nbits=8, symmetric=True)
        else:
            emb_q = emb_3d
            scale = torch.tensor(1.0, dtype=target_dtype)
            zp = torch.tensor(0, dtype=torch.int8)
        state_dict["load_embeddings.embedding_table"] = emb_q
        state_dict["gather_embeddings.scale"] = scale
        state_dict["gather_embeddings.zero_point"] = zp
        del emb_full, emb_3d

        conv2d_suffixes = (
            ".q_proj.weight",
            ".k_proj.weight",
            ".v_proj.weight",
            ".o_proj.weight",
            ".gate_proj.weight",
            ".up_proj.weight",
            ".down_proj.weight",
            ".in_proj_qkv.weight",
            ".in_proj_z.weight",
            ".in_proj_b.weight",
            ".in_proj_a.weight",
            ".out_proj.weight",
        )
        for k, v in lm_sd.items():
            t = v.to(target_dtype)
            if k.endswith(conv2d_suffixes):
                state_dict["extend." + k] = t.unsqueeze(-1).unsqueeze(-1)
            elif k.endswith(".conv1d.weight"):
                taps = t.permute(2, 0, 1).unsqueeze(-1)
                state_dict["extend." + k[: -len(".conv1d.weight")] + ".conv_weight"] = taps
            elif k.endswith(_NORM_PLUS_ONE) or k == "model.norm.weight":
                state_dict["extend." + k] = (v.float() + 1.0).to(target_dtype)
            elif k.endswith(".linear_attn.norm.weight"):
                state_dict["extend." + k[: -len(".norm.weight")] + ".norm_weight"] = t
            else:
                state_dict["extend." + k] = t
        del lm_sd

        model.to(dtype=target_dtype)
        if quantize_embeddings_int8:
            model.load_embeddings.embedding_table = nn.Parameter(
                torch.zeros_like(state_dict["load_embeddings.embedding_table"]), requires_grad=False
            )
            model.gather_embeddings.zero_point = nn.Parameter(
                torch.zeros([], dtype=torch.int8), requires_grad=False
            )
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"
        return model.eval()


def build_decide_inputs(
    embeds: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    bucket_len: int,
    *,
    bidirectional: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad embeds/cos/sin to static bucket_len and build exact mask, ssm_update_flag, last_pos_selector."""
    dtype, device = embeds.dtype, embeds.device
    real_len = embeds.shape[1]
    assert real_len <= bucket_len, f"real_len {real_len} > bucket_len {bucket_len}"
    hidden = embeds.shape[-1]
    rot_dim = rope_cos.shape[-1]

    x_pad = torch.zeros(1, bucket_len, 1, hidden, dtype=dtype, device=device)
    x_pad[:, :real_len, :, :] = embeds.reshape(1, real_len, 1, hidden)

    cos_pad = torch.ones(1, bucket_len, rot_dim, dtype=dtype, device=device)
    sin_pad = torch.zeros(1, bucket_len, rot_dim, dtype=dtype, device=device)
    cos_pad[:, :real_len, :] = rope_cos
    sin_pad[:, :real_len, :] = rope_sin

    neg_inf = -40000.0
    keys = torch.arange(bucket_len, device=device).view(1, bucket_len, 1, 1)
    queries = torch.arange(bucket_len, device=device).view(1, 1, 1, bucket_len)
    if bidirectional:
        valid = keys < real_len
    else:
        valid = (keys <= queries) & (keys < real_len)
    attn_mask = torch.where(
        valid,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), neg_inf, dtype=dtype, device=device),
    ).expand(1, bucket_len, 1, bucket_len).contiguous()

    ssm_flag = torch.zeros(1, bucket_len, dtype=dtype, device=device)
    ssm_flag[:, :real_len] = 1.0

    sel = torch.zeros(1, 1, bucket_len, 1, dtype=dtype, device=device)
    sel[0, 0, real_len - 1, 0] = 1.0
    return x_pad, cos_pad, sin_pad, attn_mask, ssm_flag, sel
