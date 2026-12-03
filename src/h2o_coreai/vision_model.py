"""Multi-bucket Qwen3.5 Vision Encoder for Apple Core AI (`fp16w32` & optional `int8w32`).

- Stores weights in FP16 (`fp16w32`) and executes all ViT math + baked positional buffers in FP32,
  matching `decider-2b-vision-CoreAI` / `clef-flash-CoreAI` (avoids block-23 FP16 overflow where
  residual absmax hits ~6,231 and plain FP16 collapses to row cosine 0.528).
- Shares one set of 24-block + merger weights across all aspect-ratio bucket entrypoints
  (`s448`, `l960x544`, `p544x960`, `s896`, `l1280x736`, `p736x1280`) via `resize_to(bucket)`.
- Emits contiguous token-major `image_embeds [Gh*Gw, 2560]` fp16 ready for host multimodal scatter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_position_ids,
)

from .host import VisionBucket


class FP16W32Linear(nn.Module):
    """Linear layer storing weights/bias in FP16 and casting to FP32 at forward time."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, in_features, dtype=torch.float16), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(torch.float32)
        b = self.bias.to(torch.float32) if self.bias is not None else None
        return F.linear(x, w, b)


class FP16W32LayerNorm(nn.Module):
    """LayerNorm storing weight/bias in FP16 and running in FP32."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape, dtype=torch.float16), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(normalized_shape, dtype=torch.float16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.normalized_shape, self.weight.to(torch.float32), self.bias.to(torch.float32), self.eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Qwen35VisionAttentionFP16W32(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv = FP16W32Linear(dim, dim * 3, bias=True)
        self.proj = FP16W32Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [N, dim] fp32; cos/sin: [N, 1, head_dim] fp32
        n = x.shape[0]
        qkv = self.qkv(x).reshape(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [N, H, D]
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        # [1, H, N, D]
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        # Bidirectional full attention in FP32 (single image -> no cu_seqlens split needed)
        # Block keys if N > 2048 to stay immune to the >=4032-key GPU softmax bug!
        if n <= 2048:
            scores = torch.matmul(q * self.scaling, k.transpose(-1, -2))
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v)
        else:
            block = 1024
            m = torch.full((1, self.num_heads, n, 1), -1e9, dtype=torch.float32, device=x.device)
            den = torch.zeros((1, self.num_heads, n, 1), dtype=torch.float32, device=x.device)
            acc = torch.zeros((1, self.num_heads, n, self.head_dim), dtype=torch.float32, device=x.device)
            qs = q * self.scaling
            for lo in range(0, n, block):
                hi = min(lo + block, n)
                s = torch.matmul(qs, k[:, :, lo:hi, :].transpose(-1, -2))
                m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
                corr = torch.exp(m - m_new)
                p = torch.exp(s - m_new)
                acc = acc * corr + torch.matmul(p, v[:, :, lo:hi, :])
                den = den * corr + p.sum(dim=-1, keepdim=True)
                m = m_new
            out = acc / den
        out = out.squeeze(0).transpose(0, 1).reshape(n, self.dim)
        return self.proj(out)


class Qwen35VisionBlockFP16W32(nn.Module):
    def __init__(self, dim: int, inter_dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = FP16W32LayerNorm(dim, eps=1e-6)
        self.norm2 = FP16W32LayerNorm(dim, eps=1e-6)
        self.attn = Qwen35VisionAttentionFP16W32(dim, num_heads)
        self.linear_fc1 = FP16W32Linear(dim, inter_dim, bias=True)
        self.linear_fc2 = FP16W32Linear(inter_dim, dim, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        h = F.gelu(self.linear_fc1(self.norm2(x)), approximate="tanh")
        return x + self.linear_fc2(h)


class Qwen35VisionEncoderFP16W32(nn.Module):
    """Multi-bucket Qwen3.5 vision encoder storing FP16 weights and running FP32 math."""

    def __init__(self, vcfg: Any) -> None:
        super().__init__()
        self.vcfg = vcfg
        self.dim = vcfg.hidden_size
        self.inter_dim = vcfg.intermediate_size
        self.num_heads = vcfg.num_heads
        self.head_dim = self.dim // self.num_heads
        self.spatial_merge_size = vcfg.spatial_merge_size
        self.out_hidden_size = vcfg.out_hidden_size
        self.num_grid_per_side = int(vcfg.num_position_embeddings**0.5)
        patch_in_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size

        self.patch_proj = FP16W32Linear(patch_in_dim, self.dim, bias=True)
        self.blocks = nn.ModuleList(
            [Qwen35VisionBlockFP16W32(self.dim, self.inter_dim, self.num_heads) for _ in range(vcfg.depth)]
        )
        merged_dim = self.dim * (self.spatial_merge_size**2)
        self.merger_norm = FP16W32LayerNorm(self.dim, eps=1e-6)
        self.merger_fc1 = FP16W32Linear(merged_dim, merged_dim, bias=True)
        self.merger_fc2 = FP16W32Linear(merged_dim, self.out_hidden_size, bias=True)

        # Kept CPU/FP32 only for baking bucket-specific positional buffers via resize_to()
        self._pos_embed_raw: torch.Tensor | None = None
        self._rotary = Qwen3_5VisionRotaryEmbedding(self.head_dim // 2)

        # Active bucket buffers (re-bound per bucket before torch.export)
        self.register_buffer("pos_embeds", torch.zeros(1, self.dim, dtype=torch.float32), persistent=False)
        self.register_buffer("rope_cos", torch.ones(1, 1, self.head_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("rope_sin", torch.zeros(1, 1, self.head_dim, dtype=torch.float32), persistent=False)
        self._active_num_tokens = 1

    def bake_bucket(self, bucket: VisionBucket) -> None:
        """Bake exact FP32 interpolated 2D pos_embeds and 2D RoPE cos/sin for `bucket`."""
        assert self._pos_embed_raw is not None, "Load checkpoint weights before calling bake_bucket()"
        grid_thw = torch.tensor([bucket.grid_thw], dtype=torch.long)
        with torch.no_grad():
            bi_idx, bi_w = get_vision_bilinear_indices_and_weights(
                grid_thw,
                num_grid_per_side=self.num_grid_per_side,
                spatial_merge_size=self.spatial_merge_size,
            )
            pos_embeds = (F.embedding(bi_idx, self._pos_embed_raw) * bi_w[:, :, None]).sum(0).to(torch.float32)

            pos_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size).to(self._rotary.inv_freq.device)
            rot = self._rotary(pos_ids).reshape(bucket.num_patches, -1)
            emb = torch.cat((rot, rot), dim=-1)
            cos = emb.cos().unsqueeze(1).to(torch.float32)  # [N, 1, head_dim]
            sin = emb.sin().unsqueeze(1).to(torch.float32)

        dev = self.patch_proj.weight.device
        self.pos_embeds = pos_embeds.to(dev).contiguous()
        self.rope_cos = cos.to(dev).contiguous()
        self.rope_sin = sin.to(dev).contiguous()
        self._active_num_tokens = bucket.num_tokens

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Args: patches [4*Gh*Gw, 1536] float32 -> Returns: image_embeds [Gh*Gw, 2560] float16."""
        x = self.patch_proj(patches.to(torch.float32)) + self.pos_embeds
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.merger_norm(x).reshape(self._active_num_tokens, -1)
        x = self.merger_fc2(F.gelu(self.merger_fc1(x)))
        return x.to(torch.float16).contiguous()

    @classmethod
    def from_local_checkpoint(cls, model_dir: str | Path) -> "Qwen35VisionEncoderFP16W32":
        root = Path(model_dir)
        cfg = AutoConfig.from_pretrained(str(root))
        model = cls(cfg.vision_config)

        vis_sd: dict[str, torch.Tensor] = {}
        prefix = "model.visual."
        for sp in sorted(root.glob("*.safetensors")):
            shard = load_file(str(sp), device="cpu")
            for k, v in shard.items():
                if k.startswith(prefix):
                    vis_sd[k[len(prefix) :]] = v
            del shard

        model._pos_embed_raw = vis_sd.pop("pos_embed.weight").to(torch.float32).contiguous()

        new_sd: dict[str, torch.Tensor] = {
            "patch_proj.weight": vis_sd["patch_embed.proj.weight"].reshape(model.dim, -1).to(torch.float16),
            "patch_proj.bias": vis_sd["patch_embed.proj.bias"].to(torch.float16),
            "merger_norm.weight": vis_sd["merger.norm.weight"].to(torch.float16),
            "merger_norm.bias": vis_sd["merger.norm.bias"].to(torch.float16),
            "merger_fc1.weight": vis_sd["merger.linear_fc1.weight"].to(torch.float16),
            "merger_fc1.bias": vis_sd["merger.linear_fc1.bias"].to(torch.float16),
            "merger_fc2.weight": vis_sd["merger.linear_fc2.weight"].to(torch.float16),
            "merger_fc2.bias": vis_sd["merger.linear_fc2.bias"].to(torch.float16),
        }
        for i in range(cfg.vision_config.depth):
            src = f"blocks.{i}."
            dst = f"blocks.{i}."
            for k in (
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
                "attn.qkv.weight",
                "attn.qkv.bias",
                "attn.proj.weight",
                "attn.proj.bias",
            ):
                new_sd[dst + k] = vis_sd[src + k].to(torch.float16)
            for k in ("linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias"):
                new_sd[dst + k] = vis_sd[src + "mlp." + k].to(torch.float16)

        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        bad_missing = [m for m in missing if m not in ("pos_embeds", "rope_cos", "rope_sin")]
        assert not bad_missing and not unexpected, f"missing={bad_missing}, unexpected={unexpected}"
        return model.eval()
