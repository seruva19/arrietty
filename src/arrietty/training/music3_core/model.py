"""MiniMax Music 3 diffusion transformer and checkpoint tensor layout."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch import nn



MAX_CONDITION_FRAMES = 200
CONDITION_HOP_FRAMES = 100


def latent_length(audio_frames: int) -> int:
    """Convert 25 Hz acoustic frames to 44.1 kHz Flow-VAE latent frames."""
    return max(1, int(audio_frames * 44100 / 24000 * 960 / 512))


class FourierFeatures(nn.Module):
    def __init__(self, in_features: int = 1, out_features: int = 256):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features // 2, in_features))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        features = 2.0 * math.pi * value @ self.weight.to(value).T
        return torch.cat((features.cos(), features.sin()), dim=-1)


class ChannelLayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.gamma.to(x), self.beta.to(x))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int = 32, theta: float = 10000.0):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, length: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        frequencies = frequencies.to(dtype)
        cos, sin = frequencies.cos(), frequencies.sin()
        matrix = torch.stack((cos, -sin, sin, cos), dim=-1)
        return matrix.reshape(1, 1, length, frequencies.shape[-1], 2, 2)


def _apply_rope(x: torch.Tensor, rotation_matrix: torch.Tensor) -> torch.Tensor:
    """Apply the interleaved-pair rotary layout used by the released checkpoint."""
    original_dtype = x.dtype
    x = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(rotation_matrix.dtype)
    x = rotation_matrix[..., 0] * x[..., 0] + rotation_matrix[..., 1] * x[..., 1]
    return x.movedim(-1, -2).flatten(-2).to(original_dtype)


class Attention(nn.Module):
    def __init__(self, dim: int = 2048, head_dim: int = 64):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        rotary_dim = rope.shape[-3] * 2
        q = torch.cat((_apply_rope(q[..., :rotary_dim], rope), q[..., rotary_dim:]), dim=-1)
        k = torch.cat((_apply_rope(k[..., :rotary_dim], rope), k[..., rotary_dim:]), dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(batch, length, dim))


class GLU(nn.Module):
    def __init__(self, dim: int = 2048, inner_dim: int = 8192):
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.silu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int = 2048, inner_dim: int = 8192):
        super().__init__()
        self.ff = nn.Sequential(GLU(dim, inner_dim), nn.Identity(), nn.Linear(inner_dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 2048, head_dim: int = 64, inner_dim: int = 8192):
        super().__init__()
        self.pre_norm = ChannelLayerNorm(dim)
        self.self_attn = Attention(dim, head_dim)
        self.ff_norm = ChannelLayerNorm(dim)
        self.ff = FeedForward(dim, inner_dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), rope)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    def __init__(self, dim: int, in_dim: int, out_dim: int, layers: int, head_dim: int, ff_dim: int, rotary_dim: int):
        super().__init__()
        self.project_in = nn.Linear(in_dim, dim, bias=False)
        self.project_out = nn.Linear(dim, out_dim, bias=False)
        self.rotary_pos_emb = RotaryEmbedding(rotary_dim)
        self.layers = nn.ModuleList([TransformerBlock(dim, head_dim, ff_dim) for _ in range(layers)])


class DiffusionTransformer(nn.Module):
    def __init__(self, channels: int, condition_dim: int, dim: int, layers: int, head_dim: int, ff_dim: int, rotary_dim: int):
        super().__init__()
        full_dim = channels * 2 + condition_dim
        self.transformer = ContinuousTransformer(dim, full_dim, channels, layers, head_dim, ff_dim, rotary_dim)
        self.timestep_features = FourierFeatures(1, 256)
        self.to_timestep_embed = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.preprocess_conv = nn.Conv1d(full_dim, full_dim, 1, bias=False)
        self.postprocess_conv = nn.Conv1d(channels, channels, 1, bias=False)


class MiniMaxMusic3DiT(nn.Module):
    """Flow-matching DiT compatible with released MiniMax Music 3 weights."""

    def __init__(
        self,
        channels: int = 128,
        condition_input_dim: int = 4096,
        condition_layers: int = 8,
        condition_dim: int = 2048,
        dim: int = 2048,
        layers: int = 36,
        head_dim: int = 64,
        ff_dim: int = 8192,
        rotary_dim: int = 32,
    ):
        super().__init__()
        self.latent_conditioners = nn.Sequential(nn.Conv1d(condition_input_dim, condition_dim, 3, padding=1))
        self.diffusion_transformer = DiffusionTransformer(channels, condition_dim, dim, layers, head_dim, ff_dim, rotary_dim)
        self.condition_input_dim = condition_input_dim
        self.condition_layers = condition_layers
        self.cond_layer_logits = nn.Parameter(torch.empty(condition_layers))
        self.cond_layer_scale = nn.Parameter(torch.empty(1))
        self.gradient_checkpointing = False

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(p for p in self.parameters() if p.is_floating_point()).dtype

    def enable_gradient_checkpointing(self, cpu_offload: bool = False):
        self.gradient_checkpointing = True
        self.activation_cpu_offloading = cpu_offload

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False
        self.activation_cpu_offloading = False

    def aligned_condition(self, hidden: torch.Tensor) -> torch.Tensor:
        frames = hidden.shape[1]
        hidden = hidden.transpose(1, 2).reshape(hidden.shape[0], self.condition_layers, self.condition_input_dim, frames)
        weights = torch.softmax(self.cond_layer_logits.to(hidden), dim=0)
        hidden = torch.einsum("blht,l->bht", hidden, weights) * self.cond_layer_scale.to(hidden)
        condition = self.latent_conditioners(hidden)
        return F.interpolate(condition, size=latent_length(frames), mode="nearest")

    def _diffusion_forward(self, x: torch.Tensor, timestep: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        module = self.diffusion_transformer
        full = torch.cat((x, torch.zeros_like(x), condition), dim=1)
        full = module.preprocess_conv(full) + full
        time_features = module.timestep_features(timestep[:, None]).to(x.dtype)
        time_embedding = module.to_timestep_embed(time_features)
        hidden = module.transformer.project_in(full.transpose(1, 2))
        hidden = torch.cat((time_embedding.unsqueeze(1), hidden), dim=1)
        rope = module.transformer.rotary_pos_emb(hidden.shape[1], hidden.device, hidden.dtype)
        for block in module.transformer.layers:
            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(block, hidden, rope, use_reentrant=False)
            else:
                hidden = block(hidden, rope)
        out = module.transformer.project_out(hidden[:, 1:]).transpose(1, 2)
        return module.postprocess_conv(out) + out

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        conditioning_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        condition = self.aligned_condition(context)
        if conditioning_scale is not None:
            condition = condition * conditioning_scale[:, :1, :1]
        condition = F.pad(condition, (0, max(0, x.shape[-1] - condition.shape[-1])))[..., : x.shape[-1]]
        window, hop = latent_length(MAX_CONDITION_FRAMES), latent_length(CONDITION_HOP_FRAMES)
        if x.shape[-1] <= window:
            return self._diffusion_forward(x, timestep, condition)
        output, count = torch.zeros_like(x), torch.zeros((1, 1, x.shape[-1]), device=x.device, dtype=x.dtype)
        start = 0
        while start < x.shape[-1]:
            end = min(start + window, x.shape[-1])
            output[..., start:end] += self._diffusion_forward(x[..., start:end], timestep, condition[..., start:end])
            count[..., start:end] += 1
            if end == x.shape[-1]:
                break
            start += hop
        return output / count
