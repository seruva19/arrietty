from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from arrietty.training.shao_support import (
    EPS,
    HEAD_DIM,
    HIDDEN,
    N_HEADS,
    N_KV,
    NO_USE,
    NUM_LAYERS,
    NUM_Q,
    Q_PER_GROUP,
    ROPE_BASE,
    TASK0_MARKER,
    VQ0_START,
    LogFn,
    consolidate_distcp,
)


def ensure_superres_consolidated(variant_dir: Path, *, log_event: LogFn | None = None) -> Path | None:
    """Return a consolidated super-resolution checkpoint when a complete one exists."""
    variant_dir = Path(variant_dir)
    out_pt = variant_dir / "superres_consolidated.pt"
    if out_pt.is_file():
        return out_pt
    distcp_dir = variant_dir / "superresolution" / "iter_0010000"
    if not (distcp_dir / ".metadata").is_file():
        if distcp_dir.is_dir() and log_event is not None:
            log_event(
                "warning",
                "convert",
                f"Shao super-res checkpoint at {distcp_dir} is incomplete (no .metadata); "
                "using coarse 2-codebook decode. Download the full superresolution/ tree for full-quality audio.",
                None,
            )
        return None
    if log_event is not None:
        log_event("info", "convert", f"Converting Shao super-res distcp -> consolidated: {distcp_dir}", None)
    return consolidate_distcp(distcp_dir, out_pt)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
    return normalized.type_as(weight) * weight


def _rope_cossin(length: int, device: Any, dtype: Any) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM))
    freqs = torch.outer(torch.arange(length, device=device).float(), inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : HEAD_DIM // 2], x[..., HEAD_DIM // 2 :]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def _run_layers(state: dict[str, torch.Tensor], hidden: torch.Tensor, causal: bool) -> torch.Tensor:
    batch, length, _ = hidden.shape
    dtype = hidden.dtype
    cos, sin = _rope_cossin(length, hidden.device, dtype)
    cos, sin = cos[None, None], sin[None, None]
    mask = torch.triu(torch.full((length, length), float("-inf"), device=hidden.device), 1) if causal else None
    for index in range(NUM_LAYERS):
        prefix = f"decoder.layers.{index}."
        normed = _rms_norm(hidden, state[prefix + "self_attention.linear_qkv.layer_norm_weight"])
        qkv = F.linear(normed, state[prefix + "self_attention.linear_qkv.weight"], state[prefix + "self_attention.linear_qkv.bias"])
        qkv = qkv.view(batch, length, N_KV, Q_PER_GROUP + 2, HEAD_DIM)
        query = qkv[..., :Q_PER_GROUP, :].reshape(batch, length, N_HEADS, HEAD_DIM).transpose(1, 2)
        key = qkv[..., Q_PER_GROUP, :].transpose(1, 2)
        value = qkv[..., Q_PER_GROUP + 1, :].transpose(1, 2)
        query, key = _apply_rope(query, cos, sin), _apply_rope(key, cos, sin)
        key = key.repeat_interleave(Q_PER_GROUP, 1)
        value = value.repeat_interleave(Q_PER_GROUP, 1)
        attention = (query.float() @ key.float().transpose(-1, -2)) / (HEAD_DIM**0.5)
        if mask is not None:
            attention = attention + mask
        output = (attention.softmax(-1).to(dtype) @ value).transpose(1, 2).reshape(batch, length, HIDDEN)
        hidden = hidden + F.linear(output, state[prefix + "self_attention.linear_proj.weight"], state[prefix + "self_attention.linear_proj.bias"])
        normed = _rms_norm(hidden, state[prefix + "mlp.linear_fc1.layer_norm_weight"])
        gate = F.linear(normed, state[prefix + "mlp.linear_fc1.weight_w"], state[prefix + "mlp.linear_fc1.bias_w"])
        up = F.linear(normed, state[prefix + "mlp.linear_fc1.weight_v"], state[prefix + "mlp.linear_fc1.bias_v"])
        hidden = hidden + F.linear(F.silu(gate) * up, state[prefix + "mlp.linear_fc2.weight"], state[prefix + "mlp.linear_fc2.bias"])
    return _rms_norm(hidden, state["decoder.final_layernorm.weight"])


def _multilayer_embed(state: dict[str, torch.Tensor], ids: torch.Tensor) -> torch.Tensor:
    embedding = state["embedding.word_embeddings.weight"]
    text_ids = ids[..., 0]
    audio_mask = (ids[..., 1:] != -1).any(dim=2)
    text_pad = text_ids == -1
    text_lookup = text_ids.masked_fill(audio_mask | text_pad, NO_USE)
    text_embedding = F.embedding(text_lookup, embedding) * ((~audio_mask) & (~text_pad)).unsqueeze(-1)
    masked = ids.masked_fill(ids == -1, NO_USE)
    audio_embedding = F.embedding(masked, embedding) * (ids != -1).unsqueeze(-1)
    return text_embedding + audio_embedding.sum(dim=2) * audio_mask.unsqueeze(-1)


def superres_expand(
    state: dict[str, torch.Tensor], text_ids: list[int], q01: torch.Tensor, device: str, top_k: int = 10
) -> torch.Tensor:
    """Expand coarse q0/q1 offset tokens into all 64 DAC codebooks."""
    text_length = len(text_ids)
    audio_length = q01.shape[1]
    full = torch.zeros(1, text_length + audio_length, NUM_Q, dtype=torch.long, device=device)
    full[0, :text_length, 0] = torch.tensor(text_ids, device=device)
    full[0, :text_length, 1:] = -1
    full[0, text_length:, :2] = q01.t().to(device)
    output_weight = state["output_layer.weight"]
    for index in range(2, NUM_Q):
        full[0, text_length - 1, 0] = TASK0_MARKER - index
        hidden = _run_layers(state, _multilayer_embed(state, full[..., :index]), causal=False)
        offset = VQ0_START + index * 1024
        logits = (hidden @ output_weight[offset : offset + 1024].to(hidden.dtype).t()).float()[0, text_length:]
        values, indices = torch.topk(logits, min(top_k, 1024), dim=-1)
        noise = torch.empty_like(values).exponential_(1.0)
        sampled = indices.gather(-1, (values.softmax(-1) / noise).argmax(-1, keepdim=True)).squeeze(-1)
        full[0, text_length:, index] = sampled + offset
    codes = full[0, text_length:, :].t().contiguous()
    for index in range(NUM_Q):
        codes[index] -= VQ0_START + index * 1024
    return codes
