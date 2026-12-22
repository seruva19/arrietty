"""Differentiable YuE2 AR and NAR training objectives.

The released YuE2 acoustic helpers are inference-only.  This module reproduces
their full-sequence MoT path without caches or no-grad decorators so adapters on
the decoder layers receive gradients.
"""
from __future__ import annotations

from contextlib import contextmanager
from numbers import Integral
from typing import TYPE_CHECKING, Iterator, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from arrietty.training.yue2_kv_cache import YuE2ARCache


MUSIC_START = 151851
MUSIC_END = 151852
CODEC_OFFSET = 151853
CODEC_SIZE = 32768
LATENT_START = 184621
LATENT_END = 184622
LATENT_PAD = 184623

TIMESTEP_SAMPLERS = ("uniform", "sigmoid_normal", "beta")


def resolved_timestep_sampler(objective: str, sampler: str = "auto") -> str:
    """Resolve the modern recipe's objective-dependent flow-time sampler."""
    value = str(sampler or "auto").lower().replace("-", "_")
    aliases = {"sigmoid": "sigmoid_normal", "logit_normal": "sigmoid_normal"}
    value = aliases.get(value, value)
    if value == "auto":
        value = "sigmoid_normal" if objective == "joint" else "beta"
    if value not in TIMESTEP_SAMPLERS:
        raise ValueError(
            "timestep sampler must be auto, uniform, sigmoid_normal, or beta"
        )
    return value


def sample_timestep(
    sampler: str = "uniform",
    *,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw one physical flow time with an explicitly controllable RNG.

    ``sigmoid_normal`` is the joint AR/NAR recipe. ``beta`` is the acoustic
    recipe's Beta(2, 2) draw, clipped away from the singular endpoints.
    ``uniform`` is retained for backward compatibility with the original
    Arrietty objective.
    """
    name = resolved_timestep_sampler("acoustic", sampler)
    target_device = torch.device(device or "cpu")
    if name == "uniform":
        return torch.rand((), device=target_device, generator=generator)
    if name == "sigmoid_normal":
        return torch.randn((), device=target_device, generator=generator).sigmoid()

    # Gamma(2, 1) is the sum of two unit exponentials. The ratio of two
    # independent Gamma(2, 1) values is exactly Beta(2, 2). This spelling,
    # unlike torch.distributions.Beta.sample(), accepts a Generator.
    uniform = torch.rand(4, device=target_device, generator=generator)
    uniform = uniform.clamp_min(torch.finfo(uniform.dtype).tiny)
    gamma = -uniform.log().reshape(2, 2).sum(dim=1)
    return (gamma[0] / gamma.sum()).clamp_(0.02, 0.98)


def aligned_nar_window(
    latents: torch.Tensor,
    semantic_tokens: Sequence[int] | None,
    window_frames: int,
    *,
    generator: torch.Generator | None = None,
    offset: int | None = None,
) -> tuple[torch.Tensor, list[int] | None, int]:
    """Slice aligned acoustic latents and semantic codec tokens.

    A supplied ``offset`` makes validation windows exact. Otherwise the offset
    is drawn with ``generator`` (or PyTorch's global CPU generator), so resume
    state controls both the NAR crop and the flow noise/time draws.
    """
    if latents.ndim < 1 or not latents.shape[0]:
        raise ValueError("latents must contain at least one frame")
    if isinstance(window_frames, bool) or not isinstance(window_frames, Integral) or window_frames <= 0:
        raise ValueError("window_frames must be a positive integer")
    semantics = None if semantic_tokens is None else _ids(
        semantic_tokens, "semantic_tokens", allow_empty=True
    )
    total = int(latents.shape[0])
    if semantics is not None and len(semantics) != total:
        raise ValueError("semantic_tokens and latents must have the same frame count for windowing")
    frames = min(int(window_frames), total)
    last = total - frames
    if offset is None:
        if last:
            generator_device = getattr(generator, "device", torch.device("cpu"))
            offset = int(torch.randint(
                last + 1, (), generator=generator, device=generator_device
            ).cpu())
        else:
            offset = 0
    if isinstance(offset, bool) or not isinstance(offset, Integral) or not 0 <= offset <= last:
        raise ValueError(f"window offset must lie in [0, {last}]")
    start, stop = int(offset), int(offset) + frames
    return latents[start:stop], None if semantics is None else semantics[start:stop], start


def _ids(values: Sequence[int], name: str, *, allow_empty: bool = False) -> list[int]:
    result = list(values)
    if (not result and not allow_empty) or any(
        isinstance(value, bool) or not isinstance(value, Integral) for value in result
    ):
        raise ValueError(f"{name} must be {'a ' if not allow_empty else 'an '}sequence of integer token IDs")
    return [int(value) for value in result]


def _layers(model, hidden, cos, sin, attention_mask, ar_mask, enabled):
    backbone = _backbone(model)
    for index, layer in enumerate(backbone.layers):
        def run(x, layer=layer, index=index):
            return layer(
                x, cos, sin, None, layer_idx=index,
                attention_mask=attention_mask, ar_mask=ar_mask,
                cache_position=None,
            )
        # The block-swap runtime already recomputes the layer while it is resident
        # on the execution device, so this path avoids a nested checkpoint boundary.
        swapped = bool(getattr(layer, "_arrietty_block_swapped", False))
        hidden = checkpoint(run, hidden, use_reentrant=False) if enabled and not swapped else run(hidden)
    return backbone.norm(hidden)


def _hybrid_mask(ar_mask: torch.Tensor, nar_mask: torch.Tensor, nar_cond_end: int) -> torch.Tensor:
    """Build YuE2's causal-AR/full-NAR additive attention mask."""
    length = ar_mask.shape[1]
    ar_q, ar_k = ar_mask.unsqueeze(2), ar_mask.unsqueeze(1)
    nar_q, nar_k = nar_mask.unsqueeze(2), nar_mask.unsqueeze(1)
    causal = torch.ones(length, length, dtype=torch.bool, device=ar_mask.device).tril()
    if nar_cond_end:
        visible = torch.arange(length, device=ar_mask.device)[None, None, :] < nar_cond_end
        allowed = (ar_q & ar_k & causal) | (nar_q & visible) | (nar_q & nar_k)
    else:
        allowed = (ar_q & ar_k & causal) | (nar_q & ar_k) | (nar_q & nar_k)
    # A boolean SDPA mask uses True for visible entries.
    return allowed.unsqueeze(1)


def _backbone(model):
    """Return YuE2's transformer for either the base module or a PEFT wrapper."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


def _cached_nar_layers(model, hidden, cos, sin, prefix_kv, enabled):
    """NAR-only replay; AR positions are frozen and visible to every NAR query."""
    from yue2.modeling_yue2 import sdpa

    backbone = _backbone(model)
    for index, layer in enumerate(backbone.layers):
        def run(x, layer=layer, pair=prefix_kv[index]):
            q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), cos, sin)
            k = torch.cat((pair[0], k), dim=1).transpose(1, 2)
            v = torch.cat((pair[1], v), dim=1).transpose(1, 2)
            out = sdpa(q.transpose(1, 2), k, v)
            out = out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
            x = x + layer.nar_self_attn.o_proj(out)
            return x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
        swapped = bool(getattr(layer, "_arrietty_block_swapped", False))
        hidden = checkpoint(run, hidden, use_reentrant=False) if enabled and not swapped else run(hidden)
    return backbone.norm(hidden)


def acoustic_loss(
    model,
    prefix_ids: list[int],
    latents: torch.Tensor,
    semantic_tokens: list[int] | None,
    gradient_checkpointing: bool = True,
    noise: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    *,
    timestep_sampler: str = "uniform",
    window_frames: int | None = None,
    generator: torch.Generator | None = None,
    window_offset: int | None = None,
    kv_cache: YuE2ARCache | None = None,
) -> torch.Tensor:
    """Flow-matching MSE from clean VAE latents (t=0) to noise (t=1)."""
    prefix = _ids(prefix_ids, "prefix_ids")
    if prefix[-1] != MUSIC_START:
        raise ValueError("prefix_ids must include MUSIC_START as its final token")
    if latents.ndim != 2 or latents.shape[1] != 64 or not latents.shape[0]:
        raise ValueError("latents must have shape [T, 64] with T > 0")
    if not latents.is_floating_point() or not torch.isfinite(latents).all():
        raise ValueError("latents must be finite floating-point values")

    semantics = None if semantic_tokens is None else _ids(
        semantic_tokens, "semantic_tokens", allow_empty=True
    )
    if semantics is not None and any(value < 0 or value >= CODEC_SIZE for value in semantics):
        raise ValueError("semantic_tokens must be in the unshifted codec vocabulary")
    if window_frames is not None:
        latents, semantics, _ = aligned_nar_window(
            latents, semantics, window_frames, generator=generator, offset=window_offset
        )
    ar = prefix.copy()
    nar_cond_end = len(ar) if semantics is None else 0
    if semantics is not None:
        ar.extend(value + CODEC_OFFSET for value in semantics)
        ar.append(MUSIC_END)

    weight = next(model.vae2llm.parameters())
    device, dtype = weight.device, weight.dtype
    clean = latents.to(device=device, dtype=dtype)
    if noise is None:
        noise_value = torch.randn(
            clean.shape, device=device, dtype=dtype, generator=generator
        )
    else:
        if noise.shape != latents.shape or not torch.isfinite(noise).all():
            raise ValueError("noise must be finite and match latents")
        noise_value = noise.to(device=device, dtype=dtype)
    if t is None:
        time = sample_timestep(
            timestep_sampler, device=device, generator=generator
        ).to(dtype=torch.float32)
    else:
        if not torch.is_tensor(t) or t.numel() != 1 or not torch.isfinite(t).all():
            raise ValueError("t must be a finite scalar tensor")
        time = t.to(device=device, dtype=torch.float32).reshape(())
    if bool((time < 0) | (time > 1)):
        raise ValueError("t must lie in [0, 1]")

    frames = clean.shape[0]
    token_values = ar + [LATENT_START] + [LATENT_PAD] * frames + [LATENT_END]
    if len(token_values) > model.config.max_position_embeddings:
        raise ValueError("training example exceeds the model context")
    tokens = torch.tensor([token_values], dtype=torch.long, device=device)
    ar_length, nar_length = len(ar), frames + 2
    ar_mask = torch.arange(tokens.shape[1], device=device)[None, :] < ar_length
    nar_mask = ~ar_mask

    state = clean * (1.0 - time.to(dtype)) + noise_value * time.to(dtype)
    bounded_state = F.pad(state, (0, 0, 1, 1))
    hidden_nar = model.vae2llm(bounded_state[None])
    shift = float(model.config.timestep_shift)
    shifted = shift * time / (1.0 + (shift - 1.0) * time)
    hidden_nar = hidden_nar + model.time_embedder(shifted.expand(nar_length))[None]
    local_pos = torch.arange(nar_length, device=device).clamp(
        max=model.config.max_latent_frames - 1
    )
    hidden_nar = hidden_nar + model.latent_pos_embed(local_pos)[None]

    backbone = _backbone(model)
    positions = torch.arange(tokens.shape[1], device=device)[None]
    cos, sin = backbone.rotary_emb(positions)
    if kv_cache is None:
        hidden = backbone.embed_tokens(tokens)
        nar_indices = torch.arange(ar_length, tokens.shape[1], device=device)
        hidden = hidden.index_copy(1, nar_indices, hidden_nar)
        mask = _hybrid_mask(ar_mask, nar_mask, nar_cond_end)
        hidden = _layers(model, hidden, cos, sin, mask, ar_mask, gradient_checkpointing)
        selected = hidden[:, ar_length + 1:ar_length + 1 + frames]
    else:
        prefix_kv = kv_cache.get_or_create(model, ar)
        hidden = _cached_nar_layers(
            model, hidden_nar, cos[:, ar_length:], sin[:, ar_length:],
            prefix_kv, gradient_checkpointing,
        )
        selected = hidden[:, 1:1 + frames]
    prediction = model.llm2vae(selected)[0]
    return F.mse_loss(prediction.float(), (noise_value - clean).float())


def _semantic_hidden_targets(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    gradient_checkpointing: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or labels.shape != input_ids.shape:
        raise ValueError("input_ids and labels must have matching shape [1, S]")
    if input_ids.shape[1] < 2:
        raise ValueError("semantic training requires at least two tokens")
    if input_ids.shape[1] > model.config.max_position_embeddings:
        raise ValueError("semantic training example exceeds the model context")
    device = next(model.parameters()).device
    ids = input_ids.to(device=device, dtype=torch.long)
    targets = labels.to(device=device, dtype=torch.long)[:, 1:]
    supervised = targets[0] != -100
    if not bool(supervised.any()):
        raise ValueError("labels contain no supervised next-token positions")
    positions = torch.arange(ids.shape[1], device=device)[None]
    backbone = _backbone(model)
    hidden = backbone.embed_tokens(ids)
    cos, sin = backbone.rotary_emb(positions)
    hidden = _layers(model, hidden, cos, sin, None, None, gradient_checkpointing)
    selected = hidden[:, :-1][0, supervised]
    selected_targets = targets[0, supervised]
    return selected, selected_targets


def joint_ce_kl(
    adapted_logits: torch.Tensor,
    targets: torch.Tensor,
    base_logits: torch.Tensor,
    *,
    reduction: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return supervised CE and forward KL(base || adapted).

    The base distribution is detached by construction: this regularizer anchors
    the adapter without spending gradients on the frozen teacher.
    """
    if adapted_logits.shape != base_logits.shape or adapted_logits.ndim != 2:
        raise ValueError("base_logits and adapted_logits must have matching shape [N, V]")
    if targets.ndim != 1 or targets.shape[0] != adapted_logits.shape[0]:
        raise ValueError("targets must have shape [N]")
    if reduction not in {"mean", "sum"}:
        raise ValueError("reduction must be mean or sum")
    logits = adapted_logits.float()
    base_logp = base_logits.detach().float().log_softmax(-1)
    ce = F.cross_entropy(logits, targets, reduction="sum")
    kl = F.kl_div(
        logits.log_softmax(-1), base_logp, reduction="sum", log_target=True
    )
    if reduction == "mean":
        ce, kl = ce / targets.numel(), kl / targets.numel()
    return ce, kl


@contextmanager
def adapters_disabled(model) -> Iterator[None]:
    """Temporarily disable injected PEFT adapter layers on a YuE2 base model."""
    layers: list[tuple[object, bool]] = []
    for module in model.modules():
        toggle = getattr(module, "enable_adapters", None)
        disabled = getattr(module, "disable_adapters", None)
        if callable(toggle) and isinstance(disabled, bool):
            layers.append((module, disabled))
            toggle(False)
    from arrietty.training.peft_native import adapters_disabled as disable_native

    try:
        with disable_native(model):
            yield
    finally:
        for module, was_disabled in layers:
            module.enable_adapters(not was_disabled)


def joint_semantic_loss(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    gradient_checkpointing: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked token CE plus forward KL from the frozen base to the adapter."""
    with torch.no_grad(), adapters_disabled(model):
        base, base_targets = _semantic_hidden_targets(model, input_ids, labels, False)
        base = base.detach()
    adapted, targets = _semantic_hidden_targets(
        model, input_ids, labels, gradient_checkpointing
    )
    if not torch.equal(targets, base_targets):
        raise RuntimeError("base and adapted semantic targets differ")

    ce_total = adapted.new_zeros((), dtype=torch.float32)
    kl_total = adapted.new_zeros((), dtype=torch.float32)
    for start in range(0, adapted.shape[0], 1024):
        end = min(start + 1024, adapted.shape[0])
        chunk = adapted[start:end]
        base_chunk = base[start:end]
        chunk_targets = targets[start:end]

        def projected_losses(values, base_values, chunk_targets=chunk_targets):
            return joint_ce_kl(
                model.lm_head(values), chunk_targets,
                model.lm_head(base_values), reduction="sum",
            )

        ce, kl = checkpoint(
            projected_losses, chunk, base_chunk, use_reentrant=False
        ) if gradient_checkpointing else projected_losses(chunk, base_chunk)
        ce_total, kl_total = ce_total + ce, kl_total + kl
    return ce_total / targets.numel(), kl_total / targets.numel()


def semantic_loss(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    gradient_checkpointing: bool = True,
    *, tokens: bool = False,
) -> torch.Tensor:
    """Masked next-token CE, projecting only supervised positions."""
    selected, selected_targets = _semantic_hidden_targets(
        model, input_ids, labels, gradient_checkpointing
    )
    # Chunking avoids one giant logits tensor. With checkpointing, logits are
    # also recomputed during backward rather than retained for every chunk.
    chunks = []
    for start in range(0, selected.shape[0], 1024):
        end = min(start + 1024, selected.shape[0])
        chunk, chunk_targets = selected[start:end], selected_targets[start:end]
        def projected_ce(values, chunk_targets=chunk_targets):
            return F.cross_entropy(
                model.lm_head(values).float(), chunk_targets, reduction="none" if tokens else "sum"
            )
        chunk_loss = checkpoint(projected_ce, chunk, use_reentrant=False) \
            if gradient_checkpointing else projected_ce(chunk)
        chunks.append(chunk_loss)
    return -torch.cat(chunks) if tokens else sum(chunks) / selected.shape[0]
