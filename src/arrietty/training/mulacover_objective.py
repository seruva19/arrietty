"""Teacher-forced MuLaCover objective reconstructed from the pinned generator.

The public MuLaCover release exposes sampling through ``generate_frame`` but no
training ``forward``.  This module preserves that exact factorisation: the
backbone predicts codebook 0 for every 80 ms frame, then the small decoder
predicts codebooks 1..7 conditioned on the ground-truth earlier codebooks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint


def _checked_inputs(
    model: Any,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    codes: torch.Tensor,
) -> tuple[int, int]:
    if prompt_tokens.ndim != 2 or prompt_mask.shape != prompt_tokens.shape:
        raise ValueError("MuLaCover prompt tokens and mask must have equal [frames, streams] shape")
    streams = int(model.config.audio_num_codebooks) + 1
    if prompt_tokens.shape[1] != streams:
        raise ValueError(f"MuLaCover prompt must contain {streams} streams")
    if codes.ndim != 2 or codes.shape[1] != int(model.config.audio_num_codebooks):
        raise ValueError(
            f"MuLaCover target tokens must have shape [frames, {model.config.audio_num_codebooks}]"
        )
    if codes.shape[0] < 1:
        raise ValueError("MuLaCover target tokens must contain at least one frame")
    if prompt_tokens.shape[0] < 1:
        raise ValueError("MuLaCover prompt must contain at least one token")
    if torch.any(codes < 0) or torch.any(codes >= int(model.config.audio_vocab_size)):
        raise ValueError("MuLaCover target token is outside the audio vocabulary")
    return int(prompt_tokens.shape[0]), int(codes.shape[0])


def _run_layer(layer: Any, hidden: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor, checkpoint: bool) -> torch.Tensor:
    if checkpoint and torch.is_grad_enabled() and not getattr(layer, "_arrietty_block_swapped", False):
        return activation_checkpoint(
            lambda values, causal, pos: layer(values, mask=causal, input_pos=pos),
            hidden,
            mask,
            positions,
            use_reentrant=False,
        )
    return layer(hidden, mask=mask, input_pos=positions)


def teacher_forcing_logits(
    model: Any,
    *,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    codes: torch.Tensor,
    pianoroll: torch.Tensor,
    drum_pianoroll: torch.Tensor,
    chord: torch.Tensor,
    context_mask: torch.Tensor,
    qwen_embedding: torch.Tensor,
    qwen_index: int,
    muq_embedding: torch.Tensor | None = None,
    muq_index: int | None = None,
    checkpoint: bool = False,
) -> list[torch.Tensor]:
    """Return eight ``[frames, vocab]`` logits tensors in generation order."""

    prompt_len, frame_count = _checked_inputs(model, prompt_tokens, prompt_mask, codes)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    prompt_tokens = prompt_tokens.to(device=device, dtype=torch.long)
    prompt_mask = prompt_mask.to(device=device, dtype=torch.bool)
    codes = codes.to(device=device, dtype=torch.long)

    # Generation predicts frame zero from the final prompt position, then appends
    # each sampled frame.  Teacher forcing therefore appends only targets[:-1].
    prefix = codes[:-1]
    audio_tokens = torch.zeros(
        (prefix.shape[0], model.config.audio_num_codebooks + 1),
        device=device,
        dtype=torch.long,
    )
    audio_mask = torch.zeros_like(audio_tokens, dtype=torch.bool)
    if prefix.numel():
        audio_tokens[:, :-1] = prefix
        audio_mask[:, :-1] = True
    tokens = torch.cat((prompt_tokens, audio_tokens), dim=0).unsqueeze(0)
    token_mask = torch.cat((prompt_mask, audio_mask), dim=0).unsqueeze(0)
    embedded = model._embed_tokens(tokens, uncond_mask=None)
    hidden = (embedded * token_mask.unsqueeze(-1)).sum(dim=2)

    if not 0 <= qwen_index < prompt_len:
        raise ValueError("MuLaCover qwen_index is outside the prompt")
    qwen = qwen_embedding.to(device=device, dtype=model.qwen_linear.weight.dtype)
    if qwen.ndim != 1 or qwen.shape[0] != model.config.qwen_dim:
        raise ValueError(f"MuLaCover style embedding must have shape [{model.config.qwen_dim}]")
    hidden[:, qwen_index] = model.qwen_linear(qwen.unsqueeze(0)).to(dtype)
    if muq_index is not None:
        if muq_embedding is None or not 0 <= muq_index < prompt_len:
            raise ValueError("MuLaCover muq embedding and a valid prompt index must be provided together")
        muq = muq_embedding.to(device=device, dtype=model.muq_linear.weight.dtype)
        if muq.ndim != 1 or muq.shape[0] != model.config.muq_dim:
            raise ValueError(f"MuLaCover MuQ embedding must have shape [{model.config.muq_dim}]")
        hidden[:, muq_index] = model.muq_linear(muq.unsqueeze(0)).to(dtype)

    positions = torch.arange(hidden.shape[1], device=device).unsqueeze(0)
    causal = torch.tril(
        torch.ones(hidden.shape[1], hidden.shape[1], dtype=torch.bool, device=device)
    ).unsqueeze(0)
    symbolic = (
        pianoroll.to(device=device, dtype=dtype).unsqueeze(0),
        drum_pianoroll.to(device=device, dtype=dtype).unsqueeze(0),
        chord.to(device=device, dtype=dtype).unsqueeze(0),
        context_mask.to(device=device, dtype=torch.bool).unsqueeze(0),
    )
    style = qwen.to(dtype).view(1, 1, -1)
    previous_context = None
    for backbone_layer, peft_layer, tag_layer in zip(
        model.backbone.layers, model.peft_layers, model.tag_mlp_layers, strict=True
    ):
        if model.config.train_tag and not isinstance(tag_layer, torch.nn.Identity):
            scale, shift = tag_layer(style)
            hidden = hidden * (1 + scale) + shift
        hidden = _run_layer(backbone_layer, hidden, causal, positions, checkpoint)
        if not isinstance(peft_layer, torch.nn.Identity):
            hidden, previous_context = peft_layer(
                hidden, *symbolic, previous_context, positions
            )
    hidden = model.backbone.norm(hidden)
    frame_hidden = hidden[:, prompt_len - 1 : prompt_len - 1 + frame_count]
    if frame_hidden.shape[1] != frame_count:
        raise RuntimeError("MuLaCover teacher-forcing alignment produced the wrong number of frames")

    logits = [model.codebook0_head(frame_hidden[0])]
    decoder_inputs = [frame_hidden[0].unsqueeze(1)]
    decoder_inputs.extend(
        model._embed_audio(book, codes[:, book].unsqueeze(1))
        for book in range(model.config.audio_num_codebooks - 1)
    )
    decoder_input = torch.cat(decoder_inputs, dim=1)
    decoder_pos = torch.arange(decoder_input.shape[1], device=device).unsqueeze(0).expand(frame_count, -1)
    decoder_mask = torch.tril(
        torch.ones(decoder_input.shape[1], decoder_input.shape[1], dtype=torch.bool, device=device)
    ).unsqueeze(0).expand(frame_count, -1, -1)
    decoder_hidden = model.decoder(
        model.projection(decoder_input), input_pos=decoder_pos, mask=decoder_mask
    ).to(dtype)
    for book in range(1, model.config.audio_num_codebooks):
        logits.append(torch.mm(decoder_hidden[:, book], model.audio_head[book - 1]))
    return logits


def teacher_forcing_loss(model: Any, *, tokens=False, **kwargs: Any) -> torch.Tensor:
    """Mean cross entropy across all frames and all eight codebooks."""

    codes = kwargs["codes"].to(device=next(model.parameters()).device, dtype=torch.long)
    logits = teacher_forcing_logits(model, **kwargs)
    if tokens:
        return -torch.stack([F.cross_entropy(x, codes[:, i], reduction="none")
                             for i, x in enumerate(logits)], dim=1).flatten()
    return torch.stack(
        [F.cross_entropy(book_logits, codes[:, book]) for book, book_logits in enumerate(logits)]
    ).mean()
