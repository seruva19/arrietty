from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from tokenizers import Tokenizer

HEARTLIB_MAX_CODE = 8191


def _run_transformer(module: Any, hidden: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor, *, checkpoint: bool) -> torch.Tensor:
    if checkpoint and torch.is_grad_enabled():
        return activation_checkpoint(
            lambda values, input_pos, causal_mask: module(values, input_pos=input_pos, mask=causal_mask),
            hidden,
            positions,
            mask,
            use_reentrant=False,
        )
    return module(hidden, input_pos=positions, mask=mask)


def build_prompt(
    *, tokenizer: Tokenizer, gen_config: dict[str, Any], tags: str, lyrics: str, parallel_number: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    tags_text = tags.lower()
    if not tags_text.startswith("<tag>"):
        tags_text = f"<tag>{tags_text}"
    if not tags_text.endswith("</tag>"):
        tags_text = f"{tags_text}</tag>"
    tags_ids = tokenizer.encode(tags_text).ids
    if tags_ids[0] != gen_config["text_bos_id"]:
        tags_ids = [gen_config["text_bos_id"], *tags_ids]
    if tags_ids[-1] != gen_config["text_eos_id"]:
        tags_ids = [*tags_ids, gen_config["text_eos_id"]]

    lyrics_ids = tokenizer.encode(lyrics.lower()).ids
    if lyrics_ids[0] != gen_config["text_bos_id"]:
        lyrics_ids = [gen_config["text_bos_id"], *lyrics_ids]
    if lyrics_ids[-1] != gen_config["text_eos_id"]:
        lyrics_ids = [*lyrics_ids, gen_config["text_eos_id"]]

    prompt_len = len(tags_ids) + 1 + len(lyrics_ids)
    tokens = torch.zeros((prompt_len, parallel_number), dtype=torch.long)
    tokens[: len(tags_ids), -1] = torch.tensor(tags_ids, dtype=torch.long)
    tokens[len(tags_ids) + 1 :, -1] = torch.tensor(lyrics_ids, dtype=torch.long)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[:, -1] = True
    return tokens, mask, torch.zeros((512,), dtype=torch.float32), len(tags_ids)


def teacher_forcing_loss(
    model: Any,
    *,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    muq_embed: torch.Tensor,
    muq_idx: int,
    codes: torch.Tensor,
    input_codes: torch.Tensor | None = None,
    prompt_hidden: torch.Tensor | None = None,
    tokens: bool = False,
) -> torch.Tensor:
    return _teacher_forcing(model, prompt_tokens, prompt_mask, muq_embed, muq_idx, codes, input_codes, prompt_hidden, tokens)[0]


@torch.no_grad()
def teacher_forcing_predictions(
    model: Any,
    *,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    muq_embed: torch.Tensor,
    muq_idx: int,
    codes: torch.Tensor,
    prompt_hidden: torch.Tensor | None = None,
) -> torch.Tensor:
    return _teacher_forcing(model, prompt_tokens, prompt_mask, muq_embed, muq_idx, codes, None, prompt_hidden)[1]


@torch.no_grad()
def build_prompt_hidden(
    model: Any, prompt_tokens: torch.Tensor, prompt_mask: torch.Tensor, muq_embed: torch.Tensor, muq_idx: int,
) -> torch.Tensor:
    device = next(model.parameters()).device
    embeddings = model._embed_tokens(prompt_tokens.to(device).unsqueeze(0), uncond_mask=None)
    hidden = (embeddings * prompt_mask.to(device).unsqueeze(0).unsqueeze(-1)).sum(dim=2)[0]
    model_dtype = next(model.parameters()).dtype
    hidden[muq_idx] = model.muq_linear(muq_embed.to(device=device, dtype=model_dtype).unsqueeze(0))[0]
    return hidden


def _teacher_forcing(
    model: Any,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    muq_embed: torch.Tensor,
    muq_idx: int,
    codes: torch.Tensor,
    input_codes: torch.Tensor | None,
    prompt_hidden: torch.Tensor | None,
    tokens: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    audio_books = codes.shape[1]
    prompt_len = prompt_tokens.shape[0]
    source_codes = codes if input_codes is None else input_codes
    prefix = source_codes[:-1]
    audio_tokens = torch.zeros((prefix.shape[0], audio_books + 1), dtype=torch.long, device=device)
    audio_mask = torch.zeros_like(audio_tokens, dtype=torch.bool)
    if prefix.numel():
        audio_tokens[:, :audio_books] = prefix
        audio_mask[:, :audio_books] = True

    static_hidden = prompt_hidden.to(device) if prompt_hidden is not None else build_prompt_hidden(
        model, prompt_tokens, prompt_mask, muq_embed, muq_idx,
    )
    audio_embeddings = model._embed_tokens(audio_tokens.unsqueeze(0), uncond_mask=None)
    audio_hidden = (audio_embeddings * audio_mask.unsqueeze(0).unsqueeze(-1)).sum(dim=2)[0]
    hidden = torch.cat([static_hidden, audio_hidden], dim=0).unsqueeze(0)
    total_len = hidden.shape[1]
    positions = torch.arange(total_len, device=device).unsqueeze(0)
    causal_mask = torch.tril(torch.ones(total_len, total_len, dtype=torch.bool, device=device)).unsqueeze(0)
    use_checkpointing = bool(getattr(model, "_heartlib_gradient_checkpointing", False))
    hidden = _run_transformer(model.backbone, hidden, positions, causal_mask, checkpoint=use_checkpointing)
    hidden = hidden[:, prompt_len - 1 :, :]

    codebook0_logits = model.codebook0_head(hidden[0])
    losses = [F.cross_entropy(codebook0_logits, codes[:, 0], reduction="none" if tokens else "mean")]
    predictions = [codebook0_logits.argmax(dim=-1)]
    decoder_hidden = torch.cat([hidden[0].unsqueeze(1), model._embed_audio(0, source_codes[:, 0].unsqueeze(1))], dim=1)
    decoder_positions = torch.arange(decoder_hidden.shape[1], device=device).unsqueeze(0).expand(codes.shape[0], -1)
    for index in range(1, audio_books):
        decoder_mask = torch.tril(
            torch.ones(decoder_hidden.shape[1], decoder_hidden.shape[1], dtype=torch.bool, device=device)
        ).unsqueeze(0).expand(codes.shape[0], -1, -1)
        decoder_out = _run_transformer(
            model.decoder,
            model.projection(decoder_hidden),
            decoder_positions,
            decoder_mask,
            checkpoint=use_checkpointing,
        )
        logits = torch.mm(decoder_out[:, -1, :], model.audio_head[index - 1])
        losses.append(F.cross_entropy(logits, codes[:, index], reduction="none" if tokens else "mean"))
        predictions.append(logits.argmax(dim=-1))
        decoder_hidden = torch.cat([decoder_hidden, model._embed_audio(index, source_codes[:, index].unsqueeze(1))], dim=1)
        decoder_positions = torch.arange(decoder_hidden.shape[1], device=device).unsqueeze(0).expand(codes.shape[0], -1)
    loss = -torch.stack(losses, dim=1).flatten() if tokens else sum(losses) / audio_books
    return loss, torch.stack(predictions, dim=1)
