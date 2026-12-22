from __future__ import annotations

from typing import Literal, overload

import torch
from transformers.cache_utils import DynamicCache

from arrietty.training.music3_core.conditioning_model import (
    AR_CFG_SCALE,
    AR_TOP_K,
    AUDIO_CFG,
    AUDIO_END,
    AUDIO_OFFSET,
    SEMANTIC_VOCAB,
    build_prompt,
    derive_seed,
    sample_token,
)


@overload
def generate_conditioning(
    language_model, decoder, tokenizer, caption: str, lyrics: str, frames: int,
    seed: int = 0, cfg_scale: float = AR_CFG_SCALE, top_k: int = AR_TOP_K,
    *, return_codes: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def generate_conditioning(
    language_model, decoder, tokenizer, caption: str, lyrics: str, frames: int,
    seed: int = 0, cfg_scale: float = AR_CFG_SCALE, top_k: int = AR_TOP_K,
    *, return_codes: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


def _stack_emitted(
    features: list[torch.Tensor], codes: list[torch.Tensor], *, return_codes: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if not features:
        raise RuntimeError("The conditioning stage produced no audio frames")
    conditioning = torch.stack(features)
    if return_codes:
        return conditioning, torch.stack(codes).to(dtype=torch.long, device="cpu")
    return conditioning


@torch.inference_mode()
def generate_conditioning(
    language_model,
    decoder,
    tokenizer,
    caption: str,
    lyrics: str,
    frames: int,
    seed: int = 0,
    cfg_scale: float = AR_CFG_SCALE,
    top_k: int = AR_TOP_K,
    *,
    return_codes: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    device = language_model.device
    ids = tokenizer(build_prompt(caption, lyrics), return_tensors="pt").input_ids.to(device)
    unconditional = ids.clone()
    unconditional[:, 1:-2] = AUDIO_CFG
    ids = torch.cat((ids, unconditional))
    prompt_embeds = language_model.model.embed_tokens(ids).to(language_model.dtype)
    prompt_length = ids.shape[1]
    cache = DynamicCache()
    causal_mask = torch.full(
        (prompt_length, prompt_length), torch.finfo(prompt_embeds.dtype).min / 4,
        device=device, dtype=prompt_embeds.dtype,
    ).triu_(1)[None, None].expand(ids.shape[0], 1, prompt_length, prompt_length)
    output = language_model.model(
        inputs_embeds=prompt_embeds, attention_mask=causal_mask, past_key_values=cache,
        cache_position=torch.arange(prompt_length, device=device), use_cache=True,
    )
    hidden, cache = output.last_hidden_state[:, -1], output.past_key_values
    generator = torch.Generator(device=device).manual_seed(derive_seed(seed, "conditioning"))
    result: list[torch.Tensor] = []
    emitted_codes: list[torch.Tensor] = []
    offsets = torch.arange(7, device=device) * 1024
    for frame_index in range(frames + 1):
        logits = language_model.lm_head(hidden).float()
        logits = torch.cat((logits[..., AUDIO_END:AUDIO_END + 1], logits[..., AUDIO_OFFSET:AUDIO_OFFSET + SEMANTIC_VOCAB]), dim=-1)
        conditional, unconditional = logits[:1], logits[1:]
        guided = unconditional + cfg_scale * (conditional - unconditional)
        threshold = torch.topk(conditional, top_k, dim=-1).values[..., -1, None]
        token = sample_token(guided.masked_fill(conditional < threshold, -torch.inf), generator, top_k)
        if token.item() == 0:
            break
        semantic = (token - 1).repeat(2)
        sequence = [decoder.projection(hidden).unsqueeze(1)]
        sequence.append(decoder.projection(language_model.model.embed_tokens(semantic + AUDIO_OFFSET)).unsqueeze(1))
        codes, depth_hidden = [semantic], []
        for index in range(1, 8):
            local = decoder(torch.cat(sequence, dim=1))[:, -1]
            depth_hidden.append(local[:1])
            local_logits = decoder.audio_heads[index - 1](local).float()
            code = sample_token(local_logits[1:] + cfg_scale * (local_logits[:1] - local_logits[1:]), generator, top_k).repeat(2)
            codes.append(code)
            if index < 7:
                sequence.append(decoder.projection(decoder.audio_embeddings(code + (index - 1) * 1024)).unsqueeze(1))
        frame_codes = torch.stack(codes, dim=1)
        if frame_index:
            result.append(torch.cat((hidden[:1], torch.cat(depth_hidden, dim=-1)), dim=-1)[0].cpu())
            if return_codes:
                emitted_codes.append(frame_codes[0].to(device="cpu", dtype=torch.long))
        feedback = language_model.model.embed_tokens(frame_codes[:, :1] + AUDIO_OFFSET)
        feedback += decoder.audio_embeddings(frame_codes[:, 1:] + offsets).sum(dim=1, keepdim=True)
        output = language_model.model(
            inputs_embeds=feedback * (8 ** -0.5), past_key_values=cache,
            cache_position=torch.tensor([prompt_length + frame_index], device=device), use_cache=True,
        )
        hidden, cache = output.last_hidden_state[:, -1], output.past_key_values
        if len(result) >= frames:
            break
    return _stack_emitted(result, emitted_codes, return_codes=return_codes)
