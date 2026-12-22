from __future__ import annotations

import inspect
from typing import Any

_ACCEPTS: dict[tuple[type, str], bool] = {}


def install_musecontrol_transformer_compat() -> None:
    from diffusers import StableAudioDiTModel
    from diffusers.models.transformers.stable_audio_transformer import StableAudioDiTBlock

    if getattr(StableAudioDiTModel.forward, "_musecontrol_condition_compat", False):
        return
    _model_forward._musecontrol_condition_compat = True
    StableAudioDiTBlock.forward = _block_forward
    StableAudioDiTModel.forward = _model_forward


def _accepts(processor: Any, name: str) -> bool:
    key = (type(processor), name)
    if key not in _ACCEPTS:
        _ACCEPTS[key] = name in inspect.signature(type(processor).__call__).parameters
    return _ACCEPTS[key]


def _block_forward(
    block: Any,
    hidden_states: Any,
    attention_mask: Any = None,
    encoder_hidden_states: Any = None,
    encoder_hidden_states_con: Any = None,
    encoder_attention_mask: Any = None,
    rotary_embedding: Any = None,
    encoder_hidden_states_audio: Any = None,
) -> Any:
    residual = hidden_states
    hidden_states = block.attn1(
        block.norm1(hidden_states), attention_mask=attention_mask, rotary_emb=rotary_embedding
    ) + residual
    residual = hidden_states
    extra: dict[str, Any] = {}
    processor = block.attn2.processor
    # SongEcho's FiLM processors modulate the un-normalised stream after self-attention, which the
    # authors' diffusers fork passes as `hidden_states_original`; stock processors never see it.
    if _accepts(processor, "hidden_states_original"):
        extra["hidden_states_original"] = hidden_states
    if encoder_hidden_states_audio is not None and _accepts(processor, "encoder_hidden_states_audio"):
        extra["encoder_hidden_states_audio"] = encoder_hidden_states_audio
    hidden_states = block.attn2(
        block.norm2(hidden_states),
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_con=encoder_hidden_states_con,
        attention_mask=encoder_attention_mask,
        **extra,
    ) + residual
    return block.ff(block.norm3(hidden_states)) + hidden_states


def _model_forward(
    model: Any,
    hidden_states: Any,
    timestep: Any = None,
    encoder_hidden_states: Any = None,
    encoder_hidden_states_con: Any = None,
    global_hidden_states: Any = None,
    rotary_embedding: Any = None,
    return_dict: bool = True,
    attention_mask: Any = None,
    encoder_attention_mask: Any = None,
    encoder_hidden_states_audio: Any = None,
) -> Any:
    import torch
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    cross_states = model.cross_attention_proj(encoder_hidden_states)
    global_states = model.global_proj(global_hidden_states)
    time_states = model.timestep_proj(model.time_proj(timestep.to(model.dtype)))
    global_states = global_states + time_states.unsqueeze(1)
    hidden_states = model.preprocess_conv(hidden_states) + hidden_states
    hidden_states = model.proj_in(hidden_states.transpose(1, 2))
    hidden_states = torch.cat([global_states, hidden_states], dim=-2)
    if attention_mask is not None:
        prefix = torch.ones((hidden_states.shape[0], 1), device=hidden_states.device, dtype=torch.bool)
        attention_mask = torch.cat([prefix, attention_mask], dim=-1)
    for block in model.transformer_blocks:
        if torch.is_grad_enabled() and model.gradient_checkpointing:
            hidden_states = model._gradient_checkpointing_func(
                block, hidden_states, attention_mask, cross_states,
                encoder_hidden_states_con, encoder_attention_mask, rotary_embedding, encoder_hidden_states_audio,
            )
        else:
            hidden_states = block(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=cross_states,
                encoder_hidden_states_con=encoder_hidden_states_con,
                encoder_attention_mask=encoder_attention_mask,
                rotary_embedding=rotary_embedding,
                encoder_hidden_states_audio=encoder_hidden_states_audio,
            )
    hidden_states = model.proj_out(hidden_states)
    hidden_states = hidden_states.transpose(1, 2)[:, :, 1:]
    hidden_states = model.postprocess_conv(hidden_states) + hidden_states
    if not return_dict:
        return (hidden_states,)
    return Transformer2DModelOutput(sample=hidden_states)
