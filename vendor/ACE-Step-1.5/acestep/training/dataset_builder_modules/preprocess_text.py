import torch

from acestep.constants import DEFAULT_DIT_INSTRUCTION, SFT_GEN_PROMPT

from .models import AudioSample
from .preprocess_utils import build_metas_str


def build_text_prompt(sample: AudioSample, tag_position: str, use_genre: bool) -> str:
    """Build the text prompt for the text encoder."""
    caption = sample.get_training_prompt(tag_position, use_genre=use_genre)
    metas_str = build_metas_str(sample)
    return SFT_GEN_PROMPT.format(DEFAULT_DIT_INSTRUCTION, caption, metas_str)


def tokenize_text(text_tokenizer, text_prompt: str):
    '''Prepare the same CPU tokenizer inputs used by encode_text.'''
    kwargs = {
        'padding': 'max_length', 'max_length': 256,
        'truncation': True, 'return_tensors': 'pt',
    }
    text_inputs = text_tokenizer(text_prompt, **kwargs)
    return kwargs, text_inputs.input_ids, text_inputs.attention_mask


def encode_text(text_encoder, text_tokenizer, text_prompt: str, device, dtype, token_observer=None):
    """Encode caption/genre prompt into text hidden states."""
    kwargs, input_ids, attention_mask = tokenize_text(text_tokenizer, text_prompt)
    guard = None
    if token_observer is not None:
        input_ids, attention_mask, guard = token_observer(
            'text', text_prompt, kwargs, input_ids, attention_mask
        )
    text_input_ids = input_ids.to(device)
    text_attention_mask = attention_mask.to(device).to(dtype)

    text_dev = next(text_encoder.parameters()).device
    if text_input_ids.device != text_dev:
        text_input_ids = text_input_ids.to(text_dev)
        text_attention_mask = text_attention_mask.to(text_dev)

    if guard is not None:
        guard.watch(text_input_ids, text_attention_mask)
    try:
        with torch.no_grad():
            text_outputs = text_encoder(text_input_ids)
            text_hidden_states = text_outputs.last_hidden_state.to(dtype)
    finally:
        if guard is not None:
            guard.assert_unchanged()

    return text_hidden_states, text_attention_mask
