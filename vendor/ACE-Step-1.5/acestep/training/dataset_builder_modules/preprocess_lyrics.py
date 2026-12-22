import torch


def tokenize_lyrics(text_tokenizer, lyrics: str):
    '''Prepare the same CPU tokenizer inputs used by encode_lyrics.'''
    kwargs = {
        'padding': 'max_length', 'max_length': 512,
        'truncation': True, 'return_tensors': 'pt',
    }
    lyric_inputs = text_tokenizer(lyrics, **kwargs)
    return kwargs, lyric_inputs.input_ids, lyric_inputs.attention_mask


def encode_lyrics(text_encoder, text_tokenizer, lyrics: str, device, dtype, token_observer=None):
    """Encode lyrics into hidden states."""
    kwargs, input_ids, attention_mask = tokenize_lyrics(text_tokenizer, lyrics)
    guard = None
    if token_observer is not None:
        input_ids, attention_mask, guard = token_observer(
            'lyrics', lyrics, kwargs, input_ids, attention_mask
        )
    lyric_input_ids = input_ids.to(device)
    lyric_attention_mask = attention_mask.to(device).to(dtype)

    # Align tensor residency to the actual text encoder device to avoid
    # CPU/CUDA mismatch in embedding/index_select calls.
    text_dev = next(text_encoder.parameters()).device
    if lyric_input_ids.device != text_dev:
        lyric_input_ids = lyric_input_ids.to(text_dev)
        lyric_attention_mask = lyric_attention_mask.to(text_dev)

    if guard is not None:
        guard.watch(lyric_input_ids, lyric_attention_mask)
    try:
        with torch.no_grad():
            lyric_hidden_states = text_encoder.embed_tokens(lyric_input_ids).to(dtype)
    finally:
        if guard is not None:
            guard.assert_unchanged()

    return lyric_hidden_states, lyric_attention_mask
