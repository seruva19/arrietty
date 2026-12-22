from arrietty.model_backends.audio_midi_family import backend_exports

globals().update(backend_exports("text2midi", "Text2midi"))

OPTIMIZATION_CAPABILITIES = {
    "frozen_int8": True,
    "frozen_nf4": True,
    "frozen_quantization_modes": ("train", "generate"),
    "transformer_block_swap_modes": ("train", "generate"),
}
