from arrietty.model_backends.audio_midi_family import backend_exports

globals().update(backend_exports('mert_v2', 'MERT-v2-FullSong'))

OPTIMIZATION_CAPABILITIES = {
    'frozen_int8': True, 'frozen_nf4': True, 'frozen_quantization_modes': ('train', 'generate'),
    'transformer_block_swap_modes': ('train', 'generate'),
}
