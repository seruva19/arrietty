"""Preserve legacy behavior when enabling previously ignored controls."""

from __future__ import annotations

from arrietty.configs.music_captioning import MODELS as CAPTION_BACKENDS


def gradient_checkpointing_default(backend: str) -> bool:
    # These runtimes historically ignored the generic flag. Newly connected
    # checkpointing must not activate merely because an old config omitted it.
    return backend not in CAPTION_BACKENDS and backend not in {
        "audiogen", "jasco", "magnet", "musicgen_style", "diffrhythm", "fluxmusic",
        "music_transformer", "notagen", "rave", "seedvc", "stable_audio_open",
        "audiox", "diffrhythm2", "funmusic", "giantmusic", "lumina_t2music", "musemorphose", "musicon_gen",
        "orpheus", "sonicmaster", "versband", "yingmusic_singer",
    }
