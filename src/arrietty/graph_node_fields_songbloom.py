from __future__ import annotations

from typing import Any


def songbloom_recipe_fields() -> list[dict[str, Any]]:
    return [
        {"key": "prompt_seconds", "label": "Prompt Seconds", "kind": "number", "section": "Prompt", "default": 10.0},
        {"key": "random_crop", "label": "Random Crop", "kind": "boolean", "section": "Prompt", "default": True},
        {"key": "lyric_processor", "label": "Lyric Processor", "kind": "select", "section": "Lyrics", "default": "checkpoint_default", "options": ["checkpoint_default", "raw", "pinyin", "phoneme"]},
        {"key": "caption_fallback", "label": "Caption Fallback", "kind": "boolean", "section": "Lyrics", "default": True},
        {"key": "metadata_fallback", "label": "Metadata Fallback", "kind": "boolean", "section": "Lyrics", "default": True},
        {"key": "sketch_method", "label": "Sketch Method", "kind": "select", "section": "Sketch", "default": "latent_hash", "options": ["latent_hash"]},
        {"key": "sketch_seed", "label": "Sketch Seed", "kind": "number", "section": "Sketch", "default": 17},
        {"key": "ar_loss_weight", "label": "AR Loss Weight", "kind": "number", "section": "Loss", "default": 1.0},
        {"key": "nar_loss_weight", "label": "NAR Loss Weight", "kind": "number", "section": "Loss", "default": 1.0},
        {"key": "cfg_dropout", "label": "CFG Dropout", "kind": "number", "section": "Dropout", "default": 0.0},
        {"key": "h_dropout", "label": "H Dropout", "kind": "number", "section": "Dropout", "default": 0.0},
        {"key": "timestep_sampler", "label": "Timestep Sampler", "kind": "select", "section": "Diffusion", "default": "uniform", "options": ["uniform", "logit_normal", "trunc_logit_normal"]},
        {"key": "lyrics_dropout", "label": "Lyrics Dropout", "kind": "number", "section": "Attributes", "default": 0.0},
        {"key": "prompt_wav_dropout", "label": "Prompt Audio Dropout", "kind": "number", "section": "Attributes", "default": 0.0},
    ]


def songbloom_timestep_fields() -> list[dict[str, Any]]:
    return [
        {"key": "timestep_sampler", "label": "Timestep Sampler", "kind": "select", "section": "Diffusion", "default": "uniform", "options": ["uniform", "logit_normal", "trunc_logit_normal"]}
    ]


def songbloom_attribute_dropout_fields() -> list[dict[str, Any]]:
    return [
        {"key": "lyrics_dropout", "label": "Lyrics Dropout", "kind": "number", "section": "Attributes", "default": 0.0},
        {"key": "prompt_wav_dropout", "label": "Prompt Audio Dropout", "kind": "number", "section": "Attributes", "default": 0.0},
    ]
