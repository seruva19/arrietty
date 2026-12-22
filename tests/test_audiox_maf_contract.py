from __future__ import annotations

from copy import deepcopy

import pytest

from arrietty.audiox_maf_contract import validate_maf_config


def _published_shape() -> dict:
    return {
        "model_type": "diffusion_cond", "sample_size": 485_100,
        "sample_rate": 44_100, "audio_channels": 2, "video_fps": 5,
        "model": {
            "io_channels": 64,
            "pretransform": {"config": {"latent_dim": 64, "downsampling_ratio": 2_048}},
            "conditioning": {"cond_dim": 768, "configs": [
                {"id": "video_prompt", "type": "clip-with-sync-w-empty-feat",
                 "config": {"clip_model_name": "clip-vit-base-patch32"}},
                {"id": "text_prompt", "type": "t5",
                 "config": {"t5_model_name": "t5-base", "max_length": 128}},
                {"id": "audio_prompt", "type": "mel_spec", "config": {
                    "mel_spec_type": "mel_features", "n_fft": 1_024,
                    "hop_length": 256, "win_length": 1_024,
                    "n_mel_channels": 256, "target_sample_rate": 24_000}},
            ]},
            "diffusion": {
                "type": "dit", "gate": True, "gate_type": "MAF",
                "cross_attention_cond_ids": ["video_prompt", "text_prompt", "audio_prompt"],
                "global_cond_ids": [],
                "gate_type_config": {"num_experts_per_modality": 64,
                                     "num_heads": 24, "num_fusion_layers": 8},
                "config": {"io_channels": 64, "embed_dim": 1_536, "depth": 24,
                           "num_heads": 24, "cond_token_dim": 768,
                           "global_cond_dim": 768,
                           "transformer_type": "continuous_transformer", "video_fps": 5},
            },
        },
    }


def test_maf_published_architecture_is_accepted() -> None:
    validate_maf_config(_published_shape())


@pytest.mark.parametrize(("path", "value", "label"), [
    (("model", "diffusion", "type"), "mmdit", "diffusion"),
    (("model", "diffusion", "gate"), False, "diffusion"),
    (("model", "diffusion", "gate_type_config", "num_fusion_layers"), 7, "fusion"),
    (("model", "conditioning", "configs", 0, "type"), "clip", "branch order"),
    (("model", "conditioning", "configs", 2, "config", "target_sample_rate"), 44_100,
     "audio conditioner"),
    (("model", "diffusion", "config", "depth"), 12, "DiT"),
])
def test_maf_variant_or_conditioning_drift_fails(path: tuple, value: object, label: str) -> None:
    payload = deepcopy(_published_shape())
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=label):
        validate_maf_config(payload)
