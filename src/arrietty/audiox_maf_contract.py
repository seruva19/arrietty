"""Architecture gate for the pinned AudioX-MAF release.

Source: HKUSTAudio/AudioX-MAF ``config.json`` at
ba517401eace52cf22422b72378abefc0da491d4. This rejects Base and MMDiT
configurations because they do not satisfy the MAF architecture contract.
"""

from __future__ import annotations

from typing import Any


def validate_maf_config(payload: dict[str, Any]) -> None:
    """Fail closed on architecture and conditioning fields that define MAF."""
    try:
        model = payload["model"]
        pretransform = model["pretransform"]["config"]
        conditioning = model["conditioning"]
        branches = conditioning["configs"]
        diffusion = model["diffusion"]
        gate = diffusion["gate_type_config"]
        dit = diffusion["config"]
    except (KeyError, TypeError) as exc:
        raise ValueError("AudioX-MAF config is missing architecture fields") from exc

    expected_branches = (
        ("video_prompt", "clip-with-sync-w-empty-feat"),
        ("text_prompt", "t5"),
        ("audio_prompt", "mel_spec"),
    )
    try:
        branch_order = tuple((branch["id"], branch["type"]) for branch in branches)
        video, text, audio = (branch["config"] for branch in branches)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("AudioX-MAF conditioning branches are malformed") from exc

    checks = {
        "format": payload.get("model_type") == "diffusion_cond",
        "audio": (payload.get("sample_size"), payload.get("sample_rate"),
                  payload.get("audio_channels"), payload.get("video_fps"))
                 == (485_100, 44_100, 2, 5),
        "pretransform": (model.get("io_channels"), pretransform.get("latent_dim"),
                         pretransform.get("downsampling_ratio")) == (64, 64, 2_048),
        "branch order": branch_order == expected_branches,
        "video": video.get("clip_model_name") == "clip-vit-base-patch32",
        "text": (text.get("t5_model_name"), text.get("max_length")) == ("t5-base", 128),
        "audio conditioner": (
            audio.get("mel_spec_type"), audio.get("n_fft"),
            audio.get("hop_length"), audio.get("win_length"),
            audio.get("n_mel_channels"), audio.get("target_sample_rate"),
        ) == ("mel_features", 1_024, 256, 1_024, 256, 24_000),
        "condition dimension": conditioning.get("cond_dim") == 768,
        "diffusion": (
            diffusion.get("type"), diffusion.get("gate"), diffusion.get("gate_type"),
            diffusion.get("cross_attention_cond_ids"), diffusion.get("global_cond_ids"),
        ) == ("dit", True, "MAF", ["video_prompt", "text_prompt", "audio_prompt"], []),
        "fusion": (gate.get("num_experts_per_modality"), gate.get("num_heads"),
                   gate.get("num_fusion_layers")) == (64, 24, 8),
        "DiT": (dit.get("io_channels"), dit.get("embed_dim"), dit.get("depth"),
                dit.get("num_heads"), dit.get("cond_token_dim"),
                dit.get("global_cond_dim"), dit.get("transformer_type"),
                dit.get("video_fps")) ==
               (64, 1_536, 24, 24, 768, 768, "continuous_transformer", 5),
    }
    for label, accepted in checks.items():
        if not accepted:
            raise ValueError(f"AudioX-MAF {label} differs from the pinned architecture")
