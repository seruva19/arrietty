from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


@dataclass(slots=True)
class MusicLDMConfig:
    caption_column: str = "caption"
    duration_seconds: float = 10.0
    latent_mixup_probability: float = 0.25
    mixup_beta: float = 5.0
    inference_steps: int = 100
    guidance_scale: float = 2.0
    negative_prompt: str = "low quality, noisy"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MusicLDMConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            latent_mixup_probability=float(data.get("latent_mixup_probability", 0.25)),
            mixup_beta=float(data.get("mixup_beta", 5.0)),
            inference_steps=int(data.get("inference_steps", 100)),
            guidance_scale=float(data.get("guidance_scale", 2.0)),
            negative_prompt=str(data.get("negative_prompt", "low quality, noisy")),
        )


def validate_musicldm_config(config: Any) -> None:
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("MusicLDM requires vendor source and dataset.manifest_csv")
    if config.trainer.model_variant != "ircam-reach/musicldm":
        raise ConfigError("MusicLDM currently supports ircam-reach/musicldm")
    section = config.musicldm
    if not 0 < section.duration_seconds <= 10:
        raise ConfigError("MusicLDM supports clips up to 10 seconds")
    if not 0 <= section.latent_mixup_probability <= 1 or section.mixup_beta <= 0:
        raise ConfigError("MusicLDM latent mixup controls are invalid")
    if section.inference_steps <= 0 or section.guidance_scale <= 0:
        raise ConfigError("MusicLDM sampling controls are invalid")
