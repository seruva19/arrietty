from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.configs.music_policies import HostPreparation, host_options
from arrietty.config_base import ConfigError


@dataclass(slots=True)
class StableAudioOpenConfig(HostPreparation):
    caption_column: str = "caption"
    duration_seconds: float = 30.0
    inference_steps: int = 100
    guidance_scale: float = 7.0
    sigma_min: float = 0.3
    sigma_max: float = 500.0
    sampler_type: str = "dpmpp-3m-sde"
    base_precision: str = "bf16"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "StableAudioOpenConfig":
        data = payload or {}
        return cls(
            **host_options(data),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            duration_seconds=float(data.get("duration_seconds", 30.0)),
            inference_steps=int(data.get("inference_steps", 100)),
            guidance_scale=float(data.get("guidance_scale", 7.0)),
            sigma_min=float(data.get("sigma_min", 0.3)),
            sigma_max=float(data.get("sigma_max", 500.0)),
            sampler_type=str(data.get("sampler_type", "dpmpp-3m-sde") or "dpmpp-3m-sde"),
            base_precision=str(data.get("base_precision", "bf16") or "bf16"),
        )


def validate_stable_audio_open_config(config: Any) -> None:
    if config.trainer.model_variant != "stabilityai/stable-audio-open-1.0":
        raise ConfigError("Stable Audio Open currently supports stabilityai/stable-audio-open-1.0")
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("Stable Audio Open requires vendor source and dataset.manifest_csv")
    section = config.stable_audio_open
    if config.dataset.max_duration > 47 or not 0 < section.duration_seconds <= 47:
        raise ConfigError("Stable Audio Open supports clips up to 47 seconds")
    if section.inference_steps <= 0 or section.guidance_scale <= 0 or section.sigma_min <= 0 or section.sigma_max <= section.sigma_min:
        raise ConfigError("Stable Audio Open sampling controls are invalid")
    if section.base_precision not in {"bf16", "bfloat16", "fp16", "float16"}:
        raise ConfigError("Stable Audio Open base_precision must be bf16 or fp16")
