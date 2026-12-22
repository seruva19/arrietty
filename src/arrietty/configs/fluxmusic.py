from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


def require_fluxmusic_weights(variant: str) -> None:
    if variant == "biggiant":
        raise ConfigError(
            "FluxMusic biggiant is unavailable: the pinned upstream release has no matching "
            "biggiant checkpoint. musicflow_g.pt belongs to the different Giant architecture "
            "and cannot be used for biggiant."
        )


@dataclass(slots=True)
class FluxMusicConfig:
    caption_column: str = "caption"
    duration_seconds: float = 10.0
    sample_steps: int = 50
    guidance_scale: float = 7.0
    negative_prompt: str = "low quality, gentle"
    candidates: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "FluxMusicConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            sample_steps=int(data.get("sample_steps", 50)),
            guidance_scale=float(data.get("guidance_scale", 7.0)),
            negative_prompt=str(data.get("negative_prompt", "low quality, gentle")),
            candidates=int(data.get("candidates", 1)),
        )


def validate_fluxmusic_config(config: Any) -> None:
    variants = {"small", "base", "large", "biggiant", "giant_full"}
    if config.trainer.model_variant not in variants:
        raise ConfigError("trainer.model_variant must be a supported FluxMusic size")
    require_fluxmusic_weights(config.trainer.model_variant)
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("FluxMusic requires trainer.vendor_repo and dataset.manifest_csv")
    if config.dataset.max_duration > 10 or config.fluxmusic.duration_seconds > 10:
        raise ConfigError("FluxMusic clips must be at most 10 seconds")
    if config.fluxmusic.sample_steps <= 0 or config.fluxmusic.guidance_scale <= 0:
        raise ConfigError("FluxMusic sampling controls must be positive")
    if not 1 <= config.fluxmusic.candidates <= 8:
        raise ConfigError("fluxmusic.candidates must be between 1 and 8")
