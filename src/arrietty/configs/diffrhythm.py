from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.configs.music_policies import FlowOptions, flow_options, preference_training
from arrietty.config_base import ConfigError


@dataclass(slots=True)
class DiffRhythmConfig(FlowOptions):
    lyrics_column: str = "lyrics"
    style_column: str = "caption"
    reference_audio_column: str = "reference_audio_path"
    duration_seconds: float = 95.0
    sample_steps: int = 32
    guidance_scale: float = 4.0
    chunked_decode: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "DiffRhythmConfig":
        data = payload or {}
        return cls(
            **flow_options(data),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            style_column=str(data.get("style_column", "caption") or "caption"),
            reference_audio_column=str(data.get("reference_audio_column", "reference_audio_path") or "reference_audio_path"),
            duration_seconds=float(data.get("duration_seconds", 95.0)),
            sample_steps=int(data.get("sample_steps", 32)), guidance_scale=float(data.get("guidance_scale", 4.0)),
            chunked_decode=bool(data.get("chunked_decode", True)),
        )


def validate_diffrhythm_config(config: Any) -> None:
    if config.trainer.model_variant not in {"diffrhythm-1_2", "diffrhythm-1_2-full"}:
        raise ConfigError("DiffRhythm variant must be diffrhythm-1_2 or diffrhythm-1_2-full")
    if (config.dataset.manifest_csv is None and not preference_training(config)) or config.trainer.vendor_repo is None:
        raise ConfigError("DiffRhythm requires dataset.manifest_csv and the official vendor source")
    limit = 95 if config.trainer.model_variant == "diffrhythm-1_2" else 285
    if not 0 < config.diffrhythm.duration_seconds <= limit or config.dataset.max_duration > limit:
        raise ConfigError(f"DiffRhythm {config.trainer.model_variant} supports at most {limit} seconds")
    if config.diffrhythm.sample_steps <= 0 or config.diffrhythm.guidance_scale <= 0:
        raise ConfigError("DiffRhythm sampling controls must be positive")
