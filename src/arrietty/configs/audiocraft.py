from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


@dataclass(slots=True)
class AudioCraftConfig:
    caption_column: str = "caption"
    reference_audio_column: str = "reference_audio_path"
    reference_audio: str = ""
    chords_column: str = "chords"
    drums_audio_column: str = "drums_audio_path"
    chords: str = "[]"
    drums_audio: str = ""
    duration_seconds: float = 10.0
    temperature: float = 1.0
    top_k: int = 250
    top_p: float = 0.0
    guidance_scale: float = 3.0
    style_excerpt_seconds: float = 3.0
    style_quantizers: int = 3
    decoding_steps: str = "20,10,10,10"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "AudioCraftConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            reference_audio_column=str(data.get("reference_audio_column", "reference_audio_path") or "reference_audio_path"),
            reference_audio=str(data.get("reference_audio", "") or ""),
            chords_column=str(data.get("chords_column", "chords") or "chords"),
            drums_audio_column=str(data.get("drums_audio_column", "drums_audio_path") or "drums_audio_path"),
            chords=str(data.get("chords", "[]") or "[]"), drums_audio=str(data.get("drums_audio", "") or ""),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            temperature=float(data.get("temperature", 1.0)), top_k=int(data.get("top_k", 250)),
            top_p=float(data.get("top_p", 0.0)), guidance_scale=float(data.get("guidance_scale", 3.0)),
            style_excerpt_seconds=float(data.get("style_excerpt_seconds", 3.0)),
            style_quantizers=int(data.get("style_quantizers", 3)),
            decoding_steps=str(data.get("decoding_steps", "20,10,10,10") or "20,10,10,10"),
        )


def validate_audiocraft_config(config: Any) -> None:
    variants = {
        "jasco": {"jasco-chords-drums-400M", "jasco-chords-drums-1B"},
        "magnet": {"magnet-small-10secs", "magnet-medium-10secs", "magnet-small-30secs", "magnet-medium-30secs"},
        "musicgen_style": {"musicgen-style"},
        "audiogen": {"audiogen-medium"},
    }
    backend = config.trainer.backend
    if config.trainer.model_variant not in variants[backend]:
        raise ConfigError(f"trainer.model_variant is not supported for {backend}")
    from arrietty.configs.music_policies import preference_training
    if config.dataset.manifest_csv is None and not preference_training(config):
        raise ConfigError(f"{backend} requires dataset.manifest_csv")
    if config.trainer.vendor_repo is None:
        raise ConfigError(f"{backend} requires the official AudioCraft source")
    section = config.audiocraft
    limit = 10 if backend in {"jasco", "audiogen"} or (
        backend == "magnet" and config.trainer.model_variant.endswith("-10secs")
    ) else 30
    if config.dataset.max_duration > limit or not 0 < section.duration_seconds <= limit:
        raise ConfigError(f"{backend} duration must be between 0 and {limit} seconds")
    if section.temperature <= 0 or section.guidance_scale <= 0 or section.top_k < 0:
        raise ConfigError("AudioCraft sampling controls are invalid")
    if not 1 <= section.style_quantizers <= 6 or not 1.5 <= section.style_excerpt_seconds <= 4.5:
        raise ConfigError("MusicGen Style requires 1-6 quantizers and a 1.5-4.5 second excerpt")
    try:
        steps = [int(value) for value in section.decoding_steps.split(",")]
    except ValueError as exc:
        raise ConfigError("audiocraft.decoding_steps must be comma-separated integers") from exc
    if len(steps) != 4 or any(value <= 0 for value in steps):
        raise ConfigError("audiocraft.decoding_steps must contain four positive values")
