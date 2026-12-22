from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


@dataclass(slots=True)
class MuseControlConfig:
    caption_column: str = "caption"
    reference_audio_column: str = "reference_audio_path"
    condition_types: tuple[str, ...] = ("melody",)
    stereo_melody: bool = False
    audio_mask_start_seconds: float = 0.0
    audio_mask_end_seconds: float = 47.0
    attribute_mask_start_seconds: float = 0.0
    attribute_mask_end_seconds: float = 0.0
    guidance_text: float = 7.0
    guidance_control: float = 1.5
    guidance_audio: float = 1.0
    denoise_steps: int = 50

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MuseControlConfig":
        data = payload or {}; raw = data.get("condition_types", ["melody"])
        types = tuple(part.strip() for part in (raw.split(",") if isinstance(raw, str) else raw) if str(part).strip())
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            reference_audio_column=str(data.get("reference_audio_column", "reference_audio_path") or "reference_audio_path"),
            condition_types=types or ("melody",), stereo_melody=bool(data.get("stereo_melody", False)),
            audio_mask_start_seconds=float(data.get("audio_mask_start_seconds", 0)), audio_mask_end_seconds=float(data.get("audio_mask_end_seconds", 47)),
            attribute_mask_start_seconds=float(data.get("attribute_mask_start_seconds", 0)), attribute_mask_end_seconds=float(data.get("attribute_mask_end_seconds", 0)),
            guidance_text=float(data.get("guidance_text", 7)), guidance_control=float(data.get("guidance_control", 1.5)),
            guidance_audio=float(data.get("guidance_audio", 1)), denoise_steps=int(data.get("denoise_steps", 50)),
        )


def validate_musecontrol_config(config: Any) -> None:
    if config.trainer.model_variant != "musecontrollite-stable-audio-open-1.0":
        raise ConfigError("MuseControlLite requires its Stable Audio Open 1.0 base")
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("MuseControlLite requires official source and dataset.manifest_csv")
    allowed = {"melody", "rhythm", "dynamics", "audio"}
    if not set(config.musecontrol.condition_types) <= allowed:
        raise ConfigError("MuseControlLite conditions must be melody, rhythm, dynamics, or audio")
    if config.musecontrol.stereo_melody and set(config.musecontrol.condition_types) != {"melody"}:
        raise ConfigError("Stereo melody uses the specialized melody-only trainer")
    if config.dataset.max_duration > 47 or config.musecontrol.denoise_steps <= 0:
        raise ConfigError("MuseControlLite supports at most 47 seconds and positive denoise steps")
