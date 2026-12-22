from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


@dataclass(slots=True)
class MustangoConfig:
    caption_column: str = "caption"
    beats_column: str = "beats"
    chords_column: str = "chords"
    chord_times_column: str = "chord_times"
    duration_seconds: float = 10.0
    inference_steps: int = 100
    guidance_scale: float = 3.0
    candidates: int = 1
    predict_controls: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MustangoConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            beats_column=str(data.get("beats_column", "beats") or "beats"),
            chords_column=str(data.get("chords_column", "chords") or "chords"),
            chord_times_column=str(data.get("chord_times_column", "chord_times") or "chord_times"),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            inference_steps=int(data.get("inference_steps", 100)),
            guidance_scale=float(data.get("guidance_scale", 3.0)),
            candidates=int(data.get("candidates", 1)),
            predict_controls=bool(data.get("predict_controls", True)),
        )


def validate_mustango_config(config: Any) -> None:
    if config.trainer.model_variant not in {"mustango", "mustango-pretrained"}:
        raise ConfigError("trainer.model_variant must be mustango or mustango-pretrained")
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("Mustango requires trainer.vendor_repo and dataset.manifest_csv")
    if config.dataset.max_duration > 10 or config.mustango.duration_seconds > 10:
        raise ConfigError("Mustango clips must be at most 10 seconds")
    if config.mustango.inference_steps <= 0 or config.mustango.guidance_scale <= 0:
        raise ConfigError("Mustango sampling controls must be positive")
    if not 1 <= config.mustango.candidates <= 8:
        raise ConfigError("mustango.candidates must be between 1 and 8")
