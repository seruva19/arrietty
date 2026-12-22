"""Configuration for Magenta RealTime conditioning and streaming."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("mrt2_small", "mrt2_base", "mrt3_base")
ENGINES = ("auto", "jax", "mlx", "mock")
ROLES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")


@dataclass(slots=True)
class MagentaRtConfig:
    prompt: str = ""
    engine: str = "auto"
    frames: int = 100
    input_audio: Path | None = None
    style_audio: Path | None = None
    midi_path: Path | None = None
    role: str = "bass"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> MagentaRtConfig:
        data = payload or {}
        return cls(
            prompt=str(data.get("prompt", "")),
            engine=str(data.get("engine", "auto")),
            frames=int(data.get("frames", 100)),
            input_audio=_coerce_path(data.get("input_audio"), base_dir=base_dir),
            style_audio=_coerce_path(data.get("style_audio"), base_dir=base_dir),
            midi_path=_coerce_path(data.get("midi_path"), base_dir=base_dir),
            role=str(data.get("role", "bass")),
        )


def validate_magenta_rt_config(config: Any) -> None:
    variant, settings = config.trainer.model_variant, config.magenta_rt
    if variant not in VARIANTS:
        raise ConfigError(f"Unknown Magenta RealTime variant: {variant}")
    if settings.engine not in ENGINES or settings.role not in ROLES or not 1 <= settings.frames <= 15000:
        raise ConfigError("Magenta RealTime requires a supported engine and role and 1–15000 frames.")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Magenta RealTime conditioning fit requires a CSV manifest with captions.")
    if variant == "mrt3_base" and settings.midi_path:
        raise ConfigError("MIDI conditioning requires an MRT2 variant.")
    if variant != "mrt3_base" and settings.input_audio:
        raise ConfigError("Accompaniment input audio requires mrt3_base.")
