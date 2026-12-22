"""Configuration for EleutherAI's Aria symbolic-piano model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("medium-gen", "medium-base")


@dataclass(slots=True)
class AriaConfig:
    midi_column: str = "midi_path"
    max_seq_len: int = 2048
    pitch_augmentation: int = 5
    apply_augmentation: bool = True
    prompt_midi: Path | None = None
    prompt_duration_seconds: float = 15.0
    max_new_tokens: int = 2048
    temperature: float = 0.98
    min_p: float = 0.035
    top_p: float | None = None
    force_end: bool = True
    num_outputs: int = 1
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "AriaConfig":
        data = payload or {}
        top_p = data.get("top_p")
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            max_seq_len=int(data.get("max_seq_len", 2048)),
            pitch_augmentation=int(data.get("pitch_augmentation", 5)),
            apply_augmentation=_flag(data.get("apply_augmentation"), True),
            prompt_midi=_coerce_path(data.get("prompt_midi"), base_dir=base_dir),
            prompt_duration_seconds=float(data.get("prompt_duration_seconds", 15.0)),
            max_new_tokens=int(data.get("max_new_tokens", 2048)),
            temperature=float(data.get("temperature", 0.98)),
            min_p=float(data.get("min_p", 0.035)),
            top_p=None if top_p in (None, "") else float(top_p),
            force_end=_flag(data.get("force_end"), True),
            num_outputs=int(data.get("num_outputs", 1)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def validate_aria_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"aria supports only {', '.join(VARIANTS)}")
    section = config.aria
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Aria training requires dataset.manifest_csv with MIDI paths")
    if not 2 <= section.max_seq_len <= 8192:
        raise ConfigError("aria.max_seq_len must be between 2 and 8192")
    if not 0 <= section.pitch_augmentation <= 24:
        raise ConfigError("aria.pitch_augmentation must be between 0 and 24")
    if section.prompt_duration_seconds <= 0 or section.max_new_tokens < 1:
        raise ConfigError("Aria generation lengths must be positive")
    if section.force_end and section.max_new_tokens <= 130:
        raise ConfigError("aria.max_new_tokens must exceed 130 when force_end is enabled")
    if not 0 <= section.temperature <= 2:
        raise ConfigError("aria.temperature must be between 0 and 2")
    if not 0 <= section.min_p <= 1:
        raise ConfigError("aria.min_p must be between 0 and 1")
    if section.top_p is not None and not 0.5 <= section.top_p <= 1:
        raise ConfigError("aria.top_p must be between 0.5 and 1")
    if not 1 <= section.num_outputs <= 16:
        raise ConfigError("aria.num_outputs must be between 1 and 16")
    for key in ("prompt_midi", "soundfont_path"):
        value = getattr(section, key)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"aria.{key} does not exist: {value}")

