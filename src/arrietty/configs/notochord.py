"""Configuration for Intelligent Instruments Lab's Notochord MIDI model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("lakh",)


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


@dataclass(slots=True)
class NotochordConfig:
    midi_column: str = "midi_path"
    sequence_length: int = 64
    sequence_length_schedule: int = 0
    sequence_length_max: int = 512
    transpose: int = 5
    tempo_augmentation: float = 0.1
    remap_instruments: bool = True
    freeze_rnn: bool = True
    factorization_order: str = "vtip"
    allowed_instruments: str = "1-320"
    min_pitch: int = 0
    max_pitch: int = 127
    min_time: float = 0.0
    max_time: float = 10.0
    min_velocity: int = 1
    max_velocity: int = 127
    min_polyphony: int = 0
    max_polyphony: int = 8
    primer_midi: Path | None = None
    max_events: int = 256
    max_seconds: float = 30.0
    temperature: float = 1.0
    top_p: float = 0.95
    pitch_temperature: float = 1.0
    rhythm_temperature: float = 1.0
    timing_temperature: float = 1.0
    end_threshold: float = 0.9
    num_outputs: int = 1
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "NotochordConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            sequence_length=int(data.get("sequence_length", 64)),
            sequence_length_schedule=int(data.get("sequence_length_schedule", 0)),
            sequence_length_max=int(data.get("sequence_length_max", 512)),
            transpose=int(data.get("transpose", 5)),
            tempo_augmentation=float(data.get("tempo_augmentation", 0.1)),
            remap_instruments=_flag(data.get("remap_instruments"), True),
            freeze_rnn=_flag(data.get("freeze_rnn"), True),
            factorization_order=str(data.get("factorization_order", "vtip")),
            allowed_instruments=str(data.get("allowed_instruments", "1-320")),
            min_pitch=int(data.get("min_pitch", 0)),
            max_pitch=int(data.get("max_pitch", 127)),
            min_time=float(data.get("min_time", 0.0)),
            max_time=float(data.get("max_time", 10.0)),
            min_velocity=int(data.get("min_velocity", 1)),
            max_velocity=int(data.get("max_velocity", 127)),
            min_polyphony=int(data.get("min_polyphony", 0)),
            max_polyphony=int(data.get("max_polyphony", 8)),
            primer_midi=_coerce_path(data.get("primer_midi"), base_dir=base_dir),
            max_events=int(data.get("max_events", 256)),
            max_seconds=float(data.get("max_seconds", 30.0)),
            temperature=float(data.get("temperature", 1.0)),
            top_p=float(data.get("top_p", 0.95)),
            pitch_temperature=float(data.get("pitch_temperature", 1.0)),
            rhythm_temperature=float(data.get("rhythm_temperature", 1.0)),
            timing_temperature=float(data.get("timing_temperature", 1.0)),
            end_threshold=float(data.get("end_threshold", 0.9)),
            num_outputs=int(data.get("num_outputs", 1)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_notochord_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError("notochord supports only the released lakh checkpoint")
    section = config.notochord
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Notochord training requires dataset.manifest_csv with MIDI paths")
    if section.sequence_length < 2:
        raise ConfigError("notochord.sequence_length must be at least 2")
    if section.sequence_length_schedule < 0 or section.sequence_length_max < section.sequence_length:
        raise ConfigError("notochord sequence schedule/max is invalid")
    if not 0 <= section.transpose <= 24:
        raise ConfigError("notochord.transpose must be between 0 and 24")
    if not 0 <= section.tempo_augmentation < 1:
        raise ConfigError("notochord.tempo_augmentation must be in [0, 1)")
    if section.max_events < 1 or section.max_seconds <= 0:
        raise ConfigError("notochord generation limits must be positive")
    if section.temperature <= 0 or not 0 < section.top_p <= 1:
        raise ConfigError("notochord.temperature must be positive and top_p must be in (0, 1]")
    if section.factorization_order not in {"vtip", "vipt", "random"}:
        raise ConfigError("notochord.factorization_order must be vtip, vipt, or random")
    if not 0 <= section.min_pitch <= section.max_pitch <= 127:
        raise ConfigError("notochord pitch range must lie within MIDI 0..127")
    if not 0 <= section.min_time <= section.max_time <= 10:
        raise ConfigError("notochord time range must lie within 0..10 seconds")
    if not 1 <= section.min_velocity <= section.max_velocity <= 127:
        raise ConfigError("notochord velocity range must lie within 1..127")
    if not 0 <= section.min_polyphony <= section.max_polyphony:
        raise ConfigError("notochord polyphony range is invalid")
    if section.pitch_temperature < 0 or section.rhythm_temperature < 0 or section.timing_temperature < 0:
        raise ConfigError("notochord pitch/rhythm/timing temperatures must not be negative")
    if not 0 <= section.end_threshold <= 1 or not 1 <= section.num_outputs <= 16:
        raise ConfigError("notochord termination/output settings are invalid")
    for key in ("primer_midi", "soundfont_path"):
        value = getattr(section, key)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"notochord.{key} does not exist: {value}")
