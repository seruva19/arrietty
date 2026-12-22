"""Configuration for Magenta GANSynth's released all-instruments model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("all_instruments",)
MIN_PITCH, MAX_PITCH = 24, 84


@dataclass(slots=True)
class GANSynthConfig:
    audio_column: str = "audio_path"
    pitch_column: str = "pitch"
    pitches: str = "36,48,60,72"
    num_outputs: int = 4
    restore_optimizer: bool = True
    ema_decay: float = 0.999

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "GANSynthConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            pitch_column=str(data.get("pitch_column", "pitch") or "pitch"),
            pitches=str(data.get("pitches", "36,48,60,72") or "36,48,60,72"),
            num_outputs=int(data.get("num_outputs", 4)),
            restore_optimizer=bool(data.get("restore_optimizer", True)),
            ema_decay=float(data.get("ema_decay", 0.999)),
        )

    def parsed_pitches(self) -> list[int]:
        try:
            return [int(value.strip()) for value in self.pitches.split(",") if value.strip()]
        except ValueError as exc:
            raise ConfigError("gansynth.pitches must be comma-separated MIDI integers") from exc


def validate_gansynth_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError("GANSynth supports only the released all_instruments checkpoint")
    section = config.gansynth
    pitches = section.parsed_pitches()
    if not pitches or any(pitch < MIN_PITCH or pitch > MAX_PITCH for pitch in pitches):
        raise ConfigError(f"gansynth.pitches must be within MIDI {MIN_PITCH}..{MAX_PITCH}")
    if not 1 <= section.num_outputs <= 64:
        raise ConfigError("gansynth.num_outputs must be within [1, 64]")
    if not 0.0 <= section.ema_decay < 1.0:
        raise ConfigError("gansynth.ema_decay must be in [0, 1)")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("GANSynth training requires dataset.manifest_csv")
    if config.trainer.gradient_accumulation != 1:
        raise ConfigError("GANSynth matches upstream with gradient_accumulation=1")
    if config.trainer.precision != "fp32":
        raise ConfigError("GANSynth runs in fp32, as upstream")
