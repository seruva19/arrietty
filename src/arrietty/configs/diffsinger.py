"""Original DiffSinger OpenCpop MIDI-B transfer configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.diffsinger_source import managed_source_dir

DIFFSINGER_ASSET_FILENAMES = {
    "acoustic_checkpoint": "acoustic.ckpt",
    "pitch_checkpoint": "pitch.ckpt",
    "vocoder_checkpoint": "vocoder.ckpt",
    "vocoder_config": "config.yaml",
}


def managed_diffsinger_assets(checkpoints_dir: Path) -> dict[str, Path]:
    root = Path(checkpoints_dir) / ".diffsinger-managed" / "assets"
    return {key: root / filename for key, filename in DIFFSINGER_ASSET_FILENAMES.items()}


@dataclass(slots=True)
class DiffSingerConfig:
    source_dir: Path | None = None
    raw_data_dir: Path | None = None
    acoustic_checkpoint: Path | None = None
    pitch_checkpoint: Path | None = None
    vocoder_checkpoint: Path | None = None
    vocoder_config: Path | None = None
    input_json: Path | None = None
    max_steps: int = 100

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DiffSingerConfig":
        data = payload or {}
        return cls(**{
            key: _coerce_path(data.get(key), base_dir=base_dir)
            for key in ("source_dir", "raw_data_dir", "acoustic_checkpoint", "pitch_checkpoint",
                        "vocoder_checkpoint", "vocoder_config", "input_json")
        }, max_steps=int(data.get("max_steps", 100)))


def validate_diffsinger_config(config: Any) -> None:
    section = config.diffsinger
    if section.source_dir is None:
        section.source_dir = managed_source_dir(config.trainer.checkpoints_dir)
    managed = managed_diffsinger_assets(config.trainer.checkpoints_dir)
    for key, path in managed.items():
        if getattr(section, key) is None:
            setattr(section, key, path)
    if config.trainer.model_variant != "opencpop-midi-b-e2e":
        raise ConfigError("Original DiffSinger supports only opencpop-midi-b-e2e")
    if config.trainer.gradient_accumulation != 1 or config.trainer.precision != "fp32":
        raise ConfigError("Original DiffSinger bridge currently supports accumulation=1 and fp32 only")
    if not config.trainer.auto_download_checkpoints:
        for key in DIFFSINGER_ASSET_FILENAMES:
            if not getattr(section, key).is_file():
                raise ConfigError(f"diffsinger.{key} must name an existing local file when auto-download is disabled")
    if config.run_mode == "train":
        if section.raw_data_dir is None:
            raise ConfigError("DiffSinger training requires OpenCpop segments/transcriptions.txt")
        if section.max_steps < 1:
            raise ConfigError("diffsinger.max_steps must be positive")
    elif section.input_json is None:
        raise ConfigError("DiffSinger generation requires a phoneme/MIDI input_json")
