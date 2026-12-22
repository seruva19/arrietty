"""Typed configuration for the MuseGran Qo/Co music generation backends."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError


VARIANTS = ("Qo", "Co")
DATA_MODES = ("audio", "latent")
SAMPLERS = (
    "k-heun", "k-lms", "k-dpmpp-2s-ancestral", "k-dpm-2",
    "k-dpm-fast", "k-dpm-adaptive", "dpmpp-2m-sde", "dpmpp-3m-sde",
)
MAX_SECONDS = 30.0


def _optional_path(value: Any, base_dir: Any) -> str | None:
    if value is None or not str(value).strip():
        return None
    path = Path(str(value))
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return str(path.resolve())


_DEFAULT_PROMPT = "A polished instrumental track with a clear verse and chorus"
_DEFAULT_STRUCTURE_SEGMENTS_JSON = '[{"label":"intro","start":0.0,"end":2.0},{"label":"main","start":2.0,"end":10.0}]'


@dataclass(slots=True)
class MuseGranConfig:
    data_mode: str = "audio"
    audio_column: str = "audio_path"
    caption_column: str = "caption"
    latent_column: str = "latent_path"
    key_column: str = "key"
    bpm_column: str = "bpm"
    beat_path_column: str = "beat_path"
    structure_column: str = "structure"

    prompt: str = _DEFAULT_PROMPT
    negative_prompt: str = ""
    duration_seconds: float = 10.0
    bpm: float = 120.0
    meter: str = "4/4"
    music_key: str = "C major"
    structure_segments_json: str = _DEFAULT_STRUCTURE_SEGMENTS_JSON
    steps: int = 50
    cfg_scale: float = 4.0
    sampler_type: str = "dpmpp-3m-sde"
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    seed: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "MuseGranConfig":
        data = payload or {}
        return cls(
            data_mode=str(data.get("data_mode", "audio")),
            audio_column=str(data.get("audio_column", "audio_path")),
            caption_column=str(data.get("caption_column", "caption")),
            latent_column=str(data.get("latent_column", "latent_path")),
            key_column=str(data.get("key_column", "key")),
            bpm_column=str(data.get("bpm_column", "bpm")),
            beat_path_column=str(data.get("beat_path_column", "beat_path")),
            structure_column=str(data.get("structure_column", "structure")),
            prompt=str(data.get("prompt", _DEFAULT_PROMPT)),
            negative_prompt=str(data.get("negative_prompt", "")),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            bpm=float(data.get("bpm", 120.0)),
            meter=str(data.get("meter", "4/4")),
            music_key=str(data.get("music_key", "C major")),
            structure_segments_json=str(data.get("structure_segments_json", _DEFAULT_STRUCTURE_SEGMENTS_JSON)),
            steps=int(data.get("steps", 50)),
            cfg_scale=float(data.get("cfg_scale", 4.0)),
            sampler_type=str(data.get("sampler_type", "dpmpp-3m-sde")),
            sigma_min=float(data.get("sigma_min", 0.002)),
            sigma_max=float(data.get("sigma_max", 80.0)),
            seed=int(data.get("seed", 0)),
        )


def validate_musegran_config(config: Any) -> None:
    section, trainer = config.musegran, config.trainer
    if trainer.model_variant not in VARIANTS:
        raise ConfigError("trainer.model_variant must be Qo or Co for MuseGran")
    if trainer.vendor_repo is None or trainer.checkpoints_dir is None:
        raise ConfigError("MuseGran requires trainer.vendor_repo and trainer.checkpoints_dir")
    if trainer.auto_download_checkpoints:
        raise ConfigError("MuseGran automatic checkpoint download is disabled; provision and convert assets separately")
    if section.data_mode not in DATA_MODES:
        raise ConfigError("musegran.data_mode must be audio or latent")
    columns = (section.caption_column, section.key_column, section.bpm_column, section.beat_path_column, section.structure_column)
    selected = section.audio_column if section.data_mode == "audio" else section.latent_column
    if not selected.strip() or any(not value.strip() for value in columns):
        raise ConfigError("MuseGran manifest column names must not be empty")
    if not 0 < section.duration_seconds <= MAX_SECONDS or section.bpm <= 0:
        raise ConfigError(f"MuseGran duration must be in (0, {MAX_SECONDS:g}] and bpm must be positive")
    if not section.meter.strip() or not section.music_key.strip():
        raise ConfigError("MuseGran meter and music_key must not be empty")
    try:
        structure = json.loads(section.structure_segments_json)
    except (TypeError, ValueError) as exc:
        raise ConfigError("musegran.structure_segments_json must be valid JSON") from exc
    if not isinstance(structure, list):
        raise ConfigError("musegran.structure_segments_json must contain a JSON list")
    if section.steps <= 0 or section.cfg_scale <= 0 or section.sampler_type not in SAMPLERS:
        raise ConfigError(f"MuseGran steps/CFG must be positive and sampler_type must be one of {', '.join(SAMPLERS)}")
    if not 0 < section.sigma_min < section.sigma_max:
        raise ConfigError("MuseGran sigma_min and sigma_max must be positive and ordered")
    if trainer.phase_offload_mode != "none":
        raise ConfigError("MuseGran phase CPU offload is not implemented yet")
    if trainer.offload_encoder and trainer.offload_encoder_fail_if_unsupported:
        raise ConfigError("MuseGran encoder offload is not implemented yet")
    if config.run_mode == "train" and trainer.resume_from is not None:
        raise ConfigError("MuseGran training-state resume is not implemented yet")
