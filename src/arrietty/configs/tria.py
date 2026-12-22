"""Configuration for the pinned, noncommercial TRIA releases."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

SOURCE_COMMIT = "332a82c3cce9f49d8004a201100325491c1ca8db"
MODEL_SHA256 = "5434f0c6bd26de5629179c6c209f44415ef444fa3dca9da1a672068926a1b643"
MODEL_BYTES = 172260091
DAC_SHA256 = "9ffa16e9cd52d67dadef026823403481930942f3fead32f44b75c4b60627246a"
DAC_BYTES = 306721572
VARIANT = "small_musdb_moises_fsl_2b"
MODEL_VARIANT = "tria-fsl"
NON_FSL_VARIANT = "small_musdb_moises_2b"
NON_FSL_MODEL_VARIANT = "tria-musdb-moises"
NON_FSL_MODEL_SHA256 = "4e20c3850253ba7fb267440573137f4b6099cad1e437fcfd574b84d60138155c"
DISTILLED_VARIANT = "distilled_tiny_musdb_moises_fsl_2b"
DISTILLED_MODEL_VARIANT = "tria-distilled-tiny-fsl"
DISTILLED_MODEL_BYTES = 57925525
DISTILLED_MODEL_SHA256 = "e980e5a5c4fd41ca82e9cf487d25082c6373cc7cf5f0ab891c0b47feed27e88b"
RELEASES = {
    MODEL_VARIANT: (VARIANT, MODEL_BYTES, MODEL_SHA256),
    NON_FSL_MODEL_VARIANT: (NON_FSL_VARIANT, MODEL_BYTES, NON_FSL_MODEL_SHA256),
    DISTILLED_MODEL_VARIANT: (DISTILLED_VARIANT, DISTILLED_MODEL_BYTES, DISTILLED_MODEL_SHA256),
}


@dataclass(slots=True)
class TriaConfig:
    source_dir: Path | None = None
    checkpoint_path: Path | None = None
    dac_path: Path | None = None
    variant: str = VARIANT
    rhythm_wav: Path | None = None
    timbre_wav: Path | None = None
    output_wav: Path | None = None
    adapter_path: Path | None = None
    rhythm_column: str = "rhythm_wav_path"
    target_column: str = "target_wav_path"
    max_steps: int = 100
    rank: int = 8
    alpha: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-6
    num_outputs: int = 1
    seed: int = 0
    sampling_steps: int = 8
    top_p: float = 0.85
    top_k: int | None = None
    temperature: float = 1.0
    mask_temperature: float = 10.5
    guidance_scale: float = 2.0
    causal_bias: float = 1.0
    prefix_duration_seconds: float = 1.0
    buffer_duration_seconds: float = 7.0
    cfg_dropout: float = 0.2

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "TriaConfig":
        data = payload or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"Unknown tria fields: {', '.join(sorted(unknown))}")
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir) for key in
                 ("source_dir", "checkpoint_path", "dac_path", "rhythm_wav", "timbre_wav", "output_wav", "adapter_path")}
        values = {key: data[key] for key in data if key not in paths}
        return cls(**paths, **values)


def validate_tria_config(config: Any) -> None:
    section, trainer = config.tria, config.trainer
    if config.run_mode not in ("train", "generate") or trainer.model_variant not in RELEASES:
        raise ConfigError("TRIA requires a supported release for train/generate")
    if trainer.auto_download_checkpoints:
        from arrietty.assets.tria import canonical_paths

        root = Path(trainer.checkpoints_dir) / trainer.model_variant
        source, checkpoint, dac, _ = canonical_paths(root, trainer.model_variant)
        section.source_dir, section.checkpoint_path, section.dac_path = source, checkpoint, dac
    if section.variant != RELEASES[trainer.model_variant][0] or not all((section.source_dir, section.checkpoint_path, section.dac_path)):
        raise ConfigError("TRIA requires matching pinned source, model and DAC paths")
    if any(type(getattr(section, key)) is not int or getattr(section, key) < 1 for key in
           ("rank", "alpha", "max_steps", "num_outputs", "sampling_steps")):
        raise ConfigError("TRIA rank, alpha, steps and outputs must be positive integers")
    if section.learning_rate <= 0 or section.weight_decay < 0:
        raise ConfigError("TRIA optimizer settings are invalid")
    numeric = (section.top_p, section.temperature, section.mask_temperature, section.guidance_scale,
               section.causal_bias, section.prefix_duration_seconds, section.buffer_duration_seconds,
               section.cfg_dropout, section.learning_rate, section.weight_decay)
    if any(not isfinite(value) for value in numeric):
        raise ConfigError("TRIA numeric controls must be finite")
    if not 0 < section.top_p <= 1 or section.top_k is not None and (type(section.top_k) is not int or section.top_k < 1):
        raise ConfigError("TRIA top-p must be in (0,1] and top-k must be positive or absent")
    if (section.temperature <= 0 or section.mask_temperature < 0 or section.guidance_scale < 0 or
            section.causal_bias < 0 or not 0 <= section.cfg_dropout <= 1):
        raise ConfigError("TRIA sampling/dropout values are invalid")
    if not (0 < section.prefix_duration_seconds <= 6 and
            section.prefix_duration_seconds < section.buffer_duration_seconds <= 7):
        raise ConfigError("TRIA prefix/buffer durations are invalid")
    if trainer.phase_offload_mode != "none":
        raise ConfigError("TRIA does not support phase offload")
    if config.run_mode == "train":
        unsupported = {"batch_size": 1, "gradient_accumulation": 1, "precision": "fp32",
                       "num_workers": 0, "resume_from": None,
                       "optimizer_type": "adamw", "scheduler_type": "constant"}
        for key, expected in unsupported.items():
            if getattr(trainer, key, expected) != expected:
                raise ConfigError(f"TRIA does not support trainer.{key}={getattr(trainer, key)}")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("TRIA training requires a paired WAV manifest")
    if config.run_mode == "generate" and (section.rhythm_wav is None or section.timbre_wav is None):
        raise ConfigError("TRIA generation requires separate rhythm and timbre WAVs")
