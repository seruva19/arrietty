from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


MUSICON_GEN_VARIANTS = ("musicongen",)
MUSICON_GEN_FRAME_RATE = 50
MUSICON_GEN_MAX_DURATION = 30.0


@dataclass(slots=True)
class MusiConGenConfig:
    caption_column: str = "caption"
    chord_column: str = "chords"
    chord_path_column: str = "chord_path"
    beat_path_column: str = "beats_path"
    bpm_column: str = "bpm"
    meter_column: str = "meter"
    duration_seconds: float = 30.0
    temperature: float = 1.0
    top_k: int = 250
    top_p: float = 0.0
    guidance_scale: float = 3.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MusiConGenConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            chord_column=str(data.get("chord_column", "chords") or "chords"),
            chord_path_column=str(data.get("chord_path_column", "chord_path") or "chord_path"),
            beat_path_column=str(data.get("beat_path_column", "beats_path") or "beats_path"),
            bpm_column=str(data.get("bpm_column", "bpm") or "bpm"),
            meter_column=str(data.get("meter_column", "meter") or "meter"),
            duration_seconds=float(data.get("duration_seconds", 30.0)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", 250)),
            top_p=float(data.get("top_p", 0.0)),
            guidance_scale=float(data.get("guidance_scale", 3.0)),
        )


def validate_musicon_gen_config(config: Any) -> None:
    if config.trainer.model_variant not in MUSICON_GEN_VARIANTS:
        raise ConfigError("trainer.model_variant must be musicongen")
    if config.trainer.vendor_repo is None:
        raise ConfigError("MusiConGen requires trainer.vendor_repo pointing to the pinned upstream source")
    if config.dataset.manifest_csv is None:
        raise ConfigError("MusiConGen requires dataset.manifest_csv for caption and chord controls")
    if config.run_mode == "train" and config.dataset.max_duration != MUSICON_GEN_MAX_DURATION:
        raise ConfigError("MusiConGen training uses the released 30-second chord-prefix contract")
    if not 0 < config.musicon_gen.duration_seconds <= MUSICON_GEN_MAX_DURATION:
        raise ConfigError("musicon_gen.duration_seconds must be between 0 and 30")
    if config.lora.rank != 8 or config.lora.alpha <= 0:
        raise ConfigError("MusiConGen's low-memory adapter contract requires lora.rank: 8 and a positive alpha")
    if config.lora.dropout != 0:
        raise ConfigError(
            "MusiConGen's raw in_proj_weight adapter uses weight parametrization and requires lora.dropout: 0"
        )
    if config.run_mode == "train" and config.trainer.precision == "fp16":
        raise ConfigError(
            "MusiConGen LoRA training requires precision: bf16 or fp32; fp16 adapters have no safe master-weight path"
        )
    if config.musicon_gen.temperature <= 0 or config.musicon_gen.guidance_scale <= 0:
        raise ConfigError("MusiConGen temperature and guidance_scale must be positive")
    if config.musicon_gen.top_k < 0 or not 0 <= config.musicon_gen.top_p <= 1:
        raise ConfigError("MusiConGen top_k must be non-negative and top_p must be in [0, 1]")
