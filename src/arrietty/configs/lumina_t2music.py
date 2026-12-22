"""Typed configuration for the pinned Lumina-T2Music integration.

The released model produces 16 kHz audio from 20-channel Make-An-Audio-2
latents.  The upstream repository does not ship its music training dataset;
the ``audio`` and precomputed ``mel``/``latent`` manifest routes below are an
Arrietty contract consumed by our native trainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.configs.music_policies import FlowOptions, flow_options
from arrietty.config_base import ConfigError


VARIANTS = ("lumina-t2music",)
SAMPLE_RATE = 16_000
LATENT_CHANNELS = 20
MEL_BINS = 80
MEL_FRAMES = 624
DATA_MODES = ("audio", "mel", "latent")
SOLVERS = ("euler",)
MAX_SECONDS = 30.0
ADAPTER_TARGETS = ("wq", "wk", "wv", "wk_y", "wv_y", "wo")
_DEFAULT_PROMPT = "A warm cinematic orchestral theme with strings and piano"


@dataclass(slots=True)
class LuminaT2MusicConfig(FlowOptions):
    data_mode: str = "audio"
    audio_column: str = "audio_path"
    caption_column: str = "caption"
    mel_column: str = "mel_path"
    latent_column: str = "latent_path"

    prompt: str = _DEFAULT_PROMPT
    negative_prompt: str = ""
    duration_seconds: float = 10.0
    num_inference_steps: int = 32
    cfg_scale: float = 4.0
    solver: str = "euler"
    seed: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "LuminaT2MusicConfig":
        data = payload or {}
        return cls(
            **flow_options(data),
            data_mode=str(data.get("data_mode", "audio")),
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            mel_column=str(data.get("mel_column", "mel_path") or "mel_path"),
            latent_column=str(data.get("latent_column", "latent_path") or "latent_path"),
            prompt=str(data.get("prompt", _DEFAULT_PROMPT)),
            negative_prompt=str(data.get("negative_prompt", "")),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            num_inference_steps=int(data.get("num_inference_steps", 32)),
            cfg_scale=float(data.get("cfg_scale", 4.0)),
            solver=str(data.get("solver", "euler")),
            seed=int(data.get("seed", 0)),
        )


def validate_lumina_t2music_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Lumina-T2Music variant; expected {VARIANTS[0]}")
    section = config.lumina_t2music
    if section.data_mode not in DATA_MODES:
        raise ConfigError("lumina_t2music.data_mode must be audio, mel, or latent")
    selected_column = {
        "audio": section.audio_column,
        "mel": section.mel_column,
        "latent": section.latent_column,
    }[section.data_mode]
    if not selected_column.strip() or not section.caption_column.strip():
        raise ConfigError("Lumina-T2Music manifest columns must not be empty")
    if not 0 < section.duration_seconds <= MAX_SECONDS:
        raise ConfigError(f"lumina_t2music.duration_seconds must be in (0, {MAX_SECONDS:g}]")
    if section.num_inference_steps <= 0:
        raise ConfigError("lumina_t2music.num_inference_steps must be positive")
    if section.cfg_scale <= 0:
        raise ConfigError("lumina_t2music.cfg_scale must be positive")
    if section.solver not in SOLVERS:
        raise ConfigError("lumina_t2music.solver must be euler")
    trainer = config.trainer
    if config.run_mode == "train":
        if trainer.optimizer_type not in {"adamw", "muon", "came"} or trainer.scheduler_type != "cosine":
            raise ConfigError("Lumina-T2Music supports only AdamW with a cosine schedule")
        if trainer.precision not in {"fp32", "bf16", "fp16"}:
            raise ConfigError("Lumina-T2Music precision must be fp32, bf16, or fp16")
        if trainer.batch_size <= 0 or trainer.gradient_accumulation <= 0 or trainer.epochs <= 0 or trainer.save_every <= 0:
            raise ConfigError("Lumina-T2Music batch size, accumulation, epochs, and save cadence must be positive")
        if trainer.resume_from is not None:
            raise ConfigError("Lumina-T2Music does not support training-state resume")
    if trainer.offload_encoder and trainer.offload_encoder_fail_if_unsupported:
        raise ConfigError("Lumina-T2Music does not support encoder offload")
    if trainer.phase_offload_mode not in {"none", "cpu"}:
        raise ConfigError("Lumina-T2Music phase_offload_mode must be none or cpu")
    raw_targets = config.lora.target_modules
    values = raw_targets if isinstance(raw_targets, list) else str(raw_targets).split(",")
    targets = tuple(str(part).strip() for part in values if str(part).strip())
    if targets != ADAPTER_TARGETS:
        raise ConfigError("lumina_t2music LoRA target_modules must be " + ",".join(ADAPTER_TARGETS))
