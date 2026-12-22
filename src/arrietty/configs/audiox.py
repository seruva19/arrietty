"""Typed AudioX Base configuration for the pinned 44.1-kHz release.

The manifest defines the supported AudioX training contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.configs.music_policies import FlowOptions, flow_options
from arrietty.config_base import ConfigError


VARIANTS = ("audiox-base",)
SAMPLE_RATE = 44_100
SAMPLE_SIZE = 485_100
CONDITION_SECONDS = 10.0
SAMPLERS = (
    "dpmpp-2m-sde", "dpmpp-3m-sde", "k-heun", "k-lms",
    "k-dpmpp-2s-ancestral", "k-dpm-2", "k-dpm-fast",
)
ADAPTER_TARGETS = (
    "self_attn.to_qkv",
)


def _optional_path(value: Any, base_dir: Any) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    path = Path(str(value))
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return str(path.resolve())


@dataclass(slots=True)
class AudioXConfig(FlowOptions):
    target_audio_column: str = "audio_path"
    caption_column: str = "caption"
    video_column: str = "video_path"
    audio_condition_column: str = "audio_condition_path"

    prompt: str = "A rhythmic instrumental electronic music loop"
    video_path: str | None = None
    audio_condition_path: str | None = None
    conditioning_seconds: float = CONDITION_SECONDS
    steps: int = 250
    cfg_scale: float = 7.0
    sampler_type: str = "dpmpp-3m-sde"
    sigma_min: float = 0.3
    sigma_max: float = 500.0
    seed: int = 0
    init_audio_path: str | None = None
    init_noise_level: float = 1.0
    mask_cropfrom: float | None = None
    mask_pastefrom: float | None = None
    mask_pasteto: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "AudioXConfig":
        data = payload or {}
        return cls(
            **flow_options(data),
            target_audio_column=str(data.get("target_audio_column", "audio_path")),
            caption_column=str(data.get("caption_column", "caption")),
            video_column=str(data.get("video_column", "video_path")),
            audio_condition_column=str(data.get("audio_condition_column", "audio_condition_path")),
            prompt=str(data.get("prompt", "A rhythmic instrumental electronic music loop")),
            video_path=_optional_path(data.get("video_path"), base_dir),
            audio_condition_path=_optional_path(data.get("audio_condition_path"), base_dir),
            conditioning_seconds=float(data.get("conditioning_seconds", CONDITION_SECONDS)),
            steps=int(data.get("steps", 250)),
            cfg_scale=float(data.get("cfg_scale", 7.0)),
            sampler_type=str(data.get("sampler_type", "dpmpp-3m-sde")),
            sigma_min=float(data.get("sigma_min", 0.3)),
            sigma_max=float(data.get("sigma_max", 500.0)),
            seed=int(data.get("seed", 0)),
            init_audio_path=_optional_path(data.get("init_audio_path"), base_dir),
            init_noise_level=float(data.get("init_noise_level", 1.0)),
            mask_cropfrom=None if data.get("mask_cropfrom") is None else float(data["mask_cropfrom"]),
            mask_pastefrom=None if data.get("mask_pastefrom") is None else float(data["mask_pastefrom"]),
            mask_pasteto=None if data.get("mask_pasteto") is None else float(data["mask_pasteto"]),
        )


def validate_audiox_config(config: Any) -> None:
    section = config.audiox
    trainer = config.trainer
    if trainer.model_variant not in VARIANTS:
        raise ConfigError(f"AudioX currently supports only {VARIANTS[0]}; MAF variants need separate asset/architecture gates")
    if section.conditioning_seconds != CONDITION_SECONDS:
        raise ConfigError("AudioX Base requires 10-second conditioning; its empty-audio embedding has fixed length")
    if section.steps < 1 or section.sampler_type not in SAMPLERS:
        raise ConfigError("AudioX steps must be positive and sampler_type must match the author samplers")
    if not 0 < section.sigma_min < section.sigma_max or section.cfg_scale <= 0:
        raise ConfigError("AudioX sigma_min, sigma_max and cfg_scale must be positive and ordered")
    if not 0 < section.init_noise_level <= 1:
        raise ConfigError("AudioX init_noise_level must be in (0, 1]")
    if section.video_path or section.audio_condition_path or section.init_audio_path:
        raise ConfigError("AudioX Base native runtime currently supports text-only conditioning; video/audio and variation assets are not pinned")
    mask = (section.mask_cropfrom, section.mask_pastefrom, section.mask_pasteto)
    if any(value is not None for value in mask):
        if section.init_audio_path is None or any(value is None for value in mask):
            raise ConfigError("AudioX inpainting requires init_audio_path and all three mask positions")
        if not all(0 <= value <= 100 for value in mask) or section.mask_pastefrom >= section.mask_pasteto:
            raise ConfigError("AudioX mask positions must be percentages in [0, 100] with pastefrom < pasteto")
    if config.run_mode == "train":
        if not section.target_audio_column.strip() or not section.caption_column.strip():
            raise ConfigError("AudioX training manifest needs target audio and caption columns")
        if trainer.batch_size < 1 or trainer.gradient_accumulation < 1 or trainer.epochs < 1:
            raise ConfigError("AudioX batch size, accumulation and epochs must be positive")
        if trainer.optimizer_type not in {"adamw", "muon", "came"}:
            raise ConfigError("AudioX native LoRA trainer currently supports AdamW, Muon and CAME")
        if trainer.resume_from is not None:
            raise ConfigError("AudioX does not support training-state resume")
        if trainer.scheduler_type != "cosine":
            raise ConfigError("AudioX native LoRA trainer currently implements cosine scheduling only")
    if trainer.phase_offload_mode != "none":
        raise ConfigError("AudioX low-memory options are not implemented")
    if (trainer.offload_encoder and trainer.offload_encoder_fail_if_unsupported) or trainer.precompute_vae_latents or trainer.precompute_conditioning_embeddings:
        raise ConfigError("AudioX encoder offload and precompute controls are not implemented")
    if trainer.precision != "fp32":
        raise ConfigError("AudioX supports fp32 precision only")
    raw = config.lora.target_modules
    values = raw if isinstance(raw, list) else str(raw).replace("\n", ",").split(",")
    targets = tuple(str(value).strip() for value in values if str(value).strip())
    if targets != ADAPTER_TARGETS:
        raise ConfigError("AudioX LoRA targets must be " + ",".join(ADAPTER_TARGETS))
