from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.configs.music_policies import FlowOptions, flow_options, preference_training
from arrietty.config_base import ConfigError


@dataclass(slots=True)
class AudioDiffusionConfig(FlowOptions):
    caption_column: str = "caption"
    chosen_audio_column: str = "chosen_audio_path"
    rejected_audio_column: str = "rejected_audio_path"
    objective: str = "sft"
    dpo_beta: float = 2000.0
    duration_seconds: float = 10.0
    inference_steps: int = 100
    guidance_scale: float = 3.0
    candidates: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "AudioDiffusionConfig":
        data = payload or {}
        return cls(
            **flow_options(data),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            chosen_audio_column=str(data.get("chosen_audio_column", "chosen_audio_path") or "chosen_audio_path"),
            rejected_audio_column=str(data.get("rejected_audio_column", "rejected_audio_path") or "rejected_audio_path"),
            objective=str(data.get("objective", "sft") or "sft"),
            dpo_beta=float(data.get("dpo_beta", 2000.0)),
            duration_seconds=float(data.get("duration_seconds", 10.0)),
            inference_steps=int(data.get("inference_steps", 100)),
            guidance_scale=float(data.get("guidance_scale", 3.0)),
            candidates=int(data.get("candidates", 1)),
        )


def validate_audio_diffusion_config(config: Any) -> None:
    backend = config.trainer.backend
    variants = {
        "audioldm": {"audioldm-s-full-v2", "audioldm-m-full", "audioldm-l-full"},
        "audioldm2": {"audioldm2-full", "audioldm2-music-665k", "audioldm2-full-large-1150k"},
        "tango": {"tango", "tango-full", "tango-music-af-ft-mc"},
        "tango2": {"tango2", "tango2-full"},
    }
    if config.trainer.model_variant not in variants[backend]:
        raise ConfigError(f"trainer.model_variant is not supported for {backend}")
    if (config.dataset.manifest_csv is None and not preference_training(config)):
        raise ConfigError(f"{backend} requires dataset.manifest_csv")
    if backend in {"tango", "tango2"} and config.trainer.vendor_repo is None:
        raise ConfigError(f"{backend} requires trainer.vendor_repo")
    section = config.audio_diffusion
    if config.dataset.max_duration > 10 or section.duration_seconds > 10:
        raise ConfigError(f"{backend} clips must be at most 10 seconds")
    if section.objective not in {"sft", "dpo"}:
        raise ConfigError("audio_diffusion.objective must be sft or dpo")
    if section.objective == "dpo" and backend != "tango2":
        raise ConfigError("DPO is currently defined only for Tango 2")
    if section.objective == "dpo":
        for key, value, default in (
            ("dop_enabled", config.lora.dop_enabled, False), ("anchor_alpha", config.lora.anchor_alpha, 0),
            ("timestep_sampling", section.timestep_sampling, "uniform"), ("flow_shift", section.flow_shift, 1),
            ("dispersive_weight", section.dispersive_weight, 0),
            ("contrastive_fm_weight", section.contrastive_fm_weight, 0),
        ):
            if value != default:
                raise ConfigError(f"Tango2 legacy dpo conflicts with {key}")
    if section.inference_steps <= 0 or section.guidance_scale <= 0 or section.dpo_beta <= 0:
        raise ConfigError("audio diffusion controls must be positive")
    if not 1 <= section.candidates <= 8:
        raise ConfigError("audio_diffusion.candidates must be between 1 and 8")
