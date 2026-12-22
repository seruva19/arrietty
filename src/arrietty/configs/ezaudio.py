"""EzAudio S3 LoRA configuration with pinned automatic assets."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from arrietty.configs.music_policies import FlowOptions, flow_options, preference_training
from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("s3_l", "s3_xl")
SAMPLE_RATE = 24_000
LATENT_CHANNELS = 128
LATENT_FRAMES_PER_SECOND = 50
MAX_SECONDS = 10.0
ASSET_NAMES = {
    "s3_l": ("ezaudio_s3_l.pt", "ezaudio-l.yml", "flan-t5-large"),
    "s3_xl": ("ezaudio_s3_xl.pt", "ezaudio-xl.yml", "flan-t5-xl"),
}


@dataclass(slots=True)
class EzAudioConfig(FlowOptions):
    source_dir: Path | None = None
    asset_manifest: Path | None = None
    model_checkpoint: Path | None = None
    model_config: Path | None = None
    vae_checkpoint: Path | None = None
    vae_config: Path | None = None
    text_encoder_snapshot: Path | None = None
    audio_column: str = "audio_path"
    caption_column: str = "caption"
    split_column: str = "split"
    audio_length_column: str = "audio_length"
    max_steps: int = 1000
    adapter_target_modules: str = "to_q,to_k,to_v,proj"
    adapter_rank: int = 16
    adapter_alpha: int = 32
    prompt: str = "A gentle rain falling on leaves"
    seconds: float = 10.0
    seed: int = 0
    steps: int = 100
    guidance_scale: float = 3.0
    init_audio: Path | None = None
    edit_start: float | None = None
    edit_end: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path | None = None) -> "EzAudioConfig":
        data = payload or {}
        base_dir = base_dir or Path.cwd()
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir) for key in (
            "source_dir", "asset_manifest", "model_checkpoint", "model_config", "vae_checkpoint", "vae_config", "text_encoder_snapshot", "init_audio"
        )}
        return cls(**flow_options(data), **paths, audio_column=str(data.get("audio_column", "audio_path")),
                   caption_column=str(data.get("caption_column", "caption")),
                   split_column=str(data.get("split_column", "split")),
                   audio_length_column=str(data.get("audio_length_column", "audio_length")),
                   max_steps=int(data.get("max_steps", 1000)),
                   adapter_target_modules=str(data.get("adapter_target_modules", "to_q,to_k,to_v,proj")),
                   adapter_rank=int(data.get("adapter_rank", 16)),
                   adapter_alpha=int(data.get("adapter_alpha", 32)),
                   prompt=str(data.get("prompt", "A gentle rain falling on leaves")),
                   seconds=float(data.get("seconds", 10.0)), seed=int(data.get("seed", 0)),
                   steps=int(data.get("steps", 100)), guidance_scale=float(data.get("guidance_scale", 3.0)),
                   edit_start=(float(data["edit_start"]) if data.get("edit_start") is not None else None),
                   edit_end=(float(data["edit_end"]) if data.get("edit_end") is not None else None))


def validate_ezaudio_config(config: Any) -> None:
    variant = config.trainer.model_variant
    if variant not in VARIANTS:
        raise ConfigError(f"Unsupported EzAudio variant {variant!r}; expected s3_l or s3_xl")
    if config.trainer.save_every not in {0, 1}:
        raise ConfigError("EzAudio supports trainer.save_every 0 or 1; periodic adapters are unsupported")
    section = config.ezaudio
    if config.run_mode == "train" and (config.dataset.manifest_csv is None and not preference_training(config)):
        raise ConfigError("EzAudio training requires dataset.manifest_csv with audio_path, caption, split and audio_length")
    automatic = bool(config.trainer.auto_download_checkpoints)
    expected = dict(zip(("model_checkpoint", "model_config", "text_encoder_snapshot"), ASSET_NAMES[variant]))
    expected.update(vae_checkpoint="1m.pt", vae_config="config.json")
    for key, name in expected.items():
        path = getattr(section, key)
        if path is not None and Path(path).name != name:
            raise ConfigError(f"ezaudio.{key} must point to local {name} for {variant}")
        if not automatic and path is None:
            raise ConfigError(f"ezaudio.{key} must point to local {name} for {variant}")
    if not automatic and Path(section.vae_checkpoint).parent != Path(section.vae_config).parent:
        raise ConfigError("EzAudio VAE checkpoint and config.json must be colocated")
    if section.max_steps <= 0 or section.steps <= 0 or section.adapter_rank <= 0 or section.adapter_alpha <= 0:
        raise ConfigError("EzAudio max_steps and steps must be positive")
    if not 0 < section.seconds <= MAX_SECONDS:
        raise ConfigError("EzAudio seconds must be in (0, 10]")
    if section.guidance_scale < 1:
        raise ConfigError("EzAudio guidance_scale must be at least 1")
    editing = section.init_audio is not None
    if editing != (section.edit_start is not None and section.edit_end is not None):
        raise ConfigError("EzAudio inpainting requires init_audio, edit_start and edit_end together")
    if editing:
        if config.run_mode != "generate":
            raise ConfigError("EzAudio inpainting controls are generation-only")
        if not (math.isfinite(section.edit_start) and math.isfinite(section.edit_end)
                and 0 <= section.edit_start < section.edit_end <= section.seconds):
            raise ConfigError("EzAudio edit range must satisfy 0 <= edit_start < edit_end <= seconds")
