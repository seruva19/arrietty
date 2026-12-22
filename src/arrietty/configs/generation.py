from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from arrietty.configs.music_policies import FlowOptions, HostPreparation, flow_options, host_options
from arrietty.config_base import ConfigError, _coerce_path


@dataclass(slots=True)
class SongGenerationConfig:
    description_column: str = "descriptions"
    fallback_caption_column: str = "caption"
    normalize_case: bool = True
    prompt_audio_column: str = "prompt_audio_path"
    auto_prompt_column: str = "auto_prompt_audio_type"
    prompt_seconds: float = 10.0
    generate_type: str = "mixed"
    use_flash_attn: bool = True
    low_mem: bool = False
    sample_dir: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "SongGenerationConfig":
        data = payload or {}
        return cls(
            description_column=str(data.get("description_column", "descriptions") or "descriptions"),
            fallback_caption_column=str(data.get("fallback_caption_column", "caption") or "caption"),
            normalize_case=bool(data.get("normalize_case", True)),
            prompt_audio_column=str(data.get("prompt_audio_column", "prompt_audio_path") or "prompt_audio_path"),
            auto_prompt_column=str(data.get("auto_prompt_column", "auto_prompt_audio_type") or "auto_prompt_audio_type"),
            prompt_seconds=float(data.get("prompt_seconds", 10.0)),
            generate_type=str(data.get("generate_type", "mixed") or "mixed"),
            use_flash_attn=bool(data.get("use_flash_attn", True)),
            low_mem=bool(data.get("low_mem", False)),
            sample_dir=_coerce_path(data.get("sample_dir"), base_dir=base_dir),
        )


@dataclass(slots=True)
class DiffRhythm2Config(FlowOptions):
    style_prompt_column: str = "style_prompt"
    lyrics_path_column: str = "lyrics"
    max_secs: float = 210.0
    cfg_strength: float = 2.0
    sample_steps: int = 16
    fake_stereo: bool = True
    allow_experimental_logmel_targets: bool = False
    music_vae_encoder_path: Path | None = None
    sample_dir: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DiffRhythm2Config":
        data = payload or {}
        return cls(
            **flow_options(data),
            style_prompt_column=str(data.get("style_prompt_column", "style_prompt") or "style_prompt"),
            lyrics_path_column=str(data.get("lyrics_path_column", "lyrics") or "lyrics"),
            max_secs=float(data.get("max_secs", 210.0)),
            cfg_strength=float(data.get("cfg_strength", 2.0)),
            sample_steps=int(data.get("sample_steps", 16)),
            fake_stereo=bool(data.get("fake_stereo", True)),
            allow_experimental_logmel_targets=data.get("allow_experimental_logmel_targets") is True,
            music_vae_encoder_path=_coerce_path(data.get("music_vae_encoder_path"), base_dir=base_dir),
            sample_dir=_coerce_path(data.get("sample_dir"), base_dir=base_dir),
        )


@dataclass(slots=True)
class HeartlibConfig:
    tags_column: str = "tags"
    lyrics_column: str = "lyrics"
    version: str = "3B"
    max_audio_length_ms: int = 120000
    temperature: float = 1.0
    topk: int = 50
    cfg_scale: float = 1.5
    sample_dir: Path | None = None
    # Optional experimental bridge weights. The official encoder uses the pinned
    # HeartCodec split checkpoint in the variant asset directory.
    bridge_path: Path | None = None
    token_source: str = "official_encoder"
    token_column: str = "heartcodec_tokens"
    token_provenance: str = "HeartCodec-oss-encoder@92ca812778d7c4278f768de3ce06b7d62aa129dd"
    scheduled_sampling_max_probability: float = 0.0
    scheduled_sampling_start_epoch: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "HeartlibConfig":
        data = payload or {}
        return cls(
            tags_column=str(data.get("tags_column", "tags") or "tags"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            version=str(data.get("version", "3B") or "3B"),
            max_audio_length_ms=int(data.get("max_audio_length_ms", 120000)),
            temperature=float(data.get("temperature", 1.0)),
            topk=int(data.get("topk", 50)),
            cfg_scale=float(data.get("cfg_scale", 1.5)),
            sample_dir=_coerce_path(data.get("sample_dir"), base_dir=base_dir),
            bridge_path=_coerce_path(data.get("bridge_path"), base_dir=base_dir),
            token_source=str(data.get("token_source", "official_encoder") or "official_encoder"),
            token_column=str(data.get("token_column", "heartcodec_tokens") or "heartcodec_tokens"),
            token_provenance=str(data.get("token_provenance", "HeartCodec-oss-encoder@92ca812778d7c4278f768de3ce06b7d62aa129dd") or "HeartCodec-oss-encoder@92ca812778d7c4278f768de3ce06b7d62aa129dd"),
            scheduled_sampling_max_probability=float(data.get("scheduled_sampling_max_probability", 0.0)),
            scheduled_sampling_start_epoch=int(data.get("scheduled_sampling_start_epoch", 1)),
        )


@dataclass(slots=True)
class ShaoConfig:
    tags_column: str = "tags"
    caption_column: str = "caption"
    language: str = "Instrumental"
    duration_token: int = 0
    max_audio_seconds: float = 18.0
    max_sequence_length: int = 2048
    temperature: float = 1.0
    topk: int = 50
    sample_dir: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "ShaoConfig":
        data = payload or {}
        return cls(
            tags_column=str(data.get("tags_column", "tags") or "tags"),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            language=str(data.get("language", "Instrumental") or "Instrumental"),
            duration_token=int(data.get("duration_token", 0)),
            max_audio_seconds=float(data.get("max_audio_seconds", 18.0)),
            max_sequence_length=int(data.get("max_sequence_length", 2048)),
            temperature=float(data.get("temperature", 1.0)),
            topk=int(data.get("topk", 50)),
            sample_dir=_coerce_path(data.get("sample_dir"), base_dir=base_dir),
        )


@dataclass(slots=True)
class StableAudio3Config(HostPreparation):
    prompt_column: str = "caption"
    fallback_prompt_column: str = "title"
    normalize_case: bool = False
    adapter_type: str = "dora-rows"
    base_precision: str = "bf16"
    lora_strength: float = 1.0
    steps: int = 1000
    demo_every: int = 500
    seed: int = 42
    exclude_modules: list[str] = field(default_factory=lambda: ["seconds_total"])
    svd_bases_path: Path | None = None
    materialize_mode: str = "symlink"
    logger: str = "csv"
    sample_dir: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "StableAudio3Config":
        data = payload or {}
        exclude = data.get("exclude_modules", ["seconds_total"])
        if isinstance(exclude, str):
            exclude_modules = [item.strip() for item in exclude.replace("|", ",").split(",") if item.strip()]
        else:
            exclude_modules = [str(item).strip() for item in (exclude or []) if str(item).strip()]
        return cls(
            **host_options(data),
            prompt_column=str(data.get("prompt_column", "caption") or "caption"),
            fallback_prompt_column=str(data.get("fallback_prompt_column", "title") or "title"),
            normalize_case=bool(data.get("normalize_case", False)),
            adapter_type=str(data.get("adapter_type", "dora-rows") or "dora-rows"),
            base_precision=str(data.get("base_precision", "bf16") or "bf16"),
            lora_strength=float(data.get("lora_strength", 1.0)),
            steps=int(data.get("steps", 1000)),
            demo_every=int(data.get("demo_every", 500)),
            seed=int(data.get("seed", 42)),
            exclude_modules=exclude_modules,
            svd_bases_path=_coerce_path(data.get("svd_bases_path"), base_dir=base_dir),
            materialize_mode=str(data.get("materialize_mode", "symlink") or "symlink"),
            logger=str(data.get("logger", "csv") or "csv"),
            sample_dir=_coerce_path(data.get("sample_dir"), base_dir=base_dir),
        )


def validate_generation_backend(config: Any) -> None:
    backend = config.trainer.backend
    if backend == "songgeneration":
        if config.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for songgeneration backend")
        if config.trainer.model_variant not in {
            "songgeneration_base",
            "songgeneration_base_new",
            "songgeneration_base_full",
            "songgeneration_large",
            "songgeneration_v2_large",
        }:
            raise ConfigError("trainer.model_variant is not a supported SongGeneration checkpoint")
        if config.songgeneration.generate_type not in {"mixed", "vocal", "bgm", "separate"}:
            raise ConfigError("songgeneration.generate_type must be mixed, vocal, bgm, or separate")
        if config.songgeneration.prompt_seconds <= 0:
            raise ConfigError("songgeneration.prompt_seconds must be positive")
    if backend == "diffrhythm2":
        if config.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for diffrhythm2 backend")
        if config.trainer.model_variant not in {"diffrhythm2"}:
            raise ConfigError("trainer.model_variant must be diffrhythm2")
        if config.diffrhythm2.sample_steps <= 0:
            raise ConfigError("diffrhythm2.sample_steps must be positive")
        if config.run_mode == "train" and not config.diffrhythm2.music_vae_encoder_path and not config.diffrhythm2.allow_experimental_logmel_targets:
            raise ConfigError(
                "DiffRhythm2 faithful training is unavailable because the released v2 Music VAE "
                "encoder is missing. Set diffrhythm2.allow_experimental_logmel_targets=true only "
                "for shape-compatible mechanism experiments; log-mel targets are not native latents."
            )
    if backend == "heartlib":
        if config.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for heartlib backend")
        if config.trainer.model_variant not in {"heartmula_3b", "heartmula_rl_3b"}:
            raise ConfigError("trainer.model_variant must be heartmula_3b or heartmula_rl_3b")
        if config.heartlib.version not in {"3B", "7B"}:
            raise ConfigError("heartlib.version must be 3B or 7B")
    if backend == "shao":
        if config.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for shao backend")
        if config.trainer.model_variant != "shao_v1":
            raise ConfigError("trainer.model_variant must be shao_v1")
        if config.shao.topk <= 0:
            raise ConfigError("shao.topk must be positive")
        if config.shao.temperature <= 0:
            raise ConfigError("shao.temperature must be positive")
    if backend == "stable_audio3":
        if config.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for stable_audio3 backend")
        if config.trainer.model_variant not in {"small-music-base", "small-sfx-base", "medium-base"}:
            raise ConfigError("trainer.model_variant must be small-music-base, small-sfx-base, or medium-base")
        if config.stable_audio3.adapter_type not in {
            "lora",
            "dora",
            "dora-rows",
            "dora-cols",
            "bora",
            "lora-xs",
            "dora-rows-xs",
            "dora-cols-xs",
            "bora-xs",
        }:
            raise ConfigError("stable_audio3.adapter_type is not supported by upstream train_lora.py")
        if config.stable_audio3.base_precision not in {"bf16", "bfloat16", "fp16", "float16"}:
            raise ConfigError("stable_audio3.base_precision must be bf16, bfloat16, fp16, or float16")
        if not math.isfinite(config.stable_audio3.lora_strength):
            raise ConfigError("stable_audio3.lora_strength must be finite")
        if config.stable_audio3.materialize_mode not in {"symlink", "copy"}:
            raise ConfigError("stable_audio3.materialize_mode must be symlink or copy")
        if config.stable_audio3.logger not in {"csv", "wandb", "comet", "none"}:
            raise ConfigError("stable_audio3.logger must be csv, wandb, comet, or none")
        if config.stable_audio3.steps <= 0:
            raise ConfigError("stable_audio3.steps must be positive")
