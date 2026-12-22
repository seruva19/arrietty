from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from arrietty.config_base import _coerce_list, _coerce_path

REALAUDIO_CHOICES = ("none", "mothersuperior-v4", "mothersuperior-v9")
GENERATION_MODES = ("adapter", "base")
LORA_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(slots=True)
class Yue2Config:
    vae_model: str = "m-a-p/YuE2-Vae"
    cache_dir: Path | None = None
    caption_column: str = "caption"
    lyrics_column: str = "lyrics"
    audio_column: str = "audio_path"
    semantic_tokens_column: str = "semantic_tokens_path"
    latents_column: str = "latents_path"
    abc_column: str = "abc"
    objective: str = "acoustic"
    ar_manifest_csv: Path | None = None
    nar_manifest_csv: Path | None = None
    ar_rank: int = 8
    ar_alpha: int = 8
    ar_learning_rate: float = 1e-4
    ar_steps: int = 1200
    ar_target_modules: list[str] = field(default_factory=lambda: list(LORA_PROJECTIONS))
    nar_rank: int = 32
    nar_alpha: int = 48
    nar_learning_rate: float = 1e-4
    nar_steps: int = 1200
    nar_target_modules: list[str] = field(default_factory=lambda: list(LORA_PROJECTIONS))
    ar_scale: float = 0.5
    nar_scale: float = 1.0
    cot: str = "off"
    train_on_score: bool = False
    ar_loss_weight: float = 1.0
    nar_loss_weight: float = 1.0
    ar_kl_weight: float = 0.2
    acoustic_window_frames: int = 0
    nar_disk_kv_cache: bool = False
    nar_timestep_sampler: str = "auto"
    score_dropout: float = 0.0
    max_length: int = 4096
    gradient_checkpointing: bool = True
    semantic_encoder: str = "none"
    regularizer_fraction: float = 0.0
    validation_rows: int = 0
    group_column: str = "source_track"
    split_column: str = "split"
    validation_fraction: float = 0.0
    nar_companion: str = "none"
    max_train_steps: int = 0
    save_every_steps: int = 0
    projection_learning_rate: float = 2e-5
    generation_mode: str = "adapter"
    max_new_tokens: int = 1500
    min_new_tokens: int = 200
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 100
    repetition_penalty: float = 1.2
    ode_steps: int = 32
    guidance_scale: float = 1.01
    abc: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "Yue2Config":
        data = payload or {}
        return cls(
            vae_model=str(data.get("vae_model", "m-a-p/YuE2-Vae") or "m-a-p/YuE2-Vae"),
            cache_dir=_coerce_path(data.get("cache_dir"), base_dir=base_dir),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            semantic_tokens_column=str(data.get("semantic_tokens_column", "semantic_tokens_path") or "semantic_tokens_path"),
            latents_column=str(data.get("latents_column", "latents_path") or "latents_path"),
            abc_column=str(data.get("abc_column", "abc") or "abc"),
            objective=str(data.get("objective", "acoustic") or "acoustic"),
            ar_manifest_csv=_coerce_path(data.get("ar_manifest_csv"), base_dir=base_dir),
            nar_manifest_csv=_coerce_path(data.get("nar_manifest_csv"), base_dir=base_dir),
            ar_rank=int(data.get("ar_rank", 8)),
            ar_alpha=int(data.get("ar_alpha", 8)),
            ar_learning_rate=float(data.get("ar_learning_rate", 1e-4)),
            ar_steps=int(data.get("ar_steps", 1200)),
            ar_target_modules=_coerce_list(data.get("ar_target_modules", list(LORA_PROJECTIONS))),
            nar_rank=int(data.get("nar_rank", 32)),
            nar_alpha=int(data.get("nar_alpha", 48)),
            nar_learning_rate=float(data.get("nar_learning_rate", 1e-4)),
            nar_steps=int(data.get("nar_steps", 1200)),
            nar_target_modules=_coerce_list(data.get("nar_target_modules", list(LORA_PROJECTIONS))),
            ar_scale=float(data.get("ar_scale", 0.5)),
            nar_scale=float(data.get("nar_scale", 1.0)),
            cot=str(data.get("cot", "off") or "off"),
            train_on_score=bool(data.get("train_on_score", False)),
            ar_loss_weight=float(data.get("ar_loss_weight", 1.0)),
            nar_loss_weight=float(data.get("nar_loss_weight", 1.0)),
            ar_kl_weight=float(data.get("ar_kl_weight", 0.2) or 0.0),
            acoustic_window_frames=int(data.get("acoustic_window_frames", 0) or 0),
            nar_disk_kv_cache=bool(data.get("nar_disk_kv_cache", False)),
            nar_timestep_sampler=str(data.get("nar_timestep_sampler", "auto") or "auto"),
            score_dropout=float(data.get("score_dropout", 0.0) or 0.0),
            max_length=int(data.get("max_length", 4096)),
            gradient_checkpointing=bool(data.get("gradient_checkpointing", True)),
            semantic_encoder=str(data.get("semantic_encoder", "none") or "none"),
            regularizer_fraction=float(data.get("regularizer_fraction", 0.0) or 0.0),
            validation_rows=int(data.get("validation_rows", 0) or 0),
            group_column=str(data.get("group_column", "source_track") or "source_track"),
            split_column=str(data.get("split_column", "split") or "split"),
            validation_fraction=float(data.get("validation_fraction", 0.0)),
            nar_companion=str(data.get("nar_companion", "none") or "none"),
            max_train_steps=int(data.get("max_train_steps", 0) or 0),
            save_every_steps=int(data.get("save_every_steps", 0) or 0),
            projection_learning_rate=float(data.get("projection_learning_rate", 2e-5)),
            generation_mode=str(data.get("generation_mode", "adapter") or "adapter"),
            max_new_tokens=int(data.get("max_new_tokens", 1500)),
            min_new_tokens=int(data.get("min_new_tokens", 200)),
            temperature=float(data.get("temperature", 1.0)),
            top_p=float(data.get("top_p", 0.95)),
            top_k=int(data.get("top_k", 100)),
            repetition_penalty=float(data.get("repetition_penalty", 1.2)),
            ode_steps=int(data.get("ode_steps", 32)),
            guidance_scale=float(data.get("guidance_scale", 1.01)),
            abc=str(data.get("abc", "") or ""),
        )


def validate_yue2(config: Any, *, training: bool) -> None:
    from arrietty.config_base import ConfigError

    section, trainer = config.yue2, config.trainer
    if trainer.model_variant != "YuE2-3B":
        raise ConfigError("trainer.model_variant must be YuE2-3B for YuE2")
    if trainer.vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for YuE2")
    if training and config.dataset.manifest_csv is None:
        raise ConfigError("YuE2 requires dataset.manifest_csv")
    if training and trainer.optimizer_type not in {"adam", "adamw", "muon", "came"}:
        raise ConfigError("YuE2 supports trainer.optimizer_type=adam, adamw, muon or came")
    if training and trainer.precision not in {"bf16", "fp32"}:
        raise ConfigError("YuE2 supports trainer.precision=bf16 or fp32")
    if section.objective not in {"acoustic", "semantic", "joint", "paired"}:
        raise ConfigError("yue2.objective must be acoustic, semantic, joint, or paired")
    for branch in ("ar", "nar"):
        rank = getattr(section, f"{branch}_rank")
        alpha = getattr(section, f"{branch}_alpha")
        learning_rate = getattr(section, f"{branch}_learning_rate")
        steps = getattr(section, f"{branch}_steps")
        scale = getattr(section, f"{branch}_scale")
        targets = getattr(section, f"{branch}_target_modules")
        if rank <= 0 or alpha <= 0:
            raise ConfigError(f"yue2.{branch}_rank and yue2.{branch}_alpha must be positive")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ConfigError(f"yue2.{branch}_learning_rate must be finite and positive")
        if steps <= 0:
            raise ConfigError(f"yue2.{branch}_steps must be positive")
        if not math.isfinite(scale) or scale < 0:
            raise ConfigError(f"yue2.{branch}_scale must be finite and non-negative")
        if not targets or any(target not in LORA_PROJECTIONS for target in targets):
            raise ConfigError(
                f"yue2.{branch}_target_modules must contain only {', '.join(LORA_PROJECTIONS)}"
            )
    if section.cot not in {"off", "melody", "full"}:
        raise ConfigError("yue2.cot must be off, melody, or full")
    if not 0 < section.max_length <= 24576:
        raise ConfigError("yue2.max_length must be between 1 and 24576")
    if section.train_on_score and (section.objective == "acoustic" or section.cot == "off"):
        raise ConfigError("yue2.train_on_score requires semantic, joint, or paired objective and cot melody or full")
    if not math.isfinite(section.ar_loss_weight) or section.ar_loss_weight <= 0:
        raise ConfigError("yue2.ar_loss_weight must be finite and greater than zero")
    if not math.isfinite(section.nar_loss_weight) or section.nar_loss_weight <= 0:
        raise ConfigError("yue2.nar_loss_weight must be finite and greater than zero")
    if not math.isfinite(section.ar_kl_weight) or section.ar_kl_weight < 0:
        raise ConfigError("yue2.ar_kl_weight must be finite and non-negative")
    if section.acoustic_window_frames < 0:
        raise ConfigError("yue2.acoustic_window_frames must be non-negative")
    if training and section.nar_disk_kv_cache and section.objective not in {"acoustic", "paired"}:
        raise ConfigError("yue2.nar_disk_kv_cache requires acoustic or paired NAR-only training")
    if section.nar_timestep_sampler not in {
        "auto", "uniform", "sigmoid_normal", "sigmoid", "logit_normal", "beta",
    }:
        raise ConfigError(
            "yue2.nar_timestep_sampler must be auto, uniform, sigmoid_normal, or beta"
        )
    if not math.isfinite(section.score_dropout) or not 0 <= section.score_dropout < 1:
        raise ConfigError("yue2.score_dropout must be finite, at least zero, and below one")
    if section.score_dropout > 0 and section.cot == "off":
        raise ConfigError("yue2.score_dropout requires cot melody or full")
    if section.semantic_encoder not in REALAUDIO_CHOICES:
        raise ConfigError(f"yue2.semantic_encoder must be one of {', '.join(REALAUDIO_CHOICES)}")
    if section.nar_companion not in REALAUDIO_CHOICES:
        raise ConfigError(f"yue2.nar_companion must be one of {', '.join(REALAUDIO_CHOICES)}")
    if section.generation_mode not in GENERATION_MODES:
        raise ConfigError(f"yue2.generation_mode must be one of {', '.join(GENERATION_MODES)}")
    if not training and section.generation_mode == "base" and section.nar_companion != "none":
        raise ConfigError("YuE2 base generation requires yue2.nar_companion=none")
    if (section.semantic_encoder != "none" and section.nar_companion != "none"
            and section.semantic_encoder != section.nar_companion):
        raise ConfigError("yue2.semantic_encoder and yue2.nar_companion must select the same Mothersuperior pair")
    if not math.isfinite(section.regularizer_fraction) or not 0 <= section.regularizer_fraction < 1:
        raise ConfigError("yue2.regularizer_fraction must be at least 0 and below 1")
    if section.regularizer_fraction > 0 and section.objective == "acoustic":
        raise ConfigError("yue2.regularizer_fraction mixes semantic tokens; use the semantic or joint/paired objective")
    if section.validation_rows < 0:
        raise ConfigError("yue2.validation_rows must not be negative")
    if not 0 <= section.validation_fraction < 1:
        raise ConfigError("yue2.validation_fraction must be within [0, 1)")
    if section.max_train_steps < 0 or section.save_every_steps < 0:
        raise ConfigError("YuE2 step and acoustic-window controls must not be negative")
    if not math.isfinite(section.projection_learning_rate) or section.projection_learning_rate <= 0:
        raise ConfigError("yue2.projection_learning_rate must be finite and positive")
    lora = getattr(config, "lora", None)
    targets = list(getattr(lora, "target_modules", None) or [])
    if any(target not in LORA_PROJECTIONS for target in targets):
        raise ConfigError("YuE2 LoRA targets must be q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, or down_proj")
    if section.min_new_tokens < 0 or section.max_new_tokens <= 0:
        raise ConfigError("YuE2 generation token limits must be non-negative and positive")
    if section.min_new_tokens > section.max_new_tokens:
        raise ConfigError("yue2.min_new_tokens must not exceed yue2.max_new_tokens")
    if not all(math.isfinite(value) for value in (section.temperature, section.top_p, section.repetition_penalty, section.guidance_scale)):
        raise ConfigError("YuE2 generation controls must be finite")
    if not 0 <= section.temperature <= 5 or not 0 < section.top_p <= 1 or section.top_k < 1:
        raise ConfigError("YuE2 temperature/top-p/top-k sampling values are invalid")
    if section.repetition_penalty <= 0 or section.ode_steps <= 0 or not 0 <= section.guidance_scale <= 20:
        raise ConfigError("YuE2 repetition penalty, ODE steps, and guidance scale are invalid")
