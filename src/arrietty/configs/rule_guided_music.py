"""Run configuration for symbolic Rule-Guided Music Diffusion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


@dataclass(slots=True)
class RuleGuidedMusicConfig:
    source_dir: Path | None = None
    vae_checkpoint: Path | None = None
    diffusion_checkpoint: Path | None = None
    train_csv: Path | None = None
    test_csv: Path | None = None
    adapter_path: Path | None = None
    target_rules_json: str = '{"pitch_hist": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}'
    rule_weights_json: str = "{}"
    class_label: int = 1
    num_outputs: int = 1
    num_candidates: int = 8
    guidance_start: int = 750
    guidance_end: int = 0
    guidance_interval: int = 1
    scale_factor: float = 1.2465
    train_steps: int = 100

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "RuleGuidedMusicConfig":
        data = payload or {}
        return cls(
            **{key: _coerce_path(data.get(key), base_dir=base_dir)
               for key in ("source_dir", "vae_checkpoint", "diffusion_checkpoint",
                           "train_csv", "test_csv", "adapter_path")},
            target_rules_json=str(data.get("target_rules_json", '{"pitch_hist": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}') or "{}"),
            rule_weights_json=str(data.get("rule_weights_json", "{}") or "{}"),
            class_label=int(data.get("class_label", 1)),
            num_outputs=int(data.get("num_outputs", 1)),
            num_candidates=int(data.get("num_candidates", 8)),
            guidance_start=int(data.get("guidance_start", 750)),
            guidance_end=int(data.get("guidance_end", 0)),
            guidance_interval=int(data.get("guidance_interval", 1)),
            scale_factor=float(data.get("scale_factor", 1.2465)),
            train_steps=int(data.get("train_steps", 100)),
        )


def validate_rule_guided_music_config(config: Any) -> None:
    section = config.rule_guided_music
    if config.trainer.model_variant != "dit-rotary-xl-8":
        raise ConfigError("Rule-Guided Music supports only dit-rotary-xl-8")
    if config.lora.rank < 1 or config.lora.alpha < 1 or not 0 <= config.lora.dropout < 1:
        raise ConfigError("Rule-Guided Music LoRA rank/alpha must be positive and dropout in [0,1)")
    required = ("source_dir", "vae_checkpoint", "diffusion_checkpoint")
    required += ("train_csv", "test_csv") if config.run_mode == "train" else ()
    for key in required:
        path = getattr(section, key)
        if path is None:
            raise ConfigError(f"rule_guided_music.{key} is required")
    if section.class_label not in (0, 1, 2) or section.num_outputs < 1 or section.num_candidates < 2:
        raise ConfigError("Rule-Guided class must be 0..2, outputs positive and SCG candidates >=2")
    if not 0 <= section.guidance_end < section.guidance_start < 1000 or section.guidance_interval < 1:
        raise ConfigError("Rule-Guided guidance schedule must fit the 1000-step diffusion process")
    if section.scale_factor <= 0 or section.train_steps < 1:
        raise ConfigError("Rule-Guided scale factor and train steps must be positive")
    for key in ("target_rules_json", "rule_weights_json"):
        try:
            value = json.loads(getattr(section, key))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"rule_guided_music.{key} is invalid JSON") from exc
        if not isinstance(value, dict):
            raise ConfigError(f"rule_guided_music.{key} must encode an object")
