"""Configuration for VampNet.

VampNet vamps: it takes a recording, throws away some of its tokens, and re-imagines
them while the rest hold the piece in place. Arrietty can already generate audio and
vary it wholesale with Dance Diffusion, but nothing here could keep part of a recording
fixed and rewrite the rest.

So the controls are the *mask* - which tokens survive - rather than a prompt. The
periodic mask is the characteristic one: keep every Nth timestep and resample the rest,
which preserves the rhythm and the broad harmony while replacing the texture.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("vampnet-base",)

# The two released stages. `coarse` writes the first four codebooks; `coarse2fine`
# fills the remaining ten from them.
STAGES = ("coarse", "coarse2fine", "both")


@dataclass(slots=True)
class VampNetConfig:
    audio_column: str = "audio_path"

    # Training. A clip is this many seconds of audio at the codec's 44.1 kHz.
    clip_seconds: float = 10.0
    stage: str = "coarse"

    # --- the mask, which is the whole control surface ---
    # Keep every Nth timestep. 0 disables the periodic mask.
    periodic_prompt: int = 7
    # Keep the first N codebooks untouched, so only the fine detail is rewritten.
    upper_codebook_mask: int = 3
    # Seconds of the source held fixed at each end.
    prefix_seconds: float = 0.0
    suffix_seconds: float = 0.0
    # Randomly drop kept tokens, which loosens a strict periodic grid.
    mask_dropout: float = 0.0

    # --- sampling ---
    sampling_steps: int = 12
    temperature: float = 1.0
    typical_filtering: bool = True
    typical_mass: float = 0.15
    top_p: float = 0.0

    variation_source: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "VampNetConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path")),
            clip_seconds=float(data.get("clip_seconds", 10.0)),
            stage=str(data.get("stage", "coarse")),
            periodic_prompt=int(data.get("periodic_prompt", 7)),
            upper_codebook_mask=int(data.get("upper_codebook_mask", 3)),
            prefix_seconds=float(data.get("prefix_seconds", 0.0)),
            suffix_seconds=float(data.get("suffix_seconds", 0.0)),
            mask_dropout=float(data.get("mask_dropout", 0.0)),
            sampling_steps=int(data.get("sampling_steps", 12)),
            temperature=float(data.get("temperature", 1.0)),
            typical_filtering=bool(data.get("typical_filtering", True)),
            typical_mass=float(data.get("typical_mass", 0.15)),
            top_p=float(data.get("top_p", 0.0)),
            variation_source=_coerce_path(data.get("variation_source"), base_dir=base_dir),
        )


def validate_vampnet_config(config: Any) -> None:
    section = getattr(config, "vampnet")
    if config.dataset.manifest_csv is None and (
        config.run_mode == "train" or section.variation_source is None
    ):
        raise ConfigError("VampNet requires dataset.manifest_csv or, for generation, vampnet.variation_source")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported VampNet variant; expected one of {', '.join(VARIANTS)}")

    if section.stage not in STAGES:
        raise ConfigError(f"vampnet.stage must be one of {', '.join(STAGES)}")
    if section.clip_seconds <= 0:
        raise ConfigError("vampnet.clip_seconds must be positive")
    if section.periodic_prompt < 0:
        raise ConfigError("vampnet.periodic_prompt cannot be negative; 0 disables it")
    # The coarse model writes four codebooks, so holding all four fixed leaves it
    # nothing to do - a run that produces the source back, unchanged.
    if not 0 <= section.upper_codebook_mask <= 14:
        raise ConfigError("vampnet.upper_codebook_mask must be between 0 and 14")
    if section.prefix_seconds < 0 or section.suffix_seconds < 0:
        raise ConfigError("vampnet prefix and suffix seconds cannot be negative")
    if section.prefix_seconds + section.suffix_seconds >= section.clip_seconds:
        raise ConfigError(
            f"vampnet.prefix_seconds + suffix_seconds ({section.prefix_seconds} + "
            f"{section.suffix_seconds}) leaves nothing of the {section.clip_seconds}s "
            f"clip to rewrite"
        )
    if not 0 <= section.mask_dropout < 1:
        raise ConfigError("vampnet.mask_dropout must be in [0, 1)")
    if section.sampling_steps <= 0:
        raise ConfigError("vampnet.sampling_steps must be positive")
    if section.temperature <= 0:
        raise ConfigError("vampnet.temperature must be positive")
    if not 0 < section.typical_mass <= 1:
        raise ConfigError("vampnet.typical_mass must be in (0, 1]")
    if not 0 <= section.top_p <= 1:
        raise ConfigError("vampnet.top_p must be in [0, 1]; 0 disables it")
