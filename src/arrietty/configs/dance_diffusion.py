"""Configuration for Dance Diffusion.

Dance Diffusion trains on audio without captions.

That absence shapes the configuration. There is no prompt, no guidance scale and no
negative prompt, because there is nothing to condition on - the model has no
cross-attention. What replaces them is the sampler length and, for variation, how much
of a source recording to keep.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = (
    "maestro-150k",
    "unlocked-250k",
    "honk-140k",
    "glitch-440k",
    "jmann-small-190k",
    "jmann-large-580k",
)

# `unconditional` samples from noise; `variation` re-noises a source clip and denoises
# it back, which is the model's only way of being steered.
GENERATION_MODES = ("unconditional", "variation")


@dataclass(slots=True)
class DanceDiffusionConfig:
    audio_column: str = "audio_path"

    # Clip length in samples. Left at 0 it follows the checkpoint's own `sample_size`,
    # which differs per variant - 4.096s at 16 kHz for maestro, 1.365s at 48 kHz for
    # glitch - so there is no single right default to hard-code.
    sample_size: int = 0
    # Random crop per epoch rather than always the opening of the file.
    random_crop: bool = True

    generation_mode: str = "unconditional"
    num_inference_steps: int = 100
    # `variation` only: how far back towards noise the source is pushed, in [0, 1].
    # At 1.0 nothing of the source survives and it is an unconditional sample.
    variation_strength: float = 0.6
    variation_source: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DanceDiffusionConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path")),
            sample_size=int(data.get("sample_size", 0)),
            random_crop=bool(data.get("random_crop", True)),
            generation_mode=str(data.get("generation_mode", "unconditional")),
            num_inference_steps=int(data.get("num_inference_steps", 100)),
            variation_strength=float(data.get("variation_strength", 0.6)),
            variation_source=_coerce_path(data.get("variation_source"), base_dir=base_dir),
        )


def validate_dance_diffusion_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Dance Diffusion training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Dance Diffusion variant; expected one of {', '.join(VARIANTS)}")
    section = getattr(config, "dance_diffusion")

    if section.sample_size < 0:
        raise ConfigError("dance_diffusion.sample_size cannot be negative")
    if section.sample_size and section.sample_size % 2048:
        # The UNet downsamples thirteen times over; a length that does not survive the
        # stack fails inside the model with a shape error that names no cause.
        raise ConfigError(
            f"dance_diffusion.sample_size must be a multiple of 2048 to survive the "
            f"UNet's downsampling stack; {section.sample_size} is not"
        )
    if section.generation_mode not in GENERATION_MODES:
        raise ConfigError(
            f"dance_diffusion.generation_mode must be one of {', '.join(GENERATION_MODES)}"
        )
    if section.num_inference_steps <= 0:
        raise ConfigError("dance_diffusion.num_inference_steps must be positive")
    if not 0 < section.variation_strength <= 1:
        raise ConfigError("dance_diffusion.variation_strength must be in (0, 1]")
    if section.generation_mode == "variation" and section.variation_source is None:
        raise ConfigError(
            "dance_diffusion.generation_mode='variation' needs variation_source: there "
            "is no prompt here, so the source recording is the only thing to vary"
        )
