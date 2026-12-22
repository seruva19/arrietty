"""Configuration for Seed-VC.

Zero-shot voice conversion: give it a few seconds of a target voice and it re-sings or
re-speaks other audio in that voice, with no per-speaker training.

The "prompt" is the whole mechanism and is worth being precise about, because it is not
a prompt in the text sense. The model is given a stretch of the target voice as the
opening of its own input, and asked to continue in that voice using content taken from
somewhere else. So `prompt_seconds` is how much reference voice it hears, and the
conversion quality depends on it directly.

One training detail is exposed because it is the objective rather than a tuning knob.
Upstream perturbs the timbre of each training clip with an OpenVoice converter and
trains the model to rebuild the original from the *perturbed* content plus the original
speaker embedding. That is what forces the content encoder's output to carry content
and not voice. With `timbre_perturbation: false` the model trains against its own
unperturbed content, which may increase timbre leakage and affect conversion quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("seedvc-xlsr-tiny",)

# The released `xlsr_tiny` preset's own geometry. Not adjustable: the checkpoint's
# mel head and the vocoder both assume it.
SAMPLE_RATE = 22050
HOP_LENGTH = 256
N_MELS = 80


@dataclass(slots=True)
class SeedVcConfig:
    audio_column: str = "audio_path"

    # --- training ---
    clip_seconds: float = 6.0
    # The objective, not a knob. See the module docstring.
    timbre_perturbation: bool = True
    # Upstream draws the prompt length uniformly and zeroes it one time in ten, so the
    # model also learns to work with no reference at all.
    no_prompt_probability: float = 0.1

    # --- conversion ---
    # Seconds of the target voice the model hears as its reference.
    prompt_seconds: float = 3.0
    reference_audio: Path | None = None
    source_audio: Path | None = None
    # Flow-matching solver steps.
    inference_steps: int = 25
    # Classifier-free guidance over the speaker embedding.
    guidance_scale: float = 0.7

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "SeedVcConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path")),
            clip_seconds=float(data.get("clip_seconds", 6.0)),
            timbre_perturbation=bool(data.get("timbre_perturbation", True)),
            no_prompt_probability=float(data.get("no_prompt_probability", 0.1)),
            prompt_seconds=float(data.get("prompt_seconds", 3.0)),
            reference_audio=_coerce_path(data.get("reference_audio"), base_dir=base_dir),
            source_audio=_coerce_path(data.get("source_audio"), base_dir=base_dir),
            inference_steps=int(data.get("inference_steps", 25)),
            guidance_scale=float(data.get("guidance_scale", 0.7)),
        )

    @property
    def clip_frames(self) -> int:
        """Mel frames in a training clip, at the checkpoint's hop."""
        return int(self.clip_seconds * SAMPLE_RATE) // HOP_LENGTH


def validate_seedvc_config(config: Any, *, deferred_audio_input: bool = False) -> None:
    section = getattr(config, "seedvc")
    if config.dataset.manifest_csv is None and (
        config.run_mode == "train" or (section.source_audio is None and not deferred_audio_input)
    ):
        raise ConfigError("Seed-VC requires dataset.manifest_csv or, for generation, seedvc.source_audio")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Seed-VC variant; expected one of {', '.join(VARIANTS)}")

    if section.clip_seconds <= 0:
        raise ConfigError("seedvc.clip_seconds must be positive")
    if section.clip_frames < 16:
        raise ConfigError(
            f"seedvc.clip_seconds {section.clip_seconds} is only "
            f"{section.clip_frames} mel frames; there is no room for a prompt and a "
            f"target inside it"
        )
    if not 0 <= section.no_prompt_probability < 1:
        raise ConfigError("seedvc.no_prompt_probability must be in [0, 1)")
    if section.prompt_seconds <= 0:
        raise ConfigError(
            "seedvc.prompt_seconds must be positive: the reference voice IS the "
            "conditioning, and with none of it there is nothing to convert towards"
        )
    if section.prompt_seconds >= section.clip_seconds:
        raise ConfigError(
            f"seedvc.prompt_seconds {section.prompt_seconds} leaves nothing of a "
            f"{section.clip_seconds}s clip to convert"
        )
    if section.inference_steps <= 0:
        raise ConfigError("seedvc.inference_steps must be positive")
    if not 0 <= section.guidance_scale <= 5:
        raise ConfigError("seedvc.guidance_scale must be in [0, 5]")
