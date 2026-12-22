"""Configuration for Spectrogram Diffusion.

This is a neural synthesiser: it renders a score to audio. Every symbolic backend in
the catalogue - NotaGen, MuPT, MIDI-LLM, MuseMorphose, the Anticipatory Music
Transformer and the rest - currently plays its output through a sine synth or a
SoundFont. This renders it with a model instead.

Its dataset is paired, like Pop2Piano's, but the other way round: a MIDI file and the
recording of it, with the audio as the target rather than the input.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.assets.vendor import bundled_auxiliary_source

VARIANTS = ("music-spectrogram-diffusion",)

# The decoder works on fixed segments; the pipeline hard-codes the length.
TARGET_FEATURE_LENGTH = 256
EXAMPLE_SOURCE = "vendor/ArriettyExamples/synthetic_phrase.mid"
EXAMPLE_SOURCE_SHA256 = "e379bad8a39239d415b40553b7755766ad12df92389500956991dffbd6663df0"


def _verified_example(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXAMPLE_SOURCE_SHA256:
        raise ConfigError(
            f"Pinned Spectrogram Diffusion example score changed: {path} "
            f"(expected SHA-256 {EXAMPLE_SOURCE_SHA256}, got {digest})"
        )
    return path


def _midi_source_path(value: Any, base_dir: Path) -> Path | None:
    if not value:
        return None
    candidate = (base_dir / str(value)).resolve()
    if str(value) == EXAMPLE_SOURCE:
        if candidate.is_file():
            return _verified_example(candidate)
        bundled = bundled_auxiliary_source("ArriettyExamples") / "synthetic_phrase.mid"
        if bundled.is_file():
            return _verified_example(bundled)
    return candidate


@dataclass(slots=True)
class SpectrogramDiffusionConfig:
    midi_column: str = "midi_path"
    audio_column: str = "audio_path"

    # Segments per training example. One segment is 256 mel frames at a hop of 320,
    # which is 5.12 seconds at 16 kHz.
    max_segments: int = 4
    # Feed the previous segment's true mel as context, as the sampler feeds its own
    # previous prediction. Turning this off trains every segment as if it opened the
    # piece, and the seams between segments stop being learnt.
    context_conditioning: bool = True

    num_inference_steps: int = 100
    # Generation: how much of the score to render, in segments. 0 renders all of it.
    max_generated_segments: int = 0

    midi_source: Path | None = None

    @classmethod
    def from_dict(
        cls, payload: dict[str, Any] | None, *, base_dir: Path
    ) -> "SpectrogramDiffusionConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path")),
            audio_column=str(data.get("audio_column", "audio_path")),
            max_segments=int(data.get("max_segments", 4)),
            context_conditioning=bool(data.get("context_conditioning", True)),
            num_inference_steps=int(data.get("num_inference_steps", 100)),
            max_generated_segments=int(data.get("max_generated_segments", 0)),
            midi_source=_midi_source_path(data.get("midi_source"), base_dir),
        )


def validate_spectrogram_diffusion_config(config: Any) -> None:
    section = getattr(config, "spectrogram_diffusion")
    if config.dataset.manifest_csv is None and (
        config.run_mode == "train" or section.midi_source is None
    ):
        raise ConfigError("Spectrogram Diffusion requires dataset.manifest_csv or, for generation, spectrogram_diffusion.midi_source")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported variant; expected one of {', '.join(VARIANTS)}")

    if section.max_segments <= 0:
        raise ConfigError("spectrogram_diffusion.max_segments must be positive")
    if section.num_inference_steps <= 0:
        raise ConfigError("spectrogram_diffusion.num_inference_steps must be positive")
    if section.max_generated_segments < 0:
        raise ConfigError(
            "spectrogram_diffusion.max_generated_segments cannot be negative; 0 renders "
            "the whole score"
        )
