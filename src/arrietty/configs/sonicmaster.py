"""Configuration for SonicMaster.

Music restoration and mastering from a plain-language instruction: *"dereverb this"*,
*"make the bass louder"*, *"reduce the roominess or echo"*, *"disentangle the left and
right channels"*. It edits a supplied recording and returns the processed audio.

Three parts of the contract are pinned here, because each is silent when wrong.

**The flow starts at the degraded audio, not at noise.** `inference_flow` is handed the
*encoded input* as its starting latent and integrates from there. Every other
flow-matching backend in this catalogue starts from Gaussian noise, so the obvious
implementation produces a plausible, well-mastered track that has nothing to do with the
recording that was submitted. Nothing errors; the output is simply a different piece of
music.

**Stereo is mandatory.** The Oobleck VAE is stereo, so mono input is duplicated to two
channels and anything wider is truncated to the first two. A mono file that silently
becomes dual-mono is fine; what is not fine is assuming the model preserves a channel
count it never had.

**The overlap is used twice, for two different things.** Audio is processed in 30-second
chunks with a 10-second overlap. The tail of each decoded chunk is re-encoded and passed
to the next chunk as `audiocond_latents` - conditioning, so the next chunk continues the
same mastering decisions - *and* the same region is crossfaded when the chunks are
stitched. Shortening the overlap therefore weakens the continuity and the crossfade at
once.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.assets.vendor import bundled_auxiliary_source

VARIANTS = ("sonicmaster",)

# From `configs/tangoflux_config.yaml`. Baked into the released weights.
NUM_LAYERS = 6
NUM_SINGLE_LAYERS = 18
IN_CHANNELS = 64
ATTENTION_HEAD_DIM = 128
JOINT_ATTENTION_DIM = 1024
NUM_ATTENTION_HEADS = 8
AUDIO_SEQ_LEN = 645
MAX_DURATION = 30
TEXT_ENCODER = "google/flan-t5-large"

# Upstream's inference defaults.
SAMPLE_RATE = 44_100
CHUNK_SECONDS = 30
OVERLAP_SECONDS = 10
CHANNELS = 2
EXAMPLE_SOURCE = "vendor/ArriettyExamples/synthetic_phrase.wav"
EXAMPLE_SOURCE_SHA256 = "d1875356d268088b584b98b1c34e7f9e6d7c1a74ca196c90e6f31b40676ef6de"


def _verified_example(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXAMPLE_SOURCE_SHA256:
        raise ConfigError(
            f"Pinned SonicMaster example audio changed: {path} "
            f"(expected SHA-256 {EXAMPLE_SOURCE_SHA256}, got {digest})"
        )
    return path


def _source_audio_path(value: Any, base_dir: Path) -> Path | None:
    if not value:
        return None
    candidate = (base_dir / str(value)).resolve()
    if str(value) == EXAMPLE_SOURCE:
        if candidate.is_file():
            return _verified_example(candidate)
        bundled = bundled_auxiliary_source("ArriettyExamples") / "synthetic_phrase.wav"
        if bundled.is_file():
            return _verified_example(bundled)
        checkout = Path(__file__).resolve().parents[3] / EXAMPLE_SOURCE
        if checkout.is_file():
            return _verified_example(checkout)
    return candidate


@dataclass(slots=True)
class SonicMasterConfig:
    audio_column: str = "audio_path"
    target_column: str = "target_path"
    prompt_column: str = "caption"

    # --- generation ---
    # The recording to master, and what to do to it.
    source_audio: Path | None = None
    prompt: str = "Enhance the input audio"

    chunk_seconds: int = CHUNK_SECONDS
    overlap_seconds: int = OVERLAP_SECONDS
    num_inference_steps: int = 10
    # Upstream's default is 1.0, at which `classifier_free_guidance = guidance_scale >
    # 1.0` is False and the unconditional branch is never computed. So the default
    # setting of the guidance knob turns guidance OFF, which is worth knowing before
    # concluding that raising it does nothing.
    guidance_scale: float = 1.0
    solver: str = "Euler"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "SonicMasterConfig":
        data = payload or {}
        source = data.get("source_audio")
        return cls(
            audio_column=str(data.get("audio_column", "audio_path")),
            target_column=str(data.get("target_column", "target_path")),
            prompt_column=str(data.get("prompt_column", "caption")),
            source_audio=_source_audio_path(source, base_dir),
            prompt=str(data.get("prompt", "Enhance the input audio")),
            chunk_seconds=int(data.get("chunk_seconds", CHUNK_SECONDS)),
            overlap_seconds=int(data.get("overlap_seconds", OVERLAP_SECONDS)),
            num_inference_steps=int(data.get("num_inference_steps", 10)),
            guidance_scale=float(data.get("guidance_scale", 1.0)),
            solver=str(data.get("solver", "Euler")),
        )

    def guidance_is_active(self) -> bool:
        """Upstream's own test: anything at or below 1.0 disables the second branch."""
        return self.guidance_scale > 1.0


def validate_sonicmaster_config(config: Any, *, deferred_audio_input: bool = False) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("SonicMaster training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported SonicMaster variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "sonicmaster")

    if not 0 < section.chunk_seconds <= MAX_DURATION:
        raise ConfigError(
            f"sonicmaster.chunk_seconds must be in (0, {MAX_DURATION}] - the duration "
            f"embedder was fitted over that range and the latent length is fixed at "
            f"{AUDIO_SEQ_LEN} frames"
        )
    if not 0 < section.overlap_seconds < section.chunk_seconds:
        raise ConfigError(
            "sonicmaster.overlap_seconds must be positive and smaller than the chunk: "
            "it is both the conditioning carried into the next chunk and the crossfade "
            "that stitches them"
        )
    if section.num_inference_steps <= 0:
        raise ConfigError("sonicmaster.num_inference_steps must be positive")
    if section.guidance_scale < 0:
        raise ConfigError("sonicmaster.guidance_scale must not be negative")
    if section.solver not in {"Euler", "rk4"}:
        raise ConfigError(
            f"Unknown SonicMaster solver {section.solver!r}; upstream implements Euler "
            f"and rk4"
        )

    if config.run_mode == "train":
        return

    if not deferred_audio_input and section.source_audio is None:
        raise ConfigError(
            "SonicMaster needs audio to work on: set sonicmaster.source_audio. This "
            "model edits a recording rather than generating one."
        )
    if not deferred_audio_input and not Path(section.source_audio).is_file():
        raise ConfigError(f"Source audio does not exist: {section.source_audio}")
    if not section.prompt.strip():
        raise ConfigError(
            "sonicmaster.prompt is required: the instruction is what selects the "
            "enhancement. Upstream's neutral default is 'Enhance the input audio'."
        )
