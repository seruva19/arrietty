"""Configuration for TangoFlux: text -> 44.1 kHz stereo audio up to 30 s, by flow matching.

A FluxTransformer2DModel (6 joint and 18 single blocks) over Stable Audio Open's Oobleck VAE latents
(64 channels, 645 frames for 30 s), conditioned on FLAN-T5-large token states plus one duration token, with a
mean-pooled caption projection. Two releases share the architecture: `tangoflux` (preference-tuned with
CLAP-ranked pairs) and `tangoflux-base` (before that tuning).

Implementation details (see vendor/TangoFlux/UPSTREAM_NOTICE.md):

* The training step: logit-normal timesteps looked up in a 1000-step flow-match schedule,
  `noisy = (1 - sigma) * latents + sigma * noise`, target `noise - latents`, the timestep divided by 1000.
* Clips are the first 30 s, resampled to 44.1 kHz, mono duplicated to stereo, right-padded to 30 s; the
  duration token carries the real length, clamped to 30.
* The shipped config has `uncondition: false`, so upstream never drops captions; classifier-free guidance at
  inference relies on the base model's own unconditional behaviour.
* Upstream's generation without guidance (`guidance_scale <= 1`) raises a TypeError: that branch calls
  `encode_text` with an argument it does not take. Guidance must be above 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from arrietty.configs.music_policies import FlowOptions, flow_options, preference_training
from arrietty.config_base import ConfigError

VARIANTS = ("tangoflux", "tangoflux-base")
SAMPLE_RATE = 44_100
MAX_SECONDS = 30.0
AUDIO_SEQ_LEN = 645
LATENT_CHANNELS = 64
MAX_TEXT_TOKENS = 64

# config.json of both releases, restated; the strict load catches any drift.
MODEL_CONFIG = {
    "num_layers": 6,
    "num_single_layers": 18,
    "in_channels": LATENT_CHANNELS,
    "attention_head_dim": 128,
    "joint_attention_dim": 1024,
    "num_attention_heads": 8,
    "audio_seq_len": AUDIO_SEQ_LEN,
    "max_duration": 30,
    "uncondition": False,
    "text_encoder_name": "google/flan-t5-large",
}
_DEFAULT_PROMPT = "Hammer slowly hitting the wooden table"


@dataclass(slots=True)
class TangoFluxConfig(FlowOptions):
    caption_column: str = "caption"
    audio_column: str = "audio_path"
    # upstream's `uncondition`: blank the text states of 10% of examples
    caption_dropout: bool = False

    # --- generation ---
    prompt: str = _DEFAULT_PROMPT
    seconds: float = 10.0
    steps: int = 25
    guidance_scale: float = 4.5

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "TangoFluxConfig":
        data = payload or {}
        return cls(
            **flow_options(data),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            caption_dropout=bool(data.get("caption_dropout", False)),
            prompt=str(data.get("prompt", _DEFAULT_PROMPT)),
            seconds=float(data.get("seconds", 10.0)),
            steps=int(data.get("steps", 25)),
            guidance_scale=float(data.get("guidance_scale", 4.5)),
        )


def validate_tangoflux_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported TangoFlux variant; expected one of {', '.join(VARIANTS)}")
    section = config.tangoflux
    if config.run_mode == "train" and (config.dataset.manifest_csv is None and not preference_training(config)):
        raise ConfigError("TangoFlux training requires dataset.manifest_csv")
    if not 1.0 <= section.seconds <= MAX_SECONDS:
        raise ConfigError(f"tangoflux.seconds must be in [1, {MAX_SECONDS:g}]: the model's latent covers 30 s")
    if section.steps <= 0:
        raise ConfigError("tangoflux.steps must be positive")
    if not math.isfinite(section.guidance_scale) or section.guidance_scale <= 1.0:
        raise ConfigError("tangoflux.guidance_scale must be above 1: upstream's unguided branch does not run")
