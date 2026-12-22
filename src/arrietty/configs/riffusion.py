"""Configuration for Riffusion.

Riffusion is Stable Diffusion 1.5 whose images are mel spectrograms, so its
configuration is unlike every other backend here: the controls that matter are the
STFT and mel geometry, because they define what the pixels *mean*. Feed it a
spectrogram computed with a different hop or a different mel range and training still
runs, the loss still falls, and the audio that comes back is noise.

The defaults are the released `SpectrogramParams` verbatim. They are exposed rather
than hard-coded because the upstream repository notes the mel range was meant to move
to [20, 20000] for later models, so a user with a retrained checkpoint needs them - but
changing them for the released weights is a mistake, and the doc string says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("riffusion-base",)

# The VAE downsamples by 8 and the UNet by a further 8, so both image dimensions have
# to be divisible by 8 for the latent to survive the round trip.
LATENT_DIVISOR = 8


@dataclass(slots=True)
class RiffusionConfig:
    # --- spectrogram geometry: the released SpectrogramParams ---
    sample_rate: int = 44100
    step_size_ms: int = 10
    window_duration_ms: int = 100
    padded_duration_ms: int = 400
    num_frequencies: int = 512
    min_frequency: int = 0
    max_frequency: int = 10000
    power_for_image: float = 0.25
    # The decoder has no way to know the peak of the original spectrogram, so upstream
    # fixes it. Output is normalised afterwards, which makes this a gain constant.
    max_value: float = 30e6
    # Width in pixels = time steps. At a 10 ms hop, 512 columns is 5.12 s.
    image_width: int = 512

    # --- diffusion sampling ---
    num_inference_steps: int = 50
    guidance_scale: float = 7.0
    negative_prompt: str = ""
    prompt: str = ""

    # --- reconstruction ---
    num_griffin_lim_iters: int = 32
    stereo: bool = False

    caption_column: str = "caption"
    audio_column: str = "audio_path"
    soundfont_path: Path | None = None

    @property
    def n_fft(self) -> int:
        return int(self.padded_duration_ms / 1000.0 * self.sample_rate)

    @property
    def win_length(self) -> int:
        return int(self.window_duration_ms / 1000.0 * self.sample_rate)

    @property
    def hop_length(self) -> int:
        return int(self.step_size_ms / 1000.0 * self.sample_rate)

    @property
    def clip_seconds(self) -> float:
        """How much audio one image holds."""
        return self.image_width * self.hop_length / self.sample_rate

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "RiffusionConfig":
        data = payload or {}
        return cls(
            sample_rate=int(data.get("sample_rate", 44100)),
            step_size_ms=int(data.get("step_size_ms", 10)),
            window_duration_ms=int(data.get("window_duration_ms", 100)),
            padded_duration_ms=int(data.get("padded_duration_ms", 400)),
            num_frequencies=int(data.get("num_frequencies", 512)),
            min_frequency=int(data.get("min_frequency", 0)),
            max_frequency=int(data.get("max_frequency", 10000)),
            power_for_image=float(data.get("power_for_image", 0.25)),
            max_value=float(data.get("max_value", 30e6)),
            image_width=int(data.get("image_width", 512)),
            num_inference_steps=int(data.get("num_inference_steps", 50)),
            guidance_scale=float(data.get("guidance_scale", 7.0)),
            negative_prompt=str(data.get("negative_prompt", "")),
            prompt=str(data.get("prompt", "")),
            num_griffin_lim_iters=int(data.get("num_griffin_lim_iters", 32)),
            stereo=bool(data.get("stereo", False)),
            caption_column=str(data.get("caption_column", "caption")),
            audio_column=str(data.get("audio_column", "audio_path")),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_riffusion_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Riffusion training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Riffusion model variant; expected one of {', '.join(VARIANTS)}")
    section = getattr(config, "riffusion")

    for dimension, value in (("num_frequencies", section.num_frequencies), ("image_width", section.image_width)):
        if value <= 0 or value % LATENT_DIVISOR:
            raise ConfigError(
                f"riffusion.{dimension} must be a positive multiple of {LATENT_DIVISOR}: the image "
                f"passes through an 8x-downsampling VAE, and {value} does not survive it"
            )
    if section.sample_rate <= 0 or section.step_size_ms <= 0:
        raise ConfigError("Riffusion sample_rate and step_size_ms must be positive")
    if not 0 <= section.min_frequency < section.max_frequency:
        raise ConfigError("Riffusion requires 0 <= min_frequency < max_frequency")
    if section.max_frequency > section.sample_rate / 2:
        raise ConfigError(
            f"riffusion.max_frequency {section.max_frequency} is above the Nyquist limit "
            f"{section.sample_rate // 2} for sample_rate {section.sample_rate}"
        )
    if section.window_duration_ms > section.padded_duration_ms:
        raise ConfigError("riffusion.window_duration_ms cannot exceed padded_duration_ms")
    if not 0 < section.power_for_image <= 1:
        raise ConfigError("riffusion.power_for_image must be in (0, 1]")
    if section.max_value <= 0:
        raise ConfigError("riffusion.max_value must be positive")
    if section.num_inference_steps <= 0:
        raise ConfigError("riffusion.num_inference_steps must be positive")
    if section.guidance_scale < 1.0:
        raise ConfigError("riffusion.guidance_scale below 1.0 disables classifier-free guidance entirely")
    if section.num_griffin_lim_iters <= 0:
        raise ConfigError("riffusion.num_griffin_lim_iters must be positive")
