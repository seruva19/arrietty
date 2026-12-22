"""Configuration for Musika: fast unconditional music generation with a GAN over autoencoder latents (ISMIR 2022).

A two-stage autoencoder turns 44.1 kHz stereo audio into 64-d latent vectors per channel at 44100 / 4096 = 10.77 Hz
(STFT hop 256, then 16x in time). A generator maps a sequence of interpolated random coordinates (64-d coordinate +
64-d style vector per step) to 256 latent steps (128 for `misc-small`) of both channels, and a critic scores such
sequences. Chunks whose coordinates continue each other join without seams, which is how Musika generates any length.

Implementation details (see vendor/Musika/UPSTREAM_NOTICE.md):

* The released models are Keras h5 weights; they are converted to safetensors and run on a PyTorch restatement of
  upstream's `models.py`, with the released tensor layout mapped into the PyTorch implementation.
* The objective is upstream's `train.py`: hinge critic loss with an R1 gradient penalty whose weight
  (`gp_max_weight` x -switch) adapts on the fly, and the generator's `-mean(critic(fake))`; Adam with beta_1 0.5 and
  Keras' epsilon placement; an EMA of the generator (decay 0.999) is the model that generates. Fine-tuning continues
  the released generator, critic, switch and both optimisers' moments, as `musika_train.py --load_path` does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("misc", "techno", "misc-small")
SMALL_VARIANTS = frozenset({"misc-small"})

SAMPLE_RATE = 44_100
HOP = 256  # STFT hop; window and FFT are 4 x hop
N_FFT = 4 * HOP
SHAPE = 128  # spectrogram frames per decoder / encoder2 block
WINDOW = 64  # frames per first-stage decoder window
LATDEPTH = 64  # latent depth per channel
COORDDEPTH = 64  # coordinate and style vector depth
BASE_CHANNELS = 128
TIME_COMPRESSION = 16  # frames per latent step
MU_RESCALE, SIGMA_RESCALE = -25.0, 75.0
MAX_LAT_LEN = 512  # parse_train.py: latent rows per training array
TOTSAMPLES = 300_000  # parse_train.py: samples per epoch
GP_MAX_WEIGHT = 10.0
EMA_DECAY = 0.999
ADAM_BETAS = (0.5, 0.999)  # models.py under mixed precision, upstream's default on a GPU
ADAM_EPSILON = 1e-7  # Keras' default
SWITCH_RATE, SWITCH_STABLE = 1e-4, 0.9
TRUNCATION = 2.0
SPLIT_SECONDS = 5 * 60  # utils_encode.py splits longer files


def latent_length(variant: str) -> int:
    return 128 if variant in SMALL_VARIANTS else 256


def minimum_samples() -> int:
    """utils_encode.py's gate: a file must be longer than 2 blocks of frames plus 3 hops."""
    return HOP * SHAPE * 2 + 3 * HOP


@dataclass(slots=True)
class MusikaConfig:
    audio_column: str = "audio_path"
    max_lat_len: int = MAX_LAT_LEN
    samples_per_epoch: int = TOTSAMPLES
    gp_max_weight: float = GP_MAX_WEIGHT
    ema_decay: float = EMA_DECAY
    restore_optimizer: bool = True

    # --- generation ---
    truncation: float = TRUNCATION

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Any = None) -> "MusikaConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            max_lat_len=int(data.get("max_lat_len", MAX_LAT_LEN)),
            samples_per_epoch=int(data.get("samples_per_epoch", TOTSAMPLES)),
            gp_max_weight=float(data.get("gp_max_weight", GP_MAX_WEIGHT)),
            ema_decay=float(data.get("ema_decay", EMA_DECAY)),
            restore_optimizer=bool(data.get("restore_optimizer", True)),
            truncation=float(data.get("truncation", TRUNCATION)),
        )


def validate_musika_config(config: Any) -> None:
    variant = config.trainer.model_variant
    if variant not in VARIANTS:
        raise ConfigError(f"Unsupported Musika variant; expected one of {', '.join(VARIANTS)}")
    section = config.musika
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Musika training requires dataset.manifest_csv")
    if section.max_lat_len <= latent_length(variant):
        # data.py crops with tf.random.uniform((), 0, max_lat_len - latlen), which needs a non-empty range
        raise ConfigError(f"musika.max_lat_len must exceed the {latent_length(variant)} latent steps the model trains on")
    if section.samples_per_epoch < max(1, config.trainer.batch_size):
        raise ConfigError("musika.samples_per_epoch must hold at least one batch")
    if section.gp_max_weight < 0:
        raise ConfigError("musika.gp_max_weight cannot be negative")
    if not 0.0 <= section.ema_decay < 1.0:
        raise ConfigError("musika.ema_decay must be in [0, 1)")
    if not 0.0 < section.truncation <= 4.0:
        raise ConfigError("musika.truncation is the bound of the truncated normal and must be in (0, 4]")
    if config.eval.duration_seconds <= 0:
        raise ConfigError("eval.duration_seconds must be positive for Musika generation")
