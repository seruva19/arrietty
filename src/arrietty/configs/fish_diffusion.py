"""Configuration for Fish Diffusion: diffusion singing voice conversion (fishaudio/fish-diffusion, release v2.0.0).

The release (`content-vec-pretrained-v1.ckpt`, 300,000 steps on about 100 hours of about 100 singers) is DiffSVC v2: a
256-d linear projection of ContentVec units (layer 9 through `final_proj`), a linear embedding of log2 pitch and one of
the pitch-shift augmentation's key shift, summed and fed as the condition of a 20-layer WaveNet denoiser (55.0 M
parameters) that predicts the noise of a 1,000-step linear-schedule Gaussian diffusion over a 128-bin log10 mel at
44.1 kHz, hop 512. Conversion samples with PLMS every 10 steps and renders the mel with the NSF-HiFiGAN the release
carries inside its own state dict.

Implementation details (see vendor/FishDiffusion/UPSTREAM_NOTICE.md):

* The objective is `GaussianDiffusion.train_step`: a uniform timestep per item, smoothed-L1 between the drawn noise and
  the denoiser's prediction, padded frames of the prediction zeroed (the noise is not). AdamW (0.9, 0.98), eps 1e-9,
  weight decay 0.01, gradient clipping 0.5 and the release's own fine-tune schedule (warm-up cosine, 1e-5 -> 4e-4 over
  1,000 steps, down to 1e-4 at 5,000) come from the configuration attached to the release.
* The release has no speaker embedding: `train.py --pretrained` loads it with `strict=False`, so the fine-tune's speaker
  table starts fresh, as it does here.
* Pitch: the attached configuration extracts with Praat (`parselmouth`, GPL-3.0). World harvest, fish-diffusion's own
  `HarvestPitchExtractor`, replaces it, with the same 40-2000 Hz range and the unvoiced frames interpolated.
* ContentVec comes from the MIT Transformers port `lengyue233/content-vec-best`, whose 212 tensors are byte-identical to
  the `content-vec-best-legacy-500.pt` upstream reads through fairseq.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("fish-diffusion-content-vec-v1",)

SAMPLE_RATE = 44_100
HOP_LENGTH = 512
N_FFT = WIN_LENGTH = 2_048
F_MIN, F_MAX = 40.0, 16_000.0
MEL_CHANNELS = 128
HIDDEN_SIZE = 256
CONTENT_SAMPLE_RATE = 16_000
CONTENT_LAYER = 9  # fairseq `extract_features(output_layer=9)`: the output of the ninth transformer layer
CONTENT_MIN_SAMPLES = 400  # ContentVec's convolutional front end needs at least one 25 ms window
TIMESTEPS = 1_000
MAX_BETA = 0.01
SPEC_MIN, SPEC_MAX = -5.0, 0.0
SAMPLER_INTERVAL = 10
F0_MIN, F0_MAX = 40.0, 2_000.0  # the attached fine-tune configuration's pitch range
BETAS = (0.9, 0.98)
EPS = 1e-9
LR_START, LR_MIN = 1e-5, 1e-4
DECAY_STEPS = 5_000
KEY_SHIFT_RANGE = 5.0
AUGMENTATION_PROBABILITY = 1.5
SILENCE_TOP_DB = 60
MAX_SLICE_SECONDS = 30.0
LOUDNESS_LUFS, PEAK_DB = -23.0, -1.0
MAX_CLIP_SECONDS = 30.0


@dataclass(slots=True)
class FishDiffusionConfig:
    audio_column: str = "audio_path"
    speaker_column: str = "speaker"
    # upstream's RandomPitchShifting: each clip once as recorded plus 1.5 expected copies shifted by U(-5, 5) semitones
    pitch_augmentation: bool = True
    augmentation_probability: float = AUGMENTATION_PROBABILITY
    key_shift_range: float = KEY_SHIFT_RANGE
    min_learning_rate: float = LR_MIN
    decay_steps: int = DECAY_STEPS

    # --- generation ---
    source_path: Path | None = None
    speaker: str = ""
    key_shift: float = 0.0
    sampler_interval: int = SAMPLER_INTERVAL
    silence_top_db: int = SILENCE_TOP_DB
    max_slice_seconds: float = MAX_SLICE_SECONDS
    loudness_norm: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "FishDiffusionConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            speaker_column=str(data.get("speaker_column", "speaker") or "speaker"),
            pitch_augmentation=bool(data.get("pitch_augmentation", True)),
            augmentation_probability=float(data.get("augmentation_probability", AUGMENTATION_PROBABILITY)),
            key_shift_range=float(data.get("key_shift_range", KEY_SHIFT_RANGE)),
            min_learning_rate=float(data.get("min_learning_rate", LR_MIN)),
            decay_steps=int(data.get("decay_steps", DECAY_STEPS)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            speaker=str(data.get("speaker", "") or ""),
            key_shift=float(data.get("key_shift", 0.0)),
            sampler_interval=int(data.get("sampler_interval", SAMPLER_INTERVAL)),
            silence_top_db=int(data.get("silence_top_db", SILENCE_TOP_DB)),
            max_slice_seconds=float(data.get("max_slice_seconds", MAX_SLICE_SECONDS)),
            loudness_norm=bool(data.get("loudness_norm", True)),
        )


def validate_fish_diffusion_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Fish Diffusion variant; expected one of {', '.join(VARIANTS)}")
    section = config.fish_diffusion
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Fish Diffusion training requires dataset.manifest_csv")
    if not 0.0 <= section.augmentation_probability <= 4.0:
        raise ConfigError("fish_diffusion.augmentation_probability is the expected number of shifted copies per clip, within [0, 4]")
    if not 0.0 <= section.key_shift_range <= 12.0:
        raise ConfigError("fish_diffusion.key_shift_range is in semitones and must be within [0, 12]")
    if not 0.0 < section.min_learning_rate:
        raise ConfigError("fish_diffusion.min_learning_rate must be positive")
    if section.decay_steps <= config.trainer.warmup_steps:
        raise ConfigError("fish_diffusion.decay_steps must exceed trainer.warmup_steps: the cosine decays between them")
    if section.sampler_interval not in (1, 2, 5, 10, 20, 25, 50, 100):
        raise ConfigError("fish_diffusion.sampler_interval must divide 1000 timesteps: 1 (DDPM) or 2, 5, 10, 20, 25, 50, 100 (PLMS)")
    if not -24 <= section.key_shift <= 24:
        raise ConfigError("fish_diffusion.key_shift is in semitones and must be within [-24, 24]")
    if not 1.0 <= section.max_slice_seconds <= 60.0:
        raise ConfigError("fish_diffusion.max_slice_seconds must be within [1, 60]")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"fish_diffusion.source_path does not exist: {section.source_path}")
