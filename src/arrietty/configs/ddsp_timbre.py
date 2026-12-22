"""Configuration for DDSP timbre transfer (magenta/ddsp): pitch and loudness drive a harmonic-plus-noise synthesiser.

Not DDSP-SVC (`ddsp_svc`, a different project that converts singing with content units). This is Magenta's original
solo-instrument autoencoder from "DDSP: Differentiable Digital Signal Processing" (ICLR 2020), as its timbre-transfer
colab ships it: CREPE f0 and A-weighted loudness at 250 frames/s feed a 512-unit GRU decoder whose outputs set a 60-
harmonic additive synthesiser, a 65-band filtered-noise synthesiser and a learned 3 s reverb, at 16 kHz. The released
checkpoints are five instruments (violin, two flutes, trumpet, tenor saxophone); fine-tuning one on recordings of
another sound teaches it that timbre, and generation re-synthesises any monophonic recording's pitch and loudness in it.

Implementation details (see vendor/DDSP/UPSTREAM_NOTICE.md):

* Upstream is TensorFlow. This backend implements the model, signal processing, CREPE decoding, and spectral loss in
  PyTorch while preserving the released checkpoint's tensor and signal contracts.
* Objective and optimiser are the operative config's: multi-scale spectral loss (L1 of magnitudes and log magnitudes
  at FFT sizes 2048 ... 64), Adam at 3e-4 decayed by 0.98 every 10k steps, gradients clipped to global norm 3, batch 32.
  A fine-tune restores the whole checkpoint, as `ddsp_run --restore_dir` does (Adam's slots and step included).
* Training examples follow `ddsp_prepare_tfrecord`'s defaults: 16 kHz audio cut into 20 s chunks (the last one zero-
  padded), CREPE with Viterbi at 250 frames/s on 'same' padding, 4 s windows every 1 s.
* The colab's optional auto-adjust needs `dataset_statistics.pkl`, a pickled scikit-learn object; it is not provisioned.
  Its manual controls are: a pitch shift (here in semitones) and a loudness shift that the model ignores, because the
  preprocessor recomputes loudness from the audio (so it is not offered).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("solo-violin", "solo-flute", "solo-flute2", "solo-trumpet", "solo-tenor-saxophone")

SAMPLE_RATE = 16_000
FRAME_RATE = 250
HOP = SAMPLE_RATE // FRAME_RATE
EXAMPLE_SECONDS, HOP_SECONDS, CHUNK_SECONDS = 4.0, 1.0, 20.0
LEARNING_RATE, BATCH_SIZE, GRAD_CLIP_NORM = 3e-4, 32, 3.0
LR_DECAY_STEPS, LR_DECAY_RATE = 10_000, 0.98
MAX_F0_HZ = 4698.636  # librosa.midi_to_hz(110): the colab's `shift_f0` clips there
MAX_KEY_SHIFT = 36.0


@dataclass(slots=True)
class DDSPTimbreConfig:
    audio_column: str = "audio_path"
    example_seconds: float = EXAMPLE_SECONDS
    hop_seconds: float = HOP_SECONDS
    resume_optimizer: bool = True

    # --- generation ---
    source_path: Path | None = None
    key_shift: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DDSPTimbreConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            example_seconds=float(data.get("example_seconds", EXAMPLE_SECONDS)),
            hop_seconds=float(data.get("hop_seconds", HOP_SECONDS)),
            resume_optimizer=bool(data.get("resume_optimizer", True)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            key_shift=float(data.get("key_shift", 0.0)),
        )


def _whole_frames(seconds: float) -> bool:
    return abs(seconds * FRAME_RATE - round(seconds * FRAME_RATE)) < 1e-9


def validate_ddsp_timbre_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported DDSP timbre variant; expected one of {', '.join(VARIANTS)}")
    section = config.ddsp_timbre
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("DDSP timbre training requires dataset.manifest_csv")
    if not (1.0 <= section.example_seconds <= CHUNK_SECONDS and _whole_frames(section.example_seconds)):
        raise ConfigError("ddsp_timbre.example_seconds must be 1-20 s in whole 4 ms frames (upstream trains on 4 s)")
    if not (0.0 < section.hop_seconds <= section.example_seconds and _whole_frames(section.hop_seconds)):
        raise ConfigError("ddsp_timbre.hop_seconds must be positive, whole 4 ms frames and at most example_seconds")
    if not -MAX_KEY_SHIFT <= section.key_shift <= MAX_KEY_SHIFT:
        raise ConfigError(f"ddsp_timbre.key_shift is in semitones and must be within [-{MAX_KEY_SHIFT:g}, {MAX_KEY_SHIFT:g}]")
    if config.trainer.precision not in ("fp32", "no"):
        raise ConfigError("DDSP timbre trains in float32, as upstream does: set trainer.precision to fp32")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"ddsp_timbre.source_path does not exist: {section.source_path}")
