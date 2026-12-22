"""Configuration for FreeSVC: zero-shot multilingual singing voice conversion (ICASSP 2025).

FreeSVC is a VITS-family model at 24 kHz. Content comes from SPIN (HuBERT base with its last two transformer layers
fine-tuned for speaker invariance, 768-d at 20 ms), the voice from the ECAPA2 speaker encoder (192-d), the pitch from a
coarse 256-bin F0 embedding with a voiced/unvoiced embedding, and a trainable language embedding adds one of eleven
language ids to the prior encoder's input. A transformer prior encoder, a normalising flow and a HiFi-GAN decoder render
the waveform. The release (`alefiury/free-svc` `G_00014_0225000.pth`, step 225,000) is the whole synthesiser, the frozen
SPIN and ECAPA2 copies included.

Implementation details (see vendor/FreeSVC/UPSTREAM_NOTICE.md):

* The objective is upstream's `train.py` restated: LSGAN generator score + feature matching x2 + 45 x mel L1 + KL,
  against a multi-period discriminator trained with the LSGAN loss. The release ships no discriminator (upstream's
  README points at FreeVC's `D-freevc-24.pth` on OneDrive, which states no terms of its own); upstream builds a fresh
  `MultiPeriodDiscriminator` when none is given, and so does this backend.
* Pitch: upstream trains and converts with RMVPE, whose weights carry no licence. Harvest (pyworld) replaces it and
  uses upstream's `compute_f0_uv` post-processing, including interpolation across unvoiced frames.
* The pristine ECAPA2 (`Jenthe/ECAPA2`) provides only the TorchScript architecture: the release's copy trained its
  BatchNorm statistics along (upstream puts the whole synthesiser in train mode), and those are the weights used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("freesvc-g-0225000",)

SAMPLE_RATE = 24_000
CONTENT_SAMPLE_RATE = 16_000
HOP_LENGTH = 320  # 13.3 ms at 24 kHz; SPIN's 20 ms frames are stretched onto it (nearest)
FILTER_LENGTH = 1_280
SEGMENT_SIZE = 8_960  # the decoder trains on 28-frame slices
SEGMENT_FRAMES = SEGMENT_SIZE // HOP_LENGTH
MAX_SPECLEN = 128  # config.yaml train.max_speclen: the collate crops to 129 frames, then drops the last
MIN_FRAMES = SEGMENT_FRAMES + 1  # the shortest clip whose crop still holds a decoder slice
C_MEL, C_KL = 45.0, 1.0
BETAS = (0.8, 0.99)
EPS = 1e-9
LR_DECAY = 0.98
F0_MIN, F0_MAX, F0_CLIP = 50.0, 1100.0, 800.0
PITCH_FACTOR = 1.0
REFERENCE_LIMIT = 20
LANGUAGES = ("chinese", "dutch", "english", "french", "german", "italian", "japanese", "other", "polish", "portuguese", "spanish")


@dataclass(slots=True)
class FreeSVCConfig:
    audio_column: str = "audio_path"
    speaker_column: str = "speaker"
    language_column: str = "language"
    language: str = "english"
    max_frames: int = MAX_SPECLEN

    # --- generation ---
    source_path: Path | None = None
    reference_path: Path | None = None
    speaker: str = ""
    source_language: str = ""
    key_shift: float = 0.0
    pitch_factor: float = PITCH_FACTOR

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "FreeSVCConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            speaker_column=str(data.get("speaker_column", "speaker") or "speaker"),
            language_column=str(data.get("language_column", "language") or "language"),
            language=str(data.get("language", "english") or "english").lower(),
            max_frames=int(data.get("max_frames", MAX_SPECLEN)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            speaker=str(data.get("speaker", "") or ""),
            source_language=str(data.get("source_language", "") or "").lower(),
            key_shift=float(data.get("key_shift", 0.0)),
            pitch_factor=float(data.get("pitch_factor", PITCH_FACTOR)),
        )


def validate_freesvc_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported FreeSVC variant; expected one of {', '.join(VARIANTS)}")
    section = config.freesvc
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("FreeSVC training requires dataset.manifest_csv")
    if not MIN_FRAMES <= section.max_frames <= MAX_SPECLEN:
        raise ConfigError(f"freesvc.max_frames must be in [{MIN_FRAMES}, {MAX_SPECLEN}]: upstream crops to at most {MAX_SPECLEN} frames")
    for name in ("language", "source_language"):
        value = getattr(section, name)
        if value and value not in LANGUAGES:
            raise ConfigError(f"freesvc.{name} must be one of {', '.join(LANGUAGES)}")
    if not -24 <= section.key_shift <= 24:
        raise ConfigError("freesvc.key_shift is in semitones and must be within [-24, 24]")
    if not 0.5 <= section.pitch_factor <= 2.0:
        raise ConfigError("freesvc.pitch_factor multiplies the source pitch and must be within [0.5, 2]")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"freesvc.source_path does not exist: {section.source_path}")
    if section.reference_path is not None and not Path(section.reference_path).exists():
        raise ConfigError(f"freesvc.reference_path does not exist: {section.reference_path}")
