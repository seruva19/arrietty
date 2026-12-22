"""Configuration for SaMoye-SVC: zero-shot singing voice conversion with a whisper-vits-svc (so-vits-svc 5.0) model.

Content comes from two frozen encoders, Whisper large-v2 (its first 24 of 32 encoder blocks, 1280-d, 20 ms) and HuBERT-Soft
(256-d, 20 ms); pitch from CREPE full at 10 ms; the voice from an LSTM d-vector encoder run on a recording of the target.
A VITS prior encoder, normalising flow and a BigVGAN-style NSF decoder render 32 kHz audio. SaMoye's release
(`sovits_spk_1700h_0020.pt`) is that model after 20 epochs on 1700 h, with the speaker encoder trained along with it.

Implementation details (see vendor/SaMoyeSVC/UPSTREAM_NOTICE.md):

* The objective is upstream's `vits_extend/train.py` restated: LSGAN generator score + feature matching x2 + mel L1 +
  9 x multi-resolution STFT + 0.2 x KL(flow forward) + 0.1 x KL(flow reverse) + 2 x the gradient-reversed speaker cosine
  loss, against a multi-resolution / multi-period / multi-scale discriminator trained with the LSGAN loss. The release
  ships the discriminator, so a fine-tune continues the GAN as upstream's `sovits_spk_1700h_finetune_*.yaml` do.
* The speaker encoder's weights are the ones inside SaMoye's checkpoint (fine-tuned by SaMoye); the original
  `best_model.pth.tar` it started from is never downloaded (see the notice for its terms).
* Pitch: upstream's CREPE copy is restated on `torchcrepe` 0.0.23 with the same calls (training: 10 ms, periodicity
  gate 0.5; conversion: `compute_f0_sing`, 20 ms repeated, no gate, truncated to whole Hz by its CSV round trip).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("samoye-spk-1700h-0020",)

SAMPLE_RATE = 32_000
CONTENT_SAMPLE_RATE = 16_000
HOP_LENGTH = 320  # 10 ms at 32 kHz; the 20 ms Whisper and HuBERT frames are repeated twice onto it
SEGMENT_SIZE = 8_000  # the decoder trains on 25-frame slices
# vits/data_utils.py: an item needs more than 100 frames (1 s) and trains on at most 400 (4 s); the bucket sampler of
# vits_extend/dataloader.py drops every item of 150 frames or fewer ([150, 300, 450] boundaries)
MIN_FRAMES, MAX_FRAMES = 100, 400
BUCKETS = (150, 300, 450)
C_STFT, C_MEL, C_KL = 9.0, 1.0, 0.2
BETAS = (0.8, 0.99)
EPS = 1e-9
LR_DECAY = 0.999875
WHISPER_SECONDS = 30  # preprocess_ppg.py pads or trims each clip to Whisper's 30 s window
REFERENCE_LIMIT = 20


@dataclass(slots=True)
class SaMoyeSVCConfig:
    audio_column: str = "audio_path"
    speaker_column: str = "speaker"
    max_frames: int = MAX_FRAMES

    # --- generation ---
    source_path: Path | None = None
    reference_path: Path | None = None
    speaker: str = ""
    key_shift: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "SaMoyeSVCConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            speaker_column=str(data.get("speaker_column", "speaker") or "speaker"),
            max_frames=int(data.get("max_frames", MAX_FRAMES)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            speaker=str(data.get("speaker", "") or ""),
            key_shift=float(data.get("key_shift", 0.0)),
        )


def validate_samoye_svc_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported SaMoye-SVC variant; expected one of {', '.join(VARIANTS)}")
    section = config.samoye_svc
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("SaMoye-SVC training requires dataset.manifest_csv")
    if not BUCKETS[0] < section.max_frames <= MAX_FRAMES:
        raise ConfigError(f"samoye_svc.max_frames must be in ({BUCKETS[0]}, {MAX_FRAMES}]: upstream trains on 1.5-4 s windows")
    if not -24 <= section.key_shift <= 24:
        raise ConfigError("samoye_svc.key_shift is in semitones and must be within [-24, 24]")
    if section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"samoye_svc.source_path does not exist: {section.source_path}")
    if section.reference_path is not None and not Path(section.reference_path).exists():
        raise ConfigError(f"samoye_svc.reference_path does not exist: {section.reference_path}")
