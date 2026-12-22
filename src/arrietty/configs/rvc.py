"""Configuration for RVC: retrieval-based voice conversion (RVC-Project Retrieval-based-Voice-Conversion-WebUI, v2, 40 kHz).

A VITS model with an NSF-HiFiGAN decoder: ContentVec (HuBERT base, final layer, 768-d, 20 ms, repeated onto 10 ms), a
coarse and a continuous pitch track at 10 ms, and a learned speaker embedding (109 rows) render 40 kHz audio. A voice is
learnt by fine-tuning the released generator `f0G40k.pth` and discriminator `f0D40k.pth` on its clips; at conversion the
source's content features are pulled towards that voice's training features through a faiss IVF index.

Implementation details (see vendor/RVC/UPSTREAM_NOTICE.md):

* The objective is upstream's `train/train.py` restated: discriminator LSGAN step first, then generator LSGAN + feature
  matching (x2) + 45 x mel L1 (sliced from the full clip's mel) + KL, AdamW (0.8, 0.99), eps 1e-9, lr 1e-4, lr x 0.999875
  per epoch; v2 at 40 kHz reads `configs/v1/40k.json` with the 768-d model, as upstream's `webui.py` does.
* Pitch: upstream extracts with RMVPE (weights without a licence) or Praat (`parselmouth`, GPL). Harvest (pyworld) or
  CREPE (torchcrepe) replace it, through upstream's own post-processing (unvoiced frames interpolated, mel-scale coarse).
* Precision is pinned to float32, matching upstream's path on GPUs it does not select for fp16.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("rvc-v2-40k",)
SAMPLE_RATE = 40_000
CONTENT_SAMPLE_RATE = 16_000
HOP_LENGTH = 400  # 10 ms at 40 kHz; ContentVec's 20 ms frames are repeated twice onto it
WINDOW = 160  # 10 ms at 16 kHz (the pitch hop)
SEGMENT_SIZE = 12_800  # the decoder trains on 32-frame slices
N_SPEAKERS = 109  # rows of the released speaker embedding
F0_MIN, F0_MAX = 50.0, 1100.0
F0_METHODS = ("harvest", "crepe")
# train/preprocess.py: 3.7 s pieces with 0.3 s overlap; the bucket sampler of train/train.py keeps items whose
# `file size // (3 * hop)` is in (100, 900]
SLICE_SECONDS, SLICE_OVERLAP = 3.7, 0.3
BUCKETS = (100, 200, 300, 400, 500, 600, 700, 800, 900)
BETAS = (0.8, 0.99)
EPS = 1e-9
LR_DECAY = 0.999875
C_MEL, C_KL = 45.0, 1.0


@dataclass(slots=True)
class RVCConfig:
    audio_column: str = "audio_path"
    speaker_column: str = "speaker"
    f0_method: str = "harvest"
    slice_seconds: float = SLICE_SECONDS

    # --- generation ---
    source_path: Path | None = None
    speaker: str = ""
    key_shift: float = 0.0
    index_rate: float = 0.75
    protect: float = 0.33
    rms_mix_rate: float = 1.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "RVCConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            speaker_column=str(data.get("speaker_column", "speaker") or "speaker"),
            f0_method=str(data.get("f0_method", "harvest") or "harvest"),
            slice_seconds=float(data.get("slice_seconds", SLICE_SECONDS)),
            source_path=_coerce_path(data.get("source_path"), base_dir=base_dir),
            speaker=str(data.get("speaker", "") or ""),
            key_shift=float(data.get("key_shift", 0.0)),
            index_rate=float(data.get("index_rate", 0.75)),
            protect=float(data.get("protect", 0.33)),
            rms_mix_rate=float(data.get("rms_mix_rate", 1.0)),
        )


def validate_rvc_config(config: Any, *, deferred_audio_input: bool = False) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported RVC variant; expected one of {', '.join(VARIANTS)}")
    section = config.rvc
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("RVC training requires dataset.manifest_csv")
    if section.f0_method not in F0_METHODS:
        raise ConfigError(f"rvc.f0_method must be one of {', '.join(F0_METHODS)} (RMVPE's weights carry no licence; Praat is GPL)")
    if not 2.0 <= section.slice_seconds <= 10.0:
        raise ConfigError("rvc.slice_seconds must be within [2, 10]: upstream slices 3.0-3.7 s and its sampler drops items over 9 s")
    if not -24 <= section.key_shift <= 24:
        raise ConfigError("rvc.key_shift is in semitones and must be within [-24, 24]")
    for name in ("index_rate", "rms_mix_rate"):
        if not 0.0 <= getattr(section, name) <= 1.0:
            raise ConfigError(f"rvc.{name} must be within [0, 1]")
    if not 0.0 <= section.protect <= 0.5:
        raise ConfigError("rvc.protect must be within [0, 0.5] (0.5 turns it off)")
    if not deferred_audio_input and section.source_path is not None and not Path(section.source_path).is_file():
        raise ConfigError(f"rvc.source_path does not exist: {section.source_path}")
