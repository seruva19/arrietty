"""Configuration for NNSVS: a Japanese score (MusicXML or HTS full-context labels) -> sung voice at 48 kHz.

NNSVS (nnsvs/nnsvs, MIT) is a statistical-parametric singing synthesiser in Sinsy's mould: HTS-style musical and
linguistic context features drive three networks - a time-lag model (note onsets), a duration model (phonemes) and an
acoustic model predicting WORLD parameters (60 coded spectral-envelope coefficients, continuous log-F0, V/UV and 5
coded band aperiodicities at 5 ms), which the WORLD vocoder turns into audio. The released weights are Canon's
"premium" NNSVS base models (`Canon/nnsvs-wavehax-base`), trained with ENUNU Training Kit 2.0.0's recipe on five voice
databases whose rights holders permitted public distribution, commercial use and redistribution of the base and of
fine-tuned derivatives.

Implementation details (see vendor/NNSVS/UPSTREAM_NOTICE.md):

* Context features come from ETK's `jp_etk_002.hed` (263 binary + 15 numeric questions, Modified BSD): 278 dimensions
  for time-lag and duration, 282 with the 4 coarse-coded frame-position features for the acoustic model. The rest
  flag is column 0, the note pitch column 264, the current phoneme one-hot columns 55-105.
* The acoustic model (`NPSSMDNMultistreamParametricModel`) cascades a residual log-F0 decoder, two DDPM denoisers
  (MGC and BAP, 100 steps) and a V/UV network; it works on 4-frame reductions, so sequences are cut to multiples of 4.
* WORLD features follow ETK's `nnsvs_contrib_static_only` exactly: harvest, D4C threshold 0.15, WORLD's own spectral
  codec, V/UV corrected by the score, unvoiced aperiodicity interpolated, static features only, absolute log-F0.
* Scores become labels through Sinsy (pysinsy, Modified BSD); synthesis is upstream's `SPSVS.svs` with the WORLD
  vocoder and its recipe's `world_gv` settings (GV post-filter, trajectory smoothing, V/UV threshold 0.3).
* Precision is pinned to float32 for the supported runtime path; the release trained with fp16 autocast.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("nnsvs-canon-premium-v1",)
SAMPLE_RATE = 48_000
FRAME_PERIOD_MS = 5
HTS_FRAME_SHIFT = 50_000  # 5 ms in HTS's 100 ns units
REDUCTION_FACTOR = 4
STREAM_SIZES = (60, 1, 1, 5)  # mgc, lf0, vuv, bap
IN_DIM_ACOUSTIC, IN_DIM_TIMING = 282, 278
IN_REST_IDX, IN_LF0_IDX, OUT_LF0_IDX = 0, 264, 60
PHONEME_COLUMNS = (55, 106)

# ETK 2.0.0 conf/prepare_features/acoustic/nnsvs_contrib_static_only.yaml, as `WORLDAcousticSource` arguments
WORLD_FEATURES = {
    "f0_extractor": "harvest", "f0_floor": None, "f0_ceil": None, "frame_period": FRAME_PERIOD_MS, "mgc_order": 59,
    "num_windows": 1, "relative_f0": False, "interp_unvoiced_aperiodicity": True, "vibrato_mode": "none",
    "sample_rate": SAMPLE_RATE, "d4c_threshold": 0.15, "trajectory_smoothing": False, "trajectory_smoothing_cutoff": 50,
    "trajectory_smoothing_f0": True, "trajectory_smoothing_cutoff_f0": 20, "correct_vuv": True, "correct_f0": False,
    "dynamic_features_flags": [False, False, False, False], "use_world_codec": True, "use_mcep_aperiodicity": False,
    "mcep_aperiodicity_order": 24, "res_type": "scipy",
}
# nnsvs bin/conf/synthesis: timelag/duration/acoustic defaults and synthesis/world_gv.yaml
SYNTHESIS = {
    "frame_period": FRAME_PERIOD_MS, "log_f0_conditioning": True, "sample_rate": SAMPLE_RATE, "feature_type": "world",
    "use_world_codec": True,
    "timelag": {"allowed_range": [-20, 20], "allowed_range_rest": [-40, 40], "force_clip_input_features": True},
    "duration": {"force_clip_input_features": True},
    "acoustic": {"relative_f0": False},
}
VUV_THRESHOLD = 0.3
# The release's acoustic training config (train.optim of acoustic/config.yaml): RAdamScheduleFree, lr 1e-3,
# betas (0.92, 0.98), weight decay 1e-4, gradient norm clipped at 3, the learning rate never decays, l1 criterion.
BETAS = (0.92, 0.98)
CLIP_NORM = 3.0
SCORE_SUFFIXES = (".musicxml", ".xml", ".lab")


@dataclass(slots=True)
class NNSVSConfig:
    audio_column: str = "audio_path"
    label_column: str = "label_path"

    # --- generation ---
    score_path: Path | None = None
    key_shift: int = 0
    vuv_threshold: float = VUV_THRESHOLD

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "NNSVSConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            label_column=str(data.get("label_column", "label_path") or "label_path"),
            score_path=_coerce_path(data.get("score_path"), base_dir=base_dir),
            key_shift=int(data.get("key_shift", 0) or 0),
            vuv_threshold=float(data.get("vuv_threshold", VUV_THRESHOLD)),
        )


def validate_nnsvs_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported NNSVS variant; expected one of {', '.join(VARIANTS)}")
    section = config.nnsvs
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("NNSVS training requires dataset.manifest_csv (audio_path and label_path per row)")
    if section.score_path is not None:
        if not Path(section.score_path).is_file():
            raise ConfigError(f"nnsvs.score_path does not exist: {section.score_path}")
        if Path(section.score_path).suffix.lower() not in SCORE_SUFFIXES:
            raise ConfigError("nnsvs.score_path must be MusicXML (.musicxml/.xml) or HTS full-context labels (.lab)")
        if section.key_shift and Path(section.score_path).suffix.lower() == ".lab":
            raise ConfigError("nnsvs.key_shift transposes a MusicXML score; transpose .lab scores before synthesis")
    if not -12 <= section.key_shift <= 12:
        raise ConfigError("nnsvs.key_shift must be within [-12, 12] semitones")
    if not 0.0 < section.vuv_threshold < 1.0:
        raise ConfigError("nnsvs.vuv_threshold must be within (0, 1)")
