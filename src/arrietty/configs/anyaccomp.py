"""Configuration for AnyAccomp: accompaniment generation from a vocal or solo-instrument stem.

A 24-bin chromagram of the input stem is quantised by a VQ-VAE into 50 Hz codes (the "melodic bottleneck"); a 10-layer
LLaMA-style flow-matching transformer turns the codes into a 128-bin mel of the accompaniment, and a Vocos vocoder renders
it at 24 kHz. The accompaniment has the input's length.

Implementation details (see vendor/AnyAccomp/UPSTREAM_NOTICE.md):

* The transformer output and vocoder input use the configured mel mean and variance (-4.92, 8.14).
* The released projection for the paper's REPA term is frozen. The upstream alignment code was not released;
  training uses the flow loss alone.
* The paper states a mean squared error; Amphion's flow-matching trainer, which AnyAccomp's transformer comes from, uses
  L1. `loss` selects either; `mse` is the default. The configuration's condition dropout (0.2) is kept, although the paper
  says 0.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("anyaccomp",)

SAMPLE_RATE = 24_000
HOP_SIZE = 480  # 50 frames per second
N_FFT = 1920
N_MELS = 128
CHROMA_BINS = 24
# upstream's demo refuses inputs outside 3-30 s, the clip lengths its training data was sliced into
MIN_SECONDS, MAX_SECONDS = 3.0, 30.0


@dataclass(slots=True)
class AnyAccompConfig:
    condition_column: str = "vocal_path"
    accompaniment_column: str = "accompaniment_path"
    clip_seconds: float = 10.0
    loss: str = "mse"

    # --- generation: the stem to accompany ---
    condition_path: Path | None = None
    steps: int = 50
    cfg_scale: float = 3.0
    rescale_cfg: float = 0.75
    write_mixture: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "AnyAccompConfig":
        data = payload or {}
        return cls(
            condition_column=str(data.get("condition_column", "vocal_path") or "vocal_path"),
            accompaniment_column=str(data.get("accompaniment_column", "accompaniment_path") or "accompaniment_path"),
            clip_seconds=float(data.get("clip_seconds", 10.0)),
            loss=str(data.get("loss", "mse") or "mse"),
            condition_path=_coerce_path(data.get("condition_path"), base_dir=base_dir),
            steps=int(data.get("steps", 50)),
            cfg_scale=float(data.get("cfg_scale", 3.0)),
            rescale_cfg=float(data.get("rescale_cfg", 0.75)),
            write_mixture=bool(data.get("write_mixture", True)),
        )


def validate_anyaccomp_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported AnyAccomp variant; expected one of {', '.join(VARIANTS)}")
    section = config.anyaccomp
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("AnyAccomp training requires dataset.manifest_csv with a condition stem and its accompaniment per row")
    if not MIN_SECONDS <= section.clip_seconds <= MAX_SECONDS:
        raise ConfigError(f"anyaccomp.clip_seconds must be within [{MIN_SECONDS:g}, {MAX_SECONDS:g}]")
    if section.loss not in ("mse", "l1"):
        raise ConfigError("anyaccomp.loss is mse (the paper's objective) or l1 (Amphion's flow-matching trainer)")
    if not 1 <= section.steps <= 1000:
        raise ConfigError("anyaccomp.steps must be within [1, 1000]")
    if section.cfg_scale < 0 or not 0 <= section.rescale_cfg <= 1:
        raise ConfigError("anyaccomp.cfg_scale must be >= 0 and anyaccomp.rescale_cfg within [0, 1]")
    if section.condition_path is not None and not Path(section.condition_path).is_file():
        raise ConfigError(f"anyaccomp.condition_path does not exist: {section.condition_path}")
