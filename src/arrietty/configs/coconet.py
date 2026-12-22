"""Configuration for Coconet.

Coconet completes counterpoint. Give it a soprano line and it writes alto, tenor and
bass; give it a piece with a hole in the middle and it fills the hole in all four
voices. It infills *voices* over a pianoroll, one pitch per voice per sixteenth.

Arrietty runs a PyTorch conversion of the released TensorFlow weights.
The geometry below is not adjustable. It
is the checkpoint's, and the model has no way to represent anything else - 46 pitches
from MIDI 36 to 81, four voices, sixteenth notes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.assets.vendor import bundled_auxiliary_source

VARIANTS = ("coconet-64layers-128filters",)
EXAMPLE_SOURCE = "vendor/ArriettyExamples/synthetic_phrase.mid"
EXAMPLE_SOURCE_SHA256 = "e379bad8a39239d415b40553b7755766ad12df92389500956991dffbd6663df0"

# What to hold fixed while the rest is resampled. These are the capability.
COMPLETION_MODES = ("harmonize", "inpaint", "unconditional")


def _verified_example(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXAMPLE_SOURCE_SHA256:
        raise ConfigError(
            f"Pinned Coconet example score changed: {path} "
            f"(expected SHA-256 {EXAMPLE_SOURCE_SHA256}, got {digest})"
        )
    return path


def _midi_source_path(value: Any, base_dir: Path) -> Path | None:
    if not value:
        return None
    candidate = (base_dir / str(value)).resolve()
    if str(value) == EXAMPLE_SOURCE:
        if candidate.is_file():
            return _verified_example(candidate)
        bundled = bundled_auxiliary_source("ArriettyExamples") / "synthetic_phrase.mid"
        if bundled.is_file():
            return _verified_example(bundled)
    return candidate


@dataclass(slots=True)
class CoconetConfig:
    midi_column: str = "midi_path"

    # Training: fraction of (time, voice) slots hidden from the model per example.
    # Upstream's `corrupt_ratio`.
    corrupt_ratio: float = 0.5
    # Bars of sixteenths per example. The released crop is 64 steps, four 4/4 bars.
    crop_steps: int = 64

    # --- generation ---
    completion_mode: str = "harmonize"
    # `inpaint` only: the span of sixteenths to rewrite across all four voices.
    inpaint_start: int = 16
    inpaint_end: int = 48
    # Gibbs steps. 0 follows upstream and uses the number of masked slots.
    gibbs_steps: int = 0
    # Yao et al's truncated linear annealing, upstream's defaults.
    schedule_pmin: float = 0.1
    schedule_pmax: float = 0.9
    schedule_alpha: float = 0.7
    temperature: float = 1.0

    midi_source: Path | None = None
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "CoconetConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path")),
            corrupt_ratio=float(data.get("corrupt_ratio", 0.5)),
            crop_steps=int(data.get("crop_steps", 64)),
            completion_mode=str(data.get("completion_mode", "harmonize")),
            inpaint_start=int(data.get("inpaint_start", 16)),
            inpaint_end=int(data.get("inpaint_end", 48)),
            gibbs_steps=int(data.get("gibbs_steps", 0)),
            schedule_pmin=float(data.get("schedule_pmin", 0.1)),
            schedule_pmax=float(data.get("schedule_pmax", 0.9)),
            schedule_alpha=float(data.get("schedule_alpha", 0.7)),
            temperature=float(data.get("temperature", 1.0)),
            midi_source=_midi_source_path(data.get("midi_source"), base_dir),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_coconet_config(config: Any) -> None:
    section = getattr(config, "coconet")
    if config.dataset.manifest_csv is None and (
        config.run_mode == "train" or section.midi_source is None
    ):
        raise ConfigError("Coconet requires dataset.manifest_csv or, for generation, coconet.midi_source")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Coconet variant; expected one of {', '.join(VARIANTS)}")

    if not 0 < section.corrupt_ratio < 1:
        raise ConfigError(
            "coconet.corrupt_ratio must be in (0, 1): at 0 nothing is hidden and there "
            "is nothing to predict, at 1 nothing is given and there is no context"
        )
    if section.crop_steps <= 0:
        raise ConfigError("coconet.crop_steps must be positive")
    if section.completion_mode not in COMPLETION_MODES:
        raise ConfigError(
            f"coconet.completion_mode must be one of {', '.join(COMPLETION_MODES)}"
        )
    if section.completion_mode == "inpaint":
        if section.inpaint_end <= section.inpaint_start:
            raise ConfigError("coconet.inpaint_end must be after inpaint_start")
        if section.inpaint_start < 0:
            raise ConfigError("coconet.inpaint_start cannot be negative")
        if section.inpaint_start >= section.crop_steps:
            raise ConfigError(
                f"coconet.inpaint_start {section.inpaint_start} is past the end of a "
                f"{section.crop_steps}-step crop"
            )
    if section.gibbs_steps < 0:
        raise ConfigError(
            "coconet.gibbs_steps cannot be negative; 0 follows upstream and uses the "
            "number of masked slots"
        )
    if not 0 < section.schedule_pmin <= section.schedule_pmax <= 1:
        raise ConfigError(
            "Coconet requires 0 < schedule_pmin <= schedule_pmax <= 1; the annealing "
            "runs from pmax down to pmin"
        )
    if not 0 < section.schedule_alpha <= 1:
        raise ConfigError("coconet.schedule_alpha must be in (0, 1]")
    if section.temperature <= 0:
        raise ConfigError("coconet.temperature must be positive")
