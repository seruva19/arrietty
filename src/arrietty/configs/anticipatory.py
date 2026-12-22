"""Configuration for the Anticipatory Music Transformer.

The capability this backend exists for is *infilling*: generate the music between a
given past and a given future, or generate an accompaniment for parts that are already
fixed. The anticipatory objective trains the model to see some events as controls
placed ahead of the ones it is predicting.

So the settings that matter are the span to fill and how the surrounding material is
offered to the model, not the usual sampling knobs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.assets.vendor import bundled_auxiliary_source

VARIANTS = (
    "music-small-800k",
    "music-medium-800k",
    "music-large-800k",
    "music-medium-100k",
)

# The released control extractors, each corresponding to a capability.
TRAIN_CONTROL_MODES = ("random", "spans", "instruments")
# How the surrounding material is offered at generation time.
CONTROL_MODES = ("anticipate", "continue", "autoregress")

EXAMPLE_SOURCE = "vendor/MIDIDDSP/midi_example/ode_to_joy.mid"
EXAMPLE_SOURCE_SHA256 = "d462f85db338179b6a426dc3097bafabdde991c82553ded49a0a0ee344ea82e0"


def _verified_example(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXAMPLE_SOURCE_SHA256:
        raise ConfigError(
            f"Pinned Anticipatory example score changed: {path} "
            f"(expected SHA-256 {EXAMPLE_SOURCE_SHA256}, got {digest})"
        )
    return path


def _source_midi_path(value: Any, base_dir: Path) -> Path | None:
    if not value:
        return None
    candidate = (base_dir / str(value)).resolve()
    if str(value) == EXAMPLE_SOURCE:
        if candidate.is_file():
            return _verified_example(candidate)
        bundled = bundled_auxiliary_source("MIDIDDSP") / "midi_example/ode_to_joy.mid"
        if bundled.is_file():
            return _verified_example(bundled)
        checkout = Path(__file__).resolve().parents[3] / EXAMPLE_SOURCE
        if checkout.is_file():
            return _verified_example(checkout)
    return candidate


@dataclass(slots=True)
class AnticipatoryConfig:
    midi_column: str = "midi_path"

    # Training. `context_length` is bounded by the released n_positions of 1024.
    context_length: int = 1024
    # Which released extractor turns events into controls, and how much.
    # `instruments` ignores the ratio and keys off `control_instruments` instead.
    train_control_mode: str = "spans"
    control_ratio: float = 0.5
    control_instruments: tuple[int, ...] = ()

    # Generation: the span to fill, in seconds.
    infill_start: float = 4.0
    infill_end: float = 8.0
    control_mode: str = "anticipate"
    # How far ahead a control is placed, in centiseconds - the library's `delta`.
    anticipation_delta: int = 500
    top_p: float = 0.95

    soundfont_path: Path | None = None
    # A score materialised at compile time; generation infills it instead of the manifest's first piece.
    source_midi_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "AnticipatoryConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path")),
            context_length=int(data.get("context_length", 1024)),
            train_control_mode=str(data.get("train_control_mode", "spans")),
            control_ratio=float(data.get("control_ratio", 0.5)),
            control_instruments=tuple(int(v) for v in (data.get("control_instruments") or ())),
            infill_start=float(data.get("infill_start", 4.0)),
            infill_end=float(data.get("infill_end", 8.0)),
            control_mode=str(data.get("control_mode", "anticipate")),
            anticipation_delta=int(data.get("anticipation_delta", 500)),
            top_p=float(data.get("top_p", 0.95)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
            source_midi_path=_source_midi_path(data.get("source_midi_path"), base_dir),
        )


def validate_anticipatory_config(config: Any) -> None:
    section = getattr(config, "anticipatory")
    if config.dataset.manifest_csv is None and (
        config.run_mode == "train" or section.source_midi_path is None
    ):
        raise ConfigError("Anticipatory requires dataset.manifest_csv or, for generation, anticipatory.source_midi_path")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported variant; expected one of {', '.join(VARIANTS)}"
        )

    # An event is a (time, duration, note) triple, so a context that is not a multiple
    # of three splits an event across the boundary and shifts every field after it.
    if section.context_length % 3:
        raise ConfigError(
            f"anticipatory.context_length must be a multiple of 3: one event is a "
            f"(time, duration, note) triple, and {section.context_length} would cut one "
            f"in half"
        )
    if not 0 < section.context_length <= 1024:
        raise ConfigError("anticipatory.context_length must be in (0, 1024]; the model has 1024 positions")
    if not 0.0 <= section.control_ratio < 1.0:
        raise ConfigError("anticipatory.control_ratio must be in [0, 1)")
    if section.train_control_mode not in TRAIN_CONTROL_MODES:
        raise ConfigError(
            f"anticipatory.train_control_mode must be one of {', '.join(TRAIN_CONTROL_MODES)}"
        )
    if section.train_control_mode == "instruments" and not section.control_instruments:
        raise ConfigError(
            "anticipatory.train_control_mode='instruments' needs control_instruments: "
            "which instrument becomes the control is the whole conditioning signal"
        )
    if any(not 0 <= value < 129 for value in section.control_instruments):
        raise ConfigError("anticipatory.control_instruments must be MIDI programs 0-128")
    if section.infill_end <= section.infill_start:
        raise ConfigError("anticipatory.infill_end must be after infill_start")
    if section.infill_start < 0:
        raise ConfigError("anticipatory.infill_start cannot be negative")
    if section.control_mode not in CONTROL_MODES:
        raise ConfigError(
            f"anticipatory.control_mode must be one of {', '.join(CONTROL_MODES)}"
        )
    if section.anticipation_delta < 0:
        raise ConfigError("anticipatory.anticipation_delta cannot be negative")
    if not 0 < section.top_p <= 1:
        raise ConfigError("anticipatory.top_p must be in (0, 1]")
    if section.source_midi_path is not None and not Path(section.source_midi_path).is_file():
        raise ConfigError(f"anticipatory.source_midi_path does not exist: {section.source_midi_path}")
