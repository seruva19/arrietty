"""Configuration for Pop2Piano.

Pop2Piano transcribes a pop recording into a piano cover. Its dataset pairs audio
with piano MIDI, and conditioning uses a composer identity rather than a text prompt.
The released feature extractor determines the audio settings.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.assets.vendor import bundled_auxiliary_source

VARIANTS = ("pop2piano-base",)

# The released model ships 21 arranger styles as `composer1` .. `composer21`.
COMPOSER_COUNT = 21
EXAMPLE_SOURCE = "vendor/ArriettyExamples/synthetic_phrase.wav"
EXAMPLE_SOURCE_SHA256 = "d1875356d268088b584b98b1c34e7f9e6d7c1a74ca196c90e6f31b40676ef6de"


def _verified_example(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXAMPLE_SOURCE_SHA256:
        raise ConfigError(
            f"Pinned Pop2Piano example recording changed: {path} "
            f"(expected SHA-256 {EXAMPLE_SOURCE_SHA256}, got {digest})"
        )
    return path


def _source_audio_path(value: Any, base_dir: Path) -> Path | None:
    if not value:
        return None
    candidate = (base_dir / str(value)).resolve()
    if str(value) == EXAMPLE_SOURCE:
        if candidate.is_file():
            return _verified_example(candidate)
        bundled = bundled_auxiliary_source("ArriettyExamples") / "synthetic_phrase.wav"
        if bundled.is_file():
            return _verified_example(bundled)
    return candidate


@dataclass(slots=True)
class Pop2PianoConfig:
    audio_column: str = "audio_path"
    midi_column: str = "midi_path"
    composer_column: str = "composer"
    # Used for every row whose manifest has no composer column.
    composer: str = "composer1"
    # Generation may bind one recording directly; training continues to require a
    # paired manifest because it also needs the target piano MIDI.
    source_audio: Path | None = None

    # Chunks per example. The model sees one beat-aligned chunk at a time; this bounds
    # how many of a long recording's chunks a single step covers.
    max_chunks: int = 8
    max_label_length: int = 256

    num_beams: int = 1
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "Pop2PianoConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path")),
            midi_column=str(data.get("midi_column", "midi_path")),
            composer_column=str(data.get("composer_column", "composer")),
            composer=str(data.get("composer", "composer1")),
            source_audio=_source_audio_path(data.get("source_audio"), base_dir),
            max_chunks=int(data.get("max_chunks", 8)),
            max_label_length=int(data.get("max_label_length", 256)),
            num_beams=int(data.get("num_beams", 1)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def valid_composer(name: str) -> bool:
    if not name.startswith("composer"):
        return False
    suffix = name[len("composer"):]
    return suffix.isdigit() and 1 <= int(suffix) <= COMPOSER_COUNT


def validate_pop2piano_config(config: Any) -> None:
    section = getattr(config, "pop2piano")
    if config.dataset.manifest_csv is None and (
        config.run_mode == "train" or section.source_audio is None
    ):
        raise ConfigError(
            "Pop2Piano requires dataset.manifest_csv or, for generation, "
            "pop2piano.source_audio"
        )
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Pop2Piano model variant; expected one of {', '.join(VARIANTS)}")
    if not valid_composer(section.composer):
        raise ConfigError(
            f"pop2piano.composer must be composer1..composer{COMPOSER_COUNT}, got "
            f"{section.composer!r}"
        )
    if section.max_chunks <= 0:
        raise ConfigError("pop2piano.max_chunks must be positive")
    if section.max_label_length < 16:
        raise ConfigError(
            "pop2piano.max_label_length is too small to hold a chunk: a chunk spans "
            "8 beats and each note costs at least two tokens"
        )
    if section.num_beams <= 0:
        raise ConfigError("pop2piano.num_beams must be positive")
