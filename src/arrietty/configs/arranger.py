"""Configuration for Arranger: automatic instrumentation of a MIDI mixture (Dong et al., ISMIR 2021).

The model reads a piece's notes as one sequence, sorted by onset, and labels every note with the instrument (track) that
should play it; the output MIDI has one track per instrument with the notes themselves unchanged. The released
bidirectional-LSTM checkpoints require no answer-derived hints: `lmd` separates pop
music into Piano, Guitar, Bass, Strings and Brass (Lakh MIDI Dataset), `bach` separates chorales into Soprano, Alto,
Tenor and Bass.

Implementation details (see vendor/Arranger/UPSTREAM_NOTICE.md):

* The network is upstream's `arranger/lstm/model.py` restated in PyTorch and checked against TensorFlow running the
  unmodified file on the released HDF5 weights.
* The objective is `train.py`'s: sparse categorical cross-entropy from logits over every position of a 500-note random
  crop, padding included (class 0), averaged over batch and positions; Adam (Keras defaults: epsilon 1e-7); pitch
  shifted by a random -5..+6 semitones per crop; dropout 0.2 after each layer.
* Inference is `infer.py`'s: the first 2,000 notes, argmax over the instrument columns. Longer pieces are labelled in
  consecutive 2,000-note windows (an Arrietty extension; upstream truncates).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("arranger-lmd-bilstm", "arranger-bach-bilstm")
DATASETS = {"arranger-lmd-bilstm": "lmd", "arranger-bach-bilstm": "bach"}
SEQ_LEN = 500
MAX_NOTES = 2000


@dataclass(slots=True)
class ArrangerConfig:
    midi_column: str = "midi_path"
    seq_len: int = SEQ_LEN
    pitch_augmentation: bool = True

    # --- generation ---
    midi_path: Path | None = None
    max_notes: int = MAX_NOTES
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "ArrangerConfig":
        data = payload or {}
        augmentation = data.get("pitch_augmentation", True)
        if isinstance(augmentation, str):
            augmentation = augmentation.strip().lower() not in ("0", "false", "no", "off")
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            seq_len=int(data.get("seq_len", SEQ_LEN)),
            pitch_augmentation=bool(augmentation),
            midi_path=_coerce_path(data.get("midi_path"), base_dir=base_dir),
            max_notes=int(data.get("max_notes", MAX_NOTES)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_arranger_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Arranger variant; expected one of {', '.join(VARIANTS)}")
    section = config.arranger
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Arranger training requires dataset.manifest_csv (a column of multitrack MIDI files)")
    if not 16 <= section.seq_len <= MAX_NOTES:
        raise ConfigError(f"arranger.seq_len must be within [16, {MAX_NOTES}] notes; upstream trains on 500")
    if not 1 <= section.max_notes <= MAX_NOTES:
        raise ConfigError(f"arranger.max_notes must be within [1, {MAX_NOTES}]; upstream reads at most {MAX_NOTES} notes at once")
    if section.midi_path is not None and not Path(section.midi_path).is_file():
        raise ConfigError(f"arranger.midi_path does not exist: {section.midi_path}")
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"arranger.soundfont_path does not exist: {section.soundfont_path}")
