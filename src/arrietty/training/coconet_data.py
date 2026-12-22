"""Dataset for Coconet: four-voice pianorolls.

Coconet's representation is rigid, and that rigidity is the model. A piece is a
`(voice, time, pitch)` tensor in which every voice holds exactly one pitch at every
sixteenth - it is a chorale, not a pianoroll. So the dataset's job is to turn MIDI into
that, and to refuse the files that cannot become it rather than silently flattening
them.

Two decisions are forced by the checkpoint rather than chosen:

* **Pitch range 36-81.** A note outside it has no slot. Transposing the piece to fit
  would change the music; dropping the note would change the voice. The file is
  rejected, with the offending pitch named.
* **Sixteenth-note quantisation.** The released `quantization_level` is 0.125 of a
  quarter note at 60 QPM, so one step is 0.125 s.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.coconet_model import (
    MAX_PITCH,
    MIN_PITCH,
    NUM_INSTRUMENTS,
    NUM_PITCHES,
    QUANTIZATION_LEVEL,
)

# The released model's timing: quarter notes at 60 QPM, sixteenths.
QPM = 60
STEP_SECONDS = QUANTIZATION_LEVEL * (60.0 / QPM)


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def pianoroll_from_midi(path: Path, *, steps: int) -> Any:
    """MIDI -> `(voice, time, pitch)` one-hot, or a refusal that says why.

    Voices are taken as the first four instruments with notes; a file with fewer is
    padded with rests, and one with more is rejected rather than mixed down, because
    collapsing two voices into one is exactly the thing this model cannot represent.
    """
    import pretty_midi
    import torch

    if not path.is_file():
        raise ConfigError(f"Coconet MIDI file is missing: {path}")
    midi = pretty_midi.PrettyMIDI(str(path))
    voices = [instrument for instrument in midi.instruments if instrument.notes]
    if not voices:
        raise ConfigError(f"Coconet MIDI file has no notes: {path}")
    if len(voices) > NUM_INSTRUMENTS:
        raise ConfigError(
            f"{path} has {len(voices)} voices; Coconet represents exactly "
            f"{NUM_INSTRUMENTS}. Mixing them down would put two pitches in one voice, "
            f"which the model cannot express."
        )

    roll = torch.zeros(NUM_INSTRUMENTS, steps, NUM_PITCHES)
    for index, instrument in enumerate(voices):
        for note in instrument.notes:
            if not MIN_PITCH <= note.pitch <= MAX_PITCH:
                raise ConfigError(
                    f"{path} contains pitch {note.pitch}; Coconet covers MIDI "
                    f"{MIN_PITCH}-{MAX_PITCH} and has no slot for it."
                )
            start = int(round(note.start / STEP_SECONDS))
            end = max(start + 1, int(round(note.end / STEP_SECONDS)))
            for step in range(start, min(end, steps)):
                # A later note overwrites an earlier one in the same voice: the
                # representation admits one pitch per voice per step, so an overlap in
                # the source has to resolve somehow, and last-wins is what upstream's
                # own pianoroll builder does.
                roll[index, step] = 0.0
                roll[index, step, note.pitch - MIN_PITCH] = 1.0
    return roll


class CoconetManifestDataset:
    def __init__(self, config: RunConfig):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "coconet")
        if not manifest.is_file():
            raise ConfigError(f"Coconet manifest is missing: {manifest}")
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            self.rows = list(reader)
        column = self.section.midi_column
        if column not in columns:
            raise ConfigError(
                f"Coconet manifest has no '{column}' column; columns are "
                f"{', '.join(columns) or '(none)'}"
            )
        if not self.rows:
            raise ConfigError("Coconet manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def midi_path(self, index: int) -> Path:
        raw = str(self.rows[index].get(self.section.midi_column) or "").strip()
        if not raw:
            raise ConfigError(f"Coconet manifest row {index + 2} has no MIDI path")
        return _resolve(self.manifest, raw)

    def __getitem__(self, index: int) -> Any:
        return pianoroll_from_midi(self.midi_path(index), steps=self.section.crop_steps)


def collate_coconet(items: list[Any]) -> Any:
    """Every crop is the same size, so this is a plain stack."""
    import torch

    return torch.stack(items)


def pianoroll_to_midi(roll: Any, path: Path) -> int:
    """`(voice, time, pitch)` -> MIDI, merging repeated pitches into held notes."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=float(QPM))
    total = 0
    # Soprano, alto, tenor, bass - written as four separate tracks so the voicing
    # survives a round trip through a MIDI editor.
    for voice in range(roll.shape[0]):
        instrument = pretty_midi.Instrument(program=52, name=f"voice {voice}")
        active_pitch: int | None = None
        start_step = 0
        for step in range(roll.shape[1]):
            column = roll[voice, step]
            pitch = int(column.argmax()) if float(column.max()) > 0 else None
            if pitch != active_pitch:
                if active_pitch is not None:
                    instrument.notes.append(
                        pretty_midi.Note(
                            velocity=80, pitch=active_pitch + MIN_PITCH,
                            start=start_step * STEP_SECONDS, end=step * STEP_SECONDS,
                        )
                    )
                    total += 1
                active_pitch, start_step = pitch, step
        if active_pitch is not None:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=80, pitch=active_pitch + MIN_PITCH,
                    start=start_step * STEP_SECONDS,
                    end=roll.shape[1] * STEP_SECONDS,
                )
            )
            total += 1
        midi.instruments.append(instrument)
    midi.write(str(path))
    return total
