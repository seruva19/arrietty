"""Dataset for the Anticipatory Music Transformer.

A MIDI file becomes a flat stream of (time, duration, note) triples through the
library's own `midi_to_events`, using the model's event format.

What makes this dataset anticipatory rather than a plain LM corpus is the control
extraction. Some events are pulled out of the sequence and re-inserted as *controls*,
carrying `CONTROL_OFFSET` and placed `delta` ahead of where they occur, which is what
teaches the model to write music around material it has been told about in advance.
Train with none and the model still trains happily - it just stops being able to
infill, which is the only reason this backend exists.

The three extractors are the released ones, and each corresponds to a capability:

* `random` - scattered events become controls: general infilling;
* `spans`  - whole 3-second spans become controls: filling a gap in a piece;
* `instruments` - one instrument's events become controls: accompaniment.

They are used rather than reimplemented, because the control channel has a specific
encoding (`CONTROL_OFFSET` added to all three fields of a triple) that `ops.anticipate`
reads back by subtracting `ATIME_OFFSET`.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig

# One event is a (time, duration, note) triple in the released vocabulary.
EVENT_SIZE = 3
# `extract_random` and `extract_spans` express a rate out of this many.
ANTICIPATION_RATES = 10


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def load_events(path: Path) -> list[int]:
    # Checked before the import so a missing file reports as a missing file rather
    # than as a missing library.
    if not path.is_file():
        raise ConfigError(f"Anticipatory MIDI file is missing: {path}")
    from anticipation.convert import midi_to_events

    events = midi_to_events(str(path))
    if not events:
        raise ConfigError(f"Anticipatory MIDI file produced no events: {path}")
    if len(events) % EVENT_SIZE:
        raise ConfigError(
            f"{path} tokenized to {len(events)} tokens, which is not a whole number of "
            f"{EVENT_SIZE}-token events"
        )
    return events


def extract_controls(events: list[int], mode: str, rate: float, instruments: list[int]):
    """Split a stream into (events, controls) using the released extractors."""
    from anticipation import tokenize

    if rate <= 0 and mode != "instruments":
        return events, []
    if mode == "random":
        return tokenize.extract_random(events, rate * ANTICIPATION_RATES)
    if mode == "spans":
        return tokenize.extract_spans(events, rate)
    if mode == "instruments":
        return tokenize.extract_instruments(events, list(instruments))
    raise ConfigError(f"Unknown anticipatory control mode: {mode}")


def as_controls(events: list[int]) -> list[int]:
    """Move a stream into the control channel.

    The encoding is `CONTROL_OFFSET` added to all three fields of every triple, which
    is how `ops.anticipate` and the sampler recognise a control - they read its time by
    subtracting `ATIME_OFFSET`. An un-offset "control" is silently treated as an event.
    """
    from anticipation.vocab import CONTROL_OFFSET

    return [CONTROL_OFFSET + token for token in events]


def anticipate(events: list[int], controls: list[int], delta: int) -> list[int]:
    """Interleave, placing each control `delta` centiseconds before its own time.

    `ops.anticipate` returns the unconsumed controls alongside the tokens - those whose
    time lies past the end of the events. They are dropped here: a control for music
    that is not in this window conditions nothing.
    """
    from anticipation import ops

    if not controls:
        return events
    tokens, _unconsumed = ops.anticipate(events, controls, delta=delta)
    return tokens


class AnticipatoryManifestDataset:
    def __init__(self, config: RunConfig, *, seed: int = 0):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "anticipatory")
        if not manifest.is_file():
            raise ConfigError(f"Anticipatory manifest is missing: {manifest}")
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            self.rows = list(reader)
        column = self.section.midi_column
        if column not in columns:
            raise ConfigError(
                f"Anticipatory manifest has no '{column}' column; columns are "
                f"{', '.join(columns) or '(none)'}"
            )
        if not self.rows:
            raise ConfigError("Anticipatory manifest is empty")
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def midi_path(self, index: int) -> Path:
        raw = str(self.rows[index].get(self.section.midi_column) or "").strip()
        if not raw:
            raise ConfigError(f"Anticipatory manifest row {index + 2} has no MIDI path")
        return _resolve(self.manifest, raw)

    def __getitem__(self, index: int) -> Any:
        import torch

        section = self.section
        events, controls = extract_controls(
            load_events(self.midi_path(index)),
            section.train_control_mode,
            section.control_ratio,
            section.control_instruments,
        )
        tokens = anticipate(events, controls, section.anticipation_delta)

        window = section.context_length
        if len(tokens) > window:
            # Crop on an event boundary, or every field after the cut shifts role.
            steps = (len(tokens) - window) // EVENT_SIZE + 1
            offset = self.rng.randrange(0, steps) * EVENT_SIZE
            tokens = tokens[offset : offset + window]
        return torch.tensor(tokens, dtype=torch.long)


def collate_anticipatory(items: list[Any], *, pad_token_id: int):
    """Right-pad; padded positions leave both the loss and the attention mask."""
    import torch

    width = max(int(item.shape[0]) for item in items)
    inputs = torch.full((len(items), width), pad_token_id, dtype=torch.long)
    labels = torch.full((len(items), width), -100, dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.long)
    for row, sequence in enumerate(items):
        length = int(sequence.shape[0])
        inputs[row, :length] = sequence
        labels[row, :length] = sequence
        attention[row, :length] = 1
    return inputs, labels, attention
