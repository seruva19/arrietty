"""Magenta RNN data: upstream's dataset pipelines restated over note_seq, and the encoder/decoders themselves.

Performance RNN (`magenta/pipelines/performance_pipeline.py` as `performance_rnn_create_dataset.py` builds it):
sustain pedal applied -> stretched by 0.95 / 0.975 / 1.0 / 1.025 / 1.05 (training) -> split every 30 s -> quantised at
100 steps per second -> transposed by -3..+3 semitones (training; a copy with any pitch outside 0..127 is dropped) ->
one performance per piece (a piece with more than one program is dropped), truncated to 512 events, kept if it has at
least 32 -> encoded as one-hot events.

Melody RNN (`magenta/models/melody_rnn/melody_rnn_pipeline.py`): split on tempo / time-signature changes -> quantised at 4
steps per quarter -> `extract_melodies(min_bars=7, max_steps_truncate=512, min_unique_pitches=5, gap_bars=1.0,
ignore_polyphonic_notes=False)` (tracks with simultaneous onsets are skipped) -> `Melody.squash(48, 84, key 0)` ->
encoded (one-hot, or the lookback encoding). Upstream's melody transposition range is (0,), so nothing is augmented.

The encoder/decoders, `Performance`, `Melody` and every sequence operation are note_seq's own (Apache-2.0); only the
pipeline glue and `extract_melodies` / `extract_performances` (magenta, not note_seq) are restated here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_NOTE, MAX_NOTE, TRANSPOSE_TO_KEY = 48, 84, 0
STEPS_PER_QUARTER = 4
STEPS_PER_SECOND = 100
MIN_EVENTS, MAX_EVENTS = 32, 512
MELODY_MIN_BARS, MELODY_MAX_STEPS, MELODY_MIN_UNIQUE_PITCHES = 7, 512, 5
STRETCH_FACTORS = (0.95, 0.975, 1.0, 1.025, 1.05)
TRANSPOSITIONS = tuple(range(-3, 4))
SPLIT_SECONDS = 30.0
MAX_NOTE_DURATION_SECONDS = 5.0


@dataclass(slots=True)
class Example:
    """One training sequence: `inputs` is event indices [T] (one-hot encodings) or feature vectors [T, D] (lookback),
    `labels` the class of the following event [T]."""

    inputs: Any
    labels: Any
    source: str

    def __len__(self) -> int:
        return len(self.labels)


def encoder_decoder(spec: Any):
    import note_seq

    if spec.family == "performance":
        return note_seq.OneHotEventSequenceEncoderDecoder(note_seq.PerformanceOneHotEncoding(num_velocity_bins=spec.num_velocity_bins))
    one_hot = note_seq.MelodyOneHotEncoding(min_note=MIN_NOTE, max_note=MAX_NOTE)
    if spec.encoding == "lookback":
        return note_seq.LookbackEventSequenceEncoderDecoder(one_hot)
    return note_seq.OneHotEventSequenceEncoderDecoder(one_hot)


def midi_to_note_sequence(path: Path):
    import note_seq

    return note_seq.midi_file_to_note_sequence(str(path))


def transpose_quantized(sequence, amount: int):
    """`TranspositionPipeline._transpose`: drums untouched; None when a pitch leaves 0..127."""
    import note_seq

    moved = copy.deepcopy(sequence)
    for note in moved.notes:
        if not note.is_drum:
            note.pitch += amount
            if note.pitch < note_seq.MIN_MIDI_PITCH or note.pitch > note_seq.MAX_MIDI_PITCH:
                return None
    return moved


def extract_performances(quantized_sequence, start_step: int = 0, min_events_discard: int | None = None,
                         max_events_truncate: int | None = None, num_velocity_bins: int = 0) -> list[Any]:
    """`performance_pipeline.extract_performances` (absolute quantisation, one instrument set, no note performance)."""
    import note_seq
    from note_seq import sequences_lib

    sequences_lib.assert_is_quantized_sequence(quantized_sequence)
    if len({note.program for note in quantized_sequence.notes}) > 1:
        return []
    performance = note_seq.Performance(quantized_sequence, start_step=start_step, num_velocity_bins=num_velocity_bins,
                                       instrument=None)
    if max_events_truncate is not None and len(performance) > max_events_truncate:
        performance.truncate(max_events_truncate)
    if min_events_discard is not None and len(performance) < min_events_discard:
        return []
    return [performance]


def extract_melodies(quantized_sequence, search_start_step: int = 0, min_bars: int = 7, max_steps_truncate: int | None = None,
                     max_steps_discard: int | None = None, gap_bars: float = 1.0, min_unique_pitches: int = 5,
                     ignore_polyphonic_notes: bool = True, pad_end: bool = False, filter_drums: bool = True) -> list[Any]:
    """`melody_pipelines.extract_melodies` without the statistics."""
    import numpy as np
    from note_seq import Melody, sequences_lib
    from note_seq.melodies_lib import PolyphonicMelodyError

    sequences_lib.assert_is_relative_quantized_sequence(quantized_sequence)
    melodies = []
    instruments = set(n.instrument for n in quantized_sequence.notes)
    steps_per_bar = int(sequences_lib.steps_per_bar_in_quantized_sequence(quantized_sequence))
    for instrument in instruments:
        instrument_search_start_step = search_start_step
        while 1:
            melody = Melody()
            try:
                melody.from_quantized_sequence(quantized_sequence, instrument=instrument,
                                               search_start_step=instrument_search_start_step, gap_bars=gap_bars,
                                               ignore_polyphonic_notes=ignore_polyphonic_notes, pad_end=pad_end,
                                               filter_drums=filter_drums)
            except PolyphonicMelodyError:
                break
            instrument_search_start_step = melody.end_step + (search_start_step - melody.end_step) % steps_per_bar
            if not melody:
                break
            if len(melody) < melody.steps_per_bar * min_bars:
                continue
            if max_steps_discard is not None and len(melody) > max_steps_discard:
                continue
            if max_steps_truncate is not None and len(melody) > max_steps_truncate:
                truncated_length = max_steps_truncate
                if pad_end:
                    truncated_length -= max_steps_truncate % melody.steps_per_bar
                melody.set_length(truncated_length)
            if np.count_nonzero(melody.get_note_histogram()) < min_unique_pitches:
                continue
            melodies.append(melody)
    return melodies


def performance_event_lists(sequence, spec: Any, *, augment: bool) -> list[Any]:
    """The performances upstream's training pipeline extracts from one NoteSequence (all augmented copies)."""
    from note_seq import sequences_lib

    sequence = sequences_lib.apply_sustain_control_changes(sequence)
    found = []
    for stretch in (STRETCH_FACTORS if augment else (1.0,)):
        stretched = sequences_lib.stretch_note_sequence(sequence, stretch)
        for piece in sequences_lib.split_note_sequence(stretched, SPLIT_SECONDS):
            quantized = sequences_lib.quantize_note_sequence_absolute(piece, STEPS_PER_SECOND)
            for amount in (TRANSPOSITIONS if augment else (0,)):
                moved = transpose_quantized(quantized, amount)
                if moved is None:
                    continue
                found.extend(extract_performances(moved, min_events_discard=MIN_EVENTS, max_events_truncate=MAX_EVENTS,
                                                  num_velocity_bins=spec.num_velocity_bins))
    return found


def melody_event_lists(sequence) -> list[Any]:
    """The squashed melodies upstream's training pipeline extracts from one NoteSequence."""
    from note_seq import sequences_lib

    found = []
    for split in sequences_lib.split_note_sequence_on_time_changes(sequence):
        try:
            quantized = sequences_lib.quantize_note_sequence(split, STEPS_PER_QUARTER)
        except (sequences_lib.MultipleTimeSignatureError, sequences_lib.MultipleTempoError, sequences_lib.BadTimeSignatureError):
            continue
        moved = transpose_quantized(quantized, 0)
        if moved is None:
            continue
        for melody in extract_melodies(moved, min_bars=MELODY_MIN_BARS, max_steps_truncate=MELODY_MAX_STEPS,
                                       min_unique_pitches=MELODY_MIN_UNIQUE_PITCHES, gap_bars=1.0, ignore_polyphonic_notes=False):
            melody.squash(MIN_NOTE, MAX_NOTE, TRANSPOSE_TO_KEY)
            found.append(melody)
    return found


def encode_events(events, spec: Any, codec=None, source: str = "") -> Example:
    """`encoder_decoder.encode(events)`: inputs for positions 0..n-2, labels for 1..n-1. One-hot inputs are kept as indices."""
    import numpy as np

    codec = codec or encoder_decoder(spec)
    if spec.encoding == "one_hot":
        indices = np.array([codec._one_hot_encoding.encode_event(e) for e in events], dtype=np.int64)
        return Example(indices[:-1], indices[1:], source)
    inputs, labels = codec.encode(events)
    return Example(np.asarray(inputs, dtype=np.float32), np.asarray(labels, dtype=np.int64), source)


def examples_from_sequence(sequence, spec: Any, *, augment: bool, source: str = "", codec=None) -> list[Example]:
    codec = codec or encoder_decoder(spec)
    lists = performance_event_lists(sequence, spec, augment=augment) if spec.family == "performance" else melody_event_lists(sequence)
    return [encode_events(events, spec, codec, source) for events in lists if len(events) >= 2]


def read_midis(config: Any) -> list[Path]:
    import csv

    from arrietty.config import ConfigError

    column = config.magenta_rnn.midi_column
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or column not in rows[0]:
        raise ConfigError(f"Magenta RNN manifest needs a {column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"Magenta RNN row {index}: {column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def read_examples(paths: list[Path], spec: Any, *, augment: bool) -> tuple[list[Example], list[str]]:
    codec = encoder_decoder(spec)
    examples: list[Example] = []
    skipped: list[str] = []
    for path in paths:
        try:
            found = examples_from_sequence(midi_to_note_sequence(path), spec, augment=augment, source=path.name, codec=codec)
        except Exception as error:  # a corrupt file is skipped, not fatal
            skipped.append(f"{path.name}: {error}")
            continue
        if not found:
            what = "performance of 32+ events (one program)" if spec.family == "performance" else \
                "monophonic melody of 7+ bars with 5+ pitch classes (one tempo and time signature)"
            skipped.append(f"{path.name}: no {what}")
        examples.extend(found)
    return examples, skipped


def collate(examples: list[Example], spec: Any, device: Any):
    """Padded batch (`get_padded_batch`): inputs [B, T, input_size], labels [B, T], lengths [B]."""
    import numpy as np
    import torch

    steps = max(len(e) for e in examples)
    lengths = torch.tensor([len(e) for e in examples], device=device)
    labels = torch.zeros((len(examples), steps), dtype=torch.long)
    if spec.encoding == "one_hot":
        indices = torch.zeros((len(examples), steps), dtype=torch.long)
        for row, e in enumerate(examples):
            indices[row, :len(e)] = torch.from_numpy(np.asarray(e.inputs, dtype=np.int64))
            labels[row, :len(e)] = torch.from_numpy(np.asarray(e.labels, dtype=np.int64))
        inputs = torch.nn.functional.one_hot(indices.to(device), spec.input_size).float()
        mask = torch.arange(steps, device=device)[None, :] < lengths[:, None]
        inputs = inputs * mask[..., None]  # padding is all-zero, as the padded SequenceExample batch is
    else:
        inputs = torch.zeros((len(examples), steps, spec.input_size))
        for row, e in enumerate(examples):
            inputs[row, :len(e)] = torch.from_numpy(np.asarray(e.inputs, dtype=np.float32))
            labels[row, :len(e)] = torch.from_numpy(np.asarray(e.labels, dtype=np.int64))
        inputs = inputs.to(device)
    return inputs, labels.to(device), lengths
