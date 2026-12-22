"""MIDI <-> MusicVAE tensors: `data.py`'s `OneHotMelodyConverter` and `GrooveConverter`, restated on note_seq.

note_seq (Apache-2.0, the NoteSequence library Magenta itself uses) reads and writes MIDI, quantises, and provides the
`Melody` event list; the converter logic that lives in `magenta/models/music_vae/data.py` and
`magenta/pipelines/melody_pipelines.py` (Apache-2.0, Copyright The Magenta Authors) is restated here line for line for
the two configurations provisioned, so neither TensorFlow nor Magenta is imported. The tensors this module produces are
compared with the unmodified upstream converters in vendor/MusicVAE/UPSTREAM_NOTICE.md.

Melody (`cat-mel_2bar_big`): notes of programs 0-31 with pitch 21..108; split on tempo / time-signature changes; each
part quantised to 4 steps per quarter (4/4 only); monophonic melodies extracted per instrument (highest note wins when
notes start together, a bar of silence ends a melody, at most 100 bars, padded to a bar line); every 2-bar window at a
1-bar hop; duplicates removed; at most 5 windows per part and per file (random in training, the first ones otherwise);
events one-hot: 0 no event, 1 note off, 2 + pitch - 21 note on.

Groove (`groovae_2bar_humanize`): drums quantised to 16ths (4/4, one tempo); per step and drum class the loudest hit
gives (hit, velocity / 127, 2 * offset) where offset is (quantised onset - true onset) in steps; non-overlapping
2-bar windows; the encoder input keeps only the hits (humanize). Training reads Roland TD-11 pitch classes (the Groove
MIDI Dataset kit), inference the General MIDI 9-class map.
"""

from __future__ import annotations

import collections
import copy
from pathlib import Path
from typing import Any

PIANO_MIN_MIDI_PITCH, PIANO_MAX_MIDI_PITCH = 21, 108
MEL_PROGRAMS = range(0, 32)
STEPS_PER_QUARTER, QUARTERS_PER_BAR = 4, 4
STEPS_PER_BAR = STEPS_PER_QUARTER * QUARTERS_PER_BAR
SLICE_BARS = 2
MAX_BARS = 100
MELODY_MAX_TENSORS = 5
OUTPUT_VELOCITY = 80
MELODY_DEPTH = PIANO_MAX_MIDI_PITCH + 1 - PIANO_MIN_MIDI_PITCH + 2  # 90
GROOVE_SPLIT_BARS = 2

ROLAND_DRUM_PITCH_CLASSES = [[36], [38, 37, 40], [42, 22, 44], [46, 26], [43, 58], [47, 45], [50, 48], [49, 52, 55, 57], [51, 53, 59]]
REDUCED_DRUM_PITCH_CLASSES = [
    [36, 35], [38, 27, 28, 31, 32, 33, 34, 37, 39, 40, 56, 65, 66, 75, 85], [42, 44, 54, 68, 69, 70, 71, 73, 78, 80, 22],
    [46, 67, 72, 74, 79, 81, 26], [45, 29, 41, 43, 61, 64, 84], [48, 47, 60, 63, 77, 86, 87], [50, 30, 62, 76, 83],
    [49, 52, 55, 57, 58], [51, 53, 59, 82],
]
DRUM_NAMES = ("kick", "snare", "closed hi-hat", "open hi-hat", "low tom", "mid tom", "high tom", "crash", "ride")


def _np_onehot(indices, depth, dtype=bool):
    import numpy as np

    onehot = np.zeros((len(indices), depth), dtype=dtype)
    onehot[np.arange(len(indices)), indices] = 1.0
    return onehot


def maybe_sample_items(seq, sample_size, randomize, rng=None):
    """`data.maybe_sample_items` (numpy's global generator upstream; an explicit one here when given)."""
    import numpy as np

    if not sample_size or len(seq) <= sample_size:
        return seq
    if randomize:
        chooser = rng if rng is not None else np.random
        indices = set(chooser.choice(len(seq), size=sample_size, replace=False))
        return [seq[i] for i in indices]
    return seq[:sample_size]


def midi_to_note_sequence(path: Path):
    import note_seq

    return note_seq.midi_file_to_note_sequence(str(path))


# --- melody ----------------------------------------------------------------------------------------------------------


def extract_melodies(quantized_sequence, search_start_step=0, min_bars=1, max_steps_truncate=None, gap_bars=1.0,
                     min_unique_pitches=1, ignore_polyphonic_notes=True, pad_end=True, filter_drums=True):
    """`melody_pipelines.extract_melodies` (statistics dropped; `max_steps_discard` unused by the converter)."""
    import note_seq
    import numpy as np
    from note_seq import melodies_lib, sequences_lib

    sequences_lib.assert_is_relative_quantized_sequence(quantized_sequence)
    melodies = []
    instruments = set(n.instrument for n in quantized_sequence.notes)
    steps_per_bar = int(sequences_lib.steps_per_bar_in_quantized_sequence(quantized_sequence))
    for instrument in instruments:
        instrument_search_start_step = search_start_step
        while 1:
            melody = note_seq.Melody()
            try:
                melody.from_quantized_sequence(quantized_sequence, instrument=instrument,
                                               search_start_step=instrument_search_start_step, gap_bars=gap_bars,
                                               ignore_polyphonic_notes=ignore_polyphonic_notes, pad_end=pad_end,
                                               filter_drums=filter_drums)
            except melodies_lib.PolyphonicMelodyError:
                break
            instrument_search_start_step = melody.end_step + (search_start_step - melody.end_step) % steps_per_bar
            if not melody:
                break
            if len(melody) < melody.steps_per_bar * min_bars:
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


def _encode_melody_event(event: int) -> int:
    if event < 0:
        return event + 2
    return event - PIANO_MIN_MIDI_PITCH + 2


def _decode_melody_event(index: int) -> int:
    if index < 2:
        return index - 2
    return index - 2 + PIANO_MIN_MIDI_PITCH


def _melody_part_tensors(note_sequence, training: bool, rng=None) -> list[Any]:
    """`OneHotMelodyConverter._to_tensors_fn` -> `LegacyEventListOneHotConverter.to_tensors` for one time-change part."""
    import note_seq

    notes = list(note_sequence.notes)
    del note_sequence.notes[:]
    note_sequence.notes.extend([n for n in notes if n.program in MEL_PROGRAMS and PIANO_MIN_MIDI_PITCH <= n.pitch <= PIANO_MAX_MIDI_PITCH])
    try:
        quantized = note_seq.quantize_note_sequence(note_sequence, STEPS_PER_QUARTER)
        if note_seq.steps_per_bar_in_quantized_sequence(quantized) != STEPS_PER_BAR:
            return []
    except (note_seq.BadTimeSignatureError, note_seq.NonIntegerStepsPerBarError, note_seq.NegativeTimeError):
        return []
    event_lists = extract_melodies(quantized, min_bars=1, gap_bars=1.0, max_steps_truncate=STEPS_PER_BAR * MAX_BARS,
                                   min_unique_pitches=1, ignore_polyphonic_notes=True, pad_end=True)
    slice_steps = STEPS_PER_BAR * SLICE_BARS
    sliced = []
    for events in event_lists:
        for i in range(slice_steps, len(events) + 1, STEPS_PER_BAR):
            sliced.append(events[i - slice_steps:i])
    # `_dedupe_and_sample` with no chords or keys, kept literal so the set order matches upstream's
    sliced_multievent_lists = [zip(*lists) for lists in zip(*[sliced])]
    multievent_tuples = list(set(tuple(l) for l in sliced_multievent_lists))
    multievent_tuples = maybe_sample_items(multievent_tuples, MELODY_MAX_TENSORS, training, rng)
    if not multievent_tuples:
        return []
    unique_event_tuples = list(zip(*[zip(*t) for t in multievent_tuples if t]))[0]
    return [_np_onehot([_encode_melody_event(e) for e in t], MELODY_DEPTH, bool) for t in unique_event_tuples]


def melody_tensors(note_sequence, training: bool = False, rng=None) -> list[Any]:
    """`OneHotMelodyConverter.to_tensors`: a list of (32, 90) bool arrays (encoder input = decoder target)."""
    from note_seq import sequences_lib

    results = []
    for part in sequences_lib.split_note_sequence_on_time_changes(note_sequence):
        tensors = _melody_part_tensors(part, training, rng)
        results.extend(maybe_sample_items(tensors, MELODY_MAX_TENSORS, training, rng))
    return maybe_sample_items(results, MELODY_MAX_TENSORS, training, rng)


def melody_from_tensors(samples) -> list[Any]:
    """`LegacyEventListOneHotConverter.from_tensors`: argmax events -> NoteSequence at 120 qpm, velocity 80."""
    import note_seq
    import numpy as np

    sequences = []
    for sample in samples:
        melody = note_seq.Melody(steps_per_bar=STEPS_PER_BAR, steps_per_quarter=STEPS_PER_QUARTER)
        for index in np.argmax(sample, axis=-1):
            melody.append(_decode_melody_event(int(index)))
        sequences.append(melody.to_sequence(velocity=OUTPUT_VELOCITY, qpm=note_seq.DEFAULT_QUARTERS_PER_MINUTE))
    return sequences


# --- groove ----------------------------------------------------------------------------------------------------------


def _class_map(classes):
    return {pitch: cls for cls, pitches in enumerate(classes) for pitch in pitches}


def groove_tensors(note_sequence, inferring: bool = False, humanize: bool = True) -> tuple[list[Any], list[Any], int]:
    """`GrooveConverter.to_tensors` for `groovae_2bar_humanize`: (encoder inputs, decoder targets, notes skipped).

    Upstream raises on a pitch outside the class map; here such notes are skipped and counted instead."""
    import note_seq
    import numpy as np
    from note_seq import sequences_lib

    pitch_class_map = _class_map(REDUCED_DRUM_PITCH_CLASSES if inferring else ROLAND_DRUM_PITCH_CLASSES)
    num_drums = len(ROLAND_DRUM_PITCH_CLASSES)
    try:
        quantized = sequences_lib.quantize_note_sequence(note_sequence, STEPS_PER_QUARTER)
        if note_seq.steps_per_bar_in_quantized_sequence(quantized) != STEPS_PER_BAR:
            return [], [], 0
        if not quantized.time_signatures:
            quantized.time_signatures.add(numerator=4, denominator=4)
    except (note_seq.BadTimeSignatureError, note_seq.NonIntegerStepsPerBarError, note_seq.NegativeTimeError,
            note_seq.MultipleTimeSignatureError, note_seq.MultipleTempoError):
        return [], [], 0
    beat_length = 60.0 / quantized.tempos[0].qpm
    step_length = beat_length / quantized.quantization_info.steps_per_quarter
    steps = collections.defaultdict(lambda: collections.defaultdict(list))
    skipped = 0
    for note in quantized.notes:
        drum = pitch_class_map.get(note.pitch)
        if drum is None:
            skipped += 1
            continue
        steps[int(note.quantized_start_step)][drum].append(note)
    if not quantized.notes:
        return [], [], skipped
    max_start_step = np.max([note.quantized_start_step for note in quantized.notes])
    total_bars = int(np.ceil((max_start_step + 1) / STEPS_PER_BAR))
    max_step = STEPS_PER_BAR * total_bars
    hit_vectors = np.zeros((max_step, num_drums))
    velocity_vectors = np.zeros((max_step, num_drums))
    offset_vectors = np.zeros((max_step, num_drums))
    for step in range(max_step):
        notes = steps[step]
        for drum in range(num_drums):
            drum_notes = notes[drum]
            if len(drum_notes) > 1:
                note = max(drum_notes, key=lambda n: n.velocity)
            elif len(drum_notes) == 1:
                note = drum_notes[0]
            else:
                note = None
            if note:
                hit_vectors[step, drum] = 1.0
                velocity_vectors[step, drum] = note.velocity / 127.0
                offset_vectors[step, drum] = (step_length * note.quantized_start_step - note.start_time) / step_length * 2
    in_hits, in_velocities, in_offsets = copy.deepcopy(hit_vectors), copy.deepcopy(velocity_vectors), copy.deepcopy(offset_vectors)
    if humanize:
        in_velocities[:] = 0
        in_offsets[:] = 0
    seqs = np.concatenate([hit_vectors, velocity_vectors, offset_vectors], axis=1)
    input_seqs = np.concatenate([in_hits, in_velocities, in_offsets], axis=1)
    window = STEPS_PER_BAR * GROOVE_SPLIT_BARS
    windows = lambda t: [t[i:i + window, :] for i in range(0, len(t) - window + 1, window)]  # noqa: E731
    return windows(input_seqs), windows(seqs), skipped


def groove_from_tensors(samples, inferring: bool = True) -> list[Any]:
    """`GrooveConverter.from_tensors` (continuous outputs): hits > 0.5 become 16th-long drum notes at 120 qpm."""
    import note_seq
    import numpy as np

    classes = REDUCED_DRUM_PITCH_CLASSES if inferring else ROLAND_DRUM_PITCH_CLASSES
    sequences = []
    for sample in samples:
        sequence = note_seq.NoteSequence()
        sequence.tempos.add(qpm=120)
        step_length = 60.0 / sequence.tempos[0].qpm / STEPS_PER_QUARTER
        for i in range(sample.shape[0]):
            hits, velocities, offsets = np.split(sample[i], 3)
            for j in range(len(hits)):
                if hits[j] > 0.5:
                    note = sequence.notes.add()
                    note.instrument = 9
                    note.is_drum = True
                    note.pitch = classes[j][0]
                    note.velocity = int(np.clip(int(np.round(velocities[j] * 127)), 0, 127))
                    offset = float(np.clip(offsets[j] / 2, -0.5, 0.5))
                    note.start_time = (i - offset) * step_length
                    note.end_time = note.start_time + step_length
        sequences.append(sequence)
    return sequences


# --- corpus reading, augmentation, writing -----------------------------------------------------------------------------


def read_midis(config: Any) -> list[Path]:
    import csv

    from arrietty.config import ConfigError

    column = config.musicvae.midi_column
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or column not in rows[0]:
        raise ConfigError(f"MusicVAE manifest needs a {column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"MusicVAE row {index}: {column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def read_examples(paths: list[Path], kind: str, *, rng, np_rng, augment: bool) -> tuple[list[tuple[Any, Any]], list[str]]:
    """Every file converted once in training mode (upstream caches the converted dataset, augmentation included)."""
    examples, skipped = [], []
    for path in paths:
        semitones = rng.randint(-5, 5) if (kind == "melody" and augment) else 0
        try:
            inputs, targets, unknown = examples_from_midi(path, kind, training=True, rng=np_rng, transpose=semitones)
        except Exception as error:  # a corrupt file is skipped, not fatal
            skipped.append(f"{path.name}: {error}")
            continue
        if unknown:
            skipped.append(f"{path.name}: {unknown} drum notes outside the Roland classes were ignored")
        if not inputs:
            skipped.append(f"{path.name}: no 2-bar {kind} window (4/4 with one tempo is required)")
            continue
        examples.extend(zip(inputs, targets))
    return examples, skipped


def transpose_sequence(note_sequence, semitones: int):
    """`NoteSequenceAugmenter.augment` with transposition only (`augment_note_sequence`, out-of-range notes deleted)."""
    from note_seq import sequences_lib

    return sequences_lib.augment_note_sequence(note_sequence, 1.0, 1.0, semitones, semitones, delete_out_of_range_notes=True)


def examples_from_midi(path: Path, kind: str, *, training: bool, rng=None, transpose: int = 0) -> tuple[list[Any], list[Any], int]:
    """(inputs, targets, skipped) for one MIDI file in the variant's representation."""
    sequence = midi_to_note_sequence(path)
    if kind == "melody":
        if transpose:
            sequence = transpose_sequence(sequence, transpose)
        tensors = melody_tensors(sequence, training=training, rng=rng)
        return tensors, tensors, 0
    return groove_tensors(sequence, inferring=not training)


def sequences_to_midi(sequences: list[Any], path: Path, gap_seconds: float = 0.0) -> float:
    """Concatenate NoteSequences back to back (each shifted by the previous one's total time + gap) into one MIDI file."""
    import note_seq

    combined = note_seq.NoteSequence()
    combined.tempos.add(qpm=120)
    combined.ticks_per_quarter = note_seq.STANDARD_PPQ
    offset = 0.0
    for sequence in sequences:
        for note in sequence.notes:
            item = combined.notes.add()
            item.CopyFrom(note)
            item.start_time += offset
            item.end_time += offset
        offset += max(sequence.total_time, 2 * QUARTERS_PER_BAR * 0.5) + gap_seconds
    combined.total_time = offset
    path.parent.mkdir(parents=True, exist_ok=True)
    note_seq.sequence_proto_to_midi_file(combined, str(path))
    return offset
