"""MIDI <-> Piano Transformer token sequences: score2perf's encoders and datagen restated on note_seq.

note_seq (Apache-2.0) reads and writes MIDI and provides the performance / melody event encodings; the logic of
`magenta/models/score2perf/music_encoders.py` and `datagen_beam.py` (Apache-2.0, Copyright The Magenta Authors) is
restated for the two provisioned problems, so neither TensorFlow, tensor2tensor, Apache Beam nor Magenta is imported.
Encodings are compared with the unmodified upstream encoders in vendor/MusicTransformer/UPSTREAM_NOTICE.md.

* Targets (`MidiPerformanceEncoder(100 steps/s, 32 velocity bins, pitches 21..108, add_eos=True)` as in the colab's
  problems): ids 0 PAD, 1 EOS, then 2 + `PerformanceOneHotEncoding` index: 88 note-ons, 88 note-offs, 100 time shifts
  (10 ms .. 1 s), 32 velocities = 310.
* Melody inputs (`TextMelodyEncoderAbsolute(10 steps/s, 21..108)`): 0 PAD, 1 EOS (unused), 2 no event, 3 note off,
  4 + pitch - 21 = 92.
* Datagen (`ExtractExamplesDoFn`): sustain pedal applied to note ends and control changes dropped; notes outside 21..108
  dropped (`filter_invalid_notes`); augmentation over time stretch {0.95, 0.975, 1, 1.025, 1.05} x transposition
  -3..+3 (an augmentation that pushes a note out of range is skipped). Unconditional (`..._language_uncropped_aug`): whole
  performances, randomly cropped to the maximum length in training. Melody (`..._absmel2perf_5s_to_30s_aug10x`):
  performances split at random hops of 5..30 s, the melody inferred per segment (`infer_melody_for_sequence` with
  datagen's parameters) as a new instrument. That melody instrument is removed from the target, so targets contain
  accompaniment only and inputs contain the inferred melody; both are truncated to the maximum lengths.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

NUM_RESERVED = 2
STEPS_PER_SECOND = 100
NUM_VELOCITY_BINS = 32
MIN_PITCH, MAX_PITCH = 21, 108
MELODY_STEPS_PER_SECOND = 10
STRETCH_FACTORS = (0.95, 0.975, 1.0, 1.025, 1.05)
TRANSPOSE_AMOUNTS = (-3, -2, -1, 0, 1, 2, 3)
MIN_HOP_SECONDS, MAX_HOP_SECONDS = 5.0, 30.0
MELODY_INFERENCE = dict(melody_interval_scale=2.0, rest_prob=0.1, instantaneous_non_max_pitch_prob=1e-15,
                        instantaneous_non_empty_rest_prob=0.0, instantaneous_missing_pitch_prob=1e-15)


def _performance_encoding():
    import note_seq

    return note_seq.PerformanceOneHotEncoding(num_velocity_bins=NUM_VELOCITY_BINS, max_shift_steps=STEPS_PER_SECOND,
                                              min_pitch=MIN_PITCH, max_pitch=MAX_PITCH)


def target_vocab_size() -> int:
    return _performance_encoding().num_classes + NUM_RESERVED


def encode_performance(sequence, add_eos: bool = True) -> list[int]:
    """`MidiPerformanceEncoder.encode_note_sequence` (no n-grams)."""
    import note_seq

    encoding = _performance_encoding()
    performance = note_seq.Performance(note_seq.quantize_note_sequence_absolute(sequence, STEPS_PER_SECOND),
                                       num_velocity_bins=NUM_VELOCITY_BINS)
    ids = [encoding.encode_event(event) + NUM_RESERVED for event in performance]
    return ids + [1] if add_eos else ids


def decode_performance(ids) -> Any:
    """`MidiPerformanceEncoder.decode_to_note_sequence` after the colab's `decode` (cut at the first EOS)."""
    import note_seq

    ids = [int(i) for i in ids]
    if 1 in ids:
        ids = ids[:ids.index(1)]
    encoding = _performance_encoding()
    performance = note_seq.Performance(quantized_sequence=None, steps_per_second=STEPS_PER_SECOND,
                                       num_velocity_bins=NUM_VELOCITY_BINS)
    for i in ids:
        if i >= NUM_RESERVED:
            performance.append(encoding.decode_event(i - NUM_RESERVED))
    return performance.to_sequence()


def encode_melody(sequence) -> list[int]:
    """`TextMelodyEncoderAbsolute.encode_note_sequence`."""
    import note_seq

    encoding = note_seq.MelodyOneHotEncoding(min_note=MIN_PITCH, max_note=MAX_PITCH + 1)
    quantized = note_seq.quantize_note_sequence_absolute(sequence, MELODY_STEPS_PER_SECOND)
    melody = [note_seq.MELODY_NO_EVENT] * quantized.total_quantized_steps
    for note in sorted(quantized.notes, key=lambda n: n.start_time):
        melody[note.quantized_start_step] = note.pitch
        if note.quantized_end_step < quantized.total_quantized_steps:
            melody[note.quantized_end_step] = note_seq.MELODY_NOTE_OFF
    return [encoding.encode_event(event) + NUM_RESERVED for event in melody]


def melody_events_from_ids(ids) -> list[int]:
    """Melody ids -> events (-2 no event, -1 note off, pitch)."""
    out = []
    for i in ids:
        i = int(i)
        if i < NUM_RESERVED:
            continue
        index = i - NUM_RESERVED
        out.append(index - 2 if index < 2 else index - 2 + MIN_PITCH)
    return out


def midi_to_sequence(path: Path):
    import note_seq

    return note_seq.midi_file_to_note_sequence(str(path))


def snap_to_grid(sequence, fps: float):
    """Onsets and offsets rounded to a frame grid of `fps` frames per second (offsets at least one frame after onsets).

    Not part of upstream's datagen. The released checkpoints were trained on Onsets and Frames transcriptions (31.25
    frames per second), so this option aligns time shifts to that grid. 0 leaves timing untouched."""
    if not fps:
        return sequence
    for note in sequence.notes:
        note.start_time = round(note.start_time * fps) / fps
        note.end_time = max(note.start_time + 1.0 / fps, round(note.end_time * fps) / fps)
    sequence.total_time = max((n.end_time for n in sequence.notes), default=0.0)
    return sequence


def prepare_performance(sequence, grid_fps: float = 0.0):
    """Datagen's per-piece preparation: sustain applied, control changes dropped, drums and out-of-range pitches dropped
    (and, only when `grid_fps` is set, timing snapped to that frame grid)."""
    import note_seq

    sequence = note_seq.apply_sustain_control_changes(sequence)
    del sequence.control_changes[:]
    notes = [n for n in sequence.notes if not n.is_drum and MIN_PITCH <= n.pitch <= MAX_PITCH]
    if len(notes) < len(sequence.notes):
        del sequence.notes[:]
        sequence.notes.extend(notes)
    return snap_to_grid(sequence, grid_fps)


def augment(sequence, stretch: float, transpose: int):
    """`augment_note_sequence` of score2perf: None when the transposition deletes a note (DataAugmentationError)."""
    from note_seq import sequences_lib

    if stretch == 1.0 and transpose == 0:
        return sequence
    stretched = sequences_lib.stretch_note_sequence(sequence, stretch, in_place=False)
    _, deleted = sequences_lib.transpose_note_sequence(stretched, transpose, min_allowed_pitch=MIN_PITCH,
                                                       max_allowed_pitch=MAX_PITCH, in_place=True)
    return None if deleted else stretched


def split_hops(total_time: float, rng: random.Random) -> list[float]:
    """`ExtractExamplesDoFn.process` hop times for min 5 s / max 30 s."""
    hop_times = [0.0]
    while hop_times[-1] <= total_time - MIN_HOP_SECONDS:
        if hop_times[-1] + MAX_HOP_SECONDS < total_time:
            max_offset = min(MAX_HOP_SECONDS, total_time - MIN_HOP_SECONDS - hop_times[-1])
        else:
            max_offset = MAX_HOP_SECONDS
        hop_times.append(hop_times[-1] + rng.uniform(MIN_HOP_SECONDS, max_offset))
    return hop_times[1:-1]


def melody_segment(sequence) -> tuple[Any, Any] | None:
    """Return accompaniment performance and inferred melody score for one segment."""
    import note_seq
    from note_seq import melody_inference

    performance = copy.deepcopy(sequence)
    try:
        instrument = melody_inference.infer_melody_for_sequence(performance, **MELODY_INFERENCE)
    except melody_inference.MelodyInferenceError:
        return None
    score = copy.deepcopy(performance)
    kept = [n for n in performance.notes if n.instrument != instrument]
    del performance.notes[:]
    performance.notes.extend(kept)
    melody = [n for n in score.notes if n.instrument == instrument]
    del score.notes[:]
    score.notes.extend(melody)
    del performance.key_signatures[:]
    del performance.text_annotations[:]
    del note_seq
    return performance, score


def melody_from_midi(path: Path):
    """The colab's "upload your own" path: infer the melody instrument (default parameters), keep its notes, legato."""
    import note_seq

    sequence = midi_to_sequence(path)
    instrument = note_seq.infer_melody_for_sequence(sequence)
    notes = sorted((n for n in sequence.notes if n.instrument == instrument), key=lambda n: n.start_time)
    del sequence.notes[:]
    sequence.notes.extend(notes)
    for i in range(len(sequence.notes) - 1):
        sequence.notes[i].end_time = sequence.notes[i + 1].start_time
    return sequence


def melody_from_monophonic_midi(path: Path):
    """A MIDI file that already is a melody: its notes sorted by onset, highest pitch at shared onsets, legato."""
    sequence = midi_to_sequence(path)
    by_onset: dict[float, Any] = {}
    for note in sequence.notes:
        if note.is_drum:
            continue
        current = by_onset.get(round(note.start_time, 4))
        if current is None or note.pitch > current.pitch:
            by_onset[round(note.start_time, 4)] = note
    notes = [by_onset[k] for k in sorted(by_onset)]
    del sequence.notes[:]
    sequence.notes.extend(notes)
    return sequence


def read_midis(config: Any) -> list[Path]:
    import csv

    from arrietty.config import ConfigError

    column = config.music_transformer.midi_column
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or column not in rows[0]:
        raise ConfigError(f"Music Transformer manifest needs a {column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"Music Transformer row {index}: {column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


class ExampleSource:
    """Training examples as upstream's datagen would emit them, with augmentations encoded lazily and cached.

    Unconditional: one entry per piece; each draw picks an augmentation (when enabled) and a random crop.
    Melody: `replications` random 5..30 s splittings per piece (datagen: 10), one entry per (segment, augmentation) that
    encodes to non-empty targets and inputs, truncated to the maximum lengths.
    """

    def __init__(self, paths: list[Path], has_inputs: bool, *, max_target_length: int, max_input_length: int,
                 augmentation: bool, replications: int, seed: int, grid_fps: float = 0.0) -> None:
        self.has_inputs = has_inputs
        self.max_target_length, self.max_input_length = max_target_length, max_input_length
        self.augments = [(s, t) for s in STRETCH_FACTORS for t in TRANSPOSE_AMOUNTS] if augmentation else [(1.0, 0)]
        self.rng = random.Random(seed)
        self.skipped: list[str] = []
        self.pieces: list[Any] = []
        self._cache: dict[tuple[int, int], Any] = {}
        for path in paths:
            try:
                sequence = prepare_performance(midi_to_sequence(path), grid_fps)
            except Exception as error:  # a corrupt file is skipped, not fatal
                self.skipped.append(f"{path.name}: {error}")
                continue
            if not sequence.notes:
                self.skipped.append(f"{path.name}: no piano notes in 21..108")
                continue
            if not has_inputs:
                self.pieces.append(sequence)
                continue
            if sequence.total_time < MIN_HOP_SECONDS:
                self.skipped.append(f"{path.name}: shorter than {MIN_HOP_SECONDS:.0f} s")
                continue
            from note_seq import sequences_lib

            for _ in range(max(1, replications)):
                for segment in sequences_lib.split_note_sequence(sequence, split_hops(sequence.total_time, self.rng)):
                    pair = melody_segment(segment)
                    if pair is None:
                        self.skipped.append(f"{path.name}: melody inference failed on a segment")
                        continue
                    self.pieces.append(pair)

    def __len__(self) -> int:
        return len(self.pieces)

    def encoded(self, index: int, augment_index: int):
        key = (index, augment_index)
        if key not in self._cache:
            stretch, transpose = self.augments[augment_index]
            if self.has_inputs:
                performance, score = self.pieces[index]
                perf, mel = augment(performance, stretch, transpose), augment(score, stretch, transpose)
                value = None
                if perf is not None and mel is not None:
                    targets, inputs = encode_performance(perf), encode_melody(mel)
                    if len(targets) > 1 and inputs:
                        value = (targets[:self.max_target_length], inputs[:self.max_input_length])
            else:
                perf = augment(self.pieces[index], stretch, transpose)
                value = None
                if perf is not None:
                    targets = encode_performance(perf)
                    value = (targets, None) if len(targets) > 1 else None
            self._cache[key] = value
        return self._cache[key]

    def fixed(self, count: int) -> list[tuple[list[int], list[int] | None]]:
        """The first `count` examples without augmentation, cropped from the start (the before/after yardstick)."""
        out = []
        identity = self.augments.index((1.0, 0))
        for index in range(len(self.pieces)):
            value = self.encoded(index, identity)
            if value is not None:
                out.append((value[0][:self.max_target_length], value[1]))
            if len(out) >= count:
                break
        return out

    def draw(self) -> tuple[list[int], list[int] | None]:
        for _ in range(1000):
            index = self.rng.randrange(len(self.pieces))
            value = self.encoded(index, self.rng.randrange(len(self.augments)))
            if value is None:
                continue
            targets, inputs = value
            if not self.has_inputs and len(targets) > self.max_target_length:
                offset = self.rng.randrange(len(targets) - self.max_target_length + 1)
                targets = targets[offset:offset + self.max_target_length]
            return targets, inputs
        raise RuntimeError("no encodable example among 1000 draws")


def pad_batch(rows: list[list[int]], length: int | None = None):
    import torch

    width = length or max(len(r) for r in rows)
    batch = torch.zeros(len(rows), width, dtype=torch.long)
    for i, row in enumerate(rows):
        batch[i, :len(row)] = torch.tensor(row[:width], dtype=torch.long)
    return batch


def sequence_to_midi(sequence, path: Path) -> float:
    import note_seq

    path.parent.mkdir(parents=True, exist_ok=True)
    note_seq.sequence_proto_to_midi_file(sequence, str(path))
    return float(sequence.total_time)
