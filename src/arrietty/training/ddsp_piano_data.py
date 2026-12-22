"""MIDI and audio for DDSP-Piano, as upstream's `ddsp_piano/utils/io_utils.py` reads them, without note_seq or pydub.

* `note_seq.midi_io.midi_file_to_note_sequence` (pretty_midi parse; notes and control changes in instrument order;
  total time = last note end) and `note_seq.sequences_lib.apply_sustain_control_changes` (CC64 >= 64 holds notes until
  the pedal lifts or the same pitch strikes again) are restated on plain objects with the protobuf's value equality.
* `sequences_lib.sequence_to_pianoroll(fps=250, min_pitch=21, max_pitch=108)`: `active`, `onset_velocities`
  (velocity / 127 on the onset window of one frame each side, times the note's frames) and `control_changes`
  (control value + 1 at the change's frame, 0 elsewhere); pedals are CC64-67 of that / 128.
* `MIDIRoll2Conditioning` (upstream, Apache-2.0) is restated verbatim: the 16 highest active pitches per frame, kept on
  stable voices.
* `load_audio_as_signal`: pydub's `set_channels(1)` (audioop.tomono, 0.5 / 0.5) and `set_frame_rate` (audioop.ratecv),
  then `pad_or_trim_to_expected_length` and division by 32767. The audioop module is the one pydub calls; files are read
  as 16-bit PCM (MAESTRO's format).
* `split_sequence_tf`: windows of `segment` seconds every `segment * (1 - overlap)`, as many as fit; `get_dataset` keeps
  segments whose unreduced polyphony never exceeds the 16 voices.
"""

from __future__ import annotations

import collections
import copy
import csv
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.configs.ddsp_piano import FRAME_RATE, N_SYNTHS, SAMPLE_RATE

MIN_PITCH, MAX_PITCH = 21, 108
MAX_VELOCITY = 127
ONSET_WINDOW = 1
_SUSTAIN_ON, _SUSTAIN_OFF, _NOTE_ON, _NOTE_OFF = 0, 1, 2, 3


class Note:
    """A NoteSequence.Note: compared by value, as protobuf messages are (list membership and `remove` rely on it)."""

    __slots__ = ("instrument", "program", "start_time", "end_time", "pitch", "velocity", "is_drum")

    def __init__(self, instrument: int, program: int, start_time: float, end_time: float, pitch: int, velocity: int, is_drum: bool):
        self.instrument, self.program, self.is_drum = instrument, program, is_drum
        self.start_time, self.end_time, self.pitch, self.velocity = start_time, end_time, pitch, velocity

    def _key(self) -> tuple:
        return (self.instrument, self.program, self.start_time, self.end_time, self.pitch, self.velocity, self.is_drum)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Note) and self._key() == other._key()

    __hash__ = None  # type: ignore[assignment]


@dataclass
class ControlChange:
    time: float
    control_number: int
    control_value: int
    instrument: int


@dataclass
class NoteSequence:
    notes: list[Note]
    control_changes: list[ControlChange]
    total_time: float


def read_midi(path: Path) -> NoteSequence:
    """`midi_io.midi_file_to_note_sequence`, keeping what the pianoroll uses."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(path))
    notes, changes, total = [], [], 0.0
    for number, instrument in enumerate(midi.instruments):
        for note in instrument.notes:
            if not total or note.end > total:
                total = note.end
            notes.append(Note(number, instrument.program, note.start, note.end, note.pitch, note.velocity, instrument.is_drum))
    for number, instrument in enumerate(midi.instruments):
        for change in instrument.control_changes:
            changes.append(ControlChange(change.time, change.number, change.value, number))
    return NoteSequence(notes, changes, total)


def apply_sustain(sequence: NoteSequence, sustain_control_number: int = 64) -> NoteSequence:
    """`sequences_lib.apply_sustain_control_changes`."""
    sequence = copy.deepcopy(sequence)
    events: list[tuple[float, int, Any]] = []
    events.extend((note.start_time, _NOTE_ON, note) for note in sequence.notes if not note.is_drum)
    events.extend((note.end_time, _NOTE_OFF, note) for note in sequence.notes if not note.is_drum)
    for change in sequence.control_changes:
        if change.control_number != sustain_control_number:
            continue
        events.append((change.time, _SUSTAIN_ON if change.control_value >= 64 else _SUSTAIN_OFF, change))
    events.sort(key=operator.itemgetter(0, 1))

    active: dict[int, list[Note]] = collections.defaultdict(list)
    sustained: dict[int, bool] = collections.defaultdict(lambda: False)
    time = 0
    for time, kind, event in events:
        if kind == _SUSTAIN_ON:
            sustained[event.instrument] = True
        elif kind == _SUSTAIN_OFF:
            sustained[event.instrument] = False
            kept = []
            for note in active[event.instrument]:
                if note.end_time < time:
                    note.end_time = time
                    if time > sequence.total_time:
                        sequence.total_time = time
                else:
                    kept.append(note)
            active[event.instrument] = kept
        elif kind == _NOTE_ON:
            if sustained[event.instrument]:
                kept = []
                for note in active[event.instrument]:
                    if note.pitch == event.pitch:
                        note.end_time = time
                        if note.start_time == note.end_time:
                            sequence.notes.remove(note)
                    else:
                        kept.append(note)
                active[event.instrument] = kept
            active[event.instrument].append(event)
        elif not sustained[event.instrument] and event in active[event.instrument]:
            active[event.instrument].remove(event)
    for notes in active.values():
        for note in notes:
            note.end_time = time
            sequence.total_time = time
    return sequence


def pianoroll(sequence: NoteSequence, frames_per_second: int = FRAME_RATE) -> tuple[Any, Any, Any]:
    """`sequences_lib.sequence_to_pianoroll` with upstream's arguments: (active, onset_velocities, control_changes)."""
    import numpy as np

    n_frames = int(sequence.total_time * frames_per_second + 1)
    roll = np.zeros((n_frames, MAX_PITCH - MIN_PITCH + 1), dtype=np.float32)
    onsets = np.zeros_like(roll)
    velocities = np.zeros_like(roll)
    controls = np.zeros((n_frames, 128), dtype=np.int32)

    def frames_from_times(start_time: float, end_time: float) -> tuple[int, int]:
        start_frame = int(start_time * frames_per_second)
        end_frame = int(math.ceil(end_time * frames_per_second))
        return start_frame, max(start_frame + 1, end_frame)

    for note in sorted(sequence.notes, key=lambda n: n.start_time):
        if note.pitch < MIN_PITCH or note.pitch > MAX_PITCH:
            continue
        start_frame, end_frame = frames_from_times(note.start_time, note.end_time)
        onset_start = max(0, start_frame - ONSET_WINDOW)
        onset_end = min(onsets.shape[0], start_frame + ONSET_WINDOW + 1)
        column = note.pitch - MIN_PITCH
        onsets[onset_start:onset_end, column] = 1.0
        roll[start_frame:end_frame, column] = 1.0
        if note.velocity > MAX_VELOCITY:
            raise ConfigError(f"MIDI note velocity {note.velocity} exceeds {MAX_VELOCITY}")
        velocities[start_frame:end_frame, column] = note.velocity / MAX_VELOCITY
    for change in sequence.control_changes:
        frame, _ = frames_from_times(change.time, 0)
        if frame < len(controls):
            controls[frame, change.control_number] = change.control_value + 1
    return roll, velocities * onsets, controls


class MIDIRoll2Conditioning:
    """Upstream's `ddsp_piano.utils.midi_encoders.MIDIRoll2Conditioning` (Apache-2.0, L. Renault), unchanged."""

    def __init__(self, n_synths: int = N_SYNTHS):
        import numpy as np

        self.n_synths = n_synths
        self.pitch_mul = np.arange(21, 21 + 88)
        self.reorder = np.arange(self.n_synths)
        self.assigner = 0
        self.assigned_pitch = np.zeros(n_synths)

    def update_assigner(self) -> None:
        self.assigner = (self.assigner + 1) % self.n_synths
        if 0 not in self.assigned_pitch:
            self.assigner = -1
        else:
            while self.assigned_pitch[self.assigner] != 0:
                self.assigner = (self.assigner + 1) % self.n_synths

    def __call__(self, roll: Any) -> tuple[Any, Any]:
        import numpy as np

        note_activity = roll[..., 0]
        polyphony = np.sum(note_activity, axis=-1)
        note_activity *= self.pitch_mul
        idxs = np.argsort(note_activity)[:, -self.n_synths:]
        note_activity = np.take_along_axis(note_activity, idxs, axis=-1)
        velocity = np.take_along_axis(roll[..., 1], idxs, axis=-1)
        t = 0
        for pitches in note_activity:
            common_notes = np.intersect1d(pitches, self.assigned_pitch)
            if t > 0 and len(common_notes) == len(np.unique(pitches)) and len(common_notes) == len(np.unique(self.assigned_pitch)):
                note_activity[t] = np.take(pitches, self.reorder)
                velocity[t] = np.take(velocity[t], self.reorder)
                t += 1
                continue
            reorder = np.zeros(self.n_synths, dtype=int)
            for c in range(self.n_synths):
                if self.assigned_pitch[c] not in pitches:
                    self.assigned_pitch[c] = 0
                    if self.assigner == -1:
                        self.update_assigner()
            for c in range(self.n_synths):
                if pitches[c] in self.assigned_pitch and pitches[c] != 0:
                    reorder[np.where(self.assigned_pitch == pitches[c])[0][0]] = c
            for c in range(self.n_synths):
                if pitches[c] not in self.assigned_pitch:
                    reorder[self.assigner] = c
                    self.assigned_pitch[self.assigner] = pitches[c]
                    self.update_assigner()
            for c in range(self.n_synths):
                if pitches[c] == 0:
                    reorder[self.assigner] = c
                    self.update_assigner()
            note_activity[t] = np.take(pitches, reorder)
            velocity[t] = np.take(velocity[t], reorder)
            self.reorder = reorder
            t += 1
        return np.stack([note_activity, velocity], axis=-1), polyphony


def midi_conditioning(sequence: NoteSequence, n_synths: int = N_SYNTHS) -> tuple[Any, Any, Any]:
    """(conditioning [frames, n_synths, 2] float32, pedal [frames, 4] float32, polyphony [frames] int32) of a sustained
    sequence, as `io_utils.load_data` returns them through `load_data_tf`'s casts."""
    import numpy as np

    active, onset_velocities, controls = pianoroll(sequence)
    roll = np.stack((active, onset_velocities), axis=-1)
    pedal = (controls[:, 64:68] / 128.0).astype(np.float32)
    conditioning, polyphony = MIDIRoll2Conditioning(n_synths)(roll)
    return conditioning.astype(np.float32), pedal, polyphony.astype(np.int32)


def ensure_sequence_length(sequence: Any, length: int, right: bool = True) -> Any:
    """`io_utils.ensure_sequence_length`."""
    import numpy as np

    original = sequence.shape[0]
    if original == length:
        return sequence
    if original > length:
        return sequence[:length] if right else sequence[-length:]
    pad = [(0, int(length - original))] if right else [(int(length - original), 0)]
    pad += [(0, 0)] * (len(sequence.shape) - 1)
    return np.pad(sequence, pad_width=pad)


def load_midi_for_synthesis(path: Path, duration: float | None = None, warm_up_seconds: float = 0.0,
                            n_synths: int = N_SYNTHS) -> dict[str, Any]:
    """`io_utils.load_midi_as_conditioning`: {conditioning [1, n, 16, 2], pedal [1, n, 4], duration seconds, frames}."""
    import numpy as np

    sequence = apply_sustain(read_midi(path))
    conditioning, pedal, _ = midi_conditioning(sequence, n_synths)
    target = int(np.ceil(sequence.total_time) * FRAME_RATE) if duration is None else int(duration * FRAME_RATE)
    conditioning, pedal = ensure_sequence_length(conditioning, target), ensure_sequence_length(pedal, target)
    if warm_up_seconds > 0.0:
        frames = target + int(warm_up_seconds * FRAME_RATE)
        conditioning = ensure_sequence_length(conditioning, frames, right=False)
        pedal = ensure_sequence_length(pedal, frames, right=False)
    return {"conditioning": conditioning[np.newaxis], "pedal": pedal[np.newaxis], "duration": target / FRAME_RATE + warm_up_seconds,
            "target_frames": target, "sequence": sequence}


def pad_or_trim(vector: Any, expected_len: int, len_tolerance: int = 20) -> Any:
    """`ddsp.spectral_ops.pad_or_trim_to_expected_length` (numpy path, pad value 0)."""
    import numpy as np

    difference = expected_len - vector.shape[-1]
    if abs(difference) > len_tolerance:
        raise ConfigError(f"Audio length {vector.shape[-1]} is more than {len_tolerance} samples from {expected_len}")
    if difference > 0:
        return np.pad(vector, (0, difference))
    return vector[:expected_len] if difference < 0 else vector


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> Any:
    """`io_utils.load_audio_as_signal`: 16-bit PCM, pydub's mono mix and audioop resampler, / 32767, float32."""
    import numpy as np
    import soundfile as sf

    try:
        import audioop  # the module pydub calls; in the standard library up to Python 3.12
    except ImportError as exc:  # pragma: no cover - Python 3.13 removed it
        raise ConfigError("DDSP-Piano audio loading needs the audioop module (Python <= 3.12), as upstream's pydub does") from exc

    data, rate = sf.read(str(path), dtype="int16", always_2d=True)
    frames, channels = data.shape
    raw = np.ascontiguousarray(data).tobytes()
    expected = int(float(frames) / rate * sample_rate)
    if channels == 2:
        raw = audioop.tomono(raw, 2, 0.5, 0.5)
    elif channels > 2:
        mono = np.zeros(frames, dtype=np.int64)
        for channel in range(channels):
            mono += data[:, channel].astype(np.int64) // channels
        raw = mono.astype(np.int16).tobytes()
    if rate != sample_rate and raw:
        raw, _ = audioop.ratecv(raw, 2, 1, rate, sample_rate, None)
    audio = pad_or_trim(np.frombuffer(raw, dtype=np.int16).astype(np.float32), expected)
    return audio / np.float32(np.iinfo(np.int16).max)


def split_sequence(x: Any, segment_seconds: float, rate: int, overlap: float) -> list[Any]:
    """`io_utils.split_sequence_tf`."""
    size = int(segment_seconds * rate)
    hop = int(size * (1 - overlap))
    out, step = [], 0
    while step + size <= x.shape[0]:
        out.append(x[step:step + size])
        step += hop
    return out


def read_pairs(config: Any) -> list[tuple[Path, Path]]:
    section = config.ddsp_piano
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0] or section.midi_column not in rows[0]:
        raise ConfigError(f"DDSP-Piano manifest needs {section.audio_column} and {section.midi_column} columns: {manifest}")
    pairs = []
    for index, row in enumerate(rows, start=1):
        paths = []
        for column in (section.audio_column, section.midi_column):
            raw = (row.get(column) or "").strip()
            path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not raw or not path.is_file():
                raise ConfigError(f"DDSP-Piano row {index}: {column} is missing or not a file: {raw!r}")
            paths.append(path)
        pairs.append((paths[0], paths[1]))
    return pairs


def prepare_segments(pairs: list[tuple[Path, Path]], segment_seconds: float, overlap: float,
                     n_synths: int = N_SYNTHS) -> tuple[dict[str, Any], dict[str, Any]]:
    """({audio [n, samples], conditioning [n, frames, 16, 2], pedal [n, frames, 4]}, stats) over every pair in order."""
    import numpy as np

    audio_out, conditioning_out, pedal_out = [], [], []
    seconds, dropped = 0.0, 0
    for audio_path, midi_path in pairs:
        audio = load_audio(audio_path)
        seconds += len(audio) / SAMPLE_RATE
        conditioning, pedal, polyphony = midi_conditioning(apply_sustain(read_midi(midi_path)), n_synths)
        parts = [split_sequence(audio, segment_seconds, SAMPLE_RATE, overlap), split_sequence(conditioning, segment_seconds, FRAME_RATE, overlap),
                 split_sequence(pedal, segment_seconds, FRAME_RATE, overlap), split_sequence(polyphony, segment_seconds, FRAME_RATE, overlap)]
        count = min(len(parts[0]), len(parts[1]))
        for i in range(count):
            if int(parts[3][i].max()) > n_synths:
                dropped += 1
                continue
            audio_out.append(parts[0][i])
            conditioning_out.append(parts[1][i])
            pedal_out.append(parts[2][i])
    if not audio_out:
        raise ConfigError(f"No DDSP-Piano segment: every pair is shorter than {segment_seconds:g} s or too polyphonic")
    batch = {"audio": np.stack(audio_out).astype(np.float32), "conditioning": np.stack(conditioning_out).astype(np.float32),
             "pedal": np.stack(pedal_out).astype(np.float32)}
    return batch, {"pairs": len(pairs), "seconds": round(seconds, 1), "segments": len(audio_out), "dropped_over_polyphony": dropped}


def batch_order(count: int, batch_size: int, steps: int, rng: Any) -> list[list[int]]:
    """Shuffled, repeated, batched with the remainder dropped (`shuffle().repeat().padded_batch(drop_remainder=True)`)."""
    stream: list[int] = []
    while len(stream) < steps * batch_size:
        order = list(range(count))
        rng.shuffle(order)
        stream.extend(order)
    return [stream[i * batch_size:(i + 1) * batch_size] for i in range(steps)]
