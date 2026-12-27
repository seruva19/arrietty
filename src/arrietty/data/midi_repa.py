"""Offline Standard MIDI File decoding and frame-aligned pitch targets."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from arrietty.config_base import ConfigError

if TYPE_CHECKING:
    import torch


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class MidiNoteEvent:
    start_sec: float
    end_sec: float
    pitch: int
    velocity: float

    def __post_init__(self):
        if not (_finite(self.start_sec) and _finite(self.end_sec) and 0 <= self.start_sec < self.end_sec):
            raise ConfigError("MIDI notes require finite times and positive duration")
        if type(self.pitch) is not int or not 0 <= self.pitch <= 127:
            raise ConfigError("MIDI pitch must be an integer in [0, 127]")
        if not _finite(self.velocity) or not 0 <= self.velocity <= 1:
            raise ConfigError("MIDI velocity must be in [0, 1]")


class _Reader(BytesIO):
    def take(self, size):
        data = self.read(size)
        if len(data) != size:
            raise ConfigError("Truncated MIDI data")
        return data

    def number(self, size=1):
        return int.from_bytes(self.take(size), "big")

    def vlq(self):
        value = 0
        for _ in range(4):
            byte = self.number()
            value = (value << 7) | (byte & 127)
            if byte < 128:
                return value
        raise ConfigError("Invalid MIDI variable-length quantity")

    def chunk(self, name):
        if self.take(4) != name:
            raise ConfigError(f"Expected MIDI chunk {name!r}")
        return _Reader(self.take(self.number(4)))


def _read_track(track, tempos, notes):
    tick = 0
    running = None
    active = defaultdict(deque)
    while True:
        tick += track.vlq()
        byte = track.number()
        if byte >= 0xF0:
            running = None
            if byte in (0xF0, 0xF7):
                track.take(track.vlq())
                continue
            if byte != 0xFF:
                raise ConfigError("Invalid MIDI system event")
            kind = track.number()
            payload = track.take(track.vlq())
            if kind == 0x2F:
                if payload or track.read(1) or any(active.values()):
                    raise ConfigError("Invalid MIDI track ending or unterminated note")
                return
            if kind == 0x51:
                tempo = int.from_bytes(payload, "big")
                if len(payload) != 3 or not tempo:
                    raise ConfigError("Invalid MIDI tempo")
                tempos[tick] = tempo
            continue
        if byte >= 128:
            running = byte
            byte = track.number()
        if running is None or byte >= 128:
            raise ConfigError("Invalid MIDI running status or data byte")
        command = running >> 4
        if command in (0xC, 0xD):
            continue
        velocity = track.number()
        if velocity >= 128:
            raise ConfigError("Invalid MIDI data byte")
        key = (running & 15, byte)
        if command == 9 and velocity:
            active[key].append((tick, velocity))
        elif command in (8, 9) and active[key]:
            start, strength = active[key].popleft()
            notes.append((start, tick, byte, strength))


def parse_midi_notes(midi_path: Path | str) -> list[MidiNoteEvent]:
    try:
        source = _Reader(Path(midi_path).read_bytes())
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigError("Cannot read MIDI file") from exc
    header = source.chunk(b"MThd")
    fmt, count, division = header.number(2), header.number(2), header.number(2)
    if fmt not in (0, 1) or not count or (fmt == 0 and count != 1) or not division:
        raise ConfigError("Invalid or unsupported MIDI header")
    tempos = {0: 500_000}
    notes = []
    for _ in range(count):
        _read_track(source.chunk(b"MTrk"), tempos, notes)
    if source.read(1):
        raise ConfigError("Unexpected trailing MIDI data")

    # Integrate the shared tempo map once, retaining integer precision until conversion.
    if division & 0x8000:
        fps = {24: 24, 25: 25, 29: 30000 / 1001, 30: 30}.get(256 - (division >> 8))
        if not fps or not division & 255:
            raise ConfigError("Invalid MIDI SMPTE time division")
        tempos = {0: 1}
        scale = fps * (division & 255)
    else:
        scale = division * 1_000_000
    elapsed = previous = 0
    tempo = tempos[0]
    seconds = {}
    for tick in sorted(tempos.keys() | {t for start, end, _, _ in notes for t in (start, end)}):
        elapsed += (tick - previous) * tempo
        seconds[tick] = elapsed / scale
        previous, tempo = tick, tempos.get(tick, tempo)
    return [MidiNoteEvent(seconds[a], seconds[b], p, v / 127) for a, b, p, v in sorted(notes)]


def encode_midi_to_frame_targets(
    notes_or_path, *, num_frames: int, duration_seconds: float, max_polyphony: int | None = None,
) -> dict[str, torch.Tensor]:
    import torch

    if type(num_frames) is not int or num_frames <= 0 or not _finite(duration_seconds) or duration_seconds <= 0:
        raise ConfigError("Expected a positive frame count and finite positive duration")
    if max_polyphony is not None and (type(max_polyphony) is not int or max_polyphony < 1):
        raise ConfigError("max_polyphony must be a positive integer")
    notes = parse_midi_notes(notes_or_path) if isinstance(notes_or_path, (str, Path)) else notes_or_path
    edges = [i * duration_seconds / num_frames for i in range(num_frames + 1)]
    edges[-1] = float(duration_seconds)
    roll = torch.zeros(num_frames, 3, 128, dtype=torch.float32, device="cpu")
    for note in notes:
        if not isinstance(note, MidiNoteEvent):
            raise ConfigError("Expected MidiNoteEvent entries")
        if note.start_sec >= duration_seconds:
            continue
        start = max(0, min(num_frames - 1, bisect_right(edges, note.start_sec) - 1))
        stop = min(num_frames, max(start + 1, bisect_left(edges, note.end_sec)))
        pitch = note.pitch
        roll[start:stop, 0, pitch] = 1
        roll[start, 1, pitch] = 1
        roll[start:stop, 2, pitch].clamp_min_(note.velocity)
    if max_polyphony is not None and max_polyphony < 128:
        # Stable descending sort starts at the highest pitch, with silence ranked last.
        score = roll[:, 2].masked_fill(roll[:, 0] == 0, -1)
        order = 127 - score.flip(1).argsort(descending=True, stable=True)
        roll.scatter_(2, order[:, None, max_polyphony:].expand(-1, 3, -1), 0)
    counts = roll[:, 0].sum(dim=1, dtype=torch.int32)
    return dict(piano_roll=roll, features=roll.reshape(num_frames, 384), valid_mask=counts.bool(), polyphony=counts)
