"""Raw-MIDI input path for Notochord's event likelihood objective."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError


@dataclass(slots=True)
class EventSequence:
    instrument: list[int]
    pitch: list[int]
    time: list[float]
    velocity: list[float]


def midi_to_events(path: Path) -> EventSequence:
    """Apply the released Lakh event convention to one standard MIDI file."""
    import mido

    midi = mido.MidiFile(path)
    if midi.type == 2:
        raise ValueError("type-2 MIDI is asynchronous")
    programs = {9: 129}
    tempo = 500_000
    absolute = 0.0
    last_event = 0.0
    rows: list[tuple[float, int, int, float]] = []
    for message in mido.merge_tracks(midi.tracks):
        absolute += mido.tick2second(message.time, midi.ticks_per_beat, tempo)
        if message.type == "set_tempo":
            tempo = message.tempo
        elif message.type == "program_change":
            programs[message.channel] = message.program + 1 + (128 if message.channel == 9 else 0)
        elif message.type in {"note_on", "note_off"}:
            instrument = programs.get(message.channel, 129 if message.channel == 9 else 257 + message.channel)
            instrument = min(320, instrument)
            velocity = float(message.velocity if message.type == "note_on" else 0)
            if velocity == 0 and message.type == "note_on":
                velocity = 0.0
            rows.append((absolute, instrument, int(message.note), velocity))
    rows.sort(key=lambda row: row[0])
    instruments, pitches, times, velocities = [], [], [], []
    for absolute, instrument, pitch, velocity in rows:
        instruments.append(instrument)
        pitches.append(pitch)
        times.append(max(0.0, absolute - last_event))
        velocities.append(velocity)
        last_event = absolute
    if not rows:
        raise ValueError("no note events")
    return EventSequence(instruments, pitches, times, velocities)


def read_sequences(config: Any) -> tuple[list[EventSequence], list[str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None:
        raise ConfigError("Notochord requires dataset.manifest_csv")
    sequences: list[EventSequence] = []
    skipped: list[str] = []
    with Path(manifest).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if config.notochord.midi_column not in (reader.fieldnames or []):
            raise ConfigError(f"Notochord manifest lacks column {config.notochord.midi_column!r}")
        for row in reader:
            raw = str(row.get(config.notochord.midi_column, "") or "").strip()
            path = Path(raw)
            if not path.is_absolute():
                path = Path(manifest).parent / path
            try:
                sequence = midi_to_events(path)
                if len(sequence.pitch) < 2:
                    raise ValueError("fewer than two note events")
                sequences.append(sequence)
            except Exception as exc:  # one malformed MIDI must not discard a corpus
                skipped.append(f"{path}: {exc}")
    return sequences, skipped


def collate(sequences: list[EventSequence], length: int, device: Any, *, augment: bool, rng: random.Random,
            transpose: int = 5, tempo_augmentation: float = 0.1, remap_instruments: bool = True):
    import torch

    batch: list[tuple[list[int], list[int], list[float], list[float]]] = []
    for seq in sequences:
        n = min(length - 1, len(seq.pitch))
        start = rng.randint(0, max(0, len(seq.pitch) - n)) if augment else 0
        inst = list(seq.instrument[start:start + n])
        pitch = list(seq.pitch[start:start + n])
        delta = list(seq.time[start:start + n])
        velocity = list(seq.velocity[start:start + n])
        if augment:
            if remap_instruments:
                melodic_pool, drum_pool = list(range(257, 289)), list(range(289, 321))
                rng.shuffle(melodic_pool)
                rng.shuffle(drum_pool)
                mapping: dict[int, int] = {}
                for instrument in sorted(set(inst)):
                    if instrument > 256 or rng.random() < 0.1:
                        pool = drum_pool if 129 <= instrument <= 256 or instrument >= 289 else melodic_pool
                        if pool:
                            mapping[instrument] = pool.pop()
                inst = [mapping.get(instrument, instrument) for instrument in inst]
            melodic = [p for p, i in zip(pitch, inst) if not (129 <= i <= 256 or 289 <= i <= 320)]
            if melodic:
                bound = transpose
                lo, hi = max(-bound, -min(melodic)), min(bound, 127 - max(melodic))
                shift = rng.randint(lo, hi)
                pitch = [p if 129 <= i <= 256 or 289 <= i <= 320 else p + shift for p, i in zip(pitch, inst)]
            speed = 1 + rng.uniform(-tempo_augmentation, tempo_augmentation)
            delta = [max(0.0, t * speed) for t in delta]
        batch.append(([0] + inst, [128] + pitch, [0.0] + delta, [0.0] + velocity))
    width = max(len(item[0]) for item in batch)
    tensors: dict[str, Any] = {}
    for key, index, dtype in (("instrument", 0, torch.long), ("pitch", 1, torch.long),
                              ("time", 2, torch.float32), ("velocity", 3, torch.float32)):
        value = torch.zeros((len(batch), width), dtype=dtype)
        for row, item in enumerate(batch):
            value[row, :len(item[index])] = torch.tensor(item[index], dtype=dtype)
        tensors[key] = value.to(device)
    mask = torch.zeros((len(batch), width), dtype=torch.bool)
    end = torch.ones((len(batch), width), dtype=torch.long)
    for row, item in enumerate(batch):
        mask[row, :len(item[0])] = True
        end[row, :max(0, len(item[0]) - 1)] = 0
    tensors["mask"] = mask.to(device)
    tensors["end"] = end.to(device)
    return tensors
