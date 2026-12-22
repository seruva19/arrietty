"""Multitrack MIDI songs for Arranger, and `train.py`'s loader restated.

Each song is read once (`song_from_midi`, the variant's labelling rule). An epoch visits every song once in a random
order, as upstream's generator does before `.repeat()`; each visit is one crop of `seq_len` notes starting at a random
note (from 0 when the song is shorter), transposed by a random -5..+6 semitones with the pitch index clipped to
[0, 127] exactly as `loader` clips it, then padded at the end with zeros (pitch 0 = padding, label 0 = no label).
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.training.arranger_runtime import PITCH_SHIFT, Song, song_from_midi


def read_midis(config: Any) -> list[Path]:
    section = config.arranger
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.midi_column not in rows[0]:
        raise ConfigError(f"Arranger manifest needs a {section.midi_column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.midi_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"Arranger row {index}: {section.midi_column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def read_songs(paths: list[Path], dataset: str) -> tuple[list[Song], list[str]]:
    songs, skipped = [], []
    for path in paths:
        try:
            song = song_from_midi(path, dataset)
        except Exception as error:  # a corrupt file is skipped, not fatal
            skipped.append(f"{path.name}: {error}")
            continue
        if len(song.time) < 2:
            skipped.append(f"{path.name}: fewer than two notes with a {dataset} instrument")
            continue
        songs.append(song)
    return songs, skipped


def crop(song: Song, seq_len: int, rng: random.Random | None, augment: bool) -> dict[str, list[int]]:
    """One training item: (time, pitch index, label index), not yet padded. `rng=None` takes the first notes, unshifted."""
    n = len(song.time)
    start = rng.randint(0, n - seq_len) if rng is not None and n > seq_len else 0
    end = start + seq_len
    pitch = [p + 1 for p in song.pitch[start:end]]
    if rng is not None and augment:
        semitone = rng.randint(PITCH_SHIFT[0], PITCH_SHIFT[1])
        pitch = [min(127, max(0, p + semitone)) for p in pitch]
    return {"time": list(song.time[start:end]), "pitch": pitch, "label": [l + 1 for l in song.label[start:end]]}


def collate(items: list[dict[str, list[int]]], seq_len: int, device: Any) -> dict[str, Any]:
    import torch

    def padded(key: str) -> Any:
        return torch.tensor([item[key] + [0] * (seq_len - len(item[key])) for item in items], dtype=torch.long, device=device)

    return {"time": padded("time"), "pitch": padded("pitch"), "label": padded("label")}


def epoch_batches(songs: list[Song], batch_size: int, seq_len: int, rng: random.Random, augment: bool) -> list[list[dict[str, list[int]]]]:
    order = rng.sample(range(len(songs)), len(songs))
    items = [crop(songs[i], seq_len, rng, augment) for i in order]
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
