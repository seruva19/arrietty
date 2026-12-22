"""Songs for MLP Singer: upstream's triplets, through upstream's own preprocessing.

A row names a MIDI melody, its Korean lyrics (one syllable per note) and the sung recording. `Preprocessor` aligns
syllables and notes to 256-sample frames and computes the recording's log-mel; nothing here re-derives either.
Upstream's dataset then serves every 192-frame window of every song, sliding one frame at a time.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.mlp_singer import CHUNK, HOP, SAMPLE_RATE


def read_triplets(config: Any) -> list[dict[str, Path]]:
    section = config.mlp_singer
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"MLP Singer manifest is empty: {manifest}")
    columns = (("midi", section.midi_column), ("lyrics", section.lyrics_column), ("audio", section.audio_column))
    absent = [column for _, column in columns if column not in rows[0]]
    if absent:
        raise ConfigError(f"MLP Singer manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")
    triplets = []
    for index, row in enumerate(rows, start=1):
        item = {}
        for key, column in columns:
            raw = (row.get(column) or "").strip()
            path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not raw or not path.is_file():
                raise ConfigError(f"MLP Singer row {index}: {column} is missing or not a file: {raw!r}")
            item[key] = path
        triplets.append(item)
    return triplets


def prepare_song(frontend: Any, triplet: dict[str, Path]) -> dict[str, Any]:
    """Upstream's preprocessing of one song, with its assertion failures turned into readable errors."""
    try:
        notes, phonemes, mel = frontend(str(triplet["midi"]), str(triplet["lyrics"]), str(triplet["audio"]))
    except AssertionError as error:
        raise ConfigError(
            f"MLP Singer could not align {triplet['midi'].name}: each Korean syllable needs exactly one MIDI note, "
            f"every note must be MIDI 53-77, and the recording must be 16-bit PCM in [-1, 1] ({error})"
        ) from error
    length = min(len(notes), len(mel))
    if length < CHUNK:
        raise ConfigError(f"{triplet['audio'].name} is {length} frames; MLP Singer trains on {CHUNK}-frame windows "
                          f"({CHUNK * HOP / SAMPLE_RATE:.2f} s)")
    return {"notes": notes[:length], "phonemes": phonemes[:length], "mel": mel[:length], "name": triplet["audio"].stem}


def windows(corpus: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return [(song, start) for song, item in enumerate(corpus) for start in range(len(item["notes"]) - CHUNK + 1)]
