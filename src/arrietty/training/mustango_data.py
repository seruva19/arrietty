from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig


_CHORD_PATTERN = re.compile(r"(?P<root>[A-G](?:#|b)?)(?P<quality>[^/]*)?(?:/(?P<bass>[A-G](?:#|b)?))?")
_NATIVE_CHORD_QUALITIES = {"", "maj", "maj7", "m", "m6", "m7", "m7b5", "6", "7", "aug", "dim"}
_COLON_CHORD_QUALITIES = {":maj": "maj", ":min": "m"}


class MustangoDataset:
    def __init__(self, config: RunConfig) -> None:
        manifest = config.dataset.manifest_csv
        if manifest is None or not manifest.is_file():
            raise ConfigError("Mustango requires an existing dataset.manifest_csv")
        self.rows: list[dict[str, Any]] = []
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle), 1):
                caption = str(row.get(config.mustango.caption_column) or "").strip()
                audio = _audio_path(row, manifest)
                if not caption or not audio.is_file():
                    raise ConfigError(f"Mustango manifest row {index} needs a caption and existing audio")
                beats = _control(row.get(config.mustango.beats_column), [[], []])
                chords = _control(row.get(config.mustango.chords_column), [])
                chord_times = _control(row.get(config.mustango.chord_times_column), [])
                chords = _validate_controls(index, beats, chords, chord_times)
                self.rows.append({
                    "caption": caption, "audio": str(audio),
                    "beats": beats, "chords": chords, "chord_times": chord_times,
                })
        if not self.rows:
            raise ConfigError("Mustango manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def collate_mustango(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {key: [row[key] for row in rows] for key in rows[0]}


def _audio_path(row: dict[str, str], manifest: Path) -> Path:
    value = str(row.get("audio_path") or row.get("path") or row.get("file") or "").strip()
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _control(value: str | None, default: Any) -> Any:
    if not value or not value.strip():
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Mustango control column is not valid JSON: {value}") from exc


def _validate_controls(index: int, beats: Any, chords: Any, chord_times: Any) -> list[str]:
    numeric = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool)
    if not isinstance(beats, list) or len(beats) != 2 or not all(isinstance(values, list) for values in beats):
        raise ConfigError(f"Mustango manifest row {index} beats must be [times, beat_numbers]")
    if len(beats[0]) != len(beats[1]) or len(beats[0]) > 50:
        raise ConfigError(f"Mustango manifest row {index} beat times and numbers must align and contain at most 50 values")
    if not all(numeric(value) for values in beats for value in values):
        raise ConfigError(f"Mustango manifest row {index} beat controls must be numeric")
    if not isinstance(chords, list) or not all(isinstance(value, str) for value in chords):
        raise ConfigError(f"Mustango manifest row {index} chords must be a JSON list of strings")
    if not isinstance(chord_times, list) or not all(numeric(value) for value in chord_times):
        raise ConfigError(f"Mustango manifest row {index} chord_times must be a JSON list of numbers")
    if len(chords) != len(chord_times) or len(chords) > 20:
        raise ConfigError(f"Mustango manifest row {index} chords and chord_times must align and contain at most 20 values")
    return normalize_mustango_chords(chords, context=f"Mustango manifest row {index}")


def normalize_mustango_chords(chords: list[str], *, context: str) -> list[str]:
    normalized: list[str] = []
    for position, chord in enumerate(chords, 1):
        if chord in {"N", "pad"}:
            normalized.append(chord)
            continue
        match = _CHORD_PATTERN.fullmatch(chord)
        if match is None:
            raise ConfigError(f"{context} chord {position} has invalid Mustango notation: {chord!r}")
        quality = match.group("quality") or ""
        quality = _COLON_CHORD_QUALITIES.get(quality, quality)
        if quality not in _NATIVE_CHORD_QUALITIES:
            raise ConfigError(f"{context} chord {position} has unsupported Mustango quality: {chord!r}")
        bass = match.group("bass")
        normalized.append(match.group("root") + quality + (f"/{bass}" if bass else ""))
    return normalized
