"""Interchange for managed audio collections and training manifests."""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.data.manifest import ManifestError, validate_manifest
from arrietty.data.pipeline import _filter_with_preview
from arrietty.music_captioning import MANIFEST_COLUMNS


def collection_rows(path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if not {"id", "audio_path"} <= set(headers) or len(headers) != len(set(headers)):
                raise ConfigError(f"Manifest requires unique headers including id and audio_path: {path}")
            for row in reader:
                if None in row or None in row.values() or not row["id"].strip() or not row["audio_path"].strip():
                    raise ConfigError(f"Malformed manifest row {reader.line_num}: {path}")
                for key in ("audio_path", "lyrics_path", "source_audio_path"):
                    if row.get(key):
                        row[key] = str((path.parent / row[key]).resolve())
                yield row
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ConfigError(f"Cannot read manifest {path}: {exc}") from exc


def write_collection(path, rows):
    fields = [*MANIFEST_COLUMNS, *sorted({key for row in rows for key in row} - set(MANIFEST_COLUMNS))]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            relative = dict(row)
            for key in ("audio_path", "lyrics_path", "source_audio_path"):
                if relative.get(key):
                    value = Path(relative[key])
                    if value.is_relative_to(path.parent):
                        relative[key] = value.relative_to(path.parent).as_posix()
            writer.writerow(relative)


def _identity(row, dedupe, digests):
    if dedupe == "id":
        return row["id"]
    path = Path(row["audio_path"])
    if dedupe == "path":
        return path, row.get("start_sec") or "", row.get("end_sec") or ""
    if path not in digests:
        try:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            digests[path] = digest.hexdigest()
        except OSError as exc:
            raise ConfigError(f"Cannot hash manifest audio {path}: {exc}") from exc
    return digests[path], row.get("start_sec") or "", row.get("end_sec") or ""


def finalize_collection(rows, params):
    filtered, preview = _filter_with_preview(rows, {**params, "min_examples": 0})
    kept = []
    seen, digests = set(), {}
    ids = set()
    for row in filtered:
        if params["dedupe"] != "none":
            key = _identity(row, params["dedupe"], digests)
            if key in seen:
                continue
            seen.add(key)
        if row["id"] in ids:
            raise ConfigError(f"Manifest has duplicate id {row['id']!r}. Enable ID deduplication or supply unique IDs.")
        ids.add(row["id"])
        kept.append(row)
    if len(kept) < params["min_examples"]:
        raise ConfigError(f"Dataset Manifest produced {len(kept)} rows; minimum is {params['min_examples']}.")
    return kept, {**preview, "output_examples": len(kept), "deduplicated_examples": len(filtered) - len(kept)}


def validate_collection(path):
    for row in collection_rows(path):
        try:
            timings = {key: float(row[key]) for key in ("start_sec", "end_sec", "duration_sec") if row.get(key)}
            if any(not math.isfinite(value) or value < 0 for value in timings.values()):
                raise ValueError("timings must be finite and nonnegative")
            if "end_sec" in timings and "start_sec" in timings:
                duration = timings["end_sec"] - timings["start_sec"]
                if duration <= 0 or not math.isclose(duration, timings.get("duration_sec", duration), abs_tol=0.01):
                    raise ValueError("start_sec, end_sec and duration_sec disagree")
            if not Path(row["audio_path"]).is_file():
                raise ValueError("audio_path must point to a file")
        except ValueError as exc:
            raise ConfigError(f"Invalid manifest row {row['id']!r}: {exc}") from exc
    try:
        validate_manifest(path)
    except ManifestError as exc:
        raise ConfigError(str(exc)) from exc
