from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class YueDatasetError(ValueError):
    """Raised when a YuE dataset source cannot be materialized."""


def _resolve_path(base_dir: Path, raw: str | None) -> Path | None:
    text = str(raw or "").strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _load_json_field(base_dir: Path, inline_value: str | None, path_value: str | None) -> Any:
    inline_text = str(inline_value or "").strip()
    if inline_text:
        return json.loads(inline_text)
    file_path = _resolve_path(base_dir, path_value)
    if file_path is None:
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def _candidate_keys(*values: str) -> list[str]:
    keys: list[str] = []
    for value in values:
        for item in str(value or "").replace("|", ",").split(","):
            stripped = item.strip()
            if stripped and stripped not in keys:
                keys.append(stripped)
    return keys


def _require_value(row: dict[str, str], row_number: int, *keys: str) -> str:
    for key in keys:
        value = str(row.get(key, "")).strip()
        if value:
            return value
    raise YueDatasetError(f"Manifest row {row_number} is missing required column(s): {', '.join(keys)}")


def _require_path(base_dir: Path, row: dict[str, str], row_number: int, *keys: str) -> Path:
    raw = _require_value(row, row_number, *keys)
    path = _resolve_path(base_dir, raw)
    assert path is not None
    if not path.exists():
        raise YueDatasetError(f"Manifest row {row_number} references a missing file: {path}")
    return path


def _first_present(row: dict[str, str], keys: list[str]) -> str:
    for key in keys:
        value = str(row.get(key, "")).strip()
        if value:
            return value
    return ""


def _build_genres(
    row: dict[str, str],
    *,
    genres_columns: list[str],
    tags_columns: list[str],
    language_columns: list[str],
    artist_columns: list[str],
    title_columns: list[str],
    caption_columns: list[str],
) -> str:
    explicit = _first_present(row, genres_columns)
    if explicit:
        return explicit
    tags = [
        item.strip()
        for item in _first_present(row, tags_columns).replace("|", ",").split(",")
        if item.strip()
    ]
    if tags:
        return ", ".join(tags)
    parts = [
        _first_present(row, language_columns),
        _first_present(row, artist_columns),
        _first_present(row, title_columns),
        _first_present(row, caption_columns),
    ]
    return ", ".join(part for part in parts if part)


def _validate_segmented_lyrics(row_number: int, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or "segmented_lyrics" not in value:
        raise YueDatasetError(
            f"Manifest row {row_number} has invalid YuE segmented lyrics data. "
            "Expected an object with a 'segmented_lyrics' list."
        )
    segments = value["segmented_lyrics"]
    if not isinstance(segments, list) or not segments:
        raise YueDatasetError(f"Manifest row {row_number} has empty YuE segmented lyrics data.")
    return value


def _validate_msa(row_number: int, value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise YueDatasetError(f"Manifest row {row_number} has invalid or empty YuE MSA data.")
    return value


def build_yue_jsonl_from_manifest(
    manifest_csv: Path,
    output_jsonl: Path,
    *,
    id_columns: list[str] | None = None,
    codec_columns: list[str] | None = None,
    vocals_codec_columns: list[str] | None = None,
    instrumental_codec_columns: list[str] | None = None,
    duration_columns: list[str] | None = None,
    msa_json_columns: list[str] | None = None,
    msa_path_columns: list[str] | None = None,
    segmented_lyrics_json_columns: list[str] | None = None,
    segmented_lyrics_path_columns: list[str] | None = None,
    genres_columns: list[str] | None = None,
    tags_columns: list[str] | None = None,
    language_columns: list[str] | None = None,
    artist_columns: list[str] | None = None,
    title_columns: list[str] | None = None,
    caption_columns: list[str] | None = None,
) -> list[dict[str, Any]]:
    manifest_csv = manifest_csv.resolve()
    if not manifest_csv.exists():
        raise YueDatasetError(f"Manifest file does not exist: {manifest_csv}")

    id_keys = id_columns or ["id"]
    codec_keys = codec_columns or ["yue_codec_path", "codec_path"]
    vocals_keys = vocals_codec_columns or ["yue_vocals_codec_path", "vocals_codec_path"]
    instrumental_keys = instrumental_codec_columns or ["yue_instrumental_codec_path", "instrumental_codec_path"]
    duration_keys = duration_columns or ["yue_audio_length_sec", "audio_length_in_sec", "duration_sec"]
    msa_json_keys = msa_json_columns or ["yue_msa_json"]
    msa_path_keys = msa_path_columns or ["yue_msa_path"]
    lyrics_json_keys = segmented_lyrics_json_columns or ["yue_segmented_lyrics_json"]
    lyrics_path_keys = segmented_lyrics_path_columns or ["yue_segmented_lyrics_path"]
    genre_keys = genres_columns or ["genres"]
    tag_keys = tags_columns or ["tags"]
    language_keys = language_columns or ["language"]
    artist_keys = artist_columns or ["artist"]
    title_keys = title_columns or ["title"]
    caption_keys = caption_columns or ["caption"]

    rows: list[dict[str, Any]] = []
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_number, row in enumerate(reader, start=2):
            example_id = _require_value(row, row_number, *id_keys)
            codec_path = _require_path(manifest_csv.parent, row, row_number, *codec_keys)
            vocals_path = _require_path(manifest_csv.parent, row, row_number, *vocals_keys)
            instrumental_path = _require_path(manifest_csv.parent, row, row_number, *instrumental_keys)
            duration_raw = _require_value(row, row_number, *duration_keys)
            try:
                duration_sec = float(duration_raw)
            except ValueError as exc:
                raise YueDatasetError(
                    f"Manifest row {row_number} has invalid YuE audio length '{duration_raw}'."
                ) from exc

            msa = _validate_msa(
                row_number,
                _load_json_field(
                    manifest_csv.parent,
                    _first_present(row, msa_json_keys),
                    _first_present(row, msa_path_keys),
                ),
            )
            segmented_lyrics = _validate_segmented_lyrics(
                row_number,
                _load_json_field(
                    manifest_csv.parent,
                    _first_present(row, lyrics_json_keys),
                    _first_present(row, lyrics_path_keys),
                ),
            )

            genres = _build_genres(
                row,
                genres_columns=genre_keys,
                tags_columns=tag_keys,
                language_columns=language_keys,
                artist_columns=artist_keys,
                title_columns=title_keys,
                caption_columns=caption_keys,
            )
            if not genres:
                raise YueDatasetError(
                    f"Manifest row {row_number} is missing YuE genres. Provide 'genres' or at least tags/caption metadata."
                )

            rows.append(
                {
                    "id": example_id,
                    "codec": str(codec_path),
                    "vocals_codec": str(vocals_path),
                    "instrumental_codec": str(instrumental_path),
                    "audio_length_in_sec": duration_sec,
                    "msa": msa,
                    "genres": genres,
                    "splitted_lyrics": segmented_lyrics,
                }
            )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
    return rows
