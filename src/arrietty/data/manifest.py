from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .contracts import (
    ManifestReport,
    ManifestSummary,
    ManifestValidationIssue,
    MusicTrainingExample,
)


REQUIRED_COLUMNS = {"id", "audio_path"}


class ManifestError(ValueError):
    """Raised when a dataset manifest fails validation."""


def _parse_tags(raw: str | None) -> list[str]:
    if not raw:
        return []
    normalized = raw.replace("|", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _parse_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def validate_manifest(
    path: str | Path,
    *,
    skip_file_checks: bool = False,
) -> ManifestReport:
    manifest_path = Path(path).resolve()
    if not manifest_path.exists():
        raise ManifestError(f"Manifest file does not exist: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing_columns = sorted(REQUIRED_COLUMNS - fieldnames)
        if missing_columns:
            raise ManifestError(
                f"Manifest is missing required columns: {', '.join(missing_columns)}"
            )

        examples: list[MusicTrainingExample] = []
        issues: list[ManifestValidationIssue] = []
        for row_index, row in enumerate(reader, start=2):
            example_id = (row.get("id") or "").strip()
            audio_value = (row.get("audio_path") or "").strip()
            if not example_id:
                issues.append(
                    ManifestValidationIssue(row_number=row_index, field="id", message="Value is required.")
                )
                continue
            if not audio_value:
                issues.append(
                    ManifestValidationIssue(
                        row_number=row_index,
                        field="audio_path",
                        message="Value is required.",
                    )
                )
                continue

            audio_path = (manifest_path.parent / audio_value).resolve()
            lyrics_raw = (row.get("lyrics_path") or "").strip()
            lyrics_path = (manifest_path.parent / lyrics_raw).resolve() if lyrics_raw else None

            if not skip_file_checks and not audio_path.exists():
                issues.append(
                    ManifestValidationIssue(
                        row_number=row_index,
                        field="audio_path",
                        message=f"File does not exist: {audio_path}",
                    )
                )
            if lyrics_path is not None and not skip_file_checks and not lyrics_path.exists():
                issues.append(
                    ManifestValidationIssue(
                        row_number=row_index,
                        field="lyrics_path",
                        message=f"File does not exist: {lyrics_path}",
                    )
                )

            try:
                example = MusicTrainingExample(
                    example_id=example_id,
                    audio_path=audio_path,
                    lyrics_path=lyrics_path,
                    caption=(row.get("caption") or "").strip() or None,
                    tags=_parse_tags(row.get("tags")),
                    title=(row.get("title") or "").strip() or None,
                    artist=(row.get("artist") or "").strip() or None,
                    language=(row.get("language") or "").strip() or None,
                    bpm=_parse_float(row.get("bpm")),
                    musical_key=(row.get("key") or "").strip() or None,
                    time_signature=(row.get("time_signature") or "").strip() or None,
                    duration_sec=_parse_float(row.get("duration_sec")),
                    task=(row.get("task") or "text_to_music").strip() or "text_to_music",
                    split=(row.get("split") or "train").strip() or "train",
                )
            except ValueError as exc:
                issues.append(
                    ManifestValidationIssue(
                        row_number=row_index,
                        field="row",
                        message=str(exc),
                    )
                )
                continue

            examples.append(example)

    summary = ManifestSummary(
        total_examples=len(examples),
        split_counts=dict(Counter(example.split for example in examples)),
        task_counts=dict(Counter(example.task for example in examples)),
        language_counts=dict(Counter((example.language or "unknown") for example in examples)),
    )
    if issues:
        first = issues[0]
        raise ManifestError(
            f"Manifest validation failed with {len(issues)} issue(s). "
            f"First issue: row {first.row_number} {first.field} {first.message}"
        )
    return ManifestReport(
        manifest_path=manifest_path,
        examples=examples,
        summary=summary,
        issues=issues,
    )
