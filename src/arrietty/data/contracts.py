from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class MusicTrainingExample:
    example_id: str
    audio_path: Path
    tags: list[str] = field(default_factory=list)
    lyrics_path: Path | None = None
    caption: str | None = None
    title: str | None = None
    artist: str | None = None
    language: str | None = None
    bpm: float | None = None
    musical_key: str | None = None
    time_signature: str | None = None
    duration_sec: float | None = None
    task: str = "text_to_music"
    split: str = "train"


@dataclass(slots=True)
class ManifestSummary:
    total_examples: int
    split_counts: dict[str, int]
    task_counts: dict[str, int]
    language_counts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_examples": self.total_examples,
            "split_counts": self.split_counts,
            "task_counts": self.task_counts,
            "language_counts": self.language_counts,
        }


@dataclass(slots=True)
class ManifestValidationIssue:
    row_number: int
    field: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "row_number": self.row_number,
            "field": self.field,
            "message": self.message,
        }


@dataclass(slots=True)
class ManifestReport:
    manifest_path: Path
    examples: list[MusicTrainingExample]
    summary: ManifestSummary
    issues: list[ManifestValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_path": str(self.manifest_path),
            "summary": self.summary.to_dict(),
            "issues": [issue.to_dict() for issue in self.issues],
            "examples": [
                {
                    "id": example.example_id,
                    "audio_path": str(example.audio_path),
                    "lyrics_path": str(example.lyrics_path) if example.lyrics_path else None,
                    "caption": example.caption,
                    "tags": example.tags,
                    "title": example.title,
                    "artist": example.artist,
                    "language": example.language,
                    "bpm": example.bpm,
                    "key": example.musical_key,
                    "time_signature": example.time_signature,
                    "duration_sec": example.duration_sec,
                    "task": example.task,
                    "split": example.split,
                }
                for example in self.examples
            ],
        }
