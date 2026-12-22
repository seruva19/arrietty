"""Manifest validation coverage.

Exercises `arrietty.data.manifest.validate_manifest` (the engine behind the
`arrietty validate-manifest` CLI command):
  * structural validation of the example manifest when available,
  * required-column enforcement,
  * a well-formed in-memory manifest validates and summarises correctly.

File-existence checks are disabled where appropriate so the tests do not depend on
the referenced audio actually being on disk.
"""
from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_MANIFEST = PROJECT_ROOT / "datasets" / "example-manifest.csv"


def test_example_manifest_validates_structurally() -> None:
    from arrietty.data.manifest import validate_manifest

    if not EXAMPLE_MANIFEST.is_file():
        pytest.skip(f"example manifest not available: {EXAMPLE_MANIFEST}")

    report = validate_manifest(EXAMPLE_MANIFEST, skip_file_checks=True)
    assert report.summary.total_examples > 0
    assert len(report.examples) == report.summary.total_examples
    # to_dict() is what the CLI serialises; make sure it succeeds.
    payload = report.to_dict()
    assert isinstance(payload, dict)


def test_missing_required_columns_raises(tmp_path: Path) -> None:
    from arrietty.data.manifest import ManifestError, validate_manifest

    bad = tmp_path / "bad.csv"
    bad.write_text("title,artist\nSong,Someone\n", encoding="utf-8")

    with pytest.raises(ManifestError):
        validate_manifest(bad, skip_file_checks=True)


def test_missing_file_raises_returns_error(tmp_path: Path) -> None:
    from arrietty.data.manifest import ManifestError, validate_manifest

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path\ntrack-1,does_not_exist.wav\n",
        encoding="utf-8",
    )
    # Without skip_file_checks the missing audio file is a validation issue.
    with pytest.raises(ManifestError):
        validate_manifest(manifest, skip_file_checks=False)


def test_valid_manifest_summary(tmp_path: Path) -> None:
    from arrietty.data.manifest import validate_manifest

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,language,task,split\n"
        "track-1,a.wav,en,text_to_music,train\n"
        "track-2,b.wav,en,text_to_music,val\n",
        encoding="utf-8",
    )

    report = validate_manifest(manifest, skip_file_checks=True)
    assert report.summary.total_examples == 2
    assert report.summary.split_counts.get("train") == 1
    assert report.summary.split_counts.get("val") == 1
    assert report.summary.language_counts.get("en") == 2
