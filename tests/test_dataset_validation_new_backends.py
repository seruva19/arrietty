from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(backend: str, **values: str) -> SimpleNamespace:
    return SimpleNamespace(**{backend: SimpleNamespace(**values)})


@pytest.mark.parametrize(
    ("backend", "pitch", "minimum", "maximum"),
    (("gansynth", "60", 24, 84), ("nsynth", "0", 0, 127)),
)
def test_pitched_audio_contract_uses_configured_columns(
    tmp_path: Path, backend: str, pitch: str, minimum: int, maximum: int,
) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"sound,note\nmissing.wav,{pitch}\n", encoding="utf-8")
    config = _config(backend, audio_column="sound", pitch_column="note")

    unchecked = validate_canonical_dataset(
        manifest, target_backend=backend, check_files=False, config=config,
    )
    checked = validate_canonical_dataset(
        manifest, target_backend=backend, check_files=True, config=config,
    )

    assert unchecked["compatible"]
    assert {issue["code"] for issue in checked["backends"][0]["issues"]} == {"missing_file"}

    manifest.write_text(f"sound,note\nmissing.wav,{minimum - 1}\nmissing.wav,{maximum + 1}\nmissing.wav,nope\n", encoding="utf-8")
    invalid = validate_canonical_dataset(
        manifest, target_backend=backend, check_files=False, config=config,
    )
    assert [issue["code"] for issue in invalid["backends"][0]["issues"]] == [
        "invalid_pitch", "invalid_pitch", "invalid_pitch",
    ]


@pytest.mark.parametrize(
    ("backend", "config", "header"),
    (
        ("vidmuse", _config("vidmuse", video_column="movie"), "audio_path,movie"),
        ("tria", _config("tria", rhythm_column="rhythm", target_column="target"), "rhythm,target"),
    ),
)
def test_paired_file_contract_uses_configured_columns_and_manifest_relative_paths(
    tmp_path: Path, backend: str, config: SimpleNamespace, header: str,
) -> None:
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"{header}\nfirst.bin,second.bin\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend=backend, config=config)

    assert report["compatible"]


@pytest.mark.parametrize(
    ("backend", "config", "header"),
    (
        ("vidmuse", _config("vidmuse", video_column="movie"), "audio_path,movie"),
        ("tria", _config("tria", rhythm_column="rhythm", target_column="target"), "rhythm,target"),
    ),
)
def test_paired_file_contract_requires_values_even_without_file_checks(
    tmp_path: Path, backend: str, config: SimpleNamespace, header: str,
) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"{header}\n,missing.bin\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend=backend, check_files=False, config=config,
    )

    assert [issue["code"] for issue in report["backends"][0]["issues"]] == ["missing_value"]
