from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(backend: str, **values: str) -> SimpleNamespace:
    return SimpleNamespace(**{backend: SimpleNamespace(**values)})


def _codes(report: dict) -> list[str]:
    return [issue["code"] for issue in report["backends"][0]["issues"]]


def test_audiox_uses_configured_columns_and_allows_blank_caption(tmp_path: Path) -> None:
    (tmp_path / "target.bin").write_bytes(b"not decoded by the light preflight")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("target,text,movie,guide\ntarget.bin,,,\n", encoding="utf-8")
    config = _config(
        "audiox", target_audio_column="target", caption_column="text",
        video_column="movie", audio_condition_column="guide",
    )

    report = validate_canonical_dataset(manifest, target_backend="audiox", config=config)

    assert report["compatible"]


@pytest.mark.parametrize("field", ("audio_path", "caption", "video_path", "audio_condition_path"))
def test_audiox_requires_all_four_headers(tmp_path: Path, field: str) -> None:
    headers = ["audio_path", "caption", "video_path", "audio_condition_path"]
    headers.remove(field)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(",".join(headers) + "\n" + ",".join("" for _ in headers) + "\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="audiox", check_files=False,
    )

    missing = [issue for issue in report["backends"][0]["issues"] if issue["code"] == "missing_column"]
    assert [issue["field"] for issue in missing] == [field]


def test_audiox_rejects_missing_target_and_nonempty_native_conditions(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,video_path,audio_condition_path\n"
        "missing.wav,,movie.mp4,guide.wav\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="audiox")

    assert _codes(report) == ["missing_file", "unsupported_conditioning", "unsupported_conditioning"]


def test_audiox_empty_manifest_is_incompatible(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption,video_path,audio_condition_path\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="audiox")

    assert not report["compatible"]
    assert [issue["code"] for issue in report["global_issues"]] == ["empty_dataset"]


def test_ezaudio_matches_selection_and_configured_columns(tmp_path: Path) -> None:
    (tmp_path / "train.bin").write_bytes(b"not decoded by the light preflight")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sound,text,partition,seconds\n"
        "train.bin,,train,1\n"
        "missing.wav,,validation,not-a-number\n"
        "missing.wav,,Train,2\n"
        "missing.wav,,train,0\n",
        encoding="utf-8",
    )
    config = _config(
        "ezaudio", audio_column="sound", caption_column="text",
        split_column="partition", audio_length_column="seconds",
    )

    report = validate_canonical_dataset(manifest, target_backend="ezaudio", config=config)

    assert report["compatible"]


@pytest.mark.parametrize("field", ("audio_path", "caption", "split", "audio_length"))
def test_ezaudio_requires_all_four_headers(tmp_path: Path, field: str) -> None:
    headers = ["audio_path", "caption", "split", "audio_length"]
    headers.remove(field)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(",".join(headers) + "\n" + ",".join("" for _ in headers) + "\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="ezaudio", check_files=False,
    )

    missing = [issue for issue in report["backends"][0]["issues"] if issue["code"] == "missing_column"]
    assert [issue["field"] for issue in missing] == [field]


def test_ezaudio_reports_bad_train_length_without_raising(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption,split,audio_length\nmissing.wav,,train,nope\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="ezaudio", check_files=False,
    )

    assert _codes(report) == ["invalid_audio_length", "empty_train_split"]


def test_ezaudio_checks_only_selected_audio_files(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,split,audio_length\n"
        "ignored.wav,,validation,3\n"
        "missing.wav,,train,3\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="ezaudio")

    assert _codes(report) == ["missing_file"]

