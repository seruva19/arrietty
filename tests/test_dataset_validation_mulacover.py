from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(**values: str) -> SimpleNamespace:
    return SimpleNamespace(mulacover=SimpleNamespace(**values))


def _issues(report: dict) -> list[dict]:
    return report["backends"][0]["issues"]


def _codes(report: dict) -> list[str]:
    return [issue["code"] for issue in _issues(report)]


def test_exact_midi_mode_uses_overrides_inline_tokens_and_optional_split(tmp_path: Path) -> None:
    (tmp_path / "melody.mid").write_bytes(b"midi")
    (tmp_path / "chord.mid").write_bytes(b"midi")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "words,style,codes,melody,chord,split\n"
        'literal lyrics,literal tags,"[[1,2],[3,4]]",melody.mid,chord.mid,train\n'
        "ignored,,,,,validation\n",
        encoding="utf-8",
    )
    config = _config(
        token_source="exact", conditioning_source="midi", lyrics_column="words", tags_column="style",
        audio_tokens_column="codes", melody_midi_column="melody", chord_midi_column="chord",
        drum_midi_column="", audio_column="sound", reference_audio_column="reference",
    )

    report = validate_canonical_dataset(manifest, target_backend="mulacover", config=config)

    assert report["compatible"]
    assert _codes(report) == ["token_semantics_unchecked"]
    assert _issues(report)[0]["severity"] == "info"


def test_missing_split_defaults_to_train_and_text_paths_are_optional(tmp_path: Path) -> None:
    (tmp_path / "melody.mid").write_bytes(b"midi")
    (tmp_path / "chord.mid").write_bytes(b"midi")
    (tmp_path / "lyrics.txt").write_text("lyrics", encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "lyrics,tags,audio_tokens_path,melody_midi,chord_midi\n"
        'lyrics.txt,nonexistent-tags-file.txt,"[[1],[2]]",melody.mid,chord.mid\n',
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="mulacover")

    assert report["compatible"]


def test_incomplete_train_rows_are_skipped_and_at_least_one_complete_is_required(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "lyrics,tags,audio_tokens_path,melody_midi,chord_midi,split\n"
        'lyrics,tags,"[[1],[2]]",,chord.mid,train\n'
        "ignored,,,,,validation\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="mulacover", check_files=False,
    )

    assert _codes(report) == ["skipped_incomplete_row", "empty_train_split"]
    assert _issues(report)[0]["severity"] == "warning"


def test_heartcodec_reference_mode_checks_only_relevant_files(tmp_path: Path) -> None:
    (tmp_path / "target.wav").write_bytes(b"not decoded")
    (tmp_path / "reference.wav").write_bytes(b"not decoded")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,lyrics,tags,reference_audio\n"
        "target.wav,lyrics,tags,reference.wav\n",
        encoding="utf-8",
    )
    config = _config(token_source="heartcodec_encoder", conditioning_source="reference_audio")

    report = validate_canonical_dataset(manifest, target_backend="mulacover", config=config)

    assert report["compatible"]
    assert _codes(report) == ["heartcodec_unchecked"]
    assert _issues(report)[0]["severity"] == "info"


def test_heartcodec_reference_mode_reports_missing_selected_files(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,lyrics,tags,reference_audio\n"
        "target.wav,lyrics,tags,reference.wav\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="mulacover",
        config=_config(token_source="heartcodec_encoder", conditioning_source="reference_audio"),
    )

    assert _codes(report) == ["missing_file", "missing_file", "heartcodec_unchecked"]


def test_configured_drum_header_is_required_but_row_value_is_optional(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "lyrics,tags,audio_tokens_path,melody_midi,chord_midi\n"
        'lyrics,tags,"[[1],[2]]",melody.mid,chord.mid\n',
        encoding="utf-8",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="mulacover", check_files=False,
        config=_config(drum_midi_column="drums"),
    )

    assert _codes(report) == ["missing_column", "token_semantics_unchecked"]
    assert _issues(report)[0]["field"] == "drums"


def test_safe_npy_tokens_get_basic_shape_validation(tmp_path: Path) -> None:
    np.save(tmp_path / "tokens.npy", np.ones((1, 8), dtype=np.int64), allow_pickle=False)
    (tmp_path / "melody.mid").write_bytes(b"midi")
    (tmp_path / "chord.mid").write_bytes(b"midi")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "lyrics,tags,audio_tokens_path,melody_midi,chord_midi\n"
        "lyrics,tags,tokens.npy,melody.mid,chord.mid\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="mulacover")

    assert _codes(report) == ["invalid_token_shape", "token_semantics_unchecked"]


def test_zip_archive_disguised_as_npy_is_rejected_cleanly(tmp_path: Path) -> None:
    archive = tmp_path / "tokens.npy"
    with archive.open("wb") as handle:
        np.savez(handle, tokens=np.ones((2, 8), dtype=np.int64))
    (tmp_path / "melody.mid").touch()
    (tmp_path / "chord.mid").touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "lyrics,tags,audio_tokens_path,melody_midi,chord_midi\n"
        "lyrics,tags,tokens.npy,melody.mid,chord.mid\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="mulacover")

    assert _codes(report) == ["invalid_tokens", "token_semantics_unchecked"]


def test_binary_token_files_are_existence_checked_with_explicit_deep_limit(tmp_path: Path) -> None:
    (tmp_path / "tokens.safetensors").write_bytes(b"not inspected")
    (tmp_path / "melody.mid").write_bytes(b"midi")
    (tmp_path / "chord.mid").write_bytes(b"midi")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "lyrics,tags,audio_tokens_path,melody_midi,chord_midi\n"
        "lyrics,tags,tokens.safetensors,melody.mid,chord.mid\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="mulacover")

    assert report["compatible"]
    assert _codes(report) == ["token_payload_unchecked"]
    assert _issues(report)[0]["severity"] == "info"


def test_required_headers_follow_both_modes(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("lyrics,tags\nlyrics,tags\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="mulacover", check_files=False,
        config=_config(token_source="heartcodec_encoder", conditioning_source="reference_audio"),
    )

    missing = [issue["field"] for issue in _issues(report) if issue["code"] == "missing_column"]
    assert missing == ["audio_path", "reference_audio"]
