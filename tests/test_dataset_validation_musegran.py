from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(**values: str) -> SimpleNamespace:
    return SimpleNamespace(musegran=SimpleNamespace(**values))


def _issues(report: dict) -> list[dict]:
    return report["backends"][0]["issues"]


def _codes(report: dict) -> list[str]:
    return [issue["code"] for issue in _issues(report)]


def test_audio_mode_uses_configured_source_and_metadata_fallbacks(tmp_path: Path) -> None:
    (tmp_path / "audio.bin").write_bytes(b"light preflight does not decode audio")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sound\naudio.bin\n", encoding="utf-8")
    config = _config(
        data_mode="audio", audio_column="sound", caption_column="text", key_column="music_key",
        bpm_column="tempo", beat_path_column="beats", structure_column="sections",
    )

    report = validate_canonical_dataset(manifest, target_backend="musegran", config=config)

    assert report["compatible"]
    assert not _issues(report)


def test_audio_mode_requires_nonempty_existing_source_per_row(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption\n,blank target\nmissing.wav,missing target\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="musegran")

    assert _codes(report) == ["missing_value", "missing_file"]


def test_mode_selected_source_header_is_required(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path\nanything.wav\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="musegran", check_files=False,
        config=_config(data_mode="latent", latent_column="codes"),
    )

    assert _codes(report) == ["missing_column", "missing_value", "latent_channels_unchecked"]


def test_latent_mode_safely_checks_rank_finiteness_and_reports_channel_limit(tmp_path: Path) -> None:
    np.save(tmp_path / "good.npy", np.ones((3, 4), dtype=np.float32), allow_pickle=False)
    np.save(tmp_path / "rank.npy", np.ones((4,), dtype=np.float32), allow_pickle=False)
    np.save(tmp_path / "nan.npy", np.array([[np.nan, 1.0]], dtype=np.float32), allow_pickle=False)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("codes\ngood.npy\nrank.npy\nnan.npy\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="musegran", config=_config(data_mode="latent", latent_column="codes"),
    )

    assert _codes(report) == ["invalid_latent_shape", "non_finite_latent", "latent_channels_unchecked"]
    assert report["compatible"] is False
    assert _issues(report)[-1]["severity"] == "info"


def test_latent_mode_rejects_non_npy_and_pickle_arrays(tmp_path: Path) -> None:
    np.save(tmp_path / "object.npy", np.array([[object()]], dtype=object), allow_pickle=True)
    (tmp_path / "latent.bin").write_bytes(b"not npy")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("latent_path\nlatent.bin\nobject.npy\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="musegran", config=_config(data_mode="latent"),
    )

    assert _codes(report) == ["invalid_latent_format", "invalid_latent", "latent_channels_unchecked"]


def test_latent_mode_rejects_zip_archive_disguised_as_npy(tmp_path: Path) -> None:
    archive = tmp_path / "archive.npy"
    with archive.open("wb") as handle:
        np.savez(handle, latent=np.ones((2, 4), dtype=np.float32))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("latent_path\narchive.npy\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="musegran", config=_config(data_mode="latent"),
    )

    assert _codes(report) == ["invalid_latent", "latent_channels_unchecked"]


def test_optional_beat_structure_and_bpm_match_native_contract(tmp_path: Path) -> None:
    (tmp_path / "audio.bin").write_bytes(b"audio")
    np.save(tmp_path / "beats.npy", np.array([[0.0, 1.0], [0.5, 0.0]]), allow_pickle=False)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,bpm,beat_path,structure\n"
        "audio.bin,120,beats.npy,\"[{\"\"label\"\": \"\"intro\"\"}]\"\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="musegran")

    assert report["compatible"]


def test_optional_metadata_errors_are_clean(tmp_path: Path) -> None:
    (tmp_path / "audio.bin").write_bytes(b"audio")
    np.save(tmp_path / "bad-beats.npy", np.ones((3,), dtype=np.float32), allow_pickle=False)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,bpm,beat_path,structure\n"
        "audio.bin,fast,bad-beats.npy,not-json\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="musegran")

    assert _codes(report) == ["invalid_bpm", "invalid_beats", "invalid_structure"]


def test_beat_path_must_be_npy_even_without_file_checks(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,beat_path\nmissing.wav,beats.json\n", encoding="utf-8")

    report = validate_canonical_dataset(
        manifest, target_backend="musegran", check_files=False,
    )

    assert _codes(report) == ["invalid_beat_format"]
