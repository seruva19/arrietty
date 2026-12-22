from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(manifest: Path, audio_dir: Path | None = None, **columns: str) -> SimpleNamespace:
    defaults = {
        "vocal_column": "vocal_path",
        "accompaniment_column": "accompaniment_path",
        "vocal_tokens_column": "vocal_tokens_path",
        "accompaniment_tokens_column": "accompaniment_tokens_path",
    }
    defaults.update(columns)
    return SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=audio_dir),
        lada_band=SimpleNamespace(**defaults),
    )


def _issues(report: dict) -> list[dict]:
    return report["backends"][0]["issues"]


def test_raw_pair_only_manifest_is_accepted_without_canonical_audio_columns(tmp_path: Path) -> None:
    (tmp_path / "vocal.wav").write_bytes(b"vocal")
    (tmp_path / "accompaniment.wav").write_bytes(b"accompaniment")
    manifest = tmp_path / "raw.csv"
    manifest.write_text("vocal_path,accompaniment_path\nvocal.wav,accompaniment.wav\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=_config(manifest))

    assert report["compatible"]
    assert _issues(report) == []


def test_custom_token_pair_takes_precedence_over_missing_audio_provenance(tmp_path: Path) -> None:
    (tmp_path / "lead.npy").write_bytes(b"tokens")
    (tmp_path / "backing.npy").write_bytes(b"tokens")
    manifest = tmp_path / "tokens.csv"
    manifest.write_text(
        "lead_ids,backing_ids,voice,accompaniment_path,audio_path\n"
        "lead.npy,backing.npy,retired/voice.wav,retired/accompaniment.wav,retired/mix.wav\n",
        encoding="utf-8",
    )
    config = _config(
        manifest, vocal_column="voice", accompaniment_column="accompaniment_path",
        vocal_tokens_column="lead_ids", accompaniment_tokens_column="backing_ids",
    )

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=config)

    assert report["compatible"]
    assert _issues(report) == []


def test_partial_token_pair_is_rejected_even_when_raw_pair_is_complete(tmp_path: Path) -> None:
    (tmp_path / "vocal.wav").write_bytes(b"vocal")
    (tmp_path / "accompaniment.wav").write_bytes(b"accompaniment")
    (tmp_path / "vocal.npy").write_bytes(b"tokens")
    manifest = tmp_path / "partial-token.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path,vocal_path,accompaniment_path\n"
        "vocal.npy,,vocal.wav,accompaniment.wav\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=_config(manifest))

    assert not report["compatible"]
    assert [(issue["code"], issue.get("field")) for issue in _issues(report)] == [
        ("missing_value", "accompaniment_tokens_path"),
    ]


def test_partial_raw_pair_is_rejected_when_tokens_are_absent(tmp_path: Path) -> None:
    (tmp_path / "accompaniment.wav").write_bytes(b"accompaniment")
    manifest = tmp_path / "partial-raw.csv"
    manifest.write_text("vocal_path,accompaniment_path\n,accompaniment.wav\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=_config(manifest))

    assert not report["compatible"]
    assert [(issue["code"], issue.get("field")) for issue in _issues(report)] == [
        ("missing_value", "vocal_path"),
    ]


def test_missing_selected_pair_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / "accompaniment.npy").write_bytes(b"tokens")
    manifest = tmp_path / "missing-token.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path\nmissing.npy,accompaniment.npy\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=_config(manifest))

    assert not report["compatible"]
    assert [(issue["code"], issue.get("field")) for issue in _issues(report)] == [
        ("missing_file", "vocal_tokens_path"),
    ]


def test_raw_pair_uses_audio_dir_override_with_basename_fallback(tmp_path: Path) -> None:
    source = tmp_path / "source"
    audio_dir = tmp_path / "audio"
    source.mkdir()
    audio_dir.mkdir()
    (audio_dir / "vocal.wav").write_bytes(b"vocal")
    (audio_dir / "accompaniment.wav").write_bytes(b"accompaniment")
    manifest = source / "raw.csv"
    manifest.write_text(
        "lead,backing\nold/vocal.wav,old/accompaniment.wav\n", encoding="utf-8",
    )
    config = _config(manifest, audio_dir, vocal_column="lead", accompaniment_column="backing")

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=config)

    assert report["compatible"]
    assert _issues(report) == []


def test_empty_lada_manifest_is_not_compatible(tmp_path: Path) -> None:
    manifest = tmp_path / "empty.csv"
    manifest.write_text("vocal_path,accompaniment_path\n", encoding="utf-8")

    report = validate_canonical_dataset(manifest, target_backend="lada_band", config=_config(manifest))

    assert not report["compatible"]
    assert report["global_issues"][0]["code"] == "empty_dataset"
