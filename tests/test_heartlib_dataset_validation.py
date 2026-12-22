from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(source: str):
    return SimpleNamespace(
        heartlib=SimpleNamespace(
            token_source=source, token_column="heartcodec_tokens",
            tags_column="tags", lyrics_column="lyrics",
        )
    )


def _heartlib_issues(result: dict) -> list[dict]:
    assert result["target_backend"] == "heartlib"
    assert len(result["backends"]) == 1
    backend = result["backends"][0]
    assert backend["backend"] == "heartlib"
    assert backend["compatible"] == result["compatible"]
    assert backend["error_count"] == sum(
        issue["severity"] == "error" for issue in backend["issues"]
    )
    return backend["issues"]


def test_official_encoder_manifest_requires_existing_audio(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,audio_path,tags,lyrics\na,missing.wav,folk,hello\n", encoding="utf-8")
    result = validate_canonical_dataset(
        manifest, target_backend="heartlib", check_files=True,
        config=_config("official_encoder"),
    )
    assert not result["compatible"]
    issues = _heartlib_issues(result)
    assert any(issue["code"] == "missing_file" and issue["field"] == "audio_path" for issue in issues)
    assert not any(issue["code"] == "approximate_encoder" for issue in issues)


def test_exact_manifest_requires_configured_token_file(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,heartcodec_tokens,tags,lyrics\na,missing.npy,folk,hello\n", encoding="utf-8")
    result = validate_canonical_dataset(
        manifest, target_backend="heartlib", check_files=True,
        config=_config("exact"),
    )
    assert not result["compatible"]
    assert any(issue["field"] == "heartcodec_tokens" for issue in _heartlib_issues(result))


def test_bridge_manifest_warns_that_encoder_is_experimental(tmp_path: Path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,audio_path,tags,lyrics\na,audio.wav,folk,hello\n", encoding="utf-8")
    result = validate_canonical_dataset(
        manifest, target_backend="heartlib", check_files=True,
        config=_config("bridge_experimental"),
    )
    assert result["compatible"]
    assert any(issue["code"] == "approximate_encoder" for issue in _heartlib_issues(result))

    config = _config("bridge_experimental")
    config.trainer = SimpleNamespace(checkpoints_dir=tmp_path)
    preflight = validate_canonical_dataset(
        manifest, target_backend="heartlib", check_files=True, config=config,
    )
    assert not preflight["compatible"]
    assert any(issue["code"] == "missing_bridge_checkpoint" for issue in _heartlib_issues(preflight))


def test_official_rows_use_audio_even_when_exact_tokens_are_present(tmp_path: Path):
    from arrietty.training.heartlib import _read_rows

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,heartcodec_tokens,tags,lyrics\na,audio.wav,exact.npy,folk,hello\n", encoding="utf-8",
    )
    config = _config("official_encoder")
    config.dataset = SimpleNamespace(manifest_csv=manifest)
    row, = _read_rows(config)
    assert row.audio_path == tmp_path / "audio.wav"
    assert row.token_value is None
    config.heartlib.token_source = "exact"
    row, = _read_rows(config)
    assert row.token_value == "exact.npy"
