from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.data.manifest_paths import materialize_manifest_paths
from arrietty.training.lada_band_data import read_rows


def _config(manifest: Path, audio_dir: Path | None = None, **columns: str) -> SimpleNamespace:
    defaults = {
        "vocal_column": "vocal_path",
        "accompaniment_column": "accompaniment_path",
        "vocal_tokens_column": "vocal_tokens_path",
        "accompaniment_tokens_column": "accompaniment_tokens_path",
        "text_embedding_column": "text_embedding_path",
        "reference_embedding_column": "reference_embedding_path",
        "duration_seconds": 30.0,
    }
    defaults.update(columns)
    return SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend="lada_band"),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=audio_dir),
        lada_band=SimpleNamespace(**defaults),
    )


def test_relative_lada_cache_paths_survive_generic_manifest_relocation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    cache = source / "cache"
    condition = source / "condition"
    cache.mkdir(parents=True)
    condition.mkdir()
    mix = source / "mix.wav"
    vocal_tokens = cache / "vocal.npy"
    accompaniment_tokens = cache / "accompaniment.npy"
    text_embedding = condition / "text.npy"
    for path in (mix, vocal_tokens, accompaniment_tokens, text_embedding):
        path.write_bytes(b"fixture")
    manifest = source / "pairs.csv"
    manifest.write_text(
        "audio_path,vocal_tokens_path,accompaniment_tokens_path,text_embedding_path,reference_embedding_path\n"
        "mix.wav,cache/vocal.npy,cache/accompaniment.npy,condition/text.npy,\n",
        encoding="utf-8",
    )
    config = _config(manifest)

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    rows = read_rows(config)
    assert rows[0]["vocal_tokens_path"] == vocal_tokens.resolve()
    assert rows[0]["accompaniment_tokens_path"] == accompaniment_tokens.resolve()
    assert rows[0]["text_embedding_path"] == text_embedding.resolve()
    assert rows[0]["reference_embedding_path"] is None


def test_custom_lada_columns_keep_audio_override_separate_from_cached_features(tmp_path: Path) -> None:
    source = tmp_path / "source"
    media = tmp_path / "media"
    source.mkdir()
    media.mkdir()
    vocal = media / "vocal.wav"
    accompaniment = media / "accompaniment.wav"
    vocal_tokens = source / "vocal.npy"
    accompaniment_tokens = source / "accompaniment.npy"
    text_embedding = source / "text.npy"
    for path in (vocal, accompaniment, vocal_tokens, accompaniment_tokens, text_embedding):
        path.write_bytes(b"fixture")
    manifest = source / "pairs.csv"
    manifest.write_text(
        "lead,backing,voc_cache,acc_cache,text_condition,reference_condition\n"
        "old/vocal.wav,old/accompaniment.wav,vocal.npy,accompaniment.npy,text.npy,\n",
        encoding="utf-8",
    )
    config = _config(
        manifest,
        media,
        vocal_column="lead",
        accompaniment_column="backing",
        vocal_tokens_column="voc_cache",
        accompaniment_tokens_column="acc_cache",
        text_embedding_column="text_condition",
        reference_embedding_column="reference_condition",
    )

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    with config.dataset.manifest_csv.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row == {
        "lead": str(vocal.resolve()),
        "backing": str(accompaniment.resolve()),
        "voc_cache": str(vocal_tokens.resolve()),
        "acc_cache": str(accompaniment_tokens.resolve()),
        "text_condition": str(text_embedding.resolve()),
        "reference_condition": "",
    }


@pytest.mark.parametrize("vocal_tokens", ["", "missing.npy"])
def test_required_lada_token_fails_before_manifest_write(tmp_path: Path, vocal_tokens: str) -> None:
    accompaniment_tokens = tmp_path / "accompaniment.npy"
    accompaniment_tokens.write_bytes(b"fixture")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path\n"
        f"{vocal_tokens},accompaniment.npy\n",
        encoding="utf-8",
    )
    config = _config(manifest)
    output = tmp_path / "run" / "dataset.resolved.csv"

    with pytest.raises(ConfigError, match="vocal_tokens_path"):
        materialize_manifest_paths(config, output.parent)

    assert config.dataset.manifest_csv == manifest
    assert not output.exists()


def test_raw_pair_with_blank_token_headers_survives_relocation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    vocal = source / "vocal.wav"
    accompaniment = source / "accompaniment.wav"
    vocal.write_bytes(b"vocal")
    accompaniment.write_bytes(b"accompaniment")
    manifest = source / "pairs.csv"
    original = (
        "vocal_path,accompaniment_path,vocal_tokens_path,accompaniment_tokens_path,audio_path\n"
        "vocal.wav,accompaniment.wav,,,\n"
    )
    manifest.write_text(original, encoding="utf-8")
    config = _config(manifest)

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_paths"] == 2
    assert report["resolved_audio_paths"] == 1
    assert config.dataset.manifest_csv == tmp_path / "run" / "dataset.resolved.csv"
    rows = read_rows(config)
    assert rows[0]["vocal_path"] == vocal.resolve()
    assert rows[0]["accompaniment_path"] == accompaniment.resolve()
    assert rows[0]["vocal_tokens_path"] is None
    assert rows[0]["accompaniment_tokens_path"] is None
    assert manifest.read_text(encoding="utf-8") == original


def test_mixed_custom_pairs_allow_missing_token_row_provenance(tmp_path: Path) -> None:
    source = tmp_path / "source"
    media = tmp_path / "media"
    source.mkdir()
    media.mkdir()
    for path in (media / "vocal.wav", media / "accompaniment.wav", source / "vocal.npy",
                 source / "accompaniment.npy", source / "text.npy", source / "reference.npy"):
        path.write_bytes(b"fixture")
    manifest = source / "pairs.csv"
    original = (
        "lead,backing,voc_cache,acc_cache,text_condition,reference_condition,audio_path\n"
        "old/vocal.wav,old/accompaniment.wav,,,,,\n"
        "old/missing-vocal.wav,old/missing-accompaniment.wav,vocal.npy,accompaniment.npy,"
        "text.npy,reference.npy,retired/mix.wav\n"
    )
    manifest.write_text(original, encoding="utf-8")
    config = _config(
        manifest, media,
        vocal_column="lead", accompaniment_column="backing",
        vocal_tokens_column="voc_cache", accompaniment_tokens_column="acc_cache",
        text_embedding_column="text_condition", reference_embedding_column="reference_condition",
    )

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_paths"] == 6
    assert report["resolved_audio_paths"] == 1
    rows = read_rows(config)
    assert rows[0]["vocal_path"] == (media / "vocal.wav").resolve()
    assert rows[0]["accompaniment_path"] == (media / "accompaniment.wav").resolve()
    assert rows[0]["vocal_tokens_path"] is None
    assert rows[1]["vocal_tokens_path"] == (source / "vocal.npy").resolve()
    assert rows[1]["accompaniment_tokens_path"] == (source / "accompaniment.npy").resolve()
    assert rows[1]["vocal_path"] == (media / "old" / "missing-vocal.wav").resolve()
    assert rows[1]["accompaniment_path"] == (media / "old" / "missing-accompaniment.wav").resolve()
    assert rows[1]["text_embedding_path"] == (source / "text.npy").resolve()
    assert rows[1]["reference_embedding_path"] == (source / "reference.npy").resolve()
    with config.dataset.manifest_csv.open(encoding="utf-8", newline="") as handle:
        materialized = list(csv.DictReader(handle))
    assert materialized[1]["audio_path"] == str((source / "retired" / "mix.wav").resolve())
    assert manifest.read_text(encoding="utf-8") == original


def test_foreign_missing_audio_provenance_does_not_block_token_pair(tmp_path: Path) -> None:
    (tmp_path / "vocal.npy").write_bytes(b"fixture")
    (tmp_path / "accompaniment.npy").write_bytes(b"fixture")
    foreign_drive = "Z:" if tmp_path.drive.upper() != "Z:" else "Y:"
    foreign = foreign_drive + r"\retired\vocal.wav"
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "vocal_path,accompaniment_path,vocal_tokens_path,accompaniment_tokens_path\n"
        f"{foreign},missing.wav,vocal.npy,accompaniment.npy\n",
        encoding="utf-8",
    )
    config = _config(manifest)

    report = materialize_manifest_paths(config, tmp_path / "run")

    assert report is not None
    assert report["resolved_paths"] == 2
    assert report["resolved_audio_paths"] == 0
    expected = Path(foreign) if Path(foreign).is_absolute() else (manifest.parent / foreign).resolve()
    assert read_rows(config)[0]["vocal_path"] == expected


@pytest.mark.parametrize(("vocal_tokens", "accompaniment_tokens", "missing"), [
    ("vocal.npy", "", "accompaniment_tokens_path"),
    ("", "accompaniment.npy", "vocal_tokens_path"),
])
def test_partial_token_pair_is_rejected_even_with_raw_stems(
    tmp_path: Path, vocal_tokens: str, accompaniment_tokens: str, missing: str,
) -> None:
    for name in ("vocal.wav", "accompaniment.wav", "vocal.npy", "accompaniment.npy"):
        (tmp_path / name).write_bytes(b"fixture")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "vocal_path,accompaniment_path,vocal_tokens_path,accompaniment_tokens_path\n"
        f"vocal.wav,accompaniment.wav,{vocal_tokens},{accompaniment_tokens}\n",
        encoding="utf-8",
    )
    config = _config(manifest)
    output = tmp_path / "run" / "dataset.resolved.csv"

    with pytest.raises(ConfigError, match=rf"row 2.*both token columns or neither.*{missing}.*partial token pair"):
        materialize_manifest_paths(config, output.parent)

    assert config.dataset.manifest_csv == manifest
    assert not output.exists()


@pytest.mark.parametrize("vocal", ["", "missing.wav"])
def test_raw_pair_requires_both_real_stems(tmp_path: Path, vocal: str) -> None:
    (tmp_path / "accompaniment.wav").write_bytes(b"fixture")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        f"vocal_path,accompaniment_path\n{vocal},accompaniment.wav\n", encoding="utf-8",
    )
    config = _config(manifest)
    output = tmp_path / "run" / "dataset.resolved.csv"

    with pytest.raises(ConfigError) as error:
        materialize_manifest_paths(config, output.parent)

    assert "row 2" in str(error.value)
    assert "vocal_path" in str(error.value)
    assert "raw audio" in str(error.value)
    assert config.dataset.manifest_csv == manifest
    assert not output.exists()


def test_absent_pair_headers_report_the_missing_raw_stems(tmp_path: Path) -> None:
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("id\none\n", encoding="utf-8")
    config = _config(manifest)

    with pytest.raises(ConfigError, match=r"row 2.*both raw audio stems.*vocal_path.*accompaniment_path"):
        materialize_manifest_paths(config, tmp_path / "run")

    assert config.dataset.manifest_csv == manifest


def test_foreign_selected_token_reports_row_and_pair(tmp_path: Path) -> None:
    (tmp_path / "accompaniment.npy").write_bytes(b"fixture")
    foreign_drive = "Z:" if tmp_path.drive.upper() != "Z:" else "Y:"
    foreign = foreign_drive + r"\retired\vocal.npy"
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path\n"
        f"{foreign},accompaniment.npy\n", encoding="utf-8",
    )
    config = _config(manifest)

    with pytest.raises(ConfigError, match=r"row 2, column vocal_tokens_path.*token pair requires both files"):
        materialize_manifest_paths(config, tmp_path / "run")

    assert config.dataset.manifest_csv == manifest


def test_input_manifest_is_not_overwritten_by_resolved_output(tmp_path: Path) -> None:
    (tmp_path / "vocal.npy").write_bytes(b"fixture")
    (tmp_path / "accompaniment.npy").write_bytes(b"fixture")
    manifest = tmp_path / "dataset.resolved.csv"
    original = "vocal_tokens_path,accompaniment_tokens_path\nvocal.npy,accompaniment.npy\n"
    manifest.write_text(original, encoding="utf-8")
    config = _config(manifest)

    with pytest.raises(ConfigError, match="must not overwrite the input manifest"):
        materialize_manifest_paths(config, tmp_path)

    assert config.dataset.manifest_csv == manifest
    assert manifest.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(("column", "override"), [
    ("text_embedding_path", {}),
    ("reference_embedding_path", {}),
    ("vocal_path", {"text_embedding_column": "vocal_path"}),
])
def test_nonempty_conditioning_is_required_even_for_token_rows(
    tmp_path: Path, column: str, override: dict[str, str],
) -> None:
    (tmp_path / "vocal.npy").write_bytes(b"fixture")
    (tmp_path / "accompaniment.npy").write_bytes(b"fixture")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        f"vocal_tokens_path,accompaniment_tokens_path,{column}\n"
        "vocal.npy,accompaniment.npy,missing.npy\n",
        encoding="utf-8",
    )
    config = _config(manifest, **override)

    with pytest.raises(ConfigError, match=rf"row 2, column {column}"):
        materialize_manifest_paths(config, tmp_path / "run")

    assert config.dataset.manifest_csv == manifest


@pytest.mark.parametrize("audio", ["", "missing.wav"])
def test_other_backends_still_require_audio_path(tmp_path: Path, audio: str) -> None:
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(f"audio_path,id\n{audio},one\n", encoding="utf-8")
    config = SimpleNamespace(
        run_mode="train", trainer=SimpleNamespace(backend="shao"),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=None),
    )

    with pytest.raises(ConfigError, match=r"row 2.*audio_path"):
        materialize_manifest_paths(config, tmp_path / "run")

    assert config.dataset.manifest_csv == manifest
