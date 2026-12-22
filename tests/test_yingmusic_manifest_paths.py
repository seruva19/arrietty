from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.data.manifest_paths import materialize_manifest_paths
from arrietty.training.yingmusic_singer_data import read_items as read_plus_items
from arrietty.training.yingmusic_singer_v1_data import read_items as read_v1_items


def _config(backend: str, manifest: Path, audio_column: str, audio_dir: Path | None) -> SimpleNamespace:
    sections = {
        "yingmusic_singer": SimpleNamespace(
            audio_column=audio_column, lyrics_column="lyrics", line_starts_column="line_starts",
        ),
        "yingmusic_singer_v1": SimpleNamespace(audio_column=audio_column, lyrics_column="lyrics"),
    }
    return SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend=backend),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=audio_dir),
        **sections,
    )


def _read_items(backend: str, config: SimpleNamespace) -> list[dict[str, object]]:
    return read_plus_items(config) if backend == "yingmusic_singer" else read_v1_items(config)


@pytest.mark.parametrize("backend", ["yingmusic_singer", "yingmusic_singer_v1"])
@pytest.mark.parametrize("audio_column", ["audio_path", "sung_file"])
@pytest.mark.parametrize("override", [False, True])
def test_yingmusic_audio_survives_runtime_manifest_relocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    audio_column: str,
    override: bool,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    media = tmp_path / "media" if override else source
    media.mkdir(exist_ok=True)
    audio = media / "voice.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    manifest = source / "train.csv"
    original = (
        f"id,{audio_column},lyrics,line_starts\n"
        "one,clips/voice.wav,hello world,0\n"
        if override else
        f"id,{audio_column},lyrics,line_starts\n"
        "one,voice.wav,hello world,0\n"
    )
    manifest.write_text(original, encoding="utf-8")
    config = _config(backend, manifest, audio_column, media if override else None)
    run_dir = tmp_path / "run"
    unrelated = tmp_path / "cwd"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)

    report = materialize_manifest_paths(config, run_dir)

    assert report is not None
    assert report["resolved_path_columns"] == [audio_column]
    assert report["resolved_paths"] == 1
    assert report["resolved_audio_paths"] == 1
    assert config.dataset.manifest_csv == run_dir / "dataset.resolved.csv"
    with config.dataset.manifest_csv.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row[audio_column] == str(audio.resolve())
    assert _read_items(backend, config)[0]["path"] == audio.resolve()
    assert manifest.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("backend", ["yingmusic_singer", "yingmusic_singer_v1"])
@pytest.mark.parametrize("bad_audio", ["missing.wav", ""])
def test_yingmusic_missing_audio_fails_before_manifest_relocation(
    tmp_path: Path, backend: str, bad_audio: str,
) -> None:
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "sung_file,lyrics,line_starts\n"
        f"{bad_audio},hello world,0\n",
        encoding="utf-8",
    )
    config = _config(backend, manifest, "sung_file", None)
    run_dir = tmp_path / "run"

    with pytest.raises(ConfigError, match=r"row 2.*sung_file|sung_file.*row 2"):
        materialize_manifest_paths(config, run_dir)

    assert config.dataset.manifest_csv == manifest
    assert not (run_dir / "dataset.resolved.csv").exists()
