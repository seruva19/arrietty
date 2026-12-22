from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.data.manifest_paths import materialize_manifest_paths
from arrietty.training.llambada_data import read_pairs


def _config(manifest: Path, vocal: str, accompaniment: str, audio_dir: Path | None):
    return SimpleNamespace(
        run_mode="train",
        trainer=SimpleNamespace(backend="llambada"),
        dataset=SimpleNamespace(manifest_csv=manifest, audio_dir=audio_dir),
        llambada=SimpleNamespace(
            vocal_column=vocal, accompaniment_column=accompaniment,
            caption_column="caption", clap_source="text",
        ),
    )


@pytest.mark.parametrize(
    ("vocal_column", "accompaniment_column"),
    [("vocal_path", "audio_path"), ("lead", "backing")],
)
@pytest.mark.parametrize("override", [False, True])
def test_relative_pair_survives_runtime_manifest_relocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    vocal_column: str, accompaniment_column: str, override: bool,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    media = tmp_path / "media" if override else source
    media.mkdir(exist_ok=True)
    vocal = media / "vocal.wav"
    accompaniment = media / "accompaniment.wav"
    vocal.write_bytes(b"RIFF")
    accompaniment.write_bytes(b"RIFF")
    manifest = source / "pairs.csv"
    original = f"id,{vocal_column},{accompaniment_column},caption\none,vocal.wav,accompaniment.wav,Music\n"
    manifest.write_text(original, encoding="utf-8")
    config = _config(manifest, vocal_column, accompaniment_column, media if override else None)
    run_dir = tmp_path / "run"
    unrelated = tmp_path / "cwd"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)

    report = materialize_manifest_paths(config, run_dir)

    assert report is not None
    assert set(report["resolved_path_columns"]) == {vocal_column, accompaniment_column}
    assert report["resolved_paths"] == 2
    assert report["resolved_audio_paths"] == 1
    assert config.dataset.manifest_csv == run_dir / "dataset.resolved.csv"
    with config.dataset.manifest_csv.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row[vocal_column] == str(vocal.resolve())
    assert row[accompaniment_column] == str(accompaniment.resolve())
    assert read_pairs(config) == [{
        "vocal": vocal.resolve(), "accompaniment": accompaniment.resolve(), "caption": "Music",
    }]
    assert manifest.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("missing_value", ["absent.wav", ""])
def test_missing_vocal_fails_before_manifest_relocation(tmp_path: Path, missing_value: str) -> None:
    (tmp_path / "accompaniment.wav").write_bytes(b"RIFF")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        f"vocal_path,audio_path,caption\n{missing_value},accompaniment.wav,Music\n", encoding="utf-8",
    )
    config = _config(manifest, "vocal_path", "audio_path", None)
    run_dir = tmp_path / "run"

    with pytest.raises(ConfigError, match="vocal_path"):
        materialize_manifest_paths(config, run_dir)

    assert config.dataset.manifest_csv == manifest
    assert not (run_dir / "dataset.resolved.csv").exists()
