from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest


def config_for(tmp_path, rows, *, reference="vocal.wav"):
    from arrietty.training.versband_data import _inference_feature_paths

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["voice", "pitch", "rhythm"])
        writer.writeheader()
        writer.writerows(rows)
    reference_path = tmp_path / reference
    reference_path.touch()
    return SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest),
        versband=SimpleNamespace(
            reference_audio_path=reference_path, vocal_audio_column="voice",
            midi_column="pitch", beats_column="rhythm", duration_seconds=1,
        ),
        eval=SimpleNamespace(style_prompt="custom caption"),
    ), _inference_feature_paths


def test_inference_consumes_selected_manifest_arrays_in_actual_batch(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from arrietty.training import versband_data as data

    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    # Short arrays exercise exactly the same alignment/fill contract as TRAIN.
    np.save(feature_dir / "notes.npy", np.array([60, 67], dtype=np.int64))
    np.save(feature_dir / "beats.npy", np.array([1, 2, 0, 1, 2], dtype=np.int64))
    config, _ = config_for(tmp_path, [
        {"voice": "other.wav", "pitch": "missing-unrelated.npy", "rhythm": ""},
        {"voice": "./vocal.wav", "pitch": "features/notes.npy", "rhythm": "features/beats.npy"},
    ])
    monkeypatch.setattr(data, "_load_audio", lambda *_: torch.zeros(320 * 4))
    monkeypatch.setattr(data, "_mel", lambda *_: torch.ones(80, 4))
    batch = data.build_versband_inference_batch(config)
    acoustic = batch["caption"]["acoustic"]
    assert acoustic["midi"].tolist() == [[[60, 67, 128, 128]]]
    assert acoustic["beats"].tolist() == [[[1, 2, 0, 1]]]
    assert acoustic["acoustic"].shape == (1, 20, 4)
    assert batch["caption"]["caption"] == ["custom caption"]


def test_inference_blank_feature_falls_back_per_kind(tmp_path, monkeypatch):
    import torch
    from arrietty.training import versband_data as data

    (tmp_path / "notes.npy").touch()
    config, _ = config_for(tmp_path, [{"voice": "vocal.wav", "pitch": "notes.npy", "rhythm": "  "}])
    observed = []
    def features(path, audio, *, kind, frames):
        observed.append((kind, path, frames))
        return torch.full((frames,), 60 if path else 1)
    monkeypatch.setattr(data, "_load_audio", lambda *_: torch.zeros(100))
    monkeypatch.setattr(data, "_mel", lambda *_: torch.ones(80, 3))
    monkeypatch.setattr(data, "_array_or_features", features)
    data.build_versband_inference_batch(config)
    assert observed == [("midi", tmp_path / "notes.npy", 3), ("beats", None, 3)]


def test_inference_reference_only_builds_batch_without_manifest(tmp_path, monkeypatch):
    import torch
    from arrietty.training import versband_data as data

    config, _ = config_for(tmp_path, [])
    config.dataset.manifest_csv = None
    monkeypatch.setattr(data, "_load_audio", lambda *_: torch.zeros(320 * 4))
    monkeypatch.setattr(data, "_mel", lambda *_: torch.ones(80, 4))

    def features(path, _audio, *, kind, frames):
        assert path is None
        return torch.full((frames,), 128 if kind == "midi" else 0)

    monkeypatch.setattr(data, "_array_or_features", features)
    batch = data.build_versband_inference_batch(config)

    acoustic = batch["caption"]["acoustic"]
    assert acoustic["midi"].tolist() == [[[128, 128, 128, 128]]]
    assert acoustic["beats"].tolist() == [[[0, 0, 0, 0]]]
    assert acoustic["acoustic"].shape == (1, 20, 4)


@pytest.mark.parametrize("manifest_mode", ["unrelated", "missing", "none"])
def test_inference_reference_without_manifest_match_keeps_audio_fallback(tmp_path, manifest_mode):
    config, select = config_for(tmp_path, [{"voice": "other.wav", "pitch": "not-used.npy", "rhythm": ""}])
    if manifest_mode == "missing":
        config.dataset.manifest_csv = tmp_path / "default-placeholder.csv"
    elif manifest_mode == "none":
        config.dataset.manifest_csv = None
    assert select(config, config.versband.reference_audio_path) == {"midi": None, "beats": None}


@pytest.mark.parametrize("kind,column", [("midi", "pitch"), ("beats", "rhythm")])
def test_inference_missing_selected_array_is_not_silent_fallback(tmp_path, kind, column):
    from arrietty.config import ConfigError

    row = {"voice": "vocal.wav", "pitch": "", "rhythm": "", column: "missing.npy"}
    config, select = config_for(tmp_path, [row])
    with pytest.raises(ConfigError, match=f"inference {kind} feature array"):
        select(config, config.versband.reference_audio_path)


@pytest.mark.parametrize("second", ["other.npy", ""])
def test_inference_conflicting_reference_rows_reject_arbitrary_choice(tmp_path, second):
    from arrietty.config import ConfigError

    config, select = config_for(tmp_path, [
        {"voice": "vocal.wav", "pitch": "first.npy", "rhythm": ""},
        {"voice": "./vocal.wav", "pitch": second, "rhythm": ""},
    ])
    with pytest.raises(ConfigError, match="conflicting midi arrays"):
        select(config, config.versband.reference_audio_path)


def test_inference_duplicate_equivalent_reference_rows_are_unambiguous(tmp_path):
    array = tmp_path / "notes.npy"
    array.touch()
    config, select = config_for(tmp_path, [
        {"voice": "vocal.wav", "pitch": "notes.npy", "rhythm": ""},
        {"voice": str(tmp_path / "vocal.wav"), "pitch": "./notes.npy", "rhythm": ""},
    ])
    assert select(config, config.versband.reference_audio_path) == {"midi": array, "beats": None}
