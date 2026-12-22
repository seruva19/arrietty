from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from arrietty.checkpoints import missing_checkpoints
from arrietty.config import ConfigError, RunConfig
from arrietty.graph_templates import _template_graph
from arrietty.training.openmusic_data import extract_openmusic_features
from arrietty.training.openmusic_runtime import prepare_openmusic_source


def _config(tmp_path: Path) -> RunConfig:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption\nclip.wav,piano\n", encoding="utf-8")
    return RunConfig.from_dict({
        "project_name": "openmusic-test", "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10.24},
        "trainer": {
            "backend": "openmusic", "model_variant": "qa_mdt", "vendor_repo": str(tmp_path / "vendor"),
            "checkpoints_dir": str(tmp_path / "checkpoints"),
        },
    })


def test_openmusic_config_rejects_long_clips(tmp_path: Path) -> None:
    payload = _config(tmp_path).to_dict()
    payload["dataset"]["max_duration"] = 11
    with pytest.raises(ConfigError, match="10.24"):
        RunConfig.from_dict(payload)


def test_openmusic_template_exposes_quality_sampling_and_native_runtime(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "openmusic")
    types = {node["type"] for node in graph["nodes"]}
    assert {"openmusic_quality", "openmusic_sampling", "trainer_openmusic"} <= types
    from arrietty.model_backends.openmusic import RUNTIME_CONTRACT
    assert RUNTIME_CONTRACT["train"][0] == "native"
    assert RUNTIME_CONTRACT["generate"][0] == "native"


def test_openmusic_feature_extraction_matches_upstream_shapes(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    samples = (np.sin(np.arange(16000) * 2 * np.pi * 220 / 16000) * 16000).astype("<i2")
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(samples.tobytes())
    features = extract_openmusic_features(audio, duration=0.1)
    assert tuple(features["waveform"].shape) == (1, 1600)
    assert tuple(features["fbank"].shape) == (10, 64)
    assert tuple(features["stft"].shape) == (10, 513)


def test_openmusic_preflight_requires_complete_official_assets(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(ConfigError, match="source is missing"):
        prepare_openmusic_source(config)
    assert "hifi-gan/hifigan_16k_64bins.{json,ckpt}" in missing_checkpoints(
        tmp_path / "checkpoints", "qa_mdt", backend="openmusic",
    )


def test_auxiliary_archive_extraction_rejects_traversing_members(tmp_path: Path) -> None:
    import io
    import tarfile

    from arrietty.openmusic_assets import extract_archive_safely

    archive = tmp_path / "bundle.tar"
    payload = b"pwned"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("../evil.txt")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))

    destination = tmp_path / "checkpoints"
    with pytest.raises(RuntimeError, match="unsafe entry"):
        extract_archive_safely(archive, destination)
    assert not (tmp_path / "evil.txt").exists()

    safe = tmp_path / "safe.tar"
    with tarfile.open(safe, "w") as tar:
        info = tarfile.TarInfo("checkpoints/hifigan_16k_64bins.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    extract_archive_safely(safe, destination)
    assert (destination / "checkpoints" / "hifigan_16k_64bins.json").read_bytes() == payload


def test_auxiliary_archive_extraction_rejects_symlink_members(tmp_path: Path) -> None:
    import tarfile

    from arrietty.openmusic_assets import extract_archive_safely

    archive = tmp_path / "link.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("escape")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(RuntimeError, match="unsafe entry"):
        extract_archive_safely(archive, tmp_path / "checkpoints")


def _write(path: Path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_openmusic_transformer_markers_do_not_hide_missing_weights(tmp_path: Path) -> None:
    from arrietty.openmusic_assets import missing_openmusic_checkpoints

    _write(tmp_path / "flan-t5-large" / "config.json", "{}")
    _write(tmp_path / "roberta-base" / "config.json", "{}")
    missing = missing_openmusic_checkpoints(tmp_path)
    assert "flan-t5-large (complete model and tokenizer)" in missing
    assert "roberta-base (complete model and tokenizer)" in missing


def test_openmusic_huggingface_downloads_are_revision_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arrietty.openmusic_assets as assets

    calls = []
    _write(tmp_path / "hifi-gan" / "hifigan_16k_64bins.json", "{}")
    _write(tmp_path / "hifi-gan" / "hifigan_16k_64bins.ckpt")

    def hub_download(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        _write(target)
        return str(target)

    def snapshot(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"])
        if kwargs["repo_id"] == assets.OPENMUSIC_FLAN_REPO:
            for name in ("config.json", "tokenizer_config.json", "spiece.model", "model.safetensors"):
                _write(target / name, "{}" if name.endswith(".json") else "x")
        else:
            for name in ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors"):
                _write(target / name, "{}" if name.endswith(".json") else "x")

    monkeypatch.setattr(assets, "hf_hub_download", hub_download)
    monkeypatch.setattr(assets, "snapshot_download", snapshot)
    monkeypatch.setattr(assets, "_valid_clap", lambda path: path.is_file())
    assets.download_openmusic_checkpoints(tmp_path)
    revisions = {(call["repo_id"], call["revision"]) for call in calls}
    assert (assets.OPENMUSIC_REPO, assets.OPENMUSIC_REVISION) in revisions
    assert (assets.OPENMUSIC_FLAN_REPO, assets.OPENMUSIC_FLAN_REVISION) in revisions
    assert (assets.OPENMUSIC_ROBERTA_REPO, assets.OPENMUSIC_ROBERTA_REVISION) in revisions
    assert (assets.OPENMUSIC_CLAP_REPO, assets.OPENMUSIC_CLAP_REVISION) in revisions
