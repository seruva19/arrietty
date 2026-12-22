from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from arrietty import versband_assets as assets
from arrietty.checkpoints import download_required_checkpoints, missing_checkpoints


def _complete_flan(path: Path) -> None:
    path.mkdir(parents=True)
    for name, content in (
        ("config.json", "{}"), ("model.safetensors", "weights"),
        ("tokenizer_config.json", "{}"), ("spiece.model", "tokens"),
    ):
        (path / name).write_text(content, encoding="utf-8")


def _complete_vocoder(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "config.yaml").write_text("audio_num_mel_bins: 80\n", encoding="utf-8")
    (path / "model_ckpt_steps_100.ckpt").write_text("weights", encoding="utf-8")


def test_missing_requires_complete_managed_runtime_assets(tmp_path: Path) -> None:
    assert missing_checkpoints(tmp_path, "accompband", backend="versband") == [
        "flan-t5-large (complete model and tokenizer)",
        "hifigan/config.yaml and model_ckpt_steps_*.ckpt",
    ]
    _complete_flan(tmp_path / "flan-t5-large")
    _complete_vocoder(tmp_path / "hifigan")
    assert missing_checkpoints(tmp_path, "accompband", backend="versband") == []


def test_download_uses_pinned_flan_and_official_drive_folder(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []

    def snapshot(**kwargs):
        calls.append(("hf", kwargs))
        _complete_flan(Path(kwargs["local_dir"]))

    def folder(**kwargs):
        calls.append(("drive", kwargs))
        nested = Path(kwargs["output"]) / "official-hifigan"
        _complete_vocoder(nested)
        return [str(nested / "config.yaml")]

    monkeypatch.setattr(assets, "snapshot_download", snapshot)
    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download_folder=folder))
    result = download_required_checkpoints(tmp_path, "accompband", backend="versband")

    assert result == {"flan_t5": str(tmp_path / "flan-t5-large"), "hifigan": str(tmp_path / "hifigan")}
    assert calls[0][1]["repo_id"] == assets.VERSBAND_FLAN_REPO
    assert calls[0][1]["revision"] == assets.VERSBAND_FLAN_REVISION
    assert calls[1][1]["id"] == assets.VERSBAND_VOCODER_DRIVE_ID
    assert missing_checkpoints(tmp_path, "accompband", backend="versband") == []


def test_download_rejects_incomplete_official_folder(tmp_path: Path, monkeypatch) -> None:
    _complete_flan(tmp_path / "flan-t5-large")
    monkeypatch.setitem(
        sys.modules, "gdown", SimpleNamespace(download_folder=lambda **_kwargs: ["something"]),
    )
    with pytest.raises(RuntimeError, match="official HiFi-GAN folder is incomplete"):
        assets.download_versband_checkpoints(tmp_path)


def test_download_rejects_executable_files_in_official_folder(tmp_path: Path, monkeypatch) -> None:
    _complete_flan(tmp_path / "flan-t5-large")

    def folder(**kwargs):
        nested = Path(kwargs["output"]) / "official-hifigan"
        _complete_vocoder(nested)
        (nested / "install.py").write_text("raise SystemExit", encoding="utf-8")
        return [str(nested / "config.yaml")]

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download_folder=folder))
    with pytest.raises(RuntimeError, match="contains non-asset files"):
        assets.download_versband_checkpoints(tmp_path)
    assert not (tmp_path / "hifigan" / "install.py").exists()


def test_resolver_uses_managed_defaults_and_preserves_explicit_paths(tmp_path: Path) -> None:
    config = SimpleNamespace(
        trainer=SimpleNamespace(checkpoints_dir=tmp_path),
        versband=SimpleNamespace(text_encoder=assets.VERSBAND_FLAN_REPO, vocoder_path=None),
    )
    assets.resolve_versband_asset_paths(config)
    assert config.versband.text_encoder == str(tmp_path / "flan-t5-large")
    assert config.versband.vocoder_path == tmp_path / "hifigan"

    config.versband.text_encoder = "D:/manual/flan"
    config.versband.vocoder_path = Path("D:/manual/hifigan")
    assets.resolve_versband_asset_paths(config)
    assert config.versband.text_encoder == "D:/manual/flan"
    assert config.versband.vocoder_path == Path("D:/manual/hifigan")
