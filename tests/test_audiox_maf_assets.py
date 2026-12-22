from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from arrietty import audiox_maf_assets as assets


def _pin(monkeypatch: pytest.MonkeyPatch, filename: str, path: Path) -> None:
    monkeypatch.setitem(assets.SOURCE_ASSETS, filename, {
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })


def _checkpoint(path: Path, values: dict) -> None:
    torch.save({"state_dict": values}, path)


def _config(path: Path) -> None:
    # Architecture validation itself has a separate focused contract suite.
    path.write_text("{}", encoding="utf-8")


def _sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    model = tmp_path / "model.ckpt"
    sync = tmp_path / "synchformer_state_dict.pth"
    _checkpoint(model, {"model.weight": torch.arange(4)})
    _checkpoint(sync, {"sync.weight": torch.ones(2, 2)})
    _pin(monkeypatch, "model.ckpt", model)
    _pin(monkeypatch, "synchformer_state_dict.pth", sync)
    return model, sync


def test_wrong_size_and_hash_stop_before_pickle_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.ckpt"
    source.write_bytes(b"untrusted")
    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("must not deserialize")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setitem(assets.SOURCE_ASSETS, "model.ckpt", {"size": 1, "sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="bytes"):
        assets.convert_audiox_maf_checkpoints(source, source, tmp_path / "out")
    monkeypatch.setitem(assets.SOURCE_ASSETS, "model.ckpt", {
        "size": len(b"untrusted"), "sha256": "0" * 64,
    })
    with pytest.raises(RuntimeError, match="sha256"):
        assets.convert_audiox_maf_checkpoints(source, source, tmp_path / "out")
    assert not called


def test_conversion_is_restricted_and_rejects_non_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, sync = _sources(tmp_path, monkeypatch)
    calls = []

    def restricted(path, **kwargs):
        calls.append((Path(path), kwargs))
        if Path(path) == model:
            return {"state_dict": {"weight": torch.ones(1)}}
        return {"state_dict": {"weight": torch.ones(1), "epoch": 2}}

    monkeypatch.setattr(torch, "load", restricted)
    with pytest.raises(ValueError, match="epoch.*not a tensor"):
        assets.convert_audiox_maf_checkpoints(model, sync, tmp_path / "out")
    assert calls == [
        (model, {"map_location": "cpu", "weights_only": True}),
        (sync, {"map_location": "cpu", "weights_only": True}),
    ]
    assert not (tmp_path / "out" / assets.CONVERSION_MANIFEST).exists()
    assert not (tmp_path / "out" / "model.safetensors").exists()


def test_converts_both_and_manifest_tamper_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, sync = _sources(tmp_path, monkeypatch)
    output = assets.convert_audiox_maf_checkpoints(model, sync, tmp_path / "out")
    assert output["model"].is_file() and output["synchformer"].is_file()

    config = tmp_path / "out" / "config.json"
    _config(config)
    _pin(monkeypatch, "config.json", config)
    monkeypatch.setattr(assets, "validate_maf_config", lambda payload: None)
    verified = assets.verify_audiox_maf_assets(tmp_path / "out")
    assert set(verified) == {"config", "model", "synchformer", "manifest"}

    data = json.loads(output["manifest"].read_text(encoding="utf-8"))
    data["revision"] = "tampered"
    output["manifest"].write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pinned release"):
        assets.verify_audiox_maf_assets(tmp_path / "out")


def test_config_hash_is_checked_before_architecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.json"
    config.write_bytes(b"{}")
    monkeypatch.setitem(assets.SOURCE_ASSETS, "config.json", {
        "size": 2, "sha256": "0" * 64,
    })
    called = False

    def validator(payload):
        nonlocal called
        called = True

    monkeypatch.setattr(assets, "validate_maf_config", validator)
    with pytest.raises(RuntimeError, match="sha256"):
        assets.verify_audiox_maf_source(config, "config.json")
    assert not called


def test_download_verifies_all_before_atomic_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads = {
        "config.json": b"{}",
        "model.ckpt": b"model",
        "synchformer_state_dict.pth": b"bad-sync",
    }
    for name, payload in payloads.items():
        expected = payload if name != "synchformer_state_dict.pth" else b"good-sync"
        monkeypatch.setitem(assets.SOURCE_ASSETS, name, {
            "size": len(expected), "sha256": hashlib.sha256(expected).hexdigest(),
        })
    monkeypatch.setattr(assets, "validate_maf_config", lambda payload: None)

    def download(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(payloads[kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    root = tmp_path / "published"
    with pytest.raises(RuntimeError):
        assets.download_audiox_maf_assets(root)
    assert not any(root.iterdir())


def test_download_uses_immutable_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payloads = {name: name.encode() for name in assets.SOURCE_ASSETS}
    payloads["config.json"] = b"{}"
    for name, payload in payloads.items():
        monkeypatch.setitem(assets.SOURCE_ASSETS, name, {
            "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        })
    monkeypatch.setattr(assets, "validate_maf_config", lambda payload: None)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(payloads[kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    result = assets.download_audiox_maf_assets(tmp_path / "assets")
    assert set(result) == set(assets.SOURCE_ASSETS)
    assert all(call["repo_id"] == assets.AUDIOX_MAF_REPO for call in calls)
    assert all(call["revision"] == assets.AUDIOX_MAF_REVISION for call in calls)
