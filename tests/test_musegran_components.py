from __future__ import annotations

import hashlib

import pytest

from arrietty import musegran_components as components


def test_variant_component_selection() -> None:
    assert components.required_components("musegran-qo") == ("t5-base",)
    assert components.required_components("musegran-co") == ("t5-base", "qwen-embedding", "glap")
    with pytest.raises(ValueError, match="Unknown"):
        components.required_components("musegran")


def test_hash_verification_precedes_use(tmp_path, monkeypatch) -> None:
    payloads = {"config.json": b"{}", "model.safetensors": b"safe"}
    monkeypatch.setitem(components.COMPONENTS, "t5-base", {
        "repo": "example/t5", "revision": "fixed", "files": {
            name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()
        },
    })
    directory = tmp_path / "t5-base"
    directory.mkdir()
    for name, data in payloads.items():
        (directory / name).write_bytes(data)
    assert components.verify_musegran_components(tmp_path, "musegran-qo") == {"t5-base": directory}
    (directory / "model.safetensors").write_bytes(b"evil")
    with pytest.raises(RuntimeError, match="model.safetensors"):
        components.verify_musegran_components(tmp_path, "musegran-qo")


def test_download_is_revision_pinned(tmp_path, monkeypatch) -> None:
    payloads = {"config.json": b"{}", "model.safetensors": b"safe"}
    monkeypatch.setitem(components.COMPONENTS, "t5-base", {
        "repo": "example/t5", "revision": "fixed", "files": {
            name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()
        },
    })
    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        directory = kwargs["local_dir"]
        directory.mkdir(parents=True)
        for name, data in payloads.items():
            (directory / name).write_bytes(data)

    monkeypatch.setattr(components, "snapshot_download", fake_snapshot)
    components.download_musegran_components(tmp_path, "musegran-qo")
    assert calls[0]["revision"] == "fixed"
    assert calls[0]["token"] is False
    assert set(calls[0]["allow_patterns"]) == set(payloads)
