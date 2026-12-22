from __future__ import annotations

import hashlib
from io import BytesIO

import pytest

from arrietty import musegran_assets as assets


def test_official_variant_asset_selection() -> None:
    assert assets.SOURCE_COMMIT == "30004b8562f52c73e0a909133793cc232dbe3e9a"
    assert assets.required_files("musegran-qo") == ("musegran_qo.ckpt", "vae_sr.ckpt")
    assert assets.required_files("musegran-co", structplanner=True) == (
        "musegran_co.ckpt", "vae_sr.ckpt", "adapter_model.safetensors",
    )
    with pytest.raises(ValueError, match="Unknown"):
        assets.required_files("musegran")
    with pytest.raises(ValueError, match="only supported"):
        assets.required_files("musegran-qo", structplanner=True)


def test_verified_files_fail_closed_on_mutation(tmp_path, monkeypatch) -> None:
    payloads = {"musegran_qo.ckpt": b"qo", "vae_sr.ckpt": b"vae"}
    monkeypatch.setattr(assets, "FILE_PINS", {
        name: (len(data), hashlib.md5(data).hexdigest())  # noqa: S324 - fixture mirrors Zenodo MD5
        for name, data in payloads.items()
    })
    monkeypatch.setattr(assets, "SOURCE_SHA256", {
        name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()
    })
    for name, data in payloads.items():
        (tmp_path / name).write_bytes(data)
    assert set(assets.verify_musegran_assets(tmp_path, "musegran-qo")) == set(payloads)
    (tmp_path / "vae_sr.ckpt").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="vae_sr.ckpt"):
        assets.verify_musegran_assets(tmp_path, "musegran-qo")


def test_conversion_rejects_mutation_before_deserialization(tmp_path, monkeypatch) -> None:
    import torch

    payloads = {"musegran_qo.ckpt": b"qo", "vae_sr.ckpt": b"vae"}
    monkeypatch.setattr(assets, "FILE_PINS", {
        name: (len(data), hashlib.md5(data).hexdigest())  # noqa: S324 - Zenodo identity fixture
        for name, data in payloads.items()
    })
    monkeypatch.setattr(assets, "SOURCE_SHA256", {
        name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()
    })
    for name, data in payloads.items():
        (tmp_path / name).write_bytes(data)
    called = []

    def restricted_load(path, **kwargs):
        called.append((path.name, kwargs))
        return {"state_dict": {"layer.weight": torch.ones(2, 3)}}

    monkeypatch.setattr(torch, "load", restricted_load)
    (tmp_path / "vae_sr.ckpt").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="vae_sr.ckpt"):
        assets.convert_musegran_assets(tmp_path, "musegran-qo", tmp_path / "converted")
    assert called == []

    (tmp_path / "vae_sr.ckpt").write_bytes(b"vae")
    result = assets.convert_musegran_assets(tmp_path, "musegran-qo", tmp_path / "converted")
    assert result["model"].is_file()
    assert set(assets.verify_musegran_converted(tmp_path / "converted", "musegran-qo")) == {"model", "vae"}
    assert all(kwargs["weights_only"] is True for _, kwargs in called)
    result["model"].write_bytes(b"mutated")
    with pytest.raises(RuntimeError, match="integrity"):
        assets.verify_musegran_converted(tmp_path / "converted", "musegran-qo")


def test_download_selects_only_variant_and_vae(tmp_path, monkeypatch) -> None:
    payloads = {"musegran_qo.ckpt": b"qo", "vae_sr.ckpt": b"vae"}
    monkeypatch.setattr(assets, "FILE_PINS", {
        name: (len(data), hashlib.md5(data).hexdigest())  # noqa: S324 - fixture mirrors Zenodo MD5
        for name, data in payloads.items()
    })
    monkeypatch.setattr(assets, "SOURCE_SHA256", {
        name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()
    })
    requested = []

    class Response(BytesIO):
        status = 200

    def fake_urlopen(request, **_kwargs):
        name = request.full_url.split("/")[-2]
        requested.append(name)
        return Response(payloads[name])

    monkeypatch.setattr(assets, "urlopen", fake_urlopen)
    result = assets.download_musegran_assets(tmp_path, "musegran-qo")
    assert set(result) == set(payloads)
    assert requested == ["musegran_qo.ckpt", "vae_sr.ckpt"]
    assets.download_musegran_assets(tmp_path, "musegran-qo")
    assert len(requested) == 2
