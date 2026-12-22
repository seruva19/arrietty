from __future__ import annotations

from pathlib import Path
import hashlib
import httpx
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from arrietty import stable_audio_open_assets as assets


@pytest.mark.parametrize("status", [401, 403])
def test_official_http_access_denial_uses_pinned_anonymous_mirror(monkeypatch, tmp_path: Path, status: int) -> None:
    payload = b"verified mirror bytes"
    monkeypatch.setattr(assets, "ASSETS", {
        "model.safetensors": (len(payload), hashlib.sha256(payload).hexdigest()),
    })
    cached = tmp_path / "mirror" / "model.safetensors"
    cached.parent.mkdir()
    cached.write_bytes(payload)
    calls: list[dict[str, object]] = []

    def download(**kwargs):
        calls.append(kwargs)
        if kwargs["repo_id"] == assets.OFFICIAL_REPO:
            response = httpx.Response(status, request=httpx.Request("GET", "https://example.test/model"))
            raise HfHubHTTPError("access denied", response=response)
        return str(cached)

    monkeypatch.setattr(assets, "hf_hub_download", download)

    assert assets._download("model.safetensors", tmp_path).read_bytes() == payload
    assert calls == [
        {"repo_id": assets.OFFICIAL_REPO, "filename": "model.safetensors",
         "revision": assets.OFFICIAL_REVISION},
        {"repo_id": assets.MIRROR_REPO, "filename": "model.safetensors",
         "revision": assets.MIRROR_REVISION, "token": False},
    ]


def test_official_gated_repo_error_uses_mirror(monkeypatch, tmp_path: Path) -> None:
    calls: list[str] = []
    payload = b"cfg"
    monkeypatch.setattr(assets, "ASSETS", {
        "model_config.json": (len(payload), hashlib.sha256(payload).hexdigest()),
    })
    cached = tmp_path / "cached-config"
    cached.write_bytes(payload)

    def download(*, repo_id: str, **_kwargs):
        calls.append(repo_id)
        if repo_id == assets.OFFICIAL_REPO:
            response = httpx.Response(403, request=httpx.Request("GET", "https://example.test/model"))
            raise GatedRepoError("gated", response=response)
        return str(cached)

    monkeypatch.setattr(assets, "hf_hub_download", download)

    assets._download("model_config.json", tmp_path)
    assert calls == [assets.OFFICIAL_REPO, assets.MIRROR_REPO]


def test_mirror_failure_reports_both_origins_without_exception_text(monkeypatch, tmp_path: Path) -> None:
    def download(*, repo_id: str, **_kwargs):
        status = 401 if repo_id == assets.OFFICIAL_REPO else 503
        response = httpx.Response(status, request=httpx.Request("GET", "https://example.test/model"))
        raise HfHubHTTPError("secret-token-value", response=response)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    with pytest.raises(RuntimeError) as caught:
        assets._download("model_config.json", tmp_path)
    message = str(caught.value)
    assert assets.OFFICIAL_REPO in message and assets.MIRROR_REPO in message
    assert "HTTP 401" in message and "HTTP 503" in message
    assert "secret-token-value" not in message


def test_transient_official_failure_does_not_fall_back_to_mirror(monkeypatch, tmp_path: Path) -> None:
    calls: list[str] = []

    def download(*, repo_id: str, **_kwargs):
        calls.append(repo_id)
        raise OSError("temporary network failure")

    monkeypatch.setattr(assets, "hf_hub_download", download)
    with pytest.raises(RuntimeError, match="Could not download verified"):
        assets._download("model.safetensors", tmp_path)
    assert calls == [assets.OFFICIAL_REPO]


def test_official_http_503_does_not_fall_back_to_mirror(monkeypatch, tmp_path: Path) -> None:
    calls: list[str] = []

    def download(*, repo_id: str, **_kwargs):
        calls.append(repo_id)
        response = httpx.Response(503, request=httpx.Request("GET", "https://example.test/model"))
        raise HfHubHTTPError("temporary failure", response=response)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        assets._download("model.safetensors", tmp_path)
    assert calls == [assets.OFFICIAL_REPO]


@pytest.mark.parametrize("filename", ["model_config.json", "model.safetensors"])
@pytest.mark.parametrize("corruption", ["same-size", "wrong-size"])
def test_corrupt_mirror_asset_does_not_replace_target(
    monkeypatch, tmp_path: Path, filename: str, corruption: str,
) -> None:
    expected = b"good"
    received = b"bad!" if corruption == "same-size" else b"shorter"
    monkeypatch.setattr(assets, "ASSETS", {
        filename: (len(expected), hashlib.sha256(expected).hexdigest()),
    })
    cached = tmp_path / "mirror-cache"
    cached.write_bytes(received)
    model = tmp_path / "model"
    model.mkdir()
    target = model / filename
    target.write_bytes(b"existing-target")

    def download(*, repo_id: str, **_kwargs):
        if repo_id == assets.OFFICIAL_REPO:
            response = httpx.Response(403, request=httpx.Request("GET", "https://example.test/model"))
            raise HfHubHTTPError("denied", response=response)
        return str(cached)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    mismatch = "SHA-256 mismatch" if corruption == "same-size" else "size mismatch"
    with pytest.raises(RuntimeError, match=mismatch):
        assets._download(filename, model)
    assert target.read_bytes() == b"existing-target"
    assert not list(model.glob("*.partial"))


def test_verified_download_is_revision_pinned_and_atomic(monkeypatch, tmp_path: Path) -> None:
    payload = b"verified release bytes"
    monkeypatch.setattr(assets, "ASSETS", {
        "model_config.json": (len(payload), hashlib.sha256(payload).hexdigest()),
    })
    cached = tmp_path / "cache" / "model_config.json"
    cached.parent.mkdir()
    cached.write_bytes(payload)
    calls: list[dict[str, object]] = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(cached)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    model = tmp_path / "install"
    model.mkdir()
    target = assets._download("model_config.json", model)
    assert target.read_bytes() == payload
    assert not list(model.glob("*.partial"))
    assert calls[0]["revision"] == assets.OFFICIAL_REVISION


def test_official_integrity_failure_does_not_call_mirror(monkeypatch, tmp_path: Path) -> None:
    good = b"good"
    monkeypatch.setattr(assets, "ASSETS", {
        "model_config.json": (len(good), hashlib.sha256(good).hexdigest()),
    })
    cached = tmp_path / "bad-cache"
    cached.write_bytes(b"bad!")
    calls: list[str] = []

    def download(*, repo_id: str, **_kwargs):
        calls.append(repo_id)
        return str(cached)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        assets._download("model_config.json", tmp_path)
    assert calls == [assets.OFFICIAL_REPO]


def test_atomic_partial_is_removed_when_copy_fails(monkeypatch, tmp_path: Path) -> None:
    payload = b"good"
    monkeypatch.setattr(assets, "ASSETS", {
        "model_config.json": (len(payload), hashlib.sha256(payload).hexdigest()),
    })
    cached = tmp_path / "cache"
    cached.write_bytes(payload)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: str(cached))

    def fail_copy(_source, destination):
        Path(destination).write_bytes(b"part")
        raise OSError("copy failed")

    monkeypatch.setattr(assets.shutil, "copyfile", fail_copy)
    model = tmp_path / "model"
    model.mkdir()
    with pytest.raises(OSError, match="copy failed"):
        assets._download("model_config.json", model)
    assert not list(model.glob("*.partial"))


def test_verified_installed_assets_are_reused(monkeypatch, tmp_path: Path) -> None:
    config = b"cfg"
    weights = b"weights"
    monkeypatch.setattr(assets, "ASSETS", {
        "model_config.json": (len(config), hashlib.sha256(config).hexdigest()),
        "model.safetensors": (len(weights), hashlib.sha256(weights).hexdigest()),
    })
    model = tmp_path / "stable-audio-open-1.0"
    model.mkdir()
    (model / "model_config.json").write_bytes(config)
    (model / "model.safetensors").write_bytes(weights)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: pytest.fail("download called"))
    assert assets.download_stable_audio_open_checkpoints(tmp_path) == {}


def test_invalid_existing_asset_is_missing_and_fails_verification(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(assets, "ASSETS", {
        "model_config.json": (4, hashlib.sha256(b"good").hexdigest()),
        "model.safetensors": (4, hashlib.sha256(b"safe").hexdigest()),
    })
    model = tmp_path / "stable-audio-open-1.0"
    model.mkdir()
    (model / "model_config.json").write_bytes(b"bad!")
    (model / "model.safetensors").write_bytes(b"safe")
    # Cheap inventory accepts the expected size; the pre-deserialization gate
    # below must still reject same-size tampering.
    assert assets.missing_stable_audio_open_checkpoints(tmp_path) == []
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        assets.verify_stable_audio_open_checkpoint(tmp_path)


def test_legacy_pickle_checkpoint_is_not_accepted(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(assets, "ASSETS", {
        "model.safetensors": (4, hashlib.sha256(b"safe").hexdigest()),
    })
    model = tmp_path / "stable-audio-open-1.0"
    model.mkdir()
    (model / "model.ckpt").write_bytes(b"old!")
    assert assets.missing_stable_audio_open_checkpoints(tmp_path) == ["model.safetensors"]
