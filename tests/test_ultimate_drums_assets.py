import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty import ultimate_drums_assets as assets
from arrietty.checkpoints import download_required_checkpoints, missing_checkpoints


def _config(root: Path):
    return SimpleNamespace(
        trainer=SimpleNamespace(model_variant=assets.MODEL_VARIANT),
        ultimate_drums=SimpleNamespace(
            source_dir=root,
            checkpoint_path=root / "assets" / assets.CHECKPOINT_FILENAME,
        ),
    )


def _fake_release(monkeypatch, payload: bytes, license_bytes: bytes):
    monkeypatch.setattr(assets, "CHECKPOINT_BYTES", len(payload))
    monkeypatch.setattr(assets, "CHECKPOINT_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(assets, "SOURCE_LICENSE_BYTES", len(license_bytes))
    monkeypatch.setattr(assets, "SOURCE_LICENSE_SHA256", hashlib.sha256(license_bytes).hexdigest())

    def run(argv, *, check):
        if argv[1] == "clone":
            source = Path(argv[-1])
            (source / ".git").mkdir(parents=True)
            (source / "LICENSE").write_bytes(license_bytes)
            (source / "TMIDIX.py").write_text("# pinned\n", encoding="utf-8")
            (source / "x_transformer_1_23_2.py").write_text("# pinned\n", encoding="utf-8")

    monkeypatch.setattr(assets.subprocess, "run", run)
    monkeypatch.setattr(assets.subprocess, "check_output", lambda argv, **k:
                        assets.SOURCE_REVISION + "\n" if "rev-parse" in argv else "")
    monkeypatch.setattr(assets.urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(payload))


def test_automatic_provision_publishes_verified_complete_layout(tmp_path, monkeypatch):
    payload, license_bytes = b"checkpoint", b"Apache License\n"
    _fake_release(monkeypatch, payload, license_bytes)
    root = tmp_path / "ultimate"
    config = _config(root)
    result = download_required_checkpoints(root, assets.MODEL_VARIANT, backend="ultimate_drums", config=config)
    assert result["root"] == str(root.resolve())
    assert missing_checkpoints(root, assets.MODEL_VARIANT, backend="ultimate_drums", config=config) == []
    manifest = json.loads((root / assets.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["checkpoint"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert manifest["license"]["model"] == "Apache-2.0"
    assert not list(tmp_path.glob(".ultimate.ultimate-drums-*.tmp"))


def test_corrupt_download_removes_only_owned_staging(tmp_path, monkeypatch):
    _fake_release(monkeypatch, b"expected", b"license")
    monkeypatch.setattr(assets.urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(b"wrong"))
    root = tmp_path / "ultimate"
    neighbor = tmp_path / "keep"
    neighbor.write_text("owned by caller", encoding="utf-8")
    with pytest.raises(ConfigError, match="differs"):
        assets.provision_ultimate_drums_assets(
            root, source_dir=root,
            checkpoint_path=root / "assets" / assets.CHECKPOINT_FILENAME,
        )
    assert not root.exists() and neighbor.read_text(encoding="utf-8") == "owned by caller"
    assert not list(tmp_path.glob(".ultimate.ultimate-drums-*.tmp"))


def test_custom_exact_local_provision_root_is_verified_without_download(tmp_path, monkeypatch):
    payload, license_bytes = b"checkpoint", b"license"
    _fake_release(monkeypatch, payload, license_bytes)
    source_root = tmp_path / "external"
    source = source_root / "source"
    (source / ".git").mkdir(parents=True)
    (source / "LICENSE").write_bytes(license_bytes)
    (source / "TMIDIX.py").write_text("# pinned\n", encoding="utf-8")
    (source / "x_transformer_1_23_2.py").write_text("# pinned\n", encoding="utf-8")
    checkpoint = source_root / "assets" / assets.CHECKPOINT_FILENAME
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(payload)
    (source_root / assets.MANIFEST_NAME).write_text(
        json.dumps(assets._manifest_payload(source_root)) + "\n", encoding="utf-8",
    )
    config = SimpleNamespace(ultimate_drums=SimpleNamespace(
        source_dir=source_root, checkpoint_path=checkpoint,
    ))
    assert missing_checkpoints(tmp_path / "unused", assets.MODEL_VARIANT,
                               backend="ultimate_drums", config=config) == []


def test_missing_custom_paths_are_not_redirected(tmp_path):
    root = tmp_path / "canonical"
    with pytest.raises(ConfigError, match="canonical"):
        assets.provision_ultimate_drums_assets(
            root, source_dir=tmp_path / "custom-source",
            checkpoint_path=tmp_path / "custom-model.pth",
        )


def test_source_subdirectory_alias_is_rejected_before_network(tmp_path, monkeypatch):
    root = tmp_path / "canonical"
    monkeypatch.setattr(assets.subprocess, "run",
                        lambda *args, **kwargs: pytest.fail("source clone started"))
    with pytest.raises(ConfigError, match="canonical"):
        assets.provision_ultimate_drums_assets(
            root, source_dir=root / "source",
            checkpoint_path=root / "assets" / assets.CHECKPOINT_FILENAME,
        )
    assert not root.exists()


def test_concurrent_foreign_empty_destination_is_preserved(tmp_path, monkeypatch):
    payload, license_bytes = b"checkpoint", b"license"
    _fake_release(monkeypatch, payload, license_bytes)
    root = tmp_path / "ultimate"
    original_publish = assets._rename_directory_noreplace
    identity = {}

    def race(staging: Path, destination: Path) -> None:
        destination.mkdir()
        identity["inode"] = destination.stat().st_ino
        original_publish(staging, destination)

    monkeypatch.setattr(assets, "_rename_directory_noreplace", race)
    with pytest.raises(FileExistsError):
        assets.provision_ultimate_drums_assets(
            root, source_dir=root,
            checkpoint_path=root / "assets" / assets.CHECKPOINT_FILENAME,
        )
    assert root.is_dir() and root.stat().st_ino == identity["inode"]
    assert list(root.iterdir()) == []
    assert not list(tmp_path.glob(".ultimate.ultimate-drums-*.tmp"))
