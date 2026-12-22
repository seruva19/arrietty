from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty import deepafx_assets as assets
from arrietty.config_base import ConfigError


def _config(root: Path):
    return SimpleNamespace(source_path=root / "source", checkpoint_path=root / assets.CHECKPOINT_NAME,
                           asset_manifest=root / assets.MANIFEST_NAME)


def _archive(path: Path, checkpoint: bytes, license_bytes: bytes) -> bytes:
    with tarfile.open(path, "w:gz") as bundle:
        for name, payload in ((assets.CHECKPOINT_MEMBER, checkpoint),
                              (assets.LICENSE_MEMBER, license_bytes)):
            info = tarfile.TarInfo(name); info.size = len(payload)
            bundle.addfile(info, io.BytesIO(payload))
    return path.read_bytes()


def _fake_release(tmp_path, monkeypatch, checkpoint=b"checkpoint", license_bytes=b"Adobe license\n"):
    archive = _archive(tmp_path / "release.tar.gz", checkpoint, license_bytes)
    monkeypatch.setattr(assets, "ARCHIVE_BYTES", len(archive))
    monkeypatch.setattr(assets, "ARCHIVE_SHA256", hashlib.sha256(archive).hexdigest())
    monkeypatch.setattr(assets, "CHECKPOINT_BYTES", len(checkpoint))
    monkeypatch.setattr(assets, "CHECKPOINT_SHA256", hashlib.sha256(checkpoint).hexdigest())

    def run(argv, *, check, **_kwargs):
        if argv[1] == "clone":
            source = Path(argv[-1]); (source / ".git").mkdir(parents=True)
            (source / "deepafx_st").mkdir(); (source / "deepafx_st/system.py").write_text("# pinned\n")
            (source / "LICENSE").write_bytes(license_bytes)
    def checked(argv, **_kwargs):
        run(argv, check=True)
        return SimpleNamespace(stdout=assets.SOURCE_COMMIT + "\n" if "rev-parse" in argv else "")
    monkeypatch.setattr(assets.subprocess, "run", checked)

    class Response(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *_args): self.close()
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_args, **_kwargs: Response(archive))
    return archive


def test_automatic_provision_publishes_complete_verified_layout(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch)
    root = tmp_path / "deepafx"; config = _config(root)
    result = assets.provision_deepafx_assets(root, source_path=config.source_path,
                                             checkpoint_path=config.checkpoint_path,
                                             asset_manifest=config.asset_manifest)
    assert result["root"] == str(root.resolve())
    assert assets.missing_deepafx_assets(root, source_path=config.source_path,
                                         checkpoint_path=config.checkpoint_path,
                                         asset_manifest=config.asset_manifest) == []
    assert json.loads(config.asset_manifest.read_text()) == assets._manifest_payload()
    assert not list(tmp_path.glob(".deepafx.deepafx-st-*.tmp"))


def test_corrupt_download_removes_only_owned_staging(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"bad"))
    root = tmp_path / "deepafx"; keep = tmp_path / "keep"; keep.write_text("caller")
    config = _config(root)
    with pytest.raises(ConfigError, match="size"):
        assets.provision_deepafx_assets(root, source_path=config.source_path,
                                        checkpoint_path=config.checkpoint_path,
                                        asset_manifest=config.asset_manifest)
    assert not root.exists() and keep.read_text() == "caller"
    assert not list(tmp_path.glob(".deepafx.deepafx-st-*.tmp"))


def test_existing_invalid_and_noncanonical_roots_fail_before_network(tmp_path, monkeypatch):
    root = tmp_path / "deepafx"; root.mkdir(); (root / "foreign").write_text("keep")
    config = _config(root)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("network"))
    with pytest.raises(ConfigError, match="Refusing to replace"):
        assets.provision_deepafx_assets(root, source_path=config.source_path,
                                        checkpoint_path=config.checkpoint_path,
                                        asset_manifest=config.asset_manifest)
    assert (root / "foreign").read_text() == "keep"
    absent = tmp_path / "absent"
    with pytest.raises(ConfigError, match="canonical"):
        assets.provision_deepafx_assets(absent, source_path=tmp_path / "elsewhere",
                                        checkpoint_path=absent / assets.CHECKPOINT_NAME,
                                        asset_manifest=absent / assets.MANIFEST_NAME)
    assert not absent.exists()


def test_license_mismatch_prevents_publication(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch, license_bytes=b"source license\n")
    original = assets._extract_release
    def mismatch(archive, root):
        original(archive, root); (root / "LICENSE").write_bytes(b"different\n")
    monkeypatch.setattr(assets, "_extract_release", mismatch)
    root = tmp_path / "deepafx"; config = _config(root)
    with pytest.raises(ConfigError, match="license texts differ"):
        assets.provision_deepafx_assets(root, source_path=config.source_path,
                                        checkpoint_path=config.checkpoint_path,
                                        asset_manifest=config.asset_manifest)
    assert not root.exists()


def test_concurrent_foreign_destination_is_not_replaced(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch)
    root = tmp_path / "deepafx"; config = _config(root)
    original = assets._rename_directory_noreplace
    def race(staging, destination):
        destination.mkdir(); (destination / "foreign").write_text("keep")
        original(staging, destination)
    monkeypatch.setattr(assets, "_rename_directory_noreplace", race)
    with pytest.raises(FileExistsError):
        assets.provision_deepafx_assets(root, source_path=config.source_path,
                                        checkpoint_path=config.checkpoint_path,
                                        asset_manifest=config.asset_manifest)
    assert (root / "foreign").read_text() == "keep"
    assert not list(tmp_path.glob(".deepafx.deepafx-st-*.tmp"))


def test_local_provision_race_preserves_foreign_destination(tmp_path, monkeypatch):
    archive_bytes = _fake_release(tmp_path, monkeypatch)
    archive = tmp_path / "caller-release.tar.gz"; archive.write_bytes(archive_bytes)
    root = tmp_path / "deepafx-local"
    original = assets._rename_directory_noreplace
    def race(staging, destination):
        destination.mkdir(); (destination / "foreign").write_text("keep")
        original(staging, destination)
    monkeypatch.setattr(assets, "_rename_directory_noreplace", race)
    with pytest.raises(FileExistsError):
        assets.provision_deepafx_from_local(root, archive)
    assert (root / "foreign").read_text() == "keep"
    assert not list(tmp_path.glob(".deepafx-local.deepafx-st-local-*.tmp"))


def test_manifest_and_required_source_symlinks_are_rejected(tmp_path, monkeypatch):
    _fake_release(tmp_path, monkeypatch)
    root = tmp_path / "deepafx"; config = _config(root)
    assets.provision_deepafx_assets(root, source_path=config.source_path,
                                    checkpoint_path=config.checkpoint_path,
                                    asset_manifest=config.asset_manifest)
    manifest_bytes = config.asset_manifest.read_bytes()
    config.asset_manifest.unlink(); target = tmp_path / "manifest.json"; target.write_bytes(manifest_bytes)
    config.asset_manifest.symlink_to(target)
    with pytest.raises(ConfigError, match="regular file"):
        assets.verify_deepafx_assets(root, source_path=config.source_path,
                                     checkpoint_path=config.checkpoint_path,
                                     asset_manifest=config.asset_manifest)
    config.asset_manifest.unlink(); config.asset_manifest.write_bytes(manifest_bytes)
    system = config.source_path / "deepafx_st/system.py"; system.unlink(); system.symlink_to(target)
    with pytest.raises(ConfigError, match="missing or unsafe"):
        assets.verify_deepafx_assets(root, source_path=config.source_path,
                                     checkpoint_path=config.checkpoint_path,
                                     asset_manifest=config.asset_manifest)
