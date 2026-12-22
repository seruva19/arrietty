from __future__ import annotations
import hashlib, io
from pathlib import Path
from types import SimpleNamespace
import pytest
from arrietty import tria_assets as assets
from arrietty.config_base import ConfigError


def paths(root, variant="tria-fsl"):
    source, model, dac, _ = assets.canonical_paths(root, variant)
    return {"model_variant": variant, "source_dir": source, "checkpoint_path": model, "dac_path": dac}


def fake_release(tmp_path, monkeypatch, variant="tria-fsl"):
    model_bytes, dac_bytes = b"model", b"dac"
    model = assets.MODELS[variant]
    monkeypatch.setitem(assets.MODELS, variant, assets.Asset(model.relative, len(model_bytes), hashlib.sha256(model_bytes).hexdigest()))
    monkeypatch.setattr(assets, "DAC", assets.Asset(assets.DAC.relative, len(dac_bytes), hashlib.sha256(dac_bytes).hexdigest()))
    notices = {name: name.encode() for name in assets.NOTICES}
    monkeypatch.setattr(assets, "NOTICES", {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in notices.items()})
    def run(argv, **_kwargs):
        if argv[1] == "clone":
            source = Path(argv[-1]); (source / ".git").mkdir(parents=True)
            for name, data in notices.items():
                (source / name).parent.mkdir(parents=True, exist_ok=True); (source / name).write_bytes(data)
            for name in assets.REQUIRED_SOURCE_FILES:
                path = source / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("source")
            for item in (assets.MODELS[variant], assets.DAC):
                pointer = source / item.relative; pointer.parent.mkdir(parents=True, exist_ok=True); pointer.write_bytes(assets._pointer(item))
        return SimpleNamespace(stdout=assets.SOURCE_COMMIT + "\n" if "rev-parse" in argv else "")
    monkeypatch.setattr(assets.subprocess, "run", run)
    class Response(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *_args): self.close()
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda url, **_kwargs: Response(model_bytes if "pretrained/tria/" in url else dac_bytes))
    return model_bytes, dac_bytes


@pytest.mark.parametrize("variant", tuple(assets.MODELS))
def test_automatic_publish_selected_model_and_shared_dac(tmp_path, monkeypatch, variant):
    fake_release(tmp_path, monkeypatch, variant)
    root = tmp_path / variant; kwargs = paths(root, variant)
    assert assets.provision_tria_assets(root, **kwargs)["root"] == str(root.resolve())
    assert assets.missing_tria_assets(root, **kwargs) == []


def test_corrupt_download_cleans_only_owned_staging(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"bad"))
    root = tmp_path / "tria-fsl"; keep = tmp_path / "keep"; keep.write_text("caller")
    with pytest.raises(ConfigError, match="download size mismatch: expected 5, found 3"):
        assets.provision_tria_assets(root, **paths(root))
    assert not root.exists() and keep.read_text() == "caller"
    assert not list(tmp_path.glob(".tria-fsl.tria-*.tmp"))


def test_noncanonical_and_existing_foreign_targets_fail_closed(tmp_path, monkeypatch):
    root = tmp_path / "tria-fsl"
    with pytest.raises(ConfigError, match="canonical"):
        assets.provision_tria_assets(root, **{**paths(root), "checkpoint_path": tmp_path / "other.pt"})
    root.mkdir(); (root / "foreign").write_text("keep")
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("network"))
    with pytest.raises(ConfigError, match="Refusing to replace"): assets.provision_tria_assets(root, **paths(root))
    assert (root / "foreign").read_text() == "keep"


def test_pointer_notice_and_manifest_tamper_fail(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch); root = tmp_path / "tria-fsl"; kwargs = paths(root)
    assets.provision_tria_assets(root, **kwargs)
    pointer = kwargs["source_dir"] / assets.MODELS["tria-fsl"].relative
    pointer.write_text("wrong"); assert assets.missing_tria_assets(root, **kwargs)
    pointer.write_bytes(assets._pointer(assets.MODELS["tria-fsl"])); (kwargs["source_dir"] / "README.md").write_text("changed")
    assert assets.missing_tria_assets(root, **kwargs)
    (kwargs["source_dir"] / "README.md").write_bytes(b"README.md")
    manifest = root / assets.MANIFEST_NAME; manifest.write_text("{}")
    assert assets.missing_tria_assets(root, **kwargs)


def test_concurrent_destination_survives_publish_race(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch); root = tmp_path / "tria-fsl"; original = assets._rename_directory_noreplace
    def race(staging, destination):
        destination.mkdir(); (destination / "foreign").write_text("keep"); original(staging, destination)
    monkeypatch.setattr(assets, "_rename_directory_noreplace", race)
    with pytest.raises(FileExistsError): assets.provision_tria_assets(root, **paths(root))
    assert (root / "foreign").read_text() == "keep"


def test_foreign_staging_collision_is_never_removed(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch)
    monkeypatch.setattr(assets.uuid, "uuid4", lambda: SimpleNamespace(hex="collision"))
    root = tmp_path / "tria-fsl"
    staging = tmp_path / ".tria-fsl.tria-collision.tmp"
    staging.mkdir(); (staging / "foreign").write_text("keep")
    with pytest.raises(FileExistsError):
        assets.provision_tria_assets(root, **paths(root))
    assert (staging / "foreign").read_text() == "keep" and not root.exists()


def test_local_publish_race_preserves_foreign_destination(tmp_path, monkeypatch):
    model_bytes, dac_bytes = fake_release(tmp_path, monkeypatch)
    model = tmp_path / "model.pt"; model.write_bytes(model_bytes)
    dac = tmp_path / "dac.pt"; dac.write_bytes(dac_bytes)
    destination = tmp_path / "local"
    original = assets._rename_directory_noreplace
    def race(staging, target):
        target.mkdir(); (target / "foreign").write_text("keep"); original(staging, target)
    monkeypatch.setattr(assets, "_rename_directory_noreplace", race)
    with pytest.raises(FileExistsError):
        assets.provision_tria_from_local(destination, model, dac, model_variant="tria-fsl")
    assert (destination / "foreign").read_text() == "keep"


def test_dirty_or_missing_required_source_fails_closed(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch); root = tmp_path / "tria-fsl"; kwargs = paths(root)
    assets.provision_tria_assets(root, **kwargs)
    required = kwargs["source_dir"] / assets.REQUIRED_SOURCE_FILES[0]
    required.unlink()
    with pytest.raises(ConfigError, match="required code"):
        assets.verify_tria_assets(root, **kwargs)


def test_intermediate_symlink_alias_is_rejected_before_io(tmp_path, monkeypatch):
    real = tmp_path / "real"; real.mkdir()
    alias = tmp_path / "alias"; alias.symlink_to(real, target_is_directory=True)
    root = alias / "tria-fsl"
    monkeypatch.setattr(assets.subprocess, "run", lambda *_a, **_k: pytest.fail("git"))
    with pytest.raises(ConfigError, match="symlink|canonical"):
        assets.provision_tria_assets(root, **paths(root))


def test_symlink_manifest_is_rejected(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch); root = tmp_path / "tria-fsl"; kwargs = paths(root)
    assets.provision_tria_assets(root, **kwargs)
    manifest = root / assets.MANIFEST_NAME; target = tmp_path / "manifest"; target.write_bytes(manifest.read_bytes())
    manifest.unlink(); manifest.symlink_to(target)
    with pytest.raises(ConfigError, match="manifest"): assets.verify_tria_assets(root, **kwargs)
