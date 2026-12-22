import hashlib
import json
from pathlib import Path

import pytest

from scripts import provision_ultimate_drums as provisioner
from arrietty import ultimate_drums_assets as assets


def test_rejects_wrong_variant_and_size(tmp_path):
    wrong = tmp_path / "other.pth"
    wrong.write_bytes(b"abc")
    with pytest.raises(ValueError, match="filename"):
        provisioner.verify_checkpoint(wrong)
    selected = tmp_path / provisioner.CHECKPOINT_NAME
    selected.write_bytes(b"abc")
    with pytest.raises(ValueError, match="size"):
        provisioner.provision(tmp_path / "out", selected)
    assert not (tmp_path / "out").exists()


def test_rejects_wrong_digest(tmp_path, monkeypatch):
    selected = tmp_path / provisioner.CHECKPOINT_NAME
    selected.write_bytes(b"wrong")
    monkeypatch.setattr(provisioner, "CHECKPOINT_SIZE", 5)
    monkeypatch.setattr(assets, "CHECKPOINT_BYTES", 5)
    with pytest.raises(ValueError, match="SHA-256"):
        provisioner.verify_checkpoint(selected)


def test_pinned_provision_offline_from_local_git(tmp_path, monkeypatch):
    payload = b"local-test-checkpoint"
    selected = tmp_path / provisioner.CHECKPOINT_NAME
    selected.write_bytes(payload)
    monkeypatch.setattr(provisioner, "CHECKPOINT_SIZE", len(payload))
    monkeypatch.setattr(provisioner, "CHECKPOINT_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(assets, "CHECKPOINT_BYTES", len(payload))
    monkeypatch.setattr(assets, "CHECKPOINT_SHA256", hashlib.sha256(payload).hexdigest())
    license_bytes = b"license"
    monkeypatch.setattr(assets, "SOURCE_LICENSE_BYTES", len(license_bytes))
    monkeypatch.setattr(assets, "SOURCE_LICENSE_SHA256", hashlib.sha256(license_bytes).hexdigest())
    source = tmp_path / "upstream"
    source.mkdir()
    calls = []

    def fake_run(argv, *, check):
        calls.append(argv)
        if argv[1] == "clone":
            cloned = Path(argv[-1])
            cloned.mkdir()
            (cloned / ".git").mkdir()
            (cloned / "LICENSE").write_bytes(license_bytes)
            (cloned / "TMIDIX.py").write_text("# pinned\n", encoding="utf-8")
            (cloned / "x_transformer_1_23_2.py").write_text("# pinned\n", encoding="utf-8")

    monkeypatch.setattr(assets.subprocess, "run", fake_run)
    monkeypatch.setattr(assets.subprocess, "check_output", lambda argv, **kwargs:
                        provisioner.SOURCE_COMMIT + "\n" if "rev-parse" in argv else "")
    destination = tmp_path / "out"
    manifest = provisioner.provision(destination, selected, source_repository=source)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    assert metadata["checkpoint"]["revision"] == provisioner.MODEL_REVISION
    assert metadata["checkpoint"]["name"] == provisioner.CHECKPOINT_NAME
    assert (destination / "assets" / provisioner.CHECKPOINT_NAME).read_bytes() == payload
    assert calls[0][:3] == ["git", "clone", "--no-hardlinks"]
    assert calls[0][3] == str(source)
    assert calls[1][-1] == provisioner.SOURCE_COMMIT
    with pytest.raises(ValueError, match="empty"):
        provisioner.provision(destination, selected, source_repository=source)


def test_rejects_source_revision_mismatch(tmp_path, monkeypatch):
    selected = tmp_path / provisioner.CHECKPOINT_NAME
    selected.write_bytes(b"a")
    monkeypatch.setattr(provisioner, "CHECKPOINT_SIZE", 1)
    monkeypatch.setattr(provisioner, "CHECKPOINT_SHA256", hashlib.sha256(b"a").hexdigest())
    monkeypatch.setattr(assets, "CHECKPOINT_BYTES", 1)
    monkeypatch.setattr(assets, "CHECKPOINT_SHA256", hashlib.sha256(b"a").hexdigest())
    def fake_run(argv, *, check):
        if argv[1] == "clone":
            Path(argv[-1]).mkdir()
    monkeypatch.setattr(assets.subprocess, "run", fake_run)
    monkeypatch.setattr(assets.subprocess, "check_output", lambda *args, **kwargs: "0" * 40)
    with pytest.raises(ValueError, match="revision"):
        provisioner.provision(tmp_path / "out", selected)
    assert not (tmp_path / "out" / "ultimate-drums-assets.json").exists()

