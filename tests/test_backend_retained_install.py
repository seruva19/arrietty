from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty import __version__
from arrietty import backend_environments as environments
from arrietty.backend_preparation import ensure_backend_environment
from arrietty.cli import _dispatch, build_parser


def test_retained_failure_keeps_prefix_and_blocks_later_recovery(tmp_path: Path, monkeypatch) -> None:
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    root = tmp_path / "envs"
    monkeypatch.setattr(environments, "_wheel_identity", lambda path: {"name": "arrietty", "version": __version__})
    monkeypatch.setattr("arrietty.backend_install_artifact.wheel_payload_sha256", lambda path: "a" * 64)

    def fail(command, **kwargs):
        directory = Path(command[3])
        (directory / "partial").write_text("preserve")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(environments, "run_owned_process", fail)
    with pytest.raises(subprocess.CalledProcessError):
        environments.install_backend_environment("lada_band", wheel=wheel, root=root, retain_failed_install=True)

    directory = root / "lada_band"
    journal = root / ".lada_band.install.json"
    transaction = json.loads(journal.read_text())
    assert transaction["retain_failed_install"] is True
    assert transaction["phase"] == "installing"
    assert (directory / environments.INSTALL_MARKER_NAME).is_file()
    assert (directory / "partial").read_text() == "preserve"
    with pytest.raises(RuntimeError, match="Retained backend install"):
        environments.recover_backend_environment_install("lada_band", root=root)
    with pytest.raises(RuntimeError, match="Retained backend install"):
        environments.install_backend_environment("lada_band", wheel=wheel, root=root)
    assert journal.is_file() and (directory / "partial").read_text() == "preserve"


def test_retention_is_durable_before_a_prefix_exists(tmp_path: Path) -> None:
    root = tmp_path / "envs"
    transaction = environments._begin_install_transaction(
        root, "lada_band", wheel_sha256="1" * 64, installer="pip", config_file=None,
        retain_failed_install=True,
    )
    journal = Path(transaction["journal"])
    assert json.loads(journal.read_text())["retain_failed_install"] is True
    with pytest.raises(RuntimeError, match="Retained backend install"):
        environments.recover_backend_environment_install("lada_band", root=root)
    assert journal.is_file()


def test_retain_preparation_refuses_existing_transactions(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "envs"
    root.mkdir()
    journal = root / ".lada_band.replace.json"
    journal.write_text("keep")
    monkeypatch.setattr("arrietty.backend_preparation._recover_replacement", lambda *args: pytest.fail("recovered"))
    with pytest.raises(RuntimeError, match="transaction requires inspection"):
        ensure_backend_environment("lada_band", root=root, installer="pip", retain_failed_install=True)
    assert journal.read_text() == "keep"


def test_preparation_forwards_retention_to_fresh_installer(tmp_path: Path, monkeypatch) -> None:
    wheel = tmp_path / "wheel.whl"
    wheel.write_bytes(b"wheel")
    monkeypatch.setattr("arrietty.backend_install_artifact.acquire_backend_install_artifact", lambda **kwargs: wheel)
    monkeypatch.setattr("arrietty.backend_install_artifact.wheel_payload_sha256", lambda path: "a" * 64)
    seen = []

    def fail(backend, **kwargs):
        seen.append(kwargs["retain_failed_install"])
        raise RuntimeError("installer reached")

    monkeypatch.setattr("arrietty.backend_preparation.install_backend_environment", fail)
    with pytest.raises(RuntimeError, match="installer reached"):
        ensure_backend_environment("lada_band", root=tmp_path / "envs", installer="pip", retain_failed_install=True)
    assert seen == [True]


def test_prepare_cli_forwards_only_explicit_retention(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "arrietty.backend_preparation.ensure_backend_environment",
        lambda backend, **kwargs: calls.append(kwargs) or SimpleNamespace(to_dict=lambda: {}),
    )
    parser = build_parser()
    _dispatch(parser.parse_args(["environments", "prepare", "--backend", "lada_band"]))
    _dispatch(parser.parse_args([
        "environments", "prepare", "--backend", "lada_band", "--retain-failed-install",
    ]))
    assert "retain_failed_install" not in calls[0]
    assert calls[1]["retain_failed_install"] is True
