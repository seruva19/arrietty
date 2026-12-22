from __future__ import annotations

from importlib import metadata
from pathlib import Path

import pytest

from arrietty import backend_installer


class FakeDistribution:
    def __init__(
        self,
        root: Path,
        files: tuple[str, ...] | None,
        *,
        version: str = backend_installer.EXPECTED_UV_VERSION,
    ) -> None:
        self.root = root
        self.files = files
        self.version = version
        self.metadata = {"Name": "uv"}

    def locate_file(self, file: object) -> Path:
        return self.root / str(file)


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    distribution: FakeDistribution,
    executable: Path,
) -> None:
    monkeypatch.setattr(
        backend_installer.metadata,
        "distribution",
        lambda name: distribution if name == "uv" else None,
    )
    monkeypatch.setattr(
        backend_installer,
        "_uv_locator",
        lambda: lambda: str(executable),
    )


def test_owned_uv_executable_accepts_distribution_owned_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages = tmp_path / "lib" / "python" / "site-packages"
    executable = tmp_path / "bin" / "uv"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"uv")
    distribution = FakeDistribution(site_packages, ("../../../bin/uv",))
    _install_fakes(monkeypatch, distribution, executable)

    assert backend_installer.owned_uv_executable() == executable.resolve()
    assert backend_installer.owned_uv_command(
        "pip", "install", "--python", "/managed/python"
    ) == (
        str(executable.resolve()),
        "pip",
        "install",
        "--python",
        "/managed/python",
    )


def test_owned_uv_executable_rejects_missing_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> metadata.Distribution:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(backend_installer.metadata, "distribution", missing)

    with pytest.raises(backend_installer.BackendInstallerError, match="is required"):
        backend_installer.owned_uv_executable()


def test_owned_uv_executable_rejects_wrong_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "uv"
    executable.write_bytes(b"uv")
    distribution = FakeDistribution(tmp_path, ("uv",), version="0.12.12")
    _install_fakes(monkeypatch, distribution, executable)

    with pytest.raises(
        backend_installer.BackendInstallerError, match="expected 0.12.13"
    ):
        backend_installer.owned_uv_executable()


def test_owned_uv_executable_rejects_wrong_distribution_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "uv"
    executable.write_bytes(b"uv")
    distribution = FakeDistribution(tmp_path, ("uv",))
    distribution.metadata["Name"] = "not-uv"
    _install_fakes(monkeypatch, distribution, executable)

    with pytest.raises(
        backend_installer.BackendInstallerError, match="distribution identity"
    ):
        backend_installer.owned_uv_executable()


def test_owned_uv_executable_rejects_unowned_locator_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owned = tmp_path / "owned" / "uv"
    ambient = tmp_path / "ambient" / "uv"
    owned.parent.mkdir()
    ambient.parent.mkdir()
    owned.write_bytes(b"owned")
    ambient.write_bytes(b"ambient")
    distribution = FakeDistribution(tmp_path, ("owned/uv",))
    _install_fakes(monkeypatch, distribution, ambient)

    with pytest.raises(backend_installer.BackendInstallerError, match="not owned"):
        backend_installer.owned_uv_executable()


def test_owned_uv_executable_rejects_missing_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "uv"
    executable.write_bytes(b"uv")
    distribution = FakeDistribution(tmp_path, None)
    _install_fakes(monkeypatch, distribution, executable)

    with pytest.raises(backend_installer.BackendInstallerError, match="no file inventory"):
        backend_installer.owned_uv_executable()


@pytest.mark.parametrize("kind", ["missing", "directory", "symlink"])
def test_owned_uv_executable_requires_regular_nonsymlink_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    executable = tmp_path / "uv"
    if kind == "directory":
        executable.mkdir()
    elif kind == "symlink":
        target = tmp_path / "uv-real"
        target.write_bytes(b"uv")
        executable.symlink_to(target)
    distribution = FakeDistribution(tmp_path, ("uv",))
    _install_fakes(monkeypatch, distribution, executable)

    with pytest.raises(
        backend_installer.BackendInstallerError, match="regular, non-symlink"
    ):
        backend_installer.owned_uv_executable()


def test_owned_uv_executable_wraps_locator_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    distribution = FakeDistribution(tmp_path, ("uv",))
    monkeypatch.setattr(
        backend_installer.metadata, "distribution", lambda name: distribution
    )

    def failed_locator() -> str:
        raise FileNotFoundError("uv")

    monkeypatch.setattr(backend_installer, "_uv_locator", lambda: failed_locator)

    with pytest.raises(
        backend_installer.BackendInstallerError, match="could not locate"
    ):
        backend_installer.owned_uv_executable()
