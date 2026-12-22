from __future__ import annotations

import json
import base64
import hashlib
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty import __version__
from arrietty.backend_installer import BackendInstallerError
from arrietty.backend_environments import (
    BUILTIN_CONFIG_FILES,
    ENV_ROOT_VARIABLE,
    METADATA_NAME,
    INSTALL_JOURNAL_SUFFIX,
    INSTALL_MARKER_NAME,
    INSTALL_TRANSACTION_VERSION,
    BackendEnvironment,
    backend_environment,
    default_environment_root,
    environment_python,
    install_backend_environment,
    recover_backend_environment_install,
    list_backend_environments,
    _resolve_config_file,
    _resolve_python,
    _rename_directory_noreplace,
)
from arrietty.cli import build_parser
from arrietty.training.runtime import TrainerManager
from arrietty.training.runtime_state import ManagedRun, RunRecord
from arrietty.owned_process import OwnedProcessCancelled


ROOT = Path(__file__).resolve().parents[1]


def _expected_builtin_profile(filename: str) -> tuple[Path, str]:
    import arrietty.backend_environments as environments

    module = Path(environments.__file__).resolve()
    checkout_module = (ROOT / "src" / "arrietty" / "backend_environments.py").resolve()
    if module == checkout_module:
        return (ROOT / "environments" / filename).resolve(), "source"
    installed_root = Path(environments.sysconfig.get_path("data")).resolve()
    return (
        installed_root / "share" / "arrietty" / "environments" / filename,
        "installed",
    )


def _assert_cuda_128_profile(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert '"torch==2.8.0+cu128"' in text
    assert '"torchaudio==2.8.0+cu128"' in text
    assert 'url = "https://download.pytorch.org/whl/cu128"' in text


def _write_environment(root: Path, backend: str, *, version: str = __version__) -> Path:
    directory = root / backend
    python = environment_python(directory)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    (directory / METADATA_NAME).write_text(json.dumps({
        "backend": backend,
        "extra": backend,
        "package_name": "arrietty",
        "package_version": version,
    }), encoding="utf-8")
    return directory


def _managed(tmp_path: Path, backend: str = "acestep") -> ManagedRun:
    output = tmp_path / "runs" / "one"
    return ManagedRun(record=RunRecord(
        run_id="one",
        project_name="test",
        model_variant="test",
        config_path=tmp_path / "config.yaml",
        output_dir=output,
        sample_dir=output / "samples",
        dataset_json=output / "dataset.json",
        tensor_dir=output / "tensors",
        backend=backend,
    ))


def _minimal_wheel(tmp_path: Path, *, extra: str = "acestep") -> Path:
    wheel_version = __version__
    wheel = tmp_path / f"arrietty-{wheel_version}-py3-none-any.whl"
    dist_info = f"arrietty-{wheel_version}.dist-info"
    members = {
        "arrietty/__init__.py": f"__version__ = {__version__!r}\n".encode(),
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: arrietty\nVersion: {__version__}\n"
            f"Provides-Extra: {extra}\n"
        ).encode(),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: arrietty-test\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ).encode(),
    }
    record_name = f"{dist_info}/RECORD"
    rows = []
    for name, payload in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
        rows.append(f"{name},sha256={digest},{len(payload)}\n")
    rows.append(f"{record_name},,\n")
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
        archive.writestr(record_name, "".join(rows))
    return wheel


def _polluted_same_version_checkout(directory: Path) -> Path:
    directory.mkdir()
    package = directory / "arrietty"
    package.mkdir()
    (package / "__init__.py").write_text("__version__ = 'polluted'\n", encoding="utf-8")
    wheel_version = __version__
    metadata = directory / f"arrietty-{wheel_version}.dist-info" / "METADATA"
    metadata.parent.mkdir()
    metadata.write_text(
        f"Metadata-Version: 2.1\nName: arrietty\nVersion: {__version__}\n"
        "Requires-Dist: arrietty-pollution-sentinel-does-not-exist\n",
        encoding="utf-8",
    )
    return package


def _crash_during_fresh_venv(root: str, wheel: str) -> None:
    import arrietty.backend_environments as environments

    def crash(command, **kwargs):
        if command[1:3] == ["-m", "venv"]:
            os._exit(77)
        return SimpleNamespace(returncode=0)

    environments.run_owned_process = crash
    environments.install_backend_environment("acestep", wheel=wheel, root=root)


def _hold_active_fresh_install(root: str, wheel: str, ready, release) -> None:
    import arrietty.backend_environments as environments

    def run(command, **kwargs):
        if command[1:3] == ["-m", "venv"]:
            ready.set()
            release.wait(10)
            python = environments.environment_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("")
        return SimpleNamespace(returncode=0)

    environments.run_owned_process = run
    environments._probe_identity = lambda python: {"name": "arrietty", "version": __version__}
    environments.install_backend_environment("acestep", wheel=wheel, root=root)


def _attempt_competing_install(root: str, wheel: str, result) -> None:
    import arrietty.backend_environments as environments

    try:
        environments.install_backend_environment("acestep", wheel=wheel, root=root)
    except BaseException as exc:
        result.send(type(exc).__name__)
    else:
        result.send("unexpected-success")
    finally:
        result.close()


def _crash_during_fresh_publication(root: str, wheel: str, point: str) -> None:
    import arrietty.backend_environments as environments

    if point == "before_marker":
        original = environments._write_exclusive_json

        def write(path, value):
            if Path(path).name == environments.INSTALL_MARKER_NAME:
                os._exit(71)
            return original(path, value)

        environments._write_exclusive_json = write
    elif point == "after_publish":
        original = environments._rename_directory_noreplace

        def publish(source, destination):
            original(source, destination)
            os._exit(72)

        environments._rename_directory_noreplace = publish
    environments.install_backend_environment("acestep", wheel=wheel, root=root)


def test_configured_root_is_outside_the_project_and_user_overridable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_ROOT_VARIABLE, str(tmp_path / "backend-envs"))
    assert default_environment_root() == (tmp_path / "backend-envs").resolve()


def test_environment_discovery_checks_backend_extra_and_package_version(tmp_path: Path) -> None:
    _write_environment(tmp_path, "acestep")
    current = backend_environment("acestep", root=tmp_path)
    assert current is not None and current.valid
    _write_environment(tmp_path, "audiox", version="0.0.0")
    stale = backend_environment("audiox", root=tmp_path)
    assert stale is not None and not stale.valid
    assert "reinstall" in (stale.error or "")
    assert [item.backend for item in list_backend_environments(root=tmp_path)] == ["acestep", "audiox"]


def test_install_uses_a_normal_dependency_resolving_wheel_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheel = _minimal_wheel(tmp_path)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append([str(part) for part in command])
        if command[1:3] == ["-m", "venv"]:
            python = environment_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", fake_run)
    monkeypatch.setattr(
        "arrietty.backend_environments._probe_identity",
        lambda python: {"name": "arrietty", "version": __version__},
    )
    result = install_backend_environment("acestep", wheel=wheel, root=tmp_path / "envs")
    install = next(command for command in calls if "install" in command)
    check = next(command for command in calls if "check" in command)
    assert result.valid
    assert install[1:5] == ["-I", "-m", "pip", "install"]
    assert check[1:] == ["-I", "-m", "pip", "check"]
    assert "pip" in install and "install" in install
    assert not {"--no-deps", "--editable", "-e"}.intersection(install)
    assert "arrietty[acestep]" in install[-1]
    assert not (result.root / INSTALL_MARKER_NAME).exists()
    assert not (result.root.parent / f".acestep{INSTALL_JOURNAL_SUFFIX}").exists()


def test_install_requirement_canonicalizes_extra_without_changing_internal_backend_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _minimal_wheel(tmp_path, extra="stable-audio-open")
    with zipfile.ZipFile(wheel) as archive:
        metadata_name = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        assert b"Provides-Extra: stable-audio-open\n" in archive.read(metadata_name)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append([str(part) for part in command])
        if command[1:3] == ["-m", "venv"]:
            python = environment_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", fake_run)
    monkeypatch.setattr(
        "arrietty.backend_environments._probe_identity",
        lambda python: {"name": "arrietty", "version": __version__},
    )
    result = install_backend_environment("stable_audio_open", wheel=wheel, root=tmp_path / "envs")
    install = next(command for command in calls if "install" in command)
    assert result.backend == result.extra == "stable_audio_open"
    assert "arrietty[stable-audio-open]" in install[-1]
    assert "stable_audio_open" not in install[-1]
    metadata = json.loads((result.root / METADATA_NAME).read_text(encoding="utf-8"))
    assert metadata["backend"] == metadata["extra"] == "stable_audio_open"


def test_interrupted_fresh_install_is_owned_and_recovered(tmp_path: Path) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"
    context = multiprocessing.get_context("spawn")
    child = context.Process(target=_crash_during_fresh_venv, args=(str(root), str(wheel)))
    child.start()
    child.join(10)
    assert child.exitcode == 77
    directory = root / "acestep"
    journal = root / f".acestep{INSTALL_JOURNAL_SUFFIX}"
    assert journal.is_file() and (directory / INSTALL_MARKER_NAME).is_file()
    recover_backend_environment_install("acestep", root=root)
    assert not directory.exists() and not journal.exists()


@pytest.mark.parametrize("contents", [(), ("valuable",)])
def test_atomic_publication_never_replaces_existing_target(tmp_path: Path, contents: tuple[str, ...]) -> None:
    source = tmp_path / "stage"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "owned").write_text("new")
    for name in contents:
        (target / name).write_text("keep")
    with pytest.raises(FileExistsError):
        _rename_directory_noreplace(source, target)
    assert source.joinpath("owned").read_text() == "new"
    assert target.is_dir()
    for name in contents:
        assert target.joinpath(name).read_text() == "keep"


@pytest.mark.parametrize("point,exitcode", [("before_marker", 71), ("after_publish", 72)])
def test_publication_crash_recovery_preserves_only_unproven_stage(
    tmp_path: Path, point: str, exitcode: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"
    child = multiprocessing.get_context("spawn").Process(
        target=_crash_during_fresh_publication, args=(str(root), str(wheel), point),
    )
    child.start()
    child.join(10)
    assert child.exitcode == exitcode
    journal = root / f".acestep{INSTALL_JOURNAL_SUFFIX}"
    transaction = json.loads(journal.read_text())
    staging = Path(transaction["staging"])
    if point == "after_publish":
        staging.mkdir()
        (staging / "unowned").write_text("keep")
    recover_backend_environment_install("acestep", root=root)
    assert not journal.exists() and not (root / "acestep").exists()
    if point == "before_marker":
        assert staging.is_dir() and not (staging / INSTALL_MARKER_NAME).exists()
    else:
        assert staging.joinpath("unowned").read_text() == "keep"

    def fake_run(command, **kwargs):
        if command[1:3] == ["-m", "venv"]:
            python = environment_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", fake_run)
    monkeypatch.setattr(
        "arrietty.backend_environments._probe_identity",
        lambda python: {"name": "arrietty", "version": __version__},
    )
    result = install_backend_environment("acestep", wheel=wheel, root=root)
    assert result.valid and result.root == root / "acestep"
    if point == "before_marker":
        assert staging.is_dir()


def test_recovery_preserves_tree_swapped_before_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"
    child = multiprocessing.get_context("spawn").Process(
        target=_crash_during_fresh_publication, args=(str(root), str(wheel), "after_publish"),
    )
    child.start()
    child.join(10)
    assert child.exitcode == 72
    transaction = json.loads((root / f".acestep{INSTALL_JOURNAL_SUFFIX}").read_text())
    displaced = root / ".owned-displaced"
    original = _rename_directory_noreplace

    def swap_then_quarantine(source, destination):
        source.rename(displaced)
        source.mkdir()
        (source / "valuable").write_text("keep")
        original(source, destination)

    monkeypatch.setattr("arrietty.backend_environments._rename_directory_noreplace", swap_then_quarantine)
    with pytest.raises(RuntimeError, match="quarantine ownership cannot be proven"):
        recover_backend_environment_install("acestep", root=root)
    quarantine = Path(transaction["quarantine"])
    assert quarantine.joinpath("valuable").read_text() == "keep"
    assert displaced.joinpath(INSTALL_MARKER_NAME).is_file()


def test_competing_install_cannot_recover_active_install(tmp_path: Path) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    first = context.Process(
        target=_hold_active_fresh_install, args=(str(root), str(wheel), ready, release),
    )
    first.start()
    assert ready.wait(10)
    received, sent = context.Pipe(duplex=False)
    second = context.Process(
        target=_attempt_competing_install, args=(str(root), str(wheel), sent),
    )
    second.start()
    sent.close()
    time.sleep(0.2)
    assert second.is_alive()
    assert (root / "acestep" / INSTALL_MARKER_NAME).is_file()
    release.set()
    first.join(10)
    second.join(10)
    assert first.exitcode == 0 and second.exitcode == 0
    assert received.poll(1) and received.recv() == "FileExistsError"
    received.close()


def test_interrupted_install_nonce_mismatch_preserves_directory_and_clears_transaction(tmp_path: Path) -> None:
    root = (tmp_path / "envs").resolve()
    directory = root / "acestep"
    directory.mkdir(parents=True)
    wheel_sha = "1" * 64
    identity = directory.stat(follow_symlinks=False)
    transaction = {
        "format_version": INSTALL_TRANSACTION_VERSION, "backend": "acestep", "base": str(root),
        "target": str(directory), "journal": str(root / ".acestep.install.json"),
        "package_version": __version__, "nonce": "2" * 32, "phase": "installing",
        "staging": str(root / f".acestep.install-{'2' * 32}.stage"),
        "quarantine": str(root / f".acestep.install-{'2' * 32}.quarantine"),
        "wheel_sha256": wheel_sha, "installer": "pip", "config_file": None,
        "metadata_sha256": None,
        "target_device": int(identity.st_dev), "target_inode": int(identity.st_ino),
    }
    (root / ".acestep.install.json").write_text(json.dumps(transaction))
    marker = {
        "format_version": INSTALL_TRANSACTION_VERSION, "backend": "acestep", "nonce": "3" * 32,
        "target": str(directory), "staging": transaction["staging"],
        "quarantine": transaction["quarantine"], "wheel_sha256": wheel_sha,
    }
    (directory / INSTALL_MARKER_NAME).write_text(json.dumps(marker))
    (directory / "valuable").write_text("keep")
    recover_backend_environment_install("acestep", root=root)
    assert (directory / "valuable").read_text() == "keep"
    assert not (root / ".acestep.install.json").exists()


def test_unowned_existing_install_directory_is_preserved(tmp_path: Path) -> None:
    root = tmp_path / "envs"
    directory = root / "acestep"
    directory.mkdir(parents=True)
    (directory / "valuable").write_text("keep")
    recover_backend_environment_install("acestep", root=root)
    assert (directory / "valuable").read_text() == "keep"


def test_normal_install_failure_removes_only_owned_partial_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"

    def fail(command, **kwargs):
        if command[1:3] == ["-m", "venv"]:
            directory = Path(command[3])
            (directory / "partial").write_text("owned")
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", fail)
    with pytest.raises(subprocess.CalledProcessError):
        install_backend_environment("acestep", wheel=wheel, root=root)
    assert not (root / "acestep").exists()
    assert not (root / f".acestep{INSTALL_JOURNAL_SUFFIX}").exists()


def test_cancelled_install_removes_owned_partial_tree_and_reports_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"
    stages: list[str] = []

    requested = False

    def cancel_during_venv(command, **kwargs):
        nonlocal requested
        directory = Path(command[3])
        (directory / "partial").write_text("owned")
        requested = True
        assert kwargs["cancel_requested"]()
        raise OwnedProcessCancelled("cancelled")

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", cancel_during_venv)
    with pytest.raises(OwnedProcessCancelled):
        install_backend_environment(
            "acestep", wheel=wheel, root=root, progress=stages.append,
            cancel_requested=lambda: requested,
        )
    assert stages == ["Creating the backend virtual environment."]
    assert not (root / "acestep").exists()
    assert not (root / f".acestep{INSTALL_JOURNAL_SUFFIX}").exists()


def test_provisioned_venv_entry_points_keep_their_final_path(tmp_path: Path) -> None:
    wheel = _minimal_wheel(tmp_path)
    result = install_backend_environment("acestep", wheel=wheel, root=tmp_path / "envs")
    pip = result.root / ("Scripts/pip.exe" if sys.platform == "win32" else "bin/pip")
    completed = subprocess.run([str(pip), "--version"], capture_output=True, text=True, check=True)
    assert str(result.root) in completed.stdout


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_install_isolates_target_environment_from_polluted_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installer: str,
) -> None:
    import arrietty.backend_environments as environments

    wheel = _minimal_wheel(tmp_path)
    polluted = tmp_path / "polluted-checkout"
    polluted_package = _polluted_same_version_checkout(polluted)
    monkeypatch.chdir(polluted)
    monkeypatch.setenv("PYTHONPATH", str(polluted))
    expected_cwd = Path.cwd()
    expected_environment = dict(os.environ)

    result = install_backend_environment(
        "acestep", wheel=wheel, root=tmp_path / f"envs-{installer}", installer=installer,
    )
    identity = environments._probe_identity(result.python)
    check = subprocess.run(
        [str(result.python), "-I", "-m", "pip", "check"],
        capture_output=True, text=True, check=False,
    )

    assert check.returncode == 0, check.stdout + check.stderr
    assert identity["name"].lower() == "arrietty" and identity["version"] == __version__
    origin = Path(identity["origin"]).resolve()
    assert origin.is_relative_to(result.root.resolve())
    assert not origin.is_relative_to(polluted_package.resolve())
    assert Path.cwd() == expected_cwd
    assert dict(os.environ) == expected_environment


def test_python_command_name_is_resolved_from_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arrietty.backend_environments.shutil.which", lambda name: "/opt/python/bin/python3.11")
    assert _resolve_python("python3.11") == "/opt/python/bin/python3.11"


def test_unknown_backend_is_rejected_before_path_creation(tmp_path: Path) -> None:
    wheel = _minimal_wheel(tmp_path)
    with pytest.raises(ValueError, match="Unknown backend"):
        install_backend_environment("../escape", wheel=wheel, root=tmp_path / "envs")
    assert not (tmp_path / "escape").exists()


def test_cli_exposes_environment_list_and_install_options() -> None:
    parser = build_parser()
    listed = parser.parse_args(["environments", "list", "--root", "/tmp/envs"])
    assert listed.environment_command == "list"
    installed = parser.parse_args([
        "environments", "install", "--backend", "acestep", "--wheel", "arrietty.whl",
        "--python", sys.executable, "--root", "/tmp/envs", "--installer", "uv",
        "--config-file", "/tmp/uv.toml",
    ])
    assert installed.backend == "acestep" and installed.installer == "uv"
    assert installed.config_file == "/tmp/uv.toml"
    prepared = parser.parse_args(["environments", "prepare", "--backend", "rave"])
    explicit = parser.parse_args([
        "environments", "prepare", "--backend", "rave", "--installer", "uv",
    ])
    default_install = parser.parse_args([
        "environments", "install", "--backend", "rave", "--wheel", "arrietty.whl",
    ])
    assert prepared.installer is None
    assert explicit.installer == "uv"
    assert default_install.installer == "pip"


@pytest.mark.parametrize(
    ("alias", "filename"),
    [
        ("torch-cu128", "torch-cu128-uv.toml"),
        ("anyaccomp-cu128", "torch-cu128-uv.toml"),
        ("nsynth-cu128", "torch-cu128-uv.toml"),
        ("gansynth-cu128", "torch-cu128-uv.toml"),
    ],
)
def test_builtin_cuda_profile_aliases_resolve_source_profiles(
    alias: str, filename: str
) -> None:
    resolved = _resolve_config_file(alias)
    expected, layout = _expected_builtin_profile(filename)

    assert resolved == expected.resolve()
    assert resolved.is_file()
    assert BUILTIN_CONFIG_FILES[alias] == filename
    _assert_cuda_128_profile(resolved)
    if layout == "source":
        assert resolved.parent == (ROOT / "environments").resolve()
    else:
        import arrietty.backend_environments as environments

        installed_root = Path(environments.sysconfig.get_path("data")).resolve()
        assert resolved.is_relative_to(installed_root)


@pytest.mark.parametrize("alias", ["torch-cu128", "anyaccomp-cu128", "nsynth-cu128", "gansynth-cu128"])
def test_builtin_profile_alias_falls_back_to_installed_data(
    alias: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arrietty.backend_environments as environments

    filename = BUILTIN_CONFIG_FILES[alias]
    installed_data = tmp_path / "installed-data"
    installed_profile = installed_data / "share" / "arrietty" / "environments" / filename
    installed_profile.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "environments" / filename, installed_profile)
    monkeypatch.setattr(
        environments,
        "__file__",
        str(tmp_path / "isolated" / "site-packages" / "arrietty" / "backend_environments.py"),
    )
    monkeypatch.setattr(environments.sysconfig, "get_path", lambda name: str(installed_data))

    assert environments._resolve_config_file(alias) == installed_profile.resolve()


def test_missing_builtin_profile_has_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arrietty.backend_environments as environments

    monkeypatch.setattr(
        environments,
        "__file__",
        str(tmp_path / "isolated" / "site-packages" / "arrietty" / "backend_environments.py"),
    )
    monkeypatch.setattr(environments.sysconfig, "get_path", lambda name: str(tmp_path / "missing-data"))

    with pytest.raises(ValueError, match="Built-in environment config is not installed: torch-cu128"):
        environments._resolve_config_file("torch-cu128")


def test_explicit_environment_config_path_is_unchanged(tmp_path: Path) -> None:
    config = tmp_path / "custom-uv.toml"
    config.write_text('constraint-dependencies = ["torch==2.8.0"]\n', encoding="utf-8")

    assert _resolve_config_file(config) == config.resolve()


def test_install_passes_resolved_builtin_profile_to_uv_and_records_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = _minimal_wheel(tmp_path)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append([str(part) for part in command])
        if command[1:3] == ["-m", "venv"]:
            python = environment_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", fake_run)
    owned_calls: list[tuple[str, ...]] = []

    def owned_uv_command(*arguments: str) -> tuple[str, ...]:
        owned_calls.append(arguments)
        return ("/opt/uv/bin/uv", *arguments)

    monkeypatch.setattr(
        "arrietty.backend_environments.owned_uv_command", owned_uv_command
    )
    monkeypatch.setattr(
        "arrietty.backend_environments._probe_identity",
        lambda python: {"name": "arrietty", "version": __version__},
    )
    result = install_backend_environment(
        "nsynth",
        wheel=wheel,
        root=tmp_path / "envs",
        installer="uv",
        config_file="torch-cu128",
    )
    expected = _resolve_config_file("torch-cu128")
    install = next(command for command in calls if "install" in command)
    check = next(command for command in calls if "check" in command)
    metadata = json.loads((result.root / METADATA_NAME).read_text(encoding="utf-8"))

    assert install[:3] == ["/opt/uv/bin/uv", "--config-file", str(expected)]
    assert check[:3] == ["/opt/uv/bin/uv", "--config-file", str(expected)]
    assert install[3:7] == ["pip", "install", "--python", str(result.python)]
    assert check[3:] == ["pip", "check", "--python", str(result.python)]
    assert owned_calls == [("--config-file", str(expected))]
    assert metadata["config_file"] == str(expected)
    assert len(metadata["wheel_payload_sha256"]) == 64
    _assert_cuda_128_profile(expected)
    assert result.valid


@pytest.mark.parametrize(
    "message",
    [
        "uv 0.12.13 is required for this backend install policy.",
        "Unsupported uv version: expected 0.12.13, found 0.12.12.",
    ],
)
def test_uv_installer_propagates_owned_uv_error_and_cleans_partial_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    wheel = _minimal_wheel(tmp_path)
    root = tmp_path / "envs"

    def fake_run(command, **kwargs):
        if command[1:3] == ["-m", "venv"]:
            python = environment_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    def unavailable(*arguments: str) -> tuple[str, ...]:
        raise BackendInstallerError(message)

    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", fake_run)
    monkeypatch.setattr(
        "arrietty.backend_environments.owned_uv_command", unavailable
    )

    with pytest.raises(BackendInstallerError, match="uv"):
        install_backend_environment(
            "nsynth",
            wheel=wheel,
            root=root,
            installer="uv",
            config_file="torch-cu128",
        )

    assert not (root / "nsynth").exists()
    assert not (root / f".nsynth{INSTALL_JOURNAL_SUFFIX}").exists()


def test_manager_dispatches_before_in_process_work_when_matching_environment_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed = _managed(tmp_path)
    python = tmp_path / "env" / "bin" / "python"
    environment = BackendEnvironment("acestep", "acestep", python.parent.parent, python, __version__, True)
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr("arrietty.training.runtime.load_run_config", lambda path: SimpleNamespace(trainer=SimpleNamespace(backend="acestep")))
    monkeypatch.setattr("arrietty.training.runtime._installed_release_runtime", lambda: True)
    lookups = []
    validated = []

    def find_environment(backend, *, root=None):
        lookups.append((backend, root))
        return environment

    monkeypatch.setattr("arrietty.backend_environments.backend_environment", find_environment)

    def validate_environment(backend, *, root):
        validated.append((backend, root))
        assert backend == environment.backend and root == environment.root.parent
        return environment

    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment", validate_environment,
    )
    dispatched: list[Path] = []
    monkeypatch.setattr(TrainerManager, "_execute_in_backend_environment", lambda self, run, executable: dispatched.append(executable))
    TrainerManager(tmp_path)._execute_run(managed)
    assert dispatched == [python]
    assert lookups == [("acestep", None), ("acestep", environment.root.parent)]
    assert validated == [("acestep", environment.root.parent)]
    assert managed.events == []


def test_worker_marker_prevents_recursive_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    managed = _managed(tmp_path)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    monkeypatch.setattr("arrietty.training.runtime.load_run_config", lambda path: (_ for _ in ()).throw(RuntimeError("in process")))
    TrainerManager(tmp_path)._execute_run(managed)
    assert managed.record.status == "failed"
    assert managed.record.error == "in process"


def test_flash_installs_and_checks_with_versioned_uv_worker(tmp_path, monkeypatch):
    from arrietty.backend_install_policy import resolve_profile_path, select_backend_install_policy

    policy = select_backend_install_policy("acemusic_flash")
    assert policy.python_version == "3.12"
    profile = resolve_profile_path(policy)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "venv" in command:
            python = environment_python(Path(command[-1]))
            python.parent.mkdir(parents=True)
            python.touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("arrietty.backend_environments.owned_uv_command", lambda *args: ("uv", *args))
    monkeypatch.setattr("arrietty.backend_environments.run_owned_process", run)
    monkeypatch.setattr("arrietty.backend_environments._probe_identity",
                        lambda python: {"name": "arrietty", "version": __version__})
    result = install_backend_environment("acemusic_flash", wheel=_minimal_wheel(tmp_path),
                                         installer=policy.installer, config_file=profile,
                                         python_version=policy.python_version, root=tmp_path / "envs")
    prefix = ["uv", "--config-file", str(profile)]
    assert calls[0] == [*prefix, "venv", "--python", "3.12", "--allow-existing", str(result.root)]
    assert calls[1][:-1] == [*prefix, "pip", "install", "--python", str(result.python)]
    assert calls[1][-1].startswith("arrietty[acemusic-flash] @ file:")
    assert calls[2] == [*prefix, "pip", "check", "--python", str(result.python)]
    assert json.loads((result.root / METADATA_NAME).read_text())["python_version"] == "3.12"
