import multiprocessing
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arrietty import __version__
from arrietty.backend_environments import METADATA_NAME, BackendEnvironment, environment_python
from arrietty.backend_install_policy import _host_requires_cuda128, select_backend_install_policy
from arrietty.backend_preparation import (
    PreparedEnvironmentIdentityError,
    _automatic_policy_binding,
    _legacy_automatic_policy_binding,
    _environment_replacement_lock,
    _contained_plain_directory,
    _preparation_lock,
    _recover_replacement,
    _replace_backend_environment,
    _write_json_atomic,
    backend_environment_use,
    backend_worker_lease_bootstrap,
    ensure_backend_environment,
    validate_prepared_backend_environment,
)
from arrietty.owned_process import OwnedProcessCancelled


@pytest.fixture(autouse=True)
def _stable_test_wheel_payload_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arrietty.backend_install_policy._host_requires_cuda128", lambda: False)
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.wheel_payload_sha256",
        lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    )


def _hold_preparation_lock(root: str, ready, release) -> None:
    with _preparation_lock(Path(root), "rave", timeout=5):
        ready.set()
        release.wait(10)


def _hold_environment_use(root: str, ready, release) -> None:
    with backend_environment_use(Path(root), "rave", timeout=5):
        ready.set()
        release.wait(10)


def _launch_leased_orphan(root: str, module_root: str, worker_pid) -> None:
    lock = Path(root) / ".rave.use.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_bytes(b"\0")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = module_root
    process = subprocess.Popen(
        [sys.executable, "-c", backend_worker_lease_bootstrap(), str(lock)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", env=environment,
    )
    assert process.stdout is not None
    ready = json.loads(process.stdout.readline())
    assert ready == {"type": "environment_lease_ready"}
    worker_pid.send(process.pid)
    worker_pid.close()
    os._exit(0)


def test_prepare_command_does_not_require_retained_wheel():
    from arrietty.cli import build_parser

    args = build_parser().parse_args(["environments", "prepare", "--backend", "rave"])
    assert args.environment_command == "prepare"
    assert args.backend == "rave"
    assert args.installer is None
    assert not hasattr(args, "wheel")


def _fake_preparation_install(
    calls: list[tuple[str, str, str | None]], wheel_sha256: str,
):
    def install(backend, *, wheel, root, installer, config_file, **_callbacks):
        directory = Path(root) / backend
        python = environment_python(directory)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"python")
        config = str(Path(config_file).resolve()) if config_file is not None else None
        metadata = {
            "backend": backend,
            "extra": backend,
            "package_name": "arrietty",
            "package_version": __version__,
            "wheel": Path(wheel).name,
            "wheel_sha256": wheel_sha256,
            "wheel_payload_sha256": wheel_sha256,
            "installer": installer,
            "config_file": config,
        }
        (directory / METADATA_NAME).write_text(json.dumps(metadata), encoding="utf-8")
        calls.append((backend, installer, config))
        return BackendEnvironment(
            backend, backend, directory, python, __version__, True
        )

    return install


def test_unresolved_automatic_policy_fails_before_filesystem_or_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from arrietty import backend_install_policy as policies

    registry = dict(policies.BACKEND_INSTALL_POLICIES)
    registry["tria"] = replace(
        registry["tria"], installer=None, profile=None,
        profile_sha256=None, policy_kind="unresolved",
    )
    monkeypatch.setattr(policies, "BACKEND_INSTALL_POLICIES", registry)
    root = tmp_path / "backends"
    acquired: list[bool] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: acquired.append(True),
    )

    with pytest.raises(ValueError, match="tria.*no resolved"):
        ensure_backend_environment("tria", root=root)

    assert acquired == []
    assert not root.exists()


def test_pre_cancelled_prepare_does_not_acquire_artifact_or_create_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "backends"
    acquired: list[bool] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: acquired.append(True),
    )
    with pytest.raises(OwnedProcessCancelled):
        ensure_backend_environment(
            "textune", root=root, cancel_requested=lambda: True,
        )
    assert acquired == []
    assert not root.exists()


def test_automatic_pip_policy_is_bound_and_reused_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )

    first = ensure_backend_environment("textune", root=tmp_path / "envs")
    second = ensure_backend_environment("textune", root=tmp_path / "envs")
    metadata = json.loads((first.root / METADATA_NAME).read_text(encoding="utf-8"))

    assert second.root == first.root
    assert calls == [("textune", "pip", None)]
    assert metadata["automatic_policy"]["installer"] == "pip"
    assert metadata["automatic_policy"]["installer_version"] is None
    assert metadata["automatic_policy"]["wheel_payload_sha256"] == wheel_sha256
    assert metadata["automatic_policy_sha256"] == _automatic_policy_binding(
        select_backend_install_policy("textune"), wheel_sha256,
    )["sha256"]


def test_automatic_uv_policy_passes_verified_profile_and_binds_uv_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )

    result = ensure_backend_environment("rave", root=tmp_path / "envs")
    metadata = json.loads((result.root / METADATA_NAME).read_text(encoding="utf-8"))

    assert calls[0][0:2] == ("rave", "uv")
    assert calls[0][2] is not None and calls[0][2].endswith("torch-cu128-uv.toml")
    assert metadata["automatic_policy"]["profile_sha256"] == (
        "875b73449899eecfa3f0e62e2f22b511e0b7789e157f8dad395deca7a39435b4"
    )
    assert metadata["automatic_policy"]["installer_version"] == "0.12.13"


def test_flash_preparation_passes_worker_version_on_install_and_repair(tmp_path, monkeypatch):
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    versions = []
    fake = _fake_preparation_install([], hashlib.sha256(wheel.read_bytes()).hexdigest())

    def install(backend, **kwargs):
        versions.append(kwargs["python_version"])
        return fake(backend, **kwargs)

    monkeypatch.setattr("arrietty.backend_install_artifact.acquire_backend_install_artifact",
                        lambda **kwargs: wheel)
    monkeypatch.setattr("arrietty.backend_preparation.install_backend_environment", install)
    root = tmp_path / "envs"
    result = ensure_backend_environment("acemusic_flash", root=root)
    path = result.root / METADATA_NAME
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["automatic_policy"]["python_version"] == "3.12"
    ensure_backend_environment("acemusic_flash", root=root)
    assert versions == ["3.12"]
    metadata["automatic_policy_sha256"] = "0" * 64
    path.write_text(json.dumps(metadata), encoding="utf-8")
    ensure_backend_environment("acemusic_flash", root=root)
    assert versions == ["3.12", "3.12"]


def test_changed_automatic_policy_identity_forces_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )

    first = ensure_backend_environment("textune", root=tmp_path / "envs")
    metadata_path = first.root / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["automatic_policy_sha256"] = "f" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    ensure_backend_environment("textune", root=tmp_path / "envs")

    assert calls == [("textune", "pip", None), ("textune", "pip", None)]


@pytest.mark.parametrize(("backend", "legacy_profile", "blackwell_profile"), [
    ("acestep", "acestep-torch27-cu126", "acestep-torch27-cu128"),
    ("moonbeam", "moonbeam-torch26-cu124", "torch-cu128"),
    ("mlp_singer", "mlp-singer-torch26-cu126", "torch-cu128"),
])
def test_public_prepare_selects_blackwell_profile_and_repairs_legacy_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
    backend: str, legacy_profile: str, blackwell_profile: str,
) -> None:
    from types import SimpleNamespace
    from arrietty import backend_install_policy as policies
    from arrietty.cli import _dispatch, build_parser

    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    root = tmp_path / "envs"
    calls: list[tuple[str, str, str | None]] = []
    capability = "8.9\n"
    monkeypatch.setattr(policies, "_host_requires_cuda128", _host_requires_cuda128)
    monkeypatch.setattr(
        policies.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=capability),
    )
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact", lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )
    args = build_parser().parse_args([
        "environments", "prepare", "--backend", backend, "--root", str(root),
    ])
    _host_requires_cuda128.cache_clear()
    try:
        assert _dispatch(args) == 0
        assert calls[-1][2].endswith(f"{legacy_profile}-uv.toml")
        legacy_metadata = json.loads((root / backend / METADATA_NAME).read_text())
        assert validate_prepared_backend_environment(backend, root=root).valid

        # A process on a new host sees a new capability; the old environment
        # must fail identity validation before it can be used for inference.
        capability = "12.0\n"
        _host_requires_cuda128.cache_clear()
        with pytest.raises(PreparedEnvironmentIdentityError, match="stale automatic"):
            validate_prepared_backend_environment(backend, root=root)
        assert _dispatch(args) == 0
        assert calls[-1][2].endswith(f"{blackwell_profile}-uv.toml")
        assert len(calls) == 2
        assert validate_prepared_backend_environment(backend, root=root).valid
        metadata = json.loads((root / backend / METADATA_NAME).read_text())
        assert metadata["automatic_policy"]["profile"] == blackwell_profile
        assert metadata["automatic_policy_sha256"] != legacy_metadata["automatic_policy_sha256"]
        assert _dispatch(args) == 0
        assert len(calls) == 2
        assert capsys.readouterr().err == ""
    finally:
        _host_requires_cuda128.cache_clear()


def test_unsupported_blackwell_profile_fails_before_artifact_and_filesystem_changes(tmp_path, monkeypatch):
    from dataclasses import replace
    from arrietty import backend_install_policy as policies

    registry = dict(policies.BACKEND_INSTALL_POLICIES)
    registry["moonbeam"] = replace(registry["moonbeam"], profile="unsupported-test-profile")
    monkeypatch.setattr(policies, "BACKEND_INSTALL_POLICIES", registry)
    monkeypatch.setattr(policies, "BLACKWELL_UNSUPPORTED_PROFILES", frozenset({"unsupported-test-profile"}))
    monkeypatch.setattr(policies, "_host_requires_cuda128", lambda: True)
    acquired = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: acquired.append(True),
    )
    root = tmp_path / "envs"
    with pytest.raises(ValueError, match="Blackwell"):
        ensure_backend_environment("moonbeam", root=root)
    assert acquired == []
    assert not root.exists()


@pytest.mark.parametrize("backend", ["moonbeam", "mlp_singer"])
def test_blackwell_preserves_explicit_expert_configuration(tmp_path, monkeypatch, backend):
    def unexpected_probe():
        pytest.fail("Expert installation must not select an automatic host policy")

    monkeypatch.setattr("arrietty.backend_install_policy._host_requires_cuda128", unexpected_probe)
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    config = tmp_path / "expert-uv.toml"
    config.write_text('constraint-dependencies = ["torch==2.6.0"]\n')
    calls = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact", lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )
    result = ensure_backend_environment(
        backend, root=tmp_path / "envs", installer="uv", config_file=config,
    )
    assert calls == [(backend, "uv", str(config.resolve()))]
    assert validate_prepared_backend_environment(backend, root=tmp_path / "envs").valid
    assert "automatic_policy" not in json.loads((result.root / METADATA_NAME).read_text())


def test_fresh_install_interrupted_before_policy_binding_is_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arrietty.backend_preparation as preparation

    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        preparation,
        "install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )
    bind = preparation._bind_automatic_policy

    def interrupted(directory: Path, binding: dict[str, object]) -> None:
        raise RuntimeError("interrupted policy binding")

    monkeypatch.setattr(preparation, "_bind_automatic_policy", interrupted)
    with pytest.raises(RuntimeError, match="interrupted policy binding"):
        ensure_backend_environment("textune", root=tmp_path / "envs")

    committed = tmp_path / "envs" / "textune" / METADATA_NAME
    assert committed.is_file()
    assert "automatic_policy_sha256" not in json.loads(committed.read_text(encoding="utf-8"))

    monkeypatch.setattr(preparation, "_bind_automatic_policy", bind)
    result = ensure_backend_environment("textune", root=tmp_path / "envs")
    repaired = json.loads((result.root / METADATA_NAME).read_text(encoding="utf-8"))
    assert len(calls) == 2
    assert repaired["automatic_policy_sha256"]


def test_explicit_pip_keeps_legacy_path_for_unresolved_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.install_backend_environment",
        _fake_preparation_install(calls, wheel_sha256),
    )

    result = ensure_backend_environment(
        "acestep", root=tmp_path / "envs", installer="pip"
    )
    metadata = json.loads((result.root / METADATA_NAME).read_text(encoding="utf-8"))

    assert calls == [("acestep", "pip", None)]
    assert "automatic_policy" not in metadata


def test_exact_expert_environment_validates_current_wheel_without_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    directory = _environment_tree(root, "acestep", wheel_sha256)
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )

    result = validate_prepared_backend_environment("acestep", root=root)

    assert result.root == directory
    assert "automatic_policy" not in json.loads(
        (directory / METADATA_NAME).read_text(encoding="utf-8")
    )


def test_expert_environment_rejects_different_installed_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"current-wheel")
    _environment_tree(root, "acestep", "0" * 64)
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )

    with pytest.raises(PreparedEnvironmentIdentityError, match="cannot prove the current wheel payload identity"):
        validate_prepared_backend_environment("acestep", root=root)


def test_automatic_environment_validation_rejects_stale_policy_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    wheel = tmp_path / "arrietty.whl"
    wheel.write_bytes(b"wheel")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    directory = _environment_tree(root, "textune", wheel_sha256)
    policy = select_backend_install_policy("textune")
    binding = _automatic_policy_binding(policy, wheel_sha256)
    metadata_path = directory / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["wheel_payload_sha256"] = wheel_sha256
    metadata["automatic_policy"] = binding["identity"]
    metadata["automatic_policy_sha256"] = binding["sha256"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )

    assert validate_prepared_backend_environment("textune", root=root).root == directory

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["automatic_policy_sha256"] = "f" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(PreparedEnvironmentIdentityError, match="stale automatic"):
        validate_prepared_backend_environment("textune", root=root)


def test_expert_environment_reuses_equal_payload_after_archive_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    original = tmp_path / "original.whl"
    rebuilt = tmp_path / "rebuilt.whl"
    original.write_bytes(b"original archive")
    rebuilt.write_bytes(b"different archive encoding")
    directory = _environment_tree(
        root, "acestep", hashlib.sha256(original.read_bytes()).hexdigest()
    )
    metadata_path = directory / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["wheel_payload_sha256"] = "a" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: rebuilt,
    )
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.wheel_payload_sha256",
        lambda path: "a" * 64,
    )

    assert validate_prepared_backend_environment("acestep", root=root).root == directory


def test_automatic_environment_reuses_equal_payload_after_archive_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    rebuilt = tmp_path / "rebuilt.whl"
    rebuilt.write_bytes(b"different archive encoding")
    directory = _environment_tree(root, "textune", "1" * 64)
    policy = select_backend_install_policy("textune")
    binding = _automatic_policy_binding(policy, "a" * 64)
    metadata_path = directory / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["wheel_payload_sha256"] = "a" * 64
    metadata["automatic_policy"] = binding["identity"]
    metadata["automatic_policy_sha256"] = binding["sha256"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: rebuilt,
    )
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.wheel_payload_sha256",
        lambda path: "a" * 64,
    )

    assert validate_prepared_backend_environment("textune", root=root).root == directory


def test_legacy_environment_rejects_changed_archive_without_payload_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    rebuilt = tmp_path / "rebuilt.whl"
    rebuilt.write_bytes(b"rebuilt")
    _environment_tree(root, "acestep", "1" * 64)
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: rebuilt,
    )

    with pytest.raises(PreparedEnvironmentIdentityError, match="cannot prove"):
        validate_prepared_backend_environment("acestep", root=root)


def test_legacy_automatic_environment_requires_complete_old_policy_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    wheel = tmp_path / "original.whl"
    wheel.write_bytes(b"original")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    directory = _environment_tree(root, "textune", wheel_sha256)
    binding = _legacy_automatic_policy_binding(
        select_backend_install_policy("textune"), wheel_sha256
    )
    metadata_path = directory / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["automatic_policy"] = binding["identity"]
    metadata["automatic_policy_sha256"] = binding["sha256"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )

    assert validate_prepared_backend_environment("textune", root=root).root == directory
    metadata["automatic_policy"]["python_version"] = "0.0.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(PreparedEnvironmentIdentityError, match="stale legacy automatic"):
        validate_prepared_backend_environment("textune", root=root)


def test_environment_rejects_different_verified_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "envs"
    wheel = tmp_path / "current.whl"
    wheel.write_bytes(b"current")
    directory = _environment_tree(root, "acestep", "1" * 64)
    metadata_path = directory / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["wheel_payload_sha256"] = "a" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.acquire_backend_install_artifact",
        lambda **kwargs: wheel,
    )
    monkeypatch.setattr(
        "arrietty.backend_install_artifact.wheel_payload_sha256",
        lambda path: "b" * 64,
    )

    with pytest.raises(PreparedEnvironmentIdentityError, match="different Arrietty payload"):
        validate_prepared_backend_environment("acestep", root=root)


def test_unknown_backend_cannot_create_lock_outside_root(tmp_path: Path):
    root = tmp_path / "backends"
    with pytest.raises(ValueError, match="Unknown backend"):
        with _preparation_lock(root, "../outside", timeout=0):
            pytest.fail("Invalid backend acquired a lock")
    assert not root.exists()
    assert not (tmp_path / "outside.prepare.lock").exists()


def test_competing_preparation_cannot_steal_lock(tmp_path: Path):
    with _preparation_lock(tmp_path, "rave", timeout=0):
        with pytest.raises(TimeoutError):
            with _preparation_lock(tmp_path, "rave", timeout=0):
                pytest.fail("Competing preparation acquired the lock")
    assert (tmp_path / ".rave.prepare.lock").is_file()


def test_failed_preparation_releases_owned_lock(tmp_path: Path):
    with pytest.raises(RuntimeError, match="installation failed"):
        with _preparation_lock(tmp_path, "rave", timeout=0):
            raise RuntimeError("installation failed")
    with _preparation_lock(tmp_path, "rave", timeout=0):
        assert (tmp_path / ".rave.prepare.lock").exists()


@pytest.mark.parametrize("terminate", [False, True])
def test_child_exit_or_death_releases_os_lock(tmp_path: Path, terminate: bool):
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    child = context.Process(
        target=_hold_preparation_lock, args=(str(tmp_path), ready, release),
    )
    child.start()
    try:
        assert ready.wait(10), "child did not acquire the preparation lock"
        with pytest.raises(TimeoutError):
            with _preparation_lock(tmp_path, "rave", timeout=0.05):
                pytest.fail("parent acquired a child-owned lock")
        if terminate:
            child.terminate()
        else:
            release.set()
        child.join(10)
        assert not child.is_alive()
        if terminate:
            assert child.exitcode not in (None, 0)
        else:
            assert child.exitcode == 0
        with _preparation_lock(tmp_path, "rave", timeout=1):
            assert (tmp_path / ".rave.prepare.lock").is_file()
    finally:
        if child.is_alive():
            child.terminate()
            child.join(10)


def test_competing_process_waits_until_timeout(tmp_path: Path):
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    child = context.Process(
        target=_hold_preparation_lock, args=(str(tmp_path), ready, release),
    )
    child.start()
    try:
        assert ready.wait(10)
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="already active"):
            with _preparation_lock(tmp_path, "rave", timeout=0.25):
                pytest.fail("competing process acquired the lock")
        assert time.monotonic() - started >= 0.2
    finally:
        release.set()
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(10)


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf")])
def test_invalid_timeout_cannot_create_lock(tmp_path: Path, timeout: float):
    with pytest.raises(ValueError, match="timeout"):
        with _preparation_lock(tmp_path, "rave", timeout=timeout):
            pytest.fail("Invalid timeout acquired a lock")
    assert not (tmp_path / ".rave.prepare.lock").exists()


def _environment_tree(root: Path, backend: str, wheel_sha: str = "0" * 64) -> Path:
    directory = root / backend
    python = environment_python(directory)
    python.parent.mkdir(parents=True)
    python.write_bytes(b"python")
    metadata = {
        "backend": backend, "extra": backend, "package_name": "arrietty",
        "package_version": __version__, "wheel": "arrietty.whl",
        "wheel_sha256": wheel_sha, "installer": "pip", "config_file": None,
    }
    (directory / METADATA_NAME).write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "payload.txt").write_text("old", encoding="utf-8")
    return directory


def test_environment_use_lease_excludes_replacement(tmp_path: Path):
    with backend_environment_use(tmp_path, "rave", timeout=0):
        with pytest.raises(TimeoutError, match="in use"):
            with _environment_replacement_lock(tmp_path, "rave", timeout=0):
                pytest.fail("replacement acquired an active environment")
    with _environment_replacement_lock(tmp_path, "rave", timeout=0):
        assert (tmp_path / ".rave.use.lock").is_file()


def test_concurrent_workers_share_environment_lease(tmp_path: Path):
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    child = context.Process(target=_hold_environment_use, args=(str(tmp_path), ready, release))
    child.start()
    try:
        assert ready.wait(10)
        with backend_environment_use(tmp_path, "rave", timeout=1):
            with pytest.raises(TimeoutError, match="in use"):
                with _environment_replacement_lock(tmp_path, "rave", timeout=0):
                    pytest.fail("replacement overlapped shared worker leases")
    finally:
        release.set()
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(10)


def test_orphaned_worker_retains_lease_until_worker_exit(tmp_path: Path):
    module_root = tmp_path / "module"
    package = module_root / "arrietty"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "backend_worker.py").write_text(
        "import time\ntime.sleep(30)\n", encoding="utf-8",
    )
    context = multiprocessing.get_context("spawn")
    worker_pid, child_pid = context.Pipe(duplex=False)
    parent = context.Process(
        target=_launch_leased_orphan, args=(str(tmp_path), str(module_root), child_pid),
    )
    parent.start()
    child_pid.close()
    assert worker_pid.poll(10)
    pid = worker_pid.recv()
    worker_pid.close()
    parent.join(10)
    assert parent.exitcode == 0
    try:
        with pytest.raises(TimeoutError, match="in use"):
            with _environment_replacement_lock(tmp_path, "rave", timeout=0.1):
                pytest.fail("repair overlapped an orphaned backend worker")
    finally:
        os.kill(pid, signal.SIGTERM)
    with _environment_replacement_lock(tmp_path, "rave", timeout=5):
        assert (tmp_path / ".rave.use.lock").is_file()


def test_stale_environment_is_replaced_at_permanent_path(tmp_path: Path, monkeypatch):
    old = _environment_tree(tmp_path, "rave")
    wheel = tmp_path / "candidate.whl"
    wheel.write_bytes(b"wheel")
    wanted = hashlib.sha256(wheel.read_bytes()).hexdigest()

    def install(backend, *, wheel, root, installer, config_file, progress=None, cancel_requested=None):
        assert progress is None and cancel_requested is None
        directory = _environment_tree(Path(root), backend, wanted)
        (directory / "payload.txt").write_text("new", encoding="utf-8")
        python = environment_python(directory)
        return BackendEnvironment(backend, backend, directory, python, __version__, True)

    monkeypatch.setattr("arrietty.backend_preparation.install_backend_environment", install)
    result = _replace_backend_environment(
        "rave", base=tmp_path, wheel=wheel, wheel_sha256=wanted,
        installer="pip", config_file=None,
    )
    assert result.root == old
    assert (old / "payload.txt").read_text() == "new"
    assert not (tmp_path / ".rave.replace-old").exists()
    assert not (tmp_path / ".rave.replace.json").exists()


def test_failed_replacement_restores_original_bytes(tmp_path: Path, monkeypatch):
    old = _environment_tree(tmp_path, "rave")
    before = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    wheel = tmp_path / "candidate.whl"
    wheel.write_bytes(b"wheel")

    def fail(backend, *, wheel, root, installer, config_file, progress=None, cancel_requested=None):
        assert progress is None and cancel_requested is None
        # The real fresh installer removes its nonce-owned partial canonical
        # tree before propagating an ordinary installation failure.
        assert not (Path(root) / backend).exists()
        raise RuntimeError("installation failed")

    monkeypatch.setattr("arrietty.backend_preparation.install_backend_environment", fail)
    with pytest.raises(RuntimeError, match="installation failed"):
        _replace_backend_environment(
            "rave", base=tmp_path, wheel=wheel,
            wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
            installer="pip", config_file=None,
        )
    after = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    assert after == before
    assert not (tmp_path / ".rave.replace-old").exists()
    assert not (tmp_path / ".rave.replace.json").exists()


def test_crash_after_old_move_recovers_only_nonce_bound_backup(tmp_path: Path):
    old = _environment_tree(tmp_path, "rave")
    metadata_sha = hashlib.sha256((old / METADATA_NAME).read_bytes()).hexdigest()
    old_identity = old.stat(follow_symlinks=False)
    nonce = "1" * 32
    canonical = tmp_path / "rave"
    backup = tmp_path / ".rave.replace-old"
    journal = tmp_path / ".rave.replace.json"
    transaction = {
        "format_version": 2, "backend": "rave", "base": str(tmp_path.resolve()),
        "canonical": str(canonical), "backup": str(backup), "journal": str(journal),
        "nonce": nonce, "phase": "old_moved", "old_metadata_sha256": metadata_sha,
        "quarantine": str(tmp_path / f".rave.replace-old-{nonce}.quarantine"),
        "old_root_device": int(old_identity.st_dev), "old_root_inode": int(old_identity.st_ino),
        "requested_wheel_sha256": "2" * 64, "requested_installer": "pip",
        "requested_config_file": None, "requested_policy_sha256": None,
    }
    marker = {"format_version": 2, "backend": "rave", "nonce": nonce,
              "old_metadata_sha256": metadata_sha}
    (old / ".arrietty-replacement-owner.json").write_text(json.dumps(marker))
    old.rename(backup)
    _write_json_atomic(journal, transaction)
    _recover_replacement(tmp_path.resolve(), "rave")
    assert (canonical / "payload.txt").read_text() == "old"
    assert not backup.exists() and not journal.exists()


def test_crash_between_journal_and_marker_leaves_original_untouched(tmp_path: Path):
    old = _environment_tree(tmp_path, "rave")
    before = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    old_identity = old.stat(follow_symlinks=False)
    journal = tmp_path / ".rave.replace.json"
    transaction = {
        "format_version": 2, "backend": "rave", "base": str(tmp_path.resolve()),
        "canonical": str(old), "backup": str(tmp_path / ".rave.replace-old"),
        "journal": str(journal), "nonce": "1" * 32, "phase": "prepared",
        "quarantine": str(tmp_path / f".rave.replace-old-{'1' * 32}.quarantine"),
        "old_metadata_sha256": hashlib.sha256((old / METADATA_NAME).read_bytes()).hexdigest(),
        "old_root_device": int(old_identity.st_dev), "old_root_inode": int(old_identity.st_ino),
        "requested_wheel_sha256": "2" * 64, "requested_installer": "pip",
        "requested_config_file": None, "requested_policy_sha256": None,
    }
    _write_json_atomic(journal, transaction)
    _recover_replacement(tmp_path.resolve(), "rave")
    after = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    assert after == before and not journal.exists()


def test_committed_cleanup_preserves_recreated_unowned_backup(tmp_path: Path):
    old = _environment_tree(tmp_path, "rave")
    old_metadata_sha = hashlib.sha256((old / METADATA_NAME).read_bytes()).hexdigest()
    old_identity = old.stat(follow_symlinks=False)
    backup = tmp_path / ".rave.replace-old"
    old.rename(backup)
    wanted = "4" * 64
    _environment_tree(tmp_path, "rave", wanted)
    journal = tmp_path / ".rave.replace.json"
    transaction = {
        "format_version": 2, "backend": "rave", "base": str(tmp_path.resolve()),
        "canonical": str(tmp_path / "rave"), "backup": str(backup),
        "journal": str(journal), "nonce": "1" * 32, "phase": "committed",
        "quarantine": str(tmp_path / f".rave.replace-old-{'1' * 32}.quarantine"),
        "old_metadata_sha256": old_metadata_sha,
        "old_root_device": int(old_identity.st_dev), "old_root_inode": int(old_identity.st_ino),
        "requested_wheel_sha256": wanted, "requested_installer": "pip",
        "requested_config_file": None, "requested_policy_sha256": None,
    }
    _write_json_atomic(journal, transaction)
    shutil.rmtree(backup)
    backup.mkdir()
    (backup / "valuable").write_text("keep")
    with pytest.raises(RuntimeError, match="backup (identity differs|ownership cannot be proven)"):
        _recover_replacement(tmp_path.resolve(), "rave")
    assert (backup / "valuable").read_text() == "keep"
    assert journal.is_file()


def test_committed_cleanup_resumes_with_nonce_marker_retained(tmp_path: Path):
    old = _environment_tree(tmp_path, "rave")
    old_metadata_sha = hashlib.sha256((old / METADATA_NAME).read_bytes()).hexdigest()
    old_identity = old.stat(follow_symlinks=False)
    backup = tmp_path / ".rave.replace-old"
    old.rename(backup)
    wanted = "4" * 64
    _environment_tree(tmp_path, "rave", wanted)
    journal = tmp_path / ".rave.replace.json"
    nonce = "1" * 32
    transaction = {
        "format_version": 2, "backend": "rave", "base": str(tmp_path.resolve()),
        "canonical": str(tmp_path / "rave"), "backup": str(backup),
        "journal": str(journal), "nonce": nonce, "phase": "committed",
        "quarantine": str(tmp_path / f".rave.replace-old-{nonce}.quarantine"),
        "old_metadata_sha256": old_metadata_sha,
        "old_root_device": int(old_identity.st_dev), "old_root_inode": int(old_identity.st_ino),
        "requested_wheel_sha256": wanted, "requested_installer": "pip",
        "requested_config_file": None, "requested_policy_sha256": None,
    }
    marker = {"format_version": 2, "backend": "rave", "nonce": nonce,
              "old_metadata_sha256": old_metadata_sha}
    (backup / ".arrietty-replacement-owner.json").write_text(json.dumps(marker))
    _write_json_atomic(journal, transaction)
    (backup / METADATA_NAME).unlink()
    (backup / "payload.txt").unlink()
    _recover_replacement(tmp_path.resolve(), "rave")
    assert not backup.exists() and not journal.exists()


def test_committed_cleanup_preserves_tree_swapped_before_quarantine(tmp_path: Path, monkeypatch):
    old = _environment_tree(tmp_path, "rave")
    metadata_sha = hashlib.sha256((old / METADATA_NAME).read_bytes()).hexdigest()
    identity = old.stat(follow_symlinks=False)
    nonce = "1" * 32
    backup = tmp_path / ".rave.replace-old"
    old.rename(backup)
    wanted = "4" * 64
    _environment_tree(tmp_path, "rave", wanted)
    journal = tmp_path / ".rave.replace.json"
    transaction = {
        "format_version": 2, "backend": "rave", "base": str(tmp_path.resolve()),
        "canonical": str(tmp_path / "rave"), "backup": str(backup),
        "journal": str(journal), "nonce": nonce, "phase": "committed",
        "quarantine": str(tmp_path / f".rave.replace-old-{nonce}.quarantine"),
        "old_metadata_sha256": metadata_sha,
        "old_root_device": int(identity.st_dev), "old_root_inode": int(identity.st_ino),
        "requested_wheel_sha256": wanted, "requested_installer": "pip",
        "requested_config_file": None, "requested_policy_sha256": None,
    }
    marker = {"format_version": 2, "backend": "rave", "nonce": nonce,
              "old_metadata_sha256": metadata_sha}
    (backup / ".arrietty-replacement-owner.json").write_text(json.dumps(marker))
    _write_json_atomic(journal, transaction)
    displaced = tmp_path / ".owned-displaced"
    from arrietty.backend_environments import _rename_directory_noreplace as original

    def swap_then_quarantine(source, destination):
        source.rename(displaced)
        source.mkdir()
        (source / "valuable").write_text("keep")
        original(source, destination)

    monkeypatch.setattr("arrietty.backend_preparation._rename_directory_noreplace", swap_then_quarantine)
    with pytest.raises(RuntimeError, match="quarantine ownership cannot be proven"):
        _recover_replacement(tmp_path.resolve(), "rave")
    quarantine = Path(transaction["quarantine"])
    assert quarantine.joinpath("valuable").read_text() == "keep"
    assert displaced.joinpath(".arrietty-replacement-owner.json").is_file()


def test_unowned_replacement_backup_is_never_deleted(tmp_path: Path):
    backup = tmp_path / ".rave.replace-old"
    backup.mkdir()
    (backup / "valuable").write_text("keep")
    with pytest.raises(RuntimeError, match="Unowned"):
        _recover_replacement(tmp_path.resolve(), "rave")
    assert (backup / "valuable").read_text() == "keep"


def test_reparse_like_directory_resolution_is_refused(tmp_path: Path, monkeypatch):
    base = tmp_path.resolve()
    candidate = base / "rave"
    candidate.mkdir()
    outside = tmp_path.parent / "outside-rave"
    original_resolve = Path.resolve

    def resolve(path, strict=False):
        if path == candidate:
            return outside
        return original_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(RuntimeError, match="resolves outside"):
        _contained_plain_directory(candidate, base)
    assert candidate.is_dir()

