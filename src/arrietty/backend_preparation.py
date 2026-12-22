"""Shared preparation of an isolated backend environment."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import textwrap
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator

from arrietty.backend_environments import (
    METADATA_NAME,
    BackendEnvironment,
    backend_environment,
    default_environment_root,
    install_backend_environment,
    recover_backend_environment_install,
    _fsync_directory,
    _rename_directory_noreplace,
    _validate_no_reparse_directories,
)

if TYPE_CHECKING:
    from arrietty.backend_install_policy import BackendInstallPolicy


def _try_advisory_lock(descriptor: int) -> bool:
    """Acquire one persistent lock-file byte without blocking."""
    os.lseek(descriptor, 0, os.SEEK_SET)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
            return False
        raise
    return True


def _release_advisory_lock(descriptor: int) -> None:
    os.lseek(descriptor, 0, os.SEEK_SET)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)


def _try_environment_lock(descriptor: int, *, exclusive: bool) -> bool:
    """Acquire the environment-use byte, shared for runs and exclusive for repair."""
    os.lseek(descriptor, 0, os.SEEK_SET)
    if os.name != "nt":
        import fcntl

        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(descriptor, operation | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                return False
            raise
        return True

    # msvcrt.locking has no shared mode. LockFileEx supplies shared/exclusive
    # process locks; the backend child independently retains its own shared lock.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    overlapped = _Overlapped()
    flags = 0x1 | (0x2 if exclusive else 0)  # FAIL_IMMEDIATELY | EXCLUSIVE
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]
    kernel32.LockFileEx.restype = wintypes.BOOL
    ok = kernel32.LockFileEx(
        msvcrt.get_osfhandle(descriptor), flags, 0, 1, 0, ctypes.byref(overlapped),
    )
    if ok:
        return True
    error = ctypes.get_last_error()
    if error in {32, 33, 158}:  # sharing/lock violation, segment already unlocked
        return False
    raise ctypes.WinError(error)


def _release_environment_lock(descriptor: int) -> None:
    os.lseek(descriptor, 0, os.SEEK_SET)
    if os.name != "nt":
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    overlapped = _Overlapped()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.UnlockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    kernel32.UnlockFileEx.restype = wintypes.BOOL
    if not kernel32.UnlockFileEx(
        msvcrt.get_osfhandle(descriptor), 0, 1, 0, ctypes.byref(overlapped),
    ):
        raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def backend_environment_use(
    root: Path, backend: str, *, timeout: float = 600,
) -> Iterator[None]:
    """Keep one environment generation stable for a managed worker's lifetime."""
    from arrietty.model_backends.registry import all_backend_ids

    if backend not in all_backend_ids():
        raise ValueError(f"Unknown backend {backend!r}")
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("Environment-use lock timeout must be nonnegative")
    base = root.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    path = base / f".{backend}.use.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name != "nt" and os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        deadline = time.monotonic() + timeout
        while not _try_environment_lock(descriptor, exclusive=False):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Backend environment is being replaced: {backend}")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        try:
            yield
        finally:
            _release_environment_lock(descriptor)
    finally:
        os.close(descriptor)


def backend_worker_lease_bootstrap() -> str:
    """Return a stdlib-only worker bootstrap that leases before package import.

    The child receives the persistent use-lock path as argv[1]. Acquiring the
    lock before importing ``arrietty`` makes an abnormal parent exit safe too:
    either this reader wins and excludes repair, or repair wins and the child
    waits until the new canonical environment is complete.
    """
    return textwrap.dedent(
        r'''
        import ctypes
        import json
        import os
        import runpy
        import sys

        path = os.path.abspath(sys.argv[1])
        descriptor = os.open(path, os.O_RDWR)
        if os.name == "nt":
            import msvcrt
            from ctypes import wintypes

            class Overlapped(ctypes.Structure):
                _fields_ = [
                    ("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                    ("hEvent", wintypes.HANDLE),
                ]

            overlapped = Overlapped()
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.LockFileEx.argtypes = [
                wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                wintypes.DWORD, ctypes.POINTER(Overlapped),
            ]
            kernel32.LockFileEx.restype = wintypes.BOOL
            kernel32.UnlockFileEx.argtypes = [
                wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                ctypes.POINTER(Overlapped),
            ]
            kernel32.UnlockFileEx.restype = wintypes.BOOL
            if not kernel32.LockFileEx(
                msvcrt.get_osfhandle(descriptor), 0, 0, 1, 0, ctypes.byref(overlapped),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_SH)
        print(json.dumps({"type": "environment_lease_ready"}), flush=True)
        try:
            runpy.run_module("arrietty.backend_worker", run_name="__main__")
        finally:
            if os.name == "nt":
                if not kernel32.UnlockFileEx(
                    msvcrt.get_osfhandle(descriptor), 0, 1, 0, ctypes.byref(overlapped),
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
        '''
    )


@contextmanager
def _environment_replacement_lock(
    root: Path, backend: str, *, timeout: float,
    cancel_requested: Callable[[], bool] | None = None,
) -> Iterator[None]:
    """Exclude active workers while changing the canonical environment path."""
    path = root / f".{backend}.use.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name != "nt" and os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        deadline = time.monotonic() + timeout
        while not _try_environment_lock(descriptor, exclusive=True):
            if cancel_requested is not None and cancel_requested():
                from arrietty.owned_process import OwnedProcessCancelled

                raise OwnedProcessCancelled("Backend dependency installation was cancelled.")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Backend environment is in use: {backend}")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        try:
            yield
        finally:
            _release_environment_lock(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _preparation_lock(
    root: Path, backend: str, *, timeout: float,
    cancel_requested: Callable[[], bool] | None = None,
) -> Iterator[None]:
    # Validate before deriving a filesystem name.
    from arrietty.model_backends.registry import all_backend_ids

    if backend not in all_backend_ids():
        raise ValueError(f"Unknown backend {backend!r}")
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("Preparation lock timeout must be nonnegative")
    root.mkdir(parents=True, exist_ok=True)
    lock = root / f".{backend}.prepare.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        # Keep the lock file persistent so waiters retain the same identity.
        # Windows can lock beyond EOF, avoiding writes to another owner's byte.
        if os.name != "nt" and os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        deadline = time.monotonic() + timeout
        while not _try_advisory_lock(descriptor):
            if cancel_requested is not None and cancel_requested():
                from arrietty.owned_process import OwnedProcessCancelled

                raise OwnedProcessCancelled("Backend dependency installation was cancelled.")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Backend preparation is already active: {backend}")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        try:
            yield
        finally:
            _release_advisory_lock(descriptor)
    finally:
        os.close(descriptor)


_TRANSACTION_VERSION = 2
_TRANSACTION_MARKER = ".arrietty-replacement-owner.json"


class PreparedEnvironmentIdentityError(RuntimeError):
    """A prepared environment does not match the installed application."""


def _json_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Replacement identity file is not a plain file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_exclusive(path: Path, value: dict) -> None:
    """Create the ownership journal without replacing any pre-existing file."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _replacement_paths(base: Path, backend: str) -> tuple[Path, Path, Path]:
    return (
        base / backend,
        base / f".{backend}.replace-old",
        base / f".{backend}.replace.json",
    )


def _replacement_quarantine(base: Path, backend: str, nonce: str) -> Path:
    return base / f".{backend}.replace-old-{nonce}.quarantine"


def _contained_plain_directory(path: Path, base: Path, *, allow_missing: bool = False) -> None:
    if path.parent != base:
        raise RuntimeError(f"Replacement path escapes its environment root: {path}")
    if not path.exists():
        if allow_missing:
            return
        raise RuntimeError(f"Replacement path is missing: {path}")
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"Replacement path is not an owned plain directory: {path}")
    # On Windows, directory junctions/reparse points are not reported by
    # Path.is_symlink() on every supported Python. Resolution must remain the
    # exact direct child before any recursive deletion or rename.
    resolved = path.resolve(strict=True)
    if resolved != path or resolved.parent != base:
        raise RuntimeError(f"Replacement path resolves outside its owned location: {path}")


def _read_transaction(journal: Path, base: Path, backend: str) -> dict:
    try:
        value = json.loads(journal.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Backend replacement journal is unreadable: {journal}") from exc
    canonical, backup, expected_journal = _replacement_paths(base, backend)
    exact = {
        "format_version": _TRANSACTION_VERSION,
        "backend": backend,
        "base": str(base),
        "canonical": str(canonical),
        "backup": str(backup),
        "journal": str(expected_journal),
    }
    legacy_keys = set(exact) | {
        "nonce", "phase", "old_metadata_sha256", "requested_wheel_sha256",
        "requested_installer", "requested_config_file", "old_root_device", "old_root_inode",
        "quarantine",
    }
    policy_keys = legacy_keys | {"requested_policy_sha256"}
    expected_keys = policy_keys | {"requested_wheel_payload_sha256"}
    allowed_keys = {
        frozenset(legacy_keys), frozenset(policy_keys), frozenset(expected_keys),
    }
    if (not isinstance(value, dict) or frozenset(value) not in allowed_keys
            or any(value.get(key) != item for key, item in exact.items())):
        raise RuntimeError(f"Backend replacement journal does not belong to {backend}: {journal}")
    value.setdefault("requested_policy_sha256", None)
    value.setdefault("requested_wheel_payload_sha256", None)
    if value.get("phase") not in {"prepared", "old_moved", "committed"}:
        raise RuntimeError(f"Backend replacement journal has an invalid phase: {journal}")
    if (not isinstance(value.get("nonce"), str) or len(value["nonce"]) != 32
            or any(character not in "0123456789abcdef" for character in value["nonce"])):
        raise RuntimeError(f"Backend replacement journal has an invalid nonce: {journal}")
    for key in ("old_metadata_sha256", "requested_wheel_sha256"):
        if (not isinstance(value.get(key), str) or len(value[key]) != 64
                or any(character not in "0123456789abcdef" for character in value[key])):
            raise RuntimeError(f"Backend replacement journal has an invalid {key}: {journal}")
    if value.get("requested_installer") not in {"pip", "uv"}:
        raise RuntimeError(f"Backend replacement journal has an invalid installer: {journal}")
    requested_config = value.get("requested_config_file")
    if requested_config is not None and (
        not isinstance(requested_config, str) or not Path(requested_config).is_absolute()
    ):
        raise RuntimeError(f"Backend replacement journal has an invalid config path: {journal}")
    requested_policy = value.get("requested_policy_sha256")
    if requested_policy is not None and (
        not isinstance(requested_policy, str) or len(requested_policy) != 64
        or any(character not in "0123456789abcdef" for character in requested_policy)
    ):
        raise RuntimeError(f"Backend replacement journal has an invalid policy identity: {journal}")
    requested_payload = value.get("requested_wheel_payload_sha256")
    if requested_payload is not None and (
        not isinstance(requested_payload, str) or len(requested_payload) != 64
        or any(character not in "0123456789abcdef" for character in requested_payload)
    ):
        raise RuntimeError(f"Backend replacement journal has an invalid wheel payload identity: {journal}")
    for key in ("old_root_device", "old_root_inode"):
        item = value.get(key)
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise RuntimeError(f"Backend replacement journal has an invalid {key}: {journal}")
    if value["old_root_inode"] == 0:
        raise RuntimeError(f"Backend replacement filesystem has no stable directory identity: {journal}")
    if value.get("quarantine") != str(_replacement_quarantine(base, backend, value["nonce"])):
        raise RuntimeError(f"Backend replacement journal has an invalid quarantine path: {journal}")
    return value


def _directory_identity_matches(directory: Path, transaction: dict) -> bool:
    try:
        stat = directory.stat(follow_symlinks=False)
    except OSError:
        return False
    return (
        int(stat.st_dev) == transaction["old_root_device"]
        and int(stat.st_ino) == transaction["old_root_inode"]
    )


def _marker_matches(directory: Path, transaction: dict) -> bool:
    marker = directory / _TRANSACTION_MARKER
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return value == {
        "format_version": _TRANSACTION_VERSION,
        "backend": transaction["backend"],
        "nonce": transaction["nonce"],
        "old_metadata_sha256": transaction["old_metadata_sha256"],
    }


def _remove_committed_backup(backup: Path, base: Path, transaction: dict) -> None:
    """Remove an owned old tree while retaining its nonce marker until last."""
    _contained_plain_directory(backup, base)
    if not _directory_identity_matches(backup, transaction):
        raise RuntimeError(f"Backend replacement backup identity differs: {backup}")
    if not _marker_matches(backup, transaction):
        raise RuntimeError(f"Backend replacement backup ownership cannot be proven: {backup}")
    metadata = backup / METADATA_NAME
    if metadata.exists() and (
        metadata.is_symlink() or not metadata.is_file()
        or _json_sha256(metadata) != transaction["old_metadata_sha256"]
    ):
        raise RuntimeError(f"Backend replacement backup fingerprint differs: {backup}")
    quarantine = Path(transaction["quarantine"])
    if backup != quarantine:
        if quarantine.exists():
            raise RuntimeError(f"Backend replacement quarantine requires inspection: {quarantine}")
        _rename_directory_noreplace(backup, quarantine)
        _fsync_directory(base)
    if (not _directory_identity_matches(quarantine, transaction)
            or not _marker_matches(quarantine, transaction)):
        raise RuntimeError(f"Backend replacement quarantine ownership cannot be proven; preserved at: {quarantine}")
    marker = quarantine / _TRANSACTION_MARKER
    metadata = quarantine / METADATA_NAME
    if metadata.exists() and (
        metadata.is_symlink() or not metadata.is_file()
        or _json_sha256(metadata) != transaction["old_metadata_sha256"]
    ):
        raise RuntimeError(f"Backend replacement quarantine fingerprint differs; preserved at: {quarantine}")
    _validate_no_reparse_directories(quarantine)
    for child in list(quarantine.iterdir()):
        if child == marker:
            continue
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            shutil.rmtree(child)
    marker.unlink()
    quarantine.rmdir()
    _fsync_directory(base)


def _metadata_matches_request(
    directory: Path, *, backend: str, installer: str,
    config_file: Path | None, wheel_sha256: str | None = None,
    wheel_payload_sha256: str | None = None, policy_sha256: str | None = None,
) -> bool:
    metadata_path = directory / METADATA_NAME
    if metadata_path.is_symlink() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    environment = backend_environment(backend, root=directory.parent)
    return bool(
        environment is not None and environment.valid
        and (wheel_sha256 is None or metadata.get("wheel_sha256") == wheel_sha256)
        and (
            wheel_payload_sha256 is None
            or metadata.get("wheel_payload_sha256") == wheel_payload_sha256
        )
        and metadata.get("installer") == installer
        and metadata.get("config_file") == (str(config_file) if config_file is not None else None)
        and (
            policy_sha256 is None
            or metadata.get("automatic_policy_sha256") == policy_sha256
        )
    )


def _automatic_policy_binding(
    policy: BackendInstallPolicy, wheel_payload_sha256: str,
) -> dict[str, object]:
    from arrietty.backend_install_policy import policy_identity
    from arrietty.backend_installer import EXPECTED_UV_VERSION

    identity = policy_identity(policy)
    binding = {
        **identity,
        "installer_version": EXPECTED_UV_VERSION if identity["installer"] == "uv" else None,
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": policy.python_version or platform.python_version(),
        "wheel_payload_sha256": wheel_payload_sha256,
    }
    encoded = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "identity": binding,
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _legacy_automatic_policy_binding(
    policy: BackendInstallPolicy, wheel_sha256: str,
) -> dict[str, object]:
    from arrietty.backend_install_policy import policy_identity
    from arrietty.backend_installer import EXPECTED_UV_VERSION

    identity = policy_identity(policy)
    binding = {
        **identity,
        "installer_version": EXPECTED_UV_VERSION if identity["installer"] == "uv" else None,
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": policy.python_version or platform.python_version(),
        "wheel_sha256": wheel_sha256,
    }
    encoded = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"identity": binding, "sha256": hashlib.sha256(encoded).hexdigest()}


def _bind_automatic_policy(directory: Path, binding: dict[str, object]) -> None:
    metadata_path = directory / METADATA_NAME
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise RuntimeError(f"Backend environment metadata is not a plain file: {metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Backend environment metadata is unreadable: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise RuntimeError(f"Backend environment metadata is not an object: {metadata_path}")
    metadata["automatic_policy"] = binding["identity"]
    metadata["automatic_policy_sha256"] = binding["sha256"]
    _write_json_atomic(metadata_path, metadata)


def validate_prepared_backend_environment(
    backend: str, *, root: str | Path | None = None,
) -> BackendEnvironment:
    """Validate an environment against the exact installed wheel and policy."""
    from arrietty.backend_install_artifact import (
        acquire_backend_install_artifact,
        wheel_payload_sha256,
    )

    base = Path(root).expanduser().resolve() if root else default_environment_root()
    environment = backend_environment(backend, root=base)
    if environment is None:
        raise PreparedEnvironmentIdentityError(
            f"Backend environment for {backend!r} is not installed"
        )
    if not environment.valid:
        raise PreparedEnvironmentIdentityError(
            f"Backend environment for {backend!r} is unusable: {environment.error}"
        )
    metadata_path = environment.root / METADATA_NAME
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise PreparedEnvironmentIdentityError(
            f"Backend environment metadata is not a plain file: {metadata_path}"
        )
    try:
        environment_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreparedEnvironmentIdentityError(
            f"Backend environment metadata is unreadable: {metadata_path}"
        ) from exc
    if not isinstance(environment_metadata, dict):
        raise PreparedEnvironmentIdentityError(
            f"Backend environment metadata is not an object: {metadata_path}"
        )

    wheel = acquire_backend_install_artifact(cache_root=base / ".artifacts")
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    wheel_payload_identity = wheel_payload_sha256(wheel)
    recorded_payload = environment_metadata.get("wheel_payload_sha256")
    has_automatic_identity = "automatic_policy" in environment_metadata
    has_automatic_sha256 = "automatic_policy_sha256" in environment_metadata
    if has_automatic_identity != has_automatic_sha256:
        raise PreparedEnvironmentIdentityError(
            f"Backend environment for {backend!r} has incomplete automatic policy metadata"
        )
    automatic_sha256 = environment_metadata.get("automatic_policy_sha256")
    if recorded_payload is None:
        if environment_metadata.get("wheel_sha256") != wheel_sha256:
            raise PreparedEnvironmentIdentityError(
                f"Backend environment for {backend!r} has legacy metadata that cannot prove "
                "the current wheel payload identity"
            )
        if not has_automatic_sha256:
            installer = environment_metadata.get("installer")
            config_value = environment_metadata.get("config_file")
            config_path = Path(config_value) if isinstance(config_value, str) else None
            if installer not in {"pip", "uv"} or (
                config_value is not None and not isinstance(config_value, str)
            ) or not _metadata_matches_request(
                environment.root, backend=backend, installer=installer,
                config_file=config_path, wheel_sha256=wheel_sha256,
            ):
                raise PreparedEnvironmentIdentityError(
                    f"Backend environment for {backend!r} has invalid legacy expert metadata"
                )
            return environment
        from arrietty.backend_install_policy import (
            resolve_profile_path,
            select_backend_install_policy,
        )

        legacy_policy = select_backend_install_policy(backend)
        legacy_profile = resolve_profile_path(legacy_policy)
        legacy_binding = _legacy_automatic_policy_binding(legacy_policy, wheel_sha256)
        if (
            automatic_sha256 != legacy_binding["sha256"]
            or environment_metadata.get("automatic_policy") != legacy_binding["identity"]
            or not _metadata_matches_request(
                environment.root, backend=backend, installer=str(legacy_policy.installer),
                config_file=legacy_profile, wheel_sha256=wheel_sha256,
                policy_sha256=str(legacy_binding["sha256"]),
            )
        ):
            raise PreparedEnvironmentIdentityError(
                f"Backend environment for {backend!r} has a stale legacy automatic install policy"
            )
        return environment
    if recorded_payload != wheel_payload_identity:
        raise PreparedEnvironmentIdentityError(
            f"Backend environment for {backend!r} was built from a different Arrietty payload"
        )
    if not has_automatic_sha256:
        installer = environment_metadata.get("installer")
        config_value = environment_metadata.get("config_file")
        if installer not in {"pip", "uv"} or (
            config_value is not None and not isinstance(config_value, str)
        ):
            raise PreparedEnvironmentIdentityError(
                f"Backend environment for {backend!r} has invalid expert install metadata"
            )
        config_path = Path(config_value) if config_value is not None else None
        if not _metadata_matches_request(
            environment.root,
            backend=backend,
            installer=installer,
            config_file=config_path,
            wheel_payload_sha256=wheel_payload_identity,
        ):
            raise PreparedEnvironmentIdentityError(
                f"Backend environment for {backend!r} does not match its expert install metadata"
            )
        return environment

    from arrietty.backend_install_policy import (
        resolve_profile_path,
        select_backend_install_policy,
    )

    policy = select_backend_install_policy(backend)
    profile = resolve_profile_path(policy)
    binding = _automatic_policy_binding(policy, wheel_payload_identity)
    if (
        automatic_sha256 != binding["sha256"]
        or environment_metadata.get("automatic_policy") != binding["identity"]
        or not _metadata_matches_request(
            environment.root,
            backend=backend,
            installer=str(policy.installer),
            config_file=profile,
            wheel_payload_sha256=wheel_payload_identity,
            policy_sha256=str(binding["sha256"]),
        )
    ):
        raise PreparedEnvironmentIdentityError(
            f"Backend environment for {backend!r} has a stale automatic install policy"
        )
    return environment


def _recover_replacement(base: Path, backend: str) -> None:
    canonical, backup, journal = _replacement_paths(base, backend)
    if not journal.exists():
        if backup.exists():
            raise RuntimeError(f"Unowned backend replacement backup requires manual inspection: {backup}")
        return
    if journal.is_symlink() or not journal.is_file():
        raise RuntimeError(f"Backend replacement journal is not a plain file: {journal}")
    transaction = _read_transaction(journal, base, backend)
    quarantine = Path(transaction["quarantine"])
    if quarantine.exists():
        if transaction["phase"] != "committed":
            raise RuntimeError(f"Unexpected backend replacement quarantine is preserved at: {quarantine}")
        _remove_committed_backup(quarantine, base, transaction)
    config = Path(transaction["requested_config_file"]) if transaction.get("requested_config_file") else None
    requested_payload = transaction["requested_wheel_payload_sha256"]
    committed = canonical.exists() and _metadata_matches_request(
        canonical, backend=backend,
        wheel_sha256=(None if requested_payload is not None else transaction["requested_wheel_sha256"]),
        wheel_payload_sha256=requested_payload,
        installer=transaction["requested_installer"], config_file=config,
        policy_sha256=transaction["requested_policy_sha256"],
    )
    if committed:
        if transaction["phase"] != "committed":
            if not backup.exists() or not _marker_matches(backup, transaction):
                raise RuntimeError(f"Backend replacement backup ownership cannot be proven: {backup}")
            _contained_plain_directory(backup, base)
            if not _directory_identity_matches(backup, transaction):
                raise RuntimeError(f"Backend replacement backup identity differs: {backup}")
            old_metadata = backup / METADATA_NAME
            if (not old_metadata.is_file()
                    or _json_sha256(old_metadata) != transaction["old_metadata_sha256"]):
                raise RuntimeError(f"Backend replacement backup fingerprint differs: {backup}")
            transaction["phase"] = "committed"
            _write_json_atomic(journal, transaction)
        if backup.exists():
            _remove_committed_backup(backup, base, transaction)
        journal.unlink()
        _fsync_directory(base)
        return
    if canonical.exists() and transaction["phase"] == "prepared" and not backup.exists():
        _contained_plain_directory(canonical, base)
        metadata = canonical / METADATA_NAME
        marker = canonical / _TRANSACTION_MARKER
        if (not metadata.is_file()
                or _json_sha256(metadata) != transaction["old_metadata_sha256"]):
            raise RuntimeError(f"Backend replacement ownership cannot be proven: {canonical}")
        # A crash can occur after the journal is durable but before the marker
        # is created. No directory move has occurred in this phase, so removing
        # this exact journal is safe after the old metadata fingerprint matches.
        if marker.exists():
            if not _marker_matches(canonical, transaction):
                raise RuntimeError(f"Backend replacement ownership cannot be proven: {canonical}")
            marker.unlink()
            _fsync_directory(canonical)
        journal.unlink()
        _fsync_directory(base)
        return
    if not backup.exists() or not _marker_matches(backup, transaction):
        raise RuntimeError(f"Backend replacement backup ownership cannot be proven: {backup}")
    _contained_plain_directory(backup, base)
    if not _directory_identity_matches(backup, transaction):
        raise RuntimeError(f"Backend replacement backup identity differs: {backup}")
    old_metadata = backup / METADATA_NAME
    if not old_metadata.is_file() or _json_sha256(old_metadata) != transaction["old_metadata_sha256"]:
        raise RuntimeError(f"Backend replacement backup fingerprint differs: {backup}")
    if canonical.exists():
        raise RuntimeError(f"Concurrent backend replacement target is preserved: {canonical}")
    _rename_directory_noreplace(backup, canonical)
    _fsync_directory(base)
    if (not _directory_identity_matches(canonical, transaction)
            or not _marker_matches(canonical, transaction)):
        raise RuntimeError(f"Restored backend environment ownership cannot be proven: {canonical}")
    (canonical / _TRANSACTION_MARKER).unlink()
    _fsync_directory(canonical)
    journal.unlink()
    _fsync_directory(base)


def _replace_backend_environment(
    backend: str, *, base: Path, wheel: Path, wheel_sha256: str,
    installer: str, config_file: str | Path | None,
    wheel_payload_sha256: str | None = None,
    python_version: str | None = None,
    policy_binding: dict[str, object] | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> BackendEnvironment:
    from arrietty.backend_environments import _resolve_config_file

    canonical, backup, journal = _replacement_paths(base, backend)
    _contained_plain_directory(canonical, base)
    if backup.exists() or journal.exists():
        raise RuntimeError("Backend replacement recovery did not reach a clean state")
    metadata = canonical / METADATA_NAME
    if not metadata.is_file():
        raise RuntimeError(f"Incomplete backend environment has no ownership metadata: {canonical}")
    if (canonical / _TRANSACTION_MARKER).exists():
        raise RuntimeError(f"Backend environment contains an unowned replacement marker: {canonical}")
    requested_config = _resolve_config_file(config_file)
    root_identity = canonical.stat(follow_symlinks=False)
    if int(root_identity.st_ino) == 0:
        raise RuntimeError(f"Backend environment filesystem has no stable directory identity: {canonical}")
    transaction = {
        "format_version": _TRANSACTION_VERSION,
        "backend": backend,
        "base": str(base),
        "canonical": str(canonical),
        "backup": str(backup),
        "journal": str(journal),
        "nonce": uuid.uuid4().hex,
        "phase": "prepared",
        "old_metadata_sha256": _json_sha256(metadata),
        "old_root_device": int(root_identity.st_dev),
        "old_root_inode": int(root_identity.st_ino),
        "requested_wheel_sha256": wheel_sha256,
        "requested_wheel_payload_sha256": wheel_payload_sha256,
        "requested_installer": installer,
        "requested_config_file": str(requested_config) if requested_config is not None else None,
        "requested_policy_sha256": (
            policy_binding["sha256"] if policy_binding is not None else None
        ),
    }
    transaction["quarantine"] = str(_replacement_quarantine(base, backend, transaction["nonce"]))
    _write_json_exclusive(journal, transaction)
    marker = {
        "format_version": _TRANSACTION_VERSION,
        "backend": backend,
        "nonce": transaction["nonce"],
        "old_metadata_sha256": transaction["old_metadata_sha256"],
    }
    try:
        with (canonical / _TRANSACTION_MARKER).open("x", encoding="utf-8") as handle:
            json.dump(marker, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(canonical)
        _rename_directory_noreplace(canonical, backup)
        _fsync_directory(base)
        if not _directory_identity_matches(backup, transaction):
            raise RuntimeError(f"Backend replacement backup identity differs after move: {backup}")
        transaction["phase"] = "old_moved"
        _write_json_atomic(journal, transaction)
        result = install_backend_environment(
            backend, wheel=wheel, root=base, installer=installer, config_file=config_file,
            **({"python_version": python_version} if python_version else {}),
            progress=progress, cancel_requested=cancel_requested,
        )
        if policy_binding is not None:
            _bind_automatic_policy(result.root, policy_binding)
        if not _metadata_matches_request(
            canonical, backend=backend,
            wheel_sha256=(wheel_sha256 if wheel_payload_sha256 is None else None),
            wheel_payload_sha256=wheel_payload_sha256,
            installer=installer, config_file=requested_config,
            policy_sha256=(
                str(policy_binding["sha256"]) if policy_binding is not None else None
            ),
        ):
            raise RuntimeError("Replacement backend environment failed exact identity validation")
        transaction["phase"] = "committed"
        _write_json_atomic(journal, transaction)
        _remove_committed_backup(backup, base, transaction)
        journal.unlink()
        _fsync_directory(base)
        return result
    except BaseException:
        # Restore only through the same ownership-checked recovery path. BaseException
        # covers cancellation/interrupts delivered while Python can still clean up;
        # process death is recovered by the next locked preparation.
        _recover_replacement(base, backend)
        raise


def ensure_backend_environment(
    backend: str,
    *,
    root: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    lock_timeout: float = 600,
    installer: str | None = None,
    config_file: str | Path | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    retain_failed_install: bool = False,
) -> BackendEnvironment:
    """Acquire this application's artifact, then install or reuse its backend.

    This prepares Python dependencies only. Source and model assets have their
    own license, availability and verification requirements.
    """
    from arrietty.backend_install_artifact import acquire_backend_install_artifact
    from arrietty.backend_install_artifact import wheel_payload_sha256 as payload_sha256
    from arrietty.backend_install_policy import (
        resolve_profile_path,
        select_backend_install_policy,
    )

    python_version = None
    automatic = installer is None
    selected_policy = None
    if automatic:
        if config_file is not None:
            raise ValueError("config_file requires an explicit installer")
        selected_policy = select_backend_install_policy(backend)
        installer = selected_policy.installer
        python_version = selected_policy.python_version
        config_file = resolve_profile_path(selected_policy)
        if installer is None:
            raise RuntimeError(f"Automatic backend policy has no installer: {backend}")
    assert installer is not None

    def check_cancelled() -> None:
        if cancel_requested is not None and cancel_requested():
            from arrietty.owned_process import OwnedProcessCancelled

            raise OwnedProcessCancelled("Backend dependency installation was cancelled.")

    base = Path(root).expanduser().resolve() if root else default_environment_root()
    notify = progress or (lambda message: None)
    check_cancelled()
    with _preparation_lock(
        base, backend, timeout=lock_timeout, cancel_requested=cancel_requested,
    ):
        with _environment_replacement_lock(
            base, backend, timeout=lock_timeout, cancel_requested=cancel_requested,
        ):
            check_cancelled()
            if retain_failed_install:
                install_journal = base / f".{backend}.install.json"
                replacement_journal = _replacement_paths(base, backend)[2]
                if os.path.lexists(install_journal) or os.path.lexists(replacement_journal):
                    raise RuntimeError("Existing backend transaction requires inspection before retained preparation")
            # A replacement may have been interrupted while its lower-level
            # fresh install owned the canonical path. Remove that nonce-bound
            # partial tree before restoring the fingerprinted old generation.
            recover_backend_environment_install(backend, root=base)
            _recover_replacement(base, backend)
            notify("Verifying the installed Arrietty artifact.")
            wheel = acquire_backend_install_artifact(cache_root=base / ".artifacts")
            digest = hashlib.sha256()
            with wheel.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            wheel_sha256 = digest.hexdigest()
            wheel_payload_identity = payload_sha256(wheel)
            policy_binding = (
                _automatic_policy_binding(selected_policy, wheel_payload_identity)
                if selected_policy is not None
                else None
            )
            from arrietty.backend_environments import _resolve_config_file

            requested_profile = _resolve_config_file(config_file)
            environment = backend_environment(backend, root=base)
            if environment is not None and _metadata_matches_request(
                environment.root, backend=backend,
                wheel_payload_sha256=wheel_payload_identity,
                installer=installer, config_file=requested_profile,
                policy_sha256=(
                    str(policy_binding["sha256"]) if policy_binding is not None else None
                ),
            ):
                notify("Reusing the prepared backend environment.")
                return environment
            if environment is None:
                directory = base / backend
                if directory.exists():
                    _contained_plain_directory(directory, base)
                    raise RuntimeError(
                        f"Incomplete backend environment has no ownership metadata: {directory}"
                    )
                notify(f"Installing dependencies for {backend}.")
                result = install_backend_environment(
                    backend, wheel=wheel, root=base, installer=installer,
                    config_file=config_file,
                    **({"python_version": python_version} if python_version else {}),
                    progress=progress, cancel_requested=cancel_requested,
                    **({"retain_failed_install": True} if retain_failed_install else {}),
                )
                if policy_binding is not None:
                    _bind_automatic_policy(result.root, policy_binding)
            else:
                if retain_failed_install:
                    raise RuntimeError("Retained preparation does not replace an existing backend environment")
                notify(f"Replacing stale dependencies for {backend}.")
                result = _replace_backend_environment(
                    backend, base=base, wheel=wheel, wheel_sha256=wheel_sha256,
                    wheel_payload_sha256=wheel_payload_identity,
                    installer=installer, config_file=config_file,
                    python_version=python_version, policy_binding=policy_binding,
                    progress=progress, cancel_requested=cancel_requested,
                )
            if not _metadata_matches_request(
                result.root, backend=backend,
                wheel_payload_sha256=wheel_payload_identity,
                installer=installer, config_file=requested_profile,
                policy_sha256=(
                    str(policy_binding["sha256"]) if policy_binding is not None else None
                ),
            ):
                raise RuntimeError("Prepared backend environment failed exact identity validation")
            notify("Backend dependencies are ready.")
            return result
