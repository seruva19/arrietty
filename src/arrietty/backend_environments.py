from __future__ import annotations

import json
import hashlib
import errno
import ctypes
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from arrietty import __version__
from arrietty.backend_extras import extra_for_backend
from arrietty.backend_installer import owned_uv_command
from arrietty.owned_process import run_owned_process


ENV_ROOT_VARIABLE = "ARRIETTY_BACKEND_ENV_ROOT"
WORKER_MARKER = "ARRIETTY_BACKEND_WORKER"
METADATA_NAME = "arrietty-backend-environment.json"
INSTALL_JOURNAL_SUFFIX = ".install.json"
INSTALL_MARKER_NAME = ".arrietty-install-owner.json"
INSTALL_TRANSACTION_VERSION = 3
BUILTIN_CONFIG_FILES = {
    "acemusic_flash": "acemusic_flash-uv.toml",
    "torch-cu128": "torch-cu128-uv.toml",
    "anyaccomp-cu128": "torch-cu128-uv.toml",
    "gansynth-cu128": "torch-cu128-uv.toml",
    "nsynth-cu128": "torch-cu128-uv.toml",
}


@contextmanager
def _backend_install_lock(
    base: Path, backend: str, *, cancel_requested: Callable[[], bool] | None = None,
):
    """Serialize fresh install and recovery independently of preparation callers."""
    base.mkdir(parents=True, exist_ok=True)
    path = base / f".{backend}.install.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        # Windows locks may cover bytes beyond EOF; writing a seed byte here
        # would conflict with an owner that already locked an empty file.
        if os.name != "nt" and os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        if os.name == "nt":
            import msvcrt

            while True:
                os.lseek(descriptor, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if cancel_requested is not None and cancel_requested():
                        from arrietty.owned_process import OwnedProcessCancelled

                        raise OwnedProcessCancelled(
                            "Backend dependency installation was cancelled."
                        )
                    time.sleep(0.05)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                        raise
                    if cancel_requested is not None and cancel_requested():
                        from arrietty.owned_process import OwnedProcessCancelled

                        raise OwnedProcessCancelled(
                            "Backend dependency installation was cancelled."
                        )
                    time.sleep(0.05)
        try:
            yield
        finally:
            os.lseek(descriptor, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def default_environment_root() -> Path:
    configured = os.environ.get(ENV_ROOT_VARIABLE)
    if configured:
        return Path(configured).expanduser().resolve()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "Arrietty" / "backends"
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "arrietty" / "backends"


def environment_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


@dataclass(frozen=True, slots=True)
class BackendEnvironment:
    backend: str
    extra: str
    root: Path
    python: Path
    package_version: str | None
    valid: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "extra": self.extra,
            "root": str(self.root),
            "python": str(self.python),
            "package_version": self.package_version,
            "valid": self.valid,
            "error": self.error,
        }


def backend_environment(backend: str, *, root: str | Path | None = None) -> BackendEnvironment | None:
    _validate_backend(backend)
    directory = (Path(root).expanduser().resolve() if root else default_environment_root()) / backend
    metadata_path = directory / METADATA_NAME
    if not metadata_path.is_file():
        return None
    extra = extra_for_backend(backend)
    python = environment_python(directory)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return BackendEnvironment(backend, extra, directory, python, None, False, f"invalid metadata: {exc}")
    version = metadata.get("package_version")
    if metadata.get("backend") != backend or metadata.get("extra") != extra:
        return BackendEnvironment(backend, extra, directory, python, version, False, "backend environment metadata does not match")
    if version != __version__:
        return BackendEnvironment(
            backend, extra, directory, python, version, False,
            f"environment has Arrietty {version or 'unknown'}, but the app is {__version__}; reinstall it",
        )
    if not python.is_file():
        return BackendEnvironment(backend, extra, directory, python, version, False, "environment Python is missing")
    return BackendEnvironment(backend, extra, directory, python, version, True)


def list_backend_environments(*, root: str | Path | None = None) -> list[BackendEnvironment]:
    base = Path(root).expanduser().resolve() if root else default_environment_root()
    if not base.is_dir():
        return []
    found: list[BackendEnvironment] = []
    for child in sorted(base.iterdir(), key=lambda path: path.name):
        if child.is_dir() and (child / METADATA_NAME).is_file():
            try:
                environment = backend_environment(child.name, root=base)
            except ValueError:
                continue
            if environment is not None:
                found.append(environment)
    return found


def _write_exclusive_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _write_atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _write_exclusive_json(temporary, value)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _install_paths(base: Path, backend: str) -> tuple[Path, Path]:
    return base / backend, base / f".{backend}{INSTALL_JOURNAL_SUFFIX}"


def _install_staging_path(base: Path, backend: str, nonce: str) -> Path:
    return base / f".{backend}.install-{nonce}.stage"


def _install_quarantine_path(base: Path, backend: str, nonce: str) -> Path:
    return base / f".{backend}.install-{nonce}.quarantine"


def _fsync_directory(directory: Path) -> None:
    """Persist directory entries on Linux; Windows guarantees process atomicity only."""
    if not sys.platform.startswith("linux"):
        return
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a sibling directory without replacing any target."""
    if source.parent != destination.parent:
        raise RuntimeError("Backend install publication requires sibling directories")
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        move = kernel32.MoveFileExW
        move.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        move.restype = ctypes.c_int
        if not move(str(source), str(destination), 0):
            error = ctypes.get_last_error()
            if error in {80, 183}:
                raise FileExistsError(error, os.strerror(error), str(destination))
            raise OSError(error, os.strerror(error), str(destination))
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise RuntimeError("This Linux C library does not expose renameat2 for safe environment publication")
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        result = renameat2(
            -100, os.fsencode(source), -100, os.fsencode(destination), 1,
        )
        if result != 0:
            error = ctypes.get_errno()
            if error == errno.EEXIST:
                raise FileExistsError(error, os.strerror(error), str(destination))
            raise OSError(error, os.strerror(error), str(destination))
        return
    raise RuntimeError("Atomic no-replace environment publication is unsupported on this platform")


def _plain_contained_directory(path: Path, base: Path) -> None:
    if path.parent != base or path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"Install transaction target is not an owned plain directory: {path}")
    resolved = path.resolve(strict=True)
    if resolved != path or resolved.parent != base:
        raise RuntimeError(f"Install transaction target resolves outside its owned location: {path}")


def _validate_no_reparse_directories(root: Path) -> None:
    """Refuse directory links or junctions before recursive cleanup."""
    pending = [root]
    while pending:
        parent = pending.pop()
        for child in parent.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            if child.resolve(strict=True) != child:
                raise RuntimeError(f"Backend cleanup contains a linked directory; preserved at: {child}")
            pending.append(child)


def _plain_file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Install transaction identity is not a plain file: {path}")
    return _sha256(path)


def _install_marker(transaction: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": INSTALL_TRANSACTION_VERSION,
        "backend": transaction["backend"],
        "nonce": transaction["nonce"],
        "target": transaction["target"],
        "staging": transaction["staging"],
        "quarantine": transaction["quarantine"],
        "wheel_sha256": transaction["wheel_sha256"],
    }


def _marker_matches_install(directory: Path, transaction: dict[str, Any]) -> bool:
    marker = directory / INSTALL_MARKER_NAME
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return value == _install_marker(transaction)


def _owned_install_directory(directory: Path, base: Path, transaction: dict[str, Any]) -> bool:
    try:
        _plain_contained_directory(directory, base)
        identity = directory.stat(follow_symlinks=False)
    except (OSError, RuntimeError):
        return False
    return bool(
        transaction["target_device"] is not None
        and transaction["target_inode"] is not None
        and int(identity.st_dev) == transaction["target_device"]
        and int(identity.st_ino) == transaction["target_inode"]
        and _marker_matches_install(directory, transaction)
    )


def _remove_quarantined_install(directory: Path, base: Path, transaction: dict[str, Any]) -> None:
    quarantine = Path(transaction["quarantine"])
    if directory != quarantine:
        if quarantine.exists():
            raise RuntimeError(f"Backend install quarantine requires inspection: {quarantine}")
        _rename_directory_noreplace(directory, quarantine)
        _fsync_directory(base)
    if not _owned_install_directory(quarantine, base, transaction):
        raise RuntimeError(f"Backend install quarantine ownership cannot be proven; preserved at: {quarantine}")
    # The quarantine name and second proof close accidental pathname swaps
    # between candidate validation and cleanup. Same-account hostile mutation
    # during recursive deletion is outside this ownership protocol.
    _validate_no_reparse_directories(quarantine)
    shutil.rmtree(quarantine)
    _fsync_directory(base)


def _read_install_transaction(journal: Path, base: Path, backend: str) -> dict[str, Any]:
    if journal.is_symlink() or not journal.is_file():
        raise RuntimeError(f"Backend install journal is not a plain file: {journal}")
    try:
        value = json.loads(journal.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Backend install journal is unreadable: {journal}") from exc
    target, expected_journal = _install_paths(base, backend)
    expected = {
        "format_version": INSTALL_TRANSACTION_VERSION,
        "backend": backend,
        "base": str(base),
        "target": str(target),
        "journal": str(expected_journal),
        "package_version": __version__,
    }
    keys = set(expected) | {
        "nonce", "phase", "wheel_sha256", "installer", "config_file", "metadata_sha256",
        "staging", "quarantine", "target_device", "target_inode",
    }
    if (not isinstance(value, dict) or set(value) not in (keys, keys | {"retain_failed_install"})
            or any(value.get(key) != item for key, item in expected.items())):
        raise RuntimeError(f"Backend install journal does not belong to {backend}: {journal}")
    if "retain_failed_install" in value and type(value["retain_failed_install"]) is not bool:
        raise RuntimeError(f"Backend install journal has an invalid retention flag: {journal}")
    nonce = value.get("nonce")
    if (not isinstance(nonce, str) or len(nonce) != 32
            or any(character not in "0123456789abcdef" for character in nonce)):
        raise RuntimeError(f"Backend install journal has an invalid nonce: {journal}")
    for key in ("wheel_sha256",):
        digest = value.get(key)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise RuntimeError(f"Backend install journal has an invalid {key}: {journal}")
    staging = _install_staging_path(base, backend, nonce)
    if value.get("staging") != str(staging):
        raise RuntimeError(f"Backend install journal has an invalid staging path: {journal}")
    quarantine = _install_quarantine_path(base, backend, nonce)
    if value.get("quarantine") != str(quarantine):
        raise RuntimeError(f"Backend install journal has an invalid quarantine path: {journal}")
    if value.get("phase") not in {"prepared", "staged", "published", "installing", "committed"}:
        raise RuntimeError(f"Backend install journal has an invalid phase: {journal}")
    for key in ("target_device", "target_inode"):
        item = value.get(key)
        if item is not None and (not isinstance(item, int) or isinstance(item, bool) or item < 0):
            raise RuntimeError(f"Backend install journal has an invalid {key}: {journal}")
    if value["phase"] != "prepared" and (
        value["target_device"] is None or not value["target_inode"]
    ):
        raise RuntimeError(f"Backend install journal has no stable target identity: {journal}")
    metadata_sha = value.get("metadata_sha256")
    if metadata_sha is not None and (
        not isinstance(metadata_sha, str) or len(metadata_sha) != 64
        or any(character not in "0123456789abcdef" for character in metadata_sha)
    ):
        raise RuntimeError(f"Backend install journal has an invalid metadata digest: {journal}")
    if value.get("installer") not in {"pip", "uv"}:
        raise RuntimeError(f"Backend install journal has an invalid installer: {journal}")
    config = value.get("config_file")
    if config is not None and (not isinstance(config, str) or not Path(config).is_absolute()):
        raise RuntimeError(f"Backend install journal has an invalid config path: {journal}")
    return value


def _begin_install_transaction(
    base: Path, backend: str, *, wheel_sha256: str, installer: str,
    config_file: Path | None, retain_failed_install: bool = False,
) -> dict[str, Any]:
    directory, journal = _install_paths(base, backend)
    base.mkdir(parents=True, exist_ok=True)
    transaction: dict[str, Any] = {
        "format_version": INSTALL_TRANSACTION_VERSION,
        "backend": backend,
        "base": str(base),
        "target": str(directory),
        "journal": str(journal),
        "package_version": __version__,
        "nonce": uuid.uuid4().hex,
        "phase": "prepared",
        "wheel_sha256": wheel_sha256,
        "installer": installer,
        "config_file": str(config_file) if config_file is not None else None,
        "metadata_sha256": None,
        "target_device": None,
        "target_inode": None,
    }
    transaction["staging"] = str(_install_staging_path(base, backend, transaction["nonce"]))
    transaction["quarantine"] = str(_install_quarantine_path(base, backend, transaction["nonce"]))
    if retain_failed_install:
        transaction["retain_failed_install"] = True
    _write_exclusive_json(journal, transaction)
    return transaction


def _recover_backend_environment_install_unlocked(
    backend: str, *, root: str | Path | None = None,
) -> None:
    """Finish or remove only a nonce-bound interrupted fresh installation."""
    _validate_backend(backend)
    base = Path(root).expanduser().resolve() if root else default_environment_root()
    directory, journal = _install_paths(base, backend)
    if not journal.exists():
        return
    transaction = _read_install_transaction(journal, base, backend)
    if transaction.get("retain_failed_install") and transaction["phase"] != "committed":
        raise RuntimeError(
            f"Retained backend install requires explicit disposition; journal: {journal}; "
            f"target: {transaction['target']}; staging: {transaction['staging']}"
        )
    staging = Path(transaction["staging"])
    quarantine = Path(transaction["quarantine"])
    if quarantine.exists():
        if not _owned_install_directory(quarantine, base, transaction):
            raise RuntimeError(f"Backend install quarantine ownership cannot be proven; preserved at: {quarantine}")
        _remove_quarantined_install(quarantine, base, transaction)
    if directory.exists() and staging.exists():
        if _owned_install_directory(directory, base, transaction):
            _remove_quarantined_install(directory, base, transaction)
        if _owned_install_directory(staging, base, transaction):
            _remove_quarantined_install(staging, base, transaction)
        # Preserve either name when its exact ownership cannot be proven, then
        # permit a later attempt whenever the canonical name remains available.
        journal.unlink()
        _fsync_directory(base)
        return
    if not directory.exists():
        if transaction["phase"] == "committed":
            raise RuntimeError(f"Committed backend install target is missing: {directory}")
        if staging.exists():
            if not _owned_install_directory(staging, base, transaction):
                # The staging name is nonce-specific, so preserving an unproven
                # orphan cannot block a later transaction using a fresh nonce.
                journal.unlink()
                _fsync_directory(base)
                return
            _remove_quarantined_install(staging, base, transaction)
        journal.unlink()
        _fsync_directory(base)
        return
    if transaction["phase"] == "committed":
        _plain_contained_directory(directory, base)
        identity = directory.stat(follow_symlinks=False)
        if (transaction["target_device"] is None or transaction["target_inode"] is None
                or int(identity.st_dev) != transaction["target_device"]
                or int(identity.st_ino) != transaction["target_inode"]):
            raise RuntimeError(f"Backend install target identity differs: {directory}")
        metadata = directory / METADATA_NAME
        if (transaction["metadata_sha256"] is None
                or _plain_file_sha256(metadata) != transaction["metadata_sha256"]):
            raise RuntimeError(f"Committed backend install metadata differs: {directory}")
        try:
            recorded = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Committed backend install metadata is unreadable: {directory}") from exc
        expected_config = transaction["config_file"]
        if not isinstance(recorded, dict) or any((
            recorded.get("backend") != backend,
            recorded.get("extra") != extra_for_backend(backend),
            str(recorded.get("package_name", "")).lower() != "arrietty",
            recorded.get("package_version") != __version__,
            recorded.get("wheel_sha256") != transaction["wheel_sha256"],
            recorded.get("installer") != transaction["installer"],
            recorded.get("config_file") != expected_config,
        )):
            raise RuntimeError(f"Committed backend install identity differs: {directory}")
        current = backend_environment(backend, root=base)
        if current is None or not current.valid:
            raise RuntimeError(f"Committed backend install is invalid: {directory}")
        marker = directory / INSTALL_MARKER_NAME
        if marker.exists():
            if not _marker_matches_install(directory, transaction):
                raise RuntimeError(f"Backend install ownership cannot be proven: {directory}")
            marker.unlink()
            _fsync_directory(directory)
        journal.unlink()
        _fsync_directory(base)
        return
    if not _owned_install_directory(directory, base, transaction):
        journal.unlink()
        _fsync_directory(base)
        return
    _remove_quarantined_install(directory, base, transaction)
    journal.unlink()
    _fsync_directory(base)


def recover_backend_environment_install(
    backend: str, *, root: str | Path | None = None,
) -> None:
    """Recover an interrupted fresh install without racing an active installer."""
    _validate_backend(backend)
    base = Path(root).expanduser().resolve() if root else default_environment_root()
    with _backend_install_lock(base, backend):
        _recover_backend_environment_install_unlocked(backend, root=base)


def _install_backend_environment_unlocked(
    backend: str,
    *,
    wheel: str | Path,
    python: str | Path | None = None,
    root: str | Path | None = None,
    installer: str = "pip",
    config_file: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    python_version: str | None = None,
    retain_failed_install: bool = False,
) -> BackendEnvironment:
    _validate_backend(backend)
    wheel_path = Path(wheel).expanduser().resolve()
    if not wheel_path.is_file() or wheel_path.suffix != ".whl":
        raise ValueError(f"--wheel must name an existing Arrietty wheel: {wheel_path}")
    wheel_identity = _wheel_identity(wheel_path)
    if wheel_identity["name"].lower() != "arrietty" or wheel_identity["version"] != __version__:
        raise ValueError(
            f"Wheel identity mismatch: expected arrietty {__version__}, got "
            f"{wheel_identity['name']} {wheel_identity['version']}"
        )
    base = Path(root).expanduser().resolve() if root else default_environment_root()
    directory = base / backend
    if retain_failed_install and os.path.lexists(_install_paths(base, backend)[1]):
        raise RuntimeError(f"Existing backend install journal requires inspection: {_install_paths(base, backend)[1]}")
    _recover_backend_environment_install_unlocked(backend, root=base)
    if directory.exists():
        raise FileExistsError(f"Backend environment already exists: {directory}. Remove it explicitly before reinstalling.")
    base.mkdir(parents=True, exist_ok=True)
    if python_version and (installer != "uv" or python is not None):
        raise ValueError("A versioned worker requires uv and no explicit interpreter")
    creator = None if python_version else _resolve_python(python)
    config_path = _resolve_config_file(config_file)
    if config_path is not None and not config_path.is_file():
        raise ValueError(f"--config-file does not exist: {config_path}")
    if config_path is not None and installer != "uv":
        raise ValueError("--config-file is supported only with --installer uv")
    wheel_sha256 = _sha256(wheel_path)
    from arrietty.backend_install_artifact import wheel_payload_sha256

    wheel_payload_identity = wheel_payload_sha256(wheel_path)
    transaction = _begin_install_transaction(
        base, backend, wheel_sha256=wheel_sha256, installer=installer,
        config_file=config_path, retain_failed_install=retain_failed_install,
    )
    journal = base / f".{backend}{INSTALL_JOURNAL_SUFFIX}"
    try:
        staging = Path(transaction["staging"])
        staging.mkdir()
        marker_path = staging / INSTALL_MARKER_NAME
        _write_exclusive_json(marker_path, _install_marker(transaction))
        identity = staging.stat(follow_symlinks=False)
        if int(identity.st_ino) == 0:
            raise RuntimeError(f"Backend install filesystem has no stable directory identity: {staging}")
        transaction["target_device"] = int(identity.st_dev)
        transaction["target_inode"] = int(identity.st_ino)
        transaction["phase"] = "staged"
        _write_atomic_json(journal, transaction)
        _rename_directory_noreplace(staging, directory)
        _fsync_directory(base)
        marker_path = directory / INSTALL_MARKER_NAME
        transaction["phase"] = "published"
        _write_atomic_json(journal, transaction)
        transaction["phase"] = "installing"
        _write_atomic_json(journal, transaction)
        # A venv embeds its creation path in entry-point shebangs and activation
        # scripts, so it must be created at its permanent path. Discovery remains
        # disabled until the metadata file is committed last.
        notify = progress or (lambda stage: None)
        notify("Creating the backend virtual environment.")
        uv_prefix = []
        if installer == "uv":
            uv_arguments = (
                ("--config-file", str(config_path))
                if config_path is not None
                else ()
            )
            uv_prefix = list(owned_uv_command(*uv_arguments))
        # The transaction ownership marker already occupies the destination.
        create = (
            [*uv_prefix, "venv", "--python", python_version, "--allow-existing", str(directory)]
            if python_version else [creator, "-m", "venv", str(directory)]
        )
        run_owned_process(create, cancel_requested=cancel_requested)
        env_python = environment_python(directory)
        requested_extra = re.sub(r"[-_.]+", "-", extra_for_backend(backend)).lower()
        requirement = f"arrietty[{requested_extra}] @ {wheel_path.as_uri()}"
        if installer == "uv":
            command = [*uv_prefix, "pip", "install", "--python", str(env_python), requirement]
        elif installer == "pip":
            command = [str(env_python), "-I", "-m", "pip", "install", requirement]
        else:
            raise ValueError("installer must be 'pip' or 'uv'")
        notify("Installing backend dependencies.")
        run_owned_process(command, cancel_requested=cancel_requested)
        if installer == "uv":
            check_command = [*uv_prefix, "pip", "check", "--python", str(env_python)]
        else:
            check_command = [str(env_python), "-I", "-m", "pip", "check"]
        notify("Checking backend dependency consistency.")
        run_owned_process(check_command, cancel_requested=cancel_requested)
        installed = _probe_identity(env_python)
        if installed.get("name", "").lower() != "arrietty" or installed.get("version") != __version__:
            raise RuntimeError(
                f"Installed package identity mismatch: expected arrietty {__version__}, got "
                f"{installed.get('name')} {installed.get('version')}"
            )
        metadata = {
            "backend": backend,
            "extra": extra_for_backend(backend),
            "python_version": python_version,
            "package_name": installed["name"],
            "package_version": installed["version"],
            "wheel": wheel_path.name,
            "wheel_sha256": wheel_sha256,
            "wheel_payload_sha256": wheel_payload_identity,
            "installer": installer,
            "config_file": str(config_path) if config_path is not None else None,
        }
        (directory / METADATA_NAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        result = backend_environment(backend, root=base)
        if result is None or not result.valid:
            raise RuntimeError(result.error if result else "installed environment was not discoverable")
        transaction["metadata_sha256"] = _sha256(directory / METADATA_NAME)
        transaction["phase"] = "committed"
        _write_atomic_json(journal, transaction)
        marker_path.unlink()
        _fsync_directory(directory)
        journal.unlink()
        _fsync_directory(base)
        return result
    except BaseException:
        # Cleanup is ownership checked. A process death is recovered by the next
        # prepare/install call from the same durable journal and marker, except
        # when explicit retention reserves the failed transaction for review.
        if not retain_failed_install:
            _recover_backend_environment_install_unlocked(backend, root=base)
        raise


def install_backend_environment(
    backend: str,
    *,
    wheel: str | Path,
    python: str | Path | None = None,
    root: str | Path | None = None,
    installer: str = "pip",
    config_file: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    python_version: str | None = None,
    retain_failed_install: bool = False,
) -> BackendEnvironment:
    """Install one backend while excluding concurrent install/recovery callers."""
    _validate_backend(backend)
    if cancel_requested is not None and cancel_requested():
        from arrietty.owned_process import OwnedProcessCancelled

        raise OwnedProcessCancelled("Backend dependency installation was cancelled.")
    base = Path(root).expanduser().resolve() if root else default_environment_root()
    with _backend_install_lock(base, backend, cancel_requested=cancel_requested):
        return _install_backend_environment_unlocked(
            backend, wheel=wheel, python=python, root=base, installer=installer, python_version=python_version,
            config_file=config_file, progress=progress, retain_failed_install=retain_failed_install,
            cancel_requested=cancel_requested,
        )


def _resolve_config_file(config_file: str | Path | None) -> Path | None:
    if config_file is None:
        return None
    value = os.fspath(config_file)
    filename = BUILTIN_CONFIG_FILES.get(value)
    if filename is not None:
        source = Path(__file__).resolve().parents[2] / "environments" / filename
        installed = Path(sysconfig.get_path("data")) / "share" / "arrietty" / "environments" / filename
        for candidate in (source, installed):
            if candidate.is_file():
                return candidate.resolve()
        raise ValueError(f"Built-in environment config is not installed: {value}")
    return Path(value).expanduser().resolve()


def _probe_identity(python: Path) -> dict[str, str]:
    code = (
        "import arrietty, json, importlib.metadata as m; "
        "print(json.dumps({'name': m.metadata('arrietty')['Name'], "
        "'version': m.version('arrietty'), 'origin': arrietty.__file__}))"
    )
    output = subprocess.check_output([str(python), "-I", "-c", code], text=True, encoding="utf-8")
    return json.loads(output)


def _resolve_python(python: str | Path | None) -> str:
    if python is None:
        return sys.executable
    raw = os.fspath(python)
    candidate = Path(raw).expanduser()
    if candidate.is_absolute() or candidate.parent != Path("."):
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise ValueError(f"Python interpreter does not exist: {resolved}")
        return str(resolved)
    discovered = shutil.which(raw)
    if discovered is None:
        raise ValueError(f"Python interpreter was not found on PATH: {raw}")
    return discovered


def _validate_backend(backend: str) -> None:
    from arrietty.model_backends.registry import all_backend_ids

    if backend not in all_backend_ids():
        raise ValueError(f"Unknown backend {backend!r}")


def _wheel_identity(wheel: Path) -> dict[str, str]:
    try:
        with zipfile.ZipFile(wheel) as archive:
            metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            if len(metadata_names) != 1:
                raise ValueError("wheel must contain exactly one .dist-info/METADATA file")
            headers: dict[str, str] = {}
            for line in archive.read(metadata_names[0]).decode("utf-8").splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    headers.setdefault(key.lower(), value.strip())
            if not headers.get("name") or not headers.get("version"):
                raise ValueError("wheel METADATA is missing Name or Version")
            return {"name": headers["name"], "version": headers["version"]}
    except (OSError, UnicodeError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Could not read wheel metadata: {exc}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_rows(environments: Iterable[BackendEnvironment]) -> list[dict[str, Any]]:
    return [environment.to_dict() for environment in environments]
