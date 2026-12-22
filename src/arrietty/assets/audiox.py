"""Pinned AudioX Base assets and a fail-closed checkpoint conversion boundary.

``convert_audiox_base_checkpoint`` must be executed by the caller in an isolated
process with networking disabled and credentials removed.  The function hash-gates
the pickle checkpoint before using PyTorch's restricted ``weights_only`` loader;
it deliberately has no unrestricted-loading fallback.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import uuid

from huggingface_hub import hf_hub_download

AUDIOX_REPO = "HKUSTAudio/AudioX"
AUDIOX_REVISION = "3d49eff6430b739ba5a28357b1a0eedd843e6711"
COMPONENTS = {
    "t5-base": {
        "repository": "google-t5/t5-base",
        "revision": "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
        "files": {
            "config.json": (1_208, "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033"),
            "model.safetensors": (891_646_390, "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"),
            "spiece.model": (791_656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
            "tokenizer.json": (1_389_353, "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
        },
    },
    "clip-vit-base-patch32": {
        "repository": "openai/clip-vit-base-patch32",
        "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "files": {
            "config.json": (4_186, "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770"),
        },
    },
}

SOURCE_ASSETS = {
    "config.json": {
        "size": 5_390,
        "sha256": "0c48e1b379b5feeaec414e4c7ccb283ceaa89521ae975a1406c1cbd7dbedb930",
    },
    "model.ckpt": {
        "size": 5_957_258_603,
        "sha256": "2c469ae2a23a0acbbc81a9fc39bd95a357f39cebcdfcc4efffb452bb21efd02d",
    },
}
CONVERTED_MODEL = "model.safetensors"
CONVERSION_MANIFEST = "model.metadata.json"
CONVERSION_FORMAT = 1
ASSET_PUBLICATION_MANIFEST = "audiox-assets.json"
_NONCE_RE = re.compile(r"[0-9a-f]{32}")

# Exact inventory required for automatic publication of the converted checkpoint.
# Leaving this value unset disables automatic publication.
CONVERTED_INVENTORY_PIN: dict[str, int | str] | None = {
    "tensor_count": 1_357,
    "parameter_count": 1_489_174_804,
    "tensor_inventory_sha256": "88626d36bc2435673922a44c22d03329e7aea20742149a235fdfe2720a17aabe",
    "model_size": 5_956_899_912,
    "model_sha256": "e830a3d753a2b339fd61b43a31fc8b3121f76ec104a96227f415e0045ea44451",
}
_INVENTORY_PIN_FIELDS = {
    "tensor_count", "parameter_count", "tensor_inventory_sha256",
    "model_size", "model_sha256",
}
_QUALIFICATION_NEEDED = (
    "AudioX Base converted tensor inventory has not been independently qualified; "
    "automatic production publication is disabled until CONVERTED_INVENTORY_PIN is set."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, "is_junction", None)
    if junction and junction():
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, OSError):
        return False


def _assert_unlinked(path: Path) -> None:
    path = Path(path).absolute()
    for item in (path, *path.parents):
        if _is_link(item):
            raise RuntimeError(f"AudioX asset path is linked: {item}")


def _write_json_fsync(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _assert_unlinked(path.parent)
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and temporary.is_file() and not _is_link(temporary):
            temporary.unlink()


def _check_cancelled(
    cancel_requested: Callable[[], bool] | None, deadline: float,
) -> None:
    from arrietty.owned_process import OwnedProcessCancelled

    if time.monotonic() >= deadline:
        raise OwnedProcessCancelled("AudioX asset publication timed out.")
    if cancel_requested is not None and cancel_requested():
        raise OwnedProcessCancelled("AudioX asset publication was cancelled.")


def _remaining_seconds(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        from arrietty.owned_process import OwnedProcessCancelled

        raise OwnedProcessCancelled("AudioX asset publication timed out.")
    return remaining


def _require_inventory_pin() -> dict[str, int | str]:
    pin = CONVERTED_INVENTORY_PIN
    if pin is None:
        raise RuntimeError(_QUALIFICATION_NEEDED)
    if set(pin) != _INVENTORY_PIN_FIELDS:
        raise RuntimeError("AudioX Base converted inventory pin is malformed.")
    integer_fields = ("tensor_count", "parameter_count", "model_size")
    if any(not isinstance(pin[field], int) or pin[field] <= 0 for field in integer_fields):
        raise RuntimeError("AudioX Base converted inventory pin has invalid counts or size.")
    for field in ("tensor_inventory_sha256", "model_sha256"):
        value = pin[field]
        if (
            not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise RuntimeError("AudioX Base converted inventory pin has an invalid SHA-256.")
    return pin


def _inventory_summary(
    tensors: dict[str, dict[str, Any]], model_path: Path,
) -> dict[str, int | str]:
    parameter_count = 0
    for key, metadata in tensors.items():
        if not isinstance(key, str) or not key or not isinstance(metadata, dict):
            raise RuntimeError("AudioX converted tensor inventory is malformed.")
        shape = metadata.get("shape")
        dtype = metadata.get("dtype")
        if (
            not isinstance(shape, list)
            or any(not isinstance(value, int) or value < 0 for value in shape)
            or not isinstance(dtype, str) or not dtype
        ):
            raise RuntimeError(f"AudioX converted tensor inventory is malformed for {key!r}.")
        count = 1
        for value in shape:
            count *= value
        parameter_count += count
    canonical = json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "tensor_count": len(tensors),
        "parameter_count": parameter_count,
        "tensor_inventory_sha256": hashlib.sha256(canonical).hexdigest(),
        "model_size": model_path.stat().st_size,
        "model_sha256": sha256_file(model_path),
    }


def _validate_inventory_pin(root: Path) -> None:
    expected = _require_inventory_pin()
    manifest_path = Path(root) / CONVERSION_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tensors = manifest["tensors"]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("AudioX converted inventory manifest is unreadable.") from exc
    if not isinstance(tensors, dict) or not tensors:
        raise RuntimeError("AudioX converted tensor inventory is empty.")
    actual = _inventory_summary(tensors, Path(root) / CONVERTED_MODEL)
    if manifest.get("inventory") != actual or actual != expected:
        raise RuntimeError(
            "AudioX converted tensor inventory differs from the independently qualified pin."
        )


def _expected_snapshot_paths() -> tuple[set[str], set[str]]:
    files = {
        "config.json", CONVERTED_MODEL, CONVERSION_MANIFEST,
        ASSET_PUBLICATION_MANIFEST,
    }
    for name, specification in COMPONENTS.items():
        files.update(f"components/{name}/{filename}" for filename in specification["files"])
    directories = {
        parent.as_posix()
        for relative in files
        for parent in Path(relative).parents
        if parent.as_posix() != "."
    }
    return files, directories


def _assert_exact_snapshot_layout(root: Path) -> None:
    root = Path(root)
    _assert_unlinked(root)
    if not root.is_dir():
        raise RuntimeError(f"AudioX published snapshot is not a directory: {root}")
    entries = list(root.rglob("*"))
    if any(_is_link(path) for path in entries):
        raise RuntimeError("AudioX published snapshot contains a linked path.")
    if any(not path.is_file() and not path.is_dir() for path in entries):
        raise RuntimeError("AudioX published snapshot contains a special filesystem entry.")
    expected_files, expected_directories = _expected_snapshot_paths()
    actual_files = {path.relative_to(root).as_posix() for path in entries if path.is_file()}
    if actual_files != expected_files:
        raise RuntimeError("AudioX published file inventory mismatch.")
    actual_directories = {path.relative_to(root).as_posix() for path in entries if path.is_dir()}
    if actual_directories != expected_directories:
        raise RuntimeError("AudioX published directory inventory mismatch.")


def _verify_publication_marker(root: Path) -> None:
    marker = Path(root) / ASSET_PUBLICATION_MANIFEST
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("AudioX publication marker is invalid.") from exc
    if not isinstance(record, dict):
        raise RuntimeError("AudioX publication marker is invalid.")
    nonce = record.get("publication_nonce")
    expected_keys = {
        "format", "publication_nonce", "state", "repository", "revision", "inventory",
    }
    if (
        set(record) != expected_keys
        or record.get("format") != "arrietty-audiox-base-assets-v1"
        or not isinstance(nonce, str)
        or _NONCE_RE.fullmatch(nonce) is None
        or record.get("state") != "ready"
        or record.get("repository") != AUDIOX_REPO
        or record.get("revision") != AUDIOX_REVISION
        or record.get("inventory") != _require_inventory_pin()
    ):
        raise RuntimeError("AudioX publication marker identity mismatch.")


def _verify_exact_snapshot(root: Path) -> dict[str, Path]:
    root = Path(root)
    _assert_exact_snapshot_layout(root)
    verified = verify_audiox_assets(root)
    verify_audiox_components(root)
    _validate_inventory_pin(root)
    _verify_publication_marker(root)
    return verified


def _verify_file(path: Path, *, size: int, sha256: str, label: str) -> None:
    try:
        actual_size = path.stat().st_size
    except OSError as exc:
        raise RuntimeError(f"Missing AudioX {label}: {path}") from exc
    if actual_size != size:
        raise RuntimeError(
            f"AudioX {label} is {actual_size} bytes; expected exactly {size}."
        )
    actual_sha256 = sha256_file(path)
    if actual_sha256 != sha256:
        raise RuntimeError(
            f"AudioX {label} sha256 is {actual_sha256}; expected {sha256}."
        )


def verify_audiox_source(path: Path, filename: str = "model.ckpt") -> None:
    """Verify an upstream file against the immutable AudioX Base pin."""
    try:
        expected = SOURCE_ASSETS[filename]
    except KeyError as exc:
        raise ValueError(f"Unknown AudioX source asset: {filename}") from exc
    _verify_file(Path(path), label=filename, **expected)


def _rename_noreplace(source: Path, destination: Path) -> None:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Automatic AudioX publication requires Linux renameat2 support.")
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RuntimeError("Automatic AudioX publication requires Linux renameat2 support.")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(code, os.strerror(code), str(destination))
        raise OSError(code, os.strerror(code), str(destination))


def _copy_pinned_download(
    *, repo_id: str, revision: str, filename: str, pin: tuple[int, str],
    download_dir: Path, destination: Path,
    cancel_requested: Callable[[], bool] | None, deadline: float,
) -> None:
    _check_cancelled(cancel_requested, deadline)
    _assert_unlinked(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(download_dir)
    returned = Path(hf_hub_download(
        repo_id=repo_id, revision=revision, filename=filename,
        local_dir=download_dir, repo_type="model",
    ))
    _check_cancelled(cancel_requested, deadline)
    _assert_unlinked(returned)
    if not returned.absolute().is_relative_to(download_dir.absolute()):
        raise RuntimeError(f"Pinned AudioX download escaped its owned stage: {filename}")
    try:
        source = returned.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f"Pinned AudioX download path is invalid: {filename}") from exc
    _verify_file(source, size=pin[0], sha256=pin[1], label=filename)
    _assert_unlinked(destination.parent)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(destination)
    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        while True:
            _check_cancelled(cancel_requested, deadline)
            block = input_stream.read(8 << 20)
            if not block:
                break
            output_stream.write(block)
        output_stream.flush()
        os.fsync(output_stream.fileno())
    _verify_file(destination, size=pin[0], sha256=pin[1], label=filename)


def _managed_python_mounts(physical_executable: Path) -> tuple[tuple[Path, Path], ...]:
    try:
        base_prefix = Path(sys.base_prefix).absolute()
        base_exec_prefix = Path(sys.base_exec_prefix).absolute()
        physical_base = base_prefix.resolve(strict=True)
        base_executable = Path(sys._base_executable).absolute()
        python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        stdlib = physical_base / "lib" / python_version
        # Some Python 3.10 venvs report their own executable as the base.
        # Accept only that exact venv/bin executable when it resolves to the
        # versioned binary in the otherwise verified base runtime.
        if (
            physical_base == Path(physical_base.anchor)
            or base_exec_prefix.resolve(strict=True) != physical_base
            or base_executable.resolve(strict=True) != physical_executable
            or physical_executable.parent != physical_base / "bin"
            or (
                base_executable.parent.parent not in (base_prefix, base_exec_prefix)
                and not (
                    base_executable == Path(sys.executable).absolute()
                    and base_executable.parent == Path(sys.prefix).absolute() / "bin"
                    and physical_executable == physical_base / "bin" / python_version
                )
            )
            or not physical_executable.is_file()
            or Path(os.__file__).resolve(strict=True) != stdlib / "os.py"
            or any(
                not path.is_file() or not path.resolve(strict=True).is_relative_to(physical_base)
                for path in (stdlib / "os.py", stdlib / "encodings" / "__init__.py")
            )
        ):
            raise ValueError("inconsistent base runtime")
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Automatic AudioX conversion interpreter resolves outside the installed environment "
            "and approved system library roots without a verified Python base runtime."
        ) from exc
    # uv may name its runtime through a version alias; both names must resolve
    # inside the sandbox without exposing their parent installation/cache tree.
    return tuple(
        (physical_base, destination)
        for destination in dict.fromkeys((physical_base, base_prefix, base_exec_prefix))
    )


def _installed_environment() -> tuple[Path, Path, tuple[tuple[Path, Path], ...]]:
    lexical_prefix = Path(sys.prefix).absolute()
    base_prefix = Path(sys.base_prefix).absolute()
    lexical_executable = Path(sys.executable).absolute()
    if lexical_prefix == base_prefix or not lexical_executable.is_relative_to(lexical_prefix):
        raise RuntimeError("Automatic AudioX conversion requires an installed virtual environment.")
    try:
        physical_prefix = lexical_prefix.resolve(strict=True)
        relative_executable = lexical_executable.relative_to(lexical_prefix)
        physical_executable = lexical_executable.resolve(strict=True)
    except (OSError, ValueError) as exc:
        raise RuntimeError("Automatic AudioX conversion cannot resolve its installed environment.") from exc
    allowed_roots = (physical_prefix, Path("/usr"), Path("/lib"), Path("/lib64"))
    runtime_mounts = ()
    if not any(physical_executable.is_relative_to(root) for root in allowed_roots):
        runtime_mounts = _managed_python_mounts(physical_executable)
    mounted_executable = Path("/opt/arrietty-venv") / relative_executable
    return physical_prefix, mounted_executable, runtime_mounts


def _require_bwrap(deadline: float) -> Path:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Automatic AudioX conversion requires Linux bubblewrap.")
    _installed_environment()
    candidate = shutil.which("bwrap")
    if candidate is None:
        raise RuntimeError("Automatic AudioX conversion requires bubblewrap; bwrap was not found.")
    try:
        candidate_path = Path(candidate).resolve(strict=True)
    except OSError as exc:
        raise RuntimeError("Automatic AudioX conversion cannot resolve bubblewrap.") from exc
    if not candidate_path.is_file() or not candidate_path.is_relative_to(Path("/usr")):
        raise RuntimeError("Automatic AudioX conversion requires a system bubblewrap installation.")
    command = [
        str(candidate_path), "--die-with-parent", "--unshare-user", "--uid", "0", "--gid", "0",
        "--unshare-net", "--clearenv", "--ro-bind", "/usr", "/usr",
    ]
    for library in (Path("/lib"), Path("/lib64")):
        if library.exists():
            command.extend(("--ro-bind", str(library), str(library)))
    command.extend(("--proc", "/proc", "--dev", "/dev", "--", "/usr/bin/true"))
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=min(10.0, _remaining_seconds(deadline)), check=False,
            env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Automatic AudioX conversion could not verify bubblewrap/userns.") from exc
    if result.returncode:
        raise RuntimeError("Automatic AudioX conversion requires working bubblewrap user namespaces.")
    return candidate_path


def _bubblewrap_command(bwrap: Path, checkpoint: Path, output_dir: Path) -> tuple[str, ...]:
    physical_prefix, sandbox_python, runtime_mounts = _installed_environment()
    command = [
        str(bwrap), "--die-with-parent", "--unshare-user", "--uid", "0", "--gid", "0",
        "--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--new-session",
        "--clearenv",
        "--setenv", "PATH", "/opt/arrietty-venv/bin:/usr/bin",
        "--setenv", "HOME", "/home/sandbox",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "CUDA_VISIBLE_DEVICES", "",
        "--setenv", "HF_HUB_OFFLINE", "1",
        "--setenv", "TRANSFORMERS_OFFLINE", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "MKL_NUM_THREADS", "1",
        "--dir", "/opt", "--dir", "/input", "--dir", "/output",
        "--tmpfs", "/tmp", "--tmpfs", "/home", "--dir", "/home/sandbox",
        "--ro-bind", "/usr", "/usr",
    ]
    for library in (Path("/lib"), Path("/lib64")):
        if library.exists():
            command.extend(("--ro-bind", str(library), str(library)))
    for source, destination in runtime_mounts:
        command.extend(("--ro-bind", str(source), str(destination)))
    command.extend((
        "--ro-bind", str(physical_prefix), "/opt/arrietty-venv",
        "--ro-bind", str(checkpoint), "/input/model.ckpt",
        "--bind", str(output_dir), "/output",
        "--proc", "/proc", "--dev", "/dev",
        "--chdir", "/output", "--", sandbox_python.as_posix(), "-I", "-c",
        (
            "from pathlib import Path; "
            "from arrietty.assets.audiox import convert_audiox_base_checkpoint; "
            "convert_audiox_base_checkpoint(Path('/input/model.ckpt'), Path('/output'))"
        ),
    ))
    return tuple(command)


def _run_bwrap_command(
    command: tuple[str, ...], *, cancel_requested: Callable[[], bool] | None,
    deadline: float,
) -> None:
    from arrietty.owned_process import run_owned_process

    run_owned_process(
        command,
        cancel_requested=lambda: time.monotonic() >= deadline
        or bool(cancel_requested and cancel_requested()),
    )


def _assert_stage_identity(
    staging: Path, identity: tuple[int, int], directory_fd: int | None,
) -> None:
    current = os.lstat(staging)
    if _is_link(staging) or (current.st_dev, current.st_ino) != identity:
        raise RuntimeError("AudioX staging directory ownership changed.")
    if directory_fd is not None:
        opened = os.fstat(directory_fd)
        if (opened.st_dev, opened.st_ino) != identity:
            raise RuntimeError("AudioX staging directory descriptor identity changed.")


def _cleanup_failed_initial_marker(
    staging: Path, marker: Path, identity: tuple[int, int], directory_fd: int | None,
) -> None:
    try:
        _assert_stage_identity(staging, identity, directory_fd)
        children = list(staging.iterdir())
        if children and children != [marker]:
            return
        if marker.exists() and marker.is_file() and not _is_link(marker):
            marker.unlink()
        staging.rmdir()
    except (OSError, RuntimeError):
        return


def _marker_record(
    marker: Path, directory_fd: int | None,
) -> dict[str, Any] | None:
    try:
        if directory_fd is None:
            record = json.loads(marker.read_text(encoding="utf-8"))
        else:
            descriptor = os.open(
                ASSET_PUBLICATION_MANIFEST,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=directory_fd,
            )
            with os.fdopen(descriptor, encoding="utf-8") as stream:
                record = json.load(stream)
        if not isinstance(record, dict):
            return None
        return record
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _assert_removable_stage_layout(staging: Path, state: str) -> None:
    if state == "ready":
        _assert_exact_snapshot_layout(staging)
        return
    if state != "staging":
        raise RuntimeError("AudioX staging marker state is invalid.")
    entries = list(staging.rglob("*"))
    if any(_is_link(path) for path in entries):
        raise RuntimeError("AudioX staging snapshot contains a linked path.")
    if any(not path.is_file() and not path.is_dir() for path in entries):
        raise RuntimeError("AudioX staging snapshot contains a special filesystem entry.")
    expected_files, expected_directories = _expected_snapshot_paths()
    temporary_roots = {".downloads", ".conversion-input", ".converted"}
    for path in entries:
        relative = path.relative_to(staging).as_posix()
        temporary = relative.split("/", 1)[0] in temporary_roots
        if not temporary and relative not in expected_files and relative not in expected_directories:
            raise RuntimeError("AudioX staging snapshot contains an unexpected path.")


def _remove_owned_stage(
    staging: Path, marker: Path, nonce: str, identity: tuple[int, int],
    directory_fd: int | None, cleanup_allowed: bool,
) -> None:
    if not staging.exists() and not _is_link(staging):
        return
    if not cleanup_allowed:
        return
    try:
        _assert_stage_identity(staging, identity, directory_fd)
        record = _marker_record(marker, directory_fd)
        owned = (
            staging.is_dir() and marker.is_file() and not _is_link(marker)
            and record is not None and record.get("publication_nonce") == nonce
        )
        if owned:
            expected_keys = (
                {"format", "publication_nonce", "state"}
                if record.get("state") == "staging"
                else {"format", "publication_nonce", "state", "repository", "revision", "inventory"}
            )
            if record.get("format") != "arrietty-audiox-base-assets-v1" or set(record) != expected_keys:
                owned = False
        if owned:
            _assert_removable_stage_layout(staging, record["state"])
    except (OSError, RuntimeError):
        owned = False
    if not owned:
        raise RuntimeError(f"Refusing to remove unowned AudioX staging path: {staging}")
    shutil.rmtree(staging)


def download_audiox_base_assets(
    root: Path, *, cancel_requested: Callable[[], bool] | None = None,
    timeout_seconds: float = 3_600,
) -> dict[str, Path]:
    """Publish a complete Base runtime tree through the mandatory Linux sandbox."""
    if timeout_seconds <= 0:
        raise ValueError("AudioX publication timeout_seconds must be positive.")
    _require_inventory_pin()
    deadline = time.monotonic() + timeout_seconds
    root = Path(root).absolute()
    _assert_unlinked(root)
    if root.exists() or _is_link(root):
        if root.is_dir() and not _is_link(root) and not any(root.iterdir()):
            root.rmdir()
        else:
            return _verify_exact_snapshot(root)
    _assert_unlinked(root.parent)
    root.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(root.parent)
    bwrap = _require_bwrap(deadline)
    nonce = uuid.uuid4().hex
    staging = root.parent / f".{root.name}.audiox-{nonce}.partial"
    _assert_unlinked(staging)
    staging.mkdir()
    _assert_unlinked(staging)
    stage_stat = os.lstat(staging)
    identity = (stage_stat.st_dev, stage_stat.st_ino)
    directory_fd = None
    if os.name != "nt":
        directory_fd = os.open(
            staging,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    marker = staging / ASSET_PUBLICATION_MANIFEST
    try:
        _write_json_fsync(marker, {
            "format": "arrietty-audiox-base-assets-v1",
            "publication_nonce": nonce,
            "state": "staging",
        })
        if directory_fd is not None:
            os.fsync(directory_fd)
    except BaseException:
        try:
            _cleanup_failed_initial_marker(staging, marker, identity, directory_fd)
        finally:
            if directory_fd is not None:
                os.close(directory_fd)
        raise
    cleanup_allowed = True
    try:
        _assert_stage_identity(staging, identity, directory_fd)
        downloads = staging / ".downloads"
        raw = staging / ".conversion-input"
        converted = staging / ".converted"
        downloads.mkdir()
        raw.mkdir()
        converted.mkdir()
        _assert_unlinked(downloads)
        _assert_unlinked(raw)
        _assert_unlinked(converted)
        for filename, data in SOURCE_ASSETS.items():
            destination = staging / filename if filename == "config.json" else raw / filename
            _copy_pinned_download(
                repo_id=AUDIOX_REPO, revision=AUDIOX_REVISION, filename=filename,
                pin=(data["size"], data["sha256"]),
                download_dir=downloads / "base", destination=destination,
                cancel_requested=cancel_requested, deadline=deadline,
            )
        for name, specification in COMPONENTS.items():
            for filename, pin in specification["files"].items():
                _copy_pinned_download(
                    repo_id=specification["repository"], revision=specification["revision"],
                    filename=filename, pin=pin, download_dir=downloads / name,
                    destination=staging / "components" / name / filename,
                    cancel_requested=cancel_requested, deadline=deadline,
                )
        _assert_unlinked(raw / "model.ckpt")
        _assert_unlinked(converted)
        command = _bubblewrap_command(bwrap, raw / "model.ckpt", converted)
        _run_bwrap_command(command, cancel_requested=cancel_requested, deadline=deadline)
        _check_cancelled(cancel_requested, deadline)
        _assert_stage_identity(staging, identity, directory_fd)
        _assert_unlinked(converted / CONVERTED_MODEL)
        _assert_unlinked(converted / CONVERSION_MANIFEST)
        os.replace(converted / CONVERTED_MODEL, staging / CONVERTED_MODEL)
        os.replace(converted / CONVERSION_MANIFEST, staging / CONVERSION_MANIFEST)
        _assert_unlinked(converted)
        _assert_unlinked(raw)
        _assert_unlinked(downloads)
        shutil.rmtree(converted)
        shutil.rmtree(raw)
        shutil.rmtree(downloads)
        _write_json_fsync(marker, {
            "format": "arrietty-audiox-base-assets-v1",
            "publication_nonce": nonce,
            "state": "ready",
            "repository": AUDIOX_REPO,
            "revision": AUDIOX_REVISION,
            "inventory": CONVERTED_INVENTORY_PIN,
        })
        if directory_fd is not None:
            os.fsync(directory_fd)
        _assert_stage_identity(staging, identity, directory_fd)
        try:
            _assert_exact_snapshot_layout(staging)
        except BaseException:
            cleanup_allowed = False
            raise
        _verify_exact_snapshot(staging)
        _assert_unlinked(root)
        _rename_noreplace(staging, root)
        verified = _verify_exact_snapshot(root)
        return verified
    finally:
        try:
            _remove_owned_stage(
                staging, marker, nonce, identity, directory_fd, cleanup_allowed,
            )
        finally:
            if directory_fd is not None:
                os.close(directory_fd)


def verify_audiox_components(root: Path) -> dict[str, Path]:
    """Verify the exact external T5 and CLIP configuration inputs."""
    root = Path(root) / "components"
    paths: dict[str, Path] = {}
    for name, specification in COMPONENTS.items():
        directory = root / name
        for filename, (size, sha256) in specification["files"].items():
            _verify_file(directory / filename, size=size, sha256=sha256,
                         label=f"{name}/{filename}")
        paths[name] = directory
    return paths


def download_audiox_base_components(root: Path) -> dict[str, Path]:
    """Stage immutable component files; never use a floating HF branch."""
    root = Path(root)
    for name, specification in COMPONENTS.items():
        target = root / "components" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"audiox-{name}-", dir=target.parent) as temporary:
            staging = Path(temporary)
            for filename, (size, sha256) in specification["files"].items():
                downloaded = Path(hf_hub_download(
                    repo_id=specification["repository"], filename=filename,
                    revision=specification["revision"], local_dir=staging,
                    repo_type="model",
                ))
                _verify_file(downloaded, size=size, sha256=sha256,
                             label=f"{name}/{filename}")
            target.mkdir(parents=True, exist_ok=True)
            for filename in specification["files"]:
                source = staging / filename
                destination = target / filename
                if source.is_symlink():
                    partial = target / f"{filename}.partial"
                    try:
                        shutil.copyfile(source, partial)
                        os.replace(partial, destination)
                    finally:
                        partial.unlink(missing_ok=True)
                else:
                    os.replace(source, destination)
    return verify_audiox_components(root)


def _state_dict(loaded: Any) -> dict[str, Any]:
    if not isinstance(loaded, dict):
        raise ValueError("AudioX checkpoint must contain a mapping.")
    candidate = loaded.get("state_dict", loaded)
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("AudioX checkpoint state_dict must be a non-empty mapping.")
    return candidate


def convert_audiox_base_checkpoint(checkpoint: Path, output_dir: Path) -> dict[str, Path]:
    """Convert the exact pinned pickle to safetensors via ``weights_only=True``.

    This is a defense-in-depth conversion primitive, not a sandbox.  Invoke it in
    a disposable, no-network process with no secrets or writable unrelated data.
    """
    checkpoint = Path(checkpoint)
    verify_audiox_source(checkpoint)

    import torch
    from safetensors.torch import save_file

    try:
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("AudioX checkpoint was rejected by the restricted PyTorch loader.") from exc
    state_dict = _state_dict(loaded)
    tensors: dict[str, Any] = {}
    tensor_metadata: dict[str, dict[str, Any]] = {}
    for key, value in state_dict.items():
        if not isinstance(key, str) or not key:
            raise ValueError("AudioX state_dict keys must be non-empty strings.")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"AudioX state_dict value for {key!r} is not a tensor.")
        if value.layout is not torch.strided:
            raise ValueError(f"AudioX tensor {key!r} has unsupported layout {value.layout}.")
        tensor = value.detach().cpu().contiguous()
        tensors[key] = tensor
        tensor_metadata[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / CONVERTED_MODEL
    partial = output_dir / f"{CONVERTED_MODEL}.partial"
    manifest_path = output_dir / CONVERSION_MANIFEST
    try:
        save_file(tensors, str(partial))
        model_size = partial.stat().st_size
        model_sha256 = sha256_file(partial)
        os.replace(partial, model_path)
        manifest = {
            "format": CONVERSION_FORMAT,
            "repository": AUDIOX_REPO,
            "revision": AUDIOX_REVISION,
            "source": {
                "filename": "model.ckpt",
                **SOURCE_ASSETS["model.ckpt"],
            },
            "output": {
                "filename": CONVERTED_MODEL,
                "size": model_size,
                "sha256": model_sha256,
            },
            "tensors": tensor_metadata,
        }
        manifest["inventory"] = _inventory_summary(tensor_metadata, model_path)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    finally:
        partial.unlink(missing_ok=True)
    return {"model": model_path, "manifest": manifest_path}


def verify_audiox_assets(root: Path) -> dict[str, Path]:
    """Verify the config and converted runtime assets; raw pickle is insufficient."""
    root = Path(root)
    config_path = root / "config.json"
    verify_audiox_source(config_path, "config.json")
    model_path = root / CONVERTED_MODEL
    manifest_path = root / CONVERSION_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = manifest["source"]
        output = manifest["output"]
        tensors = manifest["tensors"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid AudioX conversion manifest: {manifest_path}") from exc
    if (
        manifest.get("format") != CONVERSION_FORMAT
        or manifest.get("repository") != AUDIOX_REPO
        or manifest.get("revision") != AUDIOX_REVISION
        or source.get("filename") != "model.ckpt"
        or source.get("size") != SOURCE_ASSETS["model.ckpt"]["size"]
        or source.get("sha256") != SOURCE_ASSETS["model.ckpt"]["sha256"]
        or output.get("filename") != CONVERTED_MODEL
        or not isinstance(tensors, dict)
        or not tensors
    ):
        raise RuntimeError("AudioX conversion manifest does not match the pinned release.")
    size = output.get("size")
    sha256 = output.get("sha256")
    if not isinstance(size, int) or not isinstance(sha256, str):
        raise RuntimeError("AudioX conversion manifest has invalid output integrity fields.")
    _verify_file(model_path, size=size, sha256=sha256, label=CONVERTED_MODEL)

    from safetensors import safe_open

    try:
        with safe_open(model_path, framework="pt", device="cpu") as handle:
            actual_keys = set(handle.keys())
    except Exception as exc:
        raise RuntimeError("AudioX converted model is not a readable safetensors file.") from exc
    if actual_keys != set(tensors):
        raise RuntimeError("AudioX safetensors keys do not match the conversion manifest.")
    return {"config": config_path, "model": model_path, "manifest": manifest_path}


def verify_audiox_runtime_assets(root: Path) -> dict[str, Path]:
    """Verify the complete immutable snapshot accepted by train and generate."""
    return _verify_exact_snapshot(Path(root))
