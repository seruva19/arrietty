"""Pinned, non-redistributing publication of official DiffSinger assets.

The released weight license and training-data permissions are unknown.  The
upstream source license does not establish permission to redistribute weights.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable

PROVENANCE_FILE = "DIFFSINGER_ASSETS.json"
FORMAT = "arrietty-diffsinger-assets-v1"
MAX_EXPANDED_BYTES = 5 * 1024**3
CHUNK_BYTES = 4 * 1024**2


@dataclass(frozen=True)
class MemberPin:
    role: str
    name: str
    target: str
    exact_bytes: int
    sha256: str


@dataclass(frozen=True)
class ArchivePin:
    name: str
    url: str
    exact_bytes: int
    sha256: str
    member_count: int
    members: tuple[MemberPin, ...]


ARCHIVES = (
    ArchivePin(
        "0228_opencpop_ds100_rel.zip",
        "https://github.com/MoonInTheRiver/DiffSinger/releases/download/pretrain-model/0228_opencpop_ds100_rel.zip",
        398_609_858,
        "4163e444186e2a0590c545c12d15c173b32436e61abe3a431f2309994d7ce44b",
        209,
        (MemberPin("acoustic", "model_ckpt_steps_160000.ckpt", "acoustic.ckpt", 392_117_433,
                   "bce52abc040007553ab324fe2aa93f752ad70612bd775e28e15cc0e1a4e63e5b"),),
    ),
    ArchivePin(
        "0102_xiaoma_pe.zip",
        "https://github.com/MoonInTheRiver/DiffSinger/releases/download/pretrain-model/0102_xiaoma_pe.zip",
        35_803_857,
        "d95b7411635978ad8b368c712e722844837e20122f0fa42d148e17e5e90c571c",
        2,
        (MemberPin("pitch", "model_ckpt_steps_60000.ckpt", "pitch.ckpt", 39_141_959,
                   "1863f12324e43783089ab933edeeb969106b851e30d71019ebbaa9b82099d82a"),),
    ),
    ArchivePin(
        "0109_hifigan_bigpopcs_hop128.zip",
        "https://github.com/MoonInTheRiver/DiffSinger/releases/download/pretrain-model/0109_hifigan_bigpopcs_hop128.zip",
        942_677_198,
        "c4885de839b05f408b9362e77cd9818f0158e2ec91f338399d6def27f23d778d",
        2,
        (
            MemberPin("vocoder", "model_ckpt_steps_280000.ckpt", "vocoder.ckpt", 1_016_324_099,
                      "b6a695ec08214ac118ca596645c635b96c2c60271f93ed00437f8fdb021eee8c"),
            MemberPin("vocoder_config", "config.yaml", "config.yaml", 4_361,
                      "da37dda2c0a3a3a510cb875827ee30de41627ec991ffdc9dcb2d4d1206fe3388"),
        ),
    ),
)


def _is_link(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return stat.S_ISLNK(metadata.st_mode) or bool(int(getattr(metadata, "st_file_attributes", 0)) & reparse)


def _assert_unlinked(path: Path) -> None:
    current = Path(os.path.abspath(path))
    for component in (current, *current.parents):
        if _is_link(component):
            raise RuntimeError(f"DiffSinger path contains a link or reparse point: {component}")


class PublicationTerminated(RuntimeError):
    """Raised cooperatively when SIGTERM requests publisher cancellation."""


def _sha256_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
        digest.update(block)
    return digest.hexdigest()


def _provenance(nonce: str) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "publication_nonce": nonce,
        "source": "official DiffSinger GitHub release assets",
        "weight_license": "unknown",
        "training_data_rights": "unknown",
        "distribution": "Downloaded by the user from pinned official URLs; not redistributed by Arrietty.",
        "runtime_completeness": "not established by this publisher",
        "archives": [
            {
                "name": archive.name,
                "url": urllib.parse.urlunsplit((*urllib.parse.urlsplit(archive.url)[:3], "", "")),
                "bytes": archive.exact_bytes,
                "sha256": archive.sha256,
                "member_count": archive.member_count,
            }
            for archive in ARCHIVES
        ],
        "files": {
            member.target: {
                "role": member.role,
                "archive": archive.name,
                "member": member.name,
                "bytes": member.exact_bytes,
                "sha256": member.sha256,
            }
            for archive in ARCHIVES for member in archive.members
        },
    }


def _expected_files() -> dict[str, MemberPin]:
    return {member.target: member for archive in ARCHIVES for member in archive.members}


def _verify_directory_fd(directory_fd: int, display: str) -> str:
    expected = _expected_files()
    actual = set(os.listdir(directory_fd))
    wanted = set(expected) | {PROVENANCE_FILE}
    if actual != wanted:
        raise RuntimeError(f"DiffSinger exact inventory differs: missing={sorted(wanted-actual)}, extra={sorted(actual-wanted)}")
    for name, pin in expected.items():
        descriptor = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
        with os.fdopen(descriptor, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != pin.exact_bytes:
                raise RuntimeError(f"DiffSinger pinned file mismatch: {name}")
            digest = _sha256_stream(stream)
        if digest != pin.sha256:
            raise RuntimeError(f"DiffSinger pinned file mismatch: {name}")
    try:
        descriptor = os.open(
            PROVENANCE_FILE, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd
        )
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RuntimeError("DiffSinger provenance is not a regular file")
            record = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("DiffSinger provenance is unreadable") from exc
    nonce = record.get("publication_nonce")
    if not isinstance(nonce, str) or record != _provenance(nonce):
        raise RuntimeError("DiffSinger provenance differs from the pinned identity")
    return nonce


def verify_diffsinger_assets(root: Path) -> dict[str, str]:
    root = Path(root).absolute()
    _assert_unlinked(root)
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        nonce = _verify_directory_fd(descriptor, str(root))
    finally:
        os.close(descriptor)
    return {"root": str(root), "publication_nonce": nonce}


def _secure_publication_supported() -> bool:
    if not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        return False
    try:
        return getattr(ctypes.CDLL(None), "renameat2", None) is not None
    except OSError:
        return False


def _rename_name_noreplace(parent_fd: int, source_name: str, destination_name: str) -> None:
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        raise RuntimeError("Automatic DiffSinger publication requires renameat2(RENAME_NOREPLACE)")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(parent_fd, os.fsencode(source_name), parent_fd, os.fsencode(destination_name), 1) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(destination_name)
        raise OSError(error, os.strerror(error), destination_name)


def _rename_noreplace(parent_fd: int, source: Path, destination: Path) -> None:
    _rename_name_noreplace(parent_fd, source.name, destination.name)


def _open_stage_file(stage_fd: int, name: str, *, read_write: bool = False) -> int:
    if PurePosixPath(name).parts != (name,) or name in {"", ".", ".."}:
        raise RuntimeError(f"Unsafe DiffSinger target name: {name}")
    access = os.O_RDWR if read_write else os.O_WRONLY
    return os.open(name, access | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=stage_fd)


def _write_json_at(directory_fd: int, name: str, payload: dict[str, Any]) -> tuple[int, int]:
    descriptor = _open_stage_file(directory_fd, name)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        identity = _fd_identity(stream.fileno())
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return identity


def _fd_identity(descriptor: int) -> tuple[int, int]:
    metadata = os.fstat(descriptor)
    return metadata.st_dev, metadata.st_ino


def _named_identity(parent_fd: int, name: str) -> tuple[int, int] | None:
    try:
        metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(metadata.st_mode):
        return None
    return metadata.st_dev, metadata.st_ino


def _path_matches_fd(path: Path, descriptor: int) -> bool:
    try:
        metadata = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    return stat.S_ISDIR(metadata.st_mode) and (metadata.st_dev, metadata.st_ino) == _fd_identity(descriptor)


def _require_private_parent(parent_fd: int, parent: Path) -> None:
    metadata = os.fstat(parent_fd)
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_mode & 0o022:
        raise RuntimeError(f"DiffSinger publication parent must be owned by the current user and not group/world writable: {parent}")


def _remove_owned_stage(
    parent_fd: int,
    stage_fd: int,
    stage_name: str,
    identity: tuple[int, int],
    owned_files: dict[str, tuple[int, int]],
) -> bool:
    for name, file_identity in owned_files.items():
        try:
            metadata = os.stat(name, dir_fd=stage_fd, follow_symlinks=False)
        except OSError as exc:
            raise RuntimeError(f"Refusing to clean missing DiffSinger staging entry: {name}") from exc
        if not stat.S_ISREG(metadata.st_mode) or (metadata.st_dev, metadata.st_ino) != file_identity:
            raise RuntimeError(f"Refusing to clean replaced DiffSinger staging entry: {name}")
        os.unlink(name, dir_fd=stage_fd)
    if os.listdir(stage_fd):
        return False
    if _named_identity(parent_fd, stage_name) != identity:
        return False
    os.rmdir(stage_name, dir_fd=parent_fd)
    return True


def _quarantine_mismatched_destination(parent_fd: int, root_name: str, nonce: str) -> str:
    quarantine = f".{root_name}.diffsinger-foreign-{nonce}"
    _rename_name_noreplace(parent_fd, root_name, quarantine)
    return quarantine


@contextmanager
def _cooperative_sigterm():
    if threading.current_thread() is not threading.main_thread():
        # Production worker-thread calls are isolated in a child process by
        # publish_diffsinger_assets. This path remains available to injected
        # offline openers so tests can exercise the complete publisher without
        # network access; ordinary exceptions still run the owned-stage cleanup.
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def terminate(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise PublicationTerminated("DiffSinger publication terminated by SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _safe_member_name(name: str, is_directory: bool) -> bool:
    if not name or "\\" in name or name.startswith("/"):
        return False
    parts = name.split("/")
    if parts[-1] == "" and is_directory:
        parts.pop()
    return bool(parts) and all(part not in {"", ".", ".."} and ":" not in part for part in parts)


def _allowed_extra(archive: ArchivePin, info: zipfile.ZipInfo) -> bool:
    selected = {member.name for member in archive.members}
    if info.filename in selected:
        return True
    if archive.name == "0228_opencpop_ds100_rel.zip":
        # The pinned release includes this empty directory alongside reviewed WAV extras.
        if info.filename == "generated_160000_/":
            return info.is_dir() and info.file_size == 0
        return info.filename == "config.yaml" or info.filename == "generated_160000_" or (
            info.filename.startswith("generated_160000_/") and info.filename.endswith(".wav") and not info.is_dir()
        )
    if archive.name == "0102_xiaoma_pe.zip":
        return info.filename == "config.yaml"
    return False


def _validate_zip(archive: ArchivePin, bundle: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    infos = bundle.infolist()
    if len(infos) != archive.member_count:
        raise RuntimeError(f"DiffSinger ZIP member count mismatch: {archive.name}")
    names: set[str] = set()
    folded_names: set[str] = set()
    expanded = 0
    for info in infos:
        folded = info.filename.rstrip("/").casefold()
        if not _safe_member_name(info.filename, info.is_dir()) or info.filename in names or folded in folded_names:
            raise RuntimeError(f"Unsafe or duplicate DiffSinger ZIP member: {info.filename!r}")
        names.add(info.filename)
        folded_names.add(folded)
        if info.flag_bits & 0x1:
            raise RuntimeError(f"Encrypted DiffSinger ZIP member: {info.filename}")
        mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(mode)
        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise RuntimeError(f"Linked or special DiffSinger ZIP member: {info.filename}")
        if (info.is_dir() and file_type == stat.S_IFREG) or (not info.is_dir() and file_type == stat.S_IFDIR):
            raise RuntimeError(f"Inconsistent DiffSinger ZIP directory type: {info.filename}")
        if info.file_size < 0 or info.file_size > MAX_EXPANDED_BYTES:
            raise RuntimeError(f"DiffSinger ZIP member exceeds expansion limit: {info.filename}")
        expanded += info.file_size
        if expanded > MAX_EXPANDED_BYTES:
            raise RuntimeError(f"DiffSinger ZIP expansion exceeds limit: {archive.name}")
        if not _allowed_extra(archive, info):
            raise RuntimeError(f"Unreviewed DiffSinger ZIP member: {info.filename}")
    required = {member.name: member for member in archive.members}
    if not set(required).issubset(names):
        raise RuntimeError(f"DiffSinger ZIP is missing required members: {sorted(set(required)-names)}")
    result = {info.filename: info for info in infos if info.filename in required}
    for name, pin in required.items():
        if result[name].is_dir() or result[name].file_size != pin.exact_bytes:
            raise RuntimeError(f"DiffSinger ZIP member size mismatch: {name}")
    return result


def _stream_exact(source: BinaryIO, output: BinaryIO, exact_bytes: int, digest: str, label: str) -> None:
    hashed = hashlib.sha256()
    total = 0
    while True:
        block = source.read(min(CHUNK_BYTES, exact_bytes + 1 - total))
        if not block:
            break
        total += len(block)
        if total > exact_bytes:
            raise RuntimeError(f"DiffSinger byte limit exceeded: {label}")
        hashed.update(block)
        output.write(block)
    if total != exact_bytes or hashed.hexdigest() != digest:
        raise RuntimeError(f"DiffSinger pinned bytes mismatch: {label}")


def _download(archive: ArchivePin, descriptor: int, opener: Callable[..., Any]) -> None:
    request = urllib.request.Request(archive.url, headers={"User-Agent": "Arrietty-DiffSinger-assets/1"})
    with opener(request, timeout=120) as response, os.fdopen(descriptor, "wb", closefd=False) as output:
        _stream_exact(response, output, archive.exact_bytes, archive.sha256, archive.name)
        output.flush()
        os.fsync(output.fileno())


def _write_receipt(parent_fd: int, root: Path, nonce: str, state: str, detail: str | None) -> str:
    name = f".{root.name}.diffsinger-receipt-{nonce}.json"
    payload = {"format": FORMAT, "publication_nonce": nonce, "state": state, "target": root.name}
    if detail:
        payload["detail"] = detail
    try:
        _write_json_at(parent_fd, name, payload)
        os.fsync(parent_fd)
    except FileExistsError:
        raise RuntimeError("DiffSinger receipt nonce collision") from None
    return str(root.parent / name)


def _publish_in_main_process(root: Path) -> dict[str, str]:
    command = [sys.executable, "-m", "arrietty.assets.diffsinger", "--publish", str(root)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit {completed.returncode}"
        raise RuntimeError(f"DiffSinger publication subprocess failed: {detail}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("DiffSinger publication subprocess returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("DiffSinger publication subprocess returned an invalid receipt")
    return {str(key): str(value) for key, value in payload.items()}


def publish_diffsinger_assets(root: Path, *, opener: Callable[..., Any] = urllib.request.urlopen) -> dict[str, str]:
    root = Path(root).absolute()
    if threading.current_thread() is not threading.main_thread() and opener is urllib.request.urlopen:
        return _publish_in_main_process(root)
    _assert_unlinked(root.parent)
    if root.exists() or root.is_symlink():
        return verify_diffsinger_assets(root)
    if not _secure_publication_supported():
        raise RuntimeError("Automatic DiffSinger publication requires Linux O_NOFOLLOW and renameat2(RENAME_NOREPLACE)")
    root.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(root.parent)
    parent_fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _require_private_parent(parent_fd, root.parent)
    except BaseException:
        os.close(parent_fd)
        raise
    nonce = uuid.uuid4().hex
    stage = root.parent / f".{root.name}.diffsinger-{nonce}"
    marker_name = ".diffsinger-stage.json"
    published = False
    stage_fd: int | None = None
    identity: tuple[int, int] | None = None
    owned_files: dict[str, tuple[int, int]] = {}
    terminal_state = "failed"
    terminal_detail: str | None = None
    try:
        with _cooperative_sigterm():
            os.mkdir(stage.name, mode=0o700, dir_fd=parent_fd)
            stage_fd = os.open(stage.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
            identity = _fd_identity(stage_fd)
            owned_files[marker_name] = _write_json_at(
                stage_fd, marker_name, {"format": FORMAT, "publication_nonce": nonce, "state": "staging"}
            )
            for index, archive in enumerate(ARCHIVES):
                if _named_identity(parent_fd, stage.name) != identity:
                    raise RuntimeError("DiffSinger staging name no longer identifies the held directory")
                download_name = f".archive-{index}.zip"
                archive_fd = _open_stage_file(stage_fd, download_name, read_write=True)
                owned_files[download_name] = _fd_identity(archive_fd)
                try:
                    _download(archive, archive_fd, opener)
                    os.lseek(archive_fd, 0, os.SEEK_SET)
                    with os.fdopen(os.dup(archive_fd), "rb") as held, zipfile.ZipFile(held) as bundle:
                        selected = _validate_zip(archive, bundle)
                        for pin in archive.members:
                            output_fd = _open_stage_file(stage_fd, pin.target)
                            owned_files[pin.target] = _fd_identity(output_fd)
                            try:
                                with bundle.open(selected[pin.name], "r") as source, os.fdopen(output_fd, "wb") as output:
                                    output_fd = -1
                                    _stream_exact(source, output, pin.exact_bytes, pin.sha256, pin.name)
                                    output.flush()
                                    os.fsync(output.fileno())
                            finally:
                                if output_fd >= 0:
                                    os.close(output_fd)
                finally:
                    os.close(archive_fd)
                    os.unlink(download_name, dir_fd=stage_fd)
                    owned_files.pop(download_name, None)
            owned_files[PROVENANCE_FILE] = _write_json_at(stage_fd, PROVENANCE_FILE, _provenance(nonce))
            os.unlink(marker_name, dir_fd=stage_fd)
            owned_files.pop(marker_name)
            os.fsync(stage_fd)
            staged_nonce = _verify_directory_fd(stage_fd, str(stage))
            if staged_nonce != nonce or _named_identity(parent_fd, stage.name) != identity:
                raise RuntimeError("DiffSinger staging identity changed before publication")
            if not _path_matches_fd(root.parent, parent_fd):
                raise RuntimeError("DiffSinger publication parent pathname changed")
            try:
                _rename_noreplace(parent_fd, stage, root)
                published = True
                if _named_identity(parent_fd, root.name) != identity:
                    published = False
                    quarantine = _quarantine_mismatched_destination(parent_fd, root.name, nonce)
                    raise RuntimeError(f"DiffSinger refused substituted publication; foreign directory retained as {quarantine}")
                result_nonce = _verify_directory_fd(stage_fd, str(root))
                result_identity = identity
            except FileExistsError:
                winner_fd = os.open(root.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
                try:
                    result_identity = _fd_identity(winner_fd)
                    result_nonce = _verify_directory_fd(winner_fd, str(root))
                finally:
                    os.close(winner_fd)
            if not _path_matches_fd(root.parent, parent_fd):
                raise RuntimeError("DiffSinger publication parent pathname changed after publication")
            if _named_identity(parent_fd, root.name) != result_identity:
                if published:
                    published = False
                    quarantine = _quarantine_mismatched_destination(parent_fd, root.name, nonce)
                    raise RuntimeError(f"DiffSinger refused replaced publication; foreign directory retained as {quarantine}")
                raise RuntimeError("Concurrent DiffSinger winner changed during verification")
            terminal_state = "published" if published else "concurrent_valid_winner"
            return {"root": str(root), "publication_nonce": result_nonce}
    except BaseException as exc:
        terminal_detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if not published and stage_fd is not None and identity is not None:
                try:
                    removed = _remove_owned_stage(parent_fd, stage_fd, stage.name, identity, owned_files)
                    if not removed:
                        cleanup_error = "held DiffSinger stage was retained because its parent entry or contents changed; foreign entries preserved"
                        terminal_detail = f"{terminal_detail}; {cleanup_error}" if terminal_detail else cleanup_error
                except RuntimeError as exc:
                    terminal_detail = f"{terminal_detail}; {exc}" if terminal_detail else str(exc)
            _write_receipt(parent_fd, root, nonce, terminal_state, terminal_detail)
        finally:
            if stage_fd is not None:
                os.close(stage_fd)
        os.close(parent_fd)


def _main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--publish":
        print("usage: python -m arrietty.assets.diffsinger --publish ROOT", file=sys.stderr)
        return 2
    # Publication is launched from a runtime worker thread. On Linux, arrange
    # for loss of the parent process to deliver SIGTERM to this main-thread
    # publisher, so the same held-FD cleanup path runs before exit.
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        if os.getppid() == 1:
            raise PublicationTerminated("DiffSinger publication parent exited before startup")
    result = publish_diffsinger_assets(Path(sys.argv[2]))
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
