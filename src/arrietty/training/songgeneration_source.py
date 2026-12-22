"""Verified, isolated runtime workspace for bundled SongGeneration source."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import stat
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath
from typing import Iterator

from arrietty.config import ConfigError


SOURCE_MANIFEST_SHA256 = "3c656abc944c14d39a6eeb23460e6243d93b9421031403eede3011e0e070f61e"
SOURCE_MANIFEST_SIZE = 59227
SOURCE_REVISION = "b1b03ec93a38ae4a566ad8a22010f51dd49cb803"
SOURCE_REPOSITORY = "https://github.com/syang1993/SongGeneration"
SOURCE_FILE_COUNT = 292
_SOURCE_LOCK = threading.RLock()
_EXECUTABLE_SUFFIXES = (".py", ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib")
_ASSET_PATHS = (
    Path("ckpt"),
    Path("third_party/Qwen2-7B"),
    Path("third_party/demucs/ckpt"),
)
_AUTO_PROMPT_PATH = Path("tools/new_auto_prompt.pt")
_AUTO_PROMPT_SIZE = 14959842
_AUTO_PROMPT_SHA256 = "616dbe27c99ac8ce7447423b6baa102f8c19d35e35d9020f32ad27e9a52134e7"


def _derived_cache_paths(pins: dict[str, tuple[int, str]]) -> tuple[set[str], dict[str, re.Pattern[str]]]:
    tag = sys.implementation.cache_tag
    if not tag:
        return set(), {}
    directories: set[str] = set()
    stems: dict[str, set[str]] = {}
    for relative in pins:
        source = PurePosixPath(relative)
        if source.suffix != ".py":
            continue
        cache_dir = source.parent / "__pycache__"
        directory = cache_dir.as_posix()
        directories.add(directory)
        stems.setdefault(directory, set()).add(source.stem)
    patterns = {
        directory: re.compile(
            rf"^(?:{'|'.join(re.escape(stem) for stem in sorted(names))})\."
            rf"{re.escape(tag)}(?:\.opt-[0-9]+)?\.pyc$",
        )
        for directory, names in stems.items()
    }
    return directories, patterns


def _is_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _windows_open_unlinked(path: Path, *, directory: bool) -> int:
    """Open the entry itself, denying writes/deletion until the handle closes."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    inspect = kernel.GetFileInformationByHandleEx
    inspect.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    inspect.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL

    class AttributeTag(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING,
    # FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS.
    # Attribute-only access is exempt from Windows sharing checks, so directory
    # handles must request data/list access to prevent rename/reparse races.
    for attempt in range(5):
        handle = create(str(path), 0x80000000, 1, None, 3,
                        0x00200000 | 0x02000000, None)
        if handle != ctypes.c_void_p(-1).value:
            break
        error = ctypes.get_last_error()
        if error != 32 or attempt == 4:
            raise ctypes.WinError(error)
        # Sharing conflicts may be transient; never relax the access/share flags.
        time.sleep(0.01)
    try:
        info = AttributeTag()
        if not inspect(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & 0x400 or bool(info.attributes & 0x10) != directory:
            raise OSError(f"SongGeneration path is linked or has the wrong type: {path}")
        return handle
    except BaseException:
        close(handle)
        raise


def _windows_close(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    close = ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    if not close(handle):
        raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def _windows_directory_locks(path: Path, *, create: bool = False) -> Iterator[None]:
    """Lock every ancestor before opening its child; POSIX uses dir_fd below."""
    handles: list[int] = []
    try:
        if os.name == "nt":
            absolute = path.absolute()
            for directory in (*reversed(absolute.parents), absolute):
                if create:
                    # The preceding parent handles are already locked; never
                    # create descendants through an unchecked reparse point.
                    directory.mkdir(exist_ok=True)
                handles.append(_windows_open_unlinked(directory, directory=True))
        yield
    finally:
        for handle in reversed(handles):
            _windows_close(handle)


@contextmanager
def _posix_directory(
    path: Path, *, dir_fd: int | None = None, create: bool = False,
) -> Iterator[int]:
    """Traverse and create only relative to held, non-following directory fds."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    if dir_fd is None:
        absolute = Path(os.path.abspath(path))
        descriptor = os.open(absolute.anchor, flags)
        parts = absolute.parts[1:]
    else:
        if path.is_absolute() or ".." in path.parts:
            raise ConfigError("SongGeneration descriptor-relative path is unsafe")
        descriptor = os.dup(dir_fd)
        parts = path.parts
    descriptors = [descriptor]
    try:
        for component in parts:
            if create:
                try:
                    os.mkdir(component, 0o700, dir_fd=descriptors[-1])
                except FileExistsError:
                    pass
            descriptors.append(os.open(component, flags, dir_fd=descriptors[-1]))
        def validate() -> None:
            for index, component in enumerate(parts):
                current = os.stat(component, dir_fd=descriptors[index], follow_symlinks=False)
                opened = os.fstat(descriptors[index + 1])
                if (not stat.S_ISDIR(current.st_mode)
                        or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)):
                    raise ConfigError(f"SongGeneration directory changed during access: {path}")
        validate()
        yield descriptors[-1]
        validate()
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


@contextmanager
def _posix_file(path: Path, *, dir_fd: int, create: bool = False) -> Iterator[int]:
    """Yield an owned fd; callers duplicate it before wrapping it in a stream."""
    with _posix_directory(path.parent, dir_fd=dir_fd, create=create) as parent:
        flags = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | os.O_NONBLOCK
        flags |= os.O_WRONLY | os.O_CREAT | os.O_EXCL if create else os.O_RDONLY
        descriptor = os.open(path.name, flags, 0o600, dir_fd=parent)
        try:
            def validate() -> None:
                opened = os.fstat(descriptor)
                current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                        or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
                        or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
                    raise ConfigError(f"SongGeneration file is linked or changed: {path}")
            validate()
            yield descriptor
            validate()
        finally:
            os.close(descriptor)


def _fd_stream(descriptor: int, mode: str):
    """Transfer a duplicated fd to a stream, closing it if construction fails."""
    duplicate = os.dup(descriptor)
    try:
        return os.fdopen(duplicate, mode, buffering=0)
    except BaseException:
        os.close(duplicate)
        raise


def _copy_pinned(incoming, output, size: int, expected: str, label: str, *, descriptor=None) -> None:
    """Read at most size+1 bytes and never write an overrun to the destination."""
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ConfigError(f"{label} identity mismatch: invalid size pin")
    def snapshot():
        if descriptor is None:
            return None
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ConfigError(f"{label} identity mismatch: type, links or size changed")
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    before = snapshot()
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        block = incoming.read(min(1 << 20, remaining))
        if not block or len(block) > remaining:
            raise ConfigError(f"{label} identity mismatch: truncated or oversized read")
        digest.update(block)
        if output.write(block) != len(block):
            raise ConfigError(f"{label} identity mismatch: incomplete write")
        remaining -= len(block)
    if incoming.read(1):
        raise ConfigError(f"{label} identity mismatch: oversized input")
    if snapshot() != before or digest.hexdigest() != expected:
        raise ConfigError(f"{label} identity mismatch: bytes or file identity changed")


@contextmanager
def _pinned_input(path: Path):
    """Open a regular input without following links or blocking on a POSIX FIFO."""
    if os.name != "nt":
        with _posix_directory(path.parent) as parent, _posix_file(Path(path.name), dir_fd=parent) as descriptor:
            with open(descriptor, "rb", buffering=0, closefd=False) as incoming:
                yield incoming
        return
    import msvcrt

    with _windows_directory_locks(path.parent):
        handle = _windows_open_unlinked(path, directory=False)
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _windows_close(handle)
            raise
        try:
            incoming = open(descriptor, "rb", buffering=0)
        except BaseException:
            os.close(descriptor)
            raise
        with incoming:
            yield incoming


def _pinned_bytes(path: Path, size: int, digest: str, label: str) -> bytes:
    with _pinned_input(path) as incoming, io.BytesIO() as output:
        _copy_pinned(incoming, output, size, digest, label, descriptor=incoming.fileno())
        return output.getvalue()


def _assert_unlinked(path: Path, boundary: Path) -> None:
    current, stop = path.absolute(), boundary.absolute()
    while True:
        if _is_link(current):
            raise ConfigError(f"SongGeneration source path is linked: {current}")
        if current == stop:
            return
        if current.parent == current:
            raise ConfigError("SongGeneration source path is outside its trusted root")
        current = current.parent


class _VerifiedSourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname: str, path: str, root: Path, pins: dict[str, tuple[int, str]]):
        super().__init__(fullname, path)
        self.root = root
        self.pins = pins

    def get_code(self, fullname: str):
        path = Path(self.get_filename(fullname))
        try:
            _assert_unlinked(path, self.root)
            relative = path.resolve(strict=True).relative_to(self.root).as_posix()
            size, digest = self.pins[relative]
        except ConfigError:
            raise
        except (KeyError, OSError, ValueError) as exc:
            raise ImportError(f"SongGeneration source is outside the verified inventory: {path}") from exc
        try:
            payload = _pinned_bytes(path, size, digest, f"SongGeneration source {relative}")
        except (ConfigError, OSError) as exc:
            raise ImportError(f"SongGeneration source changed after verification: {relative}") from exc
        return self.source_to_code(payload, str(path))


class _VerifiedSourceFinder(importlib.abc.MetaPathFinder):
    """Resolve owned names only from verified workspace source, including namespaces."""

    def __init__(
        self, root: Path, flow: Path, pins: dict[str, tuple[int, str]], prefixes: set[str],
    ) -> None:
        self.root = root
        self.flow = flow
        self.pins = pins
        self.prefixes = prefixes
        self.package_dirs = {
            str(PurePosixPath(relative).parent)
            for relative in pins
        }
        self.package_dirs.update(
            ancestor.as_posix()
            for relative in pins
            for ancestor in PurePosixPath(relative).parents
            if ancestor.as_posix() != "."
        )

    def find_spec(self, fullname: str, path: object = None, target: object = None):
        del target
        if fullname.split(".", 1)[0] not in self.prefixes:
            return None
        leaf = fullname.rsplit(".", 1)[-1]
        if path is None:
            bases = (self.flow, self.root)
        else:
            try:
                bases = tuple(Path(entry) for entry in path)  # type: ignore[union-attr]
            except TypeError as exc:
                raise ImportError(f"SongGeneration owned import has invalid search path: {fullname}") from exc
        for base in bases:
            try:
                _assert_unlinked(base, self.root)
                base.resolve(strict=True).relative_to(self.root)
            except (ConfigError, OSError, ValueError) as exc:
                raise ImportError(
                    f"SongGeneration owned import attempted a foreign search path: {fullname}"
                ) from exc
            module_path = base / f"{leaf}.py"
            package_path = base / leaf
            init_path = package_path / "__init__.py"
            for candidate, is_package in ((module_path, False), (init_path, True)):
                try:
                    relative = candidate.relative_to(self.root).as_posix()
                except ValueError:
                    continue
                if relative not in self.pins:
                    continue
                loader = _VerifiedSourceLoader(fullname, str(candidate), self.root, self.pins)
                return importlib.util.spec_from_file_location(
                    fullname, candidate, loader=loader,
                    submodule_search_locations=[str(package_path)] if is_package else None,
                )
            try:
                relative_dir = package_path.relative_to(self.root).as_posix()
            except ValueError:
                continue
            if relative_dir in self.package_dirs and package_path.is_dir():
                spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
                spec.submodule_search_locations = [str(package_path)]
                return spec
        raise ModuleNotFoundError(
            f"SongGeneration owned module is absent from verified source: {fullname}",
            name=fullname,
        )


def verify_songgeneration_source(root: Path) -> tuple[Path, dict[str, tuple[int, str]]]:
    supplied = Path(root)
    try:
        _assert_unlinked(supplied, Path(supplied.absolute().anchor))
        resolved = supplied.resolve(strict=True)
        manifest_path = resolved / "SOURCE_MANIFEST.json"
        _assert_unlinked(manifest_path, resolved)
        if manifest_path.stat(follow_symlinks=False).st_nlink != 1:
            raise ConfigError("SongGeneration source manifest is hard linked")
        manifest_bytes = _pinned_bytes(
            manifest_path, SOURCE_MANIFEST_SIZE, SOURCE_MANIFEST_SHA256,
            "SongGeneration source manifest digest",
        )
        manifest = json.loads(manifest_bytes)
        files = manifest["files"]
    except ConfigError:
        raise
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ConfigError("SongGeneration requires its exact trusted source manifest") from exc
    if (manifest.get("format") != "arrietty-songgeneration-source-v1"
            or manifest.get("repository") != SOURCE_REPOSITORY
            or manifest.get("revision") != SOURCE_REVISION
            or manifest.get("license") != "SongGeneration custom noncommercial terms"
            or not isinstance(files, list) or len(files) != SOURCE_FILE_COUNT
            or any(not isinstance(item, dict) for item in files)):
        raise ConfigError("SongGeneration source manifest does not match the reviewed release")
    paths = [item.get("path") for item in files]
    if (len(set(paths)) != SOURCE_FILE_COUNT
            or len({path.casefold() for path in paths if isinstance(path, str)}) != SOURCE_FILE_COUNT):
        raise ConfigError("SongGeneration source manifest path inventory changed")
    pins: dict[str, tuple[int, str]] = {}
    for item in files:
        relative_text, size, digest = item.get("path"), item.get("bytes"), item.get("sha256")
        if (not isinstance(relative_text, str) or "\\" in relative_text
                or not isinstance(size, int) or isinstance(size, bool) or size < 0
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ConfigError("SongGeneration source manifest contains an invalid record")
        posix = PurePosixPath(relative_text)
        if posix.is_absolute() or ".." in posix.parts or posix.as_posix() != relative_text:
            raise ConfigError("SongGeneration source manifest contains an unsafe path")
        path = resolved.joinpath(*posix.parts)
        _assert_unlinked(path, resolved)
        try:
            stat_result = path.stat(follow_symlinks=False)
            _pinned_bytes(path, size, digest, f"SongGeneration source {relative_text}")
        except OSError as exc:
            raise ConfigError(f"SongGeneration source is missing {relative_text}") from exc
        if (not stat.S_ISREG(stat_result.st_mode) or stat_result.st_nlink != 1 or stat_result.st_size != size
                ):
            raise ConfigError(f"SongGeneration source identity mismatch: {relative_text}")
        pins[relative_text] = (size, digest)
    allowed = set(pins) | {"SOURCE_MANIFEST.json"}
    allowed_dirs = {""}
    for relative in allowed:
        parent = PurePosixPath(relative).parent
        while parent.as_posix() != ".":
            allowed_dirs.add(parent.as_posix())
            parent = parent.parent
    cache_dirs, cache_patterns = _derived_cache_paths(pins)
    for path in resolved.rglob("*"):
        relative = path.relative_to(resolved).as_posix()
        if _is_link(path):
            raise ConfigError(f"SongGeneration source contains an unexpected link: {relative}")
        if path.is_dir():
            if relative not in allowed_dirs and relative not in cache_dirs:
                raise ConfigError(f"SongGeneration source contains an unexpected directory: {relative}")
            continue
        relative_path = PurePosixPath(relative)
        if relative_path.parent.as_posix() in cache_dirs:
            pattern = cache_patterns.get(relative_path.parent.as_posix())
            cache_stat = path.stat(follow_symlinks=False)
            if (not stat.S_ISREG(cache_stat.st_mode) or cache_stat.st_nlink != 1 or pattern is None
                    or pattern.fullmatch(relative_path.name) is None):
                raise ConfigError(f"SongGeneration source contains an unexpected cache file: {relative}")
            continue
        if not path.is_file() or relative not in allowed:
            kind = "executable code" if relative.lower().endswith(_EXECUTABLE_SUFFIXES) else "file"
            raise ConfigError(f"SongGeneration source contains an unexpected {kind}: {relative}")
    return resolved, pins


def _copy_verified_source(
    source: Path, workspace: Path, pins: dict[str, tuple[int, str]],
) -> None:
    if os.name != "nt":
        with _posix_directory(source) as source_fd, _posix_directory(workspace.parent) as parent_fd:
            os.mkdir(workspace.name, 0o700, dir_fd=parent_fd)
            with _posix_directory(Path(workspace.name), dir_fd=parent_fd) as workspace_fd:
                for relative in (*pins, "SOURCE_MANIFEST.json"):
                    with _posix_file(Path(relative), dir_fd=source_fd) as incoming, _posix_file(
                        Path(relative), dir_fd=workspace_fd, create=True,
                    ) as target:
                        with open(incoming, "rb", buffering=0, closefd=False) as reader, open(
                            target, "wb", closefd=False,
                        ) as writer:
                            size, digest = pins.get(relative, (SOURCE_MANIFEST_SIZE, SOURCE_MANIFEST_SHA256))
                            _copy_pinned(reader, writer, size, digest, f"SongGeneration source {relative}",
                                         descriptor=incoming)
        return
    with _windows_directory_locks(workspace.parent):
        workspace.mkdir()
    for relative in (*pins, "SOURCE_MANIFEST.json"):
        incoming = source.joinpath(*PurePosixPath(relative).parts)
        target = workspace.joinpath(*PurePosixPath(relative).parts)
        with _windows_directory_locks(target.parent, create=True):
            _assert_unlinked(target.parent, workspace)
            with _pinned_input(incoming) as reader, target.open("xb") as writer:
                size, digest = pins.get(relative, (SOURCE_MANIFEST_SIZE, SOURCE_MANIFEST_SHA256))
                _copy_pinned(reader, writer, size, digest, f"SongGeneration source {relative}",
                             descriptor=reader.fileno())


def _wire_assets_posix(workspace: Path, checkpoints_dir: Path) -> None:
    runtime = Path(checkpoints_dir).absolute() / "songgeneration_runtime"
    with _posix_directory(workspace) as workspace_fd, _posix_directory(runtime) as runtime_fd:
        for relative in _ASSET_PATHS:
            try:
                with _posix_directory(relative, dir_fd=runtime_fd), _posix_directory(
                    relative.parent, dir_fd=workspace_fd, create=True,
                ) as parent:
                    os.symlink(str(runtime / relative), relative.name, dir_fd=parent)
            except OSError as exc:
                raise ConfigError(
                    f"Could not wire SongGeneration runtime model data; runtime model data is missing or linked: {relative}"
                ) from exc
        try:
            with _posix_file(_AUTO_PROMPT_PATH, dir_fd=runtime_fd) as descriptor:
                with _fd_stream(descriptor, "rb") as incoming, tempfile.TemporaryFile(mode="w+b", buffering=0) as held:
                    if os.fstat(descriptor).st_size != _AUTO_PROMPT_SIZE:
                        raise ConfigError("SongGeneration auto-prompt table has the wrong size")
                    _copy_pinned(incoming, held, _AUTO_PROMPT_SIZE, _AUTO_PROMPT_SHA256,
                                 "SongGeneration auto-prompt table", descriptor=descriptor)
                    held.seek(0)
                    with _posix_file(_AUTO_PROMPT_PATH, dir_fd=workspace_fd, create=True) as target:
                        with open(target, "wb", closefd=False) as output:
                            _copy_pinned(held, output, _AUTO_PROMPT_SIZE, _AUTO_PROMPT_SHA256,
                                         "SongGeneration held auto-prompt table")
        except (OSError, ConfigError) as exc:
            raise ConfigError(f"Could not wire SongGeneration auto-prompt table: {exc}") from exc


def _wire_assets(workspace: Path, checkpoints_dir: Path) -> None:
    if os.name != "nt":
        try:
            _wire_assets_posix(workspace, checkpoints_dir)
        except OSError as exc:
            raise ConfigError(f"Could not wire SongGeneration runtime model data: {exc}") from exc
        return
    checkpoints_root = Path(checkpoints_dir).absolute()
    runtime = checkpoints_root / "songgeneration_runtime"
    for relative in _ASSET_PATHS:
        source = runtime / relative
        target = workspace / relative
        if not source.is_dir() or _is_link(source):
            raise ConfigError(f"SongGeneration runtime model data is missing or linked: {source}")
        if target.exists() or _is_link(target):
            raise ConfigError(f"SongGeneration source overlaps runtime model data: {relative.as_posix()}")
        try:
            with _windows_directory_locks(source), _windows_directory_locks(target.parent, create=True):
                _assert_unlinked(source, Path(source.anchor))
                _assert_unlinked(target.parent, workspace)
                target.symlink_to(source, target_is_directory=True)
        except OSError as exc:
            raise ConfigError(f"Could not wire SongGeneration runtime model data at {target}: {exc}") from exc

    source = runtime / _AUTO_PROMPT_PATH
    target = workspace / _AUTO_PROMPT_PATH
    try:
        with ExitStack() as guards:
            import msvcrt

            guards.enter_context(_windows_directory_locks(source.parent))
            handle = _windows_open_unlinked(source, directory=False)
            try:
                descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                _windows_close(handle)
                raise
            try:
                incoming = os.fdopen(descriptor, "rb", buffering=0)
            except BaseException:
                os.close(descriptor)
                raise
            with incoming, tempfile.TemporaryFile(mode="w+b", buffering=0) as held:
                opened = os.fstat(incoming.fileno())
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                        or opened.st_size != _AUTO_PROMPT_SIZE):
                    raise ConfigError(f"SongGeneration auto-prompt table is missing or has the wrong size: {source}")
                _copy_pinned(incoming, held, _AUTO_PROMPT_SIZE, _AUTO_PROMPT_SHA256,
                             "SongGeneration auto-prompt table", descriptor=incoming.fileno())
                after = source.lstat()
                if _is_link(source) or after.st_nlink != 1 or not stat.S_ISREG(after.st_mode) or (
                    after.st_dev, after.st_ino
                ) != (opened.st_dev, opened.st_ino):
                    raise ConfigError(f"SongGeneration auto-prompt table changed during verification: {source}")
                if target.exists() or target.is_symlink():
                    raise ConfigError(f"SongGeneration source overlaps runtime model data: {_AUTO_PROMPT_PATH.as_posix()}")
                guards.enter_context(_windows_directory_locks(target.parent, create=True))
                _assert_unlinked(target.parent, workspace)
                held.seek(0)
                with target.open("xb") as output:
                    _copy_pinned(held, output, _AUTO_PROMPT_SIZE, _AUTO_PROMPT_SHA256,
                                 "SongGeneration held auto-prompt table")
    except ConfigError:
        raise
    except OSError as exc:
        raise ConfigError(f"Could not wire SongGeneration auto-prompt table at {target}: {exc}") from exc


def _owned_prefixes(root: Path) -> set[str]:
    flow = root / "codeclm" / "tokenizer" / "Flow1dVAE"
    prefixes = {
        path.name if path.is_dir() else path.stem
        for path in root.iterdir() if path.is_dir() or path.suffix == ".py"
    }
    prefixes.update(path.name for path in flow.iterdir() if path.is_dir())
    prefixes.update(path.stem for path in flow.iterdir() if path.suffix == ".py")
    return prefixes


@contextmanager
def songgeneration_source_workspace(
    source_root: Path, checkpoints_dir: Path,
) -> Iterator[Path]:
    """Yield an owned source copy with assets wired and isolated imports active."""
    with _SOURCE_LOCK:
        verified_root, _pins = verify_songgeneration_source(source_root)
        with tempfile.TemporaryDirectory(prefix="arrietty-songgeneration-") as temporary:
            workspace = Path(temporary) / "SongGeneration"
            _copy_verified_source(verified_root, workspace, _pins)
            workspace, pins = verify_songgeneration_source(workspace)
            _wire_assets(workspace, checkpoints_dir)
            flow = workspace / "codeclm" / "tokenizer" / "Flow1dVAE"
            prefixes = _owned_prefixes(workspace)
            existing = {name: module for name, module in sys.modules.items()
                        if name.split(".", 1)[0] in prefixes}
            source_dirs = sorted(
                {workspace, flow} | {(workspace / relative).parent for relative in pins
                                     if relative.endswith(".py")},
                key=lambda path: (len(path.parts), str(path)),
            )
            before_path = list(sys.path)
            before_meta_path = list(sys.meta_path)
            before_cwd = Path.cwd()
            saved_importers = dict(sys.path_importer_cache)

            def loader(fullname: str, path: str):
                return _VerifiedSourceLoader(fullname, path, workspace, pins)

            try:
                for name in tuple(sys.modules):
                    if name.split(".", 1)[0] in prefixes:
                        sys.modules.pop(name, None)
                for path in source_dirs:
                    sys.path_importer_cache[str(path)] = importlib.machinery.FileFinder(
                        str(path), (loader, importlib.machinery.SOURCE_SUFFIXES),
                    )
                sys.meta_path.insert(
                    0, _VerifiedSourceFinder(workspace, flow, pins, prefixes),
                )
                sys.path[:] = [str(flow), str(workspace), *before_path]
                os.chdir(workspace)
                yield workspace
            finally:
                cwd_error: BaseException | None = None
                try:
                    os.chdir(before_cwd)
                except BaseException as exc:
                    cwd_error = exc
                finally:
                    sys.path[:] = before_path
                    sys.meta_path[:] = before_meta_path
                    for name in tuple(sys.modules):
                        if name.split(".", 1)[0] in prefixes:
                            sys.modules.pop(name, None)
                    sys.modules.update(existing)
                    sys.path_importer_cache.clear()
                    sys.path_importer_cache.update(saved_importers)
                if cwd_error is not None:
                    raise cwd_error
