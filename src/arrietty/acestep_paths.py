from __future__ import annotations

import ntpath
import os
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

PathValue = str | os.PathLike[str] | None
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True, slots=True)
class _NamedPath:
    name: str
    text: str
    windows: bool
    drive: str | None


def acestep_effective_tensor_cache_root(
    cache_dir: str | os.PathLike[str], model_variant: str
) -> PurePath:
    """Return the cache prefix known before its content-addressed key is built."""
    text = os.fsdecode(os.fspath(cache_dir))
    if _uses_windows_syntax(cache_dir, text):
        return PureWindowsPath(text) / "acestep" / model_variant
    return Path(text) / "acestep" / model_variant


def validate_acestep_path_roots(paths: Mapping[str, PathValue]) -> PurePath:
    """Return the lexical common root, rejecting incompatible Windows roots.

    The helper performs no filesystem reads or writes. Windows drive and UNC
    syntax is parsed with ntpath even when running on POSIX. POSIX paths retain
    POSIX separator semantics, including backslashes in ordinary filenames.
    """
    named: list[_NamedPath] = []
    for name, value in paths.items():
        if value is None:
            continue
        text = os.fsdecode(os.fspath(value))
        windows = _uses_windows_syntax(value, text)
        drive = ntpath.splitdrive(text)[0] if windows else ""
        named.append(
            _NamedPath(
                name=str(name),
                text=text,
                windows=windows,
                drive=ntpath.normcase(drive) if drive else None,
            )
        )

    if not named:
        if os.name == "nt":
            return PureWindowsPath(os.getcwd())
        return PurePosixPath(os.getcwd())

    windows_paths = [item for item in named if item.windows]
    posix_paths = [item for item in named if not item.windows]
    if windows_paths and posix_paths:
        _raise_conflict(
            "the paths mix Windows and POSIX roots",
            windows_paths[0],
            posix_paths[0],
        )

    if windows_paths:
        rooted = [item for item in windows_paths if item.drive is not None]
        if rooted:
            first = rooted[0]
            other = next(
                (item for item in rooted[1:] if item.drive != first.drive),
                None,
            )
            if other is not None:
                _raise_conflict(
                    "the paths do not share one Windows drive or UNC share",
                    first,
                    other,
                )

        try:
            root = ntpath.commonpath(
                [ntpath.normpath(item.text) for item in windows_paths]
            )
        except ValueError:
            root = _windows_drive_root(rooted[0].drive) if rooted else ntpath.curdir
        return PureWindowsPath(root or ntpath.curdir)

    absolute = [posixpath.abspath(item.text) for item in posix_paths]
    return PurePosixPath(posixpath.commonpath(absolute))


def _uses_windows_syntax(value: object, text: str) -> bool:
    return (
        isinstance(value, PureWindowsPath)
        or _DRIVE_PREFIX.match(text) is not None
        or text.startswith(ntpath.sep)
    )


def _windows_drive_root(drive: str | None) -> str:
    if not drive:
        return ntpath.curdir
    return ntpath.join(drive, ntpath.sep)


def _raise_conflict(reason: str, first: _NamedPath, second: _NamedPath) -> None:
    fix = (
        "Put all ACE-Step output, dataset, checkpoint, tensor/cache, and consumed "
        "audio paths under one common root (on Windows, the same drive or one "
        "UNC share); the subprocess cwd must be their shared safe ancestor."
    )
    raise ValueError(
        f"ACE-Step path preflight failed: {reason}. Conflicting paths: "
        f"{first.name} ({first.text}) and {second.name} ({second.text}). {fix}"
    )
