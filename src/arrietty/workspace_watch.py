"""Workspace-scoped watch-folder scanner.

The watched input and output roots are fixed by the workspace. Workflow JSON can
change extensions and timing policy, but never the directories themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Any

WATCH_INBOX_DIRNAME = "watch_inbox"
WATCH_OUTBOX_DIRNAME = "watch_outbox"


@dataclass
class WatchFolderConfig:
    enabled: bool = False
    file_extensions: str = ".wav,.mid,.abc"
    poll_interval_seconds: float = 5.0
    debounce_seconds: float = 2.0
    auto_launch_mode: str = "compile_only"

    def extensions(self) -> set[str]:
        values = set()
        for raw in str(self.file_extensions or "").split(","):
            item = raw.strip().lower()
            if not item:
                continue
            values.add(item if item.startswith(".") else f".{item}")
        return values or {".wav", ".mid", ".abc"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "file_extensions": self.file_extensions,
            "poll_interval_seconds": self.poll_interval_seconds,
            "debounce_seconds": self.debounce_seconds,
            "auto_launch_mode": self.auto_launch_mode,
            "extensions": sorted(self.extensions()),
        }


@dataclass
class _WatchState:
    root: Path
    config: WatchFolderConfig = field(default_factory=WatchFolderConfig)
    discovered: dict[str, tuple[int, int]] = field(default_factory=dict)
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    last_scan_at: str | None = None


_LOCK = threading.RLock()
_WORKSPACES: dict[Path, _WatchState] = {}


def watch_inbox_dir(root: Path) -> Path:
    return Path(root).expanduser().resolve() / WATCH_INBOX_DIRNAME


def watch_outbox_dir(root: Path) -> Path:
    return Path(root).expanduser().resolve() / WATCH_OUTBOX_DIRNAME


def _state_for(root: Path) -> _WatchState:
    resolved = Path(root).expanduser().resolve()
    state = _WORKSPACES.get(resolved)
    if state is None:
        state = _WatchState(root=resolved)
        _WORKSPACES[resolved] = state
    return state


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


def configure_watch_folder(root: Path, params: dict[str, Any]) -> dict[str, Any]:
    """Update watch policy for one workspace in a thread-safe manner."""
    with _LOCK:
        state = _state_for(root)
        config = state.config
        if "enabled" in params:
            config.enabled = bool(params["enabled"])
        if "file_extensions" in params:
            config.file_extensions = str(params["file_extensions"] or "")
        if "poll_interval_seconds" in params:
            config.poll_interval_seconds = _clamp(params["poll_interval_seconds"], config.poll_interval_seconds, 2.0, 60.0)
        if "debounce_seconds" in params:
            config.debounce_seconds = _clamp(params["debounce_seconds"], config.debounce_seconds, 1.0, 30.0)
        if "auto_launch_mode" in params:
            mode = str(params["auto_launch_mode"] or "compile_only")
            config.auto_launch_mode = mode if mode in {"compile_only", "enqueue_job"} else "compile_only"
        return _status_dict(state)


def _scan_safe_files(inbox: Path) -> tuple[list[Path], list[str]]:
    errors: list[str] = []
    if not inbox.exists():
        return [], errors
    if inbox.is_symlink() or not inbox.is_dir():
        return [], ["watch_inbox must be a plain directory; symlinks are rejected."]
    files: list[Path] = []
    for directory, subdirectories, names in os.walk(inbox, followlinks=False):
        current = Path(directory)
        kept = []
        for name in subdirectories:
            candidate = current / name
            if candidate.is_symlink():
                errors.append(f"Rejected symlinked watch directory: {candidate.relative_to(inbox).as_posix()}")
            else:
                kept.append(name)
        subdirectories[:] = kept
        for name in names:
            path = current / name
            try:
                relative = path.relative_to(inbox).as_posix()
                if path.is_symlink():
                    errors.append(f"Rejected symlinked watch file: {relative}")
                    continue
                resolved = path.resolve()
                resolved.relative_to(inbox.resolve())
                if resolved.is_file():
                    files.append(resolved)
            except (OSError, ValueError) as exc:
                errors.append(f"Rejected unsafe watch file {path.name}: {exc}")
    return sorted(files), errors


def scan_watch_folder(root: Path, *, force: bool = True) -> dict[str, Any]:
    """Scan the fixed inbox once and return newly settled, deduplicated entries."""
    with _LOCK:
        state = _state_for(root)
        inbox = watch_inbox_dir(state.root)
        files, errors = _scan_safe_files(inbox)
        state.errors = errors
        extensions = state.config.extensions()
        now = time.time()
        new_entries: list[dict[str, Any]] = []
        if force or state.config.enabled:
            for path in files:
                try:
                    relative = path.relative_to(inbox.resolve()).as_posix()
                    if path.suffix.lower() not in extensions:
                        continue
                    stat = path.stat()
                    fingerprint = (int(stat.st_mtime_ns), int(stat.st_size))
                    if state.discovered.get(relative) == fingerprint:
                        continue
                    # Debounce is measured against the file's own last mutation:
                    # a file still being copied changes mtime and is postponed.
                    if now - float(stat.st_mtime) < state.config.debounce_seconds:
                        continue
                    entry = {
                        "path": str(path),
                        "relative_path": relative,
                        "size_bytes": int(stat.st_size),
                        "mtime_ns": int(stat.st_mtime_ns),
                        "extension": path.suffix.lower(),
                        "outbox_dir": str(watch_outbox_dir(state.root)),
                        "auto_launch_mode": state.config.auto_launch_mode,
                        "detected_at": _now_iso(),
                    }
                    state.discovered[relative] = fingerprint
                    state.entries[relative] = entry
                    new_entries.append(dict(entry))
                except OSError as exc:
                    errors.append(f"{path}: {exc}")
        state.errors = errors
        state.last_scan_at = _now_iso()
        result = _status_dict(state)
        result["new_entries"] = new_entries
        result["new_count"] = len(new_entries)
        return result


def watch_status(root: Path) -> dict[str, Any]:
    with _LOCK:
        return _status_dict(_state_for(root))


def _status_dict(state: _WatchState) -> dict[str, Any]:
    inbox = watch_inbox_dir(state.root)
    outbox = watch_outbox_dir(state.root)
    return {
        "inbox_dir": str(inbox),
        "outbox_dir": str(outbox),
        "inbox_exists": inbox.is_dir() and not inbox.is_symlink(),
        "outbox_exists": outbox.is_dir() and not outbox.is_symlink(),
        "config": state.config.to_dict(),
        "detected_count": len(state.entries),
        "entries": [dict(state.entries[key]) for key in sorted(state.entries)],
        "errors": list(state.errors),
        "last_scan_at": state.last_scan_at,
    }


def reset_watch_registry(root: Path | None = None) -> None:
    """Test helper clearing per-workspace watcher state."""
    with _LOCK:
        if root is None:
            _WORKSPACES.clear()
        else:
            _WORKSPACES.pop(Path(root).expanduser().resolve(), None)
