from __future__ import annotations

import os
import stat
import struct
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arrietty.training.runtime_state import ManagedRun

LOG_LIMIT = 128 * 1024
_HEADER = struct.Struct("<4sQ")
LOG_HEADER_SIZE = _HEADER.size
_MAGIC = b"ARL1"
_NOTICE_LIMIT = 256


def _path(output_dir: Path, stream: str) -> Path:
    if stream not in {"stdout", "stderr"}:
        raise ValueError("Invalid log stream")
    return output_dir / f".run-{stream}.log"


def append_run_log(managed: ManagedRun, stream: str, text: str) -> None:
    """Keep a bounded UTF-8 tail in a fixed-size circular file."""
    if not text:
        return
    path = _path(managed.record.output_dir, stream)
    with managed.condition:
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        if path.is_symlink():
            raise OSError("Run log path is a symlink")
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "r+b") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise OSError("Run log is not a regular file")
            header = handle.read(_HEADER.size)
            if not header:
                total = 0
            elif len(header) == _HEADER.size and header[:4] == _MAGIC:
                _, total = _HEADER.unpack(header)
            else:
                raise OSError("Invalid run log header")
            for offset in range(0, len(text), 32768):
                data = text[offset:offset + 32768].encode("utf-8", errors="replace")
                position = total % LOG_LIMIT
                first = min(len(data), LOG_LIMIT - position)
                handle.seek(_HEADER.size + position)
                handle.write(data[:first])
                if first < len(data):
                    handle.seek(_HEADER.size)
                    handle.write(data[first:])
                total += len(data)
                handle.seek(0)
                handle.write(_HEADER.pack(_MAGIC, total))
        now = time.monotonic()
        if (managed.log_notice_counts.get(stream, 0) < _NOTICE_LIMIT
                and now - managed.log_notice_times.get(stream, float("-inf")) >= 1):
            from arrietty.training.runtime_io import emit_run_event

            emit_run_event(managed, level="info", kind="raw_log", message=f"{stream} updated",
                           payload={"stream": stream})
            managed.log_notice_times[stream] = now
            managed.log_notice_counts[stream] = managed.log_notice_counts.get(stream, 0) + 1


def read_run_logs(output_dir: Path) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for stream in ("stdout", "stderr"):
        path = _path(output_dir, stream)
        result[stream] = {"text": "", "truncated": False}
        try:
            if path.is_symlink():
                continue
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags)
            with os.fdopen(fd, "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    continue
                header = handle.read(_HEADER.size)
                if len(header) != _HEADER.size or header[:4] != _MAGIC:
                    continue
                _, total = _HEADER.unpack(header)
                count = min(total, LOG_LIMIT)
                start = (total - count) % LOG_LIMIT
                first = min(count, LOG_LIMIT - start)
                handle.seek(_HEADER.size + start)
                data = handle.read(first)
                if first < count:
                    handle.seek(_HEADER.size)
                    data += handle.read(count - first)
            result[stream] = {"text": data.decode("utf-8", errors="replace"),
                              "truncated": total > LOG_LIMIT}
        except FileNotFoundError:
            pass
    return result
