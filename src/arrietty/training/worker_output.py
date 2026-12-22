from __future__ import annotations

import codecs
import os
import sys
import threading

from arrietty.training.run_logs import append_run_log


def _set_standard_handle(fd: int) -> None:
    if sys.platform != "win32":
        return
    import ctypes
    import msvcrt

    set_handle = ctypes.windll.kernel32.SetStdHandle
    set_handle.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    set_handle.restype = ctypes.c_int
    if not set_handle(0xFFFFFFF5 if fd == 1 else 0xFFFFFFF4, msvcrt.get_osfhandle(fd)):
        raise OSError("Could not redirect worker standard handle")


class _ByteWriter:
    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.lock = threading.Lock()

    def write(self, data: bytes) -> int:
        view = memoryview(data)
        size = len(view)
        with self.lock:
            while view:
                view = view[os.write(self.fd, view):]
        return size

    def flush(self) -> None:
        pass


class _TextWriter:
    encoding = "utf-8"
    errors = "replace"

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.buffer = _ByteWriter(fd)

    def write(self, text: str) -> int:
        for offset in range(0, len(text), 32768):
            self.buffer.write(text[offset:offset + 32768].encode(self.encoding, self.errors))
        return len(text)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self.fd

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True


class WorkerOutputCapture:
    """Keep the protocol on its own descriptor and drain both inherited streams."""

    def __init__(self, managed) -> None:
        self.managed = managed
        self.saved: dict[int, int] = {}
        self.readers: list[threading.Thread] = []
        self.errors: list[BaseException] = []
        self.marker = b"\x00arrietty-end-" + os.urandom(24).hex().encode() + b"\x00"
        self.drained = False
        self.protocol = None

    def __enter__(self):
        try:
            sys.__stdout__.flush()
            sys.__stderr__.flush()
            self.saved = {1: os.dup(1), 2: os.dup(2)}
            self.protocol = os.fdopen(os.dup(self.saved[1]), "w", encoding="utf-8", buffering=1)
            for fd, stream in ((1, "stdout"), (2, "stderr")):
                read_fd, write_fd = os.pipe()
                try:
                    os.dup2(write_fd, fd)
                    _set_standard_handle(fd)
                finally:
                    os.close(write_fd)
                reader = threading.Thread(target=self._drain, args=(read_fd, stream), daemon=True)
                reader.start()
                self.readers.append(reader)
            return self
        except BaseException:
            self._restore()
            raise

    def _drain(self, fd: int, stream: str) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = b""
        failed = False

        def capture(data: bytes, *, final: bool = False) -> None:
            nonlocal failed
            text = decoder.decode(data, final=final)
            if text and not failed:
                try:
                    append_run_log(self.managed, stream, text)
                except BaseException as exc:
                    self.errors.append(exc)
                    failed = True

        try:
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    capture(pending, final=True)
                    break
                pending += chunk
                end = pending.find(self.marker)
                if end >= 0:
                    capture(pending[:end], final=True)
                    break
                keep = next((size for size in range(min(len(pending), len(self.marker) - 1), 0, -1)
                             if pending.endswith(self.marker[:size])), 0)
                capture(pending[:-keep] if keep else pending)
                pending = pending[-keep:] if keep else b""
        except BaseException as exc:
            self.errors.append(exc)
        finally:
            os.close(fd)

    def drain(self) -> None:
        if self.drained:
            return
        self.drained = True
        for fd in (1, 2):
            os.write(fd, self.marker)
        for reader in self.readers:
            reader.join(timeout=5)
            if reader.is_alive():
                self.errors.append(RuntimeError("Worker output drain timed out"))
        if self.errors:
            raise RuntimeError("Could not capture worker output") from self.errors[0]

    def _restore(self) -> None:
        for fd, saved in self.saved.items():
            os.dup2(saved, fd)
            _set_standard_handle(fd)
            os.close(saved)
        self.saved.clear()
        if self.protocol is not None:
            self.protocol.close()
            self.protocol = None

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None:
                self.drain()
        finally:
            self._restore()

    @staticmethod
    def writer(fd: int) -> _TextWriter:
        return _TextWriter(fd)
