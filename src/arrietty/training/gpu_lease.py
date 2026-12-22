from __future__ import annotations

import errno
import json
import os
import secrets
import stat
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:
    fcntl = None

from arrietty.training.events import utc_now_iso


class LeaseCancelled(RuntimeError):
    pass


class LeaseVerificationError(RuntimeError):
    pass


def gpu_lock_path() -> Path:
    configured = os.environ.get('ARRIETTY_GPU_LEASE_ROOT')
    root = Path(configured).expanduser() if configured else Path.home() / '.arrietty' / 'leases'
    if not root.is_absolute():
        raise RuntimeError('ARRIETTY_GPU_LEASE_ROOT must be absolute')
    return root.resolve() / 'gpu-0.lock'


def _open_lock(path: Path, *, create: bool) -> int:
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    if create:
        flags |= os.O_CREAT
    fd = os.open(path, flags, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise LeaseVerificationError(f'Lock is not a regular file: {path}')
    return fd


def _same_file(fd: int, path: Path) -> None:
    opened = os.fstat(fd)
    current = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(current.st_mode) or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
        raise LeaseVerificationError(f'Lock file identity changed: {path}')


def _windows_range_lock(fd: int, offset: int, *, exclusive: bool, unlock: bool = False) -> bool:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class Overlapped(ctypes.Structure):
        _fields_ = [
            ('Internal', ctypes.c_void_p), ('InternalHigh', ctypes.c_void_p),
            ('Offset', wintypes.DWORD), ('OffsetHigh', wintypes.DWORD),
            ('hEvent', wintypes.HANDLE),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    overlapped = Overlapped(Offset=offset)
    handle = msvcrt.get_osfhandle(fd)
    if unlock:
        kernel.UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                        wintypes.DWORD, ctypes.POINTER(Overlapped)]
        kernel.UnlockFileEx.restype = wintypes.BOOL
        ok = kernel.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(overlapped))
    else:
        kernel.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                      wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(Overlapped)]
        kernel.LockFileEx.restype = wintypes.BOOL
        ok = kernel.LockFileEx(handle, 1 | (2 if exclusive else 0), 0, 1, 0, ctypes.byref(overlapped))
    if ok:
        return True
    error = ctypes.get_last_error()
    if not unlock and error in {32, 33}:
        return False
    raise ctypes.WinError(error)


# Windows byte locks are mandatory, so keep them away from evidence I/O.
_WINDOWS_GATE = 0x7FFF0000
_WINDOWS_LEASE = _WINDOWS_GATE + 1


def _try_lock(fd: int) -> bool:
    if os.name == 'nt':
        # The gate serializes exclusive-to-shared conversion. A delegated child
        # takes its own shared lock, which survives the parent's process death.
        if not _windows_range_lock(fd, _WINDOWS_GATE, exclusive=True):
            return False
        try:
            if not _windows_range_lock(fd, _WINDOWS_LEASE, exclusive=True):
                return False
            _windows_range_lock(fd, _WINDOWS_LEASE, exclusive=True, unlock=True)
            if not _windows_range_lock(fd, _WINDOWS_LEASE, exclusive=False):
                raise LeaseVerificationError('cannot retain cooperative lock')
            return True
        finally:
            _windows_range_lock(fd, _WINDOWS_GATE, exclusive=True, unlock=True)
    if fcntl is None:
        raise RuntimeError('Arrietty cooperative locks require POSIX flock')
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN}:
            return False
        raise
    return True


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    fd = _open_lock(path, create=True)
    try:
        if os.name == 'nt':
            while not _try_lock(fd):
                time.sleep(0.05)
        else:
            if fcntl is None:
                raise RuntimeError('Arrietty cooperative locks require POSIX flock')
            fcntl.flock(fd, fcntl.LOCK_EX)
        _same_file(fd, path)
        yield
    finally:
        # Closing, rather than LOCK_UN, also preserves inherited ownership.
        os.close(fd)


def _read_evidence(fd: int) -> dict[str, Any]:
    if os.name == 'nt':
        os.lseek(fd, 0, os.SEEK_SET)
        data = os.read(fd, 1024 * 1024)
    else:
        data = os.pread(fd, 1024 * 1024, 0)
    value = json.loads(data.decode('utf-8'))
    if not isinstance(value, dict):
        raise ValueError('lock evidence is not an object')
    return value


def _write_evidence(fd: int, evidence: dict[str, Any]) -> None:
    data = json.dumps(evidence, ensure_ascii=False).encode('utf-8')
    offset = 0
    if os.name == 'nt':
        os.lseek(fd, 0, os.SEEK_SET)
    while offset < len(data):
        count = os.write(fd, data[offset:]) if os.name == 'nt' else os.pwrite(fd, data[offset:], offset)
        if count <= 0:
            raise OSError('short lock evidence write')
        offset += count
    os.ftruncate(fd, len(data))
    os.fsync(fd)


def _append_gpu_history(path: Path, evidence: dict[str, Any]) -> None:
    row = {key: value for key, value in evidence.items() if key != 'nonce'}
    with path.with_name('gpu-0.history.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def _verify_parent_fd(fd: int, owner_pid: int) -> None:
    if os.getppid() != owner_pid:
        raise LeaseVerificationError('delegating process is not the worker parent')
    if sys.platform.startswith('linux'):
        try:
            parent = os.stat(f'/proc/{owner_pid}/fd/{fd}')
            child = os.fstat(fd)
        except OSError as exc:
            raise LeaseVerificationError('parent descriptor cannot be verified') from exc
        if (parent.st_dev, parent.st_ino) != (child.st_dev, child.st_ino):
            raise LeaseVerificationError('parent descriptor does not match')


def _windows_is_descendant(owner_pid: int) -> bool:
    # Windows venv's python.exe is a launcher, so the interpreter can be a
    # grandchild of the manager rather than its immediate child.
    if os.getppid() == owner_pid:
        return True
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD),
            ('th32ProcessID', wintypes.DWORD), ('th32DefaultHeapID', ctypes.c_size_t),
            ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
            ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', wintypes.LONG),
            ('dwFlags', wintypes.DWORD), ('szExeFile', wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.Process32FirstW.restype = wintypes.BOOL
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.Process32NextW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ProcessEntry(dwSize=ctypes.sizeof(ProcessEntry))
        found = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        parents = {}
        while found:
            parents[entry.th32ProcessID] = entry.th32ParentProcessID
            found = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    current = os.getpid()
    seen = set()
    while current not in seen and current in parents:
        seen.add(current)
        current = parents[current]
        if current == owner_pid:
            return True
    return False


class OwnedFileLock:
    def __init__(self, fd: int, path: Path, evidence: dict[str, Any], *, inherited: bool = False) -> None:
        self.fd: int | None = fd
        self.path = path
        self.evidence = evidence
        self.inherited = inherited

    @classmethod
    def acquire(
        cls, path: Path, identity: dict[str, str], kind: str, *,
        stop_event: threading.Event | None = None, wait: bool = False,
    ) -> OwnedFileLock:
        fd = _open_lock(path, create=True)
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise LeaseCancelled('Run cancelled while waiting for its resource.')
                if _try_lock(fd):
                    break
                if not wait:
                    raise LeaseVerificationError(f'Lock is already owned: {path}')
                if stop_event is None:
                    time.sleep(0.05)
                else:
                    stop_event.wait(0.05)
            _same_file(fd, path)
            evidence = {
                'version': 1, 'kind': kind, 'id': uuid.uuid4().hex,
                'nonce': secrets.token_hex(32), 'owner_pid': os.getpid(),
                'identity': dict(identity), 'acquired_at': utc_now_iso(),
            }
            if os.name == 'nt':
                import msvcrt

                evidence['owner_handle'] = msvcrt.get_osfhandle(fd)
                evidence['owner_fd'] = fd
            _write_evidence(fd, evidence)
            if kind == 'gpu':
                _append_gpu_history(path, evidence)
            return cls(fd, path, evidence)
        except BaseException:
            os.close(fd)
            raise

    def delegation(self) -> dict[str, Any]:
        if self.fd is None:
            raise LeaseVerificationError('cannot delegate a closed lock')
        delegation = {
            'fd': self.fd, 'id': self.evidence['id'],
            'nonce': self.evidence['nonce'], 'owner_pid': self.evidence['owner_pid'],
        }
        if os.name == 'nt':
            delegation['handle'] = self.evidence['owner_handle']
        return delegation

    @classmethod
    def inherit(
        cls, path: Path, delegation: object, identity: dict[str, str], kind: str,
    ) -> OwnedFileLock:
        if not isinstance(delegation, dict):
            raise LeaseVerificationError('missing lock delegation')
        fd = delegation.get('fd')
        owner_fd = fd
        owner_pid = delegation.get('owner_pid')
        nonce = delegation.get('nonce')
        lock_id = delegation.get('id')
        if type(fd) is not int or fd < 3 or type(owner_pid) is not int or not isinstance(nonce, str) or not isinstance(lock_id, str):
            raise LeaseVerificationError('invalid lock delegation')
        probe = None
        inherited_fd = None
        parent_handle = None
        try:
            if os.name == 'nt':
                import _winapi
                import msvcrt

                handle = delegation.get('handle')
                if type(handle) is not int or handle <= 0 or not _windows_is_descendant(owner_pid):
                    raise LeaseVerificationError('invalid Windows parent lock handle')
                parent_handle = _winapi.OpenProcess(_winapi.PROCESS_DUP_HANDLE | 0x1000, False, owner_pid)
                if _winapi.GetExitCodeProcess(parent_handle) != _winapi.STILL_ACTIVE:
                    raise LeaseVerificationError('delegating process has exited')
                duplicate = _winapi.DuplicateHandle(
                    parent_handle, handle, _winapi.GetCurrentProcess(), 0, False,
                    _winapi.DUPLICATE_SAME_ACCESS,
                )
                try:
                    inherited_fd = msvcrt.open_osfhandle(duplicate, os.O_RDWR | os.O_BINARY)
                except BaseException:
                    _winapi.CloseHandle(duplicate)
                    raise
                fd = inherited_fd
            else:
                _verify_parent_fd(fd, owner_pid)
            _same_file(fd, path)
            probe = _open_lock(path, create=False)
            _same_file(probe, path)
            if _try_lock(probe):
                raise LeaseVerificationError('parent lock is not held')
            if os.name == 'nt':
                while not _windows_range_lock(fd, _WINDOWS_GATE, exclusive=True):
                    if _winapi.GetExitCodeProcess(parent_handle) != _winapi.STILL_ACTIVE:
                        raise LeaseVerificationError('delegating process has exited')
                    time.sleep(0.05)
                try:
                    if not _windows_range_lock(fd, _WINDOWS_LEASE, exclusive=False):
                        raise LeaseVerificationError('cannot retain parent ownership')
                finally:
                    _windows_range_lock(fd, _WINDOWS_GATE, exclusive=True, unlock=True)
            elif not _try_lock(fd):
                # POSIX inherited descriptors share the parent's locked description.
                raise LeaseVerificationError('descriptor does not share parent ownership')
            evidence = _read_evidence(fd)
            if (
                evidence.get('kind') != kind or evidence.get('identity') != identity
                or evidence.get('id') != lock_id or evidence.get('owner_pid') != owner_pid
                or not isinstance(evidence.get('nonce'), str)
                or not secrets.compare_digest(evidence['nonce'], nonce)
                or (os.name == 'nt' and (
                    evidence.get('owner_handle') != handle or evidence.get('owner_fd') != owner_fd
                ))
            ):
                raise LeaseVerificationError('delegation does not identify this run and owner')
            _same_file(fd, path)
            if os.name == 'nt':
                if _winapi.GetExitCodeProcess(parent_handle) != _winapi.STILL_ACTIVE:
                    raise LeaseVerificationError('delegating process has exited')
            else:
                _verify_parent_fd(fd, owner_pid)
            os.set_inheritable(fd, False)
            inherited_fd = None
            return cls(fd, path, evidence, inherited=True)
        except LeaseVerificationError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise LeaseVerificationError(f'cannot verify inherited lock: {exc}') from exc
        finally:
            if probe is not None:
                os.close(probe)
            if inherited_fd is not None:
                os.close(inherited_fd)
            if parent_handle is not None:
                _winapi.CloseHandle(parent_handle)

    def close(self) -> None:
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)


def inspect_run_guard(path: Path, identity: dict[str, str], lock_id: str) -> tuple[bool | None, str]:
    fd = None
    try:
        fd = _open_lock(path, create=False)
        _same_file(fd, path)
        held = not _try_lock(fd)
        evidence = _read_evidence(fd)
        if evidence.get('kind') != 'run' or evidence.get('identity') != identity or evidence.get('id') != lock_id:
            return None, 'run liveness evidence does not match'
        return (True, 'owner holds run guard') if held else (False, 'run guard is no longer held')
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        return None, f'run liveness cannot be verified: {exc}'
    finally:
        if fd is not None:
            os.close(fd)
