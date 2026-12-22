from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from typing import Callable, Sequence


class OwnedProcessCancelled(RuntimeError):
    pass


def run_owned_process(
    command: Sequence[str], *, cancel_requested: Callable[[], bool] | None = None,
    poll_seconds: float = 0.1, terminate_seconds: float = 5.0,
) -> None:
    """Run one command in an owned descendant boundary and wait for its exit."""
    argv = [os.fspath(item) for item in command]
    cancelled = cancel_requested or (lambda: False)
    if cancelled():
        raise OwnedProcessCancelled("Backend dependency installation was cancelled.")
    if os.name == "nt":
        _run_windows(argv, cancelled, poll_seconds)
    else:
        _run_posix(argv, cancelled, poll_seconds, terminate_seconds)


def _run_posix(
    command: list[str], cancel_requested: Callable[[], bool],
    poll_seconds: float, terminate_seconds: float,
) -> None:
    process = subprocess.Popen(command, start_new_session=True)
    boundary_finalized = False
    try:
        while True:
            returncode = _peek_posix_returncode(process)
            if returncode is not None:
                if _posix_group_has_live_members(process.pid, exclude=process.pid):
                    _terminate_posix_group(process, terminate_seconds)
                else:
                    process.wait()
                boundary_finalized = True
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
                return
            if cancel_requested():
                _terminate_posix_group(process, terminate_seconds)
                boundary_finalized = True
                raise OwnedProcessCancelled("Backend dependency installation was cancelled.")
            time.sleep(poll_seconds)
    except BaseException:
        if not boundary_finalized:
            _terminate_posix_group(process, terminate_seconds)
        raise


def _peek_posix_returncode(process: subprocess.Popen) -> int | None:
    """Observe a Linux child exit without reaping its process-group leader."""
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        result = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if result is None:
            return None
        if result.si_code == os.CLD_EXITED:
            return int(result.si_status)
        return -int(result.si_status)
    return process.poll()


def _terminate_posix_group(process: subprocess.Popen, terminate_seconds: float) -> None:
    """Stop the complete owned group before the install transaction is touched."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    if not os.path.isdir("/proc"):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return
    deadline = time.monotonic() + terminate_seconds
    while time.monotonic() < deadline:
        if not _posix_group_has_live_members(process.pid):
            process.wait()
            return
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + terminate_seconds
    while time.monotonic() < deadline and _posix_group_has_live_members(process.pid):
        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
    if _posix_group_has_live_members(process.pid):
        raise RuntimeError("Owned POSIX process group did not terminate")
    process.wait()


def _posix_group_has_live_members(group: int, *, exclude: int | None = None) -> bool:
    proc = os.fspath("/proc")
    if os.path.isdir(proc):
        for name in os.listdir(proc):
            if not name.isdecimal():
                continue
            if exclude is not None and int(name) == exclude:
                continue
            try:
                with open(os.path.join(proc, name, "stat"), encoding="utf-8") as stream:
                    value = stream.read()
                fields = value[value.rfind(")") + 2:].split()
                if int(fields[2]) == group and fields[0] != "Z":
                    return True
            except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError, IndexError):
                continue
        return False
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _terminate_windows_job(kernel, job, accounting_type) -> None:
    handles = []
    try:
        enumeration_error = None
        try:
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            capacity = 32
            while True:
                class ProcessIds(ctypes.Structure):
                    _fields_ = [('assigned', wintypes.DWORD), ('count', wintypes.DWORD),
                                ('ids', ctypes.c_size_t * capacity)]

                listing = ProcessIds()
                if kernel.QueryInformationJobObject(job, 3, ctypes.byref(listing), ctypes.sizeof(listing), None):
                    break
                error = ctypes.get_last_error()
                if error != 234:  # ERROR_MORE_DATA
                    raise ctypes.WinError(error)
                capacity = max(capacity * 2, listing.assigned)
            for pid in listing.ids[:listing.count]:
                handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
                if handle:
                    handles.append(handle)
                elif ctypes.get_last_error() != 87:  # Process already exited.
                    raise ctypes.WinError(ctypes.get_last_error())
        except BaseException as exc:
            enumeration_error = exc
        if not kernel.TerminateJobObject(job, 1):
            raise ctypes.WinError(ctypes.get_last_error())
        deadline = time.monotonic() + 5.0
        for handle in handles:
            remaining = max(0, int((deadline - time.monotonic()) * 1000))
            result = kernel.WaitForSingleObject(handle, remaining)
            if result == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
            if result != 0:
                raise RuntimeError('Owned Windows process tree did not terminate')
        while True:
            accounting = accounting_type()
            if not kernel.QueryInformationJobObject(
                job, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None,
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if not accounting.ActiveProcesses:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Owned Windows process tree did not terminate')
            time.sleep(0.01)
        if enumeration_error is not None:
            raise RuntimeError('Cannot enumerate all owned Windows processes') from enumeration_error
    finally:
        for handle in handles:
            kernel.CloseHandle(handle)


class WindowsProcessJob:
    """Own a suspended subprocess and every descendant until they have exited."""

    def __init__(self) -> None:
        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ('PerProcessUserTimeLimit', ctypes.c_longlong),
                ('PerJobUserTimeLimit', ctypes.c_longlong), ('LimitFlags', wintypes.DWORD),
                ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t),
                ('ActiveProcessLimit', wintypes.DWORD), ('Affinity', ctypes.c_size_t),
                ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount',
            )]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ('BasicLimitInformation', BasicLimits), ('IoInfo', IoCounters),
                ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t),
            ]

        class Accounting(ctypes.Structure):
            _fields_ = [
                ('TotalUserTime', ctypes.c_longlong), ('TotalKernelTime', ctypes.c_longlong),
                ('ThisPeriodTotalUserTime', ctypes.c_longlong), ('ThisPeriodTotalKernelTime', ctypes.c_longlong),
                ('TotalPageFaultCount', wintypes.DWORD), ('TotalProcesses', wintypes.DWORD),
                ('ActiveProcesses', wintypes.DWORD), ('TotalTerminatedProcesses', wintypes.DWORD),
            ]

        self._accounting = Accounting
        self._lock = threading.Lock()
        self._kernel = kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                      wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        kernel.QueryInformationJobObject.restype = wintypes.BOOL
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self._handle = kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            kernel.CloseHandle(self._handle)
            self._handle = None
            raise ctypes.WinError(error)

    def terminate(self) -> None:
        with self._lock:
            if self._handle is not None:
                _terminate_windows_job(self._kernel, self._handle, self._accounting)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                if not self._kernel.CloseHandle(self._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._handle = None


def _create_windows_job_process(job, args, *, creationflags, env, cwd, std_handles):
    class StartupInfo(ctypes.Structure):
        _fields_ = [
            ('cb', wintypes.DWORD), ('lpReserved', wintypes.LPWSTR),
            ('lpDesktop', wintypes.LPWSTR), ('lpTitle', wintypes.LPWSTR),
            ('dwX', wintypes.DWORD), ('dwY', wintypes.DWORD),
            ('dwXSize', wintypes.DWORD), ('dwYSize', wintypes.DWORD),
            ('dwXCountChars', wintypes.DWORD), ('dwYCountChars', wintypes.DWORD),
            ('dwFillAttribute', wintypes.DWORD), ('dwFlags', wintypes.DWORD),
            ('wShowWindow', wintypes.WORD), ('cbReserved2', wintypes.WORD),
            ('lpReserved2', ctypes.c_void_p), ('hStdInput', wintypes.HANDLE),
            ('hStdOutput', wintypes.HANDLE), ('hStdError', wintypes.HANDLE),
        ]

    class StartupInfoEx(ctypes.Structure):
        _fields_ = [('startup', StartupInfo), ('attributes', ctypes.c_void_p)]

    class ProcessInfo(ctypes.Structure):
        _fields_ = [('process', wintypes.HANDLE), ('thread', wintypes.HANDLE),
                    ('pid', wintypes.DWORD), ('tid', wintypes.DWORD)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                                          ctypes.POINTER(ctypes.c_size_t)]
    kernel.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t,
                                                  ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    kernel.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    kernel.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                      wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
                                      ctypes.POINTER(StartupInfoEx), ctypes.POINTER(ProcessInfo)]
    kernel.CreateProcessW.restype = wintypes.BOOL
    count = 2 if std_handles else 1
    size = ctypes.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, count, 0, ctypes.byref(size))
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.InitializeProcThreadAttributeList(buffer, count, 0, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        job_list = (wintypes.HANDLE * 1)(job)
        if not kernel.UpdateProcThreadAttribute(buffer, 0, 0x2000D, job_list, ctypes.sizeof(job_list), None, None):
            raise ctypes.WinError(ctypes.get_last_error())
        startup = StartupInfoEx()
        startup.startup.cb = ctypes.sizeof(StartupInfoEx)
        startup.attributes = ctypes.addressof(buffer)
        if std_handles:
            handle_list = (wintypes.HANDLE * len(std_handles))(*std_handles)
            if not kernel.UpdateProcThreadAttribute(
                buffer, 0, 0x20002, handle_list, ctypes.sizeof(handle_list), None, None,
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            startup.startup.dwFlags = 0x100  # STARTF_USESTDHANDLES
            startup.startup.hStdInput, startup.startup.hStdOutput, startup.startup.hStdError = std_handles
        environment = None
        if env is not None:
            entries = [f'{key}={value}' for key, value in sorted(env.items(), key=lambda item: item[0].upper())]
            environment = ctypes.create_unicode_buffer('\0'.join(entries) + '\0\0')
            creationflags |= 0x400  # CREATE_UNICODE_ENVIRONMENT
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
        info = ProcessInfo()
        if not kernel.CreateProcessW(
            os.fspath(args[0]), command, None, None, bool(std_handles), creationflags | 0x80000,
            environment, cwd, ctypes.byref(startup), ctypes.byref(info),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return info
    finally:
        kernel.DeleteProcThreadAttributeList(buffer)


class WindowsJobPopen(subprocess.Popen):
    """Popen with a Job assigned during CreateProcess, before its first thread runs."""

    def __init__(self, args, *, job: WindowsProcessJob, **kwargs):
        self._arrietty_job = job
        super().__init__(args, **kwargs)

    def _execute_child(self, args, executable, preexec_fn, close_fds, pass_fds, cwd, env,
                       startupinfo, creationflags, shell, p2cread, p2cwrite, c2pread, c2pwrite,
                       errread, errwrite, *unused):
        import _winapi

        if executable is not None or preexec_fn is not None or pass_fds or startupinfo is not None or shell:
            raise ValueError('unsupported Windows job process options')
        args = [os.fspath(arg) for arg in args]
        std_handles = None if -1 in (p2cread, c2pwrite, errwrite) else [int(p2cread), int(c2pwrite), int(errwrite)]
        sys.audit('subprocess.Popen', None, subprocess.list2cmdline(args), cwd, env)
        try:
            info = _create_windows_job_process(
                self._arrietty_job._handle, args, creationflags=creationflags, env=env,
                cwd=os.fsdecode(cwd) if cwd is not None else None, std_handles=std_handles,
            )
        finally:
            self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)
        self._child_created = True
        self._handle = subprocess.Handle(info.process)
        self.pid = info.pid
        _winapi.CloseHandle(info.thread)


def _run_windows(
    command: list[str], cancel_requested: Callable[[], bool], poll_seconds: float,
) -> None:
    job = WindowsProcessJob()
    stopped = False
    try:
        process = WindowsJobPopen(command, job=job)
        while True:
            try:
                returncode = process.wait(timeout=max(0.001, poll_seconds))
                break
            except subprocess.TimeoutExpired:
                if cancel_requested():
                    raise OwnedProcessCancelled("Backend dependency installation was cancelled.")
        job.terminate()
        stopped = True
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        if not stopped:
            try:
                job.terminate()
            except BaseException:
                pass
        raise
    finally:
        job.close()
