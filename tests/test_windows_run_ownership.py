from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.training import gpu_lease, runtime
from arrietty.training.runtime_state import ManagedRun, RunRecord

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='native Windows process and lock checks')


def _wait_for(path: Path, process: subprocess.Popen | None = None, errors: list | None = None) -> None:
    deadline = time.monotonic() + 15
    while not path.exists():
        if process is not None and process.poll() is not None:
            raise AssertionError(f'process exited before {path}: {process.communicate()}')
        if errors:
            raise AssertionError(f'worker failed before {path}: {errors!r}')
        if time.monotonic() >= deadline:
            raise AssertionError(f'timed out waiting for {path}')
        time.sleep(0.01)


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(runtime.__file__).resolve().parents[2]) + os.pathsep + env.get('PYTHONPATH', '')
    return env


def test_empty_preparation_and_install_locks_contend_without_writing(tmp_path: Path) -> None:
    from arrietty.backend_environments import _backend_install_lock
    from arrietty.backend_preparation import _preparation_lock
    from arrietty.owned_process import OwnedProcessCancelled

    with _preparation_lock(tmp_path, 'rave', timeout=0):
        assert (tmp_path / '.rave.prepare.lock').stat().st_size == 0
        with pytest.raises(TimeoutError):
            with _preparation_lock(tmp_path, 'rave', timeout=0):
                pytest.fail('preparation lock was not held')
    with _backend_install_lock(tmp_path, 'rave'):
        assert (tmp_path / '.rave.install.lock').stat().st_size == 0
        with pytest.raises(OwnedProcessCancelled):
            with _backend_install_lock(tmp_path, 'rave', cancel_requested=lambda: True):
                pytest.fail('install lock was not held')


def test_real_process_locks_serialize_and_recover_after_owner_exit(tmp_path: Path) -> None:
    path = tmp_path / 'run.lock'
    ready = tmp_path / 'ready'
    identity = {'run_id': 'owner'}
    code = '''
import json, os, sys, threading
from pathlib import Path
from arrietty.training.gpu_lease import OwnedFileLock
lock = OwnedFileLock.acquire(Path(sys.argv[1]), json.loads(sys.argv[2]), 'run')
ready = Path(sys.argv[3])
temporary = ready.with_suffix('.tmp')
temporary.write_text(json.dumps({'id': lock.evidence['id'], 'pid': os.getpid()}))
os.replace(temporary, ready)
threading.Event().wait()
'''
    process = subprocess.Popen([sys.executable, '-c', code, str(path), json.dumps(identity), str(ready)],
                               env=_child_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    handle = None
    try:
        _wait_for(ready, process)
        import _winapi

        owner = json.loads(ready.read_text())
        handle = _winapi.OpenProcess(0x100001, False, owner['pid'])
        lock_id = owner['id']
        assert gpu_lease.inspect_run_guard(path, identity, lock_id)[0] is True
        with pytest.raises(gpu_lease.LeaseVerificationError, match='already owned'):
            gpu_lease.OwnedFileLock.acquire(path, identity, 'run')
        _winapi.TerminateProcess(handle, 1)
        assert _winapi.WaitForSingleObject(handle, 10000) == 0
        process.wait(timeout=10)
        assert gpu_lease.inspect_run_guard(path, identity, lock_id)[0] is False
        lock = gpu_lease.OwnedFileLock.acquire(path, identity, 'run')
        lock.close()
    finally:
        if handle is not None:
            if _winapi.WaitForSingleObject(handle, 0) != 0:
                _winapi.TerminateProcess(handle, 1)
                _winapi.WaitForSingleObject(handle, 10000)
            _winapi.CloseHandle(handle)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_waiting_lease_is_released_and_can_be_cancelled(tmp_path: Path) -> None:
    path = tmp_path / 'gpu.lock'
    first = gpu_lease.OwnedFileLock.acquire(path, {'run_id': 'first'}, 'gpu')
    stop = threading.Event()
    result = []

    def wait_for_lease() -> None:
        try:
            lock = gpu_lease.OwnedFileLock.acquire(path, {'run_id': 'second'}, 'gpu', stop_event=stop, wait=True)
            result.append(lock)
        except BaseException as exc:
            result.append(exc)

    waiter = threading.Thread(target=wait_for_lease)
    waiter.start()
    try:
        assert not stop.wait(0.1) and not result
        stop.set()
        waiter.join(5)
        assert not waiter.is_alive() and isinstance(result[0], gpu_lease.LeaseCancelled)
        stop.clear()
        result.clear()
        waiter = threading.Thread(target=wait_for_lease)
        waiter.start()
        assert not stop.wait(0.1) and not result
        first.close()
        waiter.join(5)
        assert not waiter.is_alive() and isinstance(result[0], gpu_lease.OwnedFileLock)
        result[0].close()
    finally:
        stop.set()
        first.close()
        waiter.join(5)


@pytest.mark.parametrize('cancel', [False, True])
def test_owned_install_waits_for_descendant_exit(tmp_path: Path, cancel: bool) -> None:
    import _winapi
    from arrietty.owned_process import OwnedProcessCancelled, run_owned_process

    child_path, release = tmp_path / 'child.pid', tmp_path / 'release'
    script = '''
import os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c',
    "import os,sys,time; from pathlib import Path; p=Path(sys.argv[1]); t=p.with_suffix('.tmp'); "
    "t.write_text(str(os.getpid())); t.replace(p); time.sleep(120)",
    sys.argv[1]])
while not Path(sys.argv[1]).exists(): time.sleep(0.01)
if sys.argv[3] == 'cancel': time.sleep(120)
while not Path(sys.argv[2]).exists(): time.sleep(0.01)
'''
    errors = []

    def run() -> None:
        try:
            run_owned_process([sys.executable, '-c', script, str(child_path), str(release),
                               'cancel' if cancel else 'success'],
                              cancel_requested=lambda: cancel and release.exists(), poll_seconds=0.01)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        _wait_for(child_path, errors=errors)
        handle = _winapi.OpenProcess(0x100000, False, int(child_path.read_text()))
        try:
            release.touch()
            thread.join(15)
            assert not thread.is_alive()
            if cancel:
                assert len(errors) == 1 and isinstance(errors[0], OwnedProcessCancelled)
            else:
                assert not errors
            assert _winapi.WaitForSingleObject(handle, 0) == 0
        finally:
            _winapi.CloseHandle(handle)
    finally:
        release.touch()
        thread.join(15)


def test_worker_lock_survives_abrupt_delegating_process_exit(tmp_path: Path) -> None:
    path, ready, release, done = (tmp_path / name for name in ('gpu.lock', 'ready', 'release', 'done'))
    identity = {'run_id': 'delegated'}
    worker = '''
import json, sys, time
from pathlib import Path
from arrietty.training.gpu_lease import OwnedFileLock
path, ready, release, done = map(Path, sys.argv[1:])
value = json.loads(sys.stdin.readline())
lock = OwnedFileLock.inherit(path, value['delegation'], value['identity'], 'gpu')
ready.write_text(str(__import__('os').getpid()))
while not release.exists(): time.sleep(0.01)
lock.close()
done.write_text('done')
'''
    parent = '''
import json, subprocess, sys, time
from pathlib import Path
from arrietty.training.gpu_lease import OwnedFileLock
path, ready, release, done = map(Path, sys.argv[1:5])
identity = json.loads(sys.argv[5])
lock = OwnedFileLock.acquire(path, identity, 'gpu')
child = subprocess.Popen([sys.executable, '-c', sys.argv[6], *sys.argv[1:5]], stdin=subprocess.PIPE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
child.stdin.write(json.dumps({'delegation': lock.delegation(), 'identity': identity}) + '\\n')
child.stdin.flush()
deadline = time.monotonic() + 10
while not ready.exists() and child.poll() is None and time.monotonic() < deadline: time.sleep(0.01)
if not ready.exists(): raise RuntimeError('worker did not inherit lock')
print('ready', flush=True)
__import__('os')._exit(0)
'''
    process = subprocess.Popen([sys.executable, '-c', parent, str(path), str(ready), str(release), str(done),
                                json.dumps(identity), worker], env=_child_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0, stderr
        assert stdout.strip() == 'ready'
        with pytest.raises(gpu_lease.LeaseVerificationError, match='already owned'):
            gpu_lease.OwnedFileLock.acquire(path, identity, 'gpu')
        release.touch()
        _wait_for(done)
        lock = gpu_lease.OwnedFileLock.acquire(path, identity, 'gpu')
        lock.close()
    finally:
        release.touch()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


@pytest.mark.parametrize('field', ['handle', 'fd'])
def test_delegation_rejects_an_unrelated_parent_handle(tmp_path: Path, field: str) -> None:
    path = tmp_path / 'run.lock'
    identity = {'run_id': 'correct'}
    lock = gpu_lease.OwnedFileLock.acquire(path, identity, 'run')
    unrelated = os.open(path, os.O_RDWR | os.O_BINARY)
    try:
        import msvcrt

        value = msvcrt.get_osfhandle(unrelated) if field == 'handle' else unrelated
        delegation = {**lock.delegation(), field: value}
        code = '''
import json, sys
from pathlib import Path
from arrietty.training.gpu_lease import LeaseVerificationError, OwnedFileLock
value = json.load(sys.stdin)
try:
    OwnedFileLock.inherit(Path(value['path']), value['delegation'], value['identity'], 'run')
except LeaseVerificationError:
    sys.exit(0)
sys.exit(1)
'''
        child = subprocess.run([sys.executable, '-c', code], input=json.dumps({
            'path': str(path), 'delegation': delegation, 'identity': identity,
        }), env=_child_env(), text=True, capture_output=True, timeout=10)
        assert child.returncode == 0, child.stderr
        assert gpu_lease.inspect_run_guard(path, identity, lock.evidence['id'])[0] is True
    finally:
        os.close(unrelated)
        lock.close()


_WORKER_BOOTSTRAP = r'''
import os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from arrietty.training import runtime

def execute(self, managed):
    self._queue.reserve(managed, SimpleNamespace(trainer=SimpleNamespace(device=os.environ['ARRIETTY_TEST_DEVICE'])))
    child = subprocess.Popen([sys.executable, '-c',
        "import os,sys,time; from pathlib import Path; p=Path(sys.argv[1]); t=p.with_suffix('.tmp'); "
        "t.write_text(str(os.getpid())); t.replace(p); time.sleep(120)",
        os.environ['ARRIETTY_TEST_CHILD']])
    while not Path(os.environ['ARRIETTY_TEST_CHILD']).exists(): time.sleep(0.01)
    if os.environ['ARRIETTY_TEST_MODE'] == 'cancel':
        time.sleep(120)
    while not Path(os.environ['ARRIETTY_TEST_RELEASE']).exists(): time.sleep(0.01)
    managed.record.status = managed.record.stage = 'completed'

runtime.TrainerManager._execute_run = execute
from arrietty.backend_worker import main
main()
'''


@pytest.mark.parametrize('mode', ['success', 'cancel', 'query_error', 'open_error'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_backend_worker_lifecycle_retains_locks_and_stops_descendants(
    tmp_path: Path, monkeypatch, mode: str, device: str,
) -> None:
    import arrietty.backend_preparation as preparation

    environment = tmp_path / 'env'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(environment)],
                   check=True, capture_output=True, timeout=30)
    python = environment / 'Scripts' / 'python.exe'
    site_packages = environment / 'Lib' / 'site-packages'
    parent_sites = {
        sysconfig.get_path(name) for name in ("purelib", "platlib")
    } | {str(Path(runtime.__file__).resolve().parents[2])}
    (site_packages / 'test-dependencies.pth').write_text('\n'.join(sorted(parent_sites)) + '\n', encoding='utf-8')
    (tmp_path / '.rave.use.lock').touch()
    child_path = tmp_path / 'child.pid'
    monkeypatch.setenv('PYTHONPATH', _child_env()['PYTHONPATH'])
    monkeypatch.setenv('ARRIETTY_GPU_LEASE_ROOT', str(tmp_path / 'leases'))
    monkeypatch.setenv('ARRIETTY_TEST_CHILD', str(child_path))
    release_path = tmp_path / 'worker.release'
    monkeypatch.setenv('ARRIETTY_TEST_RELEASE', str(release_path))
    monkeypatch.setenv('ARRIETTY_TEST_MODE', mode)
    monkeypatch.setenv('ARRIETTY_TEST_DEVICE', device)
    worker = tmp_path / 'worker.py'
    worker.write_text(_WORKER_BOOTSTRAP, encoding='utf-8')
    monkeypatch.setenv('ARRIETTY_TEST_BOOTSTRAP', str(worker))
    bootstrap = preparation.backend_worker_lease_bootstrap()
    target = 'runpy.run_module("arrietty.backend_worker", run_name="__main__")'
    assert target in bootstrap
    bootstrap = bootstrap.replace(target, 'runpy.run_path(os.environ["ARRIETTY_TEST_BOOTSTRAP"], run_name="__main__")')
    monkeypatch.setattr(preparation, 'backend_worker_lease_bootstrap', lambda: bootstrap)
    record = RunRecord('worker', 'project', 'base', tmp_path / 'run.yaml', tmp_path / 'output',
                       tmp_path / 'samples', tmp_path / 'dataset.json', tmp_path / 'tensors', backend='rave')
    managed = ManagedRun(record)
    manager = runtime.TrainerManager(tmp_path)
    config = SimpleNamespace(trainer=SimpleNamespace(device=device))
    manager._queue.register(managed, config)
    manager._queue.reserve(managed, config)
    errors = []

    def run() -> None:
        try:
            manager._execute_in_backend_environment(managed, python)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        _wait_for(child_path, errors=errors)
        with preparation.backend_environment_use(tmp_path, 'rave', timeout=1):
            assert (tmp_path / '.rave.use.lock').stat().st_size == 0
        with pytest.raises(TimeoutError, match='in use'):
            with preparation._environment_replacement_lock(tmp_path, 'rave', timeout=0):
                pytest.fail('active worker lost its environment lease')
        import _winapi

        child_handle = _winapi.OpenProcess(0x100000, False, int(child_path.read_text()))  # SYNCHRONIZE
        try:
            if mode == 'cancel':
                assert gpu_lease.inspect_run_guard(managed.run_guard.path, managed.run_guard.evidence['identity'],
                                                   managed.run_guard.evidence['id'])[0] is True
                managed.stop_event.set()
                runtime._terminate_process_tree(managed.process)
            else:
                if mode in {'query_error', 'open_error'}:
                    import ctypes

                    kernel = managed.process._arrietty_job._kernel
                    if mode == 'query_error':
                        query = kernel.QueryInformationJobObject

                        def fail_listing(handle, info, buffer, length, returned):
                            if info == 3:
                                ctypes.set_last_error(5)
                                return 0
                            return query(handle, info, buffer, length, returned)

                        kernel.QueryInformationJobObject = fail_listing
                    else:
                        def fail_open(*args):
                            ctypes.set_last_error(5)
                            return 0

                        kernel.OpenProcess = fail_open
                release_path.touch()
            thread.join(15)
            assert not thread.is_alive()
            if mode in {'query_error', 'open_error'}:
                assert errors
                cause = errors[0]
                while cause.__cause__ is not None and 'enumerate' not in str(cause).lower():
                    cause = cause.__cause__
                assert 'enumerate' in str(cause).lower()
            else:
                assert not errors
                assert managed.record.status == ('cancelled' if mode == 'cancel' else 'running')
            timeout = 10000 if mode in {'query_error', 'open_error'} else 0
            assert _winapi.WaitForSingleObject(child_handle, timeout) == 0
            with preparation._environment_replacement_lock(tmp_path, 'rave', timeout=1):
                pass
        finally:
            _winapi.CloseHandle(child_handle)
    finally:
        managed.stop_event.set()
        if managed.process is not None:
            runtime._terminate_process_tree(managed.process)
        thread.join(15)
        if managed.gpu_lease is not None:
            managed.gpu_lease.close()
        managed.run_guard.close()


def test_windows_job_stops_descendants_when_owner_dies(tmp_path: Path) -> None:
    import _winapi

    ready = tmp_path / 'tree.json'
    owner_path = tmp_path / 'owner.pid'
    tree = '''
import json, os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
Path(sys.argv[1]).write_text(json.dumps([os.getpid(), child.pid]))
time.sleep(120)
'''
    owner = '''
import os, subprocess, sys, time
from pathlib import Path
from arrietty.owned_process import WindowsJobPopen, WindowsProcessJob
job = WindowsProcessJob()
Path(sys.argv[3]).write_text(str(os.getpid()))
process = WindowsJobPopen([sys.executable, '-c', sys.argv[2], sys.argv[1]], job=job,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while not Path(sys.argv[1]).exists() and process.poll() is None: time.sleep(0.01)
if process.poll() is not None: raise RuntimeError('tree did not start')
print('ready', flush=True)
time.sleep(120)
'''
    process = subprocess.Popen([sys.executable, '-c', owner, str(ready), tree, str(owner_path)], env=_child_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    handles = []
    owner_handle = None
    try:
        _wait_for(ready, process)
        owner_handle = _winapi.OpenProcess(0x100001, False, int(owner_path.read_text()))
        for pid in json.loads(ready.read_text()):
            handles.append(_winapi.OpenProcess(0x100001, False, pid))  # SYNCHRONIZE | TERMINATE
        _winapi.TerminateProcess(owner_handle, 1)
        assert _winapi.WaitForSingleObject(owner_handle, 10000) == 0
        process.wait(timeout=10)
        for handle in handles:
            assert _winapi.WaitForSingleObject(handle, 10000) == 0
    finally:
        if owner_handle is not None:
            if _winapi.WaitForSingleObject(owner_handle, 0) != 0:
                _winapi.TerminateProcess(owner_handle, 1)
                _winapi.WaitForSingleObject(owner_handle, 10000)
            _winapi.CloseHandle(owner_handle)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for handle in handles:
            if _winapi.WaitForSingleObject(handle, 0) != 0:
                _winapi.TerminateProcess(handle, 1)
                _winapi.WaitForSingleObject(handle, 10000)
            _winapi.CloseHandle(handle)


@pytest.mark.parametrize('kind', ['worker', 'install'])
def test_job_owns_process_before_launcher_returns(tmp_path: Path, kind: str) -> None:
    import _winapi

    created, actual, release = (tmp_path / name for name in ('created.json', 'actual.pid', 'release'))
    child = '''
import os, sys, time
from pathlib import Path
path = Path(sys.argv[1])
temporary = path.with_suffix('.tmp')
temporary.write_text(str(os.getpid()))
os.replace(temporary, path)
time.sleep(120)
'''
    owner = '''
import json, os, sys, time
from pathlib import Path
from arrietty import owned_process
created, actual, release = map(Path, sys.argv[1:4])
original = owned_process._create_windows_job_process
def interrupt(*args, **kwargs):
    info = original(*args, **kwargs)
    temporary = created.with_suffix('.tmp')
    temporary.write_text(json.dumps({'pid': info.pid, 'owner': os.getpid()}))
    os.replace(temporary, created)
    while not release.exists(): time.sleep(0.01)
    os._exit(0)
owned_process._create_windows_job_process = interrupt
command = [sys.executable, '-c', sys.argv[4], str(actual)]
if sys.argv[5] == 'install':
    owned_process.run_owned_process(command)
else:
    job = owned_process.WindowsProcessJob()
    owned_process.WindowsJobPopen(command, job=job)
'''
    process = subprocess.Popen([sys.executable, '-c', owner, str(created), str(actual), str(release), child, kind],
                               env=_child_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    handles = []
    owner_handle = None
    try:
        _wait_for(created, process)
        _wait_for(actual, process)
        info = json.loads(created.read_text())
        owner_handle = _winapi.OpenProcess(0x100001, False, info['owner'])
        for pid in {info['pid'], int(actual.read_text())}:
            handles.append(_winapi.OpenProcess(0x100001, False, pid))
        release.touch()
        process.wait(timeout=10)
        assert process.returncode == 0
        for handle in handles:
            assert _winapi.WaitForSingleObject(handle, 10000) == 0
    finally:
        release.touch()
        if owner_handle is not None:
            if _winapi.WaitForSingleObject(owner_handle, 0) != 0:
                _winapi.TerminateProcess(owner_handle, 1)
                _winapi.WaitForSingleObject(owner_handle, 10000)
            _winapi.CloseHandle(owner_handle)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for handle in handles:
            if _winapi.WaitForSingleObject(handle, 0) != 0:
                _winapi.TerminateProcess(handle, 1)
                _winapi.WaitForSingleObject(handle, 10000)
            _winapi.CloseHandle(handle)
