from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_training import DatasetConfig
from arrietty.training import gpu_lease, runtime
from arrietty.training.runtime import TrainerManager
from arrietty.training.run_store import read_persisted_events

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='initial lease implementation targets Linux')


def _config(path):
    path = Path(path).resolve()
    return SimpleNamespace(
        source_path=path, output_dir=path.parent / 'output', project_name=path.stem,
        run_mode='generate',
        trainer=SimpleNamespace(
            backend='acestep', device='cpu' if path.stem.startswith('cpu') else 'cuda',
            model_variant='base', sample_subdir='samples', epochs=1, log_level='info',
            capture_system_stats=True, log_every=1, asset_offline_mode=True,
        ),
        dataset=DatasetConfig(),
        eval=SimpleNamespace(adapter_path=None, audio_output=None),
    )


@pytest.fixture
def offline_runtime(tmp_path, monkeypatch):
    import arrietty.data.manifest_paths as manifests
    import arrietty.provenance as provenance
    import arrietty.training.artifact_index as artifacts
    import arrietty.backend_environments as environments

    monkeypatch.setenv('ARRIETTY_GPU_LEASE_ROOT', str(tmp_path / 'leases'))
    monkeypatch.delenv('ARRIETTY_BACKEND_WORKER', raising=False)
    monkeypatch.setattr(runtime, 'load_run_config', _config)
    monkeypatch.setattr(runtime, 'dump_run_config', lambda config: '{}')
    monkeypatch.setattr(runtime, '_installed_release_runtime', lambda: False)
    monkeypatch.setattr(runtime, '_expects_audio_artifact', lambda config: False)
    monkeypatch.setattr(runtime, 'validate_vendor_repo', lambda config: None)
    monkeypatch.setattr(TrainerManager, '_ensure_checkpoints', lambda self, config, managed: None)
    monkeypatch.setattr(environments, 'backend_environment', lambda *args, **kwargs: None)
    monkeypatch.setattr(manifests, 'materialize_manifest_paths', lambda *args: None)
    monkeypatch.setattr(provenance, 'write_provenance', lambda *args: None)
    monkeypatch.setattr(artifacts, 'materialize_declared_outputs', lambda *args: None)
    monkeypatch.setattr(artifacts, 'write_artifact_index', lambda *args: None)
    return tmp_path


def _watch_contention(monkeypatch):
    blocked = threading.Event()
    original = gpu_lease._try_lock

    def watched(fd):
        acquired = original(fd)
        if not acquired:
            try:
                opened, path = os.fstat(fd), gpu_lease.gpu_lock_path().stat()
                if (opened.st_dev, opened.st_ino) == (path.st_dev, path.st_ino):
                    blocked.set()
            except OSError:
                pass
        return acquired

    monkeypatch.setattr(gpu_lease, '_try_lock', watched)
    return blocked


def _join(manager, record):
    thread = manager._get_managed(record.run_id).thread
    assert thread is not None
    thread.join(timeout=8)
    assert not thread.is_alive(), 'run did not terminate'
    return manager.wait_for_run(record.run_id)


def _event(manager, record, message):
    managed = manager._get_managed(record.run_id)
    with managed.condition:
        assert managed.condition.wait_for(
            lambda: any(event.message == message for event in managed.events), timeout=8,
        ), f'missing event {message!r}'
        return next(event for event in managed.events if event.message == message)


def _child_env():
    env = os.environ.copy()
    source = str(Path(runtime.__file__).resolve().parents[2])
    env['PYTHONPATH'] = source + os.pathsep + env.get('PYTHONPATH', '')
    return env


def _line(process):
    assert process.stdout is not None
    assert select.select([process.stdout], [], [], 8)[0], 'child did not report readiness'
    return process.stdout.readline().strip()


@pytest.mark.parametrize('marker', [False, True])
def test_two_managers_queue_without_overlap_and_marker_does_not_bypass(offline_runtime, monkeypatch, marker):
    if marker:
        monkeypatch.setenv('ARRIETTY_BACKEND_WORKER', '1')
    blocked = _watch_contention(monkeypatch)
    first_entered, second_entered = threading.Event(), threading.Event()
    release_first, release_second = threading.Event(), threading.Event()
    exclusive = threading.Lock()
    overlap = []

    def execute(managed, config):
        if not exclusive.acquire(blocking=False):
            overlap.append(managed.record.run_id)
            return
        try:
            if config.project_name == 'one':
                first_entered.set()
                assert release_first.wait(8)
            else:
                second_entered.set()
                assert release_second.wait(8)
        finally:
            exclusive.release()

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    first_manager = TrainerManager(offline_runtime)
    second_manager = TrainerManager(offline_runtime)
    first = second = None
    try:
        first = first_manager.start_run(offline_runtime / 'one.yaml')
        assert first_entered.wait(8)
        second = second_manager.start_run(offline_runtime / 'two.yaml')
        assert blocked.wait(8), 'second manager never contended on the OS GPU lock'
        waiting = first_manager.get_run(second.run_id)
        running = second_manager.get_run(first.run_id)
        assert waiting['status'] == 'queued' and waiting['scheduling']['state'] == 'waiting'
        assert waiting['scheduling']['lease']['state'] == 'waiting'
        assert running['status'] == 'running' and running['scheduling']['state'] == 'executing'
        assert running['scheduling']['lease']['state'] == 'held'
        assert not second_entered.is_set()
        release_first.set()
        assert second_entered.wait(8)
        release_second.set()
        assert _join(first_manager, first)['status'] == 'completed'
        assert _join(second_manager, second)['status'] == 'completed'
        assert not overlap
        assert first_manager.get_run(second.run_id)['scheduling']['lease']['state'] == 'released'
        assert {row['run_id'] for row in second_manager.list_runs()} >= {first.run_id, second.run_id}
    finally:
        release_first.set()
        release_second.set()
        for manager, record in ((first_manager, first), (second_manager, second)):
            if record is not None:
                manager._get_managed(record.run_id).thread.join(timeout=8)


def test_waiting_cancellation_never_executes(offline_runtime, monkeypatch):
    blocked = _watch_contention(monkeypatch)
    entered, release, waiter_entered = threading.Event(), threading.Event(), threading.Event()

    def execute(managed, config):
        if config.project_name == 'holder':
            entered.set()
            assert release.wait(8)
        else:
            waiter_entered.set()

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    first = first_manager.start_run(offline_runtime / 'holder.yaml')
    second = None
    try:
        assert entered.wait(8)
        second = second_manager.start_run(offline_runtime / 'waiter.yaml')
        assert blocked.wait(8)
        assert second_manager.stop_run(second.run_id)
        cancelled = _join(second_manager, second)
        assert cancelled['status'] == 'cancelled' and cancelled['started_at'] is None
        assert cancelled['scheduling']['lease']['state'] == 'not_acquired'
        assert first_manager.get_run(first.run_id)['scheduling']['lease']['state'] == 'held'
        assert not waiter_entered.is_set()
    finally:
        release.set()
        _join(first_manager, first)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)
    assert not waiter_entered.is_set()


def test_execution_exception_releases_next_run(offline_runtime, monkeypatch):
    blocked = _watch_contention(monkeypatch)
    entered, release, next_entered = threading.Event(), threading.Event(), threading.Event()

    def execute(managed, config):
        if config.project_name == 'broken':
            entered.set()
            assert release.wait(8)
            raise RuntimeError('intentional execution failure')
        next_entered.set()

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    first = first_manager.start_run(offline_runtime / 'broken.yaml')
    second = None
    try:
        assert entered.wait(8)
        second = second_manager.start_run(offline_runtime / 'next.yaml')
        assert blocked.wait(8)
        release.set()
        assert next_entered.wait(8)
        failed = _join(first_manager, first)
        assert failed['status'] == 'failed' and failed['error'] == 'intentional execution failure'
        assert failed['scheduling']['lease']['state'] == 'released'
        assert _join(second_manager, second)['status'] == 'completed'
    finally:
        release.set()
        first_manager._get_managed(first.run_id).thread.join(timeout=8)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)


def test_cpu_run_is_not_blocked_by_gpu_reservation(offline_runtime, monkeypatch):
    gpu_entered, cpu_entered, release = threading.Event(), threading.Event(), threading.Event()

    def execute(managed, config):
        if config.trainer.device == 'cpu':
            cpu_entered.set()
        else:
            gpu_entered.set()
            assert release.wait(8)

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    gpu_manager, cpu_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    gpu = gpu_manager.start_run(offline_runtime / 'gpu.yaml')
    cpu = None
    try:
        assert gpu_entered.wait(8)
        cpu = cpu_manager.start_run(offline_runtime / 'cpu.yaml')
        assert cpu_entered.wait(8)
        result = _join(cpu_manager, cpu)
        assert result['status'] == 'completed'
        assert result['scheduling']['resource'] == 'cpu'
        assert result['scheduling']['lease']['state'] == 'not_required'
        assert gpu_manager.get_run(gpu.run_id)['scheduling']['lease']['state'] == 'held'
        history = gpu_lease.gpu_lock_path().with_name('gpu-0.history.jsonl').read_text().splitlines()
        assert all(json.loads(line)['identity']['run_id'] != cpu.run_id for line in history)
    finally:
        release.set()
        _join(gpu_manager, gpu)
        if cpu is not None:
            cpu_manager._get_managed(cpu.run_id).thread.join(timeout=8)


def test_running_cancellation_releases_next_run(offline_runtime, monkeypatch):
    blocked = _watch_contention(monkeypatch)
    entered, next_entered = threading.Event(), threading.Event()

    def execute(managed, config):
        if config.project_name == 'running':
            entered.set()
            assert managed.stop_event.wait(8)
        else:
            next_entered.set()

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    first = first_manager.start_run(offline_runtime / 'running.yaml')
    second = None
    try:
        assert entered.wait(8)
        second = second_manager.start_run(offline_runtime / 'next.yaml')
        assert blocked.wait(8)
        assert first_manager.stop_run(first.run_id)
        assert next_entered.wait(8)
        assert _join(first_manager, first)['status'] == 'cancelled'
        assert _join(second_manager, second)['status'] == 'completed'
    finally:
        first_manager.stop_run(first.run_id)
        first_manager._get_managed(first.run_id).thread.join(timeout=8)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)


def test_os_lock_released_by_process_death_without_deleting_evidence(offline_runtime, monkeypatch):
    script = '''
import json, sys, threading
from arrietty.training.gpu_lease import OwnedFileLock, gpu_lock_path
identity = json.loads(sys.argv[1])
lock = OwnedFileLock.acquire(gpu_lock_path(), identity, 'gpu', stop_event=threading.Event(), wait=True)
print('LOCKED', flush=True)
threading.Event().wait()
'''
    identity = {'run_id': 'child', 'project_root': str(offline_runtime), 'output_dir': str(offline_runtime / 'child'), 'config_path': str(offline_runtime / 'child.yaml')}
    process = subprocess.Popen(
        [sys.executable, '-c', script, json.dumps(identity)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=_child_env(),
    )
    release, acquired, stop = threading.Event(), threading.Event(), threading.Event()
    waiter = None
    try:
        assert _line(process) == 'LOCKED'
        inode = gpu_lease.gpu_lock_path().stat().st_ino
        blocked = _watch_contention(monkeypatch)

        def contend():
            lock = gpu_lease.OwnedFileLock.acquire(
                gpu_lease.gpu_lock_path(), {**identity, 'run_id': 'waiter'}, 'gpu',
                stop_event=stop, wait=True,
            )
            try:
                acquired.set()
                assert release.wait(8)
            finally:
                lock.close()

        waiter = threading.Thread(target=contend, daemon=True)
        waiter.start()
        assert blocked.wait(8) and not acquired.is_set()
        process.kill()
        process.wait(timeout=8)
        assert acquired.wait(8)
        assert gpu_lease.gpu_lock_path().stat().st_ino == inode
        assert gpu_lease.gpu_lock_path().with_name('gpu-0.history.jsonl').is_file()
    finally:
        stop.set()
        release.set()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=8)
        if waiter is not None:
            waiter.join(timeout=8)
            assert not waiter.is_alive()


def test_dead_waiting_manager_is_interrupted_not_restarted(offline_runtime):
    script = '''
import json, sys, threading
from pathlib import Path
from types import SimpleNamespace as N
from arrietty.config_training import DatasetConfig
from arrietty.training import gpu_lease, runtime
from arrietty.training.runtime import TrainerManager
root = Path(sys.argv[1])
identity = {'run_id': 'blocker', 'project_root': str(root), 'output_dir': str(root / 'blocker'), 'config_path': str(root / 'blocker.yaml')}
blocker = gpu_lease.OwnedFileLock.acquire(gpu_lease.gpu_lock_path(), identity, 'gpu', stop_event=threading.Event(), wait=True)
path = root / 'queued.yaml'
config = N(source_path=path, output_dir=root / 'output', project_name='queued', run_mode='generate', trainer=N(backend='acestep', device='cuda', model_variant='base', sample_subdir='samples', epochs=1, log_level='info', capture_system_stats=True, log_every=1, asset_offline_mode=True), dataset=DatasetConfig())
runtime.load_run_config = lambda path: config
blocked = threading.Event()
original = gpu_lease._try_lock
def watch(fd):
    result = original(fd)
    if not result:
        blocked.set()
    return result
gpu_lease._try_lock = watch
manager = TrainerManager(root)
record = manager.start_run(path)
assert blocked.wait(8)
print('QUEUED ' + record.run_id, flush=True)
threading.Event().wait()
'''
    process = subprocess.Popen(
        [sys.executable, '-c', script, str(offline_runtime)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=_child_env(),
    )
    try:
        line = _line(process)
        assert line.startswith('QUEUED ')
        run_id = line.split()[1]
        observer = TrainerManager(offline_runtime)
        assert observer.get_run(run_id)['scheduling']['state'] == 'waiting'
        process.kill()
        process.wait(timeout=8)
        restored = TrainerManager(offline_runtime)
        record = restored.get_run(run_id)
        assert record['status'] == record['stage'] == 'interrupted'
        assert record['scheduling']['previous_state'] == 'waiting'
        assert record['started_at'] is None and record['finished_at'] is None
        assert record['scheduling']['lease']['state'] == 'unknown_after_owner_exit'
        assert not restored._runs and not restored.stop_run(run_id)
        persisted = json.loads((offline_runtime / 'output' / 'run-registry.json').read_text())
        assert next(row for row in persisted['runs'] if row['run_id'] == run_id)['status'] == 'interrupted'
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=8)


_WORKER_BOOTSTRAP = r'''
import os, subprocess, sys
from pathlib import Path
from types import SimpleNamespace as N

expected_prefix = Path(os.environ['ARRIETTY_TEST_WORKER_PREFIX']).resolve()
expected_base_prefix = Path(os.environ['ARRIETTY_TEST_WORKER_BASE_PREFIX']).resolve()
assert Path(sys.prefix).resolve() == expected_prefix
assert Path(sys.base_prefix).resolve() == expected_base_prefix
import yaml
assert Path(yaml.__file__).resolve() == Path(
    os.environ['ARRIETTY_TEST_WORKER_YAML']
).resolve()
from arrietty.config_training import DatasetConfig
import arrietty.training.runtime as runtime
import arrietty.data.manifest_paths as manifests
import arrietty.provenance as provenance
import arrietty.training.artifact_index as artifacts

def config(path):
    path = Path(path)
    return N(source_path=path, run_mode='generate', trainer=N(backend='acestep', device='cuda'), dataset=DatasetConfig(), eval=N(adapter_path=None, audio_output=None))
runtime.load_run_config = config
runtime.dump_run_config = lambda config: '{}'
runtime._expects_audio_artifact = lambda config: False
runtime.validate_vendor_repo = lambda config: None
runtime.TrainerManager._ensure_checkpoints = lambda self, config, managed: None
manifests.materialize_manifest_paths = lambda *args: None
provenance.write_provenance = lambda *args: None
artifacts.materialize_declared_outputs = lambda *args: None
artifacts.write_artifact_index = lambda *args: None

def execute(managed, config):
    if config.source_path.stem == 'tree':
        child = subprocess.Popen([sys.executable, '-c', "import threading; print('ready', flush=True); threading.Event().wait()"], stdout=subprocess.PIPE, text=True)
        assert child.stdout.readline().strip() == 'ready'
        runtime.emit_run_event(managed, level='info', kind='lifecycle', message='tree-ready', payload={'child_pid': child.pid})
        child.wait()
    else:
        runtime.emit_run_event(managed, level='info', kind='lifecycle', message='worker-entered')
        with open(os.environ['ARRIETTY_TEST_FIFO'], 'rb', buffering=0) as gate:
            assert gate.read(1) == b'x'
runtime.execute_backend_run = execute
from arrietty.backend_worker import main
main()
'''


def _configure_worker(tmp_path, monkeypatch):
    import arrietty.backend_environments as environments
    import arrietty.backend_preparation as preparation

    import shutil
    import sysconfig
    import yaml

    environment_root = tmp_path / 'env'
    created = subprocess.run(
        [
            sys.executable, '-m', 'venv', '--without-pip',
            '--system-site-packages', str(environment_root),
        ],
        capture_output=True, text=True, timeout=8,
    )
    assert created.returncode == 0, created.stderr
    python = environment_root / 'bin' / 'python'

    current_prefix = Path(sys.prefix).resolve()
    site_locations = {}
    for scheme in ('purelib', 'platlib'):
        source = Path(sysconfig.get_path(scheme)).resolve()
        destination = environment_root / source.relative_to(current_prefix)
        site_locations[destination] = source
    for destination, source in site_locations.items():
        assert source.is_dir(), f'current Python site-packages are missing: {source}'
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        elif destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source, target_is_directory=True)

    (tmp_path / '.acestep.use.lock').write_text('', encoding='utf-8')
    environment = SimpleNamespace(root=environment_root, python=python, valid=True, error=None)
    monkeypatch.setenv('ARRIETTY_TEST_WORKER_PREFIX', str(environment_root))
    monkeypatch.setenv('ARRIETTY_TEST_WORKER_BASE_PREFIX', str(Path(sys.base_prefix).resolve()))
    monkeypatch.setenv('ARRIETTY_TEST_WORKER_YAML', str(Path(yaml.__file__).resolve()))
    monkeypatch.setattr(environments, 'backend_environment', lambda *args, **kwargs: environment)
    monkeypatch.setattr(preparation, 'backend_worker_lease_bootstrap', lambda: _WORKER_BOOTSTRAP)

    @contextmanager
    def use(*args, **kwargs):
        yield

    monkeypatch.setattr(preparation, 'backend_environment_use', use)
    fifo = tmp_path / 'worker-gate'
    os.mkfifo(fifo)
    gate = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    monkeypatch.setenv('ARRIETTY_TEST_FIFO', str(fifo))
    monkeypatch.setenv('PYTHONPATH', _child_env()['PYTHONPATH'])
    return gate


def _rejected_worker_request(request, fds):
    script = '''
import json, sys
from arrietty.backend_worker import run_request
try:
    run_request(json.load(sys.stdin))
except Exception as exc:
    print('REJECTED ' + str(exc))
    sys.exit(0)
sys.exit(3)
'''
    result = subprocess.run(
        [sys.executable, '-c', script], input=json.dumps(request), text=True,
        capture_output=True, env=_child_env(), pass_fds=tuple(fds), timeout=8,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith('REJECTED ')


def test_real_worker_delegation_and_wrong_run_rejection(offline_runtime, monkeypatch):
    gate = _configure_worker(offline_runtime, monkeypatch)
    blocked = _watch_contention(monkeypatch)
    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    first = first_manager.start_run(offline_runtime / 'worker.yaml')
    second = None
    try:
        _event(first_manager, first, 'worker-entered')
        managed = first_manager._get_managed(first.run_id)
        running = first_manager.get_run(first.run_id)
        assert running['scheduling']['lineage']['worker_pid'] != os.getpid()
        assert running['scheduling']['lease']['owner_run_id'] == first.run_id
        second = second_manager.start_run(offline_runtime / 'second.yaml')
        assert blocked.wait(8)
        assert second_manager.get_run(second.run_id)['scheduling']['state'] == 'waiting'

        request = {
            'project_root': str(offline_runtime), 'record': managed.record.to_dict(),
            'run_liveness_delegation': managed.run_guard.delegation(),
            'gpu_lease_delegation': managed.gpu_lease.delegation(),
        }
        wrong = dict(request)
        wrong['record'] = {**request['record'], 'run_id': 'different-run'}
        _rejected_worker_request(wrong, [managed.run_guard.fd, managed.gpu_lease.fd])
        missing = dict(request)
        missing.pop('gpu_lease_delegation')
        _rejected_worker_request(missing, [managed.run_guard.fd])
        independent = os.open(gpu_lease.gpu_lock_path(), os.O_RDWR)
        try:
            unrelated = dict(request)
            unrelated['gpu_lease_delegation'] = {**request['gpu_lease_delegation'], 'fd': independent}
            _rejected_worker_request(unrelated, [managed.run_guard.fd, independent])
        finally:
            os.close(independent)
        assert first_manager.get_run(first.run_id)['status'] == 'running'

        os.write(gate, b'x')
        assert _join(first_manager, first)['status'] == 'completed'
        _event(second_manager, second, 'worker-entered')
        os.write(gate, b'x')
        result = _join(second_manager, second)
        assert result['status'] == 'completed'
        persisted_events = read_persisted_events(result)
        assert [event['index'] for event in persisted_events] == list(range(len(persisted_events)))
        assert any(event['message'] == 'GPU lease acquired.' for event in persisted_events)
        assert any(event['message'] == 'GPU lease released.' for event in persisted_events)
    finally:
        os.write(gate, b'xx')
        first_manager._get_managed(first.run_id).thread.join(timeout=8)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)
        os.close(gate)


@pytest.mark.skipif(not hasattr(os, 'pidfd_open'), reason='pidfd is needed to observe descendant exit')
def test_worker_cancellation_stops_owned_tree_before_next_job(offline_runtime, monkeypatch):
    gate = _configure_worker(offline_runtime, monkeypatch)
    blocked = _watch_contention(monkeypatch)
    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    first = first_manager.start_run(offline_runtime / 'tree.yaml')
    second = None
    pidfd = None
    try:
        event = _event(first_manager, first, 'tree-ready')
        pidfd = os.pidfd_open(event.payload['child_pid'], 0)
        second = second_manager.start_run(offline_runtime / 'second.yaml')
        assert blocked.wait(8)
        assert first_manager.stop_run(first.run_id)
        assert select.select([pidfd], [], [], 8)[0], 'owned descendant survived cancellation'
        assert _join(first_manager, first)['status'] == 'cancelled'
        _event(second_manager, second, 'worker-entered')
        os.write(gate, b'x')
        assert _join(second_manager, second)['status'] == 'completed'
    finally:
        if pidfd is not None:
            os.close(pidfd)
        first_manager.stop_run(first.run_id)
        os.write(gate, b'xx')
        first_manager._get_managed(first.run_id).thread.join(timeout=8)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)
        os.close(gate)


def _watch_terminal_notifications(monkeypatch, manager, managed):
    notifications = []
    with managed.condition:
        original = managed.condition.notify_all

        def notify():
            saved = manager._store.get(managed.record.run_id)
            if saved and saved.get('finished_at'):
                notifications.append((
                    saved['status'], saved['scheduling']['state'],
                    saved['scheduling']['lease']['state'],
                    managed.run_guard is None, managed.gpu_lease is None,
                ))
            original()

        monkeypatch.setattr(managed.condition, 'notify_all', notify)
    return notifications


def _stream_until(manager, record, message):
    events, errors = [], []
    ready, done = threading.Event(), threading.Event()

    def consume():
        try:
            for event in manager.iter_events(record.run_id):
                events.append(event)
                if event['message'] == message:
                    ready.set()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    assert ready.wait(8), f'stream did not receive {message!r}'
    return events, errors, done, reader


@pytest.mark.parametrize('outcome', ['success', 'collision', 'failed', 'cancelled', 'stopped'])
def test_terminal_notification_and_stream_wait_for_scheduling(offline_runtime, monkeypatch, outcome):
    from arrietty.config import ConfigError
    import arrietty.training.artifact_index as artifacts

    manager = TrainerManager(offline_runtime)
    entered, proceed = threading.Event(), threading.Event()
    at_release, allow_release = threading.Event(), threading.Event()
    watched, runs, retained = [], [], []
    original_emit = runtime.emit_run_event

    def emit(managed, **kwargs):
        if kwargs['message'] == 'GPU lease released.':
            at_release.set()
            assert allow_release.wait(8)
        return original_emit(managed, **kwargs)

    def execute(managed, config):
        runs.append(managed)
        watched.append(_watch_terminal_notifications(monkeypatch, manager, managed))
        runtime.emit_run_event(managed, level='info', kind='lifecycle', message='backend-ready')
        entered.set()
        assert proceed.wait(8)
        if outcome == 'failed':
            raise RuntimeError('original backend failure')
        if outcome in {'cancelled', 'stopped'}:
            managed.record.status = managed.record.stage = outcome

    def retain(path, declared):
        retained.append(runs[0].record.status)
        if outcome != 'success':
            raise ConfigError('retention collision')

    def index(path):
        assert retained
        (path / 'artifacts.json').write_text('{}', encoding='utf-8')

    monkeypatch.setattr(runtime, 'emit_run_event', emit)
    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    monkeypatch.setattr(artifacts, 'materialize_declared_outputs', retain)
    monkeypatch.setattr(artifacts, 'write_artifact_index', index)
    record = manager.start_run(offline_runtime / 'first.yaml')
    reader = None
    try:
        assert entered.wait(8)
        events, errors, done, reader = _stream_until(manager, record, 'backend-ready')
        proceed.set()
        assert at_release.wait(8)
        saved = TrainerManager(offline_runtime).get_run(record.run_id)
        assert saved['status'] == 'running' and saved['finished_at'] is None
        assert not done.wait(0.1)
        allow_release.set()
        final = _join(manager, record)
        reader.join(timeout=8)
        assert not reader.is_alive() and not errors
        expected = {'success': 'completed', 'collision': 'failed', 'failed': 'failed',
                    'cancelled': 'cancelled', 'stopped': 'stopped'}[outcome]
        state = 'finished' if expected == 'completed' else expected
        assert final['status'] == expected
        assert retained == ['running' if outcome in {'success', 'collision'} else expected]
        assert watched[0] == [(expected, state, 'released', True, True)]
        assert (record.output_dir / 'artifacts.json').is_file()
        assert events == manager.get_events(record.run_id)
        releases = [event for event in events if event['message'] == 'GPU lease released.']
        assert len(releases) == 1
        assert releases[0]['payload']['scheduling']['state'] == state
        assert sum(event['message'] == 'Run completed.' for event in events) == (outcome == 'success')
        if outcome == 'failed':
            assert final['error'] == 'original backend failure'
        if outcome in {'cancelled', 'stopped'}:
            assert final['error'] is None
    finally:
        proceed.set()
        allow_release.set()
        manager._get_managed(record.run_id).thread.join(timeout=8)
        if reader is not None:
            reader.join(timeout=8)


@pytest.mark.parametrize('point', ['retain', 'retain_exit', 'index', 'release_event', 'publish_once', 'publish_terminal'])
def test_finalization_errors_release_waiters_and_keep_stream_consistent(offline_runtime, monkeypatch, point):
    import arrietty.training.artifact_index as artifacts

    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    blocked = _watch_contention(monkeypatch)
    entered, proceed, next_entered = threading.Event(), threading.Event(), threading.Event()
    first_dir, watched, attempts, commits, emitted = [], [], [], [], []
    original_emit, original_publish = runtime.emit_run_event, first_manager._publish

    def execute(managed, config):
        if config.project_name == 'broken':
            first_dir.append(managed.record.output_dir)
            watched.append(_watch_terminal_notifications(monkeypatch, first_manager, managed))
            entered.set()
            assert proceed.wait(8)
        else:
            next_entered.set()

    def retain(path, declared):
        attempts.append(('retain', path))
        if first_dir and path == first_dir[0]:
            if point == 'retain':
                raise RuntimeError('retention broke')
            if point == 'retain_exit':
                raise SystemExit('retention exit')

    def index(path):
        attempts.append(('index', path))
        if first_dir and path == first_dir[0] and point == 'index':
            raise RuntimeError('index broke')
        (path / 'artifacts.json').write_text('{}', encoding='utf-8')

    def emit(managed, **kwargs):
        if (point == 'release_event' and first_dir and managed.record.output_dir == first_dir[0]
                and kwargs['message'] == 'GPU lease released.' and not emitted):
            emitted.append(True)
            original_emit(managed, **kwargs)
            raise RuntimeError('release event broke')
        return original_emit(managed, **kwargs)

    def publish(managed):
        if (first_dir and managed.record.output_dir == first_dir[0]
                and managed.record.finished_at is not None and managed.record.status == 'completed'):
            commits.append(True)
            if point == 'publish_terminal' or (point == 'publish_once' and len(commits) == 1):
                raise OSError('publish broke')
        return original_publish(managed)

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    monkeypatch.setattr(runtime, 'emit_run_event', emit)
    monkeypatch.setattr(artifacts, 'materialize_declared_outputs', retain)
    monkeypatch.setattr(artifacts, 'write_artifact_index', index)
    monkeypatch.setattr(first_manager, '_publish', publish)
    first = first_manager.start_run(offline_runtime / 'broken.yaml')
    second = None
    try:
        assert entered.wait(8)
        second = second_manager.start_run(offline_runtime / 'next.yaml')
        assert blocked.wait(8)
        proceed.set()
        assert next_entered.wait(8)
        final = _join(first_manager, first)
        assert _join(second_manager, second)['status'] == 'completed'
        expected = 'completed' if point == 'publish_once' else 'failed'
        state = 'finished' if expected == 'completed' else 'failed'
        assert final['status'] == expected
        assert watched[0] == [(expected, state, 'released', True, True)]
        assert ('index', first_dir[0]) in attempts
        if point == 'publish_once':
            assert len(commits) == 2 and final['error'] is None
        else:
            detail = {'retain': 'retention broke', 'retain_exit': 'retention exit',
                      'index': 'index broke', 'release_event': 'release event broke',
                      'publish_terminal': 'publish broke'}[point]
            assert detail in final['error']
        events = first_manager.get_events(first.run_id)
        persisted = read_persisted_events(final)
        assert persisted == events
        assert [event['index'] for event in persisted] == list(range(len(persisted)))
        assert sum(event['message'] == 'Run completed.' for event in events) == (expected == 'completed')
        scheduling = [event['payload']['scheduling'] for event in events if 'scheduling' in event['payload']]
        assert scheduling[-1]['state'] == state
        assert scheduling[-1]['lease']['state'] == 'released'
        assert first_manager._store.get(first.run_id)['run_ref'] == final['run_ref']
    finally:
        proceed.set()
        first_manager._get_managed(first.run_id).thread.join(timeout=8)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)


def test_queued_cancellation_stream_includes_final_scheduling(offline_runtime, monkeypatch):
    blocked = _watch_contention(monkeypatch)
    entered, release_holder, waiter_entered = threading.Event(), threading.Event(), threading.Event()
    at_release, allow_release = threading.Event(), threading.Event()
    waiter_id = []
    original_emit = runtime.emit_run_event

    def execute(managed, config):
        if config.project_name == 'holder':
            entered.set()
            assert release_holder.wait(8)
        else:
            waiter_entered.set()

    def emit(managed, **kwargs):
        if waiter_id and managed.record.run_id == waiter_id[0] and kwargs['message'] == 'Scheduling finished.':
            at_release.set()
            assert allow_release.wait(8)
        return original_emit(managed, **kwargs)

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    monkeypatch.setattr(runtime, 'emit_run_event', emit)
    holder_manager, waiter_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    holder = holder_manager.start_run(offline_runtime / 'holder.yaml')
    waiter = None
    reader = None
    try:
        assert entered.wait(8)
        waiter = waiter_manager.start_run(offline_runtime / 'waiter.yaml')
        waiter_id.append(waiter.run_id)
        assert blocked.wait(8)
        managed = waiter_manager._get_managed(waiter.run_id)
        notifications = _watch_terminal_notifications(monkeypatch, waiter_manager, managed)
        events, errors, done, reader = _stream_until(waiter_manager, waiter, 'Run queued.')
        assert waiter_manager.stop_run(waiter.run_id)
        assert at_release.wait(8)
        saved = holder_manager.get_run(waiter.run_id)
        assert saved['status'] == 'queued' and saved['finished_at'] is None
        assert not done.wait(0.1)
        allow_release.set()
        final = _join(waiter_manager, waiter)
        reader.join(timeout=8)
        assert not reader.is_alive() and not errors and not waiter_entered.is_set()
        assert final['status'] == 'cancelled' and final['started_at'] is None
        assert notifications == [('cancelled', 'cancelled', 'not_acquired', True, True)]
        assert events == waiter_manager.get_events(waiter.run_id)
        scheduling = [event for event in events if event['message'] == 'Scheduling finished.']
        assert len(scheduling) == 1
        assert scheduling[0]['payload']['scheduling']['lease']['state'] == 'not_acquired'
        assert not any(event['message'] == 'Run completed.' for event in events)
    finally:
        allow_release.set()
        release_holder.set()
        holder_manager._get_managed(holder.run_id).thread.join(timeout=8)
        if waiter is not None:
            waiter_manager._get_managed(waiter.run_id).thread.join(timeout=8)
        if reader is not None:
            reader.join(timeout=8)


@pytest.mark.parametrize('cancel', [False, True])
def test_inherited_worker_defers_terminal_publication_to_parent(offline_runtime, monkeypatch, cancel):
    import arrietty.training.artifact_index as artifacts

    gate = _configure_worker(offline_runtime, monkeypatch)
    blocked = _watch_contention(monkeypatch)
    at_release, allow_release = threading.Event(), threading.Event()
    monkeypatch.setattr(artifacts, 'write_artifact_index',
                        lambda path: (path / 'artifacts.json').write_text('{}', encoding='utf-8'))
    first_manager, second_manager = TrainerManager(offline_runtime), TrainerManager(offline_runtime)
    first = first_manager.start_run(offline_runtime / 'worker.yaml')
    second = None
    reader = None
    try:
        _event(first_manager, first, 'worker-entered')
        managed = first_manager._get_managed(first.run_id)
        notifications = _watch_terminal_notifications(monkeypatch, first_manager, managed)
        events, errors, done, reader = _stream_until(first_manager, first, 'worker-entered')
        second = second_manager.start_run(offline_runtime / 'second.yaml')
        assert blocked.wait(8)
        original_release = first_manager._release_scheduling

        def release(run):
            if run is managed:
                at_release.set()
                assert allow_release.wait(8)
            return original_release(run)

        monkeypatch.setattr(first_manager, '_release_scheduling', release)
        if cancel:
            assert first_manager.stop_run(first.run_id)
        else:
            os.write(gate, b'x')
        assert at_release.wait(8)
        saved = second_manager.get_run(first.run_id)
        assert saved['status'] == 'running' and saved['finished_at'] is None
        assert saved['scheduling']['lease']['state'] == 'held'
        assert second_manager.get_run(second.run_id)['status'] == 'queued'
        assert (first.output_dir / 'artifacts.json').is_file()
        assert not done.wait(0.1)
        allow_release.set()
        final = _join(first_manager, first)
        reader.join(timeout=8)
        assert not reader.is_alive() and not errors
        expected = 'cancelled' if cancel else 'completed'
        state = 'cancelled' if cancel else 'finished'
        assert final['status'] == expected
        assert notifications == [(expected, state, 'released', True, True)]
        assert events == first_manager.get_events(first.run_id)
        assert sum(event['message'] == 'GPU lease released.' for event in events) == 1
        assert sum(event['message'] == 'Run completed.' for event in events) == (not cancel)
        _event(second_manager, second, 'worker-entered')
        os.write(gate, b'x')
        assert _join(second_manager, second)['status'] == 'completed'
    finally:
        allow_release.set()
        first_manager.stop_run(first.run_id)
        os.write(gate, b'xx')
        first_manager._get_managed(first.run_id).thread.join(timeout=8)
        if second is not None:
            second_manager._get_managed(second.run_id).thread.join(timeout=8)
        if reader is not None:
            reader.join(timeout=8)
        os.close(gate)


def test_failed_outcome_is_not_published_during_retention(offline_runtime, monkeypatch):
    import arrietty.training.artifact_index as artifacts

    entered, proceed = threading.Event(), threading.Event()
    runs = []

    def execute(managed, config):
        runs.append(managed)
        raise RuntimeError('original failure')

    def retain(path, declared):
        assert runs[0].record.status == 'failed'
        entered.set()
        assert proceed.wait(8)

    monkeypatch.setattr(runtime, 'execute_backend_run', execute)
    monkeypatch.setattr(artifacts, 'materialize_declared_outputs', retain)
    manager = TrainerManager(offline_runtime)
    record = manager.start_run(offline_runtime / 'failed.yaml')
    try:
        assert entered.wait(8)
        local = manager.get_run(record.run_id)
        assert local['status'] == 'running' and local['stage'] == 'finalizing'
        assert local['finished_at'] is None
        assert manager.list_runs()[0]['status'] == 'running'
        assert TrainerManager(offline_runtime).get_run(record.run_id)['status'] == 'running'
        proceed.set()
        final = _join(manager, record)
        assert final['status'] == 'failed' and final['error'] == 'original failure'
        assert manager.get_run(record.run_id)['status'] == 'failed'
    finally:
        proceed.set()
        manager._get_managed(record.run_id).thread.join(timeout=8)


def test_worker_validation_only_result_survives_filtered_dataset_event(offline_runtime, monkeypatch):
    import arrietty.backend_preparation as preparation

    def warning_config(path):
        config = _config(path)
        config.trainer.log_level = 'warning'
        return config

    monkeypatch.setattr(runtime, 'load_run_config', warning_config)
    gate = _configure_worker(offline_runtime, monkeypatch)
    replacement = '''def validation_config(path):
    value = config(path)
    value.run_mode = 'train'
    value.dataset.preprocess_steps = [{'type': 'dataset_validator'}]
    return value
runtime.load_run_config = validation_config
import types
pipeline = types.ModuleType('arrietty.data.pipeline')
pipeline.materialize_dataset_pipeline = lambda *args: {'output_examples': 0, 'validation_only': True}
sys.modules['arrietty.data.pipeline'] = pipeline
'''
    bootstrap = _WORKER_BOOTSTRAP.replace('runtime.load_run_config = config\n', replacement)
    assert bootstrap != _WORKER_BOOTSTRAP
    monkeypatch.setattr(preparation, 'backend_worker_lease_bootstrap', lambda: bootstrap)
    manager = TrainerManager(offline_runtime)
    record = manager.start_run(offline_runtime / 'validation.yaml')
    try:
        final = _join(manager, record)
        messages = [event['message'] for event in manager.get_events(record.run_id)]
        assert final['status'] == final['stage'] == 'completed'
        assert final['finished_at'] is not None
        assert final['scheduling']['lease']['state'] == 'released'
        assert 'Dataset validation completed; training was not started.' not in messages
        assert 'Run completed.' not in messages
        assert messages.count('GPU lease released.') == 1
    finally:
        manager._get_managed(record.run_id).thread.join(timeout=8)
        os.close(gate)
