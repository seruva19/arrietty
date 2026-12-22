from __future__ import annotations

import copy
import hashlib
import json
import os
import shlex
import threading
import uuid
from pathlib import Path
from typing import Any

from arrietty.training.events import utc_now_iso
from arrietty.training.gpu_lease import file_lock


_ACTIVE = {'dispatching', 'running'}
_TERMINAL = {'completed', 'failed', 'cancelled', 'stopped', 'interrupted'}
_VALID_STATUSES = {'pending', *_ACTIVE, *_TERMINAL}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_command(config_path: Path, run_mode: str) -> str:
    if run_mode not in {'train', 'generate'}:
        raise ValueError(f'No CLI command for run mode: {run_mode}')
    args = ['arrietty', run_mode, '--config', str(config_path)]
    if os.name == 'nt':
        quoted_path = str(config_path).replace("'", "''")
        return f"arrietty {run_mode} --config '{quoted_path}'"
    return shlex.join(args)


class JobQueue:
    """Persist ordered jobs and admit one at a time through the ordinary run manager."""

    def __init__(self, project_root: Path, manager: Any) -> None:
        self.root = project_root.resolve()
        self.manager = manager
        self.path = self.root / 'output' / 'job-queue.json'
        self.lock_path = self.path.with_name('.job-queue.lock')
        self.worker_path = self.path.with_name('.job-queue-worker.lock')
        self._thread_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_recovery_warning: str | None = None
        if self.path.is_file():
            self._ensure_worker()

    def _quarantine_corrupt(self, reason: str) -> None:
        stamp = utc_now_iso().replace(":", "-").replace("+", "_")
        backup = self.path.with_name(f"job-queue.corrupt-{stamp}.json")
        if self.path.exists():
            self.path.replace(backup)
            self.last_recovery_warning = (
                f"Recovered from corrupted job-queue.json ({reason}); backup saved as {backup.name}."
            )
        else:
            self.last_recovery_warning = f"Recovered from corrupted job-queue.json ({reason})."

    @staticmethod
    def _is_valid_job_entry(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        job_id = item.get('id')
        status = item.get('status')
        if not isinstance(job_id, str) or not job_id.strip():
            return False
        if not isinstance(status, str) or status not in _VALID_STATUSES:
            return False
        if status in {'pending', 'dispatching', 'running'}:
            if type(item.get('cancel_requested')) is not bool:
                return False
            if not isinstance(item.get('config_path'), str) or not item['config_path'].strip():
                return False
            if not isinstance(item.get('graph_path'), str) or not item['graph_path'].strip():
                return False
            if status in {'pending', 'dispatching'}:
                if not isinstance(item.get('config_sha256'), str) or not item['config_sha256'].strip():
                    return False
                if not isinstance(item.get('graph_sha256'), str) or not item['graph_sha256'].strip():
                    return False
                if not isinstance(item.get('name'), str):
                    return False
                if item.get('sink_node_id') is not None and not isinstance(item.get('sink_node_id'), str):
                    return False
                if item.get('workflow_id') is not None and not isinstance(item.get('workflow_id'), str):
                    return False
            run_id = item.get('run_id')
            if status == 'running' and (not isinstance(run_id, str) or not run_id.strip()):
                return False
            if status == 'dispatching' and run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
                return False
        return True

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            raw_text = self.path.read_text(encoding='utf-8')
            value = json.loads(raw_text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._quarantine_corrupt(str(exc))
            return []
        if isinstance(value, dict) and 'version' in value and value.get('version') != 1:
            raise ValueError(f"Unsupported job-queue.json schema version: {value.get('version')!r}")
        if not isinstance(value, dict) or value.get('version') != 1 or not isinstance(value.get('jobs'), list):
            self._quarantine_corrupt('Job queue file has an invalid structure.')
            return []
        jobs = [item for item in value['jobs'] if self._is_valid_job_entry(item)]
        if len(jobs) != len(value['jobs']):
            self._quarantine_corrupt('Job queue contains malformed job entries.')
            return []
        return jobs

    def _write(self, jobs: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f'.job-queue-{uuid.uuid4().hex}.tmp')
        try:
            temporary.write_text(json.dumps({'version': 1, 'jobs': jobs}, indent=2, ensure_ascii=False), encoding='utf-8')
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def list(self) -> list[dict[str, Any]]:
        with file_lock(self.lock_path):
            jobs = copy.deepcopy(self._read())
        if any(job['status'] in _ACTIVE or job['status'] == 'pending' for job in jobs):
            self._ensure_worker()
        return jobs

    def enqueue(self, *, config_path: Path, graph_path: Path, name: str,
                sink_node_id: str, workflow_id: str | None, run_mode: str) -> dict[str, Any]:
        job = {
            'id': uuid.uuid4().hex, 'name': name, 'sink_node_id': sink_node_id,
            'workflow_id': workflow_id, 'run_mode': run_mode,
            'config_path': str(config_path.resolve()), 'graph_path': str(graph_path.resolve()),
            'config_sha256': _digest(config_path), 'graph_sha256': _digest(graph_path),
            'status': 'pending', 'cancel_requested': False, 'cancel_error': None, 'run_id': None,
            'error': None, 'queued_at': utc_now_iso(),
        }
        with file_lock(self.lock_path):
            jobs = self._read()
            jobs.append(job)
            self._write(jobs)
        self._ensure_worker()
        return copy.deepcopy(job)

    def _update(self, job_id: str, change: Any) -> dict[str, Any]:
        with file_lock(self.lock_path):
            jobs = self._read()
            job = next((item for item in jobs if item['id'] == job_id), None)
            if job is None:
                raise KeyError(job_id)
            change(job, jobs)
            self._write(jobs)
            return copy.deepcopy(job)

    def cancel(self, job_id: str) -> dict[str, Any]:
        def change(job: dict[str, Any], _jobs: list[dict[str, Any]]) -> None:
            if job['status'] == 'pending':
                job['status'] = 'cancelled'
            elif job['status'] in _ACTIVE:
                job['cancel_requested'] = True
            else:
                raise ValueError('Job has already finished.')
        result = self._update(job_id, change)
        self._ensure_worker()
        return result

    def move(self, job_id: str, direction: str) -> dict[str, Any]:
        if direction not in {'up', 'down'}:
            raise ValueError('Direction must be up or down.')

        def change(job: dict[str, Any], jobs: list[dict[str, Any]]) -> None:
            if job['status'] != 'pending':
                raise ValueError('Only pending jobs can be reordered.')
            pending = [index for index, item in enumerate(jobs) if item['status'] == 'pending']
            position = pending.index(jobs.index(job))
            other = position + (-1 if direction == 'up' else 1)
            if 0 <= other < len(pending):
                a, b = pending[position], pending[other]
                jobs[a], jobs[b] = jobs[b], jobs[a]
        return self._update(job_id, change)

    def snapshot(self, job_id: str) -> dict[str, str]:
        job = next((item for item in self.list() if item['id'] == job_id), None)
        if job is None:
            raise KeyError(job_id)
        self._verify_snapshot(job)
        run_mode = job.get('run_mode')
        if not isinstance(run_mode, str) or not run_mode.strip():
            raise ValueError('The queued workflow snapshot is missing run_mode.')
        path = Path(job['config_path'])
        return {'yaml': path.read_text(encoding='utf-8'), 'command': snapshot_command(path, run_mode)}

    def _verify_snapshot(self, job: dict[str, Any]) -> None:
        base = (self.root / 'output' / 'graph-configs').resolve()
        for key in ('config', 'graph'):
            raw_path = job.get(f'{key}_path')
            expected_sha = job.get(f'{key}_sha256')
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError('The queued workflow snapshot has changed or is unavailable.')
            if not isinstance(expected_sha, str) or not expected_sha.strip():
                raise ValueError('The queued workflow snapshot has changed or is unavailable.')
            path = Path(raw_path).resolve()
            if not path.is_relative_to(base) or not path.is_file() or _digest(path) != expected_sha:
                raise ValueError('The queued workflow snapshot has changed or is unavailable.')

    def _ensure_worker(self) -> None:
        with self._thread_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, name='arrietty-job-queue', daemon=True)
                self._thread.start()

    def _claim(self) -> tuple[dict[str, Any] | None, bool]:
        with file_lock(self.lock_path):
            jobs = self._read()
            active = next((job for job in jobs if job['status'] in _ACTIVE), None)
            if active is not None:
                return copy.deepcopy(active), False
            job = next((item for item in jobs if item['status'] == 'pending'), None)
            if job is None:
                return None, False
            job['status'] = 'dispatching'
            self._write(jobs)
            return copy.deepcopy(job), True

    def _work(self) -> None:
        try:
            # Only one process may dispatch this project's jobs. API mutations use a separate lock.
            with file_lock(self.worker_path):
                while True:
                    with self._thread_lock:
                        job, claimed = self._claim()
                        if job is None:
                            self._thread = None
                            return
                    if claimed:
                        self._dispatch(job)
                    else:
                        self._monitor(job)
        finally:
            with self._thread_lock:
                if self._thread is threading.current_thread():
                    self._thread = None

    def _finish(self, job_id: str, status: str, error: str | None = None) -> None:
        def change(job: dict[str, Any], _jobs: list[dict[str, Any]]) -> None:
            job.update(status=status, error=error, finished_at=utc_now_iso())
        self._update(job_id, change)

    def _dispatch(self, job: dict[str, Any]) -> None:
        current = next((item for item in self.list() if item['id'] == job['id']), None)
        if current is None or current.get('cancel_requested'):
            if current is not None:
                self._finish(job['id'], 'cancelled')
            return
        try:
            self._verify_snapshot(job)
            record = self.manager.start_run(
                job['config_path'], graph_path=job['graph_path'], workflow_name=job.get('name', ''),
                sink_node_id=job.get('sink_node_id'), workflow_id=job.get('workflow_id'),
            )
        except Exception as exc:
            self._finish(job['id'], 'failed', str(exc))
            return
        def started(item: dict[str, Any], _jobs: list[dict[str, Any]]) -> None:
            item.update(status='running', run_id=record.run_id)
        self._update(job['id'], started)

    def _monitor(self, job: dict[str, Any]) -> None:
        if not job.get('run_id'):
            graph_path = job.get('graph_path')
            # start_run publishes the graph path before its execution thread starts.
            matching = (
                [run for run in self.manager.list_runs() if run.get('graph_path') == graph_path]
                if graph_path else []
            )
            if not matching:
                self._finish(job['id'], 'interrupted', 'Server stopped while dispatching this job.')
                return
            run_id = matching[0]['run_id']
            def recovered(item: dict[str, Any], _jobs: list[dict[str, Any]]) -> None:
                item.update(status='running', run_id=run_id)
            job = self._update(job['id'], recovered)
        stop_sent = False
        stop_unavailable = False
        while True:
            current = next(item for item in self.list() if item['id'] == job['id'])
            run = self.manager.get_run(current['run_id'])
            if run is None:
                self._finish(job['id'], 'interrupted', 'The associated run is unavailable.')
                return
            if run.get('status') in _TERMINAL:
                self._finish(job['id'], run['status'], run.get('error'))
                return
            if current['cancel_requested'] and not stop_sent:
                stop_sent = bool(self.manager.stop_run(current['run_id']))
                if not stop_sent and not stop_unavailable:
                    def cannot_stop(item: dict[str, Any], _jobs: list[dict[str, Any]]) -> None:
                        item['cancel_error'] = 'Cannot stop this run from this server; waiting for its owner to finish.'
                    self._update(job['id'], cannot_stop)
                    stop_unavailable = True
                elif stop_sent and stop_unavailable:
                    def stopping(item: dict[str, Any], _jobs: list[dict[str, Any]]) -> None:
                        item['cancel_error'] = None
                    self._update(job['id'], stopping)
            threading.Event().wait(1.0)
