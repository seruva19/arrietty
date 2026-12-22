from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from arrietty.training.events import utc_now_iso
from arrietty.training.gpu_lease import (
    LeaseCancelled, LeaseVerificationError, OwnedFileLock, file_lock,
    gpu_lock_path, inspect_run_guard,
)
from arrietty.training.run_store import _with_run_ref
from arrietty.training.runtime_state import ManagedRun


def _identity(project_root: Path, record: Any) -> dict[str, str]:
    def value(key: str) -> Any:
        return record.get(key) if isinstance(record, dict) else getattr(record, key)

    run_id, output, config = value('run_id'), value('output_dir'), value('config_path')
    if not run_id or not output or not config:
        raise ValueError('run identity is incomplete')
    return {
        'project_root': str(project_root.resolve()), 'run_id': str(run_id),
        'output_dir': str(Path(output).resolve()), 'config_path': str(Path(config).resolve()),
    }


def _guard_path(identity: dict[str, str]) -> Path:
    return Path(identity['output_dir']) / '.arrietty-run.lock'


def _resource(config: Any) -> tuple[str, str]:
    trainer = getattr(config, 'trainer', None)
    device = str(getattr(trainer, 'device', 'cuda') or 'cuda').strip().lower()
    return ('cpu' if device == 'cpu' or device.startswith('cpu:') else 'gpu', device)


def _lease_shell(resource: str | None) -> dict[str, Any]:
    if resource == 'gpu':
        return {'state': 'waiting', 'scope': 'cooperating-arrietty-single-gpu', 'lock_path': str(gpu_lock_path())}
    if resource == 'cpu':
        return {'state': 'not_required', 'scope': 'cpu'}
    return {'state': 'pending'}


class RunQueue:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()

    def register(self, managed: ManagedRun, config: Any | None) -> None:
        if managed.run_guard is not None:
            raise LeaseVerificationError('run already has a guard')
        identity = _identity(self.project_root, managed.record)
        guard = OwnedFileLock.acquire(_guard_path(identity), identity, 'run')
        try:
            resource, device = _resource(config) if config is not None else (None, None)
            managed.record.scheduling = {
                'state': 'waiting', 'resource': resource, 'requested_device': device,
                'queued_at': utc_now_iso(),
                'liveness': {'path': str(guard.path), 'id': guard.evidence['id']},
                'lease': _lease_shell(resource),
                'lineage': {'manager_pid': os.getpid(), 'worker_pid': None, 'execution_pid': None},
            }
            managed.run_guard = guard
        except BaseException:
            guard.close()
            raise

    def inherit(self, managed: ManagedRun, run_delegation: object, gpu_delegation: object) -> None:
        identity = _identity(self.project_root, managed.record)
        scheduling = managed.record.scheduling
        resource = scheduling.get('resource') if isinstance(scheduling, dict) else None
        if resource not in {'cpu', 'gpu'} or not isinstance(run_delegation, dict):
            raise LeaseVerificationError('worker has no verifiable parent run ownership')
        if resource == 'gpu' and not isinstance(gpu_delegation, dict):
            raise LeaseVerificationError('delegated GPU worker requires the parent GPU lock')
        if resource == 'cpu' and gpu_delegation is not None:
            raise LeaseVerificationError('CPU worker must not inherit a GPU lock')
        guard = OwnedFileLock.inherit(_guard_path(identity), run_delegation, identity, 'run')
        gpu = None
        try:
            liveness = scheduling.get('liveness', {})
            lineage = scheduling.get('lineage', {})
            if (
                liveness.get('path') != str(guard.path) or liveness.get('id') != guard.evidence['id']
                or lineage.get('manager_pid') != guard.evidence['owner_pid']
            ):
                raise LeaseVerificationError('run guard does not match the parent record')
            if resource == 'gpu':
                gpu = OwnedFileLock.inherit(gpu_lock_path(), gpu_delegation, identity, 'gpu')
                lease = scheduling.get('lease', {})
                if (
                    lease.get('state') != 'held' or lease.get('lease_id') != gpu.evidence['id']
                    or lease.get('owner_run_id') != managed.record.run_id
                    or lease.get('owner_pid') != guard.evidence['owner_pid']
                    or gpu.evidence['owner_pid'] != guard.evidence['owner_pid']
                ):
                    raise LeaseVerificationError('GPU lease does not match the parent run')
            managed.run_guard = guard
            managed.gpu_lease = gpu
            managed.inherited_ownership = True
            managed.queue_observable = True
        except BaseException:
            if gpu is not None:
                gpu.close()
            guard.close()
            raise

    def reserve(self, managed: ManagedRun, config: Any) -> bool:
        record = managed.record
        scheduling = record.scheduling
        resource, device = _resource(config)
        expected = scheduling.get('resource')
        if expected is None:
            scheduling['resource'] = resource
            scheduling['requested_device'] = device
            scheduling['lease'] = _lease_shell(resource)
        elif expected != resource:
            raise RuntimeError('Requested device changed after submission; submit a new run.')
        if managed.stop_event.is_set():
            raise LeaseCancelled('Run cancelled while waiting for its resource.')
        if managed.resources_reserved:
            return False
        if resource == 'gpu':
            if managed.inherited_ownership:
                if managed.gpu_lease is None:
                    raise LeaseVerificationError('delegated GPU ownership is missing')
            else:
                identity = _identity(self.project_root, record)
                managed.gpu_lease = OwnedFileLock.acquire(
                    gpu_lock_path(), identity, 'gpu', stop_event=managed.stop_event, wait=True,
                )
            evidence = managed.gpu_lease.evidence
            scheduling['lease'].update(
                state='held', lease_id=evidence['id'], owner_run_id=record.run_id,
                owner_pid=evidence['owner_pid'], acquired_at=evidence['acquired_at'],
            )
        elif managed.gpu_lease is not None:
            raise LeaseVerificationError('CPU run unexpectedly owns a GPU lock')
        if managed.stop_event.is_set():
            raise LeaseCancelled('Run cancelled before execution.')
        managed.resources_reserved = True
        scheduling['state'] = 'preparing'
        record.status = 'running'
        record.stage = 'preparing'
        return True


class CooperativeRunStore:
    """Refresh and serialize manager registry updates across cooperating processes."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.registry_path = self.project_root / 'output' / 'run-registry.json'
        self._lock_path = self.registry_path.parent / '.run-registry.lock'
        self._lock = threading.RLock()

    @staticmethod
    def _rank(record: dict[str, Any]) -> int:
        return {'queued': 0, 'running': 1}.get(record.get('status'), 2)

    def _read(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if self.registry_path.is_file():
            try:
                payload = json.loads(self.registry_path.read_text(encoding='utf-8'))
                for record in payload.get('runs', []):
                    if isinstance(record, dict) and record.get('run_id'):
                        records[str(record['run_id'])] = record
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        output = self.project_root / 'output'
        if output.is_dir():
            for path in output.rglob('run.json'):
                try:
                    record = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError, TypeError):
                    continue
                if not isinstance(record, dict) or not record.get('run_id'):
                    continue
                run_id = str(record['run_id'])
                previous = records.get(run_id)
                if previous is None or not previous.get('scheduling') or self._rank(record) > self._rank(previous):
                    records[run_id] = record
        return records

    def _write(self, records: dict[str, dict[str, Any]]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.registry_path.with_name(f'.run-registry-{uuid.uuid4().hex}.tmp')
        try:
            temporary.write_text(json.dumps({'version': 1, 'runs': list(records.values())}, indent=2), encoding='utf-8')
            temporary.replace(self.registry_path)
        finally:
            temporary.unlink(missing_ok=True)

    def _recover(self, records: dict[str, dict[str, Any]]) -> bool:
        changed = False
        for record in records.values():
            active = record.get('status') in {'queued', 'running'}
            scheduling = record.get('scheduling')
            lease = scheduling.get('lease', {}) if isinstance(scheduling, dict) else {}
            if not active and lease.get('state') != 'held':
                continue
            liveness = scheduling.get('liveness') if isinstance(scheduling, dict) else None
            if not isinstance(liveness, dict):
                if active:
                    record['status'] = record['stage'] = 'interrupted'
                    changed = True
                continue
            try:
                identity = _identity(self.project_root, record)
                path = _guard_path(identity)
                if liveness.get('path') != str(path) or not isinstance(liveness.get('id'), str):
                    live, reason = None, 'run guard identity is invalid'
                else:
                    live, reason = inspect_run_guard(path, identity, liveness['id'])
            except (OSError, ValueError, TypeError, KeyError) as exc:
                live, reason = None, f'run identity cannot be verified: {exc}'
            if live is False:
                if active:
                    scheduling['previous_state'] = scheduling.get('state')
                    scheduling['state'] = 'interrupted'
                    scheduling['recovery_reason'] = reason
                    record['status'] = record['stage'] = 'interrupted'
                    changed = True
                if scheduling.get('resource') == 'gpu' and lease.get('state') in {'held', 'waiting', 'pending'}:
                    lease['state'] = 'unknown_after_owner_exit'
                    changed = True
            elif live is None:
                scheduling['ownership_verification'] = 'unknown'
                scheduling['recovery_reason'] = reason
        return changed

    def upsert(self, record: dict[str, Any]) -> None:
        with self._lock, file_lock(self._lock_path):
            records = self._read()
            run_id = str(record['run_id'])
            previous = records.get(run_id)
            if previous is not None and self._rank(previous) > self._rank(record):
                return
            records[run_id] = _with_run_ref(copy.deepcopy(record))
            self._write(records)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, file_lock(self._lock_path):
            records = self._read()
            if self._recover(records):
                self._write(records)
            record = records.get(run_id)
            return _with_run_ref(copy.deepcopy(record)) if record is not None else None

    def list(self) -> list[dict[str, Any]]:
        with self._lock, file_lock(self._lock_path):
            records = self._read()
            if self._recover(records):
                self._write(records)
            result = [_with_run_ref(copy.deepcopy(record)) for record in records.values()]
        return sorted(result, key=lambda item: item.get('started_at') or '', reverse=True)
