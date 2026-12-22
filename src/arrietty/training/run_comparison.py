'''Bounded, CPU-only comparisons of managed runs using F10 evidence.

Preparing evidence uses the existing F10 cache. Publishing reads a verified
copy in memory when supported, otherwise using a guarded immutable read-only
connection. Publishing never writes to a selected run directory.
'''
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from arrietty.training import metrics_lineage_store as ml

MAX_RUNS = 8
PAGE_SIZE = 200
MAX_RECORDS = 2000
MAX_POINTS = 4000
MAX_CONFIG_FIELDS = 400
MAX_REPORT_BYTES = 16 * 1024 * 1024
MAX_DB_BYTES = 32 * 1024 * 1024
SOURCE_LIMITS = {
    'run.json': 2 * 1024 * 1024,
    'events.jsonl': 8 * 1024 * 1024,
    'artifacts.json': 8 * 1024 * 1024,
    'eval.outputs.json': 8 * 1024 * 1024,
    'config.resolved.yaml': 1024 * 1024,
    'config.launch.yaml': 1024 * 1024,
}
_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_DIGEST = re.compile(r'^[0-9a-f]{64}$')
_SECRET = re.compile(r'password|secret|token|credential|api[_-]?key|private[_-]?key|authorization', re.I)
_SAFE_VALUES = {
    'learning_rate', 'lr', 'batch_size', 'epochs', 'max_steps', 'seed', 'rank',
    'alpha', 'dropout', 'backend', 'model_variant', 'optimizer', 'scheduler',
    'precision', 'adapter_type', 'digest', 'digest_algorithm',
}
_FATAL_DIAGNOSTICS = {
    'malformed_json', 'invalid_object', 'malformed_event', 'invalid_event_shape',
    'unsupported_event_schema', 'unterminated_event_line', 'run_identity_mismatch',
    'invalid_run_reference', 'unsupported_reference_version', 'unsafe_reference_path',
    'unsafe_sample_path', 'invalid_sample_identity', 'invalid_artifact_index_version',
    'unsupported_artifact_index_version', 'invalid_artifact_index',
    'invalid_evaluation_version', 'unsupported_evaluation_version', 'invalid_evaluation_manifest',
}


class ComparisonError(Exception):
    def __init__(self, detail: str, status: int = 400, code: str = 'invalid_comparison') -> None:
        super().__init__(detail)
        self.status = status
        self.code = code


def _fail(detail: str, status: int, code: str) -> None:
    raise ComparisonError(detail, status, code)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value) or '..' in value:
        _fail('Invalid managed run ID.', 400, 'invalid_run_id')
    return value


def _resolve(project: Path, manager: Any, checked_output: Callable[[object], Path], run_id: str) -> Path:
    _identifier(run_id)
    try:
        state = manager.get_run(run_id)
    except KeyError:
        state = None
    if not isinstance(state, dict) or state.get('run_id') != run_id:
        _fail('Managed run not found.', 404, 'run_not_found')
    raw = state.get('output_dir')
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        _fail('Managed run output not found.', 404, 'run_not_found')
    try:
        permitted = Path(checked_output(raw))
        root = ml.checked_run_dir(raw)
    except FileNotFoundError:
        _fail('Managed run output not found.', 404, 'run_not_found')
    except (ValueError, OSError, RuntimeError):
        _fail('Managed run output is outside the permitted scope or unsafe.', 403, 'unsafe_run')
    reports = project / 'output' / 'run-comparisons'
    if (permitted != root or root == project or not root.is_relative_to(project)
            or reports.is_relative_to(root) or root.is_relative_to(reports)):
        _fail('Managed run output is outside the comparison scope.', 403, 'unsafe_run')
    return root


def _read_file(path: Path | str, limit: int, *, dir_fd: int | None = None) -> tuple[dict[str, Any], bytes | None]:
    try:
        before = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return {'state': 'missing'}, None
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        _fail('Evidence or report file is unsafe.', 403, 'unsafe_file')
    if before.st_size > limit:
        _fail('Evidence exceeds the comparison size limit.', 413, 'source_too_large')
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0),
            dir_fd=dir_fd,
        )
    except OSError:
        _fail('Evidence or report file cannot be safely opened.', 403, 'unsafe_file')
    try:
        opened = os.fstat(descriptor)
        identity = ml._identity(opened)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or identity != ml._identity(before) or opened.st_size > limit):
            _fail('Evidence changed while opening.', 409, 'evidence_changed')
        remaining = opened.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65536))
            if not chunk:
                _fail('Evidence changed while reading.', 409, 'evidence_changed')
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        try:
            named = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        except OSError:
            _fail('Evidence changed while reading.', 409, 'evidence_changed')
        if (not stat.S_ISREG(named.st_mode) or named.st_nlink != 1
                or ml._identity(after) != identity or ml._identity(named) != identity):
            _fail('Evidence changed while reading.', 409, 'evidence_changed')
        data = b''.join(chunks)
        return {'state': 'present', 'identity': identity, 'sha256': _sha(data)}, data
    finally:
        os.close(descriptor)


def _sources(root: Path) -> tuple[dict[str, Any], dict[str, bytes | None]]:
    sources: dict[str, Any] = {}
    blobs: dict[str, bytes | None] = {}
    for name, limit in SOURCE_LIMITS.items():
        sources[name], blobs[name] = _read_file(root / name, limit)
    return sources, blobs


def _json(raw: bytes) -> Any:
    try:
        return ml._loads(raw)
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
        _fail('Recorded evidence is corrupt.', 422, 'corrupt_evidence')


def _validate_run(root: Path, run_id: str, blobs: dict[str, bytes | None]) -> None:
    raw = blobs['run.json']
    if raw is None:
        _fail('Managed run record is missing.', 404, 'run_not_found')
    record = _json(raw)
    if not isinstance(record, dict) or record.get('run_id') != run_id or record.get('output_dir') != str(root):
        _fail('Managed run record has an invalid identity.', 422, 'corrupt_run')


def _check_summary(summary: Any, run_id: str, sources: dict[str, Any]) -> None:
    if (not isinstance(summary, dict) or summary.get('schema') != 'arrietty-metrics-lineage/1'
            or not isinstance(summary.get('run_ref'), dict)
            or summary['run_ref'].get('run_id') != run_id
            or type(summary.get('revision')) is not int or summary['revision'] < 1
            or summary.get('sources') != sources):
        _fail('The metrics-lineage snapshot is stale or invalid.', 409, 'stale_evidence')
    diagnostics = summary.get('diagnostics')
    if not isinstance(diagnostics, list) or summary.get('diagnostics_omitted', 0):
        _fail('The evidence has too many or invalid diagnostics to compare safely.', 422, 'corrupt_evidence')
    if any(not isinstance(item, dict) or item.get('code') in _FATAL_DIAGNOSTICS for item in diagnostics):
        _fail('The run contains corrupt or unsafe recorded evidence.', 422, 'corrupt_evidence')


def _probes(root: Path, blobs: dict[str, bytes | None]) -> dict[str, Any]:
    return ml._artifact_probes(root, blobs['artifacts.json'])


def _signature(root: Path, run_id: str, sources: dict[str, Any], probes: dict[str, Any]) -> str:
    return _sha(ml._dump({
        'materialization': ml._MATERIALIZATION_VERSION, 'run_id': run_id, 'root': str(root),
        'sources': sources, 'artifact_paths': probes,
    }).encode('utf-8'))


def prepare_evidence(project_root: Path, manager: Any, checked_output: Callable[[object], Path], run_id: str) -> dict[str, Any]:
    '''Refresh the existing F10 cache, after bounded source preflight; never start a job.'''
    project = Path(project_root).resolve()
    root = _resolve(project, manager, checked_output, run_id)
    sources, blobs = _sources(root)
    _validate_run(root, run_id, blobs)
    probes = _probes(root, blobs)
    page = ml.MetricsLineageStore(root, run_id).read_page(limit=1)
    _check_summary(page, run_id, sources)
    if page.get('artifact_observations', {}).get('sha256') != _sha(ml._dump(probes).encode('utf-8')):
        _fail('Sample evidence changed; retry.', 409, 'evidence_changed')
    after, after_blobs = _sources(root)
    if after != sources or _probes(root, after_blobs) != probes:
        _fail('Run evidence changed; retry.', 409, 'evidence_changed')
    return {'schema': 'arrietty-comparison-evidence/1', 'run_id': run_id, 'revision': page['revision']}


def _store_bytes(root: Path) -> bytes:
    directory = root / '.metrics-lineage'
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        _fail('Prepare metrics-lineage evidence before comparing.', 409, 'evidence_not_prepared')
    if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
            or stat.S_IMODE(info.st_mode) & 0o022
            or (hasattr(os, 'geteuid') and info.st_uid != os.geteuid())):
        _fail('Metrics-lineage directory is unsafe.', 403, 'unsafe_store')

    def no_sidecars() -> None:
        for suffix in ('-journal', '-wal', '-shm'):
            try:
                os.lstat(directory / ('index.sqlite3' + suffix))
            except FileNotFoundError:
                continue
            _fail('Metrics-lineage store is busy or has unsupported sidecars; retry.', 409, 'store_busy')

    no_sidecars()
    _, data = _read_file(directory / 'index.sqlite3', MAX_DB_BYTES)
    no_sidecars()
    if data is None:
        _fail('Prepare metrics-lineage evidence before comparing.', 409, 'evidence_not_prepared')
    return data


def _store_state(root: Path) -> tuple[tuple[tuple[int, ...], ...], bytes]:
    '''Read bounded store bytes bracketed by path and identity checks.'''
    directory = root / '.metrics-lineage'
    index = directory / 'index.sqlite3'

    def mark() -> tuple[tuple[int, ...], ...]:
        try:
            if (not root.is_absolute() or root.resolve(strict=True) != root
                    or ml.checked_run_dir(root) != root):
                _fail('Managed run output is unsafe.', 403, 'unsafe_run')
            run_info = os.lstat(root)
            if not stat.S_ISDIR(run_info.st_mode):
                _fail('Managed run output is unsafe.', 403, 'unsafe_run')
            store_info = os.lstat(directory)
            if (not stat.S_ISDIR(store_info.st_mode) or stat.S_ISLNK(store_info.st_mode)
                    or stat.S_IMODE(store_info.st_mode) & 0o022
                    or (hasattr(os, 'geteuid') and store_info.st_uid != os.geteuid())):
                _fail('Metrics-lineage directory is unsafe.', 403, 'unsafe_store')
            file_info = os.lstat(index)
            if not stat.S_ISREG(file_info.st_mode) or file_info.st_nlink != 1:
                _fail('Metrics-lineage index is unsafe.', 403, 'unsafe_file')
        except FileNotFoundError:
            _fail('Prepare metrics-lineage evidence before comparing.', 409, 'evidence_not_prepared')
        except (OSError, ValueError, RuntimeError):
            _fail('Metrics-lineage path is unsafe.', 403, 'unsafe_store')
        return tuple(
            (item.st_dev, item.st_ino, item.st_mode, item.st_nlink, item.st_size,
             item.st_mtime_ns, item.st_ctime_ns)
            for item in (run_info, store_info, file_info)
        )

    before = mark()
    data = _store_bytes(root)
    after = mark()
    if before != after:
        _fail('Metrics-lineage store changed; retry.', 409, 'evidence_changed')
    return after, data


def _require_same_store(root: Path, expected_mark: tuple[tuple[int, ...], ...],
                        expected_data: bytes, expected_sha256: str) -> None:
    try:
        mark, data = _store_state(root)
    except (ComparisonError, OSError, RuntimeError, ValueError):
        _fail('Metrics-lineage store changed; retry.', 409, 'evidence_changed')
    if mark != expected_mark or _sha(data) != expected_sha256 or data != expected_data:
        _fail('Metrics-lineage store changed; retry.', 409, 'evidence_changed')


def _snapshot(root: Path, run_id: str, expected: int) -> dict[str, Any]:
    sources, blobs = _sources(root)
    _validate_run(root, run_id, blobs)
    probes = _probes(root, blobs)
    signature = _signature(root, run_id, sources, probes)
    store_mark, database = _store_state(root)
    database_sha256 = _sha(database)
    connection: sqlite3.Connection | None = sqlite3.connect(':memory:')
    readonly_mark = None
    try:
        deserialize = getattr(connection, 'deserialize', None)
        if callable(deserialize):
            deserialize(database)
        else:
            connection.close()
            connection = None
            if sqlite3.sqlite_version_info < (3, 31, 0):
                _fail('SQLite lacks required immutable and trusted-schema protections.', 503, 'unsupported_sqlite')
            _require_same_store(root, store_mark, database, database_sha256)
            index = root / '.metrics-lineage' / 'index.sqlite3'
            connection = sqlite3.connect(index.as_uri() + '?mode=ro&immutable=1', uri=True)
            readonly_mark = store_mark
            _require_same_store(root, store_mark, database, database_sha256)
        connection.execute('PRAGMA temp_store = MEMORY')
        connection.execute('PRAGMA query_only = ON')
        connection.execute('PRAGMA trusted_schema = OFF')
        if (connection.execute('PRAGMA query_only').fetchone() != (1,)
                or connection.execute('PRAGMA trusted_schema').fetchone() != (0,)
                or connection.execute('PRAGMA temp_store').fetchone() != (2,)):
            _fail('SQLite lacks required read-only protections.', 503, 'unsupported_sqlite')
        if connection.execute('PRAGMA user_version').fetchone() != (ml.STORE_VERSION,):
            _fail('Unsupported metrics-lineage schema.', 503, 'unsupported_store_schema')
        if connection.execute('PRAGMA quick_check(1)').fetchone() != ('ok',):
            _fail('Metrics-lineage store is corrupt.', 503, 'corrupt_store')
        row = connection.execute('SELECT revision, signature, summary_json FROM snapshot WHERE id = 1').fetchone()
        if row is None or type(row[0]) is not int or not isinstance(row[2], str):
            _fail('Prepare metrics-lineage evidence before comparing.', 409, 'evidence_not_prepared')
        revision, recorded_signature, text = row
        summary = _json(text.encode('utf-8'))
        _check_summary(summary, run_id, sources)
        if revision != expected or summary['revision'] != revision or recorded_signature != signature:
            _fail('Metrics-lineage revision or source evidence changed; retry.', 409, 'stale_evidence')
        if summary.get('artifact_observations', {}).get('sha256') != _sha(ml._dump(probes).encode('utf-8')):
            _fail('Sample evidence changed; retry.', 409, 'stale_evidence')
        arrays: dict[str, list[dict[str, Any]]] = {}
        pagination: dict[str, Any] = {}
        counts = summary.get('counts')
        if not isinstance(counts, dict):
            _fail('Metrics-lineage counts are invalid.', 503, 'corrupt_store')
        for category in ('metrics', 'samples', 'links'):
            total = counts.get(category)
            if type(total) is not int or total < 0:
                _fail('Metrics-lineage counts are invalid.', 503, 'corrupt_store')
            actual, first, last = connection.execute(
                'SELECT COUNT(*), MIN(position), MAX(position) FROM items WHERE category = ?', (category,)
            ).fetchone()
            if actual != total or (actual and (first != 0 or last != actual - 1)):
                _fail('Metrics-lineage positions are invalid.', 503, 'corrupt_store')
            items: list[dict[str, Any]] = []
            cursor = 0
            end = min(total, MAX_RECORDS)
            while cursor < end:
                rows = connection.execute(
                    'SELECT position, data_json FROM items WHERE category = ? AND position >= ? '
                    'ORDER BY position LIMIT ?', (category, cursor, min(PAGE_SIZE, end - cursor))
                ).fetchall()
                if not rows:
                    _fail('Metrics-lineage page is incomplete.', 503, 'corrupt_store')
                for position, encoded in rows:
                    if position != cursor or not isinstance(encoded, str):
                        _fail('Metrics-lineage page is invalid.', 503, 'corrupt_store')
                    item = _json(encoded.encode('utf-8'))
                    if not isinstance(item, dict):
                        _fail('Metrics-lineage item is invalid.', 503, 'corrupt_store')
                    items.append(item)
                    cursor += 1
            arrays[category] = items
            pagination[category] = {
                'returned': cursor, 'total': total, 'next_cursor': cursor if cursor < total else None,
                'truncated': cursor < total, 'revision': revision,
            }
        if readonly_mark is not None:
            _require_same_store(root, readonly_mark, database, database_sha256)
    except sqlite3.Error:
        _fail('Metrics-lineage store is unavailable or corrupt.', 503, 'corrupt_store')
    finally:
        if connection is not None:
            connection.close()
    return {
        'root': root, 'run_id': run_id, 'sources': sources, 'blobs': blobs, 'probes': probes,
        'signature': signature, 'database_sha256': database_sha256, 'summary': summary,
        'revision': revision, 'arrays': arrays, 'pagination': pagination,
        'readonly_store_mark': readonly_mark,
    }


def _verify_snapshot(snapshot: dict[str, Any]) -> None:
    sources, blobs = _sources(snapshot['root'])
    try:
        mark, database = _store_state(snapshot['root'])
    except (ComparisonError, OSError, RuntimeError, ValueError):
        _fail('Run evidence changed during comparison; retry.', 409, 'evidence_changed')
    if (sources != snapshot['sources'] or _probes(snapshot['root'], blobs) != snapshot['probes']
            or _sha(database) != snapshot['database_sha256']
            or (snapshot['readonly_store_mark'] is not None and mark != snapshot['readonly_store_mark'])):
        _fail('Run evidence changed during comparison; retry.', 409, 'evidence_changed')


class _ConfigLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise ValueError('YAML aliases are not supported in comparison snapshots.')
        return super().compose_node(parent, index)

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError('Configuration keys must be unique strings.')
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _configuration(snapshot: dict[str, Any]) -> None:
    name = next((n for n in ('config.resolved.yaml', 'config.launch.yaml') if snapshot['blobs'][n] is not None), None)
    flat: dict[tuple[str, ...], Any] = {}
    omitted = 0
    suppressed = 0
    if name is not None:
        try:
            value = yaml.load(snapshot['blobs'][name], Loader=_ConfigLoader)
            if not isinstance(value, dict):
                raise ValueError('Configuration must be a mapping.')
            count = [0]

            def validate(item: Any, depth: int) -> None:
                count[0] += 1
                if count[0] > 10000 or depth > 12:
                    raise ValueError('Configuration is too complex.')
                if isinstance(item, str):
                    item.encode('utf-8')
                elif item is None or type(item) in (bool, int):
                    pass
                elif type(item) is float:
                    if not math.isfinite(item):
                        raise ValueError('Non-finite configuration value.')
                elif isinstance(item, list):
                    for child in item:
                        validate(child, depth + 1)
                elif isinstance(item, dict):
                    for key, child in item.items():
                        if not isinstance(key, str):
                            raise ValueError('Invalid configuration key.')
                        key.encode('utf-8')
                        validate(child, depth + 1)
                else:
                    raise ValueError('Unsupported configuration value.')

            validate(value, 0)

            def flatten(item: Any, path: tuple[str, ...]) -> None:
                nonlocal omitted, suppressed
                if path and any(_SECRET.search(part) for part in path):
                    suppressed += 1
                elif isinstance(item, dict):
                    for key in sorted(item):
                        flatten(item[key], (*path, key))
                elif len(flat) < MAX_CONFIG_FIELDS:
                    flat[path] = item
                else:
                    omitted += 1

            flatten(value, ())
        except (yaml.YAMLError, ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
            _fail('Recorded configuration is corrupt or unsupported.', 422, 'corrupt_config')
    snapshot['flat'] = flat
    snapshot['config'] = {
        'state': 'recorded' if name else 'unknown', 'source': name,
        'sha256': snapshot['sources'][name].get('sha256') if name else None,
        'applies_to_events': 'unknown', 'omitted_fields': omitted, 'suppressed_sensitive_fields': suppressed,
    }


def _display_value(path: tuple[str, ...], value: Any) -> dict[str, Any]:
    safe = bool(path) and path[-1].lower() in _SAFE_VALUES
    if isinstance(value, str):
        safe = safe and re.fullmatch(r'[A-Za-z0-9_.+-]{1,128}', value) is not None
    else:
        safe = safe and (value is None or type(value) in (bool, int, float))
    if safe:
        return {'state': 'recorded', 'value': value}
    return {'state': 'recorded_redacted', 'value': None, 'sha256': _sha(ml._dump(value).encode('utf-8'))}


def _config_reports(snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for snapshot in snapshots:
        _configuration(snapshot)
        groups: dict[str, list[dict[str, Any]]] = {'dataset': [], 'adapter': [], 'base': []}
        for path, value in snapshot['flat'].items():
            lowered = [part.lower() for part in path]
            joined = '.'.join(lowered)
            category = None
            if 'dataset' in joined or 'manifest' in joined or joined.startswith('data.'):
                category = 'dataset'
            elif 'adapter' in joined or 'lora' in joined:
                category = 'adapter'
            elif any(part in {'model', 'model_variant', 'model_revision', 'base_model', 'backend'} for part in lowered):
                category = 'base'
            if category:
                groups[category].append({'path': list(path), 'value': _display_value(path, value)})
        snapshot['lineage'] = {
            name: {'state': ('incomplete' if snapshot['config']['omitted_fields'] else 'recorded') if fields else 'unknown',
                   'fields': fields}
            for name, fields in groups.items()
        }
    keys = sorted({path for snapshot in snapshots for path in snapshot['flat']})
    differences: list[dict[str, Any]] = []
    for path in keys:
        cells: dict[str, Any] = {}
        raw_values: list[str] = []
        missing = False
        unknown = False
        for snapshot in snapshots:
            run_id = snapshot['run_id']
            if path in snapshot['flat']:
                value = snapshot['flat'][path]
                raw_values.append(ml._dump(value))
                cells[run_id] = _display_value(path, value)
            else:
                state = 'unknown' if snapshot['config']['state'] == 'unknown' or snapshot['config']['omitted_fields'] else 'missing'
                cells[run_id] = {'state': state, 'value': None}
                missing = True
                unknown = unknown or state == 'unknown'
        if not missing and len(set(raw_values)) <= 1:
            continue
        differences.append({'path': list(path), 'state': 'unknown' if unknown else 'different', 'runs': cells})
    return differences


def _complete(snapshot: dict[str, Any], categories: tuple[str, ...], source_names: tuple[str, ...]) -> bool:
    if any(snapshot['pagination'][name]['truncated'] for name in categories):
        return False
    if any(snapshot['sources'][name]['state'] != 'present' for name in source_names):
        return False
    return not any(item.get('source') in source_names for item in snapshot['summary']['diagnostics'])


def _metrics(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
    unplaced: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    for snapshot in snapshots:
        run_id = snapshot['run_id']
        rows = snapshot['arrays']['metrics']
        total = sum(len(row.get('metrics', {})) for row in rows if isinstance(row.get('metrics'), dict))
        used = 0
        for row in rows:
            metrics = row.get('metrics')
            if not isinstance(metrics, dict):
                _fail('Invalid metric record in the lineage store.', 503, 'corrupt_store')
            for name, value in sorted(metrics.items()):
                if used >= MAX_POINTS:
                    continue
                used += 1
                if not isinstance(name, str) or type(value) not in (int, float) or not math.isfinite(value):
                    _fail('Invalid metric value in the lineage store.', 503, 'corrupt_store')
                point = {'value': value, 'event': row.get('event'), 'stage': row.get('stage'),
                         'parameter_version': row.get('parameter_version'),
                         'parameter_snapshot_sha256': row.get('parameter_snapshot_sha256')}
                step = row.get('step')
                fields = row.get('field_coverage', {}).get('fields', {})
                if type(step) is not int or step < 0 or fields.get('step') != 'recorded':
                    unplaced.append({'run_id': run_id, 'metric': name, 'step_state': fields.get('step', 'unknown'), **point})
                else:
                    grouped.setdefault((name, step), {}).setdefault(run_id, []).append(point)
        omitted = max(0, total - used)
        coverage[run_id] = {'complete': _complete(snapshot, ('metrics',), ('events.jsonl',)) and not omitted,
                            'points_returned': used, 'points_omitted': omitted}
    rows_out: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for (name, step), by_run in sorted(grouped.items()):
        cells: dict[str, Any] = {}
        for snapshot in snapshots:
            run_id = snapshot['run_id']
            points = by_run.get(run_id, [])
            if not points:
                cells[run_id] = {'state': 'missing' if coverage[run_id]['complete'] else 'unknown', 'value': None, 'points': []}
            elif len(points) == 1:
                cells[run_id] = {'state': 'recorded', 'value': points[0]['value'], 'points': points}
            else:
                state = 'duplicate' if len({ml._dump(point['value']) for point in points}) == 1 else 'conflicting'
                cells[run_id] = {'state': state, 'value': None, 'points': points}
                diagnostics.append({'run_id': run_id, 'metric': name, 'step': step, 'state': state,
                                    'events': [point['event'] for point in points]})
        rows_out.append({'metric': name, 'axis': 'recorded_step', 'step': step, 'runs': cells})
    return {'axis': 'recorded_step', 'unit': 'unknown', 'objective': 'unknown', 'rows': rows_out,
            'unplaced': unplaced, 'diagnostics': diagnostics, 'coverage': coverage,
            'note': 'Exact recorded steps only. No interpolation, averaging or ranking is performed.'}


def _sample_event(snapshot: dict[str, Any], link: dict[str, Any]) -> tuple[tuple[str, int, int] | None, str]:
    ref = link.get('event')
    raw = snapshot['blobs']['events.jsonl']
    if not isinstance(ref, dict) or raw is None or ref.get('source') != 'events.jsonl':
        _fail('Sample event provenance is invalid.', 503, 'corrupt_store')
    line = ref.get('line')
    pieces = raw.split(b'\n')
    if type(line) is not int or line < 1 or line > len(pieces):
        _fail('Sample event provenance is invalid.', 503, 'corrupt_store')
    piece = pieces[line - 1]
    wire = piece + (b'\n' if line < len(pieces) else b'')
    if ref.get('sha256') != snapshot['sources']['events.jsonl'].get('sha256') or ref.get('line_sha256') != _sha(wire):
        _fail('Sample event provenance does not match the recorded source.', 409, 'stale_evidence')
    event = _json(piece)
    if not isinstance(event, dict) or event.get('index') != ref.get('index') or not isinstance(event.get('payload'), dict):
        _fail('Sample event provenance is invalid.', 503, 'corrupt_store')
    payload = event['payload']
    texts = [payload[key] for key in ('prompt', 'text', 'style_prompt') if key in payload and payload[key] is not None]
    if (not texts or any(not isinstance(text, str) or not text.strip() or len(text) > 2048 for text in texts)
            or len(set(texts)) != 1):
        return None, 'missing, invalid or conflicting prompt/text'
    seed = payload.get('seed')
    step = link.get('step')
    fields = link.get('field_coverage', {}).get('fields', {})
    if type(seed) is not int:
        return None, 'missing or invalid seed'
    if type(step) is not int or step < 0 or fields.get('step') != 'recorded':
        return None, 'missing or invalid recorded step'
    return (texts[0], seed, step), ''


def _samples(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, int, int], dict[str, list[dict[str, Any]]]] = {}
    unpaired: list[dict[str, Any]] = []
    coverage: dict[str, bool] = {}
    for snapshot in snapshots:
        run_id = snapshot['run_id']
        coverage[run_id] = _complete(snapshot, ('samples', 'links'), ('events.jsonl', 'artifacts.json'))
        links_by_id: dict[str, list[dict[str, Any]]] = {}
        for link in snapshot['arrays']['links']:
            key = link.get('sample_key')
            if key is None:
                if link.get('kind') == 'sample_event':
                    unpaired.append({'run_id': run_id, 'sample_key': None, 'reason': 'unresolved sample event',
                                     'sources': [link.get('event')]})
                continue
            if not isinstance(key, dict) or key.get('run_id') != run_id or not isinstance(key.get('artifact_id'), str):
                _fail('Invalid sample link in the lineage store.', 503, 'corrupt_store')
            links_by_id.setdefault(key['artifact_id'], []).append(link)
        for sample in snapshot['arrays']['samples']:
            key = sample.get('sample_key')
            if not isinstance(key, dict) or key.get('run_id') != run_id or not isinstance(key.get('artifact_id'), str):
                _fail('Invalid sample identity in the lineage store.', 503, 'corrupt_store')
            links = links_by_id.get(key['artifact_id'], [])
            event_links = [link for link in links if link.get('kind') == 'sample_event']
            sources = [sample.get('source')] + [link.get('event') or link.get('source') for link in links]
            item = {'sample_key': key, 'availability': sample.get('availability', 'unknown'), 'sources': sources}
            candidates: list[tuple[str, int, int]] = []
            reasons: list[str] = []
            for link in event_links:
                candidate, reason = _sample_event(snapshot, link)
                if candidate is None:
                    reasons.append(reason)
                else:
                    candidates.append(candidate)
            if not event_links:
                reasons.append('no authoritative sample event with prompt, seed and step')
            if reasons or len(set(candidates)) != 1:
                if len(set(candidates)) > 1:
                    reasons.append('conflicting sample event identities')
                unpaired.append({'run_id': run_id, 'sample_key': key, 'reason': '; '.join(reasons), 'sources': sources})
                continue
            grouped.setdefault(candidates[0], {}).setdefault(run_id, []).append(item)
    rows: list[dict[str, Any]] = []
    for (prompt, seed, step), by_run in sorted(grouped.items()):
        cells: dict[str, Any] = {}
        for snapshot in snapshots:
            run_id = snapshot['run_id']
            items = by_run.get(run_id, [])
            state = ('ambiguous' if len(items) > 1 else 'recorded' if items else
                     'missing' if coverage[run_id] else 'unknown')
            cells[run_id] = {'state': state, 'items': items}
        if any(len(items) > 1 for items in by_run.values()):
            state = 'ambiguous'
        elif not all(coverage.values()):
            state = 'unknown'
        else:
            state = 'matched' if sum(bool(items) for items in by_run.values()) >= 2 else 'unpaired'
        rows.append({'key': {'prompt': prompt, 'seed': seed, 'step': step}, 'state': state, 'runs': cells})
    return {'key_fields': ['prompt_or_text', 'seed', 'step'], 'rows': rows, 'unpaired': unpaired,
            'coverage': coverage,
            'note': 'Only prompt/text, seed and step recorded together on an F10-linked sample event are paired; filenames are not identity.'}


def _report_dir(project: Path, *, create: bool) -> Path:
    ml.checked_run_dir(project / 'output')
    directory = project / 'output' / 'run-comparisons'
    if create:
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        _fail('Comparison report not found.', 404, 'report_not_found')
    if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
            or stat.S_IMODE(info.st_mode) & 0o077
            or (hasattr(os, 'geteuid') and info.st_uid != os.geteuid())):
        _fail('Comparison report directory is unsafe.', 403, 'unsafe_report_directory')
    ml.checked_run_dir(directory)
    return directory


def _publish(project: Path, report: dict[str, Any]) -> tuple[str, bytes]:
    data = json.dumps(report, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')
    if len(data) > MAX_REPORT_BYTES:
        _fail('Comparison report exceeds the output limit.', 413, 'report_too_large')
    digest = _sha(data)
    directory = _report_dir(project, create=True)
    directory_fd = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        descriptor = os.open(digest + '.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0),
                             0o600, dir_fd=directory_fd)
        try:
            remaining = memoryview(data)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError('Short report write.')
                remaining = remaining[written:]
            os.fsync(descriptor)
            os.fchmod(descriptor, 0o400)
        finally:
            os.close(descriptor)
    finally:
        os.close(directory_fd)
    return digest, data


def download_report(project_root: Path, report_id: str) -> bytes:
    if not isinstance(report_id, str) or not _DIGEST.fullmatch(report_id):
        _fail('Comparison report not found.', 404, 'report_not_found')
    directory = _report_dir(Path(project_root).resolve(), create=False)
    directory_fd = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        _, data = _read_file(report_id + '.json', MAX_REPORT_BYTES, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)
    if data is None:
        _fail('Comparison report not found.', 404, 'report_not_found')
    if _sha(data) != report_id:
        _fail('Comparison report failed its content hash check.', 409, 'report_changed')
    return data


def create_comparison(project_root: Path, manager: Any, checked_output: Callable[[object], Path],
                      run_ids: Any, revisions: Any) -> dict[str, Any]:
    if not isinstance(run_ids, list) or not 2 <= len(run_ids) <= MAX_RUNS:
        _fail('Select between two and eight managed runs.', 400, 'invalid_selection')
    ids = [_identifier(value) for value in run_ids]
    if len(set(ids)) != len(ids):
        _fail('Select distinct managed runs.', 400, 'invalid_selection')
    if (not isinstance(revisions, dict) or set(revisions) != set(ids)
            or any(type(revisions[run_id]) is not int or revisions[run_id] < 1 for run_id in ids)):
        _fail('A positive prepared revision is required for each selected run.', 400, 'invalid_revisions')
    project = Path(project_root).resolve()
    roots = [_resolve(project, manager, checked_output, run_id) for run_id in ids]
    if len(set(roots)) != len(roots):
        _fail('Selected runs must have distinct managed outputs.', 400, 'invalid_selection')
    snapshots = [_snapshot(root, run_id, revisions[run_id]) for root, run_id in zip(roots, ids)]
    differences = _config_reports(snapshots)
    metrics = _metrics(snapshots)
    samples = _samples(snapshots)
    runs = [{
        'run_ref': snapshot['summary']['run_ref'], 'revision': snapshot['revision'],
        'evidence_signature': snapshot['signature'], 'store_sha256': snapshot['database_sha256'],
        'sources': snapshot['sources'], 'artifact_observations': snapshot['summary']['artifact_observations'],
        'coverage': snapshot['summary']['coverage'], 'diagnostics': snapshot['summary']['diagnostics'],
        'diagnostics_omitted': snapshot['summary']['diagnostics_omitted'],
        'pagination': snapshot['pagination'], 'configuration': snapshot['config'], 'lineage': snapshot['lineage'],
    } for snapshot in snapshots]
    report = {
        'schema': 'arrietty-cross-run-comparison/1', 'version': 1,
        'created_at': datetime.now(timezone.utc).isoformat(), 'nonce': uuid.uuid4().hex,
        'run_ids': ids, 'runs': runs, 'metrics': metrics, 'samples': samples,
        'config_differences': differences,
        'limits': {'runs': MAX_RUNS, 'records_per_category': MAX_RECORDS, 'page_size': PAGE_SIZE,
                   'metric_points_per_run': MAX_POINTS, 'config_fields_per_run': MAX_CONFIG_FIELDS},
        'notes': [
            'Configuration files are observations; their application to events is unknown.',
            'Dataset, adapter and base fields are recorded configuration evidence, not proof of consumed bytes.',
            'Redacted value hashes compare recorded values only; matching paths do not prove matching datasets.',
            'Units and objectives may differ; no average or ranking is implied.',
        ],
    }
    for snapshot in snapshots:
        _verify_snapshot(snapshot)
    digest, _ = _publish(project, report)
    return {'schema': 'arrietty-comparison-publication/1', 'report_id': digest, 'sha256': digest,
            'report_url': '/api/run-comparisons/' + digest + '/download', 'report': report}
