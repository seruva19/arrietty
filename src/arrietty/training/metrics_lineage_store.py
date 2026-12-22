'''Durable, rebuildable metrics and lineage observations for one known run.

The caller must obtain the run directory from a trusted run manager. Source files
are never rewritten. File configuration observations are observations by this
store, not claims about which parameters a trainer used for a particular event.
'''
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

from arrietty.artifact_contracts import ContractError, UnsupportedContractVersion, parse_reference


STORE_VERSION = 1
RESPONSE_VERSION = 1
_MATERIALIZATION_VERSION = 2
_CONTEXT_FIELDS = ('step', 'stage', 'parameter_version', 'parameter_snapshot_sha256')
_SOURCE_NAMES = (
    'run.json', 'events.jsonl', 'artifacts.json', 'eval.outputs.json',
    'config.resolved.yaml', 'config.launch.yaml',
)
_CONFIG_NAMES = ('config.resolved.yaml', 'config.launch.yaml')
CATEGORIES = ('metrics', 'steps', 'stages', 'parameter_versions', 'samples', 'links')
_MAX_CURSOR = (1 << 63) - 1
_STEP_MESSAGE = re.compile(r'Step ([0-9]+)/([0-9]+|\?)')


class UnsafeMetricsStore(ValueError):
    pass


class UnsupportedMetricsSchema(RuntimeError):
    pass


class EvidenceChanged(RuntimeError):
    pass


class StaleMetricsRevision(RuntimeError):
    def __init__(self, current_revision: int):
        super().__init__('The metrics-lineage revision changed.')
        self.current_revision = current_revision


def checked_run_dir(raw: str | Path) -> Path:
    '''Require an existing absolute directory with no symlink components.'''
    path = Path(raw)
    if not path.is_absolute() or '..' in path.parts:
        raise UnsafeMetricsStore('Run output must be an absolute confined directory.')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise UnsafeMetricsStore('Run output cannot be inspected.') from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise UnsafeMetricsStore('Run output must not traverse a symlink or non-directory.')
    return path


def _key(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip() and '\x00' not in value


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key.')
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise ValueError('Non-finite JSON number: ' + value)


def _float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Non-finite JSON number.')
    return result


def _loads(raw: bytes) -> Any:
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique,
                       parse_constant=_bad_constant, parse_float=_float)
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            item.encode('utf-8')
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return value


class _Diagnostics:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.total = 0
        self.sources: set[str] = set()

    def add(self, code: str, source: str, **fields: Any) -> None:
        self.total += 1
        self.sources.add(source)
        if len(self.items) < 200:
            self.items.append({'code': code, 'source': source, **fields})


def _identity(info: os.stat_result) -> dict[str, int]:
    return {
        'device': info.st_dev, 'inode': info.st_ino, 'size_bytes': info.st_size,
        'mtime_ns': info.st_mtime_ns, 'ctime_ns': info.st_ctime_ns,
    }


def _read_source(root: Path, name: str) -> tuple[dict[str, Any], bytes | None]:
    path = root / name
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        return {'state': 'missing'}, None
    except OSError:
        return {'state': 'unreadable'}, None
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        return {'state': 'unsafe'}, None
    try:
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
        descriptor = os.open(path, flags)
    except OSError:
        return {'state': 'unreadable'}, None
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or _identity(opened) != _identity(before):
            return {'state': 'unstable'}, None
        remaining = opened.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                return {'state': 'unstable'}, None
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        try:
            named = os.lstat(path)
        except OSError:
            return {'state': 'unstable'}, None
        if (not stat.S_ISREG(named.st_mode) or named.st_nlink != 1
                or _identity(after) != _identity(opened) or _identity(named) != _identity(opened)):
            return {'state': 'unstable'}, None
        data = b''.join(chunks)
        return {'state': 'present', 'identity': _identity(opened), 'sha256': _sha(data)}, data
    except OSError:
        return {'state': 'unreadable'}, None
    finally:
        os.close(descriptor)


def _source_current(root: Path, name: str, source: dict[str, Any]) -> bool:
    state = source['state']
    if state not in {'present', 'missing'}:
        # No bytes from an unsafe or unstable source are used in the snapshot.
        return True
    try:
        info = os.lstat(root / name)
    except FileNotFoundError:
        return state == 'missing'
    except OSError:
        return False
    return (state == 'present' and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and _identity(info) == source['identity'])


def _relative(text: Any) -> str | None:
    if not isinstance(text, str) or not text or '\\' in text or '\x00' in text:
        return None
    if text.startswith('/') or PureWindowsPath(text).drive:
        return None
    if any(part in {'', '.', '..'} for part in text.split('/')):
        return None
    return text


def _path_relative(root: Path, text: Any) -> str | None:
    if not isinstance(text, str) or not text or '\x00' in text:
        return None
    if os.sep != '\\' and ('\\' in text or PureWindowsPath(text).drive):
        return None
    path = Path(text)
    if '..' in path.parts:
        return None
    if path.is_absolute():
        try:
            path = path.relative_to(root)
        except ValueError:
            return None
    elif path.drive:
        return None
    return _relative(path.as_posix())


def _same_root(root: Path, text: Any) -> bool:
    if not isinstance(text, str) or not text or '\x00' in text:
        return False
    path = Path(text)
    return path.is_absolute() and '..' not in path.parts and path == root


def _probe_path(root: Path, relative: str, cache: dict[Path, Any]) -> dict[str, Any]:
    current = root
    chain: list[Any] = []
    parts = relative.split('/')
    for position, part in enumerate(parts):
        current = current / part
        if current not in cache:
            try:
                info = os.lstat(current)
                cache[current] = {'mode': info.st_mode, **_identity(info)}
            except FileNotFoundError:
                cache[current] = None
            except OSError:
                cache[current] = {'error': True}
        item = cache[current]
        chain.append(item)
        if item is None:
            return {'state': 'missing', 'chain': chain}
        if 'error' in item or stat.S_ISLNK(item['mode']):
            return {'state': 'unsafe', 'chain': chain}
        if position < len(parts) - 1 and not stat.S_ISDIR(item['mode']):
            return {'state': 'unsafe', 'chain': chain}
        if position == len(parts) - 1 and not stat.S_ISREG(item['mode']):
            return {'state': 'unsafe', 'chain': chain}
    return {'state': 'present', 'chain': chain}


def _artifact_probes(root: Path, raw: bytes | None) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        index = _loads(raw)
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
        return {}
    if not isinstance(index, dict) or type(index.get('version')) is not int or not 0 <= index['version'] <= 4:
        return {}
    items = index.get('artifacts')
    if not isinstance(items, list):
        return {}
    paths = {relative for item in items if isinstance(item, dict) and item.get('kind') == 'sample'
             for relative in [_relative(item.get('relative_path'))] if relative is not None}
    cache: dict[Path, Any] = {}
    return {relative: _probe_path(root, relative, cache) for relative in sorted(paths)}


def _source_ref(name: str, source: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {'source': name, 'sha256': source.get('sha256'), **fields}


def _object(raw: bytes | None, name: str, diagnostics: _Diagnostics) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        value = _loads(raw)
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
        diagnostics.add('malformed_json', name)
        return None
    if not isinstance(value, dict):
        diagnostics.add('invalid_object', name)
        return None
    return value


def _run_ref_ok(raw: Any, run_id: str, root: Path, diagnostics: _Diagnostics,
                source: str, **location: Any) -> bool:
    try:
        ref = parse_reference(raw, kind='run')
        if ref.validate().status == 'invalid':
            raise ContractError('Invalid run reference.')
    except UnsupportedContractVersion:
        diagnostics.add('unsupported_reference_version', source, **location)
        return False
    except (ContractError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        diagnostics.add('invalid_run_reference', source, **location)
        return False
    if ref.run_id != run_id or (ref.path is not None and not _same_root(root, ref.path)):
        diagnostics.add('run_identity_mismatch', source, **location)
        return False
    return True


def _events(raw: bytes | None, source: dict[str, Any], run_id: str, root: Path,
            diagnostics: _Diagnostics) -> list[dict[str, Any]]:
    if raw is None:
        return []
    groups: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    pieces = raw.split(b'\n')
    for offset, piece in enumerate(pieces):
        if offset == len(pieces) - 1 and not piece:
            break
        line = offset + 1
        terminated = offset < len(pieces) - 1
        wire = piece + (b'\n' if terminated else b'')
        if not terminated:
            diagnostics.add('unterminated_event_line', 'events.jsonl', line=line)
        try:
            event = _loads(piece)
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
            diagnostics.add('malformed_event', 'events.jsonl', line=line)
            continue
        if not isinstance(event, dict):
            diagnostics.add('invalid_event_shape', 'events.jsonl', line=line)
            continue
        version = event.get('version', 0)
        if type(version) is not int or version < 0:
            diagnostics.add('invalid_event_version', 'events.jsonl', line=line)
            continue
        if version > 1 or ('schema' in event and event['schema'] != 'arrietty-run-event/1'):
            diagnostics.add('unsupported_event_schema', 'events.jsonl', line=line)
            continue
        index, kind, payload = event.get('index'), event.get('kind'), event.get('payload')
        if type(index) is not int or index < 0 or not _key(kind) or not isinstance(payload, dict):
            diagnostics.add('invalid_event_shape', 'events.jsonl', line=line)
            continue
        if any(event.get(key) is not None and not isinstance(event.get(key), str)
               for key in ('timestamp', 'message', 'level')):
            diagnostics.add('invalid_event_shape', 'events.jsonl', line=line)
            continue
        if 'run_id' in event and event['run_id'] != run_id:
            diagnostics.add('run_identity_mismatch', 'events.jsonl', line=line)
            continue
        if 'run_ref' in event and not _run_ref_ok(event['run_ref'], run_id, root, diagnostics,
                                                   'events.jsonl', line=line):
            continue
        ref = _source_ref('events.jsonl', source, run_id=run_id, index=index,
                          line=line, line_sha256=_sha(wire))
        entry = {'object': event, 'payload': payload, 'index': index, 'kind': kind,
                 'message': event.get('message'), 'timestamp': event.get('timestamp'), 'ref': ref}
        groups.setdefault(index, []).append((_dump(event), entry))
    selected: list[dict[str, Any]] = []
    for index, entries in groups.items():
        if len(entries) > 1:
            if len({value for value, _ in entries}) != 1:
                diagnostics.add('conflicting_event_index', 'events.jsonl', index=index)
                continue
            diagnostics.add('duplicate_event_index', 'events.jsonl', index=index)
        selected.append(entries[0][1])
    selected.sort(key=lambda entry: entry['ref']['line'])
    expected = 0
    for entry in selected:
        if entry['index'] != expected:
            diagnostics.add('noncontiguous_event_index', 'events.jsonl', line=entry['ref']['line'],
                            expected=expected, actual=entry['index'])
        expected = entry['index'] + 1
    return selected


def _field_coverage(fields: dict[str, str], required: tuple[str, ...]) -> dict[str, Any]:
    # Missing optional fields are visible, but only required missing fields make a record incomplete.
    missing = [name for name, state in fields.items() if state == 'missing']
    invalid = [name for name, state in fields.items() if state == 'invalid']
    conflicting = [name for name, state in fields.items() if state == 'conflicting']
    required_missing = [name for name in required if fields[name] == 'missing']
    return {
        'fields': fields, 'required': list(required), 'missing': missing,
        'required_missing': required_missing, 'invalid': invalid, 'conflicting': conflicting,
        'state': 'incomplete' if required_missing or invalid or conflicting else 'recorded',
    }


def _event_fields(entry: dict[str, Any], diagnostics: _Diagnostics) -> None:
    event, payload, line = entry['object'], entry['payload'], entry['ref']['line']
    values: list[int] = []
    bad = False
    for key in ('step', 'current_step', 'global_step'):
        if key in payload and payload[key] is not None:
            value = payload[key]
            if type(value) is not int or value < 0:
                diagnostics.add('invalid_step', 'events.jsonl', line=line, field=key)
                bad = True
            else:
                values.append(value)
    if entry['kind'] == 'metric' and isinstance(entry['message'], str):
        match = _STEP_MESSAGE.fullmatch(entry['message'])
        if match:
            try:
                values.append(int(match.group(1)))
            except ValueError:
                diagnostics.add('invalid_step', 'events.jsonl', line=line, field='message')
                bad = True
    conflict = len(set(values)) > 1
    if conflict:
        diagnostics.add('conflicting_step', 'events.jsonl', line=line)
        bad = True
    entry['step'] = values[0] if values and not bad else None
    entry['_field_states'] = {
        'step': 'conflicting' if conflict else ('invalid' if bad else ('recorded' if values else 'missing')),
    }

    stage_values: list[str] = []
    bad = False
    candidates = [('stage', event.get('stage')), ('payload.stage', payload.get('stage'))]
    if entry['kind'] == 'stage':
        candidates.append(('payload.name', payload.get('name')))
    for field, value in candidates:
        if value is None:
            continue
        if not _key(value):
            diagnostics.add('invalid_stage', 'events.jsonl', line=line, field=field)
            bad = True
        else:
            stage_values.append(value)
    conflict = len(set(stage_values)) > 1
    if conflict:
        diagnostics.add('conflicting_stage', 'events.jsonl', line=line)
        bad = True
    entry['stage'] = stage_values[0] if stage_values and not bad else None
    entry['_field_states']['stage'] = (
        'conflicting' if conflict else 'invalid' if bad else 'recorded' if stage_values else 'missing'
    )

    versions: list[int | str] = []
    bad = False
    candidates = [('parameter_version', event.get('parameter_version')),
                  ('payload.parameter_version', payload.get('parameter_version'))]
    if entry['kind'] == 'parameter_version':
        candidates.append(('payload.version', payload.get('version')))
    for field, value in candidates:
        if value is None:
            continue
        if not ((type(value) is int and value >= 0) or _key(value)):
            diagnostics.add('invalid_parameter_version', 'events.jsonl', line=line, field=field)
            bad = True
        else:
            versions.append(value)
    conflict = len({_dump(value) for value in versions}) > 1
    if conflict:
        diagnostics.add('conflicting_parameter_version', 'events.jsonl', line=line)
        bad = True
    entry['parameter_version'] = versions[0] if versions and not bad else None
    entry['_field_states']['parameter_version'] = (
        'conflicting' if conflict else 'invalid' if bad else 'recorded' if versions else 'missing'
    )


def _snapshot_status(group: dict[str, Any] | None) -> str:
    if group is None:
        return 'missing'
    return {'captured': 'recorded', 'snapshot_invalid': 'invalid',
            'ambiguous': 'conflicting'}.get(group['state'], 'missing')


def _parameter_groups(events: list[dict[str, Any]], diagnostics: _Diagnostics
                      ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, dict[str, Any]] = {}
    unbound: list[dict[str, Any]] = []
    required = ('parameter_version', 'parameter_snapshot_sha256')
    for entry in events:
        snapshot = None
        declaration = None
        own_state = 'missing'
        if entry['kind'] in {'parameter_version', 'parameters'}:
            value = entry['payload'].get('config')
            encoded = None
            format_name = None
            if isinstance(value, dict):
                encoded, format_name = _dump(value).encode('utf-8'), 'canonical-json'
            elif isinstance(value, str) and value.strip():
                encoded, format_name = value.encode('utf-8'), 'text'
            elif value is not None:
                diagnostics.add('invalid_parameter_snapshot', 'events.jsonl', line=entry['ref']['line'])
                own_state = 'invalid'
            if encoded is not None:
                own_state = 'recorded'
                snapshot = {'format': format_name, 'value': value, 'sha256': _sha(encoded),
                            'source': entry['ref']}
            entry['_own_snapshot_state'] = own_state
            declaration = {
                'event': entry['ref'], 'parameter_snapshot_sha256': snapshot['sha256'] if snapshot else None,
                'field_coverage': _field_coverage({
                    'parameter_version': entry['_field_states']['parameter_version'],
                    'parameter_snapshot_sha256': own_state,
                }, required),
            }
        version = entry['parameter_version']
        if version is None:
            version_state = entry['_field_states']['parameter_version']
            if entry['kind'] == 'parameter_version' and version_state == 'missing':
                diagnostics.add('parameter_version_missing', 'events.jsonl', line=entry['ref']['line'])
            if declaration is not None:
                unbound.append({
                    'type': 'declared', 'version': None, 'state': 'version_' + version_state,
                    'source': entry['ref'], 'snapshots': [snapshot] if snapshot else [],
                    'declarations': [declaration], 'field_coverage': declaration['field_coverage'],
                })
            continue
        group = groups.setdefault(_dump(version), {
            'type': 'declared', 'version': version, 'state': 'snapshot_missing',
            'source': entry['ref'], 'snapshots': [], 'declarations': [], '_invalid_snapshot': False,
        })
        if declaration is None:
            continue
        group['declarations'].append(declaration)
        if own_state == 'invalid':
            group['_invalid_snapshot'] = True
        if snapshot is not None and not any(item['sha256'] == snapshot['sha256'] for item in group['snapshots']):
            group['snapshots'].append(snapshot)
            if len(group['snapshots']) == 2:
                diagnostics.add('parameter_version_conflict', 'events.jsonl', line=entry['ref']['line'])
    for group in groups.values():
        invalid_snapshot = group.pop('_invalid_snapshot')
        if len(group['snapshots']) > 1:
            group['state'] = 'ambiguous'
        elif invalid_snapshot:
            group['state'] = 'snapshot_invalid'
        elif group['snapshots']:
            group['state'] = 'captured'
        declarations = group['declarations']
        if any(item['field_coverage']['conflicting'] for item in declarations):
            declaration_state = 'conflicting'
        elif any(item['field_coverage']['invalid'] for item in declarations):
            declaration_state = 'invalid'
        elif not declarations or any(item['field_coverage']['required_missing'] for item in declarations):
            declaration_state = 'missing'
        else:
            declaration_state = 'recorded'
        group['field_coverage'] = _field_coverage({
            'parameter_version': 'recorded', 'parameter_snapshot_sha256': _snapshot_status(group),
            'declarations': declaration_state,
        }, ('parameter_version', 'parameter_snapshot_sha256', 'declarations'))
    return groups, unbound


def _context(entry: dict[str, Any], groups: dict[str, dict[str, Any]]) -> tuple[dict[str, str], str | None]:
    fields = dict(entry['_field_states'])
    version = entry['parameter_version']
    group = groups.get(_dump(version)) if version is not None else None
    fields['parameter_snapshot_sha256'] = _snapshot_status(group)
    snapshot = (group['snapshots'][0]['sha256']
                if group is not None and fields['parameter_snapshot_sha256'] == 'recorded' else None)
    return fields, snapshot


def _finite(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _metric_rows(events: list[dict[str, Any]], groups: dict[str, dict[str, Any]],
                 diagnostics: _Diagnostics) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reserved = {'step', 'current_step', 'global_step', 'stage', 'parameter_version', 'version',
                'sample_ref', 'sample_refs', 'artifact_ref', 'artifact_id', 'path', 'run_ref',
                'config', 'parameters', 'metrics', 'name'}
    for entry in events:
        payload, kind, line = entry['payload'], entry['kind'], entry['ref']['line']
        if kind not in {'metric', 'epoch', 'checkpoint'} and 'metrics' not in payload:
            continue
        metrics: dict[str, Any] = {}
        blocked: set[str] = set()
        invalid = False
        conflicting = False

        def put(key: str, value: Any) -> None:
            nonlocal invalid, conflicting
            if not _key(key) or not _finite(value):
                diagnostics.add('invalid_metric', 'events.jsonl', line=line, field=key)
                invalid = True
                return
            if key in blocked:
                return
            if key in metrics and metrics[key] != value:
                diagnostics.add('conflicting_metric', 'events.jsonl', line=line, field=key)
                metrics.pop(key, None)
                blocked.add(key)
                conflicting = True
            else:
                metrics[key] = value

        if 'metrics' in payload:
            if not isinstance(payload['metrics'], dict):
                diagnostics.add('invalid_metrics_object', 'events.jsonl', line=line)
                invalid = True
            else:
                for key, value in payload['metrics'].items():
                    put(key, value)
        if kind in {'metric', 'epoch', 'checkpoint'}:
            for key, value in payload.items():
                if key in reserved:
                    continue
                if type(value) in (int, float):
                    put(key, value)
                elif key in {'loss', 'learning_rate', 'lr'} or (kind == 'metric' and type(value) is bool):
                    diagnostics.add('invalid_metric', 'events.jsonl', line=line, field=key)
                    invalid = True
        metric_state = ('conflicting' if conflicting else 'invalid' if invalid
                        else 'recorded' if metrics else 'missing')
        relevant = kind == 'metric' or 'metrics' in payload or bool(metrics) or invalid or conflicting
        context, snapshot = _context(entry, groups)
        fields = {'metrics': metric_state, **context}
        required = ('metrics', *_CONTEXT_FIELDS) if relevant else ()
        rows.append({'event': entry['ref'], 'timestamp': entry['timestamp'], 'kind': kind,
                     'message': entry['message'], 'step': entry['step'], 'stage': entry['stage'],
                     'parameter_version': entry['parameter_version'], 'parameter_snapshot_sha256': snapshot,
                     'metrics': metrics, 'observation': 'metric' if relevant else 'non_metric_event',
                     'field_coverage': _field_coverage(fields, required)})
    return rows


def _audio_ref(raw: Any, run_id: str, root: Path, diagnostics: _Diagnostics,
               source: str, *, explicit: bool = False, **location: Any) -> tuple[str | None, str | None, dict[str, Any]] | None:
    if not isinstance(raw, dict) or (explicit and raw.get('kind') != 'audio'):
        diagnostics.add('invalid_audio_reference', source, **location)
        return None
    try:
        ref = parse_reference(raw, kind='audio')
        if ref.validate().status == 'invalid':
            raise ContractError('Invalid audio reference.')
    except UnsupportedContractVersion:
        diagnostics.add('unsupported_reference_version', source, **location)
        return None
    except (ContractError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        diagnostics.add('invalid_audio_reference', source, **location)
        return None
    if raw.get('run_id') is not None and raw['run_id'] != run_id:
        diagnostics.add('run_identity_mismatch', source, **location)
        return None
    if ref.artifact_id is not None and not _key(ref.artifact_id):
        diagnostics.add('invalid_audio_reference', source, **location)
        return None
    relative = None
    if ref.path is not None:
        relative = _path_relative(root, ref.path)
        if relative is None:
            diagnostics.add('unsafe_reference_path', source, **location)
            return None
    return ref.artifact_id, relative, raw


def _indexed_samples(root: Path, run_id: str, raw: bytes | None, source: dict[str, Any],
                     probes: dict[str, Any], diagnostics: _Diagnostics) -> dict[str, dict[str, Any]]:
    index = _object(raw, 'artifacts.json', diagnostics)
    if index is None:
        return {}
    version = index.get('version')
    if type(version) is not int or version < 0:
        diagnostics.add('invalid_artifact_index_version', 'artifacts.json')
        return {}
    if version > 4:
        diagnostics.add('unsupported_artifact_index_version', 'artifacts.json')
        return {}
    if 'run_dir' in index and not _same_root(root, index['run_dir']):
        diagnostics.add('run_identity_mismatch', 'artifacts.json')
        return {}
    items = index.get('artifacts')
    if not isinstance(items, list):
        diagnostics.add('invalid_artifact_index', 'artifacts.json')
        return {}
    ids = Counter(item['artifact_id'] for item in items if isinstance(item, dict) and _key(item.get('artifact_id')))
    paths = Counter(item['relative_path'] for item in items if isinstance(item, dict)
                    and item.get('kind') == 'sample' and _relative(item.get('relative_path')) is not None)
    result: dict[str, dict[str, Any]] = {}
    for ordinal, item in enumerate(items):
        if not isinstance(item, dict):
            diagnostics.add('invalid_artifact', 'artifacts.json', ordinal=ordinal)
            continue
        if item.get('kind') != 'sample':
            continue
        identifier = item.get('artifact_id')
        relative = _relative(item.get('relative_path'))
        if not _key(identifier) or relative is None or _path_relative(root, item.get('path')) != relative:
            diagnostics.add('invalid_sample_identity', 'artifacts.json', ordinal=ordinal)
            continue
        if ids[identifier] != 1 or paths[relative] != 1:
            diagnostics.add('ambiguous_sample_identity', 'artifacts.json', ordinal=ordinal)
            continue
        availability = probes.get(relative, {}).get('state', 'unsafe')
        if availability == 'unsafe':
            diagnostics.add('unsafe_sample_path', 'artifacts.json', ordinal=ordinal)
            continue
        if availability == 'missing':
            diagnostics.add('sample_file_missing', 'artifacts.json', ordinal=ordinal)
        artifact_ref = None
        artifact_ref_state = 'missing'
        if item.get('artifact_ref') is not None:
            parsed = _audio_ref(item['artifact_ref'], run_id, root, diagnostics, 'artifacts.json', ordinal=ordinal)
            if parsed is None:
                artifact_ref_state = 'invalid'
            else:
                ref_id, ref_path, candidate = parsed
                if ref_id not in (None, identifier) or (ref_path is not None and ref_path != relative):
                    diagnostics.add('conflicting_sample_reference', 'artifacts.json', ordinal=ordinal)
                    artifact_ref_state = 'conflicting'
                else:
                    artifact_ref = candidate
                    artifact_ref_state = 'recorded'
        result[identifier] = {
            'sample_key': {'run_id': run_id, 'artifact_id': identifier},
            'relative_path': relative, 'availability': availability, 'artifact_ref': artifact_ref,
            'source': _source_ref('artifacts.json', source, ordinal=ordinal), '_indexed': True,
            '_artifact_ref_state': artifact_ref_state,
        }
    return result


def _sample_event_links(root: Path, run_id: str, events: list[dict[str, Any]],
                        samples: dict[str, dict[str, Any]], groups: dict[str, dict[str, Any]],
                        diagnostics: _Diagnostics) -> list[dict[str, Any]]:
    indexed = set(samples)
    paths = {item['relative_path']: identifier for identifier, item in samples.items()}
    ambiguous: set[str] = set()
    links: list[dict[str, Any]] = []

    def typed(raw: Any, entry: dict[str, Any]) -> tuple[str | None, str]:
        if raw is None:
            diagnostics.add('sample_identity_missing', 'events.jsonl', line=entry['ref']['line'])
            return None, 'missing'
        parsed = _audio_ref(raw, run_id, root, diagnostics, 'events.jsonl', explicit=True,
                            line=entry['ref']['line'])
        if parsed is None:
            return None, 'invalid'
        identifier, relative, _ = parsed
        if identifier is None:
            diagnostics.add('sample_identity_missing', 'events.jsonl', line=entry['ref']['line'])
            return None, 'missing'
        if identifier in samples:
            item = samples[identifier]
            known = item['relative_path'] if item['_indexed'] else item.get('_declared_path')
            if relative is not None and known is not None and relative != known:
                diagnostics.add('conflicting_sample_reference', 'events.jsonl', line=entry['ref']['line'])
                if identifier not in indexed:
                    ambiguous.add(identifier)
                return None, 'conflicting'
        else:
            # A typed event establishes an ID, not an indexed file or its training lineage.
            samples[identifier] = {
                'sample_key': {'run_id': run_id, 'artifact_id': identifier},
                'relative_path': None, 'availability': 'unindexed', 'artifact_ref': None,
                'source': entry['ref'], '_indexed': False, '_declared_path': relative,
                '_artifact_ref_state': 'missing',
            }
        return identifier, 'recorded'

    def make_link(entry: dict[str, Any], identifier: str | None, state: str) -> dict[str, Any]:
        context, snapshot = _context(entry, groups)
        return {
            'kind': 'sample_event',
            'sample_key': None if identifier is None else {'run_id': run_id, 'artifact_id': identifier},
            'event': entry['ref'], 'step': entry['step'], 'stage': entry['stage'],
            'parameter_version': entry['parameter_version'], 'parameter_snapshot_sha256': snapshot,
            'field_coverage': _field_coverage({'sample_key': state, **context}, ('sample_key', *_CONTEXT_FIELDS)),
        }

    for entry in events:
        payload, line = entry['payload'], entry['ref']['line']
        singular: list[str] = []
        problems: list[str] = []
        touched = False
        failed = False
        if entry['kind'] == 'sample':
            if 'artifact_id' in payload:
                touched = True
                identifier = payload['artifact_id']
                if identifier is None:
                    diagnostics.add('sample_identity_missing', 'events.jsonl', line=line)
                    problems.append('missing')
                    failed = True
                elif not _key(identifier) or identifier not in indexed:
                    diagnostics.add('unmatched_sample_identity', 'events.jsonl', line=line)
                    problems.append('invalid')
                    failed = True
                else:
                    singular.append(identifier)
            if 'path' in payload:
                touched = True
                relative = _path_relative(root, payload['path'])
                identifier = paths.get(relative) if relative is not None else None
                if payload['path'] is None:
                    diagnostics.add('sample_identity_missing', 'events.jsonl', line=line)
                    problems.append('missing')
                    failed = True
                elif identifier is None:
                    diagnostics.add('unmatched_sample_path', 'events.jsonl', line=line)
                    problems.append('invalid')
                    failed = True
                else:
                    singular.append(identifier)
        for field in ('sample_ref', 'artifact_ref'):
            if field not in payload or (field == 'artifact_ref' and entry['kind'] != 'sample'):
                continue
            touched = True
            identifier, state = typed(payload[field], entry)
            if identifier is None:
                failed = True
                problems.append(state)
            else:
                singular.append(identifier)
        selected: set[str] = set()
        if len(set(singular)) > 1:
            diagnostics.add('conflicting_sample_reference', 'events.jsonl', line=line)
            problems.append('conflicting')
            failed = True
        if touched and not failed and singular:
            selected.add(singular[0])
        if 'sample_refs' in payload:
            touched = True
            if payload['sample_refs'] is None:
                diagnostics.add('sample_identity_missing', 'events.jsonl', line=line)
                problems.append('missing')
            elif not isinstance(payload['sample_refs'], list):
                diagnostics.add('invalid_sample_references', 'events.jsonl', line=line)
                problems.append('invalid')
            else:
                for raw in payload['sample_refs']:
                    identifier, state = typed(raw, entry)
                    if identifier is None:
                        problems.append(state)
                    else:
                        selected.add(identifier)
        if entry['kind'] == 'sample' and not selected and not problems:
            diagnostics.add('sample_identity_missing', 'events.jsonl', line=line)
            problems.append('missing')
        for identifier in sorted(selected):
            links.append(make_link(entry, identifier, 'recorded'))
        if problems:
            state = 'conflicting' if 'conflicting' in problems else 'invalid' if 'invalid' in problems else 'missing'
            links.append(make_link(entry, None, state))
    for identifier in ambiguous:
        samples.pop(identifier, None)
    result: list[dict[str, Any]] = []
    unresolved: set[tuple[int, str]] = set()
    for link in links:
        key = link['sample_key']
        if key is not None and key['artifact_id'] in ambiguous:
            link['sample_key'] = None
            fields = dict(link['field_coverage']['fields'])
            fields['sample_key'] = 'conflicting'
            link['field_coverage'] = _field_coverage(fields, ('sample_key', *_CONTEXT_FIELDS))
        if link['sample_key'] is None:
            marker = (link['event']['index'], link['field_coverage']['fields']['sample_key'])
            if marker in unresolved:
                continue
            unresolved.add(marker)
        result.append(link)
    return result


def _evaluation_links(root: Path, run_id: str, raw: bytes | None, source: dict[str, Any],
                      samples: dict[str, dict[str, Any]], diagnostics: _Diagnostics) -> list[dict[str, Any]]:
    manifest = _object(raw, 'eval.outputs.json', diagnostics)
    if manifest is None:
        return []
    version = manifest.get('version')
    if type(version) is not int or version < 0:
        diagnostics.add('invalid_evaluation_version', 'eval.outputs.json')
        return []
    if version > 1:
        diagnostics.add('unsupported_evaluation_version', 'eval.outputs.json')
        return []
    if version != 1 or manifest.get('kind') != 'standalone_evaluation_outputs':
        diagnostics.add('invalid_evaluation_manifest', 'eval.outputs.json')
        return []
    if not _run_ref_ok(manifest.get('run_ref'), run_id, root, diagnostics, 'eval.outputs.json'):
        return []
    attempts, outputs = manifest.get('attempts'), manifest.get('outputs')
    if not isinstance(attempts, list) or not isinstance(outputs, list):
        diagnostics.add('invalid_evaluation_manifest', 'eval.outputs.json')
        return []
    by_index: dict[int, dict[str, Any] | None] = {}
    for attempt in attempts:
        if not isinstance(attempt, dict) or type(attempt.get('index')) is not int or attempt['index'] < 0:
            diagnostics.add('invalid_evaluation_attempt', 'eval.outputs.json')
            continue
        index = attempt['index']
        if index in by_index:
            by_index[index] = None
            diagnostics.add('ambiguous_evaluation_attempt', 'eval.outputs.json', index=index)
        else:
            by_index[index] = attempt
    result: list[dict[str, Any]] = []
    for ordinal, output in enumerate(outputs):
        if not isinstance(output, dict):
            diagnostics.add('invalid_evaluation_output', 'eval.outputs.json', ordinal=ordinal)
            continue
        identifier, lineage = output.get('artifact_id'), output.get('lineage')
        if not _key(identifier) or identifier not in samples or not samples[identifier]['_indexed']:
            diagnostics.add('unmatched_evaluation_output', 'eval.outputs.json', ordinal=ordinal)
            continue
        if output.get('relative_path') != samples[identifier]['relative_path'] or not isinstance(lineage, dict):
            diagnostics.add('invalid_evaluation_output', 'eval.outputs.json', ordinal=ordinal)
            continue
        index = lineage.get('index')
        if type(index) is not int or index < 0:
            diagnostics.add('invalid_evaluation_output', 'eval.outputs.json', ordinal=ordinal)
            continue
        attempt = by_index.get(index)
        if not isinstance(attempt, dict) or not isinstance(attempt.get('outputs'), list) or identifier not in attempt['outputs']:
            diagnostics.add('unmatched_evaluation_attempt', 'eval.outputs.json', ordinal=ordinal)
            continue
        fields = ('variant', 'candidate', 'seed')
        if any(key not in lineage or key not in attempt or lineage[key] != attempt[key] for key in fields):
            diagnostics.add('conflicting_evaluation_attempt', 'eval.outputs.json', ordinal=ordinal)
            continue
        variant, candidate, seed = (lineage[key] for key in fields)
        if ((variant is not None and not isinstance(variant, str))
                or (candidate is not None and (type(candidate) is not int or candidate < 0))
                or (seed is not None and type(seed) is not int)):
            diagnostics.add('invalid_evaluation_attempt', 'eval.outputs.json', ordinal=ordinal)
            continue
        status = output.get('status')
        if status is not None and not isinstance(status, str):
            diagnostics.add('invalid_evaluation_output', 'eval.outputs.json', ordinal=ordinal)
            continue
        fields = {
            'sample_key': 'recorded', 'attempt_index': 'recorded',
            'variant': 'recorded' if variant is not None else 'missing',
            'candidate': 'recorded' if candidate is not None else 'missing',
            'seed': 'recorded' if seed is not None else 'missing',
            'status': 'recorded' if status is not None else 'missing',
        }
        result.append({'kind': 'evaluation_output', 'sample_key': samples[identifier]['sample_key'],
                       'attempt_index': index, 'variant': variant, 'candidate': candidate, 'seed': seed,
                       'status': status, 'source': _source_ref('eval.outputs.json', source, ordinal=ordinal),
                       'field_coverage': _field_coverage(fields, ('sample_key', 'attempt_index', 'status'))})
    return result


def _file_parameters(connection: sqlite3.Connection, root: Path, run_id: str, sources: dict[str, Any],
                     blobs: dict[str, bytes | None], diagnostics: _Diagnostics, eligible: bool
                     ) -> list[dict[str, Any]]:
    if not eligible:
        return []
    # Legacy unscoped rows cannot safely be attributed to a particular manager identity.
    scoped = {name: _dump([str(root), run_id, name]) for name in _CONFIG_NAMES}
    for name in _CONFIG_NAMES:
        raw = blobs[name]
        content = None
        if raw is not None:
            try:
                content = raw.decode('utf-8')
                content.encode('utf-8')
                if not content.strip():
                    raise ValueError('Empty configuration.')
            except (ValueError, UnicodeError):
                diagnostics.add('invalid_config_snapshot', name)
                content = None
        source_key = scoped[name]
        previous = connection.execute(
            'SELECT c.observation_id, v.source_json FROM current_config c '
            'LEFT JOIN config_versions v ON v.observation_id = c.observation_id WHERE c.source = ?', (source_key,)
        ).fetchone()
        observation_id = None
        if content is not None:
            source_json = _dump({'source': name, **sources[name]})
            if previous and previous[0] is not None and previous[1] == source_json:
                observation_id = previous[0]
            else:
                cursor = connection.execute(
                    'INSERT INTO config_versions(source, sha256, content, observed_at, source_json) VALUES (?, ?, ?, ?, ?)',
                    (source_key, sources[name]['sha256'], content, datetime.now(timezone.utc).isoformat(), source_json),
                )
                observation_id = cursor.lastrowid
        connection.execute(
            'INSERT INTO current_config(source, observation_id) VALUES (?, ?) '
            'ON CONFLICT(source) DO UPDATE SET observation_id = excluded.observation_id', (source_key, observation_id)
        )
    keys = tuple(scoped.values())
    current = {row[0]: row[1] for row in connection.execute(
        'SELECT source, observation_id FROM current_config WHERE source IN (?, ?)', keys
    )}
    rows = connection.execute(
        'SELECT observation_id, source, sha256, content, observed_at, source_json '
        'FROM config_versions WHERE source IN (?, ?) ORDER BY observation_id', keys
    )
    return [
        {'type': 'file_observation', 'version': None, 'observation_version': identifier,
         'snapshot': {'format': 'yaml-unvalidated', 'content': content, 'sha256': digest},
         'source': json.loads(source_json), 'observed_at': observed_at,
         'current': current.get(name) == identifier, 'applies_to_events': 'unknown',
         'field_coverage': _field_coverage(
             {'snapshot': 'recorded', 'source': 'recorded', 'event_binding': 'missing'}, ('snapshot', 'source'))}
        for identifier, name, digest, content, observed_at, source_json in rows
    ]


def _build(connection: sqlite3.Connection, root: Path, run_id: str, sources: dict[str, Any],
           blobs: dict[str, bytes | None], probes: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    diagnostics = _Diagnostics()
    for name, source in sources.items():
        if source['state'] not in {'present', 'missing'}:
            diagnostics.add('source_' + source['state'], name)
    run = _object(blobs['run.json'], 'run.json', diagnostics)
    identity_ok = True
    run_observation = None
    run_stage = None
    if run is not None:
        if 'run_id' not in run:
            diagnostics.add('run_identity_missing', 'run.json')
        elif run['run_id'] != run_id:
            diagnostics.add('run_identity_mismatch', 'run.json', field='run_id', expected_run_id=run_id,
                            actual_run_id=run['run_id'] if isinstance(run['run_id'], str) else None)
            identity_ok = False
        if 'output_dir' in run and not _same_root(root, run['output_dir']):
            diagnostics.add('run_identity_mismatch', 'run.json', field='output_dir')
            identity_ok = False
        if 'run_ref' in run and not _run_ref_ok(run['run_ref'], run_id, root, diagnostics, 'run.json'):
            identity_ok = False
        stage, status = run.get('stage'), run.get('status')
        if stage is not None and not _key(stage):
            diagnostics.add('invalid_run_stage', 'run.json')
            stage = None
        if status is not None and not _key(status):
            diagnostics.add('invalid_run_status', 'run.json')
            status = None
        if identity_ok:
            run_stage = stage
            run_observation = {'stage': stage, 'status': status,
                               'source': _source_ref('run.json', sources['run.json'])}
    events = _events(blobs['events.jsonl'], sources['events.jsonl'], run_id, root, diagnostics) if identity_ok else []
    for entry in events:
        _event_fields(entry, diagnostics)
    groups, unbound = _parameter_groups(events, diagnostics)
    samples = _indexed_samples(root, run_id, blobs['artifacts.json'], sources['artifacts.json'], probes,
                               diagnostics) if identity_ok else {}
    links = _sample_event_links(root, run_id, events, samples, groups, diagnostics) if identity_ok else []
    if identity_ok:
        links.extend(_evaluation_links(root, run_id, blobs['eval.outputs.json'], sources['eval.outputs.json'],
                                       samples, diagnostics))
    observations = _file_parameters(connection, root, run_id, sources, blobs, diagnostics, identity_ok)
    metrics = _metric_rows(events, groups, diagnostics)
    metric_indices = {item['event']['index'] for item in metrics if item['observation'] == 'metric'}
    sample_indices = {item['event']['index'] for item in links if item['kind'] == 'sample_event'}
    steps: list[dict[str, Any]] = []
    stages: list[dict[str, Any]] = []
    for entry in events:
        fields, snapshot = _context(entry, groups)
        if entry['index'] in metric_indices or entry['index'] in sample_indices:
            required = _CONTEXT_FIELDS
        elif entry['kind'] == 'step':
            required = ('step',)
        elif entry['kind'] == 'stage':
            required = ('stage',)
        else:
            required = ()
        if (entry['kind'] == 'step' or entry['index'] in metric_indices
                or entry['index'] in sample_indices or fields['step'] != 'missing'):
            step_required = required if 'step' in required else (*required, 'step')
            steps.append({'event': entry['ref'], 'step': entry['step'], 'stage': entry['stage'],
                          'parameter_version': entry['parameter_version'], 'parameter_snapshot_sha256': snapshot,
                          'field_coverage': _field_coverage(fields, step_required)})
        if (entry['kind'] == 'stage' or entry['index'] in metric_indices
                or entry['index'] in sample_indices or fields['stage'] != 'missing'):
            stage_required = required if 'stage' in required else (*required, 'stage')
            stages.append({'event': entry['ref'], 'stage': entry['stage'], 'step': entry['step'],
                           'parameter_version': entry['parameter_version'], 'parameter_snapshot_sha256': snapshot,
                           'observation': 'event', 'field_coverage': _field_coverage(fields, stage_required)})
    if run_stage is not None and run_observation is not None:
        run_fields = {name: 'missing' for name in _CONTEXT_FIELDS}
        run_fields['stage'] = 'recorded'
        stages.append({'event': None, 'stage': run_stage, 'step': None, 'parameter_version': None,
                       'parameter_snapshot_sha256': None, 'observation': 'run_snapshot',
                       'source': run_observation['source'], 'field_coverage': _field_coverage(run_fields, ('stage',))})
    event_sample_ids = {item['sample_key']['artifact_id'] for item in links
                        if item['kind'] == 'sample_event' and item['sample_key'] is not None}
    evaluation_sample_ids = {item['sample_key']['artifact_id'] for item in links
                             if item['kind'] == 'evaluation_output'}
    public_samples = []
    for identifier, item in samples.items():
        fields = {
            'sample_key': 'recorded', 'relative_path': 'recorded' if item['relative_path'] else 'missing',
            'availability': 'recorded' if item['availability'] == 'present' else 'missing',
            'artifact_ref': item.get('_artifact_ref_state', 'missing'),
            'sample_event_link': 'recorded' if identifier in event_sample_ids else 'missing',
            'evaluation_link': 'recorded' if identifier in evaluation_sample_ids else 'missing',
        }
        public = {key: value for key, value in item.items() if not key.startswith('_')}
        public['field_coverage'] = _field_coverage(fields, ('sample_key', 'relative_path', 'availability'))
        public_samples.append(public)
    arrays = {'metrics': metrics, 'steps': steps, 'stages': stages,
              'parameter_versions': observations + list(groups.values()) + unbound,
              'samples': public_samples, 'links': links}
    incomplete_events: set[int] = set()
    for entry in events:
        if any(state in {'invalid', 'conflicting'} for state in entry['_field_states'].values()):
            incomplete_events.add(entry['index'])
        if entry['kind'] in {'parameter_version', 'parameters'}:
            declaration = _field_coverage({
                'parameter_version': entry['_field_states']['parameter_version'],
                'parameter_snapshot_sha256': entry['_own_snapshot_state'],
            }, ('parameter_version', 'parameter_snapshot_sha256'))
            if declaration['state'] == 'incomplete':
                incomplete_events.add(entry['index'])
    for name in ('metrics', 'steps', 'stages', 'links'):
        for item in arrays[name]:
            event = item.get('event')
            if event is not None and item['field_coverage']['state'] == 'incomplete':
                incomplete_events.add(event['index'])
    stream_state = sources['events.jsonl']['state']
    if stream_state == 'present':
        if not identity_ok or 'events.jsonl' in diagnostics.sources:
            stream_state = 'incomplete'
        elif not blobs['events.jsonl']:
            stream_state = 'empty'
        else:
            stream_state = 'recorded'
    event_state = 'incomplete' if stream_state == 'recorded' and incomplete_events else stream_state
    completion = [entry['ref'] for entry in events
                  if entry['kind'] == 'lifecycle' and entry['message'] == 'Run completed.']
    # Missing training fields do not erase an otherwise structurally observed completion event.
    completion_state = 'uncertain' if stream_state != 'recorded' else ('observed' if completion else 'missing')

    def array_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
        incomplete = sum(item['field_coverage']['state'] == 'incomplete' for item in rows)
        state = 'missing' if not rows else 'incomplete' if incomplete else 'recorded'
        return {'state': state, 'count': len(rows), 'incomplete_count': incomplete}

    sample_events = [item for item in links if item['kind'] == 'sample_event']
    sample_links = sum(item['sample_key'] is not None for item in sample_events)
    unresolved = sum(item['sample_key'] is None for item in sample_events)
    incomplete_links = sum(item['field_coverage']['state'] == 'incomplete' for item in sample_events)
    coverage: dict[str, Any] = {
        'events': {'state': event_state, 'count': len(events), 'incomplete_count': len(incomplete_events)},
        'run_record': {'state': 'recorded' if run_observation is not None else 'missing'},
        'current_config': {'state': 'recorded' if any(item['current'] for item in observations) else 'missing'},
        'sample_event_links': {
            'state': 'incomplete' if incomplete_links else 'recorded' if sample_links else 'missing',
            'count': sample_links, 'incomplete_count': incomplete_links, 'unresolved_count': unresolved,
        },
    }
    metric_observations = [item for item in metrics if item['observation'] == 'metric']
    coverage['metrics'] = array_coverage(metric_observations)
    coverage['metrics']['count'] = len(metrics)
    coverage['metrics']['observation_count'] = len(metric_observations)
    for name in ('steps', 'stages', 'parameter_versions', 'samples', 'links'):
        coverage[name] = array_coverage(arrays[name])
    coverage['samples']['unresolved_count'] = unresolved
    if unresolved or 'artifacts.json' in diagnostics.sources:
        coverage['samples']['state'] = 'incomplete'
    if 'eval.outputs.json' in diagnostics.sources:
        coverage['links']['state'] = 'incomplete'
    missing = [name for name, value in coverage.items() if value['state'] != 'recorded']
    summary = {
        'schema': 'arrietty-metrics-lineage/1', 'version': RESPONSE_VERSION,
        'run_ref': {'kind': 'run', 'version': 1, 'run_id': run_id},
        'run_observation': run_observation, 'sources': sources,
        'artifact_observations': {'sha256': _sha(_dump(probes).encode('utf-8')), 'count': len(probes)},
        'completion_event': {'state': completion_state, 'event': completion[-1] if completion else None},
        'coverage': coverage, 'missing': missing,
        'state': 'incomplete' if missing or diagnostics.total else 'recorded',
        'diagnostics': diagnostics.items, 'diagnostics_omitted': diagnostics.total - len(diagnostics.items),
        'counts': {name: len(arrays[name]) for name in CATEGORIES},
    }
    return summary, arrays


def _database(root: Path) -> Path:
    checked_run_dir(root)
    directory = root / '.metrics-lineage'
    try:
        os.mkdir(directory, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(directory)
    # Windows synthesizes 0777 for writable directories regardless of the
    # inherited ACL. Reject redirects there, including directory junctions.
    if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
            or (os.name == 'nt' and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            or (os.name != 'nt' and stat.S_IMODE(info.st_mode) & 0o022)
            or (hasattr(os, 'geteuid') and info.st_uid != os.geteuid())):
        raise UnsafeMetricsStore('Metrics store directory is unsafe.')
    database = directory / 'index.sqlite3'
    try:
        descriptor = os.open(database, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    except FileExistsError:
        pass
    else:
        os.close(descriptor)
    for path in (database, Path(str(database) + '-journal'), Path(str(database) + '-wal'), Path(str(database) + '-shm')):
        try:
            item = os.lstat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
            raise UnsafeMetricsStore('Metrics database or sidecar is unsafe.')
    return database


def _initialize(connection: sqlite3.Connection) -> None:
    version = connection.execute('PRAGMA user_version').fetchone()[0]
    if version not in (0, STORE_VERSION):
        raise UnsupportedMetricsSchema('Unsupported metrics-lineage database schema.')
    if version == 0:
        existing = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'index', 'trigger', 'view') LIMIT 1"
        ).fetchone()
        if existing:
            raise UnsupportedMetricsSchema('Unrecognized metrics-lineage database schema.')
        connection.execute('CREATE TABLE snapshot (id INTEGER PRIMARY KEY, revision INTEGER NOT NULL, '
                           'signature TEXT NOT NULL, summary_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE items (category TEXT NOT NULL, position INTEGER NOT NULL, '
                           'data_json TEXT NOT NULL, PRIMARY KEY(category, position))')
        connection.execute('CREATE TABLE config_versions (observation_id INTEGER PRIMARY KEY, source TEXT NOT NULL, '
                           'sha256 TEXT NOT NULL, content TEXT NOT NULL, observed_at TEXT NOT NULL, source_json TEXT NOT NULL)')
        connection.execute('CREATE TABLE current_config (source TEXT PRIMARY KEY, observation_id INTEGER)')
        connection.execute('PRAGMA user_version = 1')


class MetricsLineageStore:
    def __init__(self, run_dir: str | Path, run_id: str):
        if not _key(run_id):
            raise ValueError('A known run ID is required.')
        self.root = checked_run_dir(run_dir)
        self.run_id = run_id

    def read_page(self, *, limit: int = 200, cursors: dict[str, int] | None = None,
                  revision: int | None = None) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError('limit must be between 1 and 500.')
        if cursors is None:
            cursors = {}
        if not isinstance(cursors, dict) or set(cursors) - set(CATEGORIES):
            raise ValueError('Invalid metrics-lineage cursors.')
        offsets = {name: cursors.get(name, 0) for name in CATEGORIES}
        if any(type(value) is not int or not 0 <= value <= _MAX_CURSOR for value in offsets.values()):
            raise ValueError('Cursors must be nonnegative integers.')
        if revision is not None and (type(revision) is not int or not 1 <= revision <= _MAX_CURSOR):
            raise ValueError('revision must be a positive integer.')
        if any(offsets.values()) and revision is None:
            raise ValueError('A revision is required when using a cursor.')
        database = _database(self.root)
        connection = sqlite3.connect(str(database), timeout=30, isolation_level=None)
        try:
            version = connection.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, STORE_VERSION):
                raise UnsupportedMetricsSchema('Unsupported metrics-lineage database schema.')
            connection.execute('BEGIN IMMEDIATE')
            _initialize(connection)
            for _ in range(3):
                connection.execute('SAVEPOINT evidence')
                sources: dict[str, Any] = {}
                blobs: dict[str, bytes | None] = {}
                for name in _SOURCE_NAMES:
                    sources[name], blobs[name] = _read_source(self.root, name)
                probes = _artifact_probes(self.root, blobs['artifacts.json'])
                signature = _sha(_dump({
                    'materialization': _MATERIALIZATION_VERSION, 'run_id': self.run_id, 'root': str(self.root),
                    'sources': sources, 'artifact_paths': probes,
                }).encode('utf-8'))
                cached = connection.execute('SELECT revision, signature, summary_json FROM snapshot WHERE id = 1').fetchone()
                changed = cached is None or cached[1] != signature
                if changed:
                    summary, arrays = _build(connection, self.root, self.run_id, sources, blobs, probes)
                    current_revision = 1 if cached is None else cached[0] + 1
                    summary['revision'] = current_revision
                else:
                    current_revision = cached[0]
                    summary = json.loads(cached[2])
                stable = all(_source_current(self.root, name, sources[name]) for name in _SOURCE_NAMES)
                stable = stable and probes == _artifact_probes(self.root, blobs['artifacts.json'])
                stable = stable and all(_source_current(self.root, name, sources[name]) for name in _SOURCE_NAMES)
                if not stable:
                    connection.execute('ROLLBACK TO evidence')
                    connection.execute('RELEASE evidence')
                    continue
                if changed:
                    connection.execute('DELETE FROM items')
                    for name in CATEGORIES:
                        connection.executemany('INSERT INTO items(category, position, data_json) VALUES (?, ?, ?)',
                                               ((name, position, _dump(item)) for position, item in enumerate(arrays[name])))
                    connection.execute(
                        'INSERT INTO snapshot(id, revision, signature, summary_json) VALUES (1, ?, ?, ?) '
                        'ON CONFLICT(id) DO UPDATE SET revision = excluded.revision, signature = excluded.signature, '
                        'summary_json = excluded.summary_json', (current_revision, signature, _dump(summary))
                    )
                connection.execute('RELEASE evidence')
                if revision is not None and revision != current_revision:
                    connection.execute('COMMIT')
                    raise StaleMetricsRevision(current_revision)
                result = dict(summary)
                pagination: dict[str, Any] = {}
                for name in CATEGORIES:
                    offset = offsets[name]
                    rows = connection.execute(
                        'SELECT data_json FROM items WHERE category = ? ORDER BY position LIMIT ? OFFSET ?',
                        (name, limit, offset),
                    ).fetchall()
                    result[name] = [json.loads(row[0]) for row in rows]
                    end = offset + len(rows)
                    total = summary['counts'][name]
                    pagination[name] = {'cursor': offset, 'next_cursor': end if end < total else None, 'total': total}
                result['pagination'] = pagination
                connection.execute('COMMIT')
                return result
            raise EvidenceChanged('Run evidence changed during refresh; retry.')
        except BaseException:
            if connection.in_transaction:
                connection.execute('ROLLBACK')
            raise
        finally:
            connection.close()
