'''Persist a checked SessionResult for the current owner-controlled run.

This is not producer identity, cache lookup, or reuse approval. The caller must
supply a fresh request in a protected owned run and protect the run and cache
from concurrent hostile writers. Unkeyed hashes are not signatures. Published
results rely on the existing immutable generation: SessionResult does not retain
a pre-handoff manifest digest, so its valid manifest is bound at creation time.

Version 1 accepts a bounded strict-JSON request and records both its exact raw
hash and its canonical JSON hash. The sidecar is canonical JSON and is written
exclusively outside payload directories. No compatibility fallback is provided.
'''
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

from arrietty.cache_integrity import MAX_MANIFEST_BYTES, canonical_bytes, is_sha256
from arrietty.training.acestep_cache_pipeline import (
    CacheValidationError, ExecutionReceipt, FileSnapshot, FinalPayload,
    ReaderBinding, StoreResult, UnsafeCachePath, _FLOATS, _directory, _entries,
    _finish_read, _hash_handle, _open_regular, _payload_name, bind_generation_reader,
    load_bound_reader_sample,
)
if TYPE_CHECKING:
    from arrietty.training.acestep_cache_session import SessionResult, _RunOnlyReader


FORMAT = 'arrietty.acestep.session-handoff'
VERSION = 1
MAX_SIDECAR_BYTES = MAX_MANIFEST_BYTES
MAX_REQUEST_BYTES = MAX_MANIFEST_BYTES
_MAX_SAMPLES = 100_000
_MAX_FILE_BYTES = 2**63 - 1
_SAMPLE = re.compile(r'sample-[0-9a-f]{64}[.]pt')
_GEN = re.compile(r'gen-[0-9a-f]{32}')
_RUN = re.compile(r'run-only-[0-9a-f]{32}')


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: Any) -> bool:
    return type(value) is str and is_sha256(value)


def _path(value: Any, label: str) -> Path:
    if not isinstance(value, Path) and type(value) is not str:
        raise UnsafeCachePath(label + ' must be an absolute path')
    raw = str(value)
    if not raw or chr(0) in raw:
        raise UnsafeCachePath(label + ' is invalid')
    path = Path(raw)
    if (not path.is_absolute() or '..' in path.parts or str(path) != raw
            or os.path.abspath(raw) != raw):
        raise UnsafeCachePath(label + ' must be absolute and normalized without traversal')
    return path


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return path != root
    except ValueError:
        return False


def _payload_parent(path: Path) -> bool:
    return any(_GEN.fullmatch(part) or _RUN.fullmatch(part) for part in path.parent.parts)


@dataclass(frozen=True, slots=True)
class _Scope:
    run_root: Path
    cache_root: Path
    request: Path
    result: Path


def _check_scope(scope: _Scope, output: Path | None = None) -> None:
    if (scope.run_root == Path(scope.run_root.anchor)
            or scope.cache_root == Path(scope.cache_root.anchor)):
        raise UnsafeCachePath('filesystem roots are not owned handoff roots')
    _directory(scope.run_root)
    _directory(scope.cache_root)
    info = os.lstat(scope.run_root)
    geteuid = getattr(os, 'geteuid', None)
    if callable(geteuid) and hasattr(info, 'st_uid') and info.st_uid != geteuid():
        raise UnsafeCachePath('run root is not owned by the effective user')
    if scope.request == scope.result:
        raise UnsafeCachePath('request and handoff paths must differ')
    for path in (scope.request, scope.result):
        if not _inside(path, scope.run_root) or _payload_parent(path):
            raise UnsafeCachePath('request and handoff must be inside the run and outside payload trees')
        _directory(path.parent)
    if output is not None:
        if (not (_inside(output, scope.run_root) or _inside(output, scope.cache_root))
                or _payload_parent(output)):
            raise UnsafeCachePath('output directory is outside the supplied roots or nested in a payload')
        if any(path == output or _inside(path, output) for path in (scope.request, scope.result)):
            raise UnsafeCachePath('request and handoff cannot be in the output directory')
        _directory(output)


def _scope(result_path: Path, request_path: Path, run_root: Path, cache_root: Path) -> _Scope:
    scope = _Scope(_path(run_root, 'run root'), _path(cache_root, 'cache root'),
                   _path(request_path, 'request path'), _path(result_path, 'result path'))
    _check_scope(scope)
    return scope


def _read_bytes(path: Path, limit: int) -> bytes:
    handle, before = _open_regular(path)
    with handle:
        if before.st_size > limit:
            raise CacheValidationError('handoff file exceeds its size limit')
        raw = handle.read(limit + 1)
        _finish_read(handle, path, before)
        if len(raw) != before.st_size or len(raw) > limit:
            raise CacheValidationError('handoff file changed or exceeds its size limit')
    return raw


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError('non-finite JSON constant: ' + value)


def _integer(value: str) -> int:
    if len(value) > 128:
        raise ValueError('JSON integer is too long')
    return int(value)


def _float(value: str) -> float:
    if len(value) > 128:
        raise ValueError('JSON number is too long')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('non-finite JSON number')
    return number


def _json(raw: bytes, *, canonical: bool) -> tuple[Any, bytes]:
    if type(raw) is not bytes or len(raw) > MAX_SIDECAR_BYTES:
        raise CacheValidationError('JSON exceeds its size limit')
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique,
                           parse_constant=_constant, parse_int=_integer, parse_float=_float)
        encoded = canonical_bytes(value)
    except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError) as exc:
        raise CacheValidationError('invalid strict JSON') from exc
    if canonical and raw != encoded:
        raise CacheValidationError('handoff JSON is not canonical')
    return value, encoded


def _request_binding(scope: _Scope) -> dict[str, Any]:
    raw = _read_bytes(scope.request, MAX_REQUEST_BYTES)
    _, encoded = _json(raw, canonical=False)
    return {'path': str(scope.request), 'sha256': _sha(raw),
            'canonical_sha256': _sha(encoded), 'bytes': len(raw)}


def _marker_sha(names: tuple[str, ...]) -> str:
    marker = {'format': 'arrietty.acestep.run-only', 'version': 1,
              'status': 'run-only', 'reusable': False,
              'samples': list(names), 'num_samples': len(names)}
    return _sha(canonical_bytes(marker))


def _validate_doc(data: Any, scope: _Scope) -> tuple[Path, tuple[str, ...]]:
    fields = {'format', 'version', 'status', 'run_root', 'cache_root', 'request',
              'result_path', 'output_dir', 'samples', 'num_samples', 'records', 'binding'}
    if type(data) is not dict or set(data) != fields:
        raise CacheValidationError('handoff fields are missing or unexpected')
    if (type(data['format']) is not str or data['format'] != FORMAT
            or type(data['version']) is not int or data['version'] != VERSION
            or type(data['status']) is not str or data['status'] not in ('published', 'run-only')):
        raise CacheValidationError('unsupported handoff format, version or status')
    for field, expected in (('run_root', scope.run_root), ('cache_root', scope.cache_root),
                            ('result_path', scope.result)):
        if type(data[field]) is not str or data[field] != str(expected):
            raise CacheValidationError('handoff root or result path differs from the caller')
    request = data['request']
    if (type(request) is not dict
            or set(request) != {'path', 'sha256', 'canonical_sha256', 'bytes'}
            or type(request['path']) is not str or request['path'] != str(scope.request)
            or not _digest(request['sha256']) or not _digest(request['canonical_sha256'])
            or type(request['bytes']) is not int or not 0 < request['bytes'] <= MAX_REQUEST_BYTES):
        raise CacheValidationError('request binding is malformed or differs from the caller')
    count, samples, records = data['num_samples'], data['samples'], data['records']
    if (type(count) is not int or not 0 < count <= _MAX_SAMPLES
            or type(samples) is not list or len(samples) != count
            or type(records) is not list or len(records) != count
            or any(type(name) is not str or not _SAMPLE.fullmatch(name) for name in samples)):
        raise CacheValidationError('handoff sample count or names are invalid')
    if len(set(samples)) != count:
        raise CacheValidationError('handoff sample names are duplicated')
    record_fields = {'name', 'sha256', 'bytes', 'target_dtype', 'context_dtype'}
    for name, record in zip(samples, records):
        if (type(record) is not dict or set(record) != record_fields
                or record['name'] != name or not _digest(record['sha256'])
                or type(record['bytes']) is not int or not 0 < record['bytes'] <= _MAX_FILE_BYTES
                or type(record['target_dtype']) is not str or record['target_dtype'] not in _FLOATS
                or type(record['context_dtype']) is not str or record['context_dtype'] not in _FLOATS):
            raise CacheValidationError('handoff sample record is malformed or out of order')
    names = tuple(samples)
    binding = data['binding']
    key = 'manifest_sha256' if data['status'] == 'published' else 'marker_sha256'
    if type(binding) is not dict or set(binding) != {key} or not _digest(binding[key]):
        raise CacheValidationError('handoff binding is malformed')
    if data['status'] == 'run-only' and binding[key] != _marker_sha(names):
        raise CacheValidationError('run-only marker binding differs from the ordered sample plan')
    if type(data['output_dir']) is not str:
        raise UnsafeCachePath('handoff output directory is not a path')
    output = _path(data['output_dir'], 'output directory')
    pattern = _GEN if data['status'] == 'published' else _RUN
    if not pattern.fullmatch(output.name):
        raise UnsafeCachePath('output directory name differs from the handoff status')
    _check_scope(scope, output)
    return output, names


def _result_shape(result: SessionResult, scope: _Scope) -> tuple[Path, tuple[str, ...], tuple[str, ...]]:
    from arrietty.training.acestep_cache_session import SessionResult, _RunOnlyReader

    if (type(result) is not SessionResult or type(result.status) is not str
            or result.status not in ('published', 'run-only')):
        raise CacheValidationError('a current SessionResult is required')
    output = _path(result.output_dir, 'result output directory')
    pattern = _GEN if result.status == 'published' else _RUN
    if not pattern.fullmatch(output.name):
        raise CacheValidationError('result status and output directory differ')
    _check_scope(scope, output)
    generation = _path(result.generation_dir, 'generation directory')
    work = _path(result.work_dir, 'work directory')
    expected_generation = (output if result.status == 'published' else
                           output.parent / ('gen-' + output.name[len('run-only-'):]))
    if (generation != expected_generation or work != generation.parent / ('work-' + generation.name)
            or type(result.store_result) is not StoreResult
            or result.store_result.generation != generation):
        raise CacheValidationError('result directories or store binding are inconsistent')
    if result.status == 'published':
        if result.store_result.decision != 'published' or result._run_reader is not None:
            raise CacheValidationError('published result does not have a published store binding')
    elif result.store_result.decision != 'bypass' or type(result._run_reader) is not _RunOnlyReader:
        raise CacheValidationError('run-only result does not have its original run reader')
    if (type(result.records) is not tuple or type(result.sample_paths) is not tuple
            or not 0 < len(result.records) <= _MAX_SAMPLES
            or len(result.records) != len(result.sample_paths)):
        raise CacheValidationError('result sample records or paths are incomplete')
    ids: list[str] = []
    names: list[str] = []
    for record, sample_path in zip(result.records, result.sample_paths):
        if (type(record) is not FinalPayload or type(record.sample_id) is not str
                or not record.sample_id.strip() or len(record.sample_id) > 4096
                or chr(0) in record.sample_id):
            raise CacheValidationError('result sample identity is invalid')
        try:
            name = _payload_name(record.sample_id)
        except UnicodeError as exc:
            raise CacheValidationError('result sample identity is not UTF-8') from exc
        if (type(record.filename) is not str or record.filename != name
                or not _SAMPLE.fullmatch(name) or _path(sample_path, 'sample path') != output / name):
            raise CacheValidationError('result sample path or record differs from its output directory')
        ids.append(record.sample_id)
        names.append(name)
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise CacheValidationError('result sample identities or names are duplicated')
    return output, tuple(names), tuple(ids)


def _layout(output: Path, names: tuple[str, ...], status: str) -> None:
    marker = 'manifest.json' if status == 'published' else 'run-only.json'
    _directory(output)
    _entries(output, set(names) | {marker})
    for name in (*names, marker):
        handle, _ = _open_regular(output / name)
        handle.close()


def _compact_binding(binding: ReaderBinding, names: tuple[str, ...]) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    if (type(binding) is not ReaderBinding or binding.samples != names
            or type(binding.records) is not tuple or len(binding.records) != len(names)
            or type(binding.execution) is not ExecutionReceipt or not _digest(binding.manifest_sha256)):
        raise CacheValidationError('published reader binding is malformed')
    target, context = binding.execution.output_dtype, binding.execution.encoder_dtype
    if (type(target) is not str or target not in _FLOATS
            or type(context) is not str or context not in _FLOATS):
        raise CacheValidationError('published reader dtypes are invalid')
    compact: list[dict[str, Any]] = []
    ids: list[str] = []
    for name, raw in zip(names, binding.records):
        item, _ = _json(raw, canonical=True)
        if (type(item) is not dict or set(item) != {'id', 'file', 'sha256', 'bytes', 'schema'}
                or type(item['id']) is not str or not item['id'].strip()
                or len(item['id']) > 4096 or chr(0) in item['id']
                or item['file'] != name or not _digest(item['sha256'])
                or type(item['bytes']) is not int or not 0 < item['bytes'] <= _MAX_FILE_BYTES):
            raise CacheValidationError('published reader record is malformed')
        if _payload_name(item['id']) != name:
            raise CacheValidationError('published reader name differs from its identity')
        ids.append(item['id'])
        compact.append({'name': name, 'sha256': item['sha256'], 'bytes': item['bytes'],
                        'target_dtype': target, 'context_dtype': context})
    if len(set(ids)) != len(ids):
        raise CacheValidationError('published reader identities are duplicated')
    return compact, tuple(ids)


def _bind_published(output: Path, names: tuple[str, ...], expected_sha: str | None = None
                    ) -> tuple[ReaderBinding, list[dict[str, Any]], tuple[str, ...]]:
    _layout(output, names, 'published')
    first_sha = _sha(_read_bytes(output / 'manifest.json', MAX_MANIFEST_BYTES))
    if expected_sha is not None and first_sha != expected_sha:
        raise CacheValidationError('published manifest changed after handoff binding')
    binding = bind_generation_reader(output, [str(output / name) for name in names])
    if (type(binding) is not ReaderBinding or binding.directory != output
            or binding.manifest_sha256 != first_sha):
        raise CacheValidationError('published manifest changed while binding')
    records, ids = _compact_binding(binding, names)
    return binding, records, ids


def _run_records(reader: _RunOnlyReader, output: Path, names: tuple[str, ...]) -> list[dict[str, Any]]:
    from arrietty.training.acestep_cache_session import _RunOnlyReader, _probe

    if (type(reader) is not _RunOnlyReader or reader.directory != output
            or type(reader.names) is not tuple or reader.names != names
            or type(reader.snapshots) is not tuple or len(reader.snapshots) != len(names)
            or type(reader.probes) is not tuple or len(reader.probes) != len(names)
            or reader.marker_sha256 != _marker_sha(names)):
        raise CacheValidationError('original run-only reader binding is malformed')
    records: list[dict[str, Any]] = []
    for name, snapshot, probe in zip(names, reader.snapshots, reader.probes):
        if (type(snapshot) is not FileSnapshot or snapshot.path != str(output / name)
                or not _digest(snapshot.sha256) or type(snapshot.bytes) is not int
                or not 0 < snapshot.bytes <= _MAX_FILE_BYTES or type(probe) is not ExecutionReceipt):
            raise CacheValidationError('original run-only snapshot or probe is malformed')
        target, context = probe.output_dtype, probe.encoder_dtype
        if (type(target) is not str or target not in _FLOATS
                or type(context) is not str or context not in _FLOATS
                or probe != _probe(target, context)):
            raise CacheValidationError('original run-only probe dtypes are malformed')
        records.append({'name': name, 'sha256': snapshot.sha256, 'bytes': snapshot.bytes,
                        'target_dtype': target, 'context_dtype': context})
    return records


def create_session_handoff(result: SessionResult, *, request_path: Path, result_path: Path,
                           run_root: Path, cache_root: Path) -> dict:
    '''Validate all actual result samples, then exclusively write a current-run sidecar.'''
    scope = _scope(result_path, request_path, run_root, cache_root)
    output, names, ids = _result_shape(result, scope)
    request = _request_binding(scope)
    if result.status == 'published':
        binding, records, bound_ids = _bind_published(output, names)
        if bound_ids != ids:
            raise CacheValidationError('published binding differs from result records')
        binding_doc = {'manifest_sha256': binding.manifest_sha256}
    else:
        reader = result._run_reader
        records = _run_records(reader, output, names)
        _layout(output, names, 'run-only')
        binding_doc = {'marker_sha256': reader.marker_sha256}

    for index in range(len(names)):
        if type(result.read_sample(index)) is not dict:
            raise CacheValidationError('result reader did not return a sample dictionary')
        if result.status == 'published':
            load_bound_reader_sample(binding, index)
    if result.status == 'published':
        _, again_records, again_ids = _bind_published(output, names, binding.manifest_sha256)
        if again_records != records or again_ids != ids:
            raise CacheValidationError('published binding changed while validating the result')
    else:
        for index in range(len(names)):
            reader.read(index)
        if _run_records(reader, output, names) != records:
            raise CacheValidationError('run-only binding changed while validating the result')
    _check_scope(scope, output)
    if _request_binding(scope) != request:
        raise CacheValidationError('request changed while validating the result')

    data = {'format': FORMAT, 'version': VERSION, 'status': result.status,
            'run_root': str(scope.run_root), 'cache_root': str(scope.cache_root),
            'request': request, 'result_path': str(scope.result), 'output_dir': str(output),
            'samples': list(names), 'num_samples': len(names), 'records': records,
            'binding': binding_doc}
    _validate_doc(data, scope)
    raw = canonical_bytes(data)
    if len(raw) > MAX_SIDECAR_BYTES:
        raise CacheValidationError('handoff exceeds its size limit')
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0))
    fd = os.open(scope.result, flags, 0o600)
    with os.fdopen(fd, 'wb') as handle:
        if handle.write(raw) != len(raw):
            raise OSError('short handoff write')
        handle.flush()
        os.fsync(handle.fileno())
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UnsafeCachePath('handoff is not a private regular file')
        _finish_read(handle, scope.result, info)
    _check_scope(scope, output)
    if _request_binding(scope) != request or _read_bytes(scope.result, MAX_SIDECAR_BYTES) != raw:
        raise CacheValidationError('request or handoff changed during writing')
    return data


def create_lookup_handoff(hit: StoreResult, *, sample_ids: tuple[str, ...],
                          manifest_sha256: str, request_path: Path, result_path: Path,
                          run_root: Path, cache_root: Path,
                          before_write: Callable[[], None]) -> dict:
    '''Bind a validated lookup result to a fresh request, not to an old handoff.'''
    scope = _scope(result_path, request_path, run_root, cache_root)
    if (type(hit) is not StoreResult or hit.decision != 'hit' or not hit.training_usable
            or not isinstance(hit.generation, Path) or not _digest(manifest_sha256)
            or not callable(before_write)):
        raise CacheValidationError('a usable lookup and its manifest binding are required')
    output = _path(hit.generation, 'lookup generation')
    if output.parent != scope.cache_root or not _GEN.fullmatch(output.name):
        raise UnsafeCachePath('lookup generation is not a direct cache child')
    _check_scope(scope, output)
    if (type(sample_ids) is not tuple or not 0 < len(sample_ids) <= _MAX_SAMPLES
            or any(type(key) is not str or not key.strip() or len(key) > 4096
                   or chr(0) in key for key in sample_ids)
            or len(set(sample_ids)) != len(sample_ids)):
        raise CacheValidationError('lookup sample identities are invalid')
    names = tuple(_payload_name(key) for key in sample_ids)
    if len(set(names)) != len(names):
        raise CacheValidationError('lookup sample names are duplicated')
    request = _request_binding(scope)
    binding, records, ids = _bind_published(output, names, manifest_sha256)
    if ids != sample_ids:
        raise CacheValidationError('lookup generation differs from the validated sample plan')
    for index in range(len(names)):
        load_bound_reader_sample(binding, index)
    _, again_records, again_ids = _bind_published(output, names, manifest_sha256)
    if again_records != records or again_ids != ids:
        raise CacheValidationError('lookup generation changed while preparing the handoff')
    before_write()
    _check_scope(scope, output)
    if _request_binding(scope) != request:
        raise CacheValidationError('request changed while preparing the lookup handoff')
    data = {'format': FORMAT, 'version': VERSION, 'status': 'published',
            'run_root': str(scope.run_root), 'cache_root': str(scope.cache_root),
            'request': request, 'result_path': str(scope.result), 'output_dir': str(output),
            'samples': list(names), 'num_samples': len(names), 'records': records,
            'binding': {'manifest_sha256': manifest_sha256}}
    _validate_doc(data, scope)
    raw = canonical_bytes(data)
    if len(raw) > MAX_SIDECAR_BYTES:
        raise CacheValidationError('handoff exceeds its size limit')
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0))
    fd = os.open(scope.result, flags, 0o600)
    with os.fdopen(fd, 'wb') as handle:
        if handle.write(raw) != len(raw):
            raise OSError('short handoff write')
        handle.flush()
        os.fsync(handle.fileno())
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UnsafeCachePath('handoff is not a private regular file')
        _finish_read(handle, scope.result, info)
    _check_scope(scope, output)
    if _request_binding(scope) != request or _read_bytes(scope.result, MAX_SIDECAR_BYTES) != raw:
        raise CacheValidationError('request or handoff changed during writing')
    return data


@dataclass(frozen=True, slots=True)
class SessionHandoffInspection:
    '''Current-request bytes only, not tensor, schema, producer or reuse verification.'''
    status: Literal['published', 'run-only']
    output_dir: Path
    num_samples: int
    _sidecar_sha256: str
    _request: dict[str, Any]


def inspect_session_handoff(result_path: Path, *, request_path: Path, run_root: Path,
                            cache_root: Path) -> SessionHandoffInspection:
    '''Inspect the sidecar and stream its bound files without decoding tensors.'''
    scope = _scope(result_path, request_path, run_root, cache_root)
    raw = _read_bytes(scope.result, MAX_SIDECAR_BYTES)
    data, _ = _json(raw, canonical=True)
    output, names = _validate_doc(data, scope)
    request = data['request']
    if _request_binding(scope) != request:
        raise CacheValidationError('request bytes differ from the handoff')

    if data['status'] == 'published':
        marker_name, key = 'manifest.json', 'manifest_sha256'
    else:
        marker_name, key = 'run-only.json', 'marker_sha256'
    marker = output / marker_name
    marker_sha = data['binding'][key]
    _layout(output, names, data['status'])
    if _sha(_read_bytes(marker, MAX_MANIFEST_BYTES)) != marker_sha:
        raise CacheValidationError('handoff marker or manifest differs from its binding')

    for name, record in zip(names, data['records']):
        path = output / name
        handle, before = _open_regular(path)
        with handle:
            if before.st_size != record['bytes']:
                raise CacheValidationError('handoff payload size differs from its record')
            digest, size = _hash_handle(handle)
            _finish_read(handle, path, before)
            if (digest != record['sha256'] or size != record['bytes']
                    or size != before.st_size):
                raise CacheValidationError('handoff payload digest or size differs from its record')

    _layout(output, names, data['status'])
    if _sha(_read_bytes(marker, MAX_MANIFEST_BYTES)) != marker_sha:
        raise CacheValidationError('handoff marker or manifest changed while inspecting')
    _check_scope(scope, output)
    if (_request_binding(scope) != request
            or _read_bytes(scope.result, MAX_SIDECAR_BYTES) != raw):
        raise CacheValidationError('request or handoff changed while inspecting')
    return SessionHandoffInspection(data['status'], output, len(names), _sha(raw), request)


@dataclass(frozen=True, slots=True)
class SessionHandoffReader:
    '''Checked samples for this request; status describes the output layout.'''
    status: str
    output_dir: Path
    _scope: _Scope
    _names: tuple[str, ...]
    _binding: ReaderBinding | _RunOnlyReader
    _sidecar_sha256: str
    _request: dict[str, Any]

    def __len__(self) -> int:
        return len(self._names)

    def _check_context(self) -> None:
        _check_scope(self._scope, self.output_dir)
        if _sha(_read_bytes(self._scope.result, MAX_SIDECAR_BYTES)) != self._sidecar_sha256:
            raise CacheValidationError('handoff changed after opening')
        if _request_binding(self._scope) != self._request:
            raise CacheValidationError('request changed after opening')

    def read_sample(self, index: int) -> dict[str, Any]:
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        self._check_context()
        if self.status == 'run-only':
            value = self._binding.read(index)
        else:
            value = load_bound_reader_sample(self._binding, index)
        self._check_context()
        return value


def open_session_handoff(result_path: Path, *, request_path: Path, run_root: Path,
                         cache_root: Path) -> SessionHandoffReader:
    '''Open and eagerly validate the sidecar and its current-run payload set.'''
    scope = _scope(result_path, request_path, run_root, cache_root)
    raw = _read_bytes(scope.result, MAX_SIDECAR_BYTES)
    data, _ = _json(raw, canonical=True)
    output, names = _validate_doc(data, scope)
    if _request_binding(scope) != data['request']:
        raise CacheValidationError('request bytes differ from the handoff')
    if data['status'] == 'published':
        binding, records, _ = _bind_published(output, names, data['binding']['manifest_sha256'])
        if records != data['records']:
            raise CacheValidationError('published records differ from the handoff')
    else:
        from arrietty.training.acestep_cache_session import _RunOnlyReader, _probe

        _layout(output, names, 'run-only')
        records = data['records']
        snapshots = tuple(FileSnapshot(str(output / name), record['sha256'], record['bytes'])
                          for name, record in zip(names, records))
        probes = tuple(_probe(record['target_dtype'], record['context_dtype']) for record in records)
        binding = _RunOnlyReader(output, names, snapshots, probes, data['binding']['marker_sha256'])
        for index in range(len(names)):
            binding.read(index)
    reader = SessionHandoffReader(data['status'], output, scope, names, binding,
                                  _sha(raw), data['request'])
    reader._check_context()
    return reader
