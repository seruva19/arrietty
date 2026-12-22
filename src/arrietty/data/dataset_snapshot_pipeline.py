'''Snapshot integration for the existing LINEAR dataset operation executor.

The executor always reads the current input CSV. The original identity CSV and
referenced inputs are store sources; the current CSV is separately bookended so
its per-run pathname never participates in the store key.
'''
from __future__ import annotations

import abc
import ast
import base64
import copy
import csv
import ctypes
import ctypes.util
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import math
import os
import platform
import re
import stat
import struct
import sys
import unicodedata
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import CodeType, ModuleType
from typing import Any, Callable

from arrietty.artifact_contracts import DatasetRef, Provenance
from arrietty.config import ConfigError, RunConfig
from arrietty.data import dataset_snapshots as store
from arrietty.data.operation_executor import (
    DatasetOperationPlan, execute_dataset_operation_plan, plan_from_preprocess_steps,
)

_MAX_INPUT = 256 * 1024 * 1024
_CHUNK = 1024 * 1024
_CONSUMED = (
    'audio_path', 'lyrics_path', 'melody_audio_path', 'vocal_audio_path',
    'accompaniment_audio_path', 'reference_audio_path', 'chosen_audio_path',
    'rejected_audio_path', 'drums_audio_path',
)
_HISTORY = frozenset({
    'original_audio_path', 'source_audio_path', 'original_source_path',
    'source_path', 'input_audio_path', 'output_audio_path',
})
# Existing validator eligibility only; this is not a training or general backend whitelist.
_VALIDATOR_BACKENDS = frozenset({
    'acestep', 'diffrhythm2', 'musicgen', 'shao', 'riffusion', 'audioldm',
    'audioldm2', 'tango', 'tango2', 'musicldm', 'stable_audio_open',
})
_BACKEND_CONFIG = {
    'audioldm': 'audio_diffusion', 'audioldm2': 'audio_diffusion',
    'tango': 'audio_diffusion', 'tango2': 'audio_diffusion',
}
_PARAMS = {
    'dataset_filter': {'include_pattern', 'exclude_pattern', 'min_examples', 'match_mode', 'match_column'},
    'captioner': {'provider', 'target_column', 'prompt_preset'},
    'dataset_profile': {'check_files', 'preview_examples'},
    'dataset_validator': {'target_backend', 'check_files', 'fail_on_error', 'validation_only'},
    'audio_resample': {'sample_rate', 'channels'},
    'silence_trim': {'threshold_db', 'padding_ms'},
    'preprocess_materialize': {'manifest_name', 'audio_subdir'},
}
_STRICT_OPERATIONS = {'group_split', 'duplicate_audit', 'batch_segment_planner', 'loudness_transform'}
_MODULES = {
    'group_split': 'group_split', 'duplicate_audit': 'duplicate_audit',
    'batch_segment_planner': 'segment_planner', 'loudness_transform': 'loudness_transform',
    'dataset_validator': 'dataset_validation',
}


class _Uncacheable(Exception):
    pass


class _BadSnapshot(Exception):
    pass


class _CancelCheckRaised(BaseException):
    def __init__(self, error: BaseException):
        self.error = error


@dataclass(frozen=True)
class _State:
    path: Path
    target: Path
    alias: tuple[int, ...]
    file: tuple[int, ...]


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _state(path: Path) -> _State:
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    alias = _stamp(path.lstat())
    target = path.resolve(strict=True)
    info = target.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('not a regular file: ' + str(path))
    if alias != _stamp(path.lstat()) or path.resolve(strict=True) != target:
        raise store.SourceChangedError('source changed while resolving: ' + str(path))
    return _State(path, target, alias, _stamp(info))


def _assert_state(expected: _State) -> None:
    try:
        actual = _state(expected.path)
    except (OSError, ValueError) as exc:
        raise store.SourceChangedError('source became unreadable: ' + str(expected.path)) from exc
    if actual != expected:
        raise store.SourceChangedError('source changed: ' + str(expected.path))


def _read(path: Path, *, data: bool = False, limit: int | None = None, check=None):
    _cancel(check)
    try:
        state = _state(path)
    except (OSError, ValueError) as exc:
        raise store.SourceChangedError('cannot read source: ' + str(path)) from exc
    if limit is not None and state.file[4] > limit:
        raise _Uncacheable('current manifest exceeds the snapshot input limit')
    digest = hashlib.sha256()
    chunks = [] if data else None
    count = 0
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0)
    try:
        fd = os.open(state.target, flags)
        try:
            stream = os.fdopen(fd, 'rb')
        except BaseException:
            os.close(fd)
            raise
        with stream:
            if _stamp(os.fstat(stream.fileno())) != state.file:
                raise store.SourceChangedError('file changed while opening: ' + str(path))
            while True:
                _cancel(check)
                block = stream.read(_CHUNK)
                if not block:
                    break
                count += len(block)
                if limit is not None and count > limit:
                    raise store.SourceChangedError('file grew while reading: ' + str(path))
                digest.update(block)
                if chunks is not None:
                    chunks.append(block)
            if _stamp(os.fstat(stream.fileno())) != state.file:
                raise store.SourceChangedError('file changed while reading: ' + str(path))
    except OSError as exc:
        raise store.SourceChangedError('cannot read source: ' + str(path)) from exc
    _assert_state(state)
    if count != state.file[4]:
        raise store.SourceChangedError('file size changed while reading: ' + str(path))
    _cancel(check)
    return state, digest.hexdigest(), count, b''.join(chunks) if chunks is not None else None


def _check_book(book: dict[str, Any], *, full: bool = True, check=None) -> None:
    _cancel(check)
    _assert_state(book['state'])
    if full:
        state, digest, _, _ = _read(book['state'].path, check=check)
        if state != book['state'] or digest != book['sha256']:
            raise store.SourceChangedError('current resolved manifest changed')
    _cancel(check)


def _cancel(check: Callable[[], bool] | None) -> None:
    if check is not None:
        value = check()
        if type(value) is not bool:
            raise TypeError('cancel_check must return a bool')
        if value:
            raise store.SnapshotCancelled('dataset snapshot cancelled')


def _forward(progress, check):
    def forward(event):
        _cancel(check)
        if progress is not None:
            progress(event)
        _cancel(check)
    return forward


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _jsonable(getattr(value, item.name)) for item in fields(value)}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _jsonable(item) for key, item in value.items()}
    raise _Uncacheable('non-JSON semantic configuration')


def _has_path(value: Any) -> bool:
    if isinstance(value, Path):
        return True
    if is_dataclass(value) and not isinstance(value, type):
        return any(_has_path(getattr(value, item.name)) for item in fields(value))
    if isinstance(value, dict):
        return any(_has_path(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_path(item) for item in value)
    return False


def _semantics(config: RunConfig, plan: DatasetOperationPlan) -> dict[str, Any]:
    dataset = config.dataset
    backend = str(config.trainer.backend)
    if dataset.tensor_dir is not None or dataset.dataset_json is not None or dataset.yue_jsonl is not None:
        raise _Uncacheable('external or tensor dataset format is not covered')

    # The executor reads these YuE2 fields even without a validator, both when
    # normalizing rows and when guarding audio transforms against stale features.
    options: dict[str, Any] = {}
    feature_columns: set[str] = set()
    if backend == 'yue2':
        columns = {
            'semantic_tokens_column': str(getattr(config.yue2, 'semantic_tokens_column', 'semantic_tokens_path')),
            'latents_column': str(getattr(config.yue2, 'latents_column', 'latents_path')),
        }
        options['yue2'] = columns
        feature_columns.update(columns.values())

    targets: set[str] = set()
    audio_path_rewritten = False
    for operation in plan.operations:
        if operation.type in _PARAMS:
            unknown = set(operation.params) - _PARAMS[operation.type]
            if unknown:
                raise _Uncacheable('unknown operation parameters: ' + operation.type)
        elif operation.type not in _STRICT_OPERATIONS:
            raise _Uncacheable('unknown operation read set: ' + operation.type)
        if operation.type in {'audio_resample', 'silence_trim', 'loudness_transform'}:
            audio_path_rewritten = True
        elif operation.type == 'dataset_filter' and audio_path_rewritten:
            column = str(operation.params.get('match_column') or '').strip().casefold()
            has_patterns = any(
                part.strip()
                for key in ('include_pattern', 'exclude_pattern')
                for part in str(operation.params.get(key) or '').replace('\n', ';').split(';')
            )
            # Full paths participate in matching, and even basenames can differ
            # when ordinary execution reserves a name already present in a run.
            if column in {'', 'audio_path'} and has_patterns:
                raise _Uncacheable(
                    'post-transform dataset filter can match a generation-dependent audio_path'
                )
        if operation.type == 'captioner':
            target = str(operation.params.get('target_column') or 'caption')
            if target in _CONSUMED or _pathish(target) or target in feature_columns:
                raise _Uncacheable('captioner writes a path column')
        if operation.type == 'batch_segment_planner' and operation.params.get('output_mode', 'observer') == 'planning_rows':
            raise _Uncacheable('planning rows require the planning-only executor')
        if operation.type == 'dataset_validator':
            target = str(operation.params.get('target_backend') or 'all')
            target = backend if target == 'connected' else target
            # In particular, an unsupported connected backend may supply an
            # external special_source even for an otherwise eligible target.
            if backend not in _VALIDATOR_BACKENDS:
                raise _Uncacheable('validator connected backend read set is not covered: ' + backend)
            if target not in _VALIDATOR_BACKENDS:
                raise _Uncacheable('validator read set is not covered: ' + target)
            targets.update((backend, target))
    if targets and dataset.audio_dir is not None:
        raise _Uncacheable('validator dataset has an external audio directory with an unknown read set')
    for target in sorted(targets):
        value = getattr(config, _BACKEND_CONFIG.get(target, target), None)
        if value is None:
            raise _Uncacheable('missing backend configuration: ' + target)
        if _has_path(value):
            raise _Uncacheable('validator backend has external path options with an unknown read set')
        options[target] = _jsonable(value)
    omitted = {'manifest_csv', 'preprocess_steps', 'snapshot_cache_dir', 'snapshot_reuse', 'snapshot_rebuild'}
    dataset_options = {
        item.name: _jsonable(getattr(dataset, item.name))
        for item in fields(dataset) if item.name not in omitted
    }
    return {
        'run_mode': str(config.run_mode), 'backend': backend,
        'model_variant': str(config.trainer.model_variant),
        'dataset_options': dataset_options, 'backend_options': options,
    }


def _csv(raw: bytes):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    names = list(reader.fieldnames or [])
    if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError('CSV headers must be nonempty and unique')
    rows = [dict(row) for row in reader]
    if any(any(not isinstance(key, str) or not isinstance(value, str) for key, value in row.items()) for row in rows):
        raise ValueError('malformed CSV row')
    return names, rows


def _pathish(name: str) -> bool:
    name = name.casefold()
    return name in {'path', 'file', 'filename', 'url', 'uri', 'parquet', 'cache', 'tensor', 'tokens', 'latents'} or name.endswith((
        '_path', '_file', '_filename', '_uri', '_url', '_cache', '_tokens', '_latents', '_embeddings',
    ))


def _references(
    book: dict[str, Any], source: Path, plan: DatasetOperationPlan, feature_columns=(), *, check=None,
) -> dict[str, Path]:
    _cancel(check)
    feature_columns = frozenset(feature_columns)
    try:
        names, rows = _csv(book['data'])
    except (UnicodeError, ValueError, csv.Error) as exc:
        raise _Uncacheable('input CSV is not a closed canonical manifest') from exc
    if 'audio_path' not in names:
        raise _Uncacheable('canonical audio_path is absent')
    validator = any(item.type == 'dataset_validator' for item in plan.operations)
    files: dict[str, Path] = {}
    seen: set[Path] = set()
    for row in rows:
        _cancel(check)
        if not row['audio_path'].strip():
            raise _Uncacheable('an input row has no audio_path')
        for column, value in row.items():
            raw = value.strip()
            if not raw:
                continue
            if column in feature_columns:
                raise _Uncacheable('YuE2 feature reference is not covered: ' + column)
            if column in _CONSUMED:
                if chr(0) in raw or '://' in raw:
                    raise _Uncacheable('nonlocal data reference in ' + column)
                path = Path(raw)
                if not path.is_absolute():
                    path = source.parent / path
                if not path.is_absolute():
                    path = Path.cwd() / path
                if not path.is_file():
                    raise _Uncacheable('missing or unsupported data reference: ' + str(path))
                if path not in seen:
                    files['asset/{:08d}'.format(len(files))] = path
                    seen.add(path)
            elif column in _HISTORY:
                if validator or not Path(raw).is_absolute():
                    raise _Uncacheable('historical path has an unknown validator or relative base')
            elif _pathish(column):
                raise _Uncacheable('unhandled reference column: ' + column)
    return files


def _function_hash(function: Any) -> str:
    # co_code is the public immutable instruction stream; marshal additionally
    # serializes reference and intern bookkeeping that can change on execution.
    def token(value: Any) -> Any:
        kind = type(value)
        if value is None:
            return ['none']
        if value is Ellipsis:
            return ['ellipsis']
        if value is NotImplemented:
            return ['not-implemented']
        if kind is bool:
            return ['bool', value]
        if kind is int:
            return ['int', hex(value)]
        if kind is float:
            return ['float', struct.pack('!d', value).hex()]
        if kind is complex:
            return ['complex', struct.pack('!dd', value.real, value.imag).hex()]
        if kind is str:
            return ['str', value]
        if kind is bytes:
            return ['bytes', value.hex()]
        if kind is tuple:
            return ['tuple', [token(item) for item in value]]
        if kind is frozenset:
            items = [token(item) for item in value]
            items.sort(key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=True, separators=(',', ':')))
            return ['frozenset', items]
        if kind is slice:
            return ['slice', token(value.start), token(value.stop), token(value.step)]
        if kind is CodeType:
            return ['code', {
                'name': value.co_name,
                'qualname': getattr(value, 'co_qualname', value.co_name),
                'filename': value.co_filename,
                'firstlineno': value.co_firstlineno,
                'linetable': getattr(value, 'co_linetable', b'').hex(),
                'bytecode': value.co_code.hex(),
                'constants': token(value.co_consts),
                'names': list(value.co_names),
                'varnames': list(value.co_varnames),
                'freevars': list(value.co_freevars),
                'cellvars': list(value.co_cellvars),
                'argcount': value.co_argcount,
                'posonlyargcount': value.co_posonlyargcount,
                'kwonlyargcount': value.co_kwonlyargcount,
                'nlocals': value.co_nlocals,
                'stacksize': value.co_stacksize,
                'flags': value.co_flags,
                'exceptiontable': getattr(value, 'co_exceptiontable', b'').hex(),
            }]
        raise _Uncacheable('unsupported code constant type')

    encoded = json.dumps(
        token(function if isinstance(function, CodeType) else function.__code__),
        sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False,
    ).encode('ascii')
    return hashlib.sha256(encoded).hexdigest()


def _live_tokens(plan: DatasetOperationPlan) -> dict[str, str]:
    names = {'arrietty.data.pipeline', 'arrietty.data.operation_executor',
             'arrietty.data.dataset_snapshots', __name__}
    names.update('arrietty.data.' + _MODULES[item.type] for item in plan.operations if item.type in _MODULES)
    result = {}
    for module_name in sorted(names):
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise _Uncacheable('cannot bind implementation module: ' + module_name) from exc
        for name, obj in sorted(vars(module).items()):
            special = module_name == 'arrietty.data.pipeline' and name == '_process_audio'
            if special and not inspect.isfunction(obj):
                wrapped = getattr(obj, '_mock_wraps', None) or getattr(obj, 'side_effect', None)
                if not inspect.isfunction(wrapped):
                    raise _Uncacheable('audio transform callable has an unknown implementation')
                result[module_name + ':' + name] = type(obj).__module__ + '.' + type(obj).__qualname__ + ':' + _function_hash(wrapped)
            elif inspect.isfunction(obj) and (obj.__module__ == module_name or special):
                result[module_name + ':' + name] = _function_hash(obj)
            elif inspect.isclass(obj) and obj.__module__ == module_name:
                for member_name, member in sorted(vars(obj).items()):
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if inspect.isfunction(member):
                        result[module_name + ':' + name + '.' + member_name] = _function_hash(member)
    return result


def _implementation_tokens(plan: DatasetOperationPlan, *, check=None):
    _cancel(check)
    root = Path(__file__).resolve().parents[1]
    paths = []
    def onerror(error):
        raise error
    try:
        for directory, subdirs, names in os.walk(root, followlinks=False, onerror=onerror):
            _cancel(check)
            base = Path(directory)
            if any((base / name).is_symlink() for name in subdirs):
                raise _Uncacheable('symlinked implementation directory has an unknown closure')
            paths.extend(base / name for name in names if name.endswith('.py'))
    except OSError as exc:
        raise _Uncacheable('cannot enumerate implementation sources') from exc
    if not paths or not (root / 'data' / 'operation_executor.py').is_file():
        raise _Uncacheable('implementation sources are unavailable')
    files = {'code/' + path.relative_to(root).as_posix(): path for path in sorted(paths)}
    digests = {name: _read(path, check=check)[1] for name, path in files.items()}
    live = _live_tokens(plan)
    _cancel(check)
    return {'files': digests, 'live': live}, files


def _package_version(value: Any) -> tuple[int, int, int]:
    if type(value) is not str or len(value) > 128 or 'unknown' in value.casefold():
        raise _Uncacheable('dependency version is unknown')
    match = re.fullmatch(
        r'([0-9]+)[.]([0-9]+)[.]([0-9]+)(?:[A-Za-z0-9.+_-]*[A-Za-z0-9])?',
        value, flags=re.ASCII,
    )
    if match is None:
        raise _Uncacheable('dependency version is unknown')
    parts = tuple(int(match.group(index)) for index in (1, 2, 3))
    if parts == (0, 0, 0):
        raise _Uncacheable('dependency version is unknown')
    return parts


def _matching_versions(installed: Any, runtime: Any) -> None:
    if _package_version(installed) != _package_version(runtime):
        raise _Uncacheable('installed and runtime versions disagree')
    installed_public, _, installed_local = installed.partition('+')
    runtime_public, _, runtime_local = runtime.partition('+')
    if (installed_public.casefold() != runtime_public.casefold()
            or (installed_local and runtime_local
                and installed_local.casefold() != runtime_local.casefold())):
        raise _Uncacheable('installed and runtime versions disagree')


def _known_native_text(value: Any) -> str:
    if (type(value) is not str or not value or len(value) > 256
            or value != value.strip() or not value.isprintable()
            or not any(character in '0123456789' for character in value)
            or 'unknown' in value.casefold() or 'unavailable' in value.casefold()):
        raise _Uncacheable('native library version is unknown')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise _Uncacheable('native library version is not UTF-8') from exc
    return value


def _ffmpeg_tokens(raw: Any, *, codec: bool) -> dict[str, Any]:
    required = {'libavfilter', 'libavutil', 'libavcodec', 'libavformat'}
    known = required | {
        'libavdevice', 'libavresample', 'libpostproc', 'libswresample', 'libswscale',
    }
    if type(raw) is not dict or any(type(key) is not str for key in raw):
        raise _Uncacheable('FFmpeg version schema is unknown')
    if (not required.issubset(raw) or set(raw) - (known | {'ffmpeg_version'})
            or (codec and 'ffmpeg_version' not in raw)):
        raise _Uncacheable('FFmpeg native versions are incomplete or unknown')
    result = {}
    for name in sorted(raw):
        value = raw[name]
        if name == 'ffmpeg_version':
            result[name] = _known_native_text(value)
        else:
            if (type(value) not in (list, tuple) or len(value) != 3
                    or any(type(part) is not int or part < 0 or part > 2147483647 for part in value)
                    or value[0] == 0):
                raise _Uncacheable('FFmpeg native version is unknown: ' + name)
            result[name] = list(value)
    return result


def _legacy_torchaudio_tokens(module: Any) -> dict[str, Any]:
    backends = list(module.list_audio_backends())
    if (not backends or any(type(item) is not str or item not in {
            'ffmpeg', 'sox', 'sox_io', 'soundfile',
    } for item in backends) or len(set(backends)) != len(backends)):
        raise _Uncacheable('legacy torchaudio backend list is unknown')
    token: dict[str, Any] = {'backends': backends}
    if 'ffmpeg' in backends:
        versions = importlib.import_module('torchaudio.utils.ffmpeg_utils').get_versions()
        token['ffmpeg'] = _ffmpeg_tokens(versions, codec=False)
    if any(item.startswith('sox') for item in backends):
        library = ctypes.util.find_library('sox')
        if not library:
            raise _Uncacheable('libsox is unavailable')
        function = ctypes.CDLL(library).sox_version
        function.restype = ctypes.c_char_p
        version = function()
        if not version:
            raise _Uncacheable('libsox version is unavailable')
        token['sox_version'] = _known_native_text(version.decode('ascii'))
    return token


def _installed_audio_module(name: str, top: str, distribution: Any, records: dict[str, Any]):
    '''Read an installed audio source and bind it to its distribution record.'''
    if name in records:
        record = records[name]
        if sys.modules.get(name) is not record['module']:
            raise _Uncacheable('dependency module binding changed: ' + name)
        return record
    if name != top and not name.startswith(top + '.'):
        raise _Uncacheable('dependency module has an unknown owner: ' + name)
    try:
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            raise _Uncacheable('dependency module origin is unknown: ' + name)
        module = importlib.import_module(name)
        module_spec = getattr(module, '__spec__', None)
        if (not isinstance(module, ModuleType) or sys.modules.get(name) is not module
                or getattr(module, '__name__', None) != name or module_spec is None
                or module_spec.name != name or not module_spec.origin):
            raise _Uncacheable('dependency module binding is unknown: ' + name)
        origin = Path(spec.origin).resolve(strict=True)
        if (Path(module_spec.origin).resolve(strict=True) != origin
                or Path(module.__file__).resolve(strict=True) != origin):
            raise _Uncacheable('dependency module is shadowed: ' + name)
        root = Path(distribution.locate_file('')).resolve(strict=True)
        package = (root / top).resolve(strict=True)
        if root not in package.parents or package not in origin.parents:
            raise _Uncacheable('dependency module is outside its installed package: ' + name)
        relative = origin.relative_to(root).as_posix()
        entries = distribution.files
        if entries is None:
            raise _Uncacheable('installed dependency file list is unavailable: ' + top)
        entry = next((item for item in entries if item.as_posix() == relative), None)
        if entry is None or entry.hash is None or entry.hash.mode != 'sha256' or entry.size is None:
            raise _Uncacheable('installed dependency source evidence is unavailable: ' + name)
        _, digest, size, source = _read(origin, data=True, limit=16 * 1024 * 1024)
        recorded = base64.urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b'=').decode('ascii')
        if size != entry.size or recorded != entry.hash.value:
            raise _Uncacheable('installed dependency source differs from its record: ' + name)
        str(origin).encode('utf-8')
        record = {
            'module': module, 'origin': origin, 'source': source, 'sha256': digest,
            'compiled': {}, 'tree': None,
        }
        records[name] = record
        return record
    except _Uncacheable:
        raise
    except Exception as exc:
        raise _Uncacheable('cannot verify installed dependency module: ' + name) from exc


def _binding_json(value: Any) -> Any:
    try:
        return _jsonable(value)
    except _Uncacheable:
        if isinstance(value, (tuple, list)):
            return [_binding_json(item) for item in value]
        if isinstance(value, dict) and all(type(key) is str for key in value):
            return {key: _binding_json(item) for key, item in value.items()}
        torch = importlib.import_module('torch')
        if type(value) is torch.device:
            return {'torch.device': str(value)}
        if type(value) is torch.dtype:
            return {'torch.dtype': str(value)}
        raise


def _installed_function(record: dict[str, Any], function: Any, *, owner=None) -> dict[str, Any]:
    '''Match a live audio function to code compiled from its recorded source.'''
    module = record['module']
    if (not inspect.isfunction(function) or function.__module__ != module.__name__
            or function.__globals__ is not vars(module)):
        raise _Uncacheable('dependency callable has an unknown owner')
    code = function.__code__
    if Path(code.co_filename).resolve(strict=True) != record['origin']:
        raise _Uncacheable('dependency callable has a shadowed code origin')
    if code.co_freevars:
        if (owner is None or code.co_freevars != ('__class__',)
                or function.__closure__ is None or len(function.__closure__) != 1
                or function.__closure__[0].cell_contents is not owner):
            raise _Uncacheable('dependency callable has unknown closure state')
    elif function.__closure__ is not None:
        raise _Uncacheable('dependency callable has unknown closure state')
    filename = code.co_filename
    if filename not in record['compiled']:
        record['compiled'][filename] = compile(
            record['source'], filename, 'exec', dont_inherit=True,
        )
    scope = record['compiled'][filename]
    if owner is not None:
        classes = [item for item in scope.co_consts
                   if isinstance(item, CodeType) and item.co_name == owner.__name__]
        if len(classes) != 1:
            raise _Uncacheable('dependency class source is unknown')
        scope = classes[0]
    candidates = [item for item in scope.co_consts
                  if isinstance(item, CodeType) and item.co_name == code.co_name]
    digest = _function_hash(function)
    if not any(_function_hash(item) == digest for item in candidates):
        raise _Uncacheable('dependency callable differs from installed source')
    return {
        'module': module.__name__, 'code_sha256': digest,
        'defaults': _binding_json(function.__defaults__),
        'kwdefaults': _binding_json(function.__kwdefaults__),
    }


def _codec_operator(value: Any, *, expected: str | None = None):
    '''Accept only a canonical registered TorchCodec default overload or packet.'''
    torch = importlib.import_module('torch')
    ops = importlib.import_module('torch._ops')
    if torch.ops is not ops.ops:
        raise _Uncacheable('TorchCodec operator namespace is shadowed')
    namespace = torch.ops.torchcodec_ns
    if not isinstance(namespace, ops._OpNamespace) or namespace.name != 'torchcodec_ns':
        raise _Uncacheable('TorchCodec operator namespace is shadowed')
    packet = value if isinstance(value, ops.OpOverloadPacket) else None
    if packet is not None:
        if list(packet.overloads()) != ['default']:
            raise _Uncacheable('TorchCodec operator overloads are unknown')
        overload = packet.default
    elif isinstance(value, ops.OpOverload):
        overload = value
    else:
        raise _Uncacheable('TorchCodec backend callable is unknown')
    if not isinstance(overload, ops.OpOverload):
        raise _Uncacheable('TorchCodec operator overload is unknown')
    name = overload._schema.name
    if (type(name) is not str
            or re.fullmatch(r'torchcodec_ns::[A-Za-z_][A-Za-z_0-9]*', name, flags=re.ASCII) is None):
        raise _Uncacheable('TorchCodec operator owner is unknown')
    short_name = name.split('::', 1)[1]
    if expected is not None and short_name != expected:
        raise _Uncacheable('TorchCodec operator does not match its binding')
    try:
        canonical = getattr(namespace, short_name)
    except (AttributeError, RuntimeError) as exc:
        raise _Uncacheable('TorchCodec registered operator is unavailable') from exc
    if (not isinstance(canonical, ops.OpOverloadPacket)
            or list(canonical.overloads()) != ['default']
            or (packet is not None and packet is not canonical)
            or canonical.default is not overload):
        raise _Uncacheable('TorchCodec operator binding is shadowed')
    return overload


def _codec_operator_binding(value: Any, *, expected: str | None) -> dict[str, str]:
    overload = _codec_operator(value, expected=expected)
    ops = importlib.import_module('torch._ops')
    return {
        'operator': overload._schema.name, 'overload': 'default',
        'binding': 'packet' if isinstance(value, ops.OpOverloadPacket) else 'overload',
    }


def _codec_tree(record):
    if record['tree'] is None:
        record['tree'] = ast.parse(record['source'], filename=str(record['origin']))
    return record['tree']


def _codec_import_target(module, statement):
    if statement.level:
        return importlib.util.resolve_name(
            '.' * statement.level + (statement.module or ''), module.__package__,
        )
    return statement.module or ''


def _codec_attributes(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ()
    return (node.id, *reversed(parts))


def _codec_op_expression(node):
    if isinstance(node, ast.Call):
        if (_codec_attributes(node.func) != ('torch', '_dynamo', 'disallow_in_graph')
                or len(node.args) != 1 or node.keywords):
            return None
        node = node.args[0]
    parts = _codec_attributes(node)
    if len(parts) == 5 and parts[:3] == ('torch', 'ops', 'torchcodec_ns') and parts[4] == 'default':
        return parts[3]
    return None


def _codec_mentions_op(node):
    return any(
        _codec_attributes(part)[:3] == ('torch', 'ops', 'torchcodec_ns')
        for part in ast.walk(node) if isinstance(part, ast.Attribute)
    )


def _codec_target_binds(target, name):
    return any(
        isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store) and part.id == name
        for part in ast.walk(target)
    )


def _codec_source_op(record, name, distribution, records, active=None):
    '''Resolve only recorded ops assignments and explicit TorchCodec re-exports.'''
    module = record['module']
    if type(name) is not str or not name.isidentifier():
        raise _Uncacheable('TorchCodec source binding name is unknown')
    if active is None:
        active = set()
    key = (module.__name__, name)
    if key in active:
        raise _Uncacheable('TorchCodec source import cycle is unknown')
    active.add(key)
    try:
        matches = []
        for statement in _codec_tree(record).body:
            if isinstance(statement, ast.ImportFrom):
                for alias in statement.names:
                    if alias.name == '*':
                        target = _codec_import_target(module, statement)
                        if target == 'torchcodec' or target.startswith('torchcodec.'):
                            raise _Uncacheable('wildcard TorchCodec import has an unknown binding')
                    elif (alias.asname or alias.name) == name:
                        matches.append((statement, alias))
            elif isinstance(statement, ast.Import):
                for alias in statement.names:
                    if (alias.asname or alias.name.split('.')[0]) == name:
                        matches.append((statement, alias))
            elif isinstance(statement, ast.Assign):
                if any(_codec_target_binds(target, name) for target in statement.targets):
                    matches.append((statement, None))
            elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
                if _codec_target_binds(statement.target, name):
                    matches.append((statement, None))
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if statement.name == name:
                    matches.append((statement, None))
        if not matches:
            return None
        if len(matches) != 1:
            raise _Uncacheable('TorchCodec source binding is ambiguous: ' + name)
        statement, alias = matches[0]
        if isinstance(statement, ast.ImportFrom):
            target = _codec_import_target(module, statement)
            if target != 'torchcodec' and not target.startswith('torchcodec.'):
                return None
            value = vars(module).get(name)
            if target == module.__name__ and alias.name == name and isinstance(value, ModuleType):
                return None
            upstream = _installed_audio_module(target, 'torchcodec', distribution, records)
            missing = object()
            value = vars(module).get(name, missing)
            imported = vars(upstream['module']).get(alias.name, missing)
            if value is missing or imported is missing or value is not imported:
                raise _Uncacheable('TorchCodec imported backend binding is shadowed')
            return _codec_source_op(upstream, alias.name, distribution, records, active)
        if not isinstance(statement, ast.Assign):
            return None
        expected = _codec_op_expression(statement.value)
        if expected is None:
            if _codec_mentions_op(statement.value):
                raise _Uncacheable('TorchCodec native source binding is unknown')
            return None
        if (module.__name__ != 'torchcodec._core.ops' or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)
                or statement.targets[0].id != name):
            raise _Uncacheable('TorchCodec native source binding is unknown')
        if vars(module).get('torch') is not importlib.import_module('torch'):
            raise _Uncacheable('TorchCodec torch binding is shadowed')
        value = vars(module).get(name)
        overload = _codec_operator(value, expected=expected)
        if value is not overload:
            raise _Uncacheable('TorchCodec native binding differs from its recorded source')
        return expected
    finally:
        active.remove(key)


def _code_names(code):
    result = set(code.co_names)
    for item in code.co_consts:
        if isinstance(item, CodeType):
            result.update(_code_names(item))
    return result


def _codec_reference(value, label, referenced, distribution, records, bindings, seen, *, source=None):
    if source is not None:
        source_record, source_name = source
        native_name = _codec_source_op(source_record, source_name, distribution, records)
        if native_name is not None:
            if vars(source_record['module']).get(source_name) is not value:
                raise _Uncacheable('TorchCodec native source binding changed')
            bindings[label] = _codec_operator_binding(value, expected=native_name)
            return
    if inspect.isfunction(value):
        name = value.__module__
        if type(name) is not str or not (name == 'torchcodec' or name.startswith('torchcodec.')):
            raise _Uncacheable('TorchCodec callable has an unknown owner')
        record = _installed_audio_module(name, 'torchcodec', distribution, records)
        if vars(record['module']).get(value.__name__) is not value:
            raise _Uncacheable('TorchCodec callable binding is shadowed')
        key = 'function:' + name + ':' + value.__name__
        bindings[label] = {'function': key}
        if key not in seen:
            seen.add(key)
            bindings[key] = _installed_function(record, value)
            _codec_imports(record, _code_names(value.__code__), distribution, records, bindings, seen)
    elif isinstance(value, ModuleType):
        name = value.__name__
        record = _installed_audio_module(name, 'torchcodec', distribution, records)
        if record['module'] is not value:
            raise _Uncacheable('TorchCodec module binding is shadowed')
        bindings[label] = {'module': name}
        for attribute in sorted(referenced.intersection(vars(value))):
            member = vars(value)[attribute]
            native_name = _codec_source_op(record, attribute, distribution, records)
            if native_name is not None or inspect.isfunction(member) or (callable(member) and not inspect.isclass(member)):
                _codec_reference(member, label + '.' + attribute, referenced,
                                 distribution, records, bindings, seen, source=(record, attribute))
    elif inspect.isclass(value):
        name = value.__module__
        if type(name) is not str or not (name == 'torchcodec' or name.startswith('torchcodec.')):
            raise _Uncacheable('TorchCodec class has an unknown owner')
        record = _installed_audio_module(name, 'torchcodec', distribution, records)
        if vars(record['module']).get(value.__name__) is not value:
            raise _Uncacheable('TorchCodec class binding is shadowed')
        bindings[label] = {'class': name + ':' + value.__name__}
    elif callable(value):
        raise _Uncacheable('TorchCodec native operator source binding is unknown')
    else:
        bindings[label] = {'value': _binding_json(value)}


def _codec_imports(record, referenced, distribution, records, bindings, seen):
    '''Check imports and same-module helpers used by the supported audio path.'''
    module = record['module']
    if ('torch' in referenced and 'torch' in vars(module)
            and vars(module)['torch'] is not importlib.import_module('torch')):
        raise _Uncacheable('TorchCodec torch binding is shadowed')
    if (module.__name__ == 'torchcodec._core._metadata' and 'json' in referenced
            and vars(module).get('json') is not json):
        raise _Uncacheable('TorchCodec metadata JSON binding is shadowed')
    missing = object()
    for statement in _codec_tree(record).body:
        if isinstance(statement, ast.ImportFrom):
            target = _codec_import_target(module, statement)
            if target != 'torchcodec' and not target.startswith('torchcodec.'):
                continue
            for alias in statement.names:
                if alias.name == '*':
                    raise _Uncacheable('wildcard TorchCodec import has an unknown binding')
                bound = alias.asname or alias.name
                if bound not in referenced:
                    continue
                imported_record = _installed_audio_module(target, 'torchcodec', distribution, records)
                value = vars(imported_record['module']).get(alias.name, missing)
                if value is missing or vars(module).get(bound, missing) is not value:
                    raise _Uncacheable('TorchCodec imported backend binding is shadowed')
                _codec_reference(value, 'import:' + module.__name__ + ':' + bound, referenced,
                                 distribution, records, bindings, seen,
                                 source=(imported_record, alias.name))
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name != 'torchcodec' and not alias.name.startswith('torchcodec.'):
                    continue
                bound = alias.asname or alias.name.split('.')[0]
                if bound not in referenced:
                    continue
                target = alias.name if alias.asname else alias.name.split('.')[0]
                imported = _installed_audio_module(target, 'torchcodec', distribution, records)['module']
                if vars(module).get(bound, missing) is not imported:
                    raise _Uncacheable('TorchCodec imported module binding is shadowed')
                _codec_reference(imported, 'import:' + module.__name__ + ':' + bound, referenced,
                                 distribution, records, bindings, seen)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name in referenced:
            name = statement.name
            value = vars(module).get(name, missing)
            if (not inspect.isfunction(value) or value.__module__ != module.__name__
                    or value.__name__ != name or value.__code__.co_name != name):
                raise _Uncacheable('TorchCodec local callable binding is shadowed')
            _codec_reference(value, 'local:' + module.__name__ + ':' + name, referenced,
                             distribution, records, bindings, seen, source=(record, name))
        elif isinstance(statement, ast.ClassDef) and statement.name in referenced:
            name = statement.name
            value = vars(module).get(name, missing)
            if not inspect.isclass(value) or value.__module__ != module.__name__ or value.__name__ != name:
                raise _Uncacheable('TorchCodec local class binding is shadowed')
            _codec_reference(value, 'local:' + module.__name__ + ':' + name, referenced,
                             distribution, records, bindings, seen, source=(record, name))
        elif module.__name__ == 'torchcodec._core.ops' and isinstance(statement, ast.Assign):
            for target in statement.targets:
                if not isinstance(target, ast.Name) or target.id not in referenced:
                    continue
                name = target.id
                if _codec_source_op(record, name, distribution, records) is not None:
                    value = vars(module).get(name, missing)
                    _codec_reference(value, 'local:' + module.__name__ + ':' + name, referenced,
                                     distribution, records, bindings, seen, source=(record, name))


def _codec_class(hook, subpackage, symbol, distribution, records, bindings, seen):
    package_name = 'torchcodec.' + subpackage
    package = _installed_audio_module(package_name, 'torchcodec', distribution, records)['module']
    codec = records['torchcodec']['module']
    if vars(codec).get(subpackage) is not package:
        raise _Uncacheable('TorchCodec package binding is shadowed')
    cls = vars(package).get(symbol)
    if (not inspect.isclass(cls) or cls.__name__ != symbol or type(cls) not in (type, abc.ABCMeta)
            or not (cls.__module__ == package_name or cls.__module__.startswith(package_name + '.'))):
        raise _Uncacheable('TorchCodec audio class has an unknown owner')
    classes = []
    class_records = {}
    for base in cls.__mro__:
        if base in (object, abc.ABC):
            continue
        name = base.__module__
        if type(name) is not str or not name.startswith('torchcodec.'):
            raise _Uncacheable('TorchCodec audio class has an unknown base')
        record = _installed_audio_module(name, 'torchcodec', distribution, records)
        if vars(record['module']).get(base.__name__) is not base:
            raise _Uncacheable('TorchCodec audio class is shadowed')
        classes.append(base)
        class_records[base] = record
    members = {}
    for base in classes:
        for name, member in vars(base).items():
            members.setdefault(name, (base, member))
    direct = {
        name for name in _code_names(hook.__code__) if name in members
        and (inspect.isfunction(members[name][1])
             or isinstance(members[name][1], (staticmethod, classmethod, property)))
    }
    if not direct or '__init__' not in members:
        raise _Uncacheable('TorchCodec audio methods are unknown')
    pending = direct | {'__init__'}
    pending.update(name for name in ('__new__', '__getattribute__', '__getattr__', '__call__')
                   if name in members)
    visited = set()
    while pending:
        name = min(pending)
        pending.remove(name)
        if name in visited:
            continue
        visited.add(name)
        owner, member = members[name]
        if isinstance(member, property):
            functions = [(part, function) for part, function in (
                ('get', member.fget), ('set', member.fset), ('delete', member.fdel),
            ) if function is not None]
        elif isinstance(member, (staticmethod, classmethod)):
            functions = [('call', member.__func__)]
        elif inspect.isfunction(member):
            functions = [('call', member)]
        else:
            if name == '__init__' or name.startswith('__'):
                raise _Uncacheable('TorchCodec audio method is unknown')
            bindings['class:' + owner.__module__ + ':' + owner.__name__ + '.' + name] = {
                'value': _binding_json(member),
            }
            continue
        if not functions:
            raise _Uncacheable('TorchCodec audio method is unknown')
        for part, function in functions:
            key = 'class:' + owner.__module__ + ':' + owner.__name__ + '.' + name + '.' + part
            bindings[key] = _installed_function(class_records[owner], function, owner=owner)
            referenced = _code_names(function.__code__)
            pending.update(item for item in referenced if item in members and item not in visited)
            _codec_imports(class_records[owner], referenced, distribution, records, bindings, seen)


def _codec_native_versions(getter, owner):
    '''Compare the installed JSON getter with its actual registered operator.'''
    op_name = '_get_json_ffmpeg_library_versions'
    if (not isinstance(owner, ModuleType) or not inspect.isfunction(getter)
            or vars(owner).get('get_ffmpeg_library_versions') is not getter
            or getter.__globals__ is not vars(owner)
            or set(getter.__code__.co_names) != {op_name, 'json', 'loads'}
            or vars(owner).get('json') is not json):
        raise _Uncacheable('TorchCodec native version hook is unknown or shadowed')
    bound = vars(owner).get(op_name)
    overload = _codec_operator(bound, expected=op_name)
    if overload._schema.arguments:
        raise _Uncacheable('TorchCodec native version operator is unknown')
    raw = overload()
    if type(raw) is not str:
        raise _Uncacheable('TorchCodec native version result is unknown')
    native = json.loads(raw)
    reported = getter()
    if _jsonable(native) != _jsonable(reported):
        raise _Uncacheable('TorchCodec native version results disagree')
    if vars(owner).get(op_name) is not bound or vars(owner).get('json') is not json:
        raise _Uncacheable('TorchCodec native version binding changed')
    return reported


def _modern_torchaudio_tokens(module: Any, distribution: Any):
    records: dict[str, Any] = {}
    audio = _installed_audio_module('torchaudio', 'torchaudio', distribution, records)
    hook_record = _installed_audio_module('torchaudio._torchcodec', 'torchaudio', distribution, records)
    hook_module = hook_record['module']
    if audio['module'] is not module or vars(module).get('_torchcodec') is not hook_module:
        raise _Uncacheable('torchaudio TorchCodec module binding is shadowed')
    bindings: dict[str, Any] = {}
    hooks = {}
    for wrapper_name, hook_name, subpackage, symbol in (
        ('load', 'load_with_torchcodec', 'decoders', 'AudioDecoder'),
        ('save', 'save_with_torchcodec', 'encoders', 'AudioEncoder'),
    ):
        wrapper = vars(module).get(wrapper_name)
        hook = vars(hook_module).get(hook_name)
        if (not inspect.isfunction(wrapper) or not inspect.isfunction(hook)
                or vars(module).get(hook_name) is not hook
                or hook_name not in wrapper.__code__.co_names
                or not {'torchcodec.' + subpackage, symbol}.issubset(hook.__code__.co_names)):
            raise _Uncacheable('torchaudio I/O does not have the supported TorchCodec binding')
        bindings['torchaudio:' + wrapper_name] = _installed_function(audio, wrapper)
        bindings['torchaudio._torchcodec:' + hook_name] = _installed_function(hook_record, hook)
        hooks[subpackage] = hook
    codec_distribution = importlib.metadata.distribution('torchcodec')
    codec_record = _installed_audio_module('torchcodec', 'torchcodec', codec_distribution, records)
    codec = codec_record['module']
    runtime_version = vars(codec).get('__version__')
    _matching_versions(codec_distribution.version, runtime_version)
    seen = set()
    _codec_class(hooks['decoders'], 'decoders', 'AudioDecoder', codec_distribution, records, bindings, seen)
    _codec_class(hooks['encoders'], 'encoders', 'AudioEncoder', codec_distribution, records, bindings, seen)
    core_record = _installed_audio_module('torchcodec._core', 'torchcodec', codec_distribution, records)
    core = core_record['module']
    if vars(codec).get('_core') is not core:
        raise _Uncacheable('TorchCodec core binding is shadowed')
    getter = vars(core).get('get_ffmpeg_library_versions')
    owner_name = getattr(getter, '__module__', None)
    if (not inspect.isfunction(getter) or type(owner_name) is not str
            or not (owner_name == 'torchcodec._core' or owner_name.startswith('torchcodec._core.'))):
        raise _Uncacheable('TorchCodec native version hook has an unknown owner')
    owner_record = _installed_audio_module(owner_name, 'torchcodec', codec_distribution, records)
    owner = owner_record['module']
    if vars(owner).get('get_ffmpeg_library_versions') is not getter:
        raise _Uncacheable('TorchCodec native version hook is shadowed')
    bindings['torchcodec:ffmpeg_version_hook'] = _installed_function(owner_record, getter)
    op_name = '_get_json_ffmpeg_library_versions'
    if _codec_source_op(owner_record, op_name, codec_distribution, records) != op_name:
        raise _Uncacheable('TorchCodec native version source binding is unknown')
    bound = vars(owner).get(op_name)
    bindings['torchcodec:ffmpeg_version_operator'] = _codec_operator_binding(bound, expected=op_name)
    versions = _ffmpeg_tokens(_codec_native_versions(getter, owner), codec=True)
    if vars(owner).get(op_name) is not bound:
        raise _Uncacheable('TorchCodec native version binding changed')
    codec_token = {
        'distribution_version': codec_distribution.version, 'runtime_version': runtime_version,
        'origin': str(codec_record['origin']), 'ffmpeg_versions': versions,
        'sources': {name: {'origin': str(record['origin']), 'sha256': record['sha256']}
                    for name, record in sorted(records.items())},
    }
    json.dumps({'codec': codec_token, 'bindings': bindings}, sort_keys=True,
               ensure_ascii=False, allow_nan=False).encode('utf-8')
    return {'backends': ['torchcodec'], 'torchcodec_bindings': bindings}, codec_token


def _dependency_tokens(plan: DatasetOperationPlan) -> dict[str, Any]:
    kinds = {item.type for item in plan.operations}
    needed: set[str] = set()
    if kinds & {'audio_resample', 'silence_trim'}:
        needed.update(('torch', 'torchaudio', 'soundfile'))
    if kinds & {'duplicate_audit', 'loudness_transform', 'dataset_validator'}:
        needed.add('soundfile')
    if 'loudness_transform' in kinds:
        needed.update(('numpy', 'scipy', 'pyloudnorm'))
    if any(item.type == 'duplicate_audit' and item.params.get('method', 'exact_source_and_pcm') == 'exact_source_and_pcm' for item in plan.operations):
        needed.add('numpy')
    if any(item.type == 'batch_segment_planner' and item.params.get('duration_mode', 'metadata_only') == 'metadata_or_probe' for item in plan.operations):
        needed.add('soundfile')
    result: dict[str, Any] = {
        'python': sys.version, 'implementation': sys.implementation.name,
        'platform': platform.platform(), 'machine': platform.machine(),
        'libc': list(platform.libc_ver()), 'unicode': unicodedata.unidata_version,
        'environment': {name: os.environ.get(name) for name in (
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORIO_USE_FFMPEG_VERSION',
            'TORCHAUDIO_USE_BACKEND_DISPATCHER', 'PYTHONHASHSEED', 'LANG', 'LC_ALL',
        )},
    }
    for name in sorted(needed):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError) as exc:
            raise _Uncacheable('unknown dependency binding: ' + name) from exc
        if spec is None:
            if name == 'torchaudio':
                raise _Uncacheable('effective torchaudio backend versions are unknown: torchaudio is absent')
            result[name] = {'state': 'absent'}
            continue
        try:
            distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise _Uncacheable('dependency has no distribution version: ' + name) from exc
        if not spec.origin:
            raise _Uncacheable('dependency origin is unknown: ' + name)
        origin = Path(spec.origin).resolve()
        root = Path(distribution.locate_file('')).resolve()
        if origin != root and root not in origin.parents:
            raise _Uncacheable('dependency is shadowed or has an unknown editable origin: ' + name)
        token: dict[str, Any] = {'distribution_version': distribution.version, 'origin': str(origin)}
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            if name == 'torchaudio':
                raise _Uncacheable('effective torchaudio backend versions are unknown: torchaudio cannot load') from exc
            token['load_error'] = type(exc).__name__ + ': ' + str(exc)
        else:
            actual_file = getattr(module, '__file__', None)
            if actual_file is None or Path(actual_file).resolve() != origin:
                raise _Uncacheable('effective dependency differs from its origin: ' + name)
            if getattr(module, '__version__', None) is not None:
                token['runtime_version'] = str(module.__version__)
            if name == 'soundfile':
                version = getattr(module, '__libsndfile_version__', None)
                if not isinstance(version, str) or not version:
                    raise _Uncacheable('effective libsndfile version is unknown')
                token['libsndfile_version'] = version
            if name == 'torch':
                token['threads'] = int(module.get_num_threads())
                token['interop_threads'] = int(module.get_num_interop_threads())
                token['build'] = str(module.__config__.show())
            if name == 'torchaudio':
                try:
                    runtime_version = getattr(module, '__version__', None)
                    _matching_versions(distribution.version, runtime_version)
                    major, minor, _ = _package_version(runtime_version)
                    if major == 2 and minor >= 9:
                        backend, codec = _modern_torchaudio_tokens(module, distribution)
                        token.update(backend)
                        result['torchcodec'] = codec
                    elif (major, minor) < (2, 9):
                        token.update(_legacy_torchaudio_tokens(module))
                    else:
                        raise _Uncacheable('unsupported torchaudio version')
                except _Uncacheable as exc:
                    raise _Uncacheable('effective torchaudio backend versions are unknown: ' + str(exc)) from exc
                except Exception as exc:
                    raise _Uncacheable('effective torchaudio backend versions are unknown') from exc
        result[name] = token
    return result


def _overlap(first: Path, second: Path) -> bool:
    first, second = first.resolve(), second.resolve()
    return first == second or first in second.parents or second in first.parents


def _copy_reference(raw: str, base: Path, directory: Path, generation: Path, allowed: set[Path], *, check=None):
    _cancel(check)
    path = Path(raw.strip())
    if not path.is_absolute():
        path = base / path
    state, digest, size, _ = _read(path, check=check)
    if state.target not in allowed and generation not in state.target.parents:
        raise store.SnapshotError('executor produced an unbound external data reference: ' + str(path))
    identity = hashlib.sha256(str(state.path).encode('utf-8')).hexdigest()
    destination = directory / 'assets' / digest / identity / state.path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _, actual, actual_size, _ = _read(destination, check=check)
        if actual != digest or actual_size != size:
            raise store.SnapshotError('snapshot asset collision')
        _assert_state(state)
        _cancel(check)
        return destination, digest, size
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0)
    copied = hashlib.sha256()
    count = 0
    try:
        fd = os.open(state.target, flags)
        with os.fdopen(fd, 'rb') as source, destination.open('xb') as output:
            if _stamp(os.fstat(source.fileno())) != state.file:
                raise store.SourceChangedError('data changed before freezing: ' + str(path))
            while True:
                _cancel(check)
                block = source.read(_CHUNK)
                if not block:
                    break
                output.write(block)
                copied.update(block)
                count += len(block)
            if _stamp(os.fstat(source.fileno())) != state.file:
                raise store.SourceChangedError('data changed while freezing: ' + str(path))
    except OSError as exc:
        raise store.SourceChangedError('cannot freeze data: ' + str(path)) from exc
    _assert_state(state)
    if count != size or copied.hexdigest() != digest:
        raise store.SourceChangedError('data changed while freezing: ' + str(path))
    _cancel(check)
    return destination, digest, size


def _snapshot_directory(generation: Path) -> Path:
    number = 0
    while True:
        name = 'dataset-snapshot' if not number else 'dataset-snapshot-' + str(number)
        path = generation / name
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def _freeze(generation: Path, source: Path, identity: Path, book: dict[str, Any], report: dict[str, Any], allowed: set[Path], *, check=None) -> Path:
    _cancel(check)
    report_path = Path(report['report_path'])
    operation_path = Path(report['output_manifest'])
    if generation not in report_path.parents or generation not in operation_path.parents:
        raise store.SnapshotError('executor artifacts are outside the generation')
    _, report_digest, _, _ = _read(report_path, check=check)
    _, operation_digest, _, operation_bytes = _read(operation_path, data=True, check=check)
    if report['materialized_manifest_ref']['digest'] != operation_digest:
        raise store.SnapshotError('executor manifest digest does not match its report')
    if report['input_manifest_ref']['digest'] != book['sha256']:
        raise store.SourceChangedError('executor read a different current manifest')
    try:
        names, old_rows = _csv(operation_bytes)
    except (ValueError, UnicodeError, csv.Error) as exc:
        raise store.SnapshotError('executor output is not a canonical CSV') from exc
    directory = _snapshot_directory(generation)
    evidence = directory / 'execution-input.csv'
    with evidence.open('xb') as handle:
        data = memoryview(book['data'])
        for offset in range(0, len(data), _CHUNK):
            _cancel(check)
            block = data[offset:offset + _CHUNK]
            if handle.write(block) != len(block):
                raise store.SnapshotError('short snapshot input evidence write')
        _cancel(check)
    rows = []
    references = []
    for position, original in enumerate(old_rows, start=2):
        _cancel(check)
        row = dict(original)
        for column in _CONSUMED:
            _cancel(check)
            value = original.get(column, '')
            if not value.strip():
                continue
            destination, digest, size = _copy_reference(
                value, source.parent, directory, generation, allowed, check=check,
            )
            row[column] = str(destination)
            references.append({
                'row': position, 'id': original.get('id', ''), 'column': column,
                'from': value, 'to': str(destination), 'sha256': digest, 'size': size,
            })
        rows.append(row)
    manifest = directory / 'manifest.csv'
    with manifest.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for row in rows:
            _cancel(check)
            writer.writerow(row)
    digest = _read(manifest, check=check)[1]
    final_ref = DatasetRef(
        path=str(manifest), artifact_id='snapshot-' + generation.name,
        manifest_format='csv', example_count=len(rows), digest=digest,
        digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(operation_path), transform='dataset_snapshot_freeze', extra={
            'execution_manifest_sha256': operation_digest, 'execution_report_sha256': report_digest,
            'original_identity_manifest': str(identity.resolve()),
            'lineage_id': report['operation_lineage']['output_lineage_id'],
            'digest_scope': 'Manifest CSV bytes; the snapshot inventory separately verifies owned payloads.',
        }),
    ).to_dict()
    envelope = {
        'kind': 'dataset_pipeline_snapshot', 'version': 1,
        'original_identity_manifest': str(identity.resolve()),
        'execution_input_manifest': str(source), 'execution_input_sha256': book['sha256'],
        'execution_input_evidence': str(evidence),
        'execution_report_ref': {'path': str(report_path), 'sha256': report_digest},
        'operation_manifest_ref': report['materialized_manifest_ref'],
        'snapshot_manifest_ref': final_ref, 'operation_lineage': report['operation_lineage'],
        'consumed_columns': list(_CONSUMED), 'reference_map': references,
    }
    _cancel(check)
    with (directory / 'envelope.json').open('x', encoding='utf-8') as handle:
        encoder = json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False)
        for part in encoder.iterencode(envelope):
            _cancel(check)
            handle.write(part)
    _cancel(check)
    return manifest


def _inside(raw: str, generation: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute() or generation not in path.parents or path.resolve(strict=True) != path or not path.is_file():
        raise _BadSnapshot('snapshot reference is not a generation-owned file')
    return path


def _inspect(manifest: Path, generation: Path, input_sha: str, *, check=None):
    _cancel(check)
    try:
        envelope_path = _inside(str(manifest.parent / 'envelope.json'), generation)
        envelope = json.loads(_read(envelope_path, data=True, check=check)[3].decode('utf-8'))
        if envelope['kind'] != 'dataset_pipeline_snapshot' or envelope['version'] != 1:
            raise _BadSnapshot('unsupported pipeline snapshot envelope')
        report_ref = envelope['execution_report_ref']
        report_path = _inside(report_ref['path'], generation)
        _, report_sha, _, report_bytes = _read(report_path, data=True, check=check)
        if report_sha != report_ref['sha256']:
            raise _BadSnapshot('execution report digest mismatch')
        report = json.loads(report_bytes.decode('utf-8'))
        operation_ref = envelope['operation_manifest_ref']
        operation_path = _inside(operation_ref['path'], generation)
        _, operation_sha, _, operation_bytes = _read(operation_path, data=True, check=check)
        if (operation_sha != operation_ref['digest'] or report['materialized_manifest_ref'] != operation_ref
                or report['output_manifest'] != str(operation_path) or report['report_path'] != str(report_path)
                or report['operation_lineage'] != envelope['operation_lineage']):
            raise _BadSnapshot('execution artifacts or lineage disagree')
        evidence = _inside(envelope['execution_input_evidence'], generation)
        _, evidence_sha, _, evidence_bytes = _read(evidence, data=True, check=check)
        if (evidence_sha != input_sha or envelope['execution_input_sha256'] != input_sha
                or report['input_manifest_ref']['digest'] != input_sha
                or report['input_manifest'] != envelope['execution_input_manifest']):
            raise _BadSnapshot('execution input evidence disagrees')
        if report['input_examples'] != len(_csv(evidence_bytes)[1]):
            raise _BadSnapshot('input example count disagrees')
        if report['planning_only'] or report['training_prohibited'] or report['planned_region_rows']:
            raise _BadSnapshot('planning rows cannot be used for training')
        if type(report['validation_only']) is not bool:
            raise _BadSnapshot('invalid validation-only flag')
        final_ref = envelope['snapshot_manifest_ref']
        if DatasetRef.from_dict(final_ref).validate().status != 'valid':
            raise _BadSnapshot('invalid snapshot DatasetRef')
        if final_ref['path'] != str(manifest) or _read(manifest, check=check)[1] != final_ref['digest']:
            raise _BadSnapshot('snapshot manifest digest mismatch')
        old_names, old_rows = _csv(operation_bytes)
        new_names, new_rows = _csv(_read(manifest, data=True, check=check)[3])
        if old_names != new_names or len(old_rows) != len(new_rows) or report['output_examples'] != len(new_rows):
            raise _BadSnapshot('snapshot row structure differs from execution')
        if envelope['consumed_columns'] != list(_CONSUMED):
            raise _BadSnapshot('snapshot consumed-column contract differs')
        mapping = {}
        for item in envelope['reference_map']:
            _cancel(check)
            key = (item['row'], item['column'])
            if key in mapping:
                raise _BadSnapshot('duplicate snapshot reference mapping')
            mapping[key] = item
        for position, (old, new) in enumerate(zip(old_rows, new_rows), start=2):
            _cancel(check)
            for column in old_names:
                _cancel(check)
                value = old[column]
                if column in _CONSUMED and value.strip():
                    item = mapping.pop((position, column))
                    asset = _inside(new[column], generation)
                    _, digest, size, _ = _read(asset, check=check)
                    if (item['id'] != old.get('id', '') or item['from'] != value or item['to'] != new[column]
                            or item['sha256'] != digest or item['size'] != size
                            or asset.name != Path(value.strip()).name):
                        raise _BadSnapshot('snapshot reference mapping disagrees')
                elif value != new[column]:
                    raise _BadSnapshot('snapshot changed non-consumed metadata')
        if mapping:
            raise _BadSnapshot('unexpected snapshot reference mapping')
        _cancel(check)
        return envelope, report
    except _BadSnapshot:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, csv.Error, store.SourceChangedError) as exc:
        raise _BadSnapshot('invalid or changed pipeline snapshot: ' + str(exc)) from exc


def _inventory(result: store.SnapshotResult, *, check=None) -> None:
    _cancel(check)
    try:
        generation = result.generation_dir
        _, _, _, raw = _read(generation / 'snapshot.json', data=True, check=check)
        marker = json.loads(raw.decode('utf-8'))
        record = {key: value for key, value in marker.items() if key != 'record_sha256'}
        encoded = json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
        if (marker['record_sha256'] != result.receipt.record_sha256
                or hashlib.sha256(encoded).hexdigest() != result.receipt.record_sha256
                or marker['snapshot_id'] != result.snapshot_id):
            raise _BadSnapshot('snapshot marker changed')
        actual = {}
        def onerror(error):
            raise error
        for directory, subdirs, files in os.walk(generation, followlinks=False, onerror=onerror):
            _cancel(check)
            base = Path(directory)
            for name in subdirs:
                _cancel(check)
                path = base / name
                if not stat.S_ISDIR(path.lstat().st_mode):
                    raise _BadSnapshot('non-directory snapshot payload')
                actual[path.relative_to(generation).as_posix()] = ('dir', None, None)
            for name in files:
                _cancel(check)
                path = base / name
                if base == generation and name == 'snapshot.json':
                    continue
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise _BadSnapshot('nonregular or linked snapshot payload')
                _, digest, size, _ = _read(path, check=check)
                actual[path.relative_to(generation).as_posix()] = ('file', size, digest)
        expected = {item.path: (item.kind, item.size, item.sha256) for item in result.receipt.payloads}
        if actual != expected:
            raise _BadSnapshot('snapshot payload inventory changed')
        _cancel(check)
    except _BadSnapshot:
        raise
    except (OSError, ValueError, TypeError, KeyError, store.SourceChangedError) as exc:
        raise _BadSnapshot('snapshot payload became unreadable: ' + str(exc)) from exc


def _remove_current(record) -> None:
    if record is None:
        return
    path, device, inode = record
    try:
        info = path.lstat()
        if (info.st_dev, info.st_ino) == (device, inode):
            path.unlink()
    except FileNotFoundError:
        pass


def _write_current(run_dir: Path, report: dict[str, Any]):
    run_dir.mkdir(parents=True, exist_ok=True)
    number = 0
    while True:
        name = 'dataset.pipeline.snapshot.json' if not number else 'dataset.pipeline.snapshot-' + str(number) + '.json'
        path = run_dir / name
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
            break
        except FileExistsError:
            number += 1
    info = os.fstat(fd)
    record = (path, info.st_dev, info.st_ino)
    try:
        report['report_path'] = str(path)
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        _remove_current(record)
        raise
    return record


def _fresh(config: RunConfig, run_dir: Path, plan: DatasetOperationPlan, book, reason: str, progress, check):
    _cancel(check)
    working = copy.deepcopy(config)
    execution = execute_dataset_operation_plan(working, run_dir, plan, progress_callback=_forward(progress, check))
    if book is not None:
        _check_book(book, check=check)
    _cancel(check)
    prior = {'path': execution['report_path'], 'sha256': _read(Path(execution['report_path']), check=check)[1]}
    report = copy.deepcopy(execution)
    report['kind'] = 'dataset_pipeline_run'
    report['prior_report_ref'] = prior
    report['snapshot'] = {'status': 'uncacheable', 'hit': False, 'id': None, 'snapshot_id': None, 'reason': reason}
    written = None
    try:
        written = _write_current(run_dir, report)
        _cancel(check)
        if book is not None:
            _check_book(book, check=check)
        _cancel(check)
        config.dataset.manifest_csv = working.dataset.manifest_csv
        return report
    except BaseException:
        _remove_current(written)
        raise


def _current_report(result, envelope, previous, source, identity, book, plan, reason):
    final_ref = envelope['snapshot_manifest_ref']
    input_ref = DatasetRef(
        path=str(source), manifest_format='csv', example_count=previous['input_examples'],
        digest=book['sha256'], digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(identity), extra={'digest_scope': 'Current input CSV bytes only.'}),
    ).to_dict()
    report = {
        'kind': 'dataset_pipeline_snapshot_run', 'version': 1,
        'input_manifest': str(source), 'input_manifest_ref': input_ref,
        'input_examples': previous['input_examples'], 'output_examples': previous['output_examples'],
        'output_manifest': str(result.manifest_csv), 'prepared_manifest_ref': final_ref,
        'materialized_manifest_ref': final_ref, 'snapshot_manifest_ref': final_ref,
        'validation_only': previous['validation_only'], 'planning_only': False,
        'training_prohibited': False, 'planned_region_rows': False,
        'audio_materialized': 0 if result.hit else previous['audio_materialized'],
        'audio_outputs_written': 0 if result.hit else previous['audio_outputs_written'],
        'operation_plan': plan.to_dict(),
        'operation_lineage': None if result.hit else copy.deepcopy(previous['operation_lineage']),
        'prior_report_ref': envelope['execution_report_ref'],
        'snapshot': {
            'status': 'hit' if result.hit else 'miss', 'hit': result.hit,
            'id': result.snapshot_id, 'snapshot_id': result.snapshot_id, 'reason': reason,
            'recipe_key': result.receipt.recipe_key, 'generation_dir': str(result.generation_dir),
            'envelope_path': str(result.manifest_csv.parent / 'envelope.json'),
            'execution_performed': not result.hit,
        },
    }
    for name in (
        'steps', 'execution_order', 'operation_progress', 'filter_previews', 'split_manifests',
        'duplicate_audits', 'loudness_transforms', 'batch_segment_plans', 'profiles',
        'validations', 'validation_inputs', 'audio_lineage',
    ):
        report[name] = [] if result.hit else copy.deepcopy(previous[name])
    return report


def _materialize(config, run_dir, plan, identity_manifest, progress, check):
    dataset = config.dataset
    if not isinstance(dataset.snapshot_cache_dir, Path):
        raise ConfigError('dataset.snapshot_cache_dir must be a path')
    if type(dataset.snapshot_reuse) is not bool or type(dataset.snapshot_rebuild) is not bool:
        raise ConfigError('dataset snapshot controls must be booleans')
    if progress is not None and not callable(progress):
        raise TypeError('progress_callback must be callable or None')
    if check is not None and not callable(check):
        raise TypeError('cancel_check must be callable or None')
    root = dataset.snapshot_cache_dir.resolve()
    model_cache = config.trainer.precompute_cache_dir
    model_flags = (config.trainer.precompute_vae_latents, config.trainer.precompute_conditioning_embeddings)
    run_dir = Path(run_dir).resolve()
    if run_dir == root or root in run_dir.parents:
        raise ConfigError('run directory must be outside the snapshot store')
    source = dataset.manifest_csv
    if identity_manifest is not None and not isinstance(identity_manifest, (str, Path)):
        raise TypeError('identity_manifest must be a path or None')
    identity = Path(identity_manifest) if identity_manifest is not None else source
    _cancel(check)
    if not isinstance(source, Path) or not source.is_file() or not isinstance(identity, Path) or not identity.is_file():
        return _fresh(config, run_dir, plan, None, 'input or identity manifest is unavailable', progress, check)
    book = None
    try:
        state, digest, _, data = _read(source, data=True, limit=_MAX_INPUT, check=check)
        book = {'state': state, 'sha256': digest, 'data': data}
        if _overlap(root, model_cache):
            raise _Uncacheable('snapshot store overlaps the model precompute cache')
        policy = _semantics(config, plan)
        features = policy['backend_options'].get('yue2', {}) if policy['backend'] == 'yue2' else {}
        assets = _references(book, source, plan, features.values(), check=check)
        code, code_files = _implementation_tokens(plan, check=check)
        dependencies = _dependency_tokens(plan)
        files = {'original_manifest': identity, **assets, **code_files}
        try:
            states = {name: _state(path) for name, path in files.items()}
        except (OSError, ValueError) as exc:
            raise _Uncacheable('a source binding is unavailable') from exc
        topology = {}
        if any(item.type == 'duplicate_audit' for item in plan.operations):
            for name in assets:
                info = states[name].file
                if not info[1]:
                    raise _Uncacheable('physical source identity is unavailable for duplicate audit')
                topology[name] = [info[0], info[1], info[3]]
        recipe = {
            'kind': 'dataset_pipeline_snapshot_recipe', 'version': 1,
            'original_manifest': str(states['original_manifest'].target),
            'resolved_manifest_sha256': book['sha256'], 'operation_plan': plan.to_dict(),
            'semantic_policy': policy, 'implementation': code, 'dependencies': dependencies,
            'physical_source_topology': topology,
        }
    except _Uncacheable as exc:
        return _fresh(config, run_dir, plan, book, str(exc), progress, check)
    _cancel(check)
    controls = (dataset.snapshot_cache_dir, dataset.snapshot_reuse, dataset.snapshot_rebuild)
    plan_data = plan.to_dict()
    allowed = {states[name].target for name in assets}
    phase = {'critical': False, 'generation': None, 'manifest': None}

    def verify():
        _check_book(book, check=check)
        for expected in states.values():
            _cancel(check)
            _assert_state(expected)
        if (config.dataset.manifest_csv != source or
                (dataset.snapshot_cache_dir, dataset.snapshot_reuse, dataset.snapshot_rebuild) != controls):
            raise store.SourceChangedError('dataset snapshot configuration changed during materialization')
        if (config.trainer.precompute_cache_dir != model_cache
                or (config.trainer.precompute_vae_latents,
                    config.trainer.precompute_conditioning_embeddings) != model_flags
                or _overlap(root, model_cache)):
            raise store.SourceChangedError('model precompute cache or controls changed or overlap the snapshot store')
        try:
            if (plan_from_preprocess_steps(dataset.preprocess_steps).to_dict() != plan_data
                    or _semantics(config, plan) != policy or _dependency_tokens(plan) != dependencies
                    or _live_tokens(plan) != code['live']):
                raise _Uncacheable('policy, code or dependency binding changed')
        except Exception as exc:
            raise store.SourceChangedError('dataset snapshot recipe changed during materialization') from exc
        _cancel(check)

    def verify_code():
        if {name: _read(path, check=check)[1] for name, path in code_files.items()} != code['files']:
            raise store.SourceChangedError('implementation sources changed during materialization')
        _cancel(check)

    def guard():
        _cancel(check)
        if phase['critical']:
            _check_book(book, full=False)
        return False

    def stage(name):
        if name == 'materializing':
            phase['critical'] = False
        if name in {'publishing', 'validating_hit'}:
            phase['critical'] = True
        if progress is not None:
            progress({'event': 'snapshot_stage', 'stage': name})
        if name in {'materializing', 'inventory', 'publishing', 'validating_hit'}:
            verify()
        if name in {'materializing', 'validating_hit'}:
            verify_code()
        if name == 'publishing':
            try:
                _inspect(phase['manifest'], phase['generation'], book['sha256'], check=check)
            except _BadSnapshot as exc:
                raise store.SnapshotError('cannot publish inconsistent snapshot: ' + str(exc)) from exc

    def build(generation):
        working = copy.deepcopy(config)
        report = execute_dataset_operation_plan(working, generation, plan, progress_callback=_forward(progress, check))
        verify()
        manifest = _freeze(generation, source, identity, book, report, allowed, check=check)
        verify()
        phase['generation'], phase['manifest'] = generation, manifest
        return manifest

    def get(*, force=False):
        return store.get_or_materialize(
            root, recipe, files, build, reuse=False if force else controls[1],
            rebuild=True if force else controls[2], cancel_check=guard, progress_callback=stage,
        )

    result = get()
    forced_reason = None
    while True:
        verify()
        try:
            _inventory(result, check=check)
            envelope, previous = _inspect(result.manifest_csv, result.generation_dir, book['sha256'], check=check)
            break
        except _BadSnapshot as exc:
            if not result.hit or forced_reason is not None:
                raise store.SnapshotError('snapshot failed post-publication verification: ' + str(exc)) from exc
            phase['critical'] = False
            result = get(force=True)
            forced_reason = 'corrupt'
    report = _current_report(result, envelope, previous, source, identity, book, plan, forced_reason or result.reason)
    written = None
    try:
        written = _write_current(run_dir, report)
        _cancel(check)
        verify()
        _inventory(result, check=check)
        _cancel(check)
        config.dataset.manifest_csv = result.manifest_csv
        return report
    except BaseException:
        _remove_current(written)
        raise


def materialize_pipeline_snapshot(
    config: RunConfig, run_dir: Path, plan: DatasetOperationPlan, *,
    identity_manifest: Path | str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    original = config.dataset.manifest_csv
    check = cancel_check
    if cancel_check is not None and callable(cancel_check):
        # Validators classify several exception types as corruption. Preserve
        # caller control exceptions until cleanup has completed instead.
        def protected_check():
            try:
                _cancel(cancel_check)
            except BaseException as error:
                raise _CancelCheckRaised(error) from None
            return False
        check = protected_check
    try:
        return _materialize(config, run_dir, plan, identity_manifest, progress_callback, check)
    except _CancelCheckRaised as signal:
        config.dataset.manifest_csv = original
        raise signal.error.with_traceback(signal.error.__traceback__) from None
    except BaseException:
        config.dataset.manifest_csv = original
        raise
