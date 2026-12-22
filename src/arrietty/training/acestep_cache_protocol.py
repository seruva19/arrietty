'''Strict, owned current-run request for the A1 session handoff.

This protocol does not authorize lookup or attest loaded model state. The run
and cache roots must be protected from concurrent hostile writers, as in A1.
'''
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

from arrietty.cache_integrity import canonical_bytes

if TYPE_CHECKING:
    from arrietty.training.acestep_cache_handoff import SessionHandoffInspection, SessionHandoffReader

FORMAT = 'arrietty.acestep.host-request'
VERSION = 2
SEED = 0
CHUNK = 720000
OVERLAP = 96000


@dataclass(frozen=True, slots=True)
class HandoffPaths:
    run_root: Path
    cache_root: Path
    request_path: Path
    result_path: Path

    def argv(self) -> list[str]:
        return ['--arrietty-cache-request', str(self.request_path),
                '--arrietty-cache-result', str(self.result_path),
                '--arrietty-cache-run-root', str(self.run_root),
                '--arrietty-cache-root', str(self.cache_root)]


@dataclass(frozen=True, slots=True)
class PreprocessSpec:
    audio_dir: str | None
    output_dir: str
    checkpoint_dir: str
    variant: str
    max_duration: float
    dataset_json: str
    device: str
    precision: str
    seed: int
    chunk: int
    overlap: int
    reuse: bool
    rebuild: bool


@dataclass(frozen=True, slots=True)
class CacheRequest:
    paths: HandoffPaths
    nonce: str
    preprocess: PreprocessSpec
    sha256: str


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _absolute(value: str | os.PathLike[str], label: str) -> Path:
    from arrietty.training.acestep_cache_handoff import _path
    path = Path(value).expanduser()
    if '..' in path.parts:
        raise ValueError(label + ' must not contain parent traversal')
    return _path(os.path.abspath(path), label)


def paths_from_values(*, request_path: str | Path, result_path: str | Path,
                      run_root: str | Path, cache_root: str | Path) -> HandoffPaths:
    from arrietty.training.acestep_cache_handoff import _path, _scope
    scope = _scope(_path(result_path, 'result path'), _path(request_path, 'request path'),
                   _path(run_root, 'run root'), _path(cache_root, 'cache root'))
    return HandoffPaths(scope.run_root, scope.cache_root, scope.request, scope.result)


def _decode(data: Any, paths: HandoffPaths, digest: str) -> CacheRequest:
    from arrietty.training.acestep_cache_handoff import _inside, _path
    from arrietty.training.acestep_cache_pipeline import CacheValidationError, UnsafeCachePath

    fields = {'format', 'version', 'nonce', 'run_root', 'cache_root', 'request_path', 'result_path', 'preprocess'}
    if type(data) is not dict or set(data) != fields:
        raise CacheValidationError('request fields are missing or unexpected')
    if (data['format'] != FORMAT or type(data['version']) is not int or data['version'] != VERSION):
        raise CacheValidationError('unsupported request format or version')
    nonce = data['nonce']
    if type(nonce) is not str or re.fullmatch(r'[0-9a-f]{32}', nonce) is None:
        raise CacheValidationError('invalid request nonce')
    directory = paths.run_root / ('.acestep-handoff-' + nonce)
    if paths.request_path != directory / 'request.json' or paths.result_path != directory / 'result.json':
        raise UnsafeCachePath('request paths do not match the owned nonce directory')
    for name, expected in (('run_root', paths.run_root), ('cache_root', paths.cache_root),
                           ('request_path', paths.request_path), ('result_path', paths.result_path)):
        if type(data[name]) is not str or data[name] != str(expected):
            raise CacheValidationError('request ' + name + ' differs from the supplied scope')
    p = data['preprocess']
    names = {'audio_dir', 'output_dir', 'checkpoint_dir', 'variant', 'max_duration',
             'dataset_json', 'device', 'precision', 'seed', 'chunk', 'overlap',
             'reuse', 'rebuild'}
    if type(p) is not dict or set(p) != names:
        raise CacheValidationError('preprocessing request fields are missing or unexpected')
    if type(p['output_dir']) is not str or p['output_dir'] != str(paths.cache_root):
        raise CacheValidationError('preprocessing output differs from the cache root')
    for name in ('dataset_json', 'checkpoint_dir'):
        if type(p[name]) is not str:
            raise CacheValidationError(name + ' must be a path string')
        _path(p[name], name)
    if not _inside(_path(p['dataset_json'], 'dataset JSON'), paths.run_root):
        raise UnsafeCachePath('managed dataset JSON must be inside the owned run')
    if p['audio_dir'] is not None:
        if type(p['audio_dir']) is not str:
            raise CacheValidationError('audio_dir must be a path string or null')
        _path(p['audio_dir'], 'audio directory')
    for name in ('variant', 'device', 'precision'):
        value = p[name]
        if type(value) is not str or not value.strip() or len(value) > 4096 or chr(0) in value:
            raise CacheValidationError('invalid preprocessing ' + name)
    duration = p['max_duration']
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise CacheValidationError('invalid maximum duration')
    if (type(p['seed']) is not int or not -(2**63) <= p['seed'] < 2**63
            or type(p['chunk']) is not int or type(p['overlap']) is not int
            or p['overlap'] < 0 or p['chunk'] <= 2 * p['overlap']):
        raise CacheValidationError('invalid sampling controls')
    if type(p['reuse']) is not bool or type(p['rebuild']) is not bool:
        raise CacheValidationError('reuse and rebuild must be booleans')
    spec = PreprocessSpec(p['audio_dir'], p['output_dir'], p['checkpoint_dir'], p['variant'],
                          float(duration), p['dataset_json'], p['device'], p['precision'],
                          p['seed'], p['chunk'], p['overlap'], p['reuse'], p['rebuild'])
    return CacheRequest(paths, nonce, spec, digest)


def load_host_request(paths: HandoffPaths) -> CacheRequest:
    from arrietty.training.acestep_cache_handoff import MAX_REQUEST_BYTES, _json, _read_bytes
    checked = paths_from_values(request_path=paths.request_path, result_path=paths.result_path,
                                run_root=paths.run_root, cache_root=paths.cache_root)
    raw = _read_bytes(checked.request_path, MAX_REQUEST_BYTES)
    data, _ = _json(raw, canonical=True)
    return _decode(data, checked, _sha(raw))


def create_host_request(*, run_root: str | os.PathLike[str], cache_root: str | os.PathLike[str],
                        dataset_json: str | os.PathLike[str], audio_dir: str | os.PathLike[str] | None,
                        checkpoint_dir: str | os.PathLike[str], variant: str, max_duration: float,
                        device: str, precision: str, reuse: bool = True,
                        rebuild: bool = False) -> CacheRequest:
    from arrietty.training.acestep_cache_handoff import MAX_REQUEST_BYTES
    from arrietty.training.acestep_cache_pipeline import UnsafeCachePath, _directory

    run = _absolute(run_root, 'run root')
    cache = _absolute(cache_root, 'cache root')
    dataset = _absolute(dataset_json, 'dataset JSON')
    checkpoint = _absolute(checkpoint_dir, 'checkpoint directory')
    audio = None if audio_dir is None else str(_absolute(audio_dir, 'audio directory'))
    if run == Path(run.anchor) or cache == Path(cache.anchor) or run == cache:
        raise UnsafeCachePath('invalid owned run or cache root')
    _directory(run)
    info = os.lstat(run)
    geteuid = getattr(os, 'geteuid', None)
    if callable(geteuid) and hasattr(info, 'st_uid') and info.st_uid != geteuid():
        raise UnsafeCachePath('run root is not owned by the effective user')
    _directory(cache, create=True)
    for _ in range(16):
        nonce = uuid4().hex
        directory = run / ('.acestep-handoff-' + nonce)
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError('could not allocate a unique handoff directory')
    paths = paths_from_values(request_path=directory / 'request.json', result_path=directory / 'result.json',
                              run_root=run, cache_root=cache)
    data = {
        'format': FORMAT, 'version': VERSION, 'nonce': nonce,
        'run_root': str(run), 'cache_root': str(cache),
        'request_path': str(paths.request_path), 'result_path': str(paths.result_path),
        'preprocess': {'audio_dir': audio, 'output_dir': str(cache), 'checkpoint_dir': str(checkpoint),
                       'variant': variant, 'max_duration': max_duration, 'dataset_json': str(dataset),
                       'device': device, 'precision': precision, 'seed': SEED, 'chunk': CHUNK,
                       'overlap': OVERLAP, 'reuse': reuse, 'rebuild': rebuild},
    }
    _decode(data, paths, '')
    raw = canonical_bytes(data)
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError('request exceeds its size limit')
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(paths.request_path, flags, 0o600)
    with os.fdopen(fd, 'wb') as handle:
        if handle.write(raw) != len(raw):
            raise OSError('short request write')
        handle.flush()
        os.fsync(handle.fileno())
    # The result does not exist yet: A1 creates it with O_EXCL inside this
    # exclusively allocated directory, outside all payload directories.
    return load_host_request(paths)


def _current_handoff(request: CacheRequest, opener: Callable[..., Any]) -> Any:
    from arrietty.training.acestep_cache_handoff import MAX_SIDECAR_BYTES, _json, _path, _read_bytes
    from arrietty.training.acestep_cache_pipeline import CacheValidationError, UnsafeCachePath

    if load_host_request(request.paths) != request:
        raise CacheValidationError('current request changed')
    raw = _read_bytes(request.paths.result_path, MAX_SIDECAR_BYTES)
    data, _ = _json(raw, canonical=True)
    if type(data) is not dict or type(data.get('output_dir')) is not str:
        raise CacheValidationError('handoff output path is missing')
    output = _path(data['output_dir'], 'handoff output')
    if output.parent != request.paths.cache_root:
        raise UnsafeCachePath('handoff output is not a direct child of the requested cache root')
    handoff = opener(request.paths.result_path, request_path=request.paths.request_path,
                     run_root=request.paths.run_root, cache_root=request.paths.cache_root)
    if (handoff.output_dir != output or handoff._sidecar_sha256 != _sha(raw)
            or handoff._request.get('sha256') != request.sha256
            or load_host_request(request.paths) != request):
        raise CacheValidationError('request or handoff changed while opening')
    return handoff


def inspect_current_handoff(request: CacheRequest) -> SessionHandoffInspection:
    '''Check current-request bytes only; training must still open the checked reader.'''
    from arrietty.training.acestep_cache_handoff import inspect_session_handoff
    return _current_handoff(request, inspect_session_handoff)


def open_current_handoff(request: CacheRequest) -> SessionHandoffReader:
    '''Open the full tensor- and schema-checked reader in the backend environment.'''
    from arrietty.training.acestep_cache_handoff import open_session_handoff
    return _current_handoff(request, open_session_handoff)
