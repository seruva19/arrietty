'''Immutable-generation dataset snapshot storage, independent of executor integration.

The caller supplies a root separate from any model tensor cache, a finite JSON
recipe containing every relevant policy, code and dependency version token,
and every source file whose bytes affect the result. This module does not infer
transformation closure. Source paths are canonicalized; source symlink aliases
are allowed and bookended, while generation symlinks are forbidden.

The materializer receives a newly allocated absolute generation directory. It
must finish all writes before returning an absolute Path inside that directory
or a relative Path/string identifying the manifest. Absolute references written
into the CSV remain valid because the directory is never renamed. The caller
must ensure CSV references and dependencies are either generation-owned or
included among the source bindings. The store treats CSV content as opaque.

Generation payloads must be regular, singly linked files and directories; root
names snapshot.json and .snapshot.json.pending are reserved. Consumers and
callbacks must treat published generations as read-only. Hashes and stamps
check cooperative writers, not an OS sandbox: transient changes with restored
stamps, malicious marker forgery, or subsequent mutation cannot be prevented.
The marker checksum is not an authentication signature. Sources are only read;
callback changes to them are detected but never undone by the store.

cancel_check must return a bool; true raises SnapshotCancelled. Cancellation is
cooperative, with the final check immediately before atomic marker publication.
A request arriving after publication does not undo it. progress_callback gets
an advisory stage string and must not mutate the generation. Exceptions from
callbacks propagate. Failed generations and failed pending files are retained.
Successful pending control links may be removed after publication.

The filesystem must support same-filesystem hard links for atomic no-overwrite
publication. The manifest limit is 256 MiB and the control limit is 512 MiB;
there is no separate file-count cap. Atomic visibility is not a guarantee of
crash durability for callback-written data.
'''

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

_FORMAT = 'arrietty.dataset_snapshot'
_VERSION = 1
_MARKER = 'snapshot.json'
_RESERVED = frozenset((_MARKER, '.snapshot.json.pending'))
_MAX_MANIFEST_BYTES = 256 * 1024 * 1024
_MAX_CONTROL_BYTES = 512 * 1024 * 1024
_CHUNK = 1024 * 1024
_RECORD_FIELDS = (
    'format', 'version', 'snapshot_id', 'recipe_key', 'recipe', 'sources',
    'manifest_relative', 'payloads',
)


class SnapshotError(RuntimeError):
    pass


class SnapshotCancelled(SnapshotError):
    pass


class SourceChangedError(SnapshotError):
    pass


@dataclass(frozen=True)
class SourceBinding:
    logical_name: str
    canonical_path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class PayloadEntry:
    path: str
    kind: str
    size: int | None
    sha256: str | None


@dataclass(frozen=True)
class SnapshotReceipt:
    format: str
    version: int
    snapshot_id: str
    recipe_key: str
    recipe_json: str
    sources: tuple[SourceBinding, ...]
    manifest_relative: str
    payloads: tuple[PayloadEntry, ...]
    record_sha256: str


@dataclass(frozen=True)
class SnapshotResult:
    snapshot_id: str
    generation_dir: Path
    manifest_csv: Path
    hit: bool
    reason: str
    receipt: SnapshotReceipt


@dataclass(frozen=True)
class _SourceState:
    binding: SourceBinding
    original: Path
    canonical: Path
    stamp: tuple[int, ...]
    alias_stamp: tuple[int, ...]


class _ChangedDuringRead(ValueError):
    pass


class _ControlRaised(Exception):
    def __init__(self, error: BaseException):
        self.error = error


def _check_cancel(check):
    if check is None:
        return
    try:
        value = check()
        if type(value) is not bool:
            raise TypeError('cancel_check must return a bool')
        if value:
            raise SnapshotCancelled('snapshot operation cancelled')
    except BaseException as error:
        # Keep caller exceptions distinct from corrupt-candidate exceptions.
        raise _ControlRaised(error) from None


def _emit(progress, stage, check):
    _check_cancel(check)
    if progress is not None:
        progress(stage)
    _check_cancel(check)


def _text(value):
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise ValueError('strings must be valid UTF-8') from exc


def _validate_json(value, active):
    kind = type(value)
    if value is None or kind is bool or kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError('JSON numbers must be finite')
        return
    if kind is str:
        _text(value)
        return
    if kind not in (list, dict):
        raise TypeError('recipe must contain only JSON values')
    identity = id(value)
    if identity in active:
        raise ValueError('cyclic JSON value')
    active.add(identity)
    try:
        if kind is list:
            for item in value:
                _validate_json(item, active)
        else:
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError('JSON object keys must be strings')
                _text(key)
                _validate_json(item, active)
    finally:
        active.remove(identity)


def _json_bytes(value):
    _validate_json(value, set())
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _stamp(info):
    return (
        info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    )


def _read_regular(path, check, *, limit=None, collect=False, single_link=False):
    _check_cancel(check)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f'not a regular file: {path}')
    if single_link and before.st_nlink != 1:
        raise ValueError(f'payload must not be hard linked: {path}')
    if before.st_size < 0 or (limit is not None and before.st_size > limit):
        raise ValueError(f'file exceeds size limit: {path}')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0)
    fd = os.open(path, flags)
    try:
        stream = os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise
    with stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or _stamp(opened) != _stamp(before):
            raise _ChangedDuringRead(f'file changed while opening: {path}')
        digest = hashlib.sha256()
        chunks = [] if collect else None
        size = 0
        while True:
            _check_cancel(check)
            block = stream.read(_CHUNK)
            if not block:
                break
            size += len(block)
            if limit is not None and size > limit:
                raise ValueError(f'file exceeds size limit: {path}')
            digest.update(block)
            if chunks is not None:
                chunks.append(block)
        end = os.fstat(stream.fileno())
    after = path.lstat()
    if (size != before.st_size or _stamp(end) != _stamp(before)
            or _stamp(after) != _stamp(before)):
        raise _ChangedDuringRead(f'file changed while reading: {path}')
    _check_cancel(check)
    content = b''.join(chunks) if chunks is not None else None
    return digest.hexdigest(), size, _stamp(before), content


def _capture_sources(files, check):
    items = []
    seen = set()
    cwd = Path.cwd()
    for name, path in files.items():
        if type(name) is not str or not name:
            raise TypeError('source logical names must be nonempty strings')
        _text(name)
        if not isinstance(path, Path):
            raise TypeError('source paths must be pathlib.Path instances')
        if name in seen:
            raise ValueError('duplicate source logical name')
        seen.add(name)
        items.append((name, path if path.is_absolute() else cwd / path))
    items.sort(key=lambda item: item[0])
    states = []
    for name, original in items:
        _check_cancel(check)
        try:
            alias_before = _stamp(original.lstat())
            canonical = original.resolve(strict=True)
            _text(str(canonical))
            digest, size, stamp, _ = _read_regular(canonical, check)
            alias_after = _stamp(original.lstat())
            canonical_after = original.resolve(strict=True)
        except _ChangedDuringRead as exc:
            raise SourceChangedError(f'source changed while hashing: {name}') from exc
        if alias_before != alias_after or canonical != canonical_after:
            raise SourceChangedError(f'source changed while hashing: {name}')
        binding = SourceBinding(name, str(canonical), size, digest)
        states.append(_SourceState(binding, original, canonical, stamp, alias_before))
    return tuple(states)


def _verify_sources(states, check):
    for state in states:
        _check_cancel(check)
        try:
            alias_before = _stamp(state.original.lstat())
            canonical_before = state.original.resolve(strict=True)
            digest, size, stamp, _ = _read_regular(state.canonical, check)
            alias_after = _stamp(state.original.lstat())
            canonical_after = state.original.resolve(strict=True)
        except (OSError, ValueError, RuntimeError) as exc:
            raise SourceChangedError(
                f'source changed or became unreadable: {state.binding.logical_name}'
            ) from exc
        binding = state.binding
        if (alias_before != state.alias_stamp or alias_after != state.alias_stamp
                or canonical_before != state.canonical
                or canonical_after != state.canonical or stamp != state.stamp
                or digest != binding.sha256 or size != binding.size):
            raise SourceChangedError(f'source changed: {binding.logical_name}')
    _check_cancel(check)


def _source_records(states):
    return [
        {
            'logical_name': state.binding.logical_name,
            'canonical_path': state.binding.canonical_path,
            'size': state.binding.size,
            'sha256': state.binding.sha256,
        }
        for state in states
    ]


def _manifest_ref(ref, generation, *, stored=False):
    if stored and type(ref) is not str:
        raise ValueError('stored manifest reference must be a string')
    if type(ref) is str:
        path = Path(ref)
        if path.is_absolute() or path.anchor:
            raise ValueError('string manifest references must be relative')
    elif isinstance(ref, Path) and not stored:
        path = ref
    else:
        raise TypeError('manifest reference must be a Path or relative string')
    if chr(0) in str(path) or '..' in path.parts:
        raise ValueError('manifest reference contains traversal or NUL')
    if path.is_absolute():
        try:
            relative = path.relative_to(generation)
        except ValueError as exc:
            raise ValueError('manifest must be inside the generation') from exc
    else:
        if path.anchor:
            raise ValueError('manifest reference must not have a drive anchor')
        relative = path
    if not relative.parts or any(part in ('.', '..') for part in relative.parts):
        raise ValueError('manifest must name a file inside the generation')
    text = relative.as_posix()
    _text(text)
    if stored and text != ref:
        raise ValueError('stored manifest reference is not canonical')
    return text


def _inventory(generation, manifest, check, *, published):
    entries = []
    directories = []
    stack = [(generation, Path())]
    while stack:
        _check_cancel(check)
        directory, relative = stack.pop()
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f'not a generation directory: {directory}')
        directories.append((directory, _stamp(info)))
        with os.scandir(directory) as children:
            for child in children:
                _check_cancel(check)
                if relative == Path() and child.name.casefold() in _RESERVED:
                    if published and child.name == _MARKER:
                        continue
                    raise ValueError(f'reserved control name: {child.name}')
                child_relative = relative / child.name
                name = child_relative.as_posix()
                _text(name)
                child_info = child.stat(follow_symlinks=False)
                child_path = directory / child.name
                if stat.S_ISDIR(child_info.st_mode):
                    entries.append({'path': name, 'kind': 'dir'})
                    stack.append((child_path, child_relative))
                elif stat.S_ISREG(child_info.st_mode):
                    limit = _MAX_MANIFEST_BYTES if name == manifest else None
                    digest, size, _, _ = _read_regular(
                        child_path, check, limit=limit, single_link=True,
                    )
                    entries.append({
                        'path': name, 'kind': 'file', 'size': size,
                        'sha256': digest,
                    })
                else:
                    raise ValueError(f'symlink or nonregular payload: {child_path}')
    for directory, stamp in directories:
        _check_cancel(check)
        if _stamp(directory.lstat()) != stamp:
            raise _ChangedDuringRead(f'directory changed while scanning: {directory}')
    entries.sort(key=lambda item: item['path'])
    selected = next((item for item in entries if item['path'] == manifest), None)
    if selected is None or selected['kind'] != 'file':
        raise ValueError('manifest is missing or is not a regular payload file')
    _check_cancel(check)
    return entries


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON object key')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'nonfinite JSON constant: {value}')


def _validate_candidate(generation, snapshot_id, key, recipe_bytes, sources, check):
    marker = generation / _MARKER
    _, _, before, raw = _read_regular(
        marker, check, limit=_MAX_CONTROL_BYTES, collect=True,
    )
    assert raw is not None
    data = json.loads(
        raw.decode('utf-8'), object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    _check_cancel(check)
    if type(data) is not dict or set(data) != (set(_RECORD_FIELDS) | {'record_sha256'}):
        raise ValueError('unsupported marker schema')
    record = {field: data[field] for field in _RECORD_FIELDS}
    checksum = data['record_sha256']
    if type(checksum) is not str or checksum != _sha(_json_bytes(record)):
        raise ValueError('marker checksum mismatch')
    if (data['format'] != _FORMAT or type(data['version']) is not int
            or data['version'] != _VERSION or data['snapshot_id'] != snapshot_id
            or data['recipe_key'] != key):
        raise ValueError('marker version or identity mismatch')
    if (_json_bytes(data['recipe']) != recipe_bytes
            or _json_bytes(data['sources']) != _json_bytes(sources)):
        raise ValueError('marker recipe or source bindings mismatch')
    manifest = _manifest_ref(data['manifest_relative'], generation, stored=True)
    entries = _inventory(generation, manifest, check, published=True)
    if _json_bytes(data['payloads']) != _json_bytes(entries):
        raise ValueError('payload inventory mismatch')
    _, _, after, raw_after = _read_regular(
        marker, check, limit=_MAX_CONTROL_BYTES, collect=True,
    )
    if before != after or raw != raw_after:
        raise ValueError('marker changed during validation')
    _check_cancel(check)
    return manifest, entries, checksum


def _receipt(snapshot_id, key, recipe_bytes, states, manifest, entries, checksum):
    return SnapshotReceipt(
        format=_FORMAT,
        version=_VERSION,
        snapshot_id=snapshot_id,
        recipe_key=key,
        recipe_json=recipe_bytes.decode('utf-8'),
        sources=tuple(state.binding for state in states),
        manifest_relative=manifest,
        payloads=tuple(
            PayloadEntry(item['path'], item['kind'], item.get('size'), item.get('sha256'))
            for item in entries
        ),
        record_sha256=checksum,
    )


def _ensure_plain_dir(path):
    try:
        path.mkdir()
    except FileExistsError:
        pass
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f'store path is not a plain directory: {path}')


def _allocate(key_dir, check):
    while True:
        _check_cancel(check)
        snapshot_id = uuid.uuid4().hex
        generation = key_dir / snapshot_id
        try:
            generation.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return snapshot_id, generation


def _write_pending(path, data, check):
    _check_cancel(check)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    fd = os.open(path, flags, 0o600)
    try:
        stream = os.fdopen(fd, 'wb')
    except BaseException:
        os.close(fd)
        raise
    with stream:
        for offset in range(0, len(data), _CHUNK):
            _check_cancel(check)
            block = data[offset:offset + _CHUNK]
            if stream.write(block) != len(block):
                raise OSError('short pending marker write')
        _check_cancel(check)
        stream.flush()
        os.fsync(stream.fileno())
    _check_cancel(check)


def _run(root, recipe, files, materialize, reuse, rebuild, check, progress):
    _check_cancel(check)
    recipe_bytes = _json_bytes(recipe)
    if len(recipe_bytes) > _MAX_CONTROL_BYTES:
        raise ValueError('recipe exceeds control size limit')
    recipe_copy = json.loads(recipe_bytes.decode('utf-8'))
    _check_cancel(check)
    _emit(progress, 'hashing_sources', check)
    states = _capture_sources(files, check)
    sources = _source_records(states)
    key = _sha(_json_bytes({
        'format': _FORMAT, 'version': _VERSION, 'recipe': recipe_copy,
        'sources': sources,
    }))
    _check_cancel(check)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('snapshot root must be a directory')
    recipes_dir = root / 'recipes'
    _ensure_plain_dir(recipes_dir)
    key_dir = recipes_dir / key
    _ensure_plain_dir(key_dir)
    _check_cancel(check)

    if rebuild:
        reason = 'rebuild'
    elif not reuse:
        reason = 'disabled'
    else:
        _emit(progress, 'lookup', check)
        names = []
        with os.scandir(key_dir) as children:
            for child in children:
                _check_cancel(check)
                name = child.name
                if len(name) == 32 and all(c in '0123456789abcdef' for c in name):
                    names.append(name)
        corrupt = False
        for name in sorted(names):
            _check_cancel(check)
            generation = key_dir / name
            try:
                if not stat.S_ISDIR(generation.lstat().st_mode):
                    raise ValueError('candidate is not a plain directory')
                manifest, entries, checksum = _validate_candidate(
                    generation, name, key, recipe_bytes, sources, check,
                )
            except (OSError, ValueError, TypeError, RecursionError, OverflowError):
                corrupt = True
                continue
            _emit(progress, 'validating_hit', check)
            _verify_sources(states, check)
            receipt = _receipt(name, key, recipe_bytes, states, manifest, entries, checksum)
            result = SnapshotResult(name, generation, generation / manifest, True, 'hit', receipt)
            _check_cancel(check)
            return result
        reason = 'corrupt' if corrupt else 'miss'

    snapshot_id, generation = _allocate(key_dir, check)
    _emit(progress, 'materializing', check)
    _check_cancel(check)
    ref = materialize(generation)
    _check_cancel(check)
    manifest = _manifest_ref(ref, generation)
    _emit(progress, 'inventory', check)
    entries = _inventory(generation, manifest, check, published=False)
    _check_cancel(check)
    record = {
        'format': _FORMAT,
        'version': _VERSION,
        'snapshot_id': snapshot_id,
        'recipe_key': key,
        'recipe': recipe_copy,
        'sources': sources,
        'manifest_relative': manifest,
        'payloads': entries,
    }
    checksum = _sha(_json_bytes(record))
    control = dict(record)
    control['record_sha256'] = checksum
    control_bytes = _json_bytes(control)
    if len(control_bytes) > _MAX_CONTROL_BYTES:
        raise ValueError('marker exceeds control size limit')
    _check_cancel(check)
    receipt = _receipt(snapshot_id, key, recipe_bytes, states, manifest, entries, checksum)
    result = SnapshotResult(snapshot_id, generation, generation / manifest, False, reason, receipt)
    _emit(progress, 'publishing', check)
    pending = key_dir / ('.' + snapshot_id + '.snapshot.json.pending')
    _write_pending(pending, control_bytes, check)
    _verify_sources(states, check)
    _check_cancel(check)
    # Linking an exclusive sibling pending file publishes atomically without
    # replacing an existing marker; no generation directory is renamed.
    os.link(pending, generation / _MARKER)
    try:
        pending.unlink()
    except OSError:
        pass
    return result


def get_or_materialize(
    root: Path,
    recipe: dict,
    source_files: Mapping[str, Path],
    materialize: Callable[[Path], Path | str],
    *,
    reuse: bool = True,
    rebuild: bool = False,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> SnapshotResult:
    '''Return a validated hit or publish a new stable immutable generation.

    Reasons are hit, miss, corrupt, disabled, or rebuild. Corrupt also covers
    incomplete matching candidates, including concurrent in-progress writers.
    Advisory progress stages are hashing_sources, lookup, validating_hit,
    materializing, inventory, and publishing; none is a commit notification.
    '''
    if not isinstance(root, Path):
        raise TypeError('root must be a pathlib.Path')
    if type(recipe) is not dict:
        raise TypeError('recipe must be a dict')
    if not isinstance(source_files, Mapping):
        raise TypeError('source_files must be a mapping')
    if not callable(materialize):
        raise TypeError('materialize must be callable')
    if type(reuse) is not bool or type(rebuild) is not bool:
        raise TypeError('reuse and rebuild must be bool')
    for name, callback in (('cancel_check', cancel_check), ('progress_callback', progress_callback)):
        if callback is not None and not callable(callback):
            raise TypeError(f'{name} must be callable or None')
    try:
        return _run(
            root, recipe, source_files, materialize, reuse, rebuild,
            cancel_check, progress_callback,
        )
    except _ControlRaised as signal:
        raise signal.error.with_traceback(signal.error.__traceback__) from None
