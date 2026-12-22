'''Fingerprint explicitly managed producer inputs under cooperative local trust.

A complete record covers only the supplied sources, module origins, and files
listed by the supplied distributions. It is not reuse authorization, loaded
model provenance, or attestation against arbitrary Python monkeypatching.

Only ordinary filesystem .dist-info installations are supported. Explicit
directory roots and file leaves must not be symlinks. Intermediate directory
symlinks are resolved and rechecked; distribution files must remain within the
resolved distribution root or sys.prefix. Concurrent hostile filesystem races
are outside this helper's trust model.
'''
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import re
import stat
import sys
import sysconfig
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


_PROFILE_KIND = 'arrietty_acestep_managed_profile_v1'
_READ_SIZE = 1024 * 1024
_MAX_DISTRIBUTION_FILES = 1_000_000
_NAME = re.compile(r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?')


class ManagedProfileChanged(RuntimeError):
    '''A complete profile no longer matches, or an unknown profile was checked.'''


class ManagedProfileCancelled(RuntimeError):
    '''The cooperative cancellation callback requested cancellation.'''


class _Incomplete(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ManagedProducerProfile:
    '''Immutable snapshot. Each document access returns a detached JSON record.'''

    known: bool
    identity: str | None
    issues: tuple[str, ...]
    _document_json: str = field(repr=False, compare=False)
    _source_files: tuple[Path, ...] = field(repr=False, compare=False)
    _dependency_names: tuple[str, ...] = field(repr=False, compare=False)
    _module_origins: tuple[tuple[str, Path], ...] = field(repr=False, compare=False)

    @property
    def document(self) -> dict[str, Any]:
        return json.loads(self._document_json)

    def assert_unchanged(self, cancel_check: Callable[[], bool] | None = None) -> None:
        poll = _Poll(cancel_check)
        poll.check()
        if not self.known:
            raise ManagedProfileChanged('cannot revalidate an unknown managed profile: ' + '; '.join(self.issues))
        current = capture_managed_profile(
            source_files=self._source_files,
            dependency_names=self._dependency_names,
            module_origins=dict(self._module_origins),
            cancel_check=cancel_check,
        )
        poll.check()
        if not current.known:
            raise ManagedProfileChanged('managed profile is now unknown: ' + '; '.join(current.issues))
        if current.identity != self.identity or current._document_json != self._document_json:
            raise ManagedProfileChanged('managed producer profile changed')
        poll.check()


class _Poll:
    def __init__(self, callback: Callable[[], bool] | None) -> None:
        self.callback = callback
        self.failed = False

    def check(self) -> None:
        if self.callback is None:
            return
        try:
            result = self.callback()
            if type(result) is not bool:
                raise TypeError('cancel_check must return a bool')
        except BaseException:
            # The outer diagnostic handler must never convert callback errors.
            self.failed = True
            raise
        if result:
            raise ManagedProfileCancelled('managed profile capture cancelled')


def _absolute(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def _path_text(value: object, label: str) -> tuple[str, Path]:
    try:
        text = os.fspath(value)
    except TypeError as exc:
        raise _Incomplete(label + ' is not a filesystem path') from exc
    if not isinstance(text, str) or not text or chr(0) in text:
        raise _Incomplete(label + ' is not a nonempty text path')
    return text, _absolute(Path(text))


def _canonical_name(value: object) -> str:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise _Incomplete('invalid distribution name')
    return re.sub(r'[-_.]+', '-', value).lower()


def _inputs(
    source_files: tuple[Path, ...],
    dependency_names: tuple[str, ...],
    module_origins: Mapping[str, Path],
    poll: _Poll,
) -> tuple[tuple[Path, ...], tuple[str, ...], tuple[tuple[str, Path], ...]]:
    if type(source_files) is not tuple or not source_files:
        raise _Incomplete('source_files must be a nonempty tuple')
    if type(dependency_names) is not tuple or not dependency_names:
        raise _Incomplete('dependency_names must be a nonempty tuple')
    if not isinstance(module_origins, Mapping) or not module_origins:
        raise _Incomplete('module_origins must be a nonempty mapping')

    sources = []
    for path in source_files:
        poll.check()
        if not isinstance(path, Path):
            raise _Incomplete('each source file must be a Path')
        sources.append(_absolute(path))

    names = []
    seen_names: set[str] = set()
    for name in dependency_names:
        poll.check()
        normalized = _canonical_name(name)
        if normalized in seen_names:
            raise _Incomplete('duplicate distribution name alias: ' + normalized)
        seen_names.add(normalized)
        names.append(normalized)

    origins = []
    seen_modules: set[str] = set()
    for name, path in module_origins.items():
        poll.check()
        if (not isinstance(name, str) or not name or name.strip() != name
                or any(ord(char) < 32 for char in name)):
            raise _Incomplete('invalid module name')
        if name in seen_modules:
            raise _Incomplete('duplicate module name: ' + name)
        if not isinstance(path, Path):
            raise _Incomplete('each expected module origin must be a Path')
        seen_modules.add(name)
        origins.append((name, _absolute(path)))

    return (
        tuple(sorted(sources, key=str)),
        tuple(sorted(names)),
        tuple(sorted(origins, key=lambda item: item[0])),
    )


def _node(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_dev, info.st_ino, info.st_mode


def _stamp(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@dataclass(frozen=True, slots=True)
class _Directory:
    path: Path
    resolved: Path
    node: tuple[int, int, int]


def _directory(path: Path) -> _Directory:
    raw = _absolute(path)
    before = raw.lstat()
    if stat.S_ISLNK(before.st_mode):
        raise _Incomplete('directory root is a symlink: ' + str(raw))
    if not stat.S_ISDIR(before.st_mode):
        raise _Incomplete('directory root is not a directory: ' + str(raw))
    resolved = raw.resolve(strict=True)
    if resolved == resolved.parent:
        raise _Incomplete('filesystem root is not an authorized installation root')
    if _node(before) != _node(resolved.stat()):
        raise _Incomplete('directory root changed while resolving: ' + str(raw))
    return _Directory(raw, resolved, _node(before))


def _check_directory(watch: _Directory) -> None:
    if _directory(watch.path) != watch:
        raise _Incomplete('directory root changed during capture: ' + str(watch.path))


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _require_allowed(path: Path, roots: tuple[Path, ...]) -> None:
    if not any(_inside(path, root) for root in roots):
        raise _Incomplete('distribution file escapes authorized installation roots: ' + str(path))


def _regular_location(
    path: Path, roots: tuple[Path, ...] | None = None,
) -> tuple[Path, tuple[int, int, int, int, int, int]]:
    raw = _absolute(path)
    if roots is not None:
        _require_allowed(Path(os.path.abspath(raw)), roots)
    before = raw.lstat()
    if stat.S_ISLNK(before.st_mode):
        raise _Incomplete('file is a symlink: ' + str(raw))
    if not stat.S_ISREG(before.st_mode):
        raise _Incomplete('file is not regular: ' + str(raw))
    resolved = raw.resolve(strict=True)
    if roots is not None:
        _require_allowed(resolved, roots)
    target = resolved.stat()
    if (not stat.S_ISREG(target.st_mode) or _stamp(before) != _stamp(target)
            or _stamp(before) != _stamp(raw.stat())):
        raise _Incomplete('file changed while resolving: ' + str(raw))
    return resolved, _stamp(before)


@dataclass(frozen=True, slots=True)
class _FileWatch:
    path: Path
    resolved: Path
    stamp: tuple[int, int, int, int, int, int]
    roots: tuple[Path, ...] | None


def _check_file(watch: _FileWatch) -> None:
    resolved, stamp = _regular_location(watch.path, watch.roots)
    if resolved != watch.resolved or stamp != watch.stamp:
        raise _Incomplete('file changed during capture: ' + str(watch.path))


def _hash_file(
    path: Path, poll: _Poll, roots: tuple[Path, ...] | None = None,
) -> tuple[dict[str, Any], _FileWatch]:
    poll.check()
    raw = _absolute(path)
    resolved, before = _regular_location(raw, roots)
    flags = os.O_RDONLY
    for name in ('O_BINARY', 'O_CLOEXEC', 'O_NOFOLLOW', 'O_NONBLOCK'):
        flags |= getattr(os, name, 0)
    fd = os.open(resolved, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _stamp(opened) != before:
            raise _Incomplete('file changed before hashing: ' + str(raw))
        digest = hashlib.sha256()
        size = 0
        while True:
            poll.check()
            chunk = os.read(fd, _READ_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if _stamp(after) != before or size != before[3]:
        raise _Incomplete('file changed while hashing: ' + str(raw))
    watch = _FileWatch(raw, resolved, before, roots)
    _check_file(watch)
    return {'path': str(resolved), 'sha256': digest.hexdigest(), 'size': size}, watch


def _unique_file(
    record: dict[str, Any], watch: _FileWatch, paths: set[str],
    inodes: set[tuple[int, int]], label: str,
) -> None:
    inode = watch.stamp[0], watch.stamp[1]
    if record['path'] in paths or inode in inodes:
        raise _Incomplete('duplicate ' + label + ' alias: ' + record['path'])
    paths.add(record['path'])
    inodes.add(inode)


def _python_state(poll: _Poll) -> tuple[dict[str, Any], _Directory]:
    poll.check()
    if not isinstance(sys.prefix, str) or not sys.prefix:
        raise _Incomplete('Python prefix is unavailable')
    path = Path(sys.prefix)
    # Virtual environments may be mounted through a Windows directory junction.
    # Authorize only its physical root and re-resolve the prefix on every capture.
    if os.name == 'nt' and path.lstat().st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT:
        path = path.resolve(strict=True)
    prefix = _directory(path)
    values: dict[str, Any] = {
        'implementation': sys.implementation.name,
        'version': sys.version,
        'cache_tag': sys.implementation.cache_tag,
        'platform': sys.platform,
        'build_platform': sysconfig.get_platform(),
        'base_prefix': sys.base_prefix,
    }
    if any(not isinstance(value, str) or not value.strip() for value in values.values()):
        raise _Incomplete('Python identity is incomplete')
    implementation_version = list(sys.implementation.version)
    version_info = list(sys.version_info)
    if (len(implementation_version) != 5 or len(version_info) != 5
            or any(type(value) not in (int, str) for value in implementation_version + version_info)):
        raise _Incomplete('Python version identity is incomplete')
    values['implementation_version'] = implementation_version
    values['version_info'] = version_info
    values['prefix'] = str(prefix.resolved)
    poll.check()
    return values, prefix


@dataclass(frozen=True, slots=True)
class _Dependency:
    name: str
    installed_name: str
    version: str
    root: _Directory
    metadata_root: _Directory
    entries: tuple[tuple[str, Path], ...]


def _describe_dependency(name: str, prefix: Path, poll: _Poll) -> _Dependency:
    poll.check()
    dist = metadata.distribution(name)
    poll.check()
    _, root_path = _path_text(dist.locate_file(''), 'distribution root')
    root = _directory(root_path)
    version = dist.version
    if not isinstance(version, str) or not version or any(char.isspace() for char in version):
        raise _Incomplete('distribution version is unavailable: ' + name)
    poll.check()
    installed_name = dist.metadata.get('Name')
    if _canonical_name(installed_name) != name:
        raise _Incomplete('distribution metadata name differs: ' + name)
    poll.check()
    listed_files = dist.files
    if listed_files is None or isinstance(listed_files, (str, bytes)):
        raise _Incomplete('distribution file listing is unavailable: ' + name)

    entries: list[tuple[str, Path]] = []
    seen: set[str] = set()
    roots = (root.resolved, prefix)
    for item in listed_files:
        poll.check()
        if len(entries) >= _MAX_DISTRIBUTION_FILES:
            raise _Incomplete('distribution file listing exceeds limit: ' + name)
        try:
            text = os.fspath(item)
        except TypeError as exc:
            raise _Incomplete('invalid distribution file entry: ' + name) from exc
        if (not isinstance(text, str) or not text or chr(0) in text or chr(92) in text):
            raise _Incomplete('invalid distribution file entry: ' + name)
        relative = PurePosixPath(text)
        if relative.is_absolute() or PureWindowsPath(text).drive or not relative.parts:
            raise _Incomplete('distribution file entry is not relative: ' + text)
        if text in seen:
            raise _Incomplete('duplicate distribution listing entry: ' + text)
        seen.add(text)
        expected = root.path.joinpath(*relative.parts)
        _, located = _path_text(dist.locate_file(item), 'distribution file')
        if located != expected:
            raise _Incomplete('distribution has nonstandard file locations: ' + name)
        path = root.resolved.joinpath(*relative.parts)
        _require_allowed(Path(os.path.abspath(path)), roots)
        entries.append((text, path))
    if not entries:
        raise _Incomplete('distribution file listing is empty: ' + name)

    record_parents: list[PurePosixPath] = []
    for text, _ in entries:
        poll.check()
        relative = PurePosixPath(text)
        if (len(relative.parts) == 2 and relative.name == 'RECORD'
                and relative.parent.name.lower().endswith('.dist-info')):
            record_parents.append(relative.parent)
    if len(record_parents) != 1:
        raise _Incomplete('distribution must list one .dist-info RECORD: ' + name)
    expected_metadata = record_parents[0] / 'METADATA'
    has_metadata = False
    for text, _ in entries:
        poll.check()
        if PurePosixPath(text) == expected_metadata:
            has_metadata = True
    if not has_metadata:
        raise _Incomplete('distribution does not list its METADATA: ' + name)
    metadata_root = _directory(root.resolved.joinpath(*record_parents[0].parts))
    poll.check()
    entries.sort(key=lambda item: item[0])
    poll.check()
    return _Dependency(name, str(installed_name), str(version), root, metadata_root, tuple(entries))


def _module_state(name: str, expected: Path, poll: _Poll) -> dict[str, Any]:
    poll.check()
    module = sys.modules.get(name)
    if module is None:
        raise _Incomplete('managed module is not loaded: ' + name)
    expected_path, _ = _regular_location(expected)
    loaded_text, loaded_path = _path_text(getattr(module, '__file__', None), 'module __file__')
    loaded_resolved, _ = _regular_location(loaded_path)
    if loaded_resolved != expected_path:
        raise _Incomplete('managed module __file__ differs: ' + name)
    spec = getattr(module, '__spec__', None)
    origin = getattr(spec, 'origin', None) if spec is not None else None
    origin_text = None
    if origin is not None:
        origin_text, origin_path = _path_text(origin, 'module spec origin')
        origin_resolved, _ = _regular_location(origin_path)
        if origin_resolved != expected_path:
            raise _Incomplete('managed module spec origin differs: ' + name)
    poll.check()
    return {
        'name': name, 'path': str(expected_path),
        'loaded_file': loaded_text, 'spec_origin': origin_text,
    }


def _snapshot(
    sources: tuple[Path, ...], names: tuple[str, ...],
    origins: tuple[tuple[str, Path], ...], poll: _Poll,
) -> dict[str, Any]:
    python, prefix = _python_state(poll)
    watches: list[_FileWatch] = []
    source_records = []
    source_paths: set[str] = set()
    source_inodes: set[tuple[int, int]] = set()
    for path in sources:
        record, watch = _hash_file(path, poll)
        _unique_file(record, watch, source_paths, source_inodes, 'source file')
        source_records.append(record)
        watches.append(watch)
    source_records.sort(key=lambda item: item['path'])

    dependencies = []
    descriptions = []
    for name in names:
        description = _describe_dependency(name, prefix.resolved, poll)
        descriptions.append(description)
        files = []
        paths: set[str] = set()
        inodes: set[tuple[int, int]] = set()
        roots = (description.root.resolved, prefix.resolved)
        for listed, path in description.entries:
            record, watch = _hash_file(path, poll, roots)
            _unique_file(record, watch, paths, inodes, 'distribution file')
            files.append({'listed': listed, **record})
            watches.append(watch)
        dependencies.append({
            'name': description.name,
            'installed_name': description.installed_name,
            'version': description.version,
            'root': str(description.root.resolved),
            'files': files,
        })

    modules = []
    module_states = []
    module_paths: set[str] = set()
    module_inodes: set[tuple[int, int]] = set()
    for name, expected in origins:
        state = _module_state(name, expected, poll)
        record, watch = _hash_file(expected, poll)
        if state['path'] != record['path']:
            raise _Incomplete('managed module path changed during capture: ' + name)
        _unique_file(record, watch, module_paths, module_inodes, 'module origin')
        modules.append({**state, 'sha256': record['sha256'], 'size': record['size']})
        module_states.append((name, expected, state))
        watches.append(watch)

    current_python, current_prefix = _python_state(poll)
    if current_python != python or current_prefix != prefix:
        raise _Incomplete('Python identity changed during capture')
    for description in descriptions:
        poll.check()
        if _describe_dependency(description.name, prefix.resolved, poll) != description:
            raise _Incomplete('distribution listing or version changed: ' + description.name)
    for name, expected, state in module_states:
        if _module_state(name, expected, poll) != state:
            raise _Incomplete('managed module origin changed: ' + name)
    _check_directory(prefix)
    for description in descriptions:
        poll.check()
        _check_directory(description.root)
        _check_directory(description.metadata_root)
    for watch in watches:
        poll.check()
        _check_file(watch)
    poll.check()
    return {
        'kind': _PROFILE_KIND, 'python': python, 'sources': source_records,
        'dependencies': dependencies, 'modules': modules,
    }


def _unknown(issue: str) -> ManagedProducerProfile:
    document = {'kind': _PROFILE_KIND, 'status': 'unknown', 'issues': [issue]}
    text = json.dumps(document, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return ManagedProducerProfile(False, None, (issue,), text, (), (), ())


def capture_managed_profile(
    *, source_files: tuple[Path, ...], dependency_names: tuple[str, ...],
    module_origins: Mapping[str, Path], cancel_check: Callable[[], bool] | None = None,
) -> ManagedProducerProfile:
    '''Capture a complete supplied record or return an unknown diagnostic.

    Inputs must be owned wrapper declarations, not user UI configuration. All
    three collections must be nonempty. The identity is SHA-256 of sorted,
    compact, UTF-8 JSON with ensure_ascii=False and allow_nan=False.
    '''
    poll = _Poll(cancel_check)
    try:
        poll.check()
        sources, names, origins = _inputs(source_files, dependency_names, module_origins, poll)
        document = _snapshot(sources, names, origins, poll)
        text = json.dumps(document, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False, allow_nan=False)
        identity = hashlib.sha256(text.encode('utf-8')).hexdigest()
        poll.check()
        return ManagedProducerProfile(True, identity, (), text, sources, names, origins)
    except (ManagedProfileCancelled, FutureCancelledError):
        raise
    except Exception as exc:
        if poll.failed:
            raise
        issue = type(exc).__name__ + ': ' + str(exc)
        result = _unknown(issue)
        poll.check()
        return result
