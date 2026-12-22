'''Bounded selected-tree declarations for the cold ACE-Step wrapper.

The injected resolver is the vendor loader module. This module does not import
Torch or duplicate its path names. Tree inspection reads metadata only; the
existing asset observer remains responsible for file hashing. A selected tree
is not an attestation of the model in memory or of all active source code.
'''
from __future__ import annotations

import os
import stat
from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError as FutureCancelledError
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from arrietty.cache_integrity import canonical_bytes, is_sha256
from arrietty.training.acestep_cache_assets import (
    AceStepAssetObserver, AssetObservation, DirectoryInventory, _asset_name,
)
from arrietty.training.acestep_cache_profile import ManagedProducerProfile
from arrietty.training.cache_evidence import RevisionEvidence


_DIRECTORY_ROLES = ('condition_encoder', 'vae', 'text_encoder', 'tokenizer')
_ALL_ROLES = _DIRECTORY_ROLES + ('silence_latent',)
_MAX_FILES = 4096
_MAX_ENTRIES = 8192
_MAX_DEPTH = 64
_FD_SAFE = (
    os.name == 'posix' and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW')
    and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks and os.scandir in os.supports_fd
)
_DIR_FLAGS = (os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)
              if _FD_SAFE else 0)


class _Unknown(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _reason(exc: Exception) -> str:
    if isinstance(exc, (AsyncCancelledError, FutureCancelledError)):
        raise exc
    if isinstance(exc, _Unknown):
        return exc.reason
    if isinstance(exc, FileNotFoundError):
        return 'missing'
    if isinstance(exc, PermissionError):
        return 'unreadable'
    if isinstance(exc, OSError):
        return 'unavailable'
    return 'resolver_or_inventory_error'


def _name(name: str) -> None:
    try:
        name.encode('utf-8', 'strict')
        # Use exactly the observer's filename and credential exclusions, also
        # for directories, so an excluded entry cannot be silently skipped.
        _asset_name(name)
    except (TypeError, ValueError, UnicodeError):
        raise _Unknown('unsafe_name') from None


def _absolute(raw: str | Path) -> Path:
    if not isinstance(raw, (str, Path)) or (isinstance(raw, str) and not raw):
        raise _Unknown('unsafe_path')
    path = Path(raw)
    if '..' in path.parts:
        raise _Unknown('unsafe_path')
    path = path.absolute()
    if path.anchor != os.sep and not (os.name == 'nt' and len(path.drive) == 2 and path.is_absolute()):
        raise _Unknown('unsupported_path')
    for part in path.parts[1:]:
        _name(part)
    return path


def _inside(checkpoint: str | Path, raw: str | Path) -> tuple[Path, Path, Path]:
    root = _absolute(checkpoint)
    target = _absolute(raw)
    try:
        relative = target.relative_to(root)
    except ValueError:
        raise _Unknown('outside_or_root') from None
    if not relative.parts:
        # In particular, a literal variant of '.' must not walk the checkpoint
        # root and thereby inventory unrelated model trees.
        raise _Unknown('outside_or_root')
    _name(relative.as_posix())
    return root, target, relative


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _open_child(parent: int, name: str) -> int:
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if stat.S_ISLNK(info.st_mode):
        raise _Unknown('symlink')
    if not stat.S_ISDIR(info.st_mode):
        raise _Unknown('not_directory')
    child = os.open(name, _DIR_FLAGS, dir_fd=parent)
    try:
        opened = os.fstat(child)
        if (opened.st_dev, opened.st_ino, opened.st_mode) != (info.st_dev, info.st_ino, info.st_mode):
            raise _Unknown('tree_changed')
        return child
    except BaseException:
        os.close(child)
        raise


def _open_absolute(path: Path) -> int:
    if not _FD_SAFE:
        raise _Unknown('platform_unsupported')
    fd = os.open(os.sep, _DIR_FLAGS)
    try:
        for part in path.parts[1:]:
            child = _open_child(fd, part)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_under(root_fd: int, parts: tuple[str, ...]) -> int:
    fd = os.dup(root_fd)
    try:
        for part in parts:
            child = _open_child(fd, part)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


@dataclass(frozen=True, slots=True)
class _TreeScan:
    inventory: DirectoryInventory
    stamps: tuple[tuple[tuple[str, ...], tuple[int, ...]], ...]


@contextmanager
def _windows_directory(path: Path):
    """Hold directory components against replacement during traversal, without following junctions."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # READ_ATTRIBUTES, share read/write only, OPEN_EXISTING, BACKUP_SEMANTICS | OPEN_REPARSE_POINT.
    handle = create(str(path), 128, 3, None, 3, 0x02200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        info = path.lstat()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or not stat.S_ISDIR(info.st_mode):
            raise _Unknown("unsafe_directory")
        yield
    finally:
        kernel.CloseHandle(handle)


def _windows_scan(target: Path, *, directory: bool):
    with ExitStack() as locks:
        for parent in reversed(target.parents):
            if parent.name:
                locks.enter_context(_windows_directory(parent))
        if not directory:
            parent_stamp = _stamp(target.parent.lstat())
            info = target.lstat()
            if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or not stat.S_ISREG(info.st_mode):
                raise _Unknown("non_regular")
            if _stamp(target.lstat()) != _stamp(info) or _stamp(target.parent.lstat()) != parent_stamp:
                raise _Unknown("tree_changed")
            return parent_stamp, _stamp(info)

        stamps = {}
        files = []

        def visit(folder, parts):
            with _windows_directory(folder):
                stamps[parts] = _stamp(folder.lstat())
                with os.scandir(folder) as entries:
                    for entry in entries:
                        if len(stamps) > _MAX_ENTRIES or len(parts) >= _MAX_DEPTH:
                            raise _Unknown("inventory_limit")
                        child = parts + (entry.name,)
                        name = "/".join(child)
                        _name(name)
                        path = folder / entry.name
                        info = path.lstat()
                        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            raise _Unknown("symlink")
                        if stat.S_ISDIR(info.st_mode):
                            visit(path, child)
                        elif stat.S_ISREG(info.st_mode):
                            files.append(name)
                            stamps[child] = _stamp(info)
                            if len(files) > _MAX_FILES:
                                raise _Unknown("file_limit")
                        else:
                            raise _Unknown("non_regular")
                if stamps[parts] != _stamp(folder.lstat()):
                    raise _Unknown("tree_changed")

        visit(target, ())
        if not files:
            raise _Unknown("empty_tree")
        return _TreeScan(DirectoryInventory(tuple(sorted(files))), tuple(sorted(stamps.items())))


def _tree(checkpoint: str | Path, raw: str | Path) -> _TreeScan:
    _, target, _ = _inside(checkpoint, raw)
    if os.name == 'nt':
        return _windows_scan(target, directory=True)
    root_fd = _open_absolute(target)
    try:
        root_stamp = _stamp(os.fstat(root_fd))
        directories = {(): root_stamp}
        stamps = {(): root_stamp}
        pending: list[tuple[str, ...]] = [()]
        files: list[str] = []
        count = 0
        while pending:
            parts = pending.pop()
            fd = _open_under(root_fd, parts)
            try:
                if _stamp(os.fstat(fd)) != directories[parts]:
                    raise _Unknown('tree_changed')
                with os.scandir(fd) as stream:
                    entries = []
                    for entry in stream:
                        count += 1
                        if count > _MAX_ENTRIES:
                            raise _Unknown('entry_limit')
                        entries.append(entry)
                    entries.sort(key=lambda item: item.name)
                    children = []
                    for entry in entries:
                        entry_parts = parts + (entry.name,)
                        if len(entry_parts) > _MAX_DEPTH:
                            raise _Unknown('depth_limit')
                        relative = '/'.join(entry_parts)
                        _name(relative)
                        info = entry.stat(follow_symlinks=False)
                        if stat.S_ISLNK(info.st_mode):
                            raise _Unknown('symlink')
                        stamps[entry_parts] = _stamp(info)
                        if stat.S_ISDIR(info.st_mode):
                            directories[entry_parts] = _stamp(info)
                            children.append(entry_parts)
                        elif stat.S_ISREG(info.st_mode):
                            files.append(relative)
                            if len(files) > _MAX_FILES:
                                raise _Unknown('file_limit')
                        else:
                            raise _Unknown('non_regular')
                    pending.extend(reversed(children))
                if _stamp(os.fstat(fd)) != directories[parts]:
                    raise _Unknown('tree_changed')
            finally:
                os.close(fd)
        # Reopen only selected-tree directories, and then the selected root,
        # to detect replacement or directory changes during enumeration.
        for parts, expected in sorted(directories.items()):
            fd = _open_under(root_fd, parts)
            try:
                if _stamp(os.fstat(fd)) != expected:
                    raise _Unknown('tree_changed')
            finally:
                os.close(fd)
        fd = _open_absolute(target)
        try:
            if _stamp(os.fstat(fd)) != root_stamp:
                raise _Unknown('tree_changed')
        finally:
            os.close(fd)
        if not files:
            raise _Unknown('empty_tree')
        return _TreeScan(DirectoryInventory(tuple(sorted(files))), tuple(sorted(stamps.items())))
    finally:
        os.close(root_fd)


def _file(checkpoint: str | Path, raw: str | Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    root, target, relative = _inside(checkpoint, raw)
    if os.name == 'nt':
        return _windows_scan(target, directory=False)
    root_fd = _open_absolute(root)
    try:
        parent = _open_under(root_fd, relative.parts[:-1])
        try:
            parent_stamp = _stamp(os.fstat(parent))
            info = os.stat(relative.parts[-1], dir_fd=parent, follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise _Unknown('symlink')
            if not stat.S_ISREG(info.st_mode):
                raise _Unknown('non_regular')
            file_stamp = _stamp(info)
            check = _open_absolute(target.parent)
            try:
                if _stamp(os.fstat(check)) != parent_stamp:
                    raise _Unknown('tree_changed')
            finally:
                os.close(check)
            again = os.stat(relative.parts[-1], dir_fd=parent, follow_symlinks=False)
            if _stamp(again) != file_stamp or _stamp(os.fstat(parent)) != parent_stamp:
                raise _Unknown('tree_changed')
            return parent_stamp, file_stamp
        finally:
            os.close(parent)
    finally:
        os.close(root_fd)


@dataclass(frozen=True, slots=True)
class SelectedAssets:
    checkpoint: Path | None
    paths: Mapping[str, Path]
    inventories: Mapping[str, DirectoryInventory]
    unknown: Mapping[str, str]


def _result(checkpoint: Path | None, paths: dict[str, Path],
            inventories: dict[str, DirectoryInventory], unknown: dict[str, str]) -> SelectedAssets:
    return SelectedAssets(checkpoint, MappingProxyType(dict(paths)),
                          MappingProxyType(dict(inventories)), MappingProxyType(dict(unknown)))


def select_assets(checkpoint_dir: str | Path, variant: str, resolver: Any) -> SelectedAssets:
    '''Select only the loader's paths; failures are whole-role unknowns.

    No file is opened for content and no model is deserialized. The only
    directory walks are the selected model, VAE, and shared text trees.
    '''
    try:
        checkpoint = _absolute(checkpoint_dir)
    except Exception as exc:
        return _result(None, {}, {}, {role: _reason(exc) for role in _ALL_ROLES})
    paths: dict[str, Path] = {}
    inventories: dict[str, DirectoryInventory] = {}
    unknown: dict[str, str] = {}
    selections = (
        (('condition_encoder',), '_resolve_model_dir', (checkpoint_dir, variant), True),
        (('vae',), '_vae_dir', (checkpoint_dir,), True),
        (('text_encoder', 'tokenizer'), '_text_dir', (checkpoint_dir,), True),
        (('silence_latent',), '_resolve_silence_latent_path', (checkpoint_dir, variant), False),
    )
    for roles, name, arguments, directory in selections:
        try:
            function = getattr(resolver, name, None)
            if not callable(function):
                raise _Unknown('resolver_unavailable')
            raw = function(*arguments)
            if raw is None:
                raise _Unknown('missing')
            _, target, _ = _inside(checkpoint, raw)
            inventory = _tree(checkpoint, target).inventory if directory else None
            if not directory:
                _file(checkpoint, target)
        except Exception as exc:
            for role in roles:
                unknown[role] = _reason(exc)
            continue
        for role in roles:
            paths[role] = target
            if inventory is not None:
                inventories[role] = inventory
    return _result(checkpoint, paths, inventories, unknown)


def _unknown_selection(reason: str) -> dict[str, Any]:
    path = '(selected tree unavailable)'
    return {'path': path, 'selected': 0, 'files': [],
            'failures': [{'path': path, 'error': 'selected_inventory_' + reason}]}


_NEURAL_ROLES = ('vae', 'text_encoder', 'condition_encoder')
_LOADING_FIELDS = ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')


def _unknown_loading_info(reason: str) -> dict[str, Any]:
    return {'status': 'unknown', 'reason': reason, 'counts': None}


def _loading_info_summary(info: Any, outcome: str) -> dict[str, Any]:
    if outcome != 'reported':
        reason = outcome if outcome in ('unreported', 'unsupported_keyword', 'malformed_result') else 'unavailable'
        return _unknown_loading_info(reason)
    if type(info) is not dict or set(info) != set(_LOADING_FIELDS):
        return _unknown_loading_info('malformed_fields')
    key_collections = (list, tuple, set, frozenset)
    allowed = {
        'missing_keys': key_collections,
        'unexpected_keys': key_collections,
        'mismatched_keys': key_collections + (dict,),
        'error_msgs': (list, tuple),
    }
    if any(type(info[name]) not in allowed[name] for name in _LOADING_FIELDS):
        return _unknown_loading_info('malformed_values')
    counts = {name: len(info[name]) for name in _LOADING_FIELDS}
    if any(counts.values()):
        return {'status': 'reported-incomplete', 'reason': 'nonempty_loading_diagnostics',
                'counts': counts}
    return {'status': 'reported-complete', 'reason': 'all_loading_diagnostics_empty',
            'counts': counts}


def _valid_loading_summary(value: Any) -> bool:
    if (type(value) is not dict or set(value) != {'status', 'reason', 'counts'}
            or type(value['reason']) is not str or not value['reason']):
        return False
    if value['status'] == 'unknown':
        return value['counts'] is None
    counts = value['counts']
    if (type(counts) is not dict or set(counts) != set(_LOADING_FIELDS)
            or any(type(counts[name]) is not int or counts[name] < 0 for name in _LOADING_FIELDS)):
        return False
    if value['status'] == 'reported-complete':
        return value['reason'] == 'all_loading_diagnostics_empty' and not any(counts.values())
    if value['status'] == 'reported-incomplete':
        return value['reason'] == 'nonempty_loading_diagnostics' and any(counts.values())
    return False


def _managed_profile_identity(profile: ManagedProducerProfile | None) -> str | None:
    if profile is None:
        return None
    if type(profile) is not ManagedProducerProfile:
        raise TypeError('managed profile must be an actual ManagedProducerProfile')
    if profile.known is not True or not is_sha256(profile.identity):
        return None
    return 'managed-profile-sha256:' + profile.identity


class SelectedAssetsObserver(AceStepAssetObserver):
    '''Selected-tree observer for the owned cold producer.

    A profile is only eligible after the session's final bookend. Loader
    completeness is reported by the trusted loader, not an attestation of
    neural state; neither this observer nor the profile performs warm lookup.
    '''

    capture_neural_loading_info = True

    def __init__(self, *, source_files: tuple[str | Path, ...], selected: SelectedAssets,
                 managed_profile: ManagedProducerProfile | None = None) -> None:
        identity = _managed_profile_identity(managed_profile)
        super().__init__(source_files=source_files, inventories=dict(selected.inventories),
                         source_identity=identity)
        self._selected = selected
        self._guard_errors = dict(selected.unknown)
        self._managed_profile = managed_profile if identity is not None else None
        self._profile_finalized = False

    def _finish_managed_profile(self, *, cancel_check: Callable[[], bool] | None = None) -> None:
        if self._managed_profile is None or self._profile_finalized:
            raise RuntimeError('managed profile bookend is unavailable or already closed')
        self._managed_profile.assert_unchanged(cancel_check=cancel_check)
        self._profile_finalized = True

    def loading_info(self, *, token: Any, role: str, info: Any, outcome: str) -> None:
        if role not in _NEURAL_ROLES:
            self._issue(role, 'unexpected neural loading-info role')
            return
        call = self._call(token, role)
        if call is None:
            return
        if 'loading_info' in call or call['after'] is not None:
            self._issue(role, 'duplicate or out-of-sequence loading-info observation')
            call['loading_info'] = _unknown_loading_info('observation_out_of_sequence')
            return
        call['loading_info'] = _loading_info_summary(info, outcome)

    def _selection(self, role: str, path: str | Path) -> dict[str, Any]:
        if role not in _ALL_ROLES:
            return super()._selection(role, path)
        if role in self._guard_errors:
            return _unknown_selection(self._guard_errors[role])
        try:
            checkpoint = self._selected.checkpoint
            if checkpoint is None:
                raise _Unknown('unsafe_path')
            _, actual, _ = _inside(checkpoint, path)
            if actual != self._selected.paths.get(role):
                raise _Unknown('loader_path_changed')
            if role == 'silence_latent':
                before = _file(checkpoint, actual)
                result = super()._selection(role, path)
                if result['failures'] or result['selected'] != 1 or len(result['files']) != 1:
                    raise _Unknown('asset_snapshot_unavailable')
                if _file(checkpoint, actual) != before:
                    raise _Unknown('tree_changed')
            else:
                before = _tree(checkpoint, actual)
                expected = self._selected.inventories.get(role)
                if expected is None or before.inventory != expected:
                    raise _Unknown('tree_changed')
                result = super()._selection(role, path)
                if (result['failures'] or result['selected'] != len(expected.files)
                        or len(result['files']) != len(expected.files)):
                    raise _Unknown('asset_snapshot_unavailable')
                if _tree(checkpoint, actual) != before:
                    raise _Unknown('tree_changed')
            return result
        except Exception as exc:
            reason = _reason(exc)
            self._guard_errors[role] = reason
            return _unknown_selection(reason)

    def report(self) -> AssetObservation:
        observed = super().report()
        document = observed.revisions.as_dict()
        record = observed.record
        for role, reason in sorted(self._guard_errors.items()):
            failure = _unknown_selection(reason)['failures'][0]
            document['roles'][role] = {
                'status': 'missing', 'selected': 0, 'files': [], 'failures': [failure],
            }
            record['inventories'].pop(role, None)
            message = role + ': selected_inventory_' + reason
            if message not in record['issues']:
                record['issues'].append(message)
        if self._guard_errors:
            document['revisions']['model_revision'] = {'status': 'unknown', 'value': None}
        loading_roles: dict[str, Any] = {}
        for role in _NEURAL_ROLES:
            calls = [call for call in record['calls'] if call['role'] == role]
            if (len(calls) != 1 or self._global_errors or self._role_errors[role]
                    or calls[0]['after'] is None or calls[0]['after']['outcome'] != 'ok'
                    or calls[0]['returned'] is None or calls[0]['post_error'] is not None):
                summary = _unknown_loading_info('loader_boundary_incomplete')
            else:
                summary = calls[0].get('loading_info')
                if not _valid_loading_summary(summary):
                    summary = _unknown_loading_info('loading_info_observation_missing_or_invalid')
            loading_roles[role] = summary
            if summary['status'] != 'reported-complete':
                record['issues'].append(
                    role + ': neural loading info ' + summary['status'] + ': ' + summary['reason'])
        statuses = [loading_roles[role]['status'] for role in _NEURAL_ROLES]
        loading_status = ('reported-complete' if all(status == 'reported-complete' for status in statuses)
                          else 'reported-incomplete' if 'reported-incomplete' in statuses
                          else 'unknown')
        record['neural_loading_info'] = {
            'scope': 'loader-reported-completeness-only',
            'status': loading_status, 'roles': loading_roles,
        }
        profile = self._managed_profile
        if profile is None:
            record['managed_profile'] = {'status': 'unknown', 'identity': None}
            record['source_identity'] = None
            record['issues'].append('active source identity is not fully verified')
        else:
            record['managed_profile'] = {
                'status': 'revalidated' if self._profile_finalized else 'captured',
                'identity': profile.identity, 'source_count': len(profile._source_files),
                'distribution_count': len(profile._dependency_names),
                'module_count': len(profile._module_origins),
            }
            if not self._profile_finalized:
                record['issues'].append('managed producer profile was not revalidated')
            if loading_status != 'reported-complete':
                document['revisions']['model_revision'] = {'status': 'unknown', 'value': None}
        labels = document['revisions']
        reusable = (
            profile is not None and self._profile_finalized
            and observed.selected_assets_complete is True and not self._guard_errors
            and loading_status == 'reported-complete'
            and all(labels[name].get('status') == 'declared'
                    and isinstance(labels[name].get('value'), str) and labels[name]['value']
                    for name in ('source_revision', 'model_revision'))
        )
        if not reusable:
            document['revisions']['source_revision'] = {'status': 'unknown', 'value': None}
        record['selected_assets_unknown'] = dict(sorted(self._guard_errors.items()))
        return AssetObservation(RevisionEvidence(canonical_bytes(document)), reusable, canonical_bytes(record))
