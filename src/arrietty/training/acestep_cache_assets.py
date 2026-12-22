'''Bounded ACE-Step load observations and an owned-process Torch math context.

A DirectoryInventory is an explicit owner declaration, not a discovered tree
or proof of what a model loaded. Source paths are likewise an explicit active
source declaration. This module never downloads models or enumerates devices.
It does not construct ProducerEvidence or make cache decisions.
'''
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Mapping
from concurrent.futures import CancelledError as FutureCancelledError
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from arrietty.artifact_contracts import ValidationReport
from arrietty.cache_integrity import canonical_bytes
from arrietty.training.acestep_cache_pipeline import FileSnapshot, REQUIRED_ROLES
from arrietty.training.cache_evidence import RevisionEvidence


logger = logging.getLogger(__name__)
_MODEL_ROLES = ('vae', 'text_encoder', 'tokenizer', 'condition_encoder', 'silence_latent')
_DIRECTORY_ROLES = frozenset(_MODEL_ROLES) - {'silence_latent'}
_SENSITIVE = frozenset({
    '.git', '.ssh', '.aws', '.netrc', 'credentials', 'credentials.json',
    'auth.json', 'token', 'token.txt', 'token.json', 'access_token',
})


def _sensitive(parts: tuple[str, ...]) -> bool:
    for part in parts:
        lower = part.lower()
        if lower in _SENSITIVE or lower.startswith('.env') or lower.endswith(('.pem', '.key', '.p12')):
            return True
    return False


def _asset_name(name: str) -> None:
    if (type(name) is not str or not name or len(name) > 4096 or chr(92) in name
            or ':' in name or any(ord(char) < 32 for char in name)):
        raise ValueError('invalid relative asset filename')
    path = Path(name)
    if path.is_absolute() or path.anchor or not path.parts or '..' in path.parts or _sensitive(path.parts):
        raise ValueError('asset filename is unsafe or credential-related')


@dataclass(frozen=True, slots=True)
class DirectoryInventory:
    '''Owner-declared relevant directory superset, expressed as relative files.

    No directory walk is performed. The owner must include every relevant file,
    including configuration, weight shards, indexes, and applicable local code.
    This assertion is not evidence that any listed file was loaded.
    '''
    files: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.files) is not tuple or len(self.files) > 4096:
            raise TypeError('directory inventory must be a bounded tuple')
        for name in self.files:
            _asset_name(name)
        if len(set(self.files)) != len(self.files):
            raise ValueError('directory inventory contains duplicate names')
        object.__setattr__(self, 'files', tuple(sorted(self.files)))


def _failure(path: str | Path, error: str) -> dict[str, str]:
    return {'path': str(path), 'error': error}


def _known(value: Any) -> bool:
    return (type(value) is str and bool(value.strip())
            and value.strip().lower() not in {'unknown', 'unspecified', 'unresolved', 'partial', 'none'})


def _device(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?::[0-9]+)?', text) else None


def _dtype(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if re.fullmatch(r'torch[.][A-Za-z0-9_]+', text) else None


def _runtime(role: str, value: Any) -> dict[str, Any]:
    cls = type(value)
    result: dict[str, Any] = {
        'class': cls.__module__ + '.' + cls.__qualname__, 'status': 'unknown',
        'device': None, 'dtype': None, 'module_device': None, 'module_dtype': None,
        'parameter_devices': [], 'parameter_dtypes': [], 'buffer_devices': [],
        'buffer_dtypes': [], 'config_attention_implementation': None,
        'shape': None, 'errors': [],
    }
    errors = result['errors']
    if value is None:
        errors.append('returned_object_missing')
        return result
    if role == 'tokenizer':
        result['status'] = 'complete'
        return result
    try:
        if role == 'silence_latent':
            result['device'] = _device(value.device)
            result['dtype'] = _dtype(value.dtype)
            result['shape'] = [int(part) for part in value.shape]
            if (result['device'] is None or result['dtype'] is None
                    or any(part < 0 for part in result['shape'])):
                errors.append('tensor_runtime_metadata_missing')
        else:
            parameters = list(value.parameters())
            buffers = list(value.buffers())
            parameter_devices = [_device(item.device) for item in parameters]
            parameter_dtypes = [_dtype(item.dtype) for item in parameters]
            buffer_devices = [_device(item.device) for item in buffers]
            buffer_dtypes = [_dtype(item.dtype) for item in buffers]
            result['parameter_devices'] = sorted({item for item in parameter_devices if item is not None})
            result['parameter_dtypes'] = sorted({item for item in parameter_dtypes if item is not None})
            result['buffer_devices'] = sorted({item for item in buffer_devices if item is not None})
            result['buffer_dtypes'] = sorted({item for item in buffer_dtypes if item is not None})
            if parameters:
                result['device'] = parameter_devices[0]
                result['dtype'] = parameter_dtypes[0]
            if (not parameters or None in parameter_devices or None in parameter_dtypes
                    or None in buffer_devices or None in buffer_dtypes
                    or len(result['parameter_devices']) != 1 or len(result['parameter_dtypes']) != 1
                    or any(item != result['device'] for item in buffer_devices)):
                errors.append('parameter_or_buffer_runtime_metadata_missing_or_mixed')
            result['module_device'] = _device(getattr(value, 'device', None))
            result['module_dtype'] = _dtype(getattr(value, 'dtype', None))
            if role == 'vae' and result['module_dtype'] != result['dtype']:
                errors.append('vae_dtype_property_missing_or_mixed')
            config = getattr(value, 'config', None)
            if isinstance(config, Mapping):
                attention = config.get('_attn_implementation')
                if attention is None:
                    attention = config.get('attn_implementation')
            else:
                attention = getattr(config, '_attn_implementation', None)
                if attention is None:
                    attention = getattr(config, 'attn_implementation', None)
            if (_known(attention) and len(attention) <= 80
                    and re.fullmatch(r'[A-Za-z0-9_.-]+', attention)):
                result['config_attention_implementation'] = attention
            else:
                errors.append('config_attention_implementation_unavailable')
    except (AsyncCancelledError, FutureCancelledError):
        raise
    except Exception as exc:
        errors.append('runtime_readback_error:' + type(exc).__name__)
    result['status'] = 'complete' if not errors else 'unknown'
    return result


@dataclass(frozen=True, slots=True)
class AssetObservation:
    '''Selected-file boundary observation, not a training or cache receipt.

    issues includes non-gating runtime diagnostics. Inspect selected-file and
    revision validity directly rather than treating issue-list emptiness as a
    file-validity test. Runtime observations do not attest loaded model state.
    '''
    revisions: RevisionEvidence
    selected_assets_complete: bool
    _record: bytes

    @property
    def record(self) -> dict[str, Any]:
        return json.loads(self._record.decode('utf-8'))

    @property
    def issues(self) -> tuple[str, ...]:
        return tuple(self.record['issues'])

    @property
    def runtime_issues(self) -> tuple[dict[str, Any], ...]:
        '''Unknown readbacks identified by role, call, and boundary.'''
        return tuple(self.record['runtime_issues'])

    @property
    def returns(self) -> dict[str, Any]:
        calls = self.record['calls']
        result: dict[str, Any] = {}
        for role in _MODEL_ROLES:
            matches = [call['returned']['runtime'] for call in calls
                       if call['role'] == role and call['returned'] is not None]
            result[role] = matches[0] if len(matches) == 1 else None
        return result

    @property
    def loaded_model_provenance(self) -> ValidationReport:
        return ValidationReport('unknown', (
            'selected files and loader boundaries do not attest in-memory model state',
        ))


class AceStepAssetObserver:
    '''Single-run collector for the actual vendor loader callbacks.

    source_files must explicitly name the active producer helper sources,
    including the actual model_loader.py. inventories declares the relevant
    directory superset for each directory role. Neither declaration is verified
    as exhaustive. silence_latent is selected from the actual torch.load path.
    report() only assembles boundary-time observations; it does not rescan.
    '''

    def __init__(
        self, *, source_files: tuple[str | Path, ...],
        inventories: dict[str, DirectoryInventory], source_identity: str | None = None,
    ) -> None:
        if type(source_files) is not tuple or len(source_files) > 256:
            raise TypeError('source_files must be a bounded tuple')
        paths: list[Path] = []
        for raw in source_files:
            if not isinstance(raw, (str, Path)):
                raise TypeError('source files must be paths')
            path = Path(raw).absolute()
            if path.suffix.lower() != '.py' or _sensitive(path.parts):
                raise ValueError('source selection must name non-credential Python files')
            paths.append(path)
        if len(set(paths)) != len(paths):
            raise ValueError('source files contain duplicates')
        if type(inventories) is not dict or any(
            role not in _DIRECTORY_ROLES or not isinstance(value, DirectoryInventory)
            for role, value in inventories.items()
        ):
            raise TypeError('inventories must map directory roles to DirectoryInventory values')
        if source_identity is not None and (
            type(source_identity) is not str
            or not re.fullmatch(r'[A-Za-z0-9_.:+-]{1,200}', source_identity)
        ):
            raise ValueError('source_identity must be a short non-secret source identifier')
        self._source_paths = tuple(sorted(paths, key=str))
        self._inventories = dict(inventories)
        self._source_identity = source_identity
        self._source_baseline: dict[str, Any] | None = None
        self._source_errors: list[str] = []
        self._role_errors: dict[str, list[str]] = {role: [] for role in _MODEL_ROLES}
        self._global_errors: list[str] = []
        self._missing: dict[str, list[dict[str, str]]] = {}
        self._calls: list[dict[str, Any]] = []

    def _issue(self, role: str, message: str) -> None:
        if role in self._role_errors:
            self._role_errors[role].append(message)
        else:
            self._global_errors.append('unknown observer role')

    def _sources(self, source_path: str | Path) -> dict[str, Any]:
        files: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        for path in self._source_paths:
            try:
                resolved = path.resolve(strict=True)
                if not resolved.is_file():
                    raise OSError('source is not a file')
                files.append(FileSnapshot.capture(resolved).fingerprint())
            except (OSError, ValueError, UnicodeError) as exc:
                failures.append(_failure(path, type(exc).__name__))
        if len({item['path'] for item in files}) != len(files):
            failures.append(_failure('(source selection)', 'DuplicateResolvedSource'))
        loader_path = Path(source_path).absolute()
        try:
            loader_path = Path(source_path).resolve(strict=True)
            if str(loader_path) not in {item['path'] for item in files}:
                failures.append(_failure(loader_path, 'LoaderSourceNotSelected'))
        except (OSError, ValueError, UnicodeError) as exc:
            failures.append(_failure(loader_path, type(exc).__name__))
        if not self._source_paths:
            failures.append(_failure('(source selection)', 'SourceInventoryMissing'))
        return {'path': str(loader_path), 'selected': len(self._source_paths),
                'files': files, 'failures': failures}

    def _selection(self, role: str, path: str | Path) -> dict[str, Any]:
        inventory = self._inventories.get(role)
        count = 1 if role == 'silence_latent' else len(inventory.files) if inventory else 0
        raw = Path(path).absolute()
        files: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        try:
            root = Path(path).resolve(strict=True)
            if role == 'silence_latent':
                if not root.is_file():
                    raise OSError('silence path is not a file')
                files.append(FileSnapshot.capture(root).fingerprint())
            else:
                if not root.is_dir():
                    raise OSError('load path is not a directory')
                if inventory is None or not inventory.files:
                    failures.append(_failure(root, 'DirectoryInventoryMissing'))
                else:
                    for name in inventory.files:
                        candidate = root / name
                        try:
                            resolved = candidate.resolve(strict=True)
                            if not resolved.is_relative_to(root):
                                failures.append(_failure(candidate, 'OutsideDirectory'))
                                continue
                            if not resolved.is_file():
                                raise OSError('selected asset is not a file')
                            files.append(FileSnapshot.capture(resolved).fingerprint())
                        except (OSError, ValueError, UnicodeError) as exc:
                            failures.append(_failure(candidate, type(exc).__name__))
        except (OSError, ValueError, UnicodeError) as exc:
            root = raw
            failures.append(_failure(raw, type(exc).__name__))
        if len({item['path'] for item in files}) != len(files):
            failures.append(_failure(root, 'DuplicateResolvedAsset'))
        return {'path': str(root), 'selected': count, 'files': files, 'failures': failures}

    def _point(self, role: str, path: str | Path, source_path: str | Path) -> dict[str, Any]:
        selection = self._selection(role, path)
        source = self._sources(source_path)
        if selection['failures']:
            self._issue(role, 'selected files unavailable')
        if source['failures']:
            self._source_errors.append('source selection unavailable')
        if self._source_baseline is None:
            self._source_baseline = source
        elif canonical_bytes(source) != canonical_bytes(self._source_baseline):
            self._source_errors.append('source snapshots changed across boundaries')
        return {'selection': selection, 'source': source}

    def before_load(
        self, *, role: str, path: str | Path, operation: str,
        options: dict[str, Any], source_path: str | Path,
    ) -> int:
        if role not in _MODEL_ROLES or operation != (
            'torch.load' if role == 'silence_latent' else 'from_pretrained'
        ):
            raise ValueError('unexpected asset load boundary')
        safe_options: dict[str, Any] = {}
        for key, value in options.items():
            if (key in {'attn_implementation', 'trust_remote_code', 'dtype', 'weights_only'}
                    and type(value) in (str, bool, int)
                    and (type(value) is not str or re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', value))):
                safe_options[key] = value
            else:
                self._issue(role, 'call option metadata unavailable')
        token = len(self._calls)
        self._calls.append({
            'id': token, 'role': role, 'operation': operation, 'options': safe_options,
            'before': self._point(role, path, source_path), 'after': None,
            'returned': None, 'post_error': None,
        })
        return token

    def _call(self, token: Any, role: str) -> dict[str, Any] | None:
        if (type(token) is not int or token < 0 or token >= len(self._calls)
                or self._calls[token]['role'] != role):
            self._issue(role, 'matching before boundary missing')
            return None
        return self._calls[token]

    def _compare(self, role: str, call: dict[str, Any], point: dict[str, Any]) -> None:
        if canonical_bytes(call['before']['selection']) != canonical_bytes(point['selection']):
            self._issue(role, 'selected files changed across load boundary')

    def after_load(
        self, *, token: Any, role: str, path: str | Path, source_path: str | Path,
        value: Any, error_type: str | None,
    ) -> None:
        call = self._call(token, role)
        if call is None:
            return
        if call['after'] is not None:
            self._issue(role, 'duplicate after boundary')
            return
        point = self._point(role, path, source_path)
        self._compare(role, call, point)
        if error_type is not None:
            self._issue(role, 'loader call failed')
        elif value is None:
            self._issue(role, 'loader returned object missing')
        call['after'] = {
            'point': point, 'outcome': 'error' if error_type is not None else 'ok',
            'error_type': error_type, 'runtime': None if error_type is not None else _runtime(role, value),
        }

    def returned(self, *, role: str, path: str | Path, source_path: str | Path, value: Any) -> None:
        matches = [call for call in self._calls if call['role'] == role
                   and call['after'] is not None and call['after']['outcome'] == 'ok'
                   and call['returned'] is None]
        if not matches:
            self._issue(role, 'matching successful load missing at return')
            return
        call = matches[-1]
        point = self._point(role, path, source_path)
        self._compare(role, call, point)
        runtime = _runtime(role, value)
        if value is None:
            self._issue(role, 'returned object missing')
        call['returned'] = {'point': point, 'runtime': runtime}

    def failed(
        self, *, role: str, path: str | Path, source_path: str | Path,
        stage: str, error_type: str,
    ) -> None:
        self._issue(role, 'post-load stage failed:' + stage + ':' + error_type)
        point = self._point(role, path, source_path)
        matches = [call for call in self._calls if call['role'] == role]
        if matches:
            self._compare(role, matches[-1], point)
            matches[-1]['post_error'] = {'stage': stage, 'error_type': error_type, 'point': point}

    def missing(self, *, role: str, path: str | Path, reason: str) -> None:
        self._issue(role, 'loader reported missing asset:' + reason)
        self._missing.setdefault(role, []).append({'path': str(Path(path).absolute()), 'reason': reason})

    def observation_error(self, *, event: str, role: str | None, error_type: str) -> None:
        message = 'observer_error:' + event + ':' + error_type
        self._global_errors.append(message)
        if role in self._role_errors:
            self._role_errors[role].append(message)

    @staticmethod
    def _role_document(selection: dict[str, Any] | None, errors: list[str]) -> dict[str, Any]:
        if selection is None:
            selected, files, failures, path = 0, [], [], '(not observed)'
        else:
            selected = selection['selected']
            files = list(selection['files'])
            failures = list(selection['failures'])
            path = selection['path']
        failures.extend(_failure(path, error) for error in sorted(set(errors)))
        status = ('complete' if selected > 0 and len(files) == selected and not failures
                  else 'partial' if files else 'missing')
        return {'status': status, 'selected': selected, 'files': files, 'failures': failures}

    def report(self) -> AssetObservation:
        source_errors = list(self._source_errors)
        if not self._calls:
            source_errors.append('no source boundary observed')
        if any(call['after'] is None for call in self._calls):
            source_errors.append('source boundary still open')
        roles: dict[str, Any] = {
            'preprocess': self._role_document(self._source_baseline, source_errors),
        }
        for role in _MODEL_ROLES:
            calls = [call for call in self._calls if call['role'] == role]
            errors = list(self._role_errors[role])
            if len(calls) != 1:
                errors.append('expected exactly one loader boundary for role')
            for call in calls:
                if call['after'] is None:
                    errors.append('loader boundary still open')
                elif call['after']['outcome'] != 'ok':
                    errors.append('loader boundary failed')
                elif call['returned'] is None:
                    errors.append('loader return not observed')
            selection = calls[0]['before']['selection'] if calls else None
            roles[role] = self._role_document(selection, errors)
        source_label = None
        if roles['preprocess']['status'] == 'complete':
            material = {'kind': 'selected-active-source-files-v1', 'identity': self._source_identity,
                        'files': roles['preprocess']['files']}
            source_label = 'selected-source-sha256:' + hashlib.sha256(canonical_bytes(material)).hexdigest()
        model_label = None
        if all(roles[role]['status'] == 'complete' for role in _MODEL_ROLES):
            material = {'kind': 'selected-model-assets-v1',
                        'roles': {role: roles[role]['files'] for role in sorted(_MODEL_ROLES)}}
            model_label = 'selected-assets-sha256:' + hashlib.sha256(canonical_bytes(material)).hexdigest()
        def label(value: str | None) -> dict[str, Any]:
            return {'status': 'declared' if value is not None else 'unknown', 'value': value}
        document = {
            'version': 1, 'required_roles': sorted(REQUIRED_ROLES),
            'required_revisions': ['model_revision', 'source_revision'], 'roles': roles,
            'revisions': {'source_revision': label(source_label), 'model_revision': label(model_label)},
            'transform': {'revision': label(None), 'parameters': None},
        }
        issues = list(self._global_errors)
        for role in sorted(roles):
            if roles[role]['status'] != 'complete':
                issues.append(role + ': ' + roles[role]['status'])
                issues.extend(role + ': ' + failure['error'] for failure in roles[role]['failures'])
        runtime_issues: list[dict[str, Any]] = []
        for call in self._calls:
            for boundary, event in (('after_load', call['after']), ('returned', call['returned'])):
                if event is None or event['runtime'] is None:
                    continue
                runtime = event['runtime']
                if runtime['status'] == 'complete':
                    continue
                errors = list(runtime['errors'])
                runtime_issues.append({
                    'role': call['role'], 'call_id': call['id'], 'boundary': boundary,
                    'status': runtime['status'], 'errors': errors,
                })
                issues.append(call['role'] + ': ' + boundary + ' runtime metadata unknown')
                issues.extend(call['role'] + ': ' + boundary + ' runtime: ' + error for error in errors)
        record = {
            'version': 1, 'source_identity': self._source_identity,
            'source_paths': [str(path) for path in self._source_paths],
            'inventories': {role: {'kind': 'declared_directory_inventory', 'files': list(inv.files)}
                            for role, inv in sorted(self._inventories.items())},
            'calls': self._calls, 'missing': self._missing, 'issues': issues,
            'runtime_issues': runtime_issues,
            'loaded_model_provenance': 'unknown',
        }
        complete = not self._global_errors and all(
            roles[role]['status'] == 'complete' for role in REQUIRED_ROLES
        )
        return AssetObservation(RevisionEvidence(canonical_bytes(document)), complete, canonical_bytes(record))


_MATH_LOCK = threading.RLock()
_MATH_KEYS = (
    'deterministic_algorithms', 'deterministic_warn_only', 'matmul_precision', 'allow_tf32',
    'cudnn_allow_tf32', 'cudnn_deterministic', 'cudnn_benchmark', 'cudnn_enabled',
)
_TARGET = {
    'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'matmul_precision': 'highest', 'allow_tf32': False, 'cudnn_allow_tf32': False,
    'cudnn_deterministic': True, 'cudnn_benchmark': False,
}


def _read_math(torch: Any) -> tuple[dict[str, Any], list[str]]:
    readers = {
        'deterministic_algorithms': lambda: torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': lambda: torch.is_deterministic_algorithms_warn_only_enabled(),
        'matmul_precision': lambda: torch.get_float32_matmul_precision(),
        'allow_tf32': lambda: torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': lambda: torch.backends.cudnn.allow_tf32,
        'cudnn_deterministic': lambda: torch.backends.cudnn.deterministic,
        'cudnn_benchmark': lambda: torch.backends.cudnn.benchmark,
        'cudnn_enabled': lambda: torch.backends.cudnn.enabled,
    }
    values: dict[str, Any] = {key: None for key in _MATH_KEYS}
    issues: list[str] = []
    for key, read in readers.items():
        try:
            value = read()
            valid = (type(value) is str and value in ('highest', 'high', 'medium')
                     if key == 'matmul_precision' else type(value) is bool)
            if not valid:
                issues.append(key + ': unsupported value')
            else:
                values[key] = value
        except Exception as exc:
            issues.append(key + ': ' + type(exc).__name__)
    return values, issues


def _configure_math(torch: Any) -> None:
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _math_issue(
    issues: list[str], signals: list[BaseException], label: str, exc: BaseException,
) -> None:
    issues.append(label + type(exc).__name__)
    if not isinstance(exc, Exception):
        signals.append(exc)


def _restore_read(
    torch: Any, issues: list[str], signals: list[BaseException],
) -> dict[str, Any]:
    try:
        values, read_issues = _read_math(torch)
        issues.extend(read_issues)
        return values
    except BaseException as exc:
        _math_issue(issues, signals, 'math restore readback error:', exc)
        return {key: None for key in _MATH_KEYS}


def _restore_action(
    name: str, action: Any, issues: list[str], signals: list[BaseException],
) -> None:
    try:
        action()
    except BaseException as exc:
        _math_issue(issues, signals, name + ' restore: ', exc)


def _restore_pass(
    torch: Any, prior: dict[str, Any], current: dict[str, Any],
    issues: list[str], signals: list[BaseException],
) -> dict[str, Any]:
    if (current.get('deterministic_algorithms') != prior['deterministic_algorithms']
            or current.get('deterministic_warn_only') != prior['deterministic_warn_only']):
        _restore_action('determinism', lambda: torch.use_deterministic_algorithms(
            prior['deterministic_algorithms'], warn_only=prior['deterministic_warn_only']), issues, signals)
    for field in ('enabled', 'allow_tf32', 'deterministic', 'benchmark'):
        key = 'cudnn_' + field
        if current.get(key) != prior[key]:
            _restore_action(key, lambda field=field, key=key: setattr(
                torch.backends.cudnn, field, prior[key]), issues, signals)
    if (current.get('allow_tf32') != prior['allow_tf32']
            or current.get('matmul_precision') != prior['matmul_precision']):
        _restore_action('allow_tf32', lambda: setattr(
            torch.backends.cuda.matmul, 'allow_tf32', prior['allow_tf32']), issues, signals)
        _restore_action('matmul_precision', lambda: torch.set_float32_matmul_precision(
            prior['matmul_precision']), issues, signals)
    final = _restore_read(torch, issues, signals)
    if (final.get('allow_tf32') != prior['allow_tf32']
            or final.get('matmul_precision') != prior['matmul_precision']):
        _restore_action('matmul_precision', lambda: torch.set_float32_matmul_precision(
            prior['matmul_precision']), issues, signals)
        _restore_action('allow_tf32', lambda: setattr(
            torch.backends.cuda.matmul, 'allow_tf32', prior['allow_tf32']), issues, signals)
        final = _restore_read(torch, issues, signals)
    return final


def _finish_math_restore(
    torch: Any, prior: dict[str, Any], current: dict[str, Any],
    issues: list[str], signals: list[BaseException],
) -> tuple[dict[str, Any], list[str], list[BaseException]]:
    if not issues and current == prior:
        return current, issues, signals
    final = _restore_pass(torch, prior, current, issues, signals)
    # A control signal may have interrupted a setter before it changed a flag.
    # Retry missing flags once, after attempting the other independent flags.
    if signals and final != prior:
        final = _restore_pass(torch, prior, final, issues, signals)
    if final != prior:
        issues.append('prior math flags were not restored')
    return final, issues, signals


def _restore_math(
    torch: Any, prior: dict[str, Any],
) -> tuple[dict[str, Any], list[str], list[BaseException]]:
    '''Restore independently and defer control signals until cleanup is complete.'''
    issues: list[str] = []
    signals: list[BaseException] = []
    current = _restore_read(torch, issues, signals)
    return _finish_math_restore(torch, prior, current, issues, signals)


def _best_effort_math_restore(
    torch: Any, prior: dict[str, Any],
) -> tuple[dict[str, Any], list[str], list[BaseException]]:
    try:
        return _restore_math(torch, prior)
    except BaseException as exc:
        # Even an unexpected failure of the restoration routine must not prevent
        # attempts on the individual flags.
        issues: list[str] = []
        signals: list[BaseException] = []
        _math_issue(issues, signals, 'math restore error:', exc)
        unknown = {key: None for key in _MATH_KEYS}
        return _finish_math_restore(torch, prior, unknown, issues, signals)


def _add_math_notes(error: BaseException, issues: list[str], restore_failed: bool) -> None:
    messages = ['Torch math-policy cleanup: ' + issue for issue in issues]
    if restore_failed:
        messages.append('Torch math-policy restoration failed; receipt is unknown.')
    for message in messages:
        try:
            add_note = getattr(error, 'add_note', None)
            if add_note is not None:
                add_note(message)
            else:
                notes = getattr(error, '__notes__', None)
                if notes is None:
                    setattr(error, '__notes__', [message])
                else:
                    notes.append(message)
        except BaseException:
            # Adding a secondary note must never replace the primary exception.
            pass


class MathPolicyChanged(RuntimeError):
    pass


class MathPolicyUnavailable(RuntimeError):
    def __init__(self, receipt: MathPolicyReceipt) -> None:
        super().__init__('Torch math policy is unknown or could not be configured')
        self.receipt = receipt


class MathPolicyRestoreError(RuntimeError):
    def __init__(self, receipt: MathPolicyReceipt) -> None:
        super().__init__('Torch math policy could not be restored exactly')
        self.receipt = receipt


class MathPolicyReceipt:
    def __init__(self, prior: dict[str, Any], torch: Any = None) -> None:
        self._prior = dict(prior)
        self._readback = dict(prior)
        self._end: dict[str, Any] | None = None
        self._restored: dict[str, Any] | None = None
        self._issues: list[str] = []
        self._closed = False
        self._torch = torch

    @property
    def prior(self) -> dict[str, Any]:
        return dict(self._prior)

    @property
    def readback(self) -> dict[str, Any]:
        return dict(self._readback)

    @property
    def end(self) -> dict[str, Any] | None:
        return None if self._end is None else dict(self._end)

    @property
    def restored(self) -> dict[str, Any] | None:
        return None if self._restored is None else dict(self._restored)

    @property
    def issues(self) -> tuple[str, ...]:
        return tuple(self._issues)

    @property
    def execution_policy(self) -> dict[str, Any] | None:
        if (not self._closed or self._issues or self._end != self._readback
                or self._restored != self._prior
                or any(self._readback.get(key) != value for key, value in _TARGET.items())):
            return None
        return dict(self._readback)

    @property
    def status(self) -> str:
        if not self._closed:
            return 'open'
        return 'complete' if self.execution_policy is not None else 'unknown'

    def assert_unchanged(self) -> None:
        if self._closed or self._torch is None:
            raise RuntimeError('math policy context is not active')
        current, issues = _read_math(self._torch)
        if issues or current != self._readback:
            self._issues.extend(issues)
            self._issues.append('math policy changed during producer context')
            raise MathPolicyChanged('Torch math policy changed during producer context')


@contextmanager
def deterministic_math_policy(
    *, configure: bool = False, torch_module: Any = None,
) -> Iterator[MathPolicyReceipt]:
    '''Capture and restore process flags; optionally apply the explicit policy.

    execution_policy becomes available only after a stable, successful exit and
    exact restoration. The owner must serialize other users of process flags.
    torch_module is injectable for CPU-only tests; the default imports Torch lazily.
    '''
    if type(configure) is not bool:
        raise TypeError('configure must be a boolean')
    with _MATH_LOCK:
        if torch_module is None:
            try:
                import torch as torch_module
            except (ImportError, OSError) as exc:
                receipt = MathPolicyReceipt({key: None for key in _MATH_KEYS})
                receipt._issues.append('Torch unavailable:' + type(exc).__name__)
                receipt._closed = True
                raise MathPolicyUnavailable(receipt) from exc
        prior, issues = _read_math(torch_module)
        receipt = MathPolicyReceipt(prior, torch_module)
        if issues:
            receipt._issues.extend(issues)
            receipt._closed = True
            receipt._torch = None
            raise MathPolicyUnavailable(receipt)
        try:
            if configure:
                _configure_math(torch_module)
            during, issues = _read_math(torch_module)
            receipt._readback = during
            if issues:
                receipt._issues.extend(issues)
                raise RuntimeError('math readback unavailable')
            if configure and any(during[key] != value for key, value in _TARGET.items()):
                raise RuntimeError('requested math policy was not applied')
            if not configure and during != prior:
                receipt._issues.append('math flags changed during context entry')
        except BaseException as exc:
            receipt._issues.append('math setup error:' + type(exc).__name__)
            cleanup_start = len(receipt._issues)
            signals: list[BaseException] = []
            try:
                receipt._readback, read_issues = _read_math(torch_module)
                receipt._issues.extend(read_issues)
            except BaseException as read_exc:
                _math_issue(receipt._issues, signals, 'math readback error:', read_exc)
            try:
                receipt._restored, restore_issues, restore_signals = _best_effort_math_restore(torch_module, prior)
                receipt._issues.extend(restore_issues)
                signals.extend(restore_signals)
            except BaseException as restore_exc:
                _math_issue(receipt._issues, signals, 'math restore error:', restore_exc)
            receipt._closed = True
            receipt._torch = None
            restore_failed = receipt._restored != prior
            if not isinstance(exc, Exception):
                _add_math_notes(exc, receipt._issues[cleanup_start:], restore_failed)
                raise
            if signals:
                signal = signals[0]
                _add_math_notes(signal, receipt._issues[cleanup_start - 1:], restore_failed)
                raise signal
            raise MathPolicyUnavailable(receipt) from exc
        body_error: BaseException | None = None
        try:
            yield receipt
        except BaseException as exc:
            body_error = exc
            receipt._issues.append('producer exception:' + type(exc).__name__)
            raise
        finally:
            cleanup_start = len(receipt._issues)
            signals = []
            try:
                receipt._end, end_issues = _read_math(torch_module)
                receipt._issues.extend(end_issues)
                if receipt._end != receipt._readback:
                    receipt._issues.append('math flags changed during producer context')
            except BaseException as exc:
                _math_issue(receipt._issues, signals, 'math end readback error:', exc)
            try:
                receipt._restored, restore_issues, restore_signals = _best_effort_math_restore(torch_module, prior)
                receipt._issues.extend(restore_issues)
                signals.extend(restore_signals)
            except BaseException as exc:
                _math_issue(receipt._issues, signals, 'math restore error:', exc)
            receipt._closed = True
            receipt._torch = None
            restore_failed = receipt._restored != prior
            cleanup_issues = receipt._issues[cleanup_start:]
            if body_error is not None:
                _add_math_notes(body_error, cleanup_issues, restore_failed)
                if restore_failed:
                    try:
                        logger.error('Torch math-policy restoration failed while preserving producer exception')
                    except BaseException:
                        pass
            elif signals:
                signal = signals[0]
                _add_math_notes(signal, cleanup_issues, restore_failed)
                raise signal
            elif restore_failed:
                raise MathPolicyRestoreError(receipt)
