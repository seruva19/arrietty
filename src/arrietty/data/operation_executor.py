from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from arrietty.artifact_contracts import DatasetRef, Provenance
from arrietty.config import ConfigError, RunConfig
from arrietty.data import pipeline


PLAN_SCHEMA_VERSION = 1
PLAN_STEP_TYPE = 'dataset_operation_plan'
_MANIFEST_CONTRACT = {'kind': 'dataset_manifest', 'version': 1, 'format': 'csv'}
_OPERATIONS = {
    'dataset_filter': ('Dataset Filter', 'row_transform'),
    'group_split': ('Group Split', 'row_transform'),
    'duplicate_audit': ('Duplicate and Leakage Audit', 'observer'),
    'batch_segment_planner': ('Batch Segment Planner', 'observer'),
    'captioner': ('Captioner', 'row_transform'),
    'dataset_profile': ('Dataset Profile', 'observer'),
    'dataset_validator': ('Dataset Validator', 'observer'),
    'loudness_transform': ('Loudness Transform', 'audio_transform'),
    'audio_resample': ('Audio Resample', 'audio_transform'),
    'silence_trim': ('Silence Trim', 'audio_transform'),
    'preprocess_materialize': ('Preprocess Materialization', 'global_output_options'),
}
_FUSED_AUDIO_TYPES = {'audio_resample', 'silence_trim'}
_AUDIO_TYPES = _FUSED_AUDIO_TYPES | {'loudness_transform'}
_TOPOLOGY_FIELDS = {'depends_on', 'inputs', 'outputs', 'edges', 'next', 'parents'}


def _canonical(value: Any) -> str:
    def check(item: Any) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float) and math.isfinite(item):
            return
        if isinstance(item, list):
            for child in item:
                check(child)
            return
        if isinstance(item, dict) and all(isinstance(key, str) for key in item):
            for child in item.values():
                check(child)
            return
        raise ConfigError('Dataset operation data must contain finite JSON values and string object keys.')

    try:
        check(value)
        return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise ConfigError(f'Invalid dataset operation data: {exc}') from exc


def _identity(prefix: str, value: Any) -> str:
    return prefix + '-' + hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _check_contract(value: Any, location: str) -> None:
    if (
        not isinstance(value, dict)
        or type(value.get('version')) is not int
        or value != _MANIFEST_CONTRACT
    ):
        raise ConfigError(f'{location} must be the version 1 CSV dataset manifest contract.')


def _output_options(params: dict[str, Any]) -> dict[str, str]:
    manifest_name = Path(str(params.get('manifest_name', 'dataset.materialized.csv') or 'dataset.materialized.csv')).name
    audio_subdir = Path(str(params.get('audio_subdir', 'preprocessed_audio') or 'preprocessed_audio')).name
    if not manifest_name.lower().endswith('.csv'):
        raise ConfigError('Preprocess Materialization manifest_name must end with .csv')
    if audio_subdir in {'', '.', '..'}:
        raise ConfigError('Preprocess Materialization audio_subdir must name a directory inside the run directory.')
    return {'manifest_name': manifest_name, 'audio_subdir': audio_subdir}


def _validate_parameters(operation_type: str, params: dict[str, Any]) -> None:
    def integer(name: str, default: int) -> int:
        try:
            return int(params.get(name, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigError(f'{operation_type} parameter {name} must be an integer.') from exc

    def number(name: str, default: float) -> float:
        try:
            value = float(params.get(name, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigError(f'{operation_type} parameter {name} must be a finite number.') from exc
        if not math.isfinite(value):
            raise ConfigError(f'{operation_type} parameter {name} must be a finite number.')
        return value

    if operation_type == 'dataset_filter':
        mode = str(params.get('match_mode') or 'glob').strip().lower()
        if mode not in {'glob', 'contains', 'exact'}:
            raise ConfigError(f'Dataset Filter match_mode must be glob, contains, or exact, got {mode!r}.')
        integer('min_examples', 0)
    elif operation_type == 'batch_segment_planner':
        from arrietty.data.segment_planner import validate_segment_policy

        validate_segment_policy(params)
    elif operation_type == 'group_split':
        from arrietty.data.group_split import validate_group_split_params

        validate_group_split_params(params)
    elif operation_type == 'duplicate_audit':
        from arrietty.data.duplicate_audit import validate_duplicate_audit_params

        validate_duplicate_audit_params(params)
    elif operation_type == 'captioner':
        provider = str(params.get('provider', 'existing') or 'existing')
        if provider not in {'existing', 'filename', 'metadata', 'neural'}:
            raise ConfigError(f'Unsupported deterministic caption provider: {provider}')
    elif operation_type == 'dataset_profile':
        integer('preview_examples', 8)
    elif operation_type == 'audio_resample':
        if 'sample_rate' in params and integer('sample_rate', 0) <= 0:
            raise ConfigError('Audio Resample sample_rate must be positive.')
        channels = str(params.get('channels', 'stereo'))
        if channels not in {'mono', 'stereo'}:
            raise ConfigError(f'Audio Resample channels must be mono or stereo, got {channels}.')
    elif operation_type == 'loudness_transform':
        from arrietty.data.loudness_transform import validate_loudness_params

        validate_loudness_params(params)
    elif operation_type == 'silence_trim':
        threshold = number('threshold_db', -42.0)
        number('padding_ms', 120.0)
        try:
            10.0 ** (threshold / 20.0)
        except OverflowError as exc:
            raise ConfigError('Silence Trim threshold_db is out of range.') from exc
    elif operation_type == 'preprocess_materialize':
        _output_options(params)


@dataclass(frozen=True, slots=True)
class DatasetOperation:
    operation_id: str
    type: str
    version: int
    params: dict[str, Any]
    label: str
    effect: str
    legacy_extra: dict[str, Any]

    @property
    def input_contract(self) -> dict[str, Any]:
        return dict(_MANIFEST_CONTRACT)

    @property
    def output_contract(self) -> dict[str, Any]:
        return dict(_MANIFEST_CONTRACT)

    def to_dict(self) -> dict[str, Any]:
        return {
            'operation_id': self.operation_id,
            'type': self.type,
            'version': self.version,
            'params': copy.deepcopy(self.params),
            'label': self.label,
            'effect': self.effect,
            'input_contract': self.input_contract,
            'output_contract': self.output_contract,
            'legacy_extra': copy.deepcopy(self.legacy_extra),
        }


def _make_operation(position: int, operation_type: str, params: dict[str, Any], extra: dict[str, Any]) -> DatasetOperation:
    label, effect = _OPERATIONS[operation_type]
    if operation_type == 'batch_segment_planner' and params.get('output_mode', 'observer') == 'planning_rows':
        effect = 'planning_row_transform'
    if isinstance(extra.get('label'), str) and extra['label'].strip():
        label = extra['label']
    identity = _identity('op', {
        'position': position,
        'type': operation_type,
        'version': 1,
        'params': params,
        'input_contract': _MANIFEST_CONTRACT,
        'output_contract': _MANIFEST_CONTRACT,
    })
    return DatasetOperation(identity, operation_type, 1, copy.deepcopy(params), label, effect, copy.deepcopy(extra))


@dataclass(frozen=True, slots=True)
class DatasetOperationPlan:
    operations: tuple[DatasetOperation, ...]
    plan_id: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DatasetOperationPlan:
        if not isinstance(payload, dict) or any(not isinstance(key, str) for key in payload):
            raise ConfigError('Dataset operation plan must be an object with string keys.')
        version = payload.get('schema_version')
        if type(version) is not int or version != PLAN_SCHEMA_VERSION:
            raise ConfigError(f'Unsupported dataset operation plan schema_version: {version!r}; supported version is 1.')
        if payload.get('topology') != 'LINEAR':
            raise ConfigError('Dataset operation plans require LINEAR topology; branches, merges and cycles are not supported.')
        allowed = {'schema_version', 'topology', 'operations', 'plan_id', 'input_contract', 'output_contract'}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ConfigError(f'Unsupported LINEAR plan fields {unknown}; use an ordered sequence without edges or dependencies.')
        for name in ('input_contract', 'output_contract'):
            if name in payload:
                _check_contract(payload[name], f'Plan {name}')
        raw_operations = payload.get('operations')
        if not isinstance(raw_operations, list):
            raise ConfigError('A LINEAR dataset operation plan requires an operations list.')
        operations: list[DatasetOperation] = []
        operation_fields = {'operation_id', 'type', 'version', 'params', 'label', 'effect', 'input_contract', 'output_contract', 'legacy_extra'}
        for position, raw in enumerate(raw_operations, start=1):
            if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
                raise ConfigError(f'Dataset operation {position} must be an object with string keys.')
            unknown = sorted(set(raw) - operation_fields)
            if unknown:
                raise ConfigError(f'Dataset operation {position} has unsupported fields {unknown}; LINEAR operations cannot declare ports or dependencies.')
            operation_type = raw.get('type')
            if not isinstance(operation_type, str) or operation_type not in _OPERATIONS:
                raise ConfigError(f'Unsupported dataset operation at position {position}: {operation_type!r}.')
            operation_version = raw.get('version')
            if type(operation_version) is not int or operation_version != 1:
                raise ConfigError(f'Unsupported version for dataset operation {position} ({operation_type}): {operation_version!r}.')
            params = raw.get('params')
            extra = raw.get('legacy_extra', {})
            if not isinstance(params, dict) or not isinstance(extra, dict):
                raise ConfigError(f'Dataset operation {position} params and legacy_extra must be objects.')
            _canonical(params)
            _canonical(extra)
            if set(extra) & (_TOPOLOGY_FIELDS | {'type', 'params'}):
                raise ConfigError(f'Dataset operation {position} legacy metadata cannot declare topology or replace type/params.')
            _validate_parameters(operation_type, params)
            operation = _make_operation(position, operation_type, params, extra)
            expected = operation.to_dict()
            for name in ('input_contract', 'output_contract'):
                if name in raw:
                    _check_contract(raw[name], f'Operation {position} {name}')
            for name in ('operation_id', 'label', 'effect'):
                if name in raw and raw[name] != expected[name]:
                    raise ConfigError(f'Dataset operation {position} has inconsistent {name}.')
            operations.append(operation)
        prior_split = False
        for operation in operations:
            if operation.type == 'group_split':
                prior_split = True
            elif (
                operation.type == 'duplicate_audit'
                and operation.params.get('scope', 'current_rows') == 'last_split_all'
                and not prior_split
            ):
                raise ConfigError('Duplicate Audit last_split_all requires a preceding Group Split in the LINEAR plan.')
        body = {
            'schema_version': PLAN_SCHEMA_VERSION,
            'topology': 'LINEAR',
            'input_contract': dict(_MANIFEST_CONTRACT),
            'output_contract': dict(_MANIFEST_CONTRACT),
            'operations': [operation.to_dict() for operation in operations],
        }
        plan_id = _identity('plan', body)
        if 'plan_id' in payload and payload['plan_id'] != plan_id:
            raise ConfigError('Dataset operation plan_id does not match its ordered operations.')
        return cls(tuple(operations), plan_id)

    @classmethod
    def from_legacy(cls, steps: list[dict[str, Any]]) -> DatasetOperationPlan:
        if not isinstance(steps, list):
            raise ConfigError('Legacy preprocess_steps must be a list.')
        operations: list[dict[str, Any]] = []
        for position, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                raise ConfigError(f'Legacy preprocess step {position} must be an object.')
            params = step.get('params')
            if params is None:
                params = {}
            extra = {key: value for key, value in step.items() if key not in {'type', 'params'}}
            operations.append({'type': step.get('type'), 'version': 1, 'params': params, 'legacy_extra': extra})
        return cls.from_dict({'schema_version': PLAN_SCHEMA_VERSION, 'topology': 'LINEAR', 'operations': operations})

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': PLAN_SCHEMA_VERSION,
            'topology': 'LINEAR',
            'input_contract': dict(_MANIFEST_CONTRACT),
            'output_contract': dict(_MANIFEST_CONTRACT),
            'operations': [operation.to_dict() for operation in self.operations],
            'plan_id': self.plan_id,
        }

    def to_legacy_steps(self) -> list[dict[str, Any]]:
        return [
            {'type': operation.type, 'params': copy.deepcopy(operation.params), **copy.deepcopy(operation.legacy_extra)}
            for operation in self.operations
        ]

    def as_preprocess_steps(self) -> list[dict[str, Any]]:
        return [{'type': PLAN_STEP_TYPE, 'params': self.to_dict()}]


def plan_from_preprocess_steps(steps: list[dict[str, Any]]) -> DatasetOperationPlan:
    if not isinstance(steps, list):
        raise ConfigError('preprocess_steps must be a list.')
    carriers = [step for step in steps if isinstance(step, dict) and step.get('type') == PLAN_STEP_TYPE]
    if carriers:
        if len(steps) != 1 or len(carriers) != 1:
            raise ConfigError('A typed dataset operation plan must be the only preprocess_steps entry.')
        return DatasetOperationPlan.from_dict(carriers[0].get('params'))
    return DatasetOperationPlan.from_legacy(steps)


def _candidate(preferred: Path, number: int) -> Path:
    if number == 0:
        return preferred
    return preferred.with_name(f'{preferred.stem}-{number}{preferred.suffix}')


def _unused_path(preferred: Path) -> Path:
    number = 0
    while True:
        candidate = _candidate(preferred, number)
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        number += 1


def _reserve_path(preferred: Path) -> Path:
    preferred.parent.mkdir(parents=True, exist_ok=True)
    number = 0
    while True:
        candidate = _candidate(preferred, number)
        try:
            with candidate.open('xb'):
                pass
            return candidate
        except FileExistsError:
            number += 1


def _stage_manifest(
    preferred: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str],
    owned: list[tuple[Path, int, int]],
) -> tuple[Path, int, int]:
    preferred.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix='.dataset-pending-', suffix='.tmp', dir=preferred.parent)
    path = Path(raw_path)
    with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
        info = os.fstat(handle.fileno())
        if not info.st_ino:
            raise ConfigError('Dataset manifest publication requires stable filesystem identities.')
        record = (path, int(info.st_dev), int(info.st_ino))
        owned.append(record)
        pipeline._write_manifest_to_handle(handle, rows, fieldnames=fieldnames)
    return record


def _remove_owned(record: tuple[Path, int, int]) -> None:
    path, device, inode = record
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if (int(info.st_dev), int(info.st_ino)) == (device, inode):
        path.unlink()


def _manifest_rows(rows: list[dict[str, str]], source_dir: Path, config: RunConfig) -> list[dict[str, str]]:
    path_columns = {'audio_path', 'lyrics_path'}
    if config.trainer.backend == 'yue2':
        path_columns.update({
            str(getattr(config.yue2, 'semantic_tokens_column', 'semantic_tokens_path')),
            str(getattr(config.yue2, 'latents_column', 'latents_path')),
        })
    result: list[dict[str, str]] = []
    for row in rows:
        output = dict(row)
        for key, value in row.items():
            if not isinstance(key, str) or not isinstance(value, str) or not value.strip():
                continue
            if key not in path_columns and not key.casefold().endswith('_path'):
                continue
            path = Path(value.strip())
            if not path.is_absolute():
                output[key] = str((source_dir / path).resolve())
        result.append(output)
    return result


def _execute_dataset_operation_plan(
    config: RunConfig,
    run_dir: Path,
    plan: DatasetOperationPlan | dict[str, Any],
    *,
    _owned_files: list[tuple[Path, int, int]],
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    planning_only: bool = False,
) -> dict[str, Any]:
    if isinstance(plan, DatasetOperationPlan):
        plan = DatasetOperationPlan.from_dict(plan.to_dict())
    else:
        plan = DatasetOperationPlan.from_dict(plan)
    if type(planning_only) is not bool:
        raise ConfigError('planning_only must be a boolean.')
    planning_rows = any(
        operation.type == 'batch_segment_planner'
        and operation.params.get('output_mode', 'observer') == 'planning_rows'
        for operation in plan.operations
    )
    if planning_rows and not planning_only:
        raise ConfigError('Batch Segment Planner planning_rows requires the explicit planning_only executor API; no trainer is permitted to consume these rows.')
    active_planning_rows = False
    for operation in plan.operations:
        if operation.type == 'batch_segment_planner' and operation.params.get('output_mode', 'observer') == 'planning_rows':
            active_planning_rows = True
        elif active_planning_rows and operation.type in _AUDIO_TYPES:
            raise ConfigError('Audio transforms do not honor planned region bounds and cannot follow planning_rows.')
        elif active_planning_rows and operation.type == 'group_split':
            if operation.params.get('source_parent_column', '').strip() != 'region_ancestor_id':
                raise ConfigError('Group Split after planning_rows must set source_parent_column to region_ancestor_id to preserve recorded ancestry.')
    run_dir = Path(run_dir)
    source = config.dataset.manifest_csv
    if source is None or not source.is_file():
        raise ConfigError('Dataset preprocessing requires an existing manifest_csv.')
    source_bytes = source.read_bytes()
    source_digest = hashlib.sha256(source_bytes).hexdigest()
    reader = csv.DictReader(io.StringIO(source_bytes.decode('utf-8-sig'), newline=''))
    fieldnames = list(reader.fieldnames or [])
    rows = [dict(row) for row in reader]
    input_count = len(rows)
    steps = plan.to_legacy_steps()
    options = _output_options({})
    last_option_index: int | None = None
    for position, operation in enumerate(plan.operations):
        if operation.type == 'preprocess_materialize':
            options = _output_options(operation.params)
            last_option_index = position

    profiles: list[dict[str, Any]] = []
    filter_previews: list[dict[str, Any]] = []
    split_manifests: list[dict[str, Any]] = []
    last_split_index: int | None = None
    duplicate_audits: list[dict[str, Any]] = []
    loudness_transforms: list[dict[str, Any]] = []
    segment_plans: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    validation_inputs: list[dict[str, Any]] = []
    audio_lineage: list[dict[str, Any]] = []
    originals: dict[int, str] = {}
    events: list[dict[str, Any]] = []
    lineage: list[dict[str, Any]] = []
    validation_only = planning_only
    dirty = False
    audio_batches = 0
    completed = 0
    backend = str(config.trainer.backend)
    root_lineage = _identity('lineage', {'input_manifest_sha256': source_digest, 'trainer_backend': backend})
    current_lineage = root_lineage

    def emit(name: str, *, notify: bool = True, **details: Any) -> None:
        event = {'event': name, 'completed_operations': completed, 'total_operations': len(plan.operations), **details}
        events.append(copy.deepcopy(event))
        if notify and progress_callback is not None:
            progress_callback(copy.deepcopy(event))

    def complete(position: int, operation: DatasetOperation, before: int, mode: str, details: dict[str, Any] | None = None) -> None:
        nonlocal completed, current_lineage
        next_lineage = _identity('lineage', {'input_lineage_id': current_lineage, 'operation_id': operation.operation_id})
        record = {
            'operation_index': position + 1,
            'operation_id': operation.operation_id,
            'type': operation.type,
            'label': operation.label,
            'input_lineage_id': current_lineage,
            'output_lineage_id': next_lineage,
            'input_examples': before,
            'output_examples': len(rows),
            'execution_mode': mode,
            'details': copy.deepcopy(details),
        }
        lineage.append(record)
        current_lineage = next_lineage
        completed += 1
        emit(
            'operation_completed', operation_index=position + 1, operation_id=operation.operation_id,
            operation_type=operation.type, label=operation.label, input_examples=before,
            output_examples=len(rows), execution_mode=mode, details=copy.deepcopy(details),
        )

    emit('plan_started', plan_id=plan.plan_id, input_manifest=str(source), input_examples=input_count)
    index = 0
    while index < len(plan.operations):
        operation = plan.operations[index]
        if operation.type == 'loudness_transform':
            from arrietty.data.loudness_transform import materialize_loudness_transform

            if backend == 'yue2':
                feature_columns = (
                    str(getattr(config.yue2, 'semantic_tokens_column', 'semantic_tokens_path')),
                    str(getattr(config.yue2, 'latents_column', 'latents_path')),
                )
                if any(str(row.get(column) or '').strip() for row in rows for column in feature_columns):
                    raise ConfigError('YuE2 audio transforms cannot be combined with cached semantic tokens or latents; regenerate aligned features after preprocessing.')
            group_ids = [operation.operation_id]
            before = len(rows)
            emit('audio_group_started', operation_ids=group_ids, input_examples=before, total_rows=before)
            try:
                summary, rendered = materialize_loudness_transform(
                    rows=rows, fieldnames=fieldnames, params=operation.params,
                    source=source, source_digest=source_digest, source_count=input_count,
                    input_lineage_id=current_lineage, operation_id=operation.operation_id,
                    operation_index=index + 1, run_dir=run_dir,
                    audio_subdir=options['audio_subdir'], original_sources=originals,
                    progress=lambda count, path: emit(
                        'audio_row_completed', operation_ids=group_ids, completed_rows=count,
                        total_rows=before, output_audio=path,
                    ),
                )
            except ConfigError as exc:
                emit('operation_failed', operation_index=index + 1, operation_id=operation.operation_id, reason=str(exc))
                raise
            for row, item in zip(rows, rendered):
                input_audio = item['input_audio_ref']['path']
                output_audio = item['output_audio_ref']['path']
                originals.setdefault(id(row), input_audio)
                row['audio_path'] = output_audio
                row['duration_sec'] = f"{item['frames'] / item['sample_rate_hz']:.6f}"
                audio_lineage.append({
                    'row': item['row'], 'operation_ids': group_ids,
                    'original_source': originals[id(row)], 'input_audio': input_audio,
                    'output_audio': output_audio, 'input_audio_ref': item['input_audio_ref'],
                    'output_audio_ref': item['output_audio_ref'],
                })
            loudness_transforms.append(summary)
            audio_batches += 1
            dirty = True
            complete(index, operation, before, 'audio_transform', {
                'loudness_transform': summary, 'intermediate_manifests_materialized': False,
            })
            index += 1
            continue
        if operation.type in _FUSED_AUDIO_TYPES:
            end = index
            while end < len(plan.operations) and plan.operations[end].type in _FUSED_AUDIO_TYPES:
                end += 1
            group = plan.operations[index:end]
            if backend == 'yue2':
                feature_columns = (
                    str(getattr(config.yue2, 'semantic_tokens_column', 'semantic_tokens_path')),
                    str(getattr(config.yue2, 'latents_column', 'latents_path')),
                )
                if any(str(row.get(column) or '').strip() for row in rows for column in feature_columns):
                    raise ConfigError('YuE2 audio transforms cannot be combined with cached semantic tokens or latents; regenerate aligned features after preprocessing.')
            if any(item.type == 'batch_segment_planner' for item in plan.operations[end:]) and any(
                str(row.get('start_sec') or '').strip() or str(row.get('end_sec') or '').strip()
                for row in rows
            ):
                raise ConfigError('Audio transforms do not honor existing start_sec/end_sec bounds before Batch Segment Planner.')
            group_ids = [item.operation_id for item in group]
            audio_batches += 1
            emit('audio_group_started', operation_ids=group_ids, input_examples=len(rows), total_rows=len(rows))
            audio_root = run_dir / options['audio_subdir']
            audio_steps = [{'type': item.type, 'params': copy.deepcopy(item.params)} for item in group]
            before = len(rows)
            for row_index, row in enumerate(rows):
                audio_value = str(row.get('audio_path') or '').strip()
                if not audio_value:
                    raise ConfigError(f'Preprocessing row {row_index + 2} is missing audio_path.')
                audio_source = Path(audio_value)
                if not audio_source.is_absolute():
                    audio_source = (source.parent / audio_source).resolve()
                originals.setdefault(id(row), str(audio_source))
                destination = _reserve_path(audio_root / f'{row_index:06d}-{audio_source.stem}.wav')
                duration = pipeline._process_audio(audio_source, destination, audio_steps)
                row['duration_sec'] = f'{duration:.6f}'
                row['audio_path'] = str(destination.resolve())
                audio_lineage.append({
                    'row': row_index + 2,
                    'operation_ids': group_ids,
                    'original_source': originals[id(row)],
                    'input_audio': str(audio_source),
                    'output_audio': str(destination.resolve()),
                })
                emit(
                    'audio_row_completed', operation_ids=group_ids, completed_rows=row_index + 1,
                    total_rows=len(rows), output_audio=str(destination.resolve()),
                )
            dirty = True
            for offset, item in enumerate(group):
                complete(index + offset, item, before, 'fused_audio_group', {
                    'group_operation_ids': group_ids,
                    'intermediate_manifests_materialized': False,
                })
            index = end
            continue

        before = len(rows)
        params = operation.params
        details: dict[str, Any] | None = None
        mode = 'sequential'
        emit(
            'operation_started', operation_index=index + 1, operation_id=operation.operation_id,
            operation_type=operation.type, label=operation.label, input_examples=before,
        )
        if operation.type == 'dataset_profile':
            profiles.append(copy.deepcopy(pipeline._profile_rows(rows, source.parent, params)))
        elif operation.type == 'dataset_filter':
            rows, preview = pipeline._filter_with_preview(rows, params)
            filter_previews.append({'step': index + 1, **preview})
            dirty = True
        elif operation.type == 'batch_segment_planner':
            from arrietty.data.segment_planner import materialize_batch_segment_plan

            try:
                planned_rows, segment_plan, region_fields = materialize_batch_segment_plan(
                    rows=rows,
                    fieldnames=fieldnames,
                    params=params,
                    source=source,
                    source_digest=source_digest,
                    source_count=input_count,
                    input_lineage_id=current_lineage,
                    operation_id=operation.operation_id,
                    operation_index=index + 1,
                    run_dir=run_dir,
                    normalize_rows=lambda part_rows: _manifest_rows(part_rows, source.parent, config),
                    original_sources=originals,
                )
            except ConfigError as exc:
                emit('operation_failed', operation_index=index + 1, operation_id=operation.operation_id, reason=str(exc))
                raise
            segment_plans.append(segment_plan)
            details = {'batch_segment_plan': segment_plan}
            if params.get('output_mode', 'observer') == 'planning_rows':
                rows = planned_rows
                fieldnames = region_fields
                dirty = True
                mode = 'planning_rows'
            else:
                mode = 'observer'
        elif operation.type == 'group_split':
            from arrietty.data.group_split import materialize_group_split

            try:
                rows, split_manifest, fieldnames = materialize_group_split(
                    rows=rows,
                    fieldnames=fieldnames,
                    params=params,
                    source=source,
                    source_digest=source_digest,
                    source_count=input_count,
                    input_lineage_id=current_lineage,
                    operation_id=operation.operation_id,
                    operation_index=index + 1,
                    run_dir=run_dir,
                    normalize_rows=lambda part_rows: _manifest_rows(part_rows, source.parent, config),
                )
            except ConfigError as exc:
                emit('operation_failed', operation_index=index + 1, operation_id=operation.operation_id, reason=str(exc))
                raise
            split_manifests.append(split_manifest)
            last_split_index = index + 1
            details = {'split_manifest': split_manifest}
            dirty = True
        elif operation.type == 'duplicate_audit':
            from arrietty.data.duplicate_audit import materialize_duplicate_audit

            try:
                audit = materialize_duplicate_audit(
                    rows=rows,
                    fieldnames=fieldnames,
                    params=params,
                    source=source,
                    source_digest=source_digest,
                    source_count=input_count,
                    input_lineage_id=current_lineage,
                    operation_id=operation.operation_id,
                    operation_index=index + 1,
                    run_dir=run_dir,
                    normalize_rows=lambda part_rows: _manifest_rows(part_rows, source.parent, config),
                    split_manifest=split_manifests[-1] if split_manifests else None,
                    split_operation_index=last_split_index,
                    split_operation_id=(
                        plan.operations[last_split_index - 1].operation_id
                        if last_split_index is not None else None
                    ),
                )
            except ConfigError as exc:
                emit('operation_failed', operation_index=index + 1, operation_id=operation.operation_id, reason=str(exc))
                raise
            duplicate_audits.append(audit)
            details = {'duplicate_audit': audit}
            mode = 'observer'
        elif operation.type == 'captioner':
            pipeline._apply_captioner(rows, params)
            dirty = True
        elif operation.type == 'dataset_validator':
            from arrietty.data.dataset_validation import write_dataset_validation_report

            validation_source = source
            if dirty:
                validation_source = _unused_path(run_dir / f'dataset.validation.input-{index + 1:03d}.csv')
                pipeline._write_manifest(validation_source, _manifest_rows(rows, source.parent, config), fieldnames=fieldnames)
            validation_path = _reserve_path(run_dir / 'dataset.validation.json')
            target_backend = str(params.get('target_backend') or 'all')
            if target_backend == 'connected':
                target_backend = backend
            validation = write_dataset_validation_report(
                validation_source,
                validation_path,
                target_backend=target_backend,
                check_files=bool(params.get('check_files', True)),
                special_source=(config.muse.train_jsonl or config.dataset.dataset_json) if backend == 'muse' else None,
                config=config,
            )
            validations.append(validation)
            validation_inputs.append({
                'step': index + 1, 'manifest': str(validation_source), 'report': str(validation_path),
                'current_rows_snapshot': dirty,
            })
            validation_only = validation_only or bool(params.get('validation_only', False))
            details = {'target_backend': target_backend, 'validation_manifest': str(validation_source)}
            if bool(params.get('fail_on_error', True)) and not validation['compatible']:
                failing = [item for item in validation['backends'] if not item['compatible'] and item.get('issues')]
                message = '; '.join(
                    f"{item['label']}: {item['issues'][0]['message']} {item['issues'][0]['suggestion']}"
                    for item in failing
                )
                if not message and validation['global_issues']:
                    issue = validation['global_issues'][0]
                    message = f"{issue['message']} {issue['suggestion']}"
                emit('operation_failed', operation_index=index + 1, operation_id=operation.operation_id, reason=message)
                raise ConfigError(f'Dataset validation failed. {message}')
        elif operation.type == 'preprocess_materialize':
            details = {'scope': 'plan_wide_output_options', 'selected': index == last_option_index}
        complete(index, operation, before, mode, details)
        index += 1

    output = _unused_path(run_dir / options['manifest_name'])
    stage_record = _stage_manifest(
        output, _manifest_rows(rows, source.parent, config), fieldnames, _owned_files,
    )
    staged = stage_record[0]
    output_digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    report_path = _unused_path(run_dir / 'dataset.pipeline.json')
    emit('plan_completed', notify=False, plan_id=plan.plan_id, output_manifest=str(output), output_examples=len(rows))
    digest_scope = 'Manifest CSV bytes only; referenced audio and other external content are not hashed.'
    legacy_ref = DatasetRef(
        path=str(output), manifest_format='csv', example_count=len(rows), digest_verified=False,
        provenance=Provenance(source=str(source), transform='dataset_pipeline', extra={
            'steps': steps, 'planning_only': planning_only, 'training_prohibited': planning_only,
        }),
    )
    materialized_ref = DatasetRef(
        path=str(output), manifest_format='csv', example_count=len(rows), digest=output_digest,
        digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), transform='dataset_pipeline', extra={
            'steps': steps, 'plan_id': plan.plan_id, 'lineage_id': current_lineage,
            'source_manifest_sha256': source_digest, 'digest_scope': digest_scope,
            'planning_only': planning_only, 'training_prohibited': planning_only,
        }),
    )
    input_ref = DatasetRef(
        path=str(source), manifest_format='csv', example_count=input_count, digest=source_digest,
        digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), extra={'digest_scope': digest_scope}),
    )
    report = {
        'input_manifest': str(source),
        'output_manifest': str(output),
        'input_examples': input_count,
        'output_examples': len(rows),
        'removed_examples': None if planning_rows else input_count - len(rows),
        'audio_materialized': 0 if not audio_batches else (None if planning_rows else len(rows)),
        'steps': steps,
        'filter_previews': filter_previews,
        'split_manifests': split_manifests,
        'duplicate_audits': duplicate_audits,
        'loudness_transforms': loudness_transforms,
        'batch_segment_plans': segment_plans,
        'profiles': profiles,
        'validations': validations,
        'validation_only': validation_only,
        'planning_only': planning_only,
        'training_prohibited': planning_only,
        'planned_region_rows': planning_rows,
        'prepared_manifest_ref': legacy_ref.to_dict(),
        'input_manifest_ref': input_ref.to_dict(),
        'materialized_manifest_ref': materialized_ref.to_dict(),
        'operation_plan': plan.to_dict(),
        'execution_order': [operation.operation_id for operation in plan.operations],
        'operation_progress': events,
        'operation_lineage': {
            'identity_scope': 'IDs cover input CSV bytes, trainer backend and ordered executable operation identities, not referenced audio, other config, models, execution environment or output bytes.',
            'input_manifest_sha256': source_digest,
            'trainer_backend': backend,
            'input_lineage_id': root_lineage,
            'operations': lineage,
            'output_lineage_id': current_lineage,
        },
        'execution_note': 'Materialization nodes are plan-wide output naming directives; the last one selects names for all audio groups and the final manifest. Operations execute in declared order. Consecutive resample and trim operations fuse; Loudness Transform executes separately and measures its written output. Group Split snapshots partitions at its position and passes selected rows downstream; partition labels do not bind backend validation or test consumers. Batch Segment Planner does not cut audio or apply bounds. Planning rows are permitted only through the explicit planning-only executor API and must not be used for training. Duplicate Audit is an observer; last_split_all inspects verified snapshots as of the preceding split without changing downstream rows.',
        'output_options': options,
        'audio_lineage': audio_lineage,
        'audio_outputs_written': len(audio_lineage),
        'validation_inputs': validation_inputs,
        'report_path': str(report_path),
    }
    with report_path.open('x', encoding='utf-8') as handle:
        info = os.fstat(handle.fileno())
        if not info.st_ino:
            raise ConfigError('Dataset report publication requires stable filesystem identities.')
        _owned_files.append((report_path, int(info.st_dev), int(info.st_ino)))
        json.dump(report, handle, indent=2)
    stage_info = staged.lstat()
    if (int(stage_info.st_dev), int(stage_info.st_ino)) != stage_record[1:] or hashlib.sha256(staged.read_bytes()).hexdigest() != output_digest:
        raise ConfigError('Staged dataset manifest changed before publication.')
    # Register before linking so cancellation can revoke only our own inode.
    output_record = (output, stage_record[1], stage_record[2])
    _owned_files.append(output_record)
    try:
        os.link(staged, output)
    except OSError as exc:
        raise ConfigError(f'Cannot publish the dataset manifest without overwriting an existing file; same-filesystem hard-link support is required: {exc}') from exc
    if progress_callback is not None:
        progress_callback(copy.deepcopy(events[-1]))
    published = output.lstat()
    if (int(published.st_dev), int(published.st_ino)) != output_record[1:] or hashlib.sha256(output.read_bytes()).hexdigest() != output_digest:
        raise ConfigError('Published dataset manifest changed during completion.')
    if not planning_only:
        config.dataset.manifest_csv = output
    _remove_owned(stage_record)
    return report


def execute_dataset_operation_plan(
    config: RunConfig,
    run_dir: Path,
    plan: DatasetOperationPlan | dict[str, Any],
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    planning_only: bool = False,
) -> dict[str, Any]:
    owned: list[tuple[Path, int, int]] = []
    previous_manifest = config.dataset.manifest_csv
    try:
        return _execute_dataset_operation_plan(
            config, run_dir, plan, _owned_files=owned,
            progress_callback=progress_callback, planning_only=planning_only,
        )
    except BaseException as original:
        config.dataset.manifest_csv = previous_manifest
        failures: list[str] = []
        for record in reversed(owned):
            try:
                _remove_owned(record)
            except OSError as exc:
                failures.append(f'{record[0]}: {exc}')
        if failures:
            raise ConfigError('Could not revoke incomplete dataset publication: ' + '; '.join(failures)) from original
        raise
