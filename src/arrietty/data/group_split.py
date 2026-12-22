'''Deterministic, conservative group splitting for LINEAR dataset plans.'''
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.artifact_contracts import DatasetRef, Provenance
from arrietty.config import ConfigError
from arrietty.data import pipeline


PARTITIONS = ('train', 'validation', 'test')
SPLIT_MANIFEST_VERSION = 1
DIGEST_SCOPE = 'Manifest CSV bytes only; referenced audio and other external content are not hashed.'


def validate_group_split_params(params: dict[str, Any]) -> dict[str, Any]:
    '''Validate the entire policy before any operation in the plan executes.'''
    if not isinstance(params, dict) or any(not isinstance(key, str) for key in params):
        raise ConfigError('Group Split parameters must be an object with string keys.')
    allowed = {
        'group_column', 'id_column', 'parent_column', 'source_parent_column',
        'seed', 'train_ratio', 'validation_ratio', 'test_ratio',
        'selected_split', 'missing_identity_policy',
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ConfigError(f'Unsupported Group Split parameters: {unknown}.')

    columns: dict[str, str] = {}
    for name, default in (
        ('group_column', 'group_id'),
        ('id_column', 'id'),
        ('parent_column', 'parent_id'),
        ('source_parent_column', ''),
    ):
        value = params.get(name, default)
        if not isinstance(value, str):
            raise ConfigError(f'Group Split {name} must be a column name string.')
        value = value.strip()
        if chr(0) in value or value == 'split':
            raise ConfigError(f'Group Split {name} cannot contain a null or name the split output column.')
        columns[name] = value
    id_names = {columns['id_column'], 'id'} - {''}
    if any(columns[name] in id_names for name in ('parent_column', 'source_parent_column') if columns[name]):
        raise ConfigError('Group Split parent columns must differ from the id_column and the standard id column.')

    seed = params.get('seed', 42)
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ConfigError('Group Split seed must be an integer between 0 and 4294967295.')
    ratios: dict[str, float] = {}
    for name, default in (('train', 0.8), ('validation', 0.1), ('test', 0.1)):
        key = f'{name}_ratio'
        raw = params.get(key, default)
        if type(raw) not in (int, float):
            raise ConfigError(f'Group Split {key} must be a finite number between 0 and 1.')
        try:
            value = float(raw)
        except (OverflowError, ValueError) as exc:
            raise ConfigError(f'Group Split {key} must be a finite number between 0 and 1.') from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ConfigError(f'Group Split {key} must be a finite number between 0 and 1.')
        ratios[name] = value
    if not math.isclose(math.fsum(ratios.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ConfigError('Group Split train, validation, and test ratios must sum to 1 within 1e-9.')

    selected = params.get('selected_split', 'train')
    if not isinstance(selected, str) or selected not in (*PARTITIONS, 'all'):
        raise ConfigError('Group Split selected_split must be train, validation, test, or all.')
    missing_policy = params.get('missing_identity_policy', 'error')
    if not isinstance(missing_policy, str) or missing_policy not in {'error', 'use_id'}:
        raise ConfigError('Group Split missing_identity_policy must be error or use_id.')
    return {
        **columns,
        'seed': seed,
        'ratios': ratios,
        'selected_split': selected,
        'missing_identity_policy': missing_policy,
    }


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _value(row: dict[str, str], column: str) -> str:
    value = row.get(column)
    if value is None:
        return ''
    if not isinstance(value, str):
        raise ConfigError(f'Group Split identity column {column!r} must contain strings.')
    return value.strip()


def _allocation(total: int, ratios: dict[str, float]) -> tuple[dict[str, int], dict[str, float]]:
    '''Largest remainder, with maximum coverage of requested nonzero partitions.'''
    ratio_sum = math.fsum(ratios.values())
    targets = {name: total * (ratios[name] / ratio_sum) for name in PARTITIONS}
    quotas = {name: math.floor(targets[name]) for name in PARTITIONS}
    positive = [name for name in PARTITIONS if ratios[name] > 0]
    remaining = total - sum(quotas.values())
    order = sorted(positive, key=lambda name: (-(targets[name] - quotas[name]), PARTITIONS.index(name)))
    if remaining < 0 or remaining > len(order):
        raise ConfigError('Group Split could not allocate the requested group ratios.')
    for name in order[:remaining]:
        quotas[name] += 1

    priority = sorted(positive, key=lambda name: (-ratios[name], PARTITIONS.index(name)))[:min(total, len(positive))]
    for name in priority:
        if quotas[name]:
            continue
        donors = [candidate for candidate in positive if quotas[candidate] > (1 if candidate in priority else 0)]
        if not donors:
            raise ConfigError('Group Split could not allocate nonempty requested partitions.')
        donor = max(donors, key=lambda candidate: (
            quotas[candidate] - targets[candidate], quotas[candidate], -PARTITIONS.index(candidate),
        ))
        quotas[donor] -= 1
        quotas[name] += 1
    return quotas, targets


def _prepare_split(
    rows: list[dict[str, str]], fieldnames: list[str], params: dict[str, Any],
) -> dict[str, Any]:
    policy = validate_group_split_params(params)
    if any(not isinstance(name, str) or not name for name in fieldnames) or len(set(fieldnames)) != len(fieldnames):
        raise ConfigError('Group Split requires nonempty, unique CSV header names.')
    output_fields = list(fieldnames)
    for row in rows:
        if any(not isinstance(key, str) for key in row):
            raise ConfigError('Group Split encountered a row with more values than CSV headers.')
        for key in row:
            if key not in output_fields:
                output_fields.append(key)
    if 'split' not in output_fields:
        output_fields.append('split')

    group_columns = _unique([policy['group_column'], 'group_id'])
    id_columns = _unique([policy['id_column'], 'id'])
    parent_columns = [name for name in _unique([
        policy['parent_column'], policy['source_parent_column'],
        'parent_id', 'source_parent_id', 'source_parent', 'source_id',
    ]) if name not in id_columns]
    all_columns = _unique([*group_columns, *id_columns, *parent_columns])

    def values(row: dict[str, str], columns: list[str]) -> set[str]:
        return {value for name in columns if (value := _value(row, name))}

    evidence: list[dict[str, Any]] = []
    for row in rows:
        evidence.append({
            'groups': values(row, group_columns),
            'ids': values(row, id_columns),
            'parents': values(row, parent_columns),
        })
    referenced_parents = {value for item in evidence for value in item['parents']}
    referenced_id_rows = 0
    fallback_id_rows = 0
    missing_rows: list[int] = []
    for position, item in enumerate(evidence, start=1):
        if item['groups'] or item['parents']:
            continue
        if item['ids'] & referenced_parents:
            referenced_id_rows += 1
        elif policy['missing_identity_policy'] == 'use_id' and item['ids']:
            fallback_id_rows += 1
        else:
            missing_rows.append(position)
    if missing_rows:
        missing_policy = policy['missing_identity_policy']
        raise ConfigError(
            f'Group Split missing group/parent identity for {len(missing_rows)} current row(s) '
            f'(1-based positions, first 10: {missing_rows[:10]}). Policy {missing_policy!r} requires '
            'a group, recorded parent, or ID referenced as a parent; use_id additionally permits an '
            'explicit ID. No filename or basename is guessed.'
        )

    parents: dict[str, str] = {}

    def find(value: str) -> str:
        root = value
        while parents[root] != root:
            root = parents[root]
        while value != root:
            previous = parents[value]
            parents[value] = root
            value = previous
        return root

    def union(left: str, right: str) -> None:
        first, second = find(left), find(right)
        if first != second:
            smaller, larger = sorted((first, second))
            parents[larger] = smaller

    for item in evidence:
        tokens = sorted(item['groups'] | item['ids'] | item['parents'])
        for token in tokens:
            parents.setdefault(token, token)
        for token in tokens[1:]:
            union(tokens[0], token)

    components: dict[str, dict[str, Any]] = {}
    for item in evidence:
        tokens = item['groups'] | item['ids'] | item['parents']
        root = find(min(tokens))
        item['root'] = root
        component = components.setdefault(root, {
            'groups': set(), 'ids': set(), 'parents': set(), 'tokens': set(), 'examples': 0,
        })
        component['groups'].update(item['groups'])
        component['ids'].update(item['ids'])
        component['parents'].update(item['parents'])
        component['tokens'].update(tokens)
        component['examples'] += 1

    root_to_group: dict[str, str] = {}
    records: dict[str, dict[str, Any]] = {}
    for root, component in components.items():
        identities = sorted(component['tokens'])
        encoded = json.dumps(identities, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        group_id = 'group-' + hashlib.sha256(encoded).hexdigest()
        if group_id in records:
            raise ConfigError('Group Split encountered a component identity collision.')
        root_to_group[root] = group_id
        records[group_id] = {
            'group_id': group_id,
            'group_ids': sorted(component['groups']),
            'example_ids': sorted(component['ids']),
            'parent_ids': sorted(component['parents']),
            'identity_values': identities,
            'examples': component['examples'],
        }

    group_total = len(records)
    ratios = policy['ratios']
    quotas, targets = _allocation(group_total, ratios)
    shuffled = sorted(records)
    random.Random(policy['seed']).shuffle(shuffled)
    offset = 0
    for name in PARTITIONS:
        for group_id in shuffled[offset:offset + quotas[name]]:
            records[group_id]['split'] = name
        offset += quotas[name]
    labels = [records[root_to_group[item['root']]]['split'] for item in evidence]
    assignments = [records[group_id] for group_id in sorted(records)]
    example_counts = {name: labels.count(name) for name in PARTITIONS}
    selected = policy['selected_split']
    selected_count = len(rows) if selected == 'all' else example_counts[selected]
    counts = {
        'input_examples': len(rows),
        'input_groups': group_total,
        'selected_examples': selected_count,
        'partitions': {
            name: {
                'examples': example_counts[name],
                'groups': quotas[name],
                'requested_ratio': ratios[name],
                'target_groups': targets[name],
                'group_fraction': quotas[name] / group_total if group_total else None,
                'example_fraction': example_counts[name] / len(rows) if rows else None,
            }
            for name in PARTITIONS
        },
    }

    configured = {
        'group': policy['group_column'],
        'id': policy['id_column'],
        'parent': policy['parent_column'],
        'source_parent': policy['source_parent_column'],
    }
    missing_counts = {
        role: sum(not _value(row, column) for row in rows) if column else None
        for role, column in configured.items()
    }
    issues: list[dict[str, Any]] = []

    def warn(code: str, message: str, **extra: Any) -> None:
        issues.append({'code': code, 'severity': 'warning', 'message': message, **extra})

    for role, column in configured.items():
        if column and column not in output_fields:
            warn('configured_column_missing', f'Configured {role} column {column!r} is absent.', role=role, column=column)
    if missing_counts['group']:
        count = missing_counts['group']
        warn('missing_group_identity', f'{count} rows lack the configured group identity; other recorded identities or an explicitly allowed ID were used.', count=count)
    if missing_counts['id']:
        count = missing_counts['id']
        warn('missing_example_id', f'{count} rows lack the configured example ID; unrecorded links to those rows cannot be inferred.', count=count)
    for role in ('parent', 'source_parent'):
        count = missing_counts[role]
        if count:
            warn('missing_parent_identity', f'{count} rows lack the configured {role} identity. Blank parents can be roots, but unrecorded lineage cannot be checked.', role=role, count=count)
    parentless = sum(not item['parents'] for item in evidence)
    if parentless:
        warn('parent_lineage_incomplete', f'{parentless} rows have no recorded parent in the recognized columns; roots may legitimately be blank.', count=parentless)
    if fallback_id_rows:
        warn('id_fallback', f'{fallback_id_rows} rows used the explicitly selected use_id policy without group or parent evidence.', count=fallback_id_rows)
    joined = [
        {'group_id': record['group_id'], 'group_ids': record['group_ids']}
        for record in assignments if len(record['group_ids']) > 1
    ]
    if joined:
        warn('groups_joined', f'{len(joined)} connected components contain multiple declared group values; each component stays in one partition.', count=len(joined), components=joined[:20], truncated=len(joined) > 20)
    if not rows:
        warn('empty_input', 'The split input has no examples.')
    positive = [name for name in PARTITIONS if ratios[name] > 0]
    if group_total < len(positive):
        warn('insufficient_groups', f'{group_total} connected groups cannot populate all {len(positive)} requested nonzero partitions.', available_groups=group_total, requested_partitions=positive)
    for name in PARTITIONS:
        if ratios[name] == 0:
            warn('disabled_partition', f'{name} has zero requested ratio and is intentionally empty; it cannot serve as a {name} set.', partition=name)
        elif quotas[name] == 0:
            warn('empty_requested_partition', f'{name} has a nonzero requested ratio but received no groups or examples.', partition=name)
    if any(not math.isclose(quotas[name], targets[name], rel_tol=0.0, abs_tol=1e-9) for name in PARTITIONS):
        warn('ratios_approximate', 'Requested group ratios cannot be achieved exactly with these indivisible groups and coverage constraints.', target_groups=targets, assigned_groups=quotas)
    if selected != 'all' and not selected_count:
        warn('empty_selected_partition', f'The selected {selected} partition is empty; no rows will continue downstream.', partition=selected)
    if selected == 'all':
        warn('all_no_holdout', 'All partitions continue downstream together; all does not enforce a holdout.')
    elif selected != 'train':
        warn('non_train_selection', f'Only {selected} rows continue downstream, but this does not configure or verify a backend evaluator.', partition=selected)
    replaced = sum(
        1 for row, label in zip(rows, labels)
        if str(row.get('split') or '').strip() and str(row.get('split')).strip() != label
    )
    if replaced:
        warn('split_labels_replaced', f'{replaced} existing split labels were replaced by the new group assignment.', count=replaced)

    policy.update({
        'algorithm': 'connected literal identities, sorted component hashes, local seeded shuffle, largest-remainder group quotas with nonempty coverage',
        'identity_matching': 'Whitespace-trimmed, case-sensitive values share one conservative namespace across group, example, and parent columns; no filename inference.',
        'group_columns_used': group_columns,
        'id_columns_used': id_columns,
        'parent_columns_used': parent_columns,
        'ratio_unit': 'connected groups, not examples',
        'ratio_sum_tolerance': 1e-9,
    })
    diagnostics = {
        'status': 'warning' if issues else 'assigned',
        'issues': issues,
        'identity': {
            'configured_columns': configured,
            'configured_columns_present': {role: (column in output_fields if column else None) for role, column in configured.items()},
            'recognized_columns_present': {column: column in output_fields for column in all_columns},
            'configured_missing_rows': missing_counts,
            'rows_without_any_group': sum(not item['groups'] for item in evidence),
            'rows_without_any_parent': parentless,
            'rows_using_referenced_id': referenced_id_rows,
            'rows_using_id_fallback': fallback_id_rows,
        },
        'limitations': [
            'Only recorded literal identities and parent links can be connected; unrecorded ancestry cannot be detected.',
            'Ratios target connected groups, so example fractions can differ substantially.',
            'Partition labels do not configure or verify backend validation or test consumption.',
        ],
    }
    return {
        'labels': labels,
        'policy': policy,
        'counts': counts,
        'group_assignments': assignments,
        'diagnostics': diagnostics,
        'fieldnames': output_fields,
    }


def _reserve_output_directory(run_dir: Path, operation_index: int) -> Path:
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f'group-split-{operation_index:03d}'
    number = 0
    while True:
        candidate = root / (stem if number == 0 else f'{stem}-{number}')
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            number += 1


def materialize_group_split(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    params: dict[str, Any],
    *,
    source: Path,
    source_digest: str,
    source_count: int,
    input_lineage_id: str,
    operation_id: str,
    operation_index: int,
    run_dir: Path,
    normalize_rows: Callable[[list[dict[str, str]]], list[dict[str, str]]],
) -> tuple[list[dict[str, str]], dict[str, Any], list[str]]:
    '''Snapshot all partitions, then pass only the selected rows to later operations.'''
    prepared = _prepare_split(rows, fieldnames, params)
    directory = _reserve_output_directory(run_dir, operation_index)
    labels = prepared['labels']
    for row, label in zip(rows, labels):
        row['split'] = label
    partition_rows = {name: [row for row, label in zip(rows, labels) if label == name] for name in PARTITIONS}
    selected = prepared['policy']['selected_split']
    selected_rows = list(rows) if selected == 'all' else partition_rows[selected]

    source_ref = DatasetRef(
        path=str(source), manifest_format='csv', example_count=source_count,
        digest=source_digest, digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), extra={'digest_scope': DIGEST_SCOPE}),
    )
    references: dict[str, dict[str, Any]] = {}
    for name in PARTITIONS:
        path = directory / f'{name}.csv'
        pipeline._write_manifest(path, normalize_rows(partition_rows[name]), fieldnames=prepared['fieldnames'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        references[name] = DatasetRef(
            path=str(path), manifest_format='csv', example_count=len(partition_rows[name]),
            digest=digest, digest_algorithm='sha256', digest_verified=True,
            provenance=Provenance(source=str(source), transform='group_split', extra={
                'partition': name,
                'operation_id': operation_id,
                'input_lineage_id': input_lineage_id,
                'source_manifest_sha256': source_digest,
                'policy': prepared['policy'],
                'digest_scope': DIGEST_SCOPE,
            }),
        ).to_dict()

    selection_note = (
        'All rows pass downstream: all does not enforce a holdout. Labels do not bind backend validation or test consumption.'
        if selected == 'all' else
        f'Only {selected} rows pass downstream. The selection does not bind or verify a backend validation or test consumer.'
    )
    manifest_path = directory / 'split.manifest.json'
    manifest = {
        'kind': 'split_manifest',
        'version': SPLIT_MANIFEST_VERSION,
        'schema_version': SPLIT_MANIFEST_VERSION,
        'path': str(manifest_path),
        'source': {
            'manifest_ref': source_ref.to_dict(),
            'input_lineage_id': input_lineage_id,
            'operation_id': operation_id,
            'input_examples': len(rows),
            'note': 'The source reference hashes original CSV bytes; split input is the in-memory rows at this ordered operation, after any earlier operations.',
        },
        'policy': prepared['policy'],
        'counts': prepared['counts'],
        'selection': {
            'selected_split': selected,
            'output_examples': len(selected_rows),
            'other_partitions_excluded_from_pipeline_rows': selected != 'all',
            'note': selection_note,
        },
        'group_assignments': prepared['group_assignments'],
        'partitions': references,
        'diagnostics': prepared['diagnostics'],
    }
    with manifest_path.open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return selected_rows, manifest, prepared['fieldnames']
