from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import pytest

from arrietty.artifact_contracts import DatasetRef
from arrietty.config import ConfigError, RunConfig
from arrietty.data.pipeline import materialize_dataset_pipeline


FIELDS = [
    'id', 'group_id', 'parent_id', 'source_parent_id', 'source_parent', 'source_id',
    'audio_path', 'lyrics_path', 'embedding_path', 'caption',
]
PARTITIONS = ('train', 'validation', 'test')


def _config(tmp_path: Path, source: Path, steps: list[dict]) -> RunConfig:
    return RunConfig.from_dict({
        'project_name': 'group-split-test',
        'output_dir': str(tmp_path / 'output'),
        'dataset': {'manifest_csv': str(source), 'preprocess_steps': steps},
        'trainer': {
            'backend': 'diffrhythm2',
            'checkpoints_dir': str(tmp_path / 'checkpoints'),
            'vendor_repo': str(tmp_path / 'vendor'),
            'model_variant': 'diffrhythm2',
        },
        'diffrhythm2': {'allow_experimental_logmel_targets': True},
    })


def _example(
    example_id: str, group: str = '', parent: str = '', source_parent_id: str = '',
    source_parent: str = '', source_id: str = '',
) -> dict[str, str]:
    return {
        'id': example_id,
        'group_id': group,
        'parent_id': parent,
        'source_parent_id': source_parent_id,
        'source_parent': source_parent,
        'source_id': source_id,
        'audio_path': f'audio/{example_id}.wav',
        'lyrics_path': f'lyrics/{example_id}.txt',
        'embedding_path': f'features/{example_id}.bin',
        'caption': '',
    }


def _examples(group_count: int = 10) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for number in range(group_count):
        rows.append(_example(f'p{number}', f'g{number}'))
        child_group = 'conflicting-group' if number == 0 else f'g{number}'
        rows.append(_example(f'c{number}', child_group, f'p{number}'))
    if group_count:
        rows.extend([
            _example('grandchild', parent='c0'),
            _example('source-child', source_parent_id='p0'),
            _example('source-alias-child', source_parent='p0'),
            _example('source-id-child', source_id='p0'),
        ])
    return rows


def _write_source(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def _codes(manifest: dict) -> set[str]:
    return {issue['code'] for issue in manifest['diagnostics']['issues']}


def _split_step(**params: object) -> dict:
    return {'type': 'group_split', 'params': params}


def test_two_operation_chain_materializes_partitions_and_passes_train_only(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    original_rows = _examples()
    _write_source(source, original_rows)
    original_bytes = source.read_bytes()
    config = _config(tmp_path, source, [
        _split_step(seed=19),
        {'type': 'captioner', 'params': {'provider': 'filename', 'prompt_preset': 'after'}},
    ])
    events: list[dict] = []
    report = materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    manifest = report['split_manifests'][0]

    assert manifest['kind'] == 'split_manifest' and manifest['version'] == 1
    assert json.loads(Path(manifest['path']).read_text(encoding='utf-8')) == manifest
    assert json.loads(Path(report['report_path']).read_text(encoding='utf-8')) == report
    assert source.read_bytes() == original_bytes
    source_ref = DatasetRef.from_dict(manifest['source']['manifest_ref'])
    assert source_ref.validate().status == 'valid'
    assert source_ref.digest == hashlib.sha256(original_bytes).hexdigest()
    assert manifest['source']['input_lineage_id'] == report['operation_lineage']['input_lineage_id']

    original_by_id = {row['id']: row for row in original_rows}
    by_partition: dict[str, list[dict[str, str]]] = {}
    for name in PARTITIONS:
        ref = DatasetRef.from_dict(manifest['partitions'][name])
        path = Path(ref.path)
        assert path.is_file() and ref.validate().status == 'valid'
        assert ref.digest_verified is True and ref.digest_algorithm == 'sha256'
        assert ref.digest == hashlib.sha256(path.read_bytes()).hexdigest()
        assert ref.provenance.extra['partition'] == name
        part_rows = _rows(path)
        by_partition[name] = part_rows
        assert ref.example_count == len(part_rows) == manifest['counts']['partitions'][name]['examples']
        assert all(row['split'] == name for row in part_rows)
        assert all(row['caption'] == '' for row in part_rows)
        for row in part_rows:
            for column in ('audio_path', 'lyrics_path', 'embedding_path'):
                assert Path(row[column]) == (source.parent / original_by_id[row['id']][column]).resolve()

    assert sum(len(rows) for rows in by_partition.values()) == len(original_rows)
    assert sum(manifest['counts']['partitions'][name]['groups'] for name in PARTITIONS) == manifest['counts']['input_groups'] == 10
    location = {row['id']: name for name, rows in by_partition.items() for row in rows}
    assert len(location) == len(original_rows)
    for number in range(10):
        assert location[f'p{number}'] == location[f'c{number}']
    assert len({location[name] for name in ('p0', 'c0', 'grandchild', 'source-child', 'source-alias-child', 'source-id-child')}) == 1
    joined = next(item for item in manifest['group_assignments'] if 'g0' in item['group_ids'])
    assert 'conflicting-group' in joined['group_ids']
    assert 'groups_joined' in _codes(manifest)

    final_rows = _rows(config.dataset.manifest_csv)
    assert {row['id'] for row in final_rows} == {row['id'] for row in by_partition['train']}
    assert all(row['split'] == 'train' and row['caption'].startswith('after, ') for row in final_rows)
    assert manifest['selection']['selected_split'] == 'train'
    assert manifest['selection']['other_partitions_excluded_from_pipeline_rows'] is True
    assert 'does not bind' in manifest['selection']['note']
    assert report['output_examples'] == len(final_rows)
    assert [entry['type'] for entry in report['operation_lineage']['operations']] == ['group_split', 'captioner']
    completed = [event for event in events if event['event'] == 'operation_completed']
    assert events == report['operation_progress']
    assert [(event['input_examples'], event['output_examples']) for event in completed] == [
        (len(original_rows), len(final_rows)), (len(final_rows), len(final_rows)),
    ]
    assert completed[0]['details']['split_manifest'] == manifest
    assert report['operation_lineage']['operations'][0]['details']['split_manifest'] == manifest


def test_assignments_are_seeded_row_order_independent_and_do_not_touch_global_rng(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    reversed_source = tmp_path / 'reversed.csv'
    examples = _examples(30)
    _write_source(source, examples)
    _write_source(reversed_source, list(reversed(examples)))
    original_state = random.getstate()
    try:
        random.seed(123456)
        state = random.getstate()
        first = materialize_dataset_pipeline(_config(tmp_path, source, [_split_step(seed=17)]), tmp_path / 'first')
        assert random.getstate() == state
    finally:
        random.setstate(original_state)
    second = materialize_dataset_pipeline(_config(tmp_path, reversed_source, [_split_step(seed=17)]), tmp_path / 'second')
    first_manifest = first['split_manifests'][0]
    second_manifest = second['split_manifests'][0]
    assert first_manifest['group_assignments'] == second_manifest['group_assignments']
    assert first_manifest['counts'] == second_manifest['counts']

    changed_assignments = []
    for seed in (18, 19, 20):
        report = materialize_dataset_pipeline(_config(tmp_path, source, [_split_step(seed=seed)]), tmp_path / f'seed-{seed}')
        changed_assignments.append(report['split_manifests'][0]['group_assignments'])
    assert any(assignments != first_manifest['group_assignments'] for assignments in changed_assignments)


def test_repeat_execution_keeps_all_previous_files_and_uses_fresh_destinations(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    _write_source(source, _examples())
    original = source.read_bytes()
    run = tmp_path / 'run'
    first = materialize_dataset_pipeline(_config(tmp_path, source, [_split_step()]), run)
    first_split = first['split_manifests'][0]
    old_paths = [Path(first['output_manifest']), Path(first['report_path']), Path(first_split['path'])]
    old_paths.extend(Path(first_split['partitions'][name]['path']) for name in PARTITIONS)
    old_bytes = {path: path.read_bytes() for path in old_paths}

    second = materialize_dataset_pipeline(_config(tmp_path, source, [_split_step()]), run)
    second_split = second['split_manifests'][0]
    new_paths = [Path(second['output_manifest']), Path(second['report_path']), Path(second_split['path'])]
    new_paths.extend(Path(second_split['partitions'][name]['path']) for name in PARTITIONS)
    assert set(old_paths).isdisjoint(new_paths)
    assert all(path.read_bytes() == content for path, content in old_bytes.items())
    assert first_split['group_assignments'] == second_split['group_assignments']
    assert source.read_bytes() == original


def test_explicit_all_passes_all_rows_and_warns_that_holdout_is_not_enforced(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    examples = _examples()
    _write_source(source, examples)
    config = _config(tmp_path, source, [_split_step(selected_split='all')])
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    manifest = report['split_manifests'][0]
    result = _rows(config.dataset.manifest_csv)
    assert len(result) == len(examples)
    assert {row['split'] for row in result} == set(PARTITIONS)
    assert manifest['selection']['other_partitions_excluded_from_pipeline_rows'] is False
    assert 'does not enforce a holdout' in manifest['selection']['note']
    assert 'all_no_holdout' in _codes(manifest)
    assert manifest['diagnostics']['status'] == 'warning'


@pytest.mark.parametrize('selected', ['validation', 'test'])
def test_explicit_non_train_selection_only_passes_that_partition(tmp_path: Path, selected: str) -> None:
    source = tmp_path / 'source.csv'
    _write_source(source, _examples())
    config = _config(tmp_path, source, [_split_step(selected_split=selected)])
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    manifest = report['split_manifests'][0]
    result = _rows(config.dataset.manifest_csv)
    partition = _rows(Path(manifest['partitions'][selected]['path']))
    assert result and {row['id'] for row in result} == {row['id'] for row in partition}
    assert all(row['split'] == selected for row in result)
    assert 'non_train_selection' in _codes(manifest)
    assert 'does not bind' in manifest['selection']['note']


def test_ordered_caption_before_split_is_present_in_partition_snapshots(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    _write_source(source, _examples())
    config = _config(tmp_path, source, [
        {'type': 'captioner', 'params': {'provider': 'filename', 'prompt_preset': 'before'}},
        _split_step(),
    ])
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    manifest = report['split_manifests'][0]
    first_operation = report['operation_lineage']['operations'][0]
    assert manifest['source']['input_lineage_id'] == first_operation['output_lineage_id']
    for name in PARTITIONS:
        assert all(row['caption'].startswith('before, ') for row in _rows(Path(manifest['partitions'][name]['path'])))


def test_missing_identity_is_rejected_or_explicitly_diagnosed_without_filename_guessing(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    _write_source(source, [_example('orphan')])
    original = source.read_bytes()
    config = _config(tmp_path, source, [_split_step()])
    events: list[dict] = []
    with pytest.raises(ConfigError, match='missing group/parent identity'):
        materialize_dataset_pipeline(config, tmp_path / 'rejected', progress_callback=events.append)
    assert not (tmp_path / 'rejected').exists()
    assert config.dataset.manifest_csv == source and source.read_bytes() == original
    assert events[-1]['event'] == 'operation_failed'
    assert 'basename' in events[-1]['reason']

    allowed = _config(tmp_path, source, [_split_step(missing_identity_policy='use_id')])
    report = materialize_dataset_pipeline(allowed, tmp_path / 'allowed')
    manifest = report['split_manifests'][0]
    assert {'missing_group_identity', 'id_fallback'} <= _codes(manifest)
    assert manifest['diagnostics']['identity']['rows_using_id_fallback'] == 1
    assert manifest['diagnostics']['identity']['configured_missing_rows']['group'] == 1
    assert manifest['diagnostics']['status'] == 'warning'

    no_id = tmp_path / 'no-id.csv'
    _write_source(no_id, [_example('')])
    with pytest.raises(ConfigError, match='missing group/parent identity'):
        materialize_dataset_pipeline(_config(tmp_path, no_id, [_split_step(missing_identity_policy='use_id')]), tmp_path / 'no-id-run')
    assert not (tmp_path / 'no-id-run').exists()


def test_parent_only_lineage_and_absent_configured_group_are_reported(tmp_path: Path) -> None:
    source = tmp_path / 'parent-only.csv'
    with source.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['id', 'parent_id', 'audio_path'])
        writer.writeheader()
        writer.writerows([
            {'id': 'root', 'parent_id': '', 'audio_path': 'root.wav'},
            {'id': 'child', 'parent_id': 'root', 'audio_path': 'child.wav'},
        ])
    config = _config(tmp_path, source, [_split_step(selected_split='all')])
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    manifest = report['split_manifests'][0]
    result = _rows(config.dataset.manifest_csv)
    assert len({row['split'] for row in result}) == 1
    assert manifest['counts']['input_groups'] == 1
    assert {'configured_column_missing', 'missing_group_identity'} <= _codes(manifest)
    identity = manifest['diagnostics']['identity']
    assert identity['configured_columns_present']['group'] is False
    assert identity['configured_missing_rows']['group'] == 2
    assert identity['rows_using_referenced_id'] == 1


def test_tiny_and_zero_ratio_partitions_are_precisely_diagnosed(tmp_path: Path) -> None:
    source = tmp_path / 'tiny.csv'
    _write_source(source, [_example('parent', 'only-group')])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_split_step()]), tmp_path / 'tiny-run')
    manifest = report['split_manifests'][0]
    assert {'insufficient_groups', 'empty_requested_partition', 'ratios_approximate'} <= _codes(manifest)
    assert manifest['diagnostics']['status'] == 'warning'
    assert manifest['counts']['partitions']['train']['groups'] == 1
    assert manifest['counts']['partitions']['validation']['groups'] == 0
    assert manifest['counts']['partitions']['test']['groups'] == 0

    zero = materialize_dataset_pipeline(
        _config(tmp_path, source, [_split_step(train_ratio=1, validation_ratio=0, test_ratio=0)]),
        tmp_path / 'zero-run',
    )['split_manifests'][0]
    disabled = [issue['partition'] for issue in zero['diagnostics']['issues'] if issue['code'] == 'disabled_partition']
    assert disabled == ['validation', 'test']
    assert zero['diagnostics']['status'] == 'warning'
    for name in ('validation', 'test'):
        ref = DatasetRef.from_dict(zero['partitions'][name])
        assert ref.example_count == 0 and ref.validate().status == 'valid'
        assert _rows(Path(ref.path)) == []
        with Path(ref.path).open('r', encoding='utf-8', newline='') as handle:
            assert 'split' in next(csv.reader(handle))


def test_empty_input_does_not_claim_populated_holdouts(tmp_path: Path) -> None:
    source = tmp_path / 'empty.csv'
    _write_source(source, [])
    config = _config(tmp_path, source, [_split_step()])
    report = materialize_dataset_pipeline(config, tmp_path / 'run')
    manifest = report['split_manifests'][0]
    assert {'empty_input', 'insufficient_groups', 'empty_requested_partition', 'empty_selected_partition'} <= _codes(manifest)
    assert manifest['diagnostics']['status'] == 'warning'
    assert manifest['counts']['input_groups'] == manifest['counts']['input_examples'] == 0
    assert _rows(config.dataset.manifest_csv) == []
    with config.dataset.manifest_csv.open('r', encoding='utf-8', newline='') as handle:
        assert 'split' in next(csv.reader(handle))


@pytest.mark.parametrize('params, message', [
    ({'seed': -1}, 'seed'),
    ({'seed': True}, 'seed'),
    ({'seed': 1.0}, 'seed'),
    ({'seed': '7'}, 'seed'),
    ({'seed': 4294967296}, 'seed'),
    ({'train_ratio': 0.9, 'validation_ratio': 0.2, 'test_ratio': 0.2}, 'sum'),
    ({'train_ratio': -0.1, 'validation_ratio': 0.5, 'test_ratio': 0.6}, 'train_ratio'),
    ({'train_ratio': True}, 'train_ratio'),
    ({'test_ratio': float('nan')}, 'finite'),
    ({'selected_split': 'ALL'}, 'selected_split'),
    ({'missing_identity_policy': 'guess_filename'}, 'missing_identity_policy'),
    ({'train_rato': 0.5}, 'Unsupported'),
    ({'id_column': 'parent_id'}, 'parent columns'),
])
def test_invalid_split_plan_has_no_side_effects(tmp_path: Path, params: dict, message: str) -> None:
    source = tmp_path / 'source.csv'
    _write_source(source, _examples())
    original = source.read_bytes()
    evidence = tmp_path / 'evidence.txt'
    evidence.write_bytes(b'unchanged')
    config = _config(tmp_path, source, [
        {'type': 'captioner', 'params': {'provider': 'filename'}},
        {'type': 'group_split', 'params': params},
    ])
    events: list[dict] = []
    with pytest.raises(ConfigError, match=message):
        materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    assert not (tmp_path / 'run').exists() and not events
    assert config.dataset.manifest_csv == source
    assert source.read_bytes() == original and evidence.read_bytes() == b'unchanged'


def test_visible_catalog_node_compiles_in_real_template_without_changing_diagnostics(project_root: Path) -> None:
    from arrietty.graph_catalog_data import data_node_definitions
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_shared import ROLE_DATASET_SOURCE_TRANSFORM
    from arrietty.graph_templates import _template_graph

    definition = data_node_definitions({'dataset_manifest': ''})['group_split']
    assert definition['role'] == ROLE_DATASET_SOURCE_TRANSFORM
    assert not definition.get('ui_hidden', False)
    fields = {field['key']: field for field in definition['fields']}
    assert fields['selected_split']['default'] == 'train'
    assert 'does not enforce holdout' in fields['selected_split']['help']
    assert fields['selected_split']['options'] == ['train', 'validation', 'test', 'all']

    graph = _template_graph(project_root, 'diffrhythm2')
    baseline = compile_graph_spec(graph, project_root=project_root)
    edge = next(item for item in graph['edges'] if item['source'] == 'dataset-source' and item['target'] == 'dataset-validator')
    graph['edges'].remove(edge)
    graph['nodes'].append({
        'id': 'group-split', 'type': 'group_split', 'position': {'x': 0, 'y': 0},
        'params': {'group_column': 'group_id', 'seed': 17, 'train_ratio': 0.8, 'validation_ratio': 0.1, 'test_ratio': 0.1, 'selected_split': 'train'},
    })
    graph['edges'].extend([
        {'source': 'dataset-source', 'source_port': 'dataset_source', 'target': 'group-split', 'target_port': 'dataset_source'},
        {'source': 'group-split', 'source_port': 'dataset_source', 'target': 'dataset-validator', 'target_port': 'dataset_source'},
    ])
    compiled = compile_graph_spec(graph, project_root=project_root)
    steps = compiled.config.dataset.preprocess_steps
    assert [step['type'] for step in steps] == ['group_split', 'dataset_validator']
    assert steps[0]['params']['seed'] == 17
    assert steps[0]['params']['selected_split'] == 'train'
    assert compiled.diagnostics == baseline.diagnostics
