from __future__ import annotations

import csv
import hashlib
import json
import wave
from pathlib import Path

import pytest

from arrietty.artifact_contracts import DatasetRef
from arrietty.config import ConfigError, RunConfig
from arrietty.data.operation_executor import DatasetOperationPlan, execute_dataset_operation_plan
from arrietty.data.pipeline import materialize_dataset_pipeline


FIELDS = [
    'id', 'audio_path', 'duration_sec', 'source_duration_sec', 'start_sec', 'end_sec',
    'group_id', 'parent_id', 'source_parent_id', 'source_parent', 'source_id', 'caption',
]


def _config(tmp_path: Path, source: Path, steps: list[dict]) -> RunConfig:
    return RunConfig.from_dict({
        'project_name': 'segment-test', 'output_dir': str(tmp_path / 'output'),
        'dataset': {'manifest_csv': str(source), 'preprocess_steps': steps},
        'trainer': {
            'backend': 'diffrhythm2', 'checkpoints_dir': str(tmp_path / 'checkpoints'),
            'vendor_repo': str(tmp_path / 'vendor'), 'model_variant': 'diffrhythm2',
        },
        'diffrhythm2': {'allow_experimental_logmel_targets': True},
    })


def _step(**params: object) -> dict:
    return {'type': 'batch_segment_planner', 'params': {
        'window_sec': 4, 'hop_sec': 2, 'min_region_sec': 1,
        'boundary': 'drop', 'duration_mode': 'metadata_only', **params,
    }}


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def _artifacts(report: dict, index: int = 0) -> tuple[dict, dict, dict]:
    summary = report['batch_segment_plans'][index]
    manifest = json.loads(Path(summary['region_manifest_path']).read_text(encoding='utf-8'))
    coverage = json.loads(Path(summary['coverage_report_path']).read_text(encoding='utf-8'))
    return summary, manifest, coverage


def _intervals(manifest: dict) -> list[tuple[float, float]]:
    return [(item['start_sec'], item['end_sec']) for item in manifest['regions']]


def test_visible_node_compiles_real_trainer_graph_and_rejects_region_consumption(project_root: Path) -> None:
    from arrietty.graph_catalog_data import data_node_definitions
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_shared import ROLE_DATASET_SOURCE_TRANSFORM
    from arrietty.graph_templates import _template_graph

    definition = data_node_definitions({'dataset_manifest': ''})['batch_segment_planner']
    assert definition['role'] == ROLE_DATASET_SOURCE_TRANSFORM
    assert not definition.get('ui_hidden', False)
    fields = {field['key']: field for field in definition['fields']}
    output_mode = fields['output_mode']
    assert output_mode['kind'] == 'select'
    assert output_mode['default'] == 'observer'
    assert output_mode['options'] == [output_mode['default']]
    help_text = output_mode['help'].lower()
    assert 'writes a region manifest' in help_text and 'coverage report' in help_text
    assert 'original audio and rows remain unchanged' in help_text
    assert 'regions are not automatically applied to training' in help_text
    assert not any(detail in help_text for detail in (
        'planning_rows', 'execute_dataset_operation_plan', 'planning_only',
        'source_parent_column', 'source parent column', 'region_ancestor_id',
    ))
    for key in ('window_sec', 'hop_sec', 'min_region_sec'):
        assert fields[key]['kind'] == 'number'
    assert fields['boundary']['options'] == ['drop', 'cover_tail', 'pad']
    assert fields['duration_mode']['options'] == ['metadata_only', 'metadata_or_probe']
    assert fields['duration_scope']['options'] == ['source', 'row']
    assert fields['invalid_row_policy']['options'] == ['error', 'skip']
    assert fields['short_policy']['options'] == ['error', 'skip']
    graph = _template_graph(project_root, 'diffrhythm2')
    baseline = compile_graph_spec(graph, project_root=project_root)
    edge = next(item for item in graph['edges'] if item['source'] == 'dataset-source' and item['target'] == 'dataset-validator')
    graph['edges'].remove(edge)
    node = json.loads(json.dumps({
        'id': 'segment', 'type': 'batch_segment_planner', 'position': {'x': 0, 'y': 0},
        'params': {**_step()['params'], 'output_mode': output_mode['default']},
    }))
    assert node['params']['output_mode'] == 'observer'
    graph['nodes'].append(node)
    graph['edges'].extend([
        {'source': 'dataset-source', 'source_port': 'dataset_source', 'target': 'segment', 'target_port': 'dataset_source'},
        {'source': 'segment', 'source_port': 'dataset_source', 'target': 'dataset-validator', 'target_port': 'dataset_source'},
    ])
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert [item['type'] for item in compiled.config.dataset.preprocess_steps] == ['batch_segment_planner', 'dataset_validator']
    assert compiled.config.dataset.preprocess_steps[0]['params']['hop_sec'] == 2
    assert compiled.diagnostics == baseline.diagnostics
    node['params']['output_mode'] = 'planning_rows'
    with pytest.raises(ConfigError, match='cannot feed a trainer graph'):
        compile_graph_spec(graph, project_root=project_root)


def test_observer_executes_in_order_and_never_replaces_rows_with_regions(tmp_path: Path) -> None:
    audio_dir = tmp_path / 'audio'
    audio_dir.mkdir()
    keep_audio = audio_dir / 'keep.wav'
    drop_audio = audio_dir / 'drop.wav'
    keep_audio.write_bytes(b'keep original')
    drop_audio.write_bytes(b'drop original')
    source = tmp_path / 'source.csv'
    _write(source, [
        {'id': 'keep', 'group_id': 'g', 'audio_path': 'audio/keep.wav', 'duration_sec': '10'},
        {'id': 'drop', 'group_id': 'h', 'audio_path': 'audio/drop.wav', 'duration_sec': '10'},
    ])
    original = source.read_bytes()
    steps = [
        {'type': 'dataset_filter', 'params': {'match_column': 'id', 'match_mode': 'exact', 'include_pattern': 'keep'}},
        _step(hop_sec=3),
        {'type': 'group_split', 'params': {'selected_split': 'all'}},
        {'type': 'captioner', 'params': {'provider': 'filename', 'prompt_preset': 'after'}},
    ]
    plan = DatasetOperationPlan.from_legacy(steps)
    assert DatasetOperationPlan.from_dict(plan.to_dict()).to_dict() == plan.to_dict()
    config = _config(tmp_path, source, plan.as_preprocess_steps())
    events: list[dict] = []
    report = materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    summary, manifest, coverage = _artifacts(report)
    assert manifest['kind'] == 'region_manifest' and manifest['version'] == 1
    assert coverage['kind'] == 'segment_coverage_report' and coverage['version'] == 1
    assert _intervals(manifest) == [(0, 4), (3, 7), (6, 10)]
    assert coverage['input_domain_coverage']['covered_sec'] == 10
    assert coverage['input_domain_coverage']['known_domain_fraction'] == 1
    assert summary['audio_cut'] is False and manifest['semantics']['bounds_applied_to_audio'] is False
    assert report['audio_outputs_written'] == 0 and report['validation_only'] is False
    assert [item['type'] for item in report['operation_lineage']['operations']] == [item['type'] for item in steps]
    assert report['operation_lineage']['operations'][1]['execution_mode'] == 'observer'
    assert events == report['operation_progress']
    final = _rows(config.dataset.manifest_csv)
    assert len(final) == 1 and final[0]['id'] == 'keep' and final[0]['caption'] == 'after, keep'
    assert not final[0]['start_sec'] and not final[0]['end_sec']
    assert Path(final[0]['audio_path']) == keep_audio.resolve()
    source_ref = DatasetRef.from_dict(manifest['input']['manifest_ref'])
    current_ref = DatasetRef.from_dict(manifest['input']['current_rows_ref'])
    region_ref = DatasetRef.from_dict(manifest['region_rows_ref'])
    assert source_ref.validate().status == current_ref.validate().status == region_ref.validate().status == 'valid'
    assert source_ref.digest == hashlib.sha256(original).hexdigest()
    assert current_ref.example_count == 1 and region_ref.example_count == 3
    assert region_ref.digest == hashlib.sha256(Path(region_ref.path).read_bytes()).hexdigest()
    assert region_ref.provenance.extra['training_prohibited'] is True
    assert coverage['source_bytes_verified'] is False and 'CSV bytes only' in coverage['digest_scope']
    assert all(Path(item['audio_path']) == keep_audio.resolve() for item in manifest['regions'])
    assert source.read_bytes() == original and keep_audio.read_bytes() == b'keep original' and drop_audio.read_bytes() == b'drop original'


def test_explicit_planning_rows_flow_through_group_split_without_training(tmp_path: Path) -> None:
    source = tmp_path / 'source.csv'
    for name in ('a', 'b', 'c'):
        (tmp_path / f'{name}.wav').write_bytes(name.encode())
    _write(source, [
        {'id': 'a', 'audio_path': 'a.wav', 'duration_sec': '8', 'parent_id': 'shared', 'source_parent_id': 'x', 'source_parent': 'y'},
        {'id': 'b', 'audio_path': 'b.wav', 'duration_sec': '8', 'parent_id': 'shared', 'source_parent_id': 'z', 'source_parent': 'w'},
        {'id': 'c', 'audio_path': 'c.wav', 'duration_sec': '8', 'parent_id': 'other'},
    ])
    steps = [
        _step(hop_sec=4, output_mode='planning_rows'),
        {'type': 'group_split', 'params': {
            'source_parent_column': 'region_ancestor_id', 'selected_split': 'all',
            'train_ratio': 0.5, 'validation_ratio': 0.5, 'test_ratio': 0,
        }},
        {'type': 'captioner', 'params': {'provider': 'filename'}},
    ]
    plan = DatasetOperationPlan.from_legacy(steps)
    config = _config(tmp_path, source, [])
    events: list[dict] = []
    with pytest.raises(ConfigError, match='planning_only'):
        execute_dataset_operation_plan(config, tmp_path / 'rejected', plan, progress_callback=events.append)
    assert not events and not (tmp_path / 'rejected').exists()
    report = execute_dataset_operation_plan(config, tmp_path / 'planning', plan, planning_only=True)
    assert report['validation_only'] and report['training_prohibited'] and report['planned_region_rows']
    assert config.dataset.manifest_csv == source
    result = _rows(Path(report['output_manifest']))
    assert len(result) == 6 and len({row['id'] for row in result}) == 6
    assert all(row['region_planning_only'] == 'true' and row['id'] == row['region_id'] for row in result)
    assert {row['parent_id'] for row in result} == {'a', 'b', 'c'}
    assert all(row['region_ancestor_id'] == 'shared' for row in result if row['parent_id'] in {'a', 'b'})
    assert len({row['split'] for row in result if row['parent_id'] in {'a', 'b'}}) == 1
    assert report['split_manifests'][0]['counts']['input_groups'] == 2
    assert report['operation_lineage']['operations'][0]['execution_mode'] == 'planning_rows'
    assert all(row['caption'] for row in result)
    ref = DatasetRef.from_dict(report['materialized_manifest_ref'])
    assert ref.provenance.extra['training_prohibited'] is True

    no_ancestor = DatasetOperationPlan.from_legacy([_step(output_mode='planning_rows'), {'type': 'group_split', 'params': {}}])
    with pytest.raises(ConfigError, match='region_ancestor_id'):
        execute_dataset_operation_plan(config, tmp_path / 'bad-split', no_ancestor, planning_only=True)
    assert not (tmp_path / 'bad-split').exists()
    audio_after = DatasetOperationPlan.from_legacy([_step(output_mode='planning_rows'), {'type': 'audio_resample', 'params': {}}])
    with pytest.raises(ConfigError, match='do not honor planned region bounds'):
        execute_dataset_operation_plan(config, tmp_path / 'bad-audio', audio_after, planning_only=True)
    assert not (tmp_path / 'bad-audio').exists()


def test_row_order_fingerprints_and_fresh_exclusive_reruns(tmp_path: Path) -> None:
    for name in ('a', 'b'):
        (tmp_path / f'{name}.wav').write_bytes(f'{name} audio'.encode())
    rows = [
        {'id': 'a', 'audio_path': 'a.wav', 'duration_sec': '11'},
        {'id': 'b', 'audio_path': 'b.wav', 'duration_sec': '9'},
    ]
    source, reversed_source = tmp_path / 'source.csv', tmp_path / 'reverse.csv'
    _write(source, rows)
    _write(reversed_source, list(reversed(rows)))
    source_bytes = source.read_bytes()
    run = tmp_path / 'run'
    first = materialize_dataset_pipeline(_config(tmp_path, source, [_step(boundary='pad')]), run)
    first_summary, first_manifest, first_coverage = _artifacts(first)
    old_paths = [
        Path(first['output_manifest']), Path(first['report_path']), Path(first_summary['region_manifest_path']),
        Path(first_summary['coverage_report_path']), Path(first_summary['input_rows_ref']['path']),
        Path(first_summary['region_rows_ref']['path']),
    ]
    old_bytes = {path: path.read_bytes() for path in old_paths}
    second = materialize_dataset_pipeline(_config(tmp_path, source, [_step(boundary='pad')]), run)
    second_summary, second_manifest, second_coverage = _artifacts(second)
    new_paths = [
        Path(second['output_manifest']), Path(second['report_path']), Path(second_summary['region_manifest_path']),
        Path(second_summary['coverage_report_path']), Path(second_summary['input_rows_ref']['path']),
        Path(second_summary['region_rows_ref']['path']),
    ]
    assert set(old_paths).isdisjoint(new_paths)
    assert all(path.read_bytes() == data for path, data in old_bytes.items())
    assert first_summary['fingerprint'] == second_summary['fingerprint']
    assert first_manifest['regions'] == second_manifest['regions']
    assert first_coverage['sources'] == second_coverage['sources']
    reversed_report = materialize_dataset_pipeline(_config(tmp_path, reversed_source, [_step(boundary='pad')]), tmp_path / 'reverse-run')
    reversed_summary, reversed_manifest, reversed_coverage = _artifacts(reversed_report)
    assert reversed_summary['fingerprint'] == first_summary['fingerprint']
    assert reversed_manifest['regions'] == first_manifest['regions']
    assert reversed_coverage['sources'] == first_coverage['sources']
    assert reversed_manifest['input']['manifest_ref']['digest'] != first_manifest['input']['manifest_ref']['digest']
    assert source.read_bytes() == source_bytes and (tmp_path / 'a.wav').read_bytes() == b'a audio'


@pytest.mark.parametrize('boundary, expected, uncovered, padding', [
    ('drop', [(0, 4), (3, 7), (6, 10)], [[10, 11]], 0),
    ('pad', [(0, 4), (3, 7), (6, 10), (9, 11)], [], 2),
    ('cover_tail', [(0, 4), (3, 7), (6, 10), (7, 11)], [], 0),
])
def test_overlap_coverage_is_union_and_tail_is_honest(
    tmp_path: Path, boundary: str, expected: list, uncovered: list, padding: int,
) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'untouched')
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'p', 'audio_path': 'audio.wav', 'duration_sec': '11'}])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step(hop_sec=3, boundary=boundary)]), tmp_path / 'run')
    _, manifest, coverage = _artifacts(report)
    assert _intervals(manifest) == expected
    view = coverage['sources'][0]['input_coverage']
    assert view['uncovered_ranges'] == uncovered
    assert view['covered_sec'] == (10 if boundary == 'drop' else 11)
    assert manifest['regions'][-1]['pad_right_sec'] == padding
    assert all(item['end_sec'] <= 11 for item in manifest['regions'])
    assert coverage['source_bytes_verified'] is False


@pytest.mark.parametrize('boundary, uncovered', [
    ('drop', [[3, 5], [8, 12]]),
    ('pad', [[3, 5], [8, 10]]),
    ('cover_tail', [[3, 5], [8, 9]]),
])
def test_hop_gaps_are_reported_even_with_tail_policy(tmp_path: Path, boundary: str, uncovered: list) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'untouched')
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'p', 'audio_path': 'audio.wav', 'duration_sec': '12'}])
    report = materialize_dataset_pipeline(
        _config(tmp_path, source, [_step(window_sec=3, hop_sec=5, boundary=boundary)]), tmp_path / 'run',
    )
    _, _, coverage = _artifacts(report)
    assert coverage['sources'][0]['input_coverage']['uncovered_ranges'] == uncovered
    assert any(issue['code'] == 'gaps_possible' for issue in coverage['diagnostics'])


def test_bounded_rows_use_absolute_coordinates_and_union_per_source(tmp_path: Path) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'original')
    source = tmp_path / 'source.csv'
    _write(source, [
        {'id': 'p1', 'audio_path': 'audio.wav', 'duration_sec': '12', 'start_sec': '2', 'end_sec': '8'},
        {'id': 'p2', 'audio_path': 'audio.wav', 'duration_sec': '12', 'start_sec': '5', 'end_sec': '11'},
    ])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step(window_sec=3, hop_sec=3)]), tmp_path / 'run')
    _, manifest, coverage = _artifacts(report)
    assert sorted(_intervals(manifest)) == [(2, 5), (5, 8), (5, 8), (8, 11)]
    view = coverage['sources'][0]
    assert view['input_coverage']['domain_intervals'] == [[2, 11]]
    assert view['input_coverage']['covered_sec'] == 9
    assert view['source_coverage']['uncovered_ranges'] == [[0, 2], [11, 12]]
    assert len({region['source_id'] for region in manifest['regions']}) == 1


def test_nested_planning_preserves_absolute_bounds_and_lineage(tmp_path: Path) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'original')
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'parent', 'parent_id': 'root', 'audio_path': 'audio.wav', 'duration_sec': '40', 'start_sec': '10', 'end_sec': '26'}])
    plan = DatasetOperationPlan.from_legacy([
        _step(window_sec=8, hop_sec=8, output_mode='planning_rows'),
        _step(window_sec=3, hop_sec=3, output_mode='planning_rows'),
        {'type': 'group_split', 'params': {'source_parent_column': 'region_ancestor_id', 'selected_split': 'all'}},
    ])
    config = _config(tmp_path, source, [])
    report = execute_dataset_operation_plan(config, tmp_path / 'run', plan, planning_only=True)
    _, first, _ = _artifacts(report, 0)
    _, second, coverage = _artifacts(report, 1)
    assert _intervals(first) == [(10, 18), (18, 26)]
    assert sorted(_intervals(second)) == [(10, 13), (13, 16), (18, 21), (21, 24)]
    assert {region['parent_id'] for region in second['regions']} == {region['region_id'] for region in first['regions']}
    assert {region['source_id'] for region in first['regions']} == {region['source_id'] for region in second['regions']}
    assert coverage['sources'][0]['input_coverage']['uncovered_ranges'] == [[16, 18], [24, 26]]
    assert report['split_manifests'][0]['counts']['input_groups'] == 1
    assert config.dataset.manifest_csv == source and (tmp_path / 'audio.wav').read_bytes() == b'original'


def test_short_tail_and_short_input_are_rejected_or_diagnosed(tmp_path: Path) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'original')
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'p', 'audio_path': 'audio.wav', 'duration_sec': '5'}])
    params = dict(window_sec=4, hop_sec=4, min_region_sec=2, boundary='pad')
    with pytest.raises(ConfigError, match='tail_too_short'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step(**params)]), tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step(**params, short_policy='skip')]), tmp_path / 'skip')
    _, manifest, coverage = _artifacts(report)
    assert _intervals(manifest) == [(0, 4)]
    assert coverage['sources'][0]['input_coverage']['uncovered_ranges'] == [[4, 5]]
    assert any(issue['code'] == 'tail_too_short' for issue in coverage['diagnostics'])
    _write(source, [{'id': 'p', 'audio_path': 'audio.wav', 'duration_sec': '2'}])
    with pytest.raises(ConfigError, match='input_shorter_than_window'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), tmp_path / 'short')
    skipped = materialize_dataset_pipeline(_config(tmp_path, source, [_step(short_policy='skip')]), tmp_path / 'short-skip')
    _, manifest, coverage = _artifacts(skipped)
    assert manifest['regions'] == [] and coverage['status'] == 'incomplete'
    assert coverage['input_domain_coverage']['complete_input_fraction'] == 0
    _write(source, [])
    with pytest.raises(ConfigError, match='empty input'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step()]), tmp_path / 'empty')


@pytest.mark.parametrize('params', [
    {}, {'window_sec': 4}, {'window_sec': True, 'hop_sec': 1},
    {'window_sec': 0, 'hop_sec': 1}, {'window_sec': -1, 'hop_sec': 1},
    {'window_sec': float('nan'), 'hop_sec': 1}, {'window_sec': 1, 'hop_sec': float('inf')},
    {'window_sec': 1, 'hop_sec': 0}, {'window_sec': 1, 'hop_sec': 1, 'min_region_sec': 2},
    {'window_sec': 1, 'hop_sec': 1, 'overlap_sec': 0},
    {'window_sec': 1, 'hop_sec': 1, 'boundary': 'clip'},
    {'window_sec': 1, 'hop_sec': 1, 'duration_scope': 'guess'},
    {'window_sec': 1, 'hop_sec': 1, 'invalid_row_policy': 'ignore'},
    {'window_sec': 1, 'hop_sec': 1, 'short_policy': 'ignore'},
    {'window_sec': 1, 'hop_sec': 1, 'output_mode': 'train'},
    {'window_sec': 1, 'hop_sec': 1, 'typo': 1},
])
def test_invalid_policy_is_rejected_before_io_or_events(tmp_path: Path, params: dict) -> None:
    source = tmp_path / 'nonexistent.csv'
    evidence = tmp_path / 'evidence'
    evidence.write_bytes(b'unchanged')
    config = _config(tmp_path, source, [
        {'type': 'captioner', 'params': {'provider': 'filename'}},
        {'type': 'batch_segment_planner', 'params': params},
    ])
    events: list[dict] = []
    with pytest.raises(ConfigError):
        materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    assert not events and not (tmp_path / 'run').exists()
    assert evidence.read_bytes() == b'unchanged' and config.dataset.manifest_csv == source


@pytest.mark.parametrize('patch, extra, code', [
    ({'audio_path': ''}, {}, 'missing_audio_path'),
    ({'audio_path': 'missing.wav'}, {}, 'missing_audio_file'),
    ({'duration_sec': ''}, {}, 'duration_unknown'),
    ({'duration_sec': 'NaN'}, {}, 'invalid_duration'),
    ({'duration_sec': 'inf'}, {}, 'invalid_duration'),
    ({'duration_sec': '0'}, {}, 'invalid_duration'),
    ({'duration_sec': '-1'}, {}, 'invalid_duration'),
    ({'start_sec': '1'}, {}, 'incomplete_bounds'),
    ({'start_sec': '3', 'end_sec': '3'}, {}, 'empty_or_reversed_bounds'),
    ({'start_sec': '2', 'end_sec': '9'}, {}, 'bounds_out_of_source'),
    ({'start_sec': '1', 'end_sec': '5', 'duration_sec': '2'}, {'duration_scope': 'row'}, 'duration_conflict'),
])
def test_invalid_rows_fail_or_are_explicitly_skipped(
    tmp_path: Path, patch: dict, extra: dict, code: str,
) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'original')
    source = tmp_path / 'source.csv'
    row = {'id': 'p', 'audio_path': 'audio.wav', 'duration_sec': '6', **patch}
    _write(source, [row])
    with pytest.raises(ConfigError, match=code):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step(**extra)]), tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()
    report = materialize_dataset_pipeline(
        _config(tmp_path, source, [_step(**extra, invalid_row_policy='skip')]), tmp_path / 'skip',
    )
    _, manifest, coverage = _artifacts(report)
    assert manifest['regions'] == [] and coverage['status'] == 'incomplete'
    assert coverage['input_domain_coverage']['complete_input_fraction'] is None
    assert any(issue['code'] == code for issue in coverage['diagnostics'])
    assert len(_rows(Path(report['output_manifest']))) == 1


def test_duplicate_identities_and_region_limit_fail_without_artifacts(tmp_path: Path) -> None:
    (tmp_path / 'audio.wav').write_bytes(b'original')
    source = tmp_path / 'source.csv'
    _write(source, [
        {'id': 'same', 'audio_path': 'audio.wav', 'duration_sec': '5'},
        {'id': 'same', 'audio_path': 'audio.wav', 'duration_sec': '6'},
    ])
    with pytest.raises(ConfigError, match='duplicate input identities'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step(invalid_row_policy='skip')]), tmp_path / 'duplicate')
    assert not (tmp_path / 'duplicate').exists()
    _write(source, [{'id': 'p', 'audio_path': 'audio.wav', 'duration_sec': '2'}])
    with pytest.raises(ConfigError, match='region limit'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step(window_sec=1, hop_sec=0.000000001)]), tmp_path / 'limit')
    assert not (tmp_path / 'limit').exists()


def test_stereo_soundfile_header_probe_and_probe_error(tmp_path: Path) -> None:
    pytest.importorskip('soundfile')
    audio = tmp_path / 'stereo.wav'
    with wave.open(str(audio), 'wb') as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b'\x00' * (16000 * 2 * 2))
    original = audio.read_bytes()
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'p', 'audio_path': 'stereo.wav'}])
    report = materialize_dataset_pipeline(
        _config(tmp_path, source, [_step(window_sec=1, hop_sec=1, duration_mode='metadata_or_probe')]), tmp_path / 'run',
    )
    _, manifest, coverage = _artifacts(report)
    assert _intervals(manifest) == [(0, 1), (1, 2)]
    assert coverage['sources'][0]['source_duration_sec'] == 2
    assert coverage['parents'][0]['duration_evidence'] == 'soundfile_info'
    assert audio.read_bytes() == original
    bad = tmp_path / 'bad.wav'
    bad.write_bytes(b'not an audio header')
    _write(source, [{'id': 'p', 'audio_path': 'bad.wav'}])
    with pytest.raises(ConfigError, match='probe_failed'):
        materialize_dataset_pipeline(
            _config(tmp_path, source, [_step(duration_mode='metadata_or_probe')]), tmp_path / 'bad-run',
        )
    assert not (tmp_path / 'bad-run').exists()
