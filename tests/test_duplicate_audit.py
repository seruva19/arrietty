from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')
sf = pytest.importorskip('soundfile')

from arrietty.config import ConfigError, RunConfig
from arrietty.data.operation_executor import DatasetOperationPlan, execute_dataset_operation_plan
from arrietty.data.pipeline import materialize_dataset_pipeline

RATE = 8000
FIELDS = ['id', 'audio_path', 'caption', 'split', 'group_id', 'parent_id', 'source_id', 'start_sec', 'end_sec', 'duration_sec']


def _config(tmp_path: Path, source: Path, steps: list[dict]) -> RunConfig:
    return RunConfig.from_dict({
        'project_name': 'duplicate-audit-test', 'output_dir': str(tmp_path / 'output'),
        'dataset': {'manifest_csv': str(source), 'preprocess_steps': steps},
        'trainer': {'backend': 'diffrhythm2', 'checkpoints_dir': str(tmp_path / 'checkpoints'),
            'vendor_repo': str(tmp_path / 'vendor'), 'model_variant': 'diffrhythm2'},
        'diffrhythm2': {'allow_experimental_logmel_targets': True},
    })


def _step(**params: object) -> dict:
    return {'type': 'duplicate_audit', 'params': params}


def _write(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _rows(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def _signals(tmp_path: Path) -> None:
    rng = np.random.default_rng(137)
    song = (rng.standard_normal(6 * RATE) * 0.12).astype(np.float32)
    sf.write(str(tmp_path / 'song.wav'), song, RATE, subtype='PCM_16')
    shutil.copyfile(tmp_path / 'song.wav', tmp_path / 'copy.wav')
    sf.write(str(tmp_path / 'fragment.wav'), song[2 * RATE:5 * RATE], RATE, subtype='PCM_16')
    other = (rng.standard_normal(6 * RATE) * 0.12).astype(np.float32)
    sf.write(str(tmp_path / 'other.wav'), other, RATE, subtype='PCM_16')
    noisy = song[2 * RATE:5 * RATE] + (rng.standard_normal(3 * RATE) * 0.025).astype(np.float32)
    sf.write(str(tmp_path / 'noisy.wav'), noisy, RATE, subtype='PCM_16')


def _audit(report: dict) -> tuple[dict, dict]:
    summary = report['duplicate_audits'][0]
    return summary, json.loads(Path(summary['report_path']).read_text(encoding='utf-8'))


def _candidate(audit: dict, method: str, names: set[str]) -> dict:
    ids = {item['row_id']: item['input_id'] for item in audit['rows']}
    return next(item for item in audit['candidates'] if item['method'] == method and {ids[value] for value in item['row_ids']} == names)


def _codes(audit: dict) -> set[str]:
    return {item['code'] for item in audit['diagnostics']['issues']}


def test_exact_fragment_stability_rejection_and_immutable_artifacts(tmp_path: Path) -> None:
    _signals(tmp_path)
    rows = [
        {'id': name, 'audio_path': file, 'split': split, 'group_id': name}
        for name, file, split in [('song', 'song.wav', 'train'), ('copy', 'copy.wav', 'train'),
            ('fragment', 'fragment.wav', 'validation'), ('other', 'other.wav', 'test')]
    ]
    source, reverse = tmp_path / 'source.csv', tmp_path / 'reverse.csv'
    _write(source, rows)
    _write(reverse, list(reversed(rows)))
    original = {path: path.read_bytes() for path in [source, tmp_path / 'song.wav', tmp_path / 'copy.wav', tmp_path / 'fragment.wav']}
    params = {'method': 'exact_source_and_pcm', 'threshold': 0.99, 'window_sec': 1, 'hop_sec': 0.5}
    events: list[dict] = []
    first = materialize_dataset_pipeline(_config(tmp_path, source, [_step(**params)]), tmp_path / 'run', progress_callback=events.append)
    summary, audit = _audit(first)
    exact = _candidate(audit, 'source_sha256', {'song', 'copy'})
    near = _candidate(audit, 'pcm_window_pearson', {'song', 'fragment'})
    assert exact['score'] is None and exact['evidence']['source_file_sha256'] == hashlib.sha256((tmp_path / 'song.wav').read_bytes()).hexdigest()
    assert exact['evidence']['same_physical_file'] is False
    assert exact['evidence']['consumed_audio_equality'] == 'not_asserted'
    assert near['score'] == 1 and near['threshold'] == 0.99 and near['cross_split'] == 'cross_split'
    by_row = {item['row_id']: item['input_id'] for item in audit['rows']}
    windows = {by_row[item['row_id']]: item for item in near['evidence']['windows']}
    assert windows['song']['window_start_frame'] == 2 * RATE
    assert windows['fragment']['window_start_frame'] == 0
    assert all(item['sample_rate_hz'] == RATE and item['channels'] == 1 for item in windows.values())
    assert not any({by_row[value] for value in item['row_ids']} == {'song', 'other'} for item in audit['candidates'])
    assert any({'song', 'copy', 'fragment'} <= {by_row[value] for value in group['row_ids']} for group in audit['candidate_groups'])
    assert first['operation_lineage']['operations'][0]['execution_mode'] == 'observer'
    assert events == first['operation_progress']
    assert next(event for event in events if event['event'] == 'operation_completed')['details']['duplicate_audit'] == summary
    assert len(_rows(Path(first['output_manifest']))) == len(rows)

    reversed_report = materialize_dataset_pipeline(_config(tmp_path, reverse, [_step(**params)]), tmp_path / 'reverse-run')
    _, reversed_audit = _audit(reversed_report)
    assert audit['audit_id'] == reversed_audit['audit_id']
    assert audit['candidates'] == reversed_audit['candidates']
    assert audit['candidate_groups'] == reversed_audit['candidate_groups']
    old_paths = [Path(first['output_manifest']), Path(first['report_path']), Path(summary['report_path']),
        Path(summary['decision_path']), Path(summary['input_rows_ref']['path'])]
    old_bytes = {path: path.read_bytes() for path in old_paths}
    rejection = near['candidate_id']
    second = materialize_dataset_pipeline(_config(tmp_path, source, [_step(**params, rejected_candidate_ids=rejection)]), tmp_path / 'run')
    second_summary, second_audit = _audit(second)
    rejected = _candidate(second_audit, 'pcm_window_pearson', {'song', 'fragment'})
    assert rejected['candidate_id'] == rejection and rejected['score'] == near['score'] and rejected['evidence'] == near['evidence']
    assert rejected['decision']['status'] == 'rejected' and rejection not in second_audit['active_candidate_ids']
    decision_doc = json.loads(Path(second_summary['decision_path']).read_text(encoding='utf-8'))
    assert decision_doc['requested_rejected_candidate_ids'] == [rejection]
    assert decision_doc['decisions'][0]['candidate_id'] == rejection
    assert Path(second_summary['report_path']) != Path(summary['report_path'])
    assert all(path.read_bytes() == content for path, content in old_bytes.items())
    assert all(path.read_bytes() == content for path, content in original.items())
    assert len(_rows(Path(second['output_manifest']))) == len(rows)


def test_threshold_and_unknown_exact_decision_are_explicit(tmp_path: Path) -> None:
    _signals(tmp_path)
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'song', 'audio_path': 'song.wav', 'split': 'train', 'group_id': 'a'},
        {'id': 'noisy', 'audio_path': 'noisy.wav', 'split': 'validation', 'group_id': 'b'}])
    low = materialize_dataset_pipeline(_config(tmp_path, source, [_step(threshold=0.9)]), tmp_path / 'low')
    _, low_audit = _audit(low)
    match = _candidate(low_audit, 'pcm_window_pearson', {'song', 'noisy'})
    assert 0.9 <= match['score'] < 1
    high = materialize_dataset_pipeline(_config(tmp_path, source, [_step(threshold=1)]), tmp_path / 'high')
    _, high_audit = _audit(high)
    assert not any(item['method'] == 'pcm_window_pearson' for item in high_audit['candidates'])
    events: list[dict] = []
    invalid = _config(tmp_path, source, [_step(method='exact_source', rejected_candidate_ids='candidate-' + '0' * 64)])
    with pytest.raises(ConfigError, match='rejected candidate IDs are unknown'):
        materialize_dataset_pipeline(invalid, tmp_path / 'unknown', progress_callback=events.append)
    assert not (tmp_path / 'unknown').exists()
    assert events[-1]['event'] == 'operation_failed' and invalid.dataset.manifest_csv == source


def test_bounded_same_source_is_not_identical_consumed_audio(tmp_path: Path) -> None:
    _signals(tmp_path)
    source = tmp_path / 'source.csv'
    _write(source, [
        {'id': 'a', 'audio_path': 'song.wav', 'start_sec': '0', 'end_sec': '3', 'split': 'train', 'group_id': 'a'},
        {'id': 'b', 'audio_path': 'song.wav', 'start_sec': '2', 'end_sec': '5', 'split': 'validation', 'group_id': 'b'},
        {'id': 'c', 'audio_path': 'song.wav', 'start_sec': '3', 'end_sec': '6', 'split': 'test', 'group_id': 'c'},
        {'id': 'copy', 'audio_path': 'copy.wav', 'start_sec': '0', 'end_sec': '3', 'split': 'train', 'group_id': 'd'},
    ])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step(method='exact_source')]), tmp_path / 'run')
    _, audit = _audit(report)
    pair = _candidate(audit, 'source_sha256', {'a', 'b'})
    assert pair['evidence']['same_reference_interval'] is False
    assert pair['evidence']['consumed_audio_equality'] == 'not_asserted'
    ids = {item['row_id']: item['input_id'] for item in audit['rows']}
    overlap = next(item for item in audit['same_source_pairs'] if {ids[value] for value in item['row_ids']} == {'a', 'b'})
    assert overlap['overlap']['frames'] == RATE and overlap['overlap']['seconds'] == 1
    touching = next(item for item in audit['same_source_pairs'] if {ids[value] for value in item['row_ids']} == {'a', 'c'})
    assert touching['overlap']['frames'] == 0
    copied = _candidate(audit, 'source_sha256', {'a', 'copy'})
    assert copied['evidence']['same_physical_file'] is False and copied['evidence']['same_reference_interval'] is True
    assert len(_rows(Path(report['output_manifest']))) == 4


def test_diagnostics_silence_invalid_nonfinite_unknown_and_limits(tmp_path: Path) -> None:
    sf.write(str(tmp_path / 'silence.wav'), np.zeros(2 * RATE, dtype=np.float32), RATE, subtype='PCM_16')
    shutil.copyfile(tmp_path / 'silence.wav', tmp_path / 'silence-copy.wav')
    (tmp_path / 'bad.wav').write_bytes(b'not an audio file')
    nonfinite = np.ones(2 * RATE, dtype=np.float32) * 0.1
    nonfinite[123] = np.nan
    sf.write(str(tmp_path / 'nan.wav'), nonfinite, RATE, subtype='FLOAT')
    sf.write(str(tmp_path / 'short.wav'), np.ones(RATE // 4, dtype=np.float32) * 0.1, RATE, subtype='FLOAT')
    source = tmp_path / 'source.csv'
    _write(source, [
        {'id': 'duplicate', 'audio_path': 'silence.wav'},
        {'id': 'duplicate', 'audio_path': 'silence-copy.wav', 'split': 'mystery'},
        {'id': '', 'audio_path': 'bad.wav'},
        {'id': 'nan', 'audio_path': 'nan.wav'},
        {'id': 'short', 'audio_path': 'short.wav'},
    ])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step(error_policy='skip')]), tmp_path / 'run')
    _, audit = _audit(report)
    assert audit['status'] == 'incomplete'
    assert {'pcm_silent_or_constant_windows', 'unsupported_or_invalid_audio', 'pcm_non_finite', 'pcm_too_short',
        'unknown_split', 'missing_group', 'duplicate_id', 'missing_id'} <= _codes(audit)
    assert not any(item['method'] == 'pcm_window_pearson' for item in audit['candidates'])
    assert all(item['score'] is None for item in audit['candidates'])
    assert len(_rows(Path(report['output_manifest']))) == 5
    with pytest.raises(ConfigError, match='unsupported_or_invalid_audio'):
        materialize_dataset_pipeline(_config(tmp_path, source, [_step(method='exact_source', error_policy='error')]), tmp_path / 'error')
    assert not (tmp_path / 'error').exists()

    _signals(tmp_path)
    _write(source, [{'id': 'song', 'audio_path': 'song.wav', 'split': 'train', 'group_id': 'a'},
        {'id': 'fragment', 'audio_path': 'fragment.wav', 'split': 'validation', 'group_id': 'b'}])
    limited = materialize_dataset_pipeline(_config(tmp_path, source, [_step(max_window_comparisons=1)]), tmp_path / 'pair-limit')
    _, limited_audit = _audit(limited)
    assert limited_audit['status'] == 'incomplete' and 'pcm_pair_budget' in _codes(limited_audit)
    assert limited_audit['unverified_pcm_pairs'][0]['required_window_comparisons'] > 1
    hash_limited = materialize_dataset_pipeline(_config(tmp_path, source, [_step(max_file_bytes=4)]), tmp_path / 'hash-limit')
    _, hash_audit = _audit(hash_limited)
    assert hash_audit['status'] == 'incomplete' and 'hash_file_limit' in _codes(hash_audit)
    assert all(not item['audio']['sha256_verified'] for item in hash_audit['rows'])
    duration_limited = materialize_dataset_pipeline(_config(tmp_path, source, [_step(max_audio_seconds=2)]), tmp_path / 'duration-limit')
    _, duration_audit = _audit(duration_limited)
    assert 'pcm_duration_limit' in _codes(duration_audit)
    assert all(item['pcm']['status'] == 'unverified' for item in duration_audit['rows'])


def test_recorded_cross_split_lineage_is_separate_from_audio_candidates(tmp_path: Path) -> None:
    _signals(tmp_path)
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'a', 'audio_path': 'song.wav', 'split': 'train', 'group_id': 'shared', 'parent_id': 'root'},
        {'id': 'b', 'audio_path': 'other.wav', 'split': 'validation', 'group_id': 'shared', 'parent_id': 'root'},
        {'id': 'c', 'audio_path': 'fragment.wav'}])
    report = materialize_dataset_pipeline(_config(tmp_path, source, [_step(method='exact_source')]), tmp_path / 'run')
    _, audit = _audit(report)
    assert not audit['candidates']
    leakage = audit['recorded_lineage_leakage']['cross_split_pairs']
    assert len(leakage) == 1
    assert leakage[0]['recorded_identity']['shared_groups'] == ['shared']
    assert leakage[0]['recorded_identity']['shared_parents'] == ['root']
    assert {'unknown_split', 'missing_group'} <= _codes(audit)


def test_visible_compiled_chain_inspects_all_real_split_snapshots_but_passes_train(project_root: Path, tmp_path: Path) -> None:
    from arrietty.graph_catalog_data import data_node_definitions
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_shared import ROLE_DATASET_SOURCE_TRANSFORM
    from arrietty.graph_templates import _template_graph

    _signals(tmp_path)
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'song', 'audio_path': 'song.wav', 'group_id': 'a', 'duration_sec': '6'},
        {'id': 'fragment', 'audio_path': 'fragment.wav', 'group_id': 'b', 'duration_sec': '3'}])
    original = source.read_bytes()
    definition = data_node_definitions({'dataset_manifest': ''})['duplicate_audit']
    assert definition['role'] == ROLE_DATASET_SOURCE_TRANSFORM and not definition.get('ui_hidden', False)
    fields = {field['key']: field for field in definition['fields']}
    assert fields['scope']['options'] == ['current_rows', 'last_split_all']
    assert 'not a probability' in fields['threshold']['help']
    graph = _template_graph(project_root, 'diffrhythm2')
    next(node for node in graph['nodes'] if node['id'] == 'dataset-source')['params']['manifest_csv'] = str(source)
    next(node for node in graph['nodes'] if node['id'] == 'dataset-validator')['params']['fail_on_error'] = False
    edge = next(item for item in graph['edges'] if item['source'] == 'dataset-source' and item['target'] == 'dataset-validator')
    graph['edges'].remove(edge)
    graph['nodes'].extend([
        {'id': 'split', 'type': 'group_split', 'position': {'x': 0, 'y': 0},
            'params': {'train_ratio': 0.5, 'validation_ratio': 0.5, 'test_ratio': 0}},
        {'id': 'audit', 'type': 'duplicate_audit', 'position': {'x': 0, 'y': 0},
            'params': {'scope': 'last_split_all', 'method': 'exact_source_and_pcm', 'threshold': 0.99}},
    ])
    graph['edges'].extend([
        {'source': 'dataset-source', 'source_port': 'dataset_source', 'target': 'split', 'target_port': 'dataset_source'},
        {'source': 'split', 'source_port': 'dataset_source', 'target': 'audit', 'target_port': 'dataset_source'},
        {'source': 'audit', 'source_port': 'dataset_source', 'target': 'dataset-validator', 'target_port': 'dataset_source'},
    ])
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert [item['type'] for item in compiled.config.dataset.preprocess_steps] == ['group_split', 'duplicate_audit', 'dataset_validator']
    events: list[dict] = []
    report = materialize_dataset_pipeline(compiled.config, tmp_path / 'run', progress_callback=events.append)
    summary, audit = _audit(report)
    near = _candidate(audit, 'pcm_window_pearson', {'song', 'fragment'})
    assert near['cross_split'] == 'cross_split' and near['score'] == 1
    assert summary['audited_examples'] == 2 and summary['rows_changed'] is False
    assert audit['input']['scope_origin']['kind'] == 'last_split_all'
    split = report['split_manifests'][0]
    assert split['selection']['selected_split'] == 'train'
    for name, ref in audit['input']['scope_origin']['partition_refs'].items():
        assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest() == ref['digest']
        assert len(_rows(Path(ref['path']))) == split['counts']['partitions'][name]['examples']
    final = _rows(Path(report['output_manifest']))
    assert len(final) == 1 and final[0]['split'] == 'train'
    assert {row['id'] for row in final} == {row['id'] for row in _rows(Path(split['partitions']['train']['path']))}
    assert events == report['operation_progress'] and source.read_bytes() == original


def test_split_snapshot_tampering_fails_before_audit_artifacts(tmp_path: Path) -> None:
    _signals(tmp_path)
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'song', 'audio_path': 'song.wav', 'group_id': 'a'},
        {'id': 'fragment', 'audio_path': 'fragment.wav', 'group_id': 'b'}])
    steps = [{'type': 'group_split', 'params': {'train_ratio': 0.5, 'validation_ratio': 0.5, 'test_ratio': 0}}, _step(scope='last_split_all')]
    events: list[dict] = []
    def tamper(event: dict) -> None:
        events.append(event)
        if event['event'] == 'operation_completed' and event['operation_type'] == 'group_split':
            path = Path(event['details']['split_manifest']['partitions']['train']['path'])
            path.write_bytes(path.read_bytes() + b'tampered')
    with pytest.raises(ConfigError, match='SHA256 mismatch'):
        materialize_dataset_pipeline(_config(tmp_path, source, steps), tmp_path / 'run', progress_callback=tamper)
    assert events[-1]['event'] == 'operation_failed'
    assert not list((tmp_path / 'run').glob('duplicate-audit-*'))


@pytest.mark.parametrize('params', [
    {'scope': 'last_split_all'}, {'scope': 'arbitrary_path'}, {'report_path': '/tmp/report.json'},
    {'method': 'embedding'}, {'threshold': 0}, {'threshold': True}, {'window_sec': 0},
    {'window_sec': 1, 'hop_sec': 2}, {'error_policy': 'ignore'}, {'max_rows': 20001},
    {'rejected_candidate_ids': ['not-a-candidate']}, {'split_column': 'id'},
])
def test_invalid_whole_plan_is_rejected_before_io_or_events(tmp_path: Path, params: dict) -> None:
    source = tmp_path / 'missing.csv'
    evidence = tmp_path / 'evidence'
    evidence.write_bytes(b'unchanged')
    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'filename'}}, _step(**params)])
    events: list[dict] = []
    with pytest.raises(ConfigError):
        materialize_dataset_pipeline(config, tmp_path / 'run', progress_callback=events.append)
    assert not events and not (tmp_path / 'run').exists()
    assert config.dataset.manifest_csv == source and evidence.read_bytes() == b'unchanged'


def test_planning_rows_guard_and_bounded_audit(tmp_path: Path) -> None:
    _signals(tmp_path)
    source = tmp_path / 'source.csv'
    _write(source, [{'id': 'song', 'audio_path': 'song.wav', 'duration_sec': '6', 'group_id': 'g'}])
    plan = DatasetOperationPlan.from_legacy([
        {'type': 'batch_segment_planner', 'params': {'window_sec': 3, 'hop_sec': 3, 'min_region_sec': 3, 'output_mode': 'planning_rows'}},
        _step(method='exact_source'),
    ])
    config = _config(tmp_path, source, [])
    with pytest.raises(ConfigError, match='planning_only'):
        execute_dataset_operation_plan(config, tmp_path / 'rejected', plan)
    assert not (tmp_path / 'rejected').exists()
    report = execute_dataset_operation_plan(config, tmp_path / 'planning', plan, planning_only=True)
    _, audit = _audit(report)
    assert report['training_prohibited'] and config.dataset.manifest_csv == source
    assert len(audit['rows']) == 2 and len(audit['same_source_pairs']) == 1
    exact = next(item for item in audit['candidates'] if item['method'] == 'source_sha256')
    assert exact['evidence']['same_reference_interval'] is False
    assert exact['evidence']['consumed_audio_equality'] == 'not_asserted'
