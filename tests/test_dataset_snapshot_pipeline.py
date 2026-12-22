from __future__ import annotations

import array
import copy
import csv
import hashlib
import json
import math
import os
import sys
import wave
from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.config_training import DatasetConfig
from arrietty.data import dataset_snapshots as store
from arrietty.data import pipeline
from arrietty.data.manifest_paths import materialize_manifest_paths


def _wav(path: Path, frequency: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = array.array('h', (int(8000 * math.sin(2 * math.pi * frequency * i / 8000)) for i in range(8000)))
    if sys.byteorder != 'little':
        samples.byteswap()
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(samples.tobytes())


def _dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, frequency in (('a', 220), ('b', 330)):
        _wav(root / name / 'clip.wav', frequency)
        (root / name / 'lyric.txt').write_text(name + ' lyrics', encoding='utf-8')
    _wav(root / 'reference' / 'reference.wav', 440)
    source = root / 'source.csv'
    names = ['id', 'audio_path', 'lyrics_path', 'reference_audio_path', 'caption', 'group_id', 'duration_sec', 'split']
    with source.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for name in ('a', 'b'):
            writer.writerow({
                'id': name, 'audio_path': name + '/clip.wav', 'lyrics_path': name + '/lyric.txt',
                'reference_audio_path': 'reference/reference.wav', 'caption': name + ' caption',
                'group_id': name, 'duration_sec': '1', 'split': 'train',
            })
    return source


def _steps():
    return [
        {'type': 'audio_resample', 'params': {'sample_rate': 16000, 'channels': 'mono'}},
        {'type': 'silence_trim', 'params': {}},
        {'type': 'captioner', 'params': {'provider': 'filename'}},
    ]


def _config(root: Path, source: Path, steps, *, enabled=True) -> RunConfig:
    dataset = {'manifest_csv': str(source), 'preprocess_steps': copy.deepcopy(steps)}
    if enabled:
        dataset['snapshot_cache_dir'] = str(root / 'snapshots')
    return RunConfig.from_dict({
        'project_name': 'snapshot-test', 'output_dir': str(root / 'output'),
        'dataset': dataset,
        'trainer': {'backend': 'diffrhythm2', 'checkpoints_dir': str(root / 'checkpoints'),
                    'vendor_repo': str(root / 'vendor'), 'model_variant': 'diffrhythm2'},
        'diffrhythm2': {'allow_experimental_logmel_targets': True},
    }, base_dir=root)


def _rows(path: Path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def _resolved(config: RunConfig, run: Path, name='dataset.resolved.csv') -> Path:
    run.mkdir(parents=True, exist_ok=True)
    report = materialize_manifest_paths(config, run)
    assert report is not None
    path = Path(report['output_manifest'])
    if path.name != name:
        renamed = path.with_name(name)
        path.rename(renamed)
        config.dataset.manifest_csv = renamed
        path = renamed
    return path


def _run(root, source, steps, run_name, *, resolved_name='dataset.resolved.csv', **kwargs):
    config = _config(root, source, steps)
    run = root / run_name
    current = _resolved(config, run, resolved_name)
    report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, **kwargs)
    return config, current, report


@pytest.fixture
def fake_audio(monkeypatch):
    calls = []
    def process(source, destination, steps):
        calls.append((source, destination, [item['type'] for item in steps]))
        destination.write_bytes(source.read_bytes() + b' transformed')
        return 1.0
    monkeypatch.setattr(pipeline, '_process_audio', process)
    return calls


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_two_runtime_style_inputs_reuse_real_executor_output(tmp_path, fake_audio):
    source = _dataset(tmp_path)
    originals = {path: path.read_bytes() for path in (source, tmp_path / 'a/clip.wav', tmp_path / 'a/lyric.txt')}
    run_a = tmp_path / 'run-a'
    run_a.mkdir()
    sentinel = run_a / 'dataset.pipeline.snapshot.json'
    sentinel.write_bytes(b'old run report')
    first_config, first_input, first = _run(tmp_path, source, _steps(), 'run-a')
    old_report = Path(first['prior_report_ref']['path'])
    old_report_bytes = old_report.read_bytes()
    old_execution = json.loads(old_report_bytes)
    old_manifest = Path(old_execution['output_manifest'])
    old_manifest_bytes = old_manifest.read_bytes()
    events = []
    second_config, second_input, second = _run(
        tmp_path, source, _steps(), 'run-b', resolved_name='different-name.csv', progress_callback=events.append,
    )
    assert first_input != second_input and first_input.read_bytes() == second_input.read_bytes()
    assert first['snapshot']['status'] == 'miss' and second['snapshot']['status'] == 'hit'
    assert first['snapshot']['id'] == second['snapshot']['id']
    assert first_config.dataset.manifest_csv == second_config.dataset.manifest_csv
    assert len(fake_audio) == 2 and all(call[2] == ['audio_resample', 'silence_trim'] for call in fake_audio)
    assert second['steps'] == second['execution_order'] == second['operation_progress'] == []
    assert not any(event.get('event') == 'operation_completed' for event in events)
    assert sentinel.read_bytes() == b'old run report'
    assert old_report.read_bytes() == old_report_bytes and old_manifest.read_bytes() == old_manifest_bytes
    assert second['prior_report_ref'] == first['prior_report_ref']
    assert Path(second['report_path']).parent == tmp_path / 'run-b'
    assert json.loads(Path(second['report_path']).read_text(encoding='utf-8')) == second
    final = _rows(second_config.dataset.manifest_csv)
    execution_rows = _rows(old_manifest)
    for old, new in zip(execution_rows, final):
        assert {k: v for k, v in old.items() if k not in {'audio_path', 'lyrics_path', 'reference_audio_path'}} == {
            k: v for k, v in new.items() if k not in {'audio_path', 'lyrics_path', 'reference_audio_path'}
        }
        for column in ('audio_path', 'lyrics_path', 'reference_audio_path'):
            assert Path(new[column]).name == Path(old[column]).name
            assert Path(new[column]).read_bytes() == Path(old[column]).read_bytes()
            assert Path(second['snapshot']['generation_dir']) in Path(new[column]).parents
    ref = second['materialized_manifest_ref']
    assert ref['digest'] == _sha(second_config.dataset.manifest_csv)
    assert ref['digest'] != old_execution['materialized_manifest_ref']['digest']
    envelope = json.loads(Path(second['snapshot']['envelope_path']).read_text(encoding='utf-8'))
    assert envelope['operation_manifest_ref'] == old_execution['materialized_manifest_ref']
    assert envelope['operation_lineage'] == old_execution['operation_lineage']
    assert len(envelope['reference_map']) == 6
    assert all(path.read_bytes() == data for path, data in originals.items())


@pytest.mark.parametrize('change', ['caption', 'audio', 'lyrics', 'reference', 'policy', 'dataset_option', 'code', 'dependency'])
def test_real_pipeline_invalidates_sources_and_recipe(tmp_path, monkeypatch, fake_audio, change):
    source = _dataset(tmp_path)
    _, _, first = _run(tmp_path, source, _steps(), 'first')
    steps = _steps()
    if change == 'caption':
        source.write_bytes(source.read_bytes().replace(b'a caption', b'new caption'))
    elif change == 'audio':
        path = tmp_path / 'a/clip.wav'
        path.write_bytes(path.read_bytes() + b'changed')
    elif change == 'lyrics':
        (tmp_path / 'a/lyric.txt').write_text('changed lyrics', encoding='utf-8')
    elif change == 'reference':
        path = tmp_path / 'reference/reference.wav'
        path.write_bytes(path.read_bytes() + b'changed')
    elif change == 'policy':
        steps[-1]['params']['prompt_preset'] = 'new policy'
    elif change == 'code':
        original = pipeline._process_audio
        def replacement(*args, **kwargs):
            return original(*args, **kwargs)
        monkeypatch.setattr(pipeline, '_process_audio', replacement)
    elif change == 'dependency':
        old = __import__('os').environ.get('OMP_NUM_THREADS')
        monkeypatch.setenv('OMP_NUM_THREADS', '2' if old != '2' else '1')
    config = _config(tmp_path, source, steps)
    if change == 'dataset_option':
        config.dataset.max_duration = 123.0
    run = tmp_path / 'second'
    _resolved(config, run, 'second.csv')
    second = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert not second['snapshot']['hit'] and second['snapshot']['reason'] == 'miss'
    assert second['snapshot']['id'] != first['snapshot']['id']
    assert len(fake_audio) == 4
    assert Path(first['snapshot']['generation_dir']).is_dir()


@pytest.mark.parametrize('damage', ['asset', 'manifest', 'report'])
def test_corruption_is_retained_and_a_fresh_generation_is_usable(tmp_path, fake_audio, damage):
    source = _dataset(tmp_path)
    config, _, first = _run(tmp_path, source, _steps(), 'first')
    generation = Path(first['snapshot']['generation_dir'])
    if damage == 'asset':
        damaged = Path(_rows(config.dataset.manifest_csv)[0]['audio_path'])
    elif damage == 'manifest':
        damaged = config.dataset.manifest_csv
    else:
        damaged = Path(first['prior_report_ref']['path'])
    damaged.write_bytes(b'corrupt')
    replacement_config, _, replacement = _run(tmp_path, source, _steps(), 'second')
    assert replacement['snapshot']['reason'] == 'corrupt' and not replacement['snapshot']['hit']
    assert replacement['snapshot']['id'] != first['snapshot']['id']
    assert generation.is_dir() and damaged.read_bytes() == b'corrupt'
    assert Path(_rows(replacement_config.dataset.manifest_csv)[0]['audio_path']).is_file()
    _, _, hit = _run(tmp_path, source, _steps(), 'third')
    assert hit['snapshot']['hit'] and hit['snapshot']['id'] == replacement['snapshot']['id']
    assert len(fake_audio) == 4


@pytest.mark.parametrize('action', ['original', 'resolved', 'audio', 'cancel', 'callback'])
def test_callback_changes_and_cancellation_do_not_publish(tmp_path, fake_audio, action):
    source = _dataset(tmp_path)
    original = source.read_bytes()
    config = _config(tmp_path, source, _steps())
    run = tmp_path / 'run'
    current = _resolved(config, run)
    cancelled = {'value': False}
    failure = RuntimeError('progress failure')
    def progress(event):
        if event.get('event') != 'plan_completed':
            return
        if action == 'original':
            source.write_bytes(source.read_bytes() + b'changed')
        elif action == 'resolved':
            current.write_bytes(current.read_bytes() + b'changed')
        elif action == 'audio':
            path = tmp_path / 'a/clip.wav'
            path.write_bytes(path.read_bytes() + b'changed')
        elif action == 'cancel':
            cancelled['value'] = True
        else:
            raise failure
    error = store.SnapshotCancelled if action == 'cancel' else RuntimeError if action == 'callback' else store.SourceChangedError
    with pytest.raises(error) as caught:
        pipeline.materialize_dataset_pipeline(
            config, run, identity_manifest=source, progress_callback=progress,
            cancel_check=lambda: cancelled['value'],
        )
    if action == 'callback':
        assert caught.value is failure
    assert config.dataset.manifest_csv == current
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))
    if action == 'original':
        assert source.read_bytes().endswith(b'changed')
    else:
        assert source.read_bytes() == original


def test_resolved_input_is_rechecked_on_hit_before_config_binding(tmp_path, fake_audio):
    source = _dataset(tmp_path)
    _, _, first = _run(tmp_path, source, _steps(), 'first')
    config = _config(tmp_path, source, _steps())
    run = tmp_path / 'second'
    current = _resolved(config, run, 'other.csv')
    def progress(event):
        if event.get('event') == 'snapshot_stage' and event.get('stage') == 'validating_hit':
            current.write_bytes(current.read_bytes() + b'changed')
    with pytest.raises(store.SourceChangedError):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, progress_callback=progress)
    assert config.dataset.manifest_csv == current and len(fake_audio) == 2
    assert (Path(first['snapshot']['generation_dir']) / 'snapshot.json').is_file()


def test_duplicate_basenames_and_historical_metadata_are_preserved(tmp_path):
    source = _dataset(tmp_path)
    rows = _rows(source)
    names = list(rows[0]) + ['original_audio_path']
    for row in rows:
        row['original_audio_path'] = str((tmp_path / row['audio_path']).resolve())
    with source.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    config, _, first = _run(tmp_path, source, steps, 'first')
    final = _rows(config.dataset.manifest_csv)
    assert [row['id'] for row in final] == ['a', 'b']
    assert [row['caption'] for row in final] == ['clip', 'clip']
    assert [Path(row['audio_path']).name for row in final] == ['clip.wav', 'clip.wav']
    assert final[0]['audio_path'] != final[1]['audio_path']
    assert [row['original_audio_path'] for row in final] == [row['original_audio_path'] for row in rows]
    _, _, hit = _run(tmp_path, source, steps, 'second')
    assert hit['snapshot']['hit'] and hit['snapshot']['id'] == first['snapshot']['id']


def test_split_regions_and_audit_reports_remain_execution_artifacts(tmp_path):
    pytest.importorskip('soundfile')
    source = _dataset(tmp_path)
    steps = [
        {'type': 'group_split', 'params': {'selected_split': 'all', 'train_ratio': 1.0, 'validation_ratio': 0.0, 'test_ratio': 0.0}},
        {'type': 'batch_segment_planner', 'params': {'window_sec': 0.5, 'hop_sec': 0.5}},
        {'type': 'duplicate_audit', 'params': {'scope': 'last_split_all', 'method': 'exact_source', 'error_policy': 'error'}},
    ]
    _, current, first = _run(tmp_path, source, steps, 'first')
    prior_path = Path(first['prior_report_ref']['path'])
    prior_bytes = prior_path.read_bytes()
    prior = json.loads(prior_bytes)
    split = prior['split_manifests'][0]
    for ref in split['partitions'].values():
        assert _sha(ref['path']) == ref['digest']
    segment = prior['batch_segment_plans'][0]
    region_path = Path(segment['region_manifest_path'])
    region_bytes = region_path.read_bytes()
    region = json.loads(region_bytes)
    assert region['input']['manifest_ref']['path'] == str(current)
    assert region['regions'] and region['regions'][0]['region_id'].startswith('region-')
    audit = prior['duplicate_audits'][0]
    audit_path = Path(audit['report_path'])
    audit_bytes = audit_path.read_bytes()
    assert _sha(audit_path) == audit['report_sha256']
    assert json.loads(audit_bytes)['input']['original_manifest_ref']['path'] == str(current)
    _, _, hit = _run(tmp_path, source, steps, 'second')
    assert hit['snapshot']['hit'] and hit['split_manifests'] == hit['batch_segment_plans'] == hit['duplicate_audits'] == []
    assert prior_path.read_bytes() == prior_bytes and region_path.read_bytes() == region_bytes and audit_path.read_bytes() == audit_bytes


def test_loudness_report_still_describes_actual_written_audio(tmp_path):
    for name in ('numpy', 'soundfile', 'scipy', 'pyloudnorm'):
        pytest.importorskip(name)
    source = _dataset(tmp_path)
    steps = [{'type': 'loudness_transform', 'params': {}}]
    config, current, first = _run(tmp_path, source, steps, 'first')
    prior = json.loads(Path(first['prior_report_ref']['path']).read_text(encoding='utf-8'))
    summary = prior['loudness_transforms'][0]
    report_path = Path(summary['report_path'])
    report_bytes = report_path.read_bytes()
    assert _sha(report_path) == summary['report_sha256']
    loudness = json.loads(report_bytes)
    assert loudness['input']['manifest_ref']['path'] == str(current)
    for row, measured in zip(_rows(config.dataset.manifest_csv), loudness['rows']):
        actual = Path(measured['output_audio_ref']['path'])
        assert _sha(actual) == measured['output_sha256']
        assert Path(row['audio_path']).name == actual.name
        assert Path(row['audio_path']).read_bytes() == actual.read_bytes()
    _, _, hit = _run(tmp_path, source, steps, 'second')
    assert hit['snapshot']['hit'] and report_path.read_bytes() == report_bytes


def test_uncacheable_tensor_format_runs_fresh_without_a_fake_hit(tmp_path, fake_audio):
    source = _dataset(tmp_path)
    for run_name in ('first', 'second'):
        config = _config(tmp_path, source, _steps())
        config.dataset.tensor_dir = tmp_path / 'tensor-cache'
        run = tmp_path / run_name
        _resolved(config, run)
        report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
        assert report['snapshot']['status'] == 'uncacheable' and not report['snapshot']['hit']
        assert 'tensor' in report['snapshot']['reason']
        assert Path(report['output_manifest']).parent == run
    assert len(fake_audio) == 4 and not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_reuse_and_rebuild_controls_create_new_generations(tmp_path, fake_audio):
    source = _dataset(tmp_path)
    _, _, first = _run(tmp_path, source, _steps(), 'first')
    results = [first]
    for name, reuse, rebuild, reason in (('disabled', False, False, 'disabled'), ('rebuild', True, True, 'rebuild')):
        config = _config(tmp_path, source, _steps())
        config.dataset.snapshot_reuse, config.dataset.snapshot_rebuild = reuse, rebuild
        run = tmp_path / name
        _resolved(config, run)
        report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
        assert report['snapshot']['reason'] == reason and not report['snapshot']['hit']
        results.append(report)
    assert len({item['snapshot']['id'] for item in results}) == 3
    assert len(fake_audio) == 6


def test_planning_rows_cannot_become_training_snapshots(tmp_path):
    source = _dataset(tmp_path)
    steps = [{'type': 'batch_segment_planner', 'params': {'window_sec': 0.5, 'hop_sec': 0.5, 'output_mode': 'planning_rows'}}]
    config = _config(tmp_path, source, steps)
    run = tmp_path / 'run'
    current = _resolved(config, run)
    with pytest.raises(ConfigError, match='planning_only'):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert config.dataset.manifest_csv == current
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


@pytest.mark.parametrize('key,value', [
    ('snapshot_cache_dir', True), ('snapshot_cache_dir', ''), ('snapshot_cache_dir', []),
    ('snapshot_reuse', 'false'), ('snapshot_reuse', 1), ('snapshot_rebuild', None),
])
def test_snapshot_configuration_is_strict(tmp_path, key, value):
    with pytest.raises(ConfigError):
        DatasetConfig.from_dict({key: value}, base_dir=tmp_path)


def test_unset_cache_keeps_legacy_executor_report(tmp_path, monkeypatch):
    source = _dataset(tmp_path)
    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'existing'}}], enabled=False)
    monkeypatch.setattr(store, 'get_or_materialize', lambda *args, **kwargs: pytest.fail('store must not be used'))
    report = pipeline.materialize_dataset_pipeline(config, tmp_path / 'run')
    assert 'snapshot' not in report
    assert json.loads(Path(report['report_path']).read_text(encoding='utf-8')) == report


def test_runtime_passes_original_identity_and_stops_for_validation_only(tmp_path, monkeypatch, fake_audio):
    from arrietty.training import runtime

    source = _dataset(tmp_path)
    steps = _steps() + [{'type': 'dataset_validator', 'params': {
        'target_backend': 'connected', 'check_files': True, 'fail_on_error': False, 'validation_only': True,
    }}]
    template = _config(tmp_path, source, steps)
    manager = runtime.TrainerManager(tmp_path / 'project')
    monkeypatch.setenv('ARRIETTY_BACKEND_WORKER', '1')
    monkeypatch.setattr(runtime, 'load_run_config', lambda path: copy.deepcopy(template))
    monkeypatch.setattr(manager, '_reserve', lambda managed, config: None)
    monkeypatch.setattr(manager, '_publish', lambda managed: None)
    monkeypatch.setattr(runtime, 'execute_backend_run', lambda *args: pytest.fail('validation-only must not train'))
    events = []
    monkeypatch.setattr(runtime, 'emit_run_event', lambda managed, **kwargs: events.append(kwargs))
    managed_runs = []
    for name in ('one', 'two'):
        output = tmp_path / name
        record = runtime.RunRecord(
            run_id=name, project_name='snapshot-test', model_variant='diffrhythm2',
            config_path=tmp_path / 'config.yaml', output_dir=output, sample_dir=output / 'samples',
            dataset_json=output / 'dataset.json', tensor_dir=output / 'tensors',
            backend='diffrhythm2', run_mode='train', total_steps=1,
        )
        record.scheduling = {'state': 'queued', 'lineage': {}}
        managed = runtime.ManagedRun(record=record, log_level='info', capture_system_stats=False, metric_emit_every=1)
        manager._execute_run_body(managed)
        assert managed.completion_ready and managed.validation_only
        managed_runs.append(managed)
    reports = [event['payload'] for event in events if event.get('message', '').startswith('Materialized dataset pipeline')]
    assert len(reports) == 2 and not reports[0]['snapshot']['hit'] and reports[1]['snapshot']['hit']
    assert reports[0]['snapshot']['id'] == reports[1]['snapshot']['id']
    assert reports[0]['validation_only'] and reports[1]['validation_only']
    assert managed_runs[0].finalization_config.dataset.manifest_csv == managed_runs[1].finalization_config.dataset.manifest_csv
    assert len(fake_audio) == 2


def test_structural_code_hash_stable_after_real_calls(tmp_path, monkeypatch):
    from arrietty.data import dataset_snapshot_pipeline as snapshots, operation_executor as executor

    watched = (snapshots._implementation_tokens, snapshots._materialize, executor._canonical)
    before = tuple(snapshots._function_hash(item) for item in watched)
    assert tuple(snapshots._function_hash(item) for item in watched) == before
    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    plan = executor.plan_from_preprocess_steps(steps)
    live = snapshots._live_tokens(plan)
    assert snapshots._implementation_tokens(plan)[0]['live'] == live
    for _ in range(32):
        assert json.loads(executor._canonical({'items': [1, True, None]})) == {'items': [1, True, None]}
    _, _, report = _run(tmp_path, source, steps, 'first')
    assert report['snapshot']['status'] == 'miss'
    assert tuple(snapshots._function_hash(item) for item in watched) == before
    assert snapshots._live_tokens(plan) == live

    def replacement(value):
        return 'different'

    key = 'arrietty.data.operation_executor:_canonical'
    with monkeypatch.context() as patch:
        patch.setattr(executor._canonical, '__code__', replacement.__code__)
        assert executor._canonical({}) == 'different'
        assert snapshots._function_hash(executor._canonical) != before[-1]
        assert snapshots._live_tokens(plan)[key] != live[key]


def test_structural_code_constants_are_typed_and_recursive(monkeypatch):
    from types import CodeType
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    def literal():
        return 1

    base = literal.__code__
    integer_hash = snapshots._function_hash(literal)
    monkeypatch.setattr(literal, '__code__', base.replace(co_consts=(None, True)))
    assert literal() is True and snapshots._function_hash(literal) != integer_hash
    monkeypatch.setattr(literal, '__code__', base.replace(co_consts=(None, -0.0)))
    negative_zero = snapshots._function_hash(literal)
    assert math.copysign(1.0, literal()) == -1.0
    monkeypatch.setattr(literal, '__code__', base.replace(co_consts=(None, 0.0)))
    assert snapshots._function_hash(literal) != negative_zero

    members = [1, -1, -2, 'left', 'right']
    monkeypatch.setattr(literal, '__code__', base.replace(co_consts=(None, frozenset(members))))
    unordered_hash = snapshots._function_hash(literal)
    monkeypatch.setattr(literal, '__code__', base.replace(co_consts=(None, frozenset(reversed(members)))))
    assert snapshots._function_hash(literal) == unordered_hash
    monkeypatch.setattr(literal, '__code__', base.replace(co_consts=(None, [1])))
    with pytest.raises(snapshots._Uncacheable, match='unsupported code constant'):
        snapshots._function_hash(literal)

    def outer(value):
        def inner(item):
            return item + 1
        return inner(value)

    old = outer.__code__
    child = next(item for item in old.co_consts if isinstance(item, CodeType))
    assert any(type(item) is int and item == 1 for item in child.co_consts)
    before = snapshots._function_hash(outer)
    assert outer(4) == 5
    changed_child = child.replace(co_consts=tuple(
        2 if type(item) is int and item == 1 else item for item in child.co_consts
    ))
    monkeypatch.setattr(outer, '__code__', old.replace(co_consts=tuple(
        changed_child if item is child else item for item in old.co_consts
    )))
    assert outer(4) == 6 and snapshots._function_hash(outer) != before


def test_live_code_replacement_changes_snapshot_and_output(tmp_path, monkeypatch):
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    source = _dataset(tmp_path)
    source_sha = _sha(source)
    steps = [{'type': 'captioner', 'params': {'provider': 'metadata'}}]
    first_config, _, first = _run(tmp_path, source, steps, 'first')
    target = pipeline._caption_from_metadata
    before = snapshots._function_hash(target)

    def replacement(row):
        return 'revised'

    monkeypatch.setattr(target, '__code__', replacement.__code__)
    assert snapshots._function_hash(target) != before
    second_config, _, second = _run(tmp_path, source, steps, 'second')
    _, _, hit = _run(tmp_path, source, steps, 'third')
    assert _rows(first_config.dataset.manifest_csv)[0]['caption'] == ''
    assert _rows(second_config.dataset.manifest_csv)[0]['caption'] == 'revised'
    assert not second['snapshot']['hit'] and second['snapshot']['id'] != first['snapshot']['id']
    assert hit['snapshot']['hit'] and hit['snapshot']['id'] == second['snapshot']['id']
    assert _sha(source) == source_sha


def test_live_code_change_during_execution_cannot_publish(tmp_path, monkeypatch):
    source = _dataset(tmp_path)
    source_sha = _sha(source)
    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'filename'}}])
    run = tmp_path / 'run'
    current = _resolved(config, run)

    def replacement(*args, **kwargs):
        raise AssertionError('replacement must not execute')

    def progress(event):
        if event.get('event') == 'plan_completed':
            monkeypatch.setattr(pipeline, '_process_audio', replacement)

    with pytest.raises(store.SourceChangedError, match='recipe changed'):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, progress_callback=progress)
    assert config.dataset.manifest_csv == current and _sha(source) == source_sha
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


@pytest.mark.parametrize('backend', ['acestep', 'yue2'])
def test_real_resampling_reuses_frozen_paths_with_separate_model_cache(tmp_path, monkeypatch, backend):
    import soundfile as sf

    source = _dataset(tmp_path)
    inputs = [source, tmp_path / 'a/clip.wav', tmp_path / 'b/clip.wav',
              tmp_path / 'a/lyric.txt', tmp_path / 'b/lyric.txt', tmp_path / 'reference/reference.wav']
    original_hashes = {path: _sha(path) for path in inputs}
    model_cache = tmp_path / 'model-cache'
    model_cache.mkdir()
    sentinel = model_cache / 'keep.txt'
    sentinel.write_bytes(b'model cache remains separate')
    steps = [{'type': 'audio_resample', 'params': {'sample_rate': 16000, 'channels': 'stereo'}}]
    actual = pipeline._process_audio
    assert actual.__module__ == pipeline.__name__
    calls = []

    def spy(source_path, destination, audio_steps):
        calls.append((Path(source_path), Path(destination)))
        return actual(source_path, destination, audio_steps)

    monkeypatch.setattr(pipeline, '_process_audio', spy)
    enabled = backend == 'acestep'

    def run_once(run_name, resolved_name):
        config = _config(tmp_path, source, steps)
        config.trainer.backend = backend
        config.trainer.model_variant = 'YuE2-3B' if backend == 'yue2' else 'xl_base'
        config.trainer.precompute_vae_latents = enabled
        config.trainer.precompute_conditioning_embeddings = enabled
        config.trainer.precompute_cache_dir = model_cache
        run = tmp_path / run_name
        current = _resolved(config, run, resolved_name)
        report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
        return config, current, report

    first_config, first_input, first = run_once('first', 'resolved-one.csv')
    first_rows = _rows(first_config.dataset.manifest_csv)
    first_calls = len(calls)
    assert first_calls == 2
    second_config, second_input, second = run_once('second', 'resolved-two.csv')
    second_rows = _rows(second_config.dataset.manifest_csv)
    assert len(calls) == first_calls
    assert first_input != second_input and first_input.read_bytes() == second_input.read_bytes()
    assert first['snapshot']['status'] == 'miss' and second['snapshot']['status'] == 'hit'
    assert first['snapshot']['id'] == second['snapshot']['id']
    assert first_config.dataset.manifest_csv == second_config.dataset.manifest_csv
    import torchaudio
    version = str(torchaudio.__version__).split('.')
    if int(version[0]) == 2 and int(version[1]) >= 9:
        import importlib
        import importlib.metadata
        import torchcodec
        from torch._ops import OpOverloadPacket
        from torchcodec import _core

        marker = json.loads((Path(first['snapshot']['generation_dir']) / 'snapshot.json').read_text(encoding='utf-8'))
        dependencies = marker['recipe']['dependencies']
        bindings = dependencies['torchaudio']['torchcodec_bindings']
        codec = dependencies['torchcodec']
        assert dependencies['torchaudio']['backends'] == ['torchcodec']
        assert 'torchaudio:load' in bindings and 'torchaudio:save' in bindings
        assert codec['distribution_version'] == importlib.metadata.version('torchcodec')
        assert codec['runtime_version'] == torchcodec.__version__
        assert Path(codec['origin']).resolve() == Path(torchcodec.__file__).resolve()
        assert codec['sources']['torchcodec']['sha256'] == _sha(torchcodec.__file__)
        assert codec['sources']['torchaudio']['sha256'] == _sha(torchaudio.__file__)
        assert codec['ffmpeg_versions'] == json.loads(json.dumps(_core.get_ffmpeg_library_versions()))
        owner = importlib.import_module(_core.get_ffmpeg_library_versions.__module__)
        native = vars(owner)['_get_json_ffmpeg_library_versions']
        assert bindings['torchcodec:ffmpeg_version_operator'] == {
            'operator': 'torchcodec_ns::_get_json_ffmpeg_library_versions',
            'overload': 'default',
            'binding': 'packet' if isinstance(native, OpOverloadPacket) else 'overload',
        }
        if str(torchcodec.__version__).split('+', 1)[0].startswith('0.12.'):
            for alias, native_name in (
                ('_get_container_json_metadata', 'get_container_json_metadata'),
                ('_get_stream_json_metadata', 'get_stream_json_metadata'),
            ):
                assert bindings['import:torchcodec._core._metadata:' + alias] == {
                    'operator': 'torchcodec_ns::' + native_name,
                    'overload': 'default', 'binding': 'overload',
                }
            assert 'local:torchcodec._core._decoder_utils:create_decoder' in bindings
            for label, native_name in (
                ('import:torchcodec._core._decoder_utils:create_from_file', 'create_from_file'),
                ('import:torchcodec._core._decoder_utils:create_from_tensor', 'create_from_tensor'),
                ('import:torchcodec._core._decoder_utils:add_audio_stream', 'add_audio_stream'),
                ('local:torchcodec._core.ops:create_from_tensor', 'create_from_tensor'),
                ('local:torchcodec._core.ops:_create_from_file_like', '_create_from_file_like'),
            ):
                assert bindings[label] == {
                    'operator': 'torchcodec_ns::' + native_name,
                    'overload': 'default', 'binding': 'overload',
                }
    columns = ('audio_path', 'lyrics_path', 'reference_audio_path')
    assert [[row[column] for column in columns] for row in first_rows] == [
        [row[column] for column in columns] for row in second_rows
    ]
    for (_, destination), row in zip(calls, first_rows):
        frozen = Path(row['audio_path'])
        assert Path(first['snapshot']['generation_dir']) in frozen.parents
        assert _sha(destination) == _sha(frozen)
        for path in (destination, frozen):
            info = sf.info(str(path))
            assert (info.samplerate, info.channels, info.frames) == (16000, 2, 16000)
    for config in (first_config, second_config):
        assert config.trainer.precompute_vae_latents is enabled
        assert config.trainer.precompute_conditioning_embeddings is enabled
        assert config.trainer.precompute_cache_dir == model_cache
    assert list(model_cache.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b'model cache remains separate'
    assert all(_sha(path) == digest for path, digest in original_hashes.items())


def test_filter_caption_need_no_backend_training_config(tmp_path):
    source = _dataset(tmp_path)
    steps = [
        {'type': 'dataset_filter', 'params': {'include_pattern': 'a', 'match_column': 'id', 'match_mode': 'exact'}},
        {'type': 'captioner', 'params': {'provider': 'filename'}},
    ]
    results = []
    for name, enabled in (('first', True), ('second', False)):
        config = _config(tmp_path, source, steps)
        run = tmp_path / name
        _resolved(config, run)
        config.diffrhythm2 = None
        config.trainer.precompute_vae_latents = enabled
        config.trainer.precompute_conditioning_embeddings = enabled
        report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
        assert config.trainer.precompute_vae_latents is enabled
        assert config.trainer.precompute_conditioning_embeddings is enabled
        results.append((config, report))
    first_config, first = results[0]
    second_config, second = results[1]
    assert first['snapshot']['status'] == 'miss' and second['snapshot']['status'] == 'hit'
    assert first_config.dataset.manifest_csv == second_config.dataset.manifest_csv
    assert [(row['id'], row['caption']) for row in _rows(second_config.dataset.manifest_csv)] == [('a', 'clip')]
    marker = json.loads((Path(first['snapshot']['generation_dir']) / 'snapshot.json').read_text(encoding='utf-8'))
    assert marker['recipe']['semantic_policy']['backend_options'] == {}


def test_yue2_guard_columns_bind_recipe_and_are_rechecked(tmp_path):
    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    reports = []
    for name, column in (('first', 'semantic_tokens_path'), ('second', 'custom_token_blob'),
                         ('third', 'custom_token_blob')):
        config = _config(tmp_path, source, steps)
        config.trainer.backend = 'yue2'
        config.trainer.model_variant = 'YuE2-3B'
        config.yue2.semantic_tokens_column = column
        run = tmp_path / name
        _resolved(config, run)
        reports.append(pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source))
    assert not reports[0]['snapshot']['hit'] and not reports[1]['snapshot']['hit']
    assert reports[0]['snapshot']['id'] != reports[1]['snapshot']['id']
    assert reports[2]['snapshot']['hit'] and reports[2]['snapshot']['id'] == reports[1]['snapshot']['id']
    marker = json.loads((Path(reports[1]['snapshot']['generation_dir']) / 'snapshot.json').read_text(encoding='utf-8'))
    assert marker['recipe']['semantic_policy']['backend_options']['yue2'] == {
        'semantic_tokens_column': 'custom_token_blob', 'latents_column': 'latents_path',
    }

    existing = set((tmp_path / 'snapshots').rglob('snapshot.json'))
    config = _config(tmp_path, source, steps)
    config.trainer.backend = 'yue2'
    config.trainer.model_variant = 'YuE2-3B'
    config.dataset.snapshot_rebuild = True
    run = tmp_path / 'mutation'
    current = _resolved(config, run)

    def progress(event):
        if event.get('event') == 'plan_completed':
            config.yue2.latents_column = 'other_features'

    with pytest.raises(store.SourceChangedError, match='recipe changed'):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, progress_callback=progress)
    assert config.dataset.manifest_csv == current
    assert set((tmp_path / 'snapshots').rglob('snapshot.json')) == existing


@pytest.mark.parametrize(('setting', 'column'), [
    ('semantic_tokens_column', 'semantic_tokens_path'), ('latents_column', 'latents_path'),
    ('semantic_tokens_column', 'semantic_blob'), ('latents_column', 'latent_blob'),
])
def test_yue2_feature_references_fall_back_and_audio_guard_rejects(tmp_path, setting, column):
    source = _dataset(tmp_path)
    feature = tmp_path / 'feature.bin'
    feature.write_bytes(b'external feature')
    feature_sha = _sha(feature)
    rows = _rows(source)
    names = list(rows[0]) + [column]
    for index, row in enumerate(rows):
        row[column] = str(feature) if index == 0 else ''
    with source.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)

    audio_steps = [{'type': 'audio_resample', 'params': {'sample_rate': 16000, 'channels': 'stereo'}}]
    config = _config(tmp_path, source, audio_steps)
    config.trainer.backend = 'yue2'
    config.trainer.model_variant = 'YuE2-3B'
    setattr(config.yue2, setting, column)
    run = tmp_path / 'audio'
    current = _resolved(config, run)
    with pytest.raises(ConfigError, match='YuE2 audio transforms cannot be combined'):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert config.dataset.manifest_csv == current

    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'filename'}}])
    config.trainer.backend = 'yue2'
    config.trainer.model_variant = 'YuE2-3B'
    setattr(config.yue2, setting, column)
    run = tmp_path / 'caption'
    _resolved(config, run)
    report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert report['snapshot']['status'] == 'uncacheable'
    assert 'YuE2 feature reference' in report['snapshot']['reason']
    assert _rows(config.dataset.manifest_csv)[0][column] == str(feature.resolve())
    assert _sha(feature) == feature_sha
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_yue2_captioner_cannot_create_feature_reference_in_snapshot(tmp_path):
    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename', 'target_column': 'feature_blob'}}]
    config = _config(tmp_path, source, steps)
    config.trainer.backend = 'yue2'
    config.trainer.model_variant = 'YuE2-3B'
    config.yue2.semantic_tokens_column = 'feature_blob'
    run = tmp_path / 'run'
    _resolved(config, run)
    report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert report['snapshot']['status'] == 'uncacheable'
    assert 'captioner writes a path column' in report['snapshot']['reason']
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_validator_scope_and_external_paths_remain_uncacheable(tmp_path):
    from arrietty.data import dataset_snapshot_pipeline as snapshots, operation_executor as executor

    source = _dataset(tmp_path)
    connected = [{'type': 'dataset_validator', 'params': {'target_backend': 'connected', 'fail_on_error': False}}]
    plan = executor.plan_from_preprocess_steps(connected)
    config = _config(tmp_path, source, connected)
    config.trainer.backend = 'yue2'
    with pytest.raises(snapshots._Uncacheable, match='validator.*read set'):
        snapshots._semantics(config, plan)
    config.trainer.backend = 'diffrhythm2'
    all_plan = executor.plan_from_preprocess_steps([
        {'type': 'dataset_validator', 'params': {'target_backend': 'all', 'fail_on_error': False}},
    ])
    with pytest.raises(snapshots._Uncacheable, match='validator read set'):
        snapshots._semantics(config, all_plan)
    config.dataset.audio_dir = tmp_path / 'external-audio'
    with pytest.raises(snapshots._Uncacheable, match='external audio directory'):
        snapshots._semantics(config, plan)
    config.dataset.audio_dir = None
    config.diffrhythm2 = {'external_index': tmp_path / 'index.csv'}
    with pytest.raises(snapshots._Uncacheable, match='external path options'):
        snapshots._semantics(config, plan)


def test_unknown_reference_column_runs_fresh(tmp_path):
    source = _dataset(tmp_path)
    feature = tmp_path / 'unbound.bin'
    feature.write_bytes(b'external')
    rows = _rows(source)
    names = list(rows[0]) + ['embedding_file']
    for index, row in enumerate(rows):
        row['embedding_file'] = str(feature) if index == 0 else ''
    with source.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'filename'}}])
    run = tmp_path / 'run'
    _resolved(config, run)
    report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert report['snapshot']['status'] == 'uncacheable'
    assert 'unhandled reference column' in report['snapshot']['reason']
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


@pytest.mark.parametrize('field', ['dataset_json', 'yue_jsonl'])
def test_external_manifest_formats_remain_uncacheable(tmp_path, field):
    source = _dataset(tmp_path)
    config = _config(tmp_path, source, [{'type': 'captioner', 'params': {'provider': 'filename'}}])
    run = tmp_path / 'run'
    _resolved(config, run)
    setattr(config.dataset, field, tmp_path / 'external-format')
    report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
    assert report['snapshot']['status'] == 'uncacheable'
    assert 'external or tensor dataset format' in report['snapshot']['reason']
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_model_cache_overlap_and_live_controls_are_checked(tmp_path):
    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    root = tmp_path / 'snapshots'
    for index, model_cache in enumerate((root, root / 'model-cache', tmp_path)):
        config = _config(tmp_path, source, steps)
        run = tmp_path / ('overlap-' + str(index))
        _resolved(config, run)
        config.trainer.precompute_vae_latents = True
        config.trainer.precompute_conditioning_embeddings = True
        config.trainer.precompute_cache_dir = model_cache
        report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
        assert report['snapshot']['status'] == 'uncacheable'
        assert 'overlaps' in report['snapshot']['reason']
        assert config.trainer.precompute_vae_latents is True
        assert config.trainer.precompute_conditioning_embeddings is True
    assert not list(root.rglob('snapshot.json'))

    for changed in ('cache', 'vae', 'conditioning'):
        config = _config(tmp_path, source, steps)
        config.dataset.snapshot_rebuild = True
        run = tmp_path / ('change-' + changed)
        current = _resolved(config, run)
        config.trainer.precompute_vae_latents = True
        config.trainer.precompute_conditioning_embeddings = True
        config.trainer.precompute_cache_dir = tmp_path / 'disjoint-model-cache'

        def progress(event, config=config, changed=changed):
            if event.get('event') == 'snapshot_stage' and event.get('stage') == 'materializing':
                if changed == 'cache':
                    config.trainer.precompute_cache_dir = root
                elif changed == 'vae':
                    config.trainer.precompute_vae_latents = False
                else:
                    config.trainer.precompute_conditioning_embeddings = False

        with pytest.raises(store.SourceChangedError, match='model precompute'):
            pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, progress_callback=progress)
        assert config.dataset.manifest_csv == current
        assert not list(root.rglob('snapshot.json'))


@pytest.mark.parametrize('kind', ['audio_resample', 'silence_trim', 'loudness_transform'])
@pytest.mark.parametrize(('params', 'danger'), [
    ({'include_pattern': 'recipes;keep', 'match_mode': 'contains', 'match_column': 'Audio_Path'}, True),
    ({'exclude_pattern': '*recipes*', 'match_mode': 'glob'}, True),
    ({'include_pattern': '/ordinary/audio.wav', 'match_mode': 'exact', 'match_column': 'audio_path'}, True),
    ({'include_pattern': ' ;\n;; ', 'exclude_pattern': ' ; ', 'match_column': 'audio_path'}, False),
    ({'include_pattern': 'a', 'match_mode': 'exact', 'match_column': 'id'}, False),
    ({'include_pattern': 'lyric.txt', 'match_mode': 'contains', 'match_column': 'lyrics_path'}, False),
])
def test_post_audio_filter_admission_tracks_read_set(tmp_path, kind, params, danger):
    from arrietty.data import dataset_snapshot_pipeline as snapshots, operation_executor as executor

    if kind == 'loudness_transform':
        for name in ('numpy', 'soundfile', 'scipy', 'pyloudnorm'):
            pytest.importorskip(name)
    source = _dataset(tmp_path)
    steps = [{'type': kind, 'params': {}}, {'type': 'dataset_filter', 'params': params}]
    config = _config(tmp_path, source, steps)
    plan = executor.plan_from_preprocess_steps(steps)
    if danger:
        with pytest.raises(snapshots._Uncacheable, match='post-transform.*audio_path'):
            snapshots._semantics(config, plan)
    else:
        assert snapshots._semantics(config, plan)['backend'] == 'diffrhythm2'


def test_pre_audio_path_and_post_audio_metadata_filters_still_cache(tmp_path, fake_audio):
    source = _dataset(tmp_path)
    steps = [
        {'type': 'dataset_filter', 'params': {
            'include_pattern': str(Path('a') / 'clip.wav'), 'match_mode': 'contains', 'match_column': 'audio_path',
        }},
        {'type': 'audio_resample', 'params': {'sample_rate': 16000, 'channels': 'mono'}},
        {'type': 'captioner', 'params': {'provider': 'filename'}},
        {'type': 'dataset_filter', 'params': {'include_pattern': 'a', 'match_mode': 'exact', 'match_column': 'id'}},
        {'type': 'dataset_filter', 'params': {'include_pattern': ' ;\n;; ', 'match_column': 'audio_path', 'min_examples': 1}},
    ]
    ordinary = _config(tmp_path, source, steps, enabled=False)
    normal_run = tmp_path / 'normal'
    _resolved(ordinary, normal_run)
    normal_report = pipeline.materialize_dataset_pipeline(ordinary, normal_run, identity_manifest=source)
    first_config, _, first = _run(tmp_path, source, steps, 'first')
    hit_config, _, hit = _run(tmp_path, source, steps, 'second')
    assert 'snapshot' not in normal_report
    assert first['snapshot']['status'] == 'miss' and hit['snapshot']['status'] == 'hit'
    assert first['snapshot']['id'] == hit['snapshot']['id']
    assert len(fake_audio) == 2
    projections = [
        [(row['id'], row['caption'], row['duration_sec'], row['group_id']) for row in _rows(config.dataset.manifest_csv)]
        for config in (ordinary, first_config, hit_config)
    ]
    assert projections[0] == projections[1] == projections[2]
    assert [row[0] for row in projections[0]] == ['a']


def test_real_resample_post_transform_path_filter_uses_fresh_semantics(tmp_path, monkeypatch):
    sf = pytest.importorskip('soundfile')
    pytest.importorskip('torch')
    pytest.importorskip('torchaudio')
    source = _dataset(tmp_path)
    rows = _rows(source)
    normal_run = tmp_path / 'normal'
    prefix = str(normal_run.resolve()).lower()
    cache_pattern, selected_pattern = 'recipes', 'keep'
    if cache_pattern in prefix or selected_pattern in prefix:
        cache_pattern = str((tmp_path / 'snapshots' / 'recipes').resolve()).lower()
        selected_pattern = 'selected-' + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]
        while selected_pattern in prefix:
            selected_pattern += 'x'
    selected_name = 'keep.wav' if selected_pattern == 'keep' else selected_pattern + '-keep.wav'
    for row, name, frequency in zip(rows, (selected_name, 'drop.wav'), (220, 330)):
        _wav(tmp_path / 'input-audio' / name, frequency)
        row['audio_path'] = str(Path('input-audio') / name)
    with source.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert pipeline._matches(
        {'audio_path': '/snapshots/recipes/key/000001-drop.wav'}, ['recipes', 'keep'],
        match_mode='contains', match_column='audio_path',
    )
    assert not pipeline._matches(
        {'audio_path': '/ordinary/preprocessed_audio/000001-drop.wav'}, ['recipes', 'keep'],
        match_mode='contains', match_column='audio_path',
    )
    steps = [
        {'type': 'audio_resample', 'params': {'sample_rate': 16000, 'channels': 'mono'}},
        {'type': 'dataset_filter', 'params': {
            'include_pattern': cache_pattern + ';' + selected_pattern,
            'match_mode': 'contains', 'match_column': 'audio_path',
        }},
    ]
    actual = pipeline._process_audio
    calls = []
    def process(source_path, destination, audio_steps):
        calls.append((Path(source_path), Path(destination)))
        return actual(source_path, destination, audio_steps)
    def no_store(*args, **kwargs):
        pytest.fail('path-sensitive plan must not consult the snapshot store')
    monkeypatch.setattr(pipeline, '_process_audio', process)
    monkeypatch.setattr(store, 'get_or_materialize', no_store)
    results = []
    for name, enabled in (('normal', False), ('enabled-one', True), ('enabled-two', True)):
        config = _config(tmp_path, source, steps, enabled=enabled)
        run = tmp_path / name
        _resolved(config, run)
        report = pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source)
        results.append((config, report, _rows(config.dataset.manifest_csv), run))
    assert len(calls) == 6
    assert 'snapshot' not in results[0][1]
    for config, report, output_rows, run in results:
        assert [row['id'] for row in output_rows] == ['a']
        assert config.dataset.manifest_csv == Path(report['output_manifest'])
        assert Path(report['output_manifest']).parent == run
        info = sf.info(output_rows[0]['audio_path'])
        assert (info.samplerate, info.channels, info.frames) == (16000, 1, 16000)
    baseline = [{key: value for key, value in row.items() if key != 'audio_path'} for row in results[0][2]]
    for _, report, output_rows, _ in results[1:]:
        assert [{key: value for key, value in row.items() if key != 'audio_path'} for row in output_rows] == baseline
        assert report['snapshot']['status'] == 'uncacheable' and not report['snapshot']['hit']
        assert report['snapshot']['id'] is None and 'post-transform' in report['snapshot']['reason']
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_cancel_during_freeze_copy_leaves_unpublished_generation(tmp_path, monkeypatch):
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    prior_config, _, prior = _run(tmp_path, source, steps, 'prior')
    marker = Path(prior['snapshot']['generation_dir']) / 'snapshot.json'
    prior_asset = Path(_rows(prior_config.dataset.manifest_csv)[0]['audio_path'])
    watched = [source, tmp_path / 'a/clip.wav', marker, prior_config.dataset.manifest_csv,
               Path(prior['report_path']), Path(prior['prior_report_ref']['path']), prior_asset]
    saved = {path: path.read_bytes() for path in watched}
    config = _config(tmp_path, source, steps)
    config.dataset.snapshot_rebuild = True
    run = tmp_path / 'cancelled'
    current = _resolved(config, run)
    current_bytes = current.read_bytes()
    sentinel = run / 'dataset.pipeline.snapshot.json'
    sentinel.write_bytes(b'prior snapshot report')
    prior_output = run / 'dataset.materialized.csv'
    prior_output.write_bytes(b'prior output')
    monkeypatch.setattr(snapshots, '_CHUNK', 4096)
    real_open = Path.open
    stop = {'value': False}
    writes = []

    class StopWriter:
        def __init__(self, stream, path):
            self.stream, self.path = stream, path
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def write(self, data):
            size = self.stream.write(data)
            writes.append((self.path, size))
            stop['value'] = True
            return size

    def open_with_stop(path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        mode = args[0] if args else kwargs.get('mode', 'r')
        if mode == 'xb' and 'assets' in path.parts and path.name == 'clip.wav':
            return StopWriter(stream, path)
        return stream

    monkeypatch.setattr(Path, 'open', open_with_stop)
    with pytest.raises(store.SnapshotCancelled):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, cancel_check=lambda: stop['value'])
    assert config.dataset.manifest_csv == current and current.read_bytes() == current_bytes
    assert len(writes) == 1
    partial, size = writes[0]
    assert size == 4096 and size < (tmp_path / 'a/clip.wav').stat().st_size
    assert partial.read_bytes() == (tmp_path / 'a/clip.wav').read_bytes()[:size]
    assert not (partial.parents[4] / 'snapshot.json').exists()
    assert set((tmp_path / 'snapshots').rglob('snapshot.json')) == {marker}
    assert sentinel.read_bytes() == b'prior snapshot report' and prior_output.read_bytes() == b'prior output'
    assert {path.name for path in run.glob('dataset.pipeline.snapshot*.json')} == {sentinel.name}
    assert all(path.read_bytes() == data for path, data in saved.items())


@pytest.mark.parametrize('hit', [False, True])
def test_cancel_after_final_inventory_before_binding(tmp_path, monkeypatch, hit):
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    original_inventory = snapshots._inventory
    control = {'armed': False, 'stop': False}
    seen = []
    def observed_inventory(result, *, check=None):
        original_inventory(result, check=check)
        if control['armed']:
            marker = result.generation_dir / 'snapshot.json'
            seen.append((result, marker.read_bytes()))
            if len(seen) == 2:
                control['stop'] = True
    observed_inventory.__module__ = snapshots.__name__
    monkeypatch.setattr(snapshots, '_inventory', observed_inventory)
    prior_config, _, prior = _run(tmp_path, source, steps, 'prior')
    prior_marker = Path(prior['snapshot']['generation_dir']) / 'snapshot.json'
    prior_asset = Path(_rows(prior_config.dataset.manifest_csv)[0]['audio_path'])
    watched = [source, prior_marker, prior_config.dataset.manifest_csv, prior_asset,
               Path(prior['report_path']), Path(prior['prior_report_ref']['path'])]
    saved = {path: path.read_bytes() for path in watched}
    config = _config(tmp_path, source, steps)
    config.dataset.snapshot_rebuild = not hit
    run = tmp_path / 'cancelled'
    current = _resolved(config, run)
    current_bytes = current.read_bytes()
    sentinel = run / 'dataset.pipeline.snapshot.json'
    sentinel.write_bytes(b'prior snapshot report')
    prior_output = run / 'dataset.materialized.csv'
    prior_output.write_bytes(b'prior output')
    control['armed'] = True
    with pytest.raises(store.SnapshotCancelled):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, cancel_check=lambda: control['stop'])
    assert len(seen) == 2 and all(result.hit is hit for result, _ in seen)
    result, marker_bytes = seen[-1]
    result_marker = result.generation_dir / 'snapshot.json'
    assert result_marker.read_bytes() == marker_bytes
    assert (result.snapshot_id == prior['snapshot']['id']) is hit
    markers = set((tmp_path / 'snapshots').rglob('snapshot.json'))
    assert markers == {prior_marker, result_marker} and len(markers) == (1 if hit else 2)
    assert config.dataset.manifest_csv == current and current.read_bytes() == current_bytes
    assert sentinel.read_bytes() == b'prior snapshot report' and prior_output.read_bytes() == b'prior output'
    assert {path.name for path in run.glob('dataset.pipeline.snapshot*.json')} == {sentinel.name}
    assert all(path.read_bytes() == data for path, data in saved.items())


@pytest.mark.parametrize('signal', ['cancel', 'invalid', 'error'])
def test_cancel_during_final_inventory_payload_hash(tmp_path, monkeypatch, signal):
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    source = _dataset(tmp_path)
    steps = [{'type': 'captioner', 'params': {'provider': 'filename'}}]
    monkeypatch.setattr(snapshots, '_CHUNK', 4096)
    state = {'armed': False, 'inside': False, 'stop': False, 'results': [], 'reads': []}
    original_inventory = snapshots._inventory
    def tracked_inventory(result, *, check=None):
        final = False
        if state['armed']:
            state['results'].append(result)
            final = len(state['results']) == 2
        if final:
            state['inside'] = True
        try:
            return original_inventory(result, check=check)
        finally:
            if final:
                state['inside'] = False
    tracked_inventory.__module__ = snapshots.__name__
    monkeypatch.setattr(snapshots, '_inventory', tracked_inventory)
    prior_config, _, prior = _run(tmp_path, source, steps, 'prior')
    marker = Path(prior['snapshot']['generation_dir']) / 'snapshot.json'
    asset = Path(_rows(prior_config.dataset.manifest_csv)[0]['audio_path'])
    info = asset.stat()
    target = (info.st_dev, info.st_ino)
    watched = [source, marker, prior_config.dataset.manifest_csv, asset,
               Path(prior['report_path']), Path(prior['prior_report_ref']['path'])]
    saved = {path: path.read_bytes() for path in watched}
    config = _config(tmp_path, source, steps)
    run = tmp_path / 'cancelled'
    current = _resolved(config, run)
    current_bytes = current.read_bytes()
    sentinel = run / 'dataset.pipeline.snapshot.json'
    sentinel.write_bytes(b'prior snapshot report')
    real_fdopen = os.fdopen

    class StopReader:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def fileno(self):
            return self.stream.fileno()
        def read(self, size=-1):
            block = self.stream.read(size)
            if block:
                state['reads'].append(len(block))
                state['stop'] = True
            return block

    def fdopen_with_stop(fd, mode='r', *args, **kwargs):
        stream = real_fdopen(fd, mode, *args, **kwargs)
        if state['inside'] and mode == 'rb':
            opened = os.fstat(stream.fileno())
            if (opened.st_dev, opened.st_ino) == target:
                return StopReader(stream)
        return stream

    monkeypatch.setattr(os, 'fdopen', fdopen_with_stop)
    failure = ValueError('cancel probe failure')
    def check():
        if not state['stop']:
            return False
        if signal == 'cancel':
            return True
        if signal == 'invalid':
            return 1
        raise failure
    state['armed'] = True
    error = {'cancel': store.SnapshotCancelled, 'invalid': TypeError, 'error': ValueError}[signal]
    with pytest.raises(error) as caught:
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, cancel_check=check)
    if signal == 'error':
        assert caught.value is failure
    assert len(state['results']) == 2 and all(result.hit for result in state['results'])
    assert state['reads'] == [4096] and state['reads'][0] < asset.stat().st_size
    assert config.dataset.manifest_csv == current and current.read_bytes() == current_bytes
    assert sentinel.read_bytes() == b'prior snapshot report'
    assert {path.name for path in run.glob('dataset.pipeline.snapshot*.json')} == {sentinel.name}
    assert set((tmp_path / 'snapshots').rglob('snapshot.json')) == {marker}
    assert all(path.read_bytes() == data for path, data in saved.items())


def test_uncacheable_bookend_polls_before_binding(tmp_path, monkeypatch, fake_audio):
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    source = _dataset(tmp_path)
    steps = [
        {'type': 'audio_resample', 'params': {'sample_rate': 16000, 'channels': 'mono'}},
        {'type': 'dataset_filter', 'params': {
            'include_pattern': 'clip', 'match_mode': 'contains', 'match_column': 'audio_path',
        }},
    ]
    config = _config(tmp_path, source, steps)
    run = tmp_path / 'cancelled'
    current = _resolved(config, run)
    source_bytes, current_bytes = source.read_bytes(), current.read_bytes()
    sentinel = run / 'dataset.pipeline.snapshot.json'
    sentinel.write_bytes(b'prior snapshot report')
    prior_output = run / 'dataset.materialized.csv'
    prior_output.write_bytes(b'prior output')
    prior_report = run / 'dataset.pipeline.json'
    prior_report.write_bytes(b'prior executor report')
    original_book = snapshots._check_book
    state = {'calls': 0, 'stop': False}
    def bookend(book, *, full=True, check=None):
        original_book(book, full=full, check=check)
        state['calls'] += 1
        if state['calls'] == 2:
            state['stop'] = True
    monkeypatch.setattr(snapshots, '_check_book', bookend)
    with pytest.raises(store.SnapshotCancelled):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, cancel_check=lambda: state['stop'])
    assert state['calls'] == 2 and len(fake_audio) == 2
    assert config.dataset.manifest_csv == current and current.read_bytes() == current_bytes
    assert source.read_bytes() == source_bytes
    assert sentinel.read_bytes() == b'prior snapshot report'
    assert prior_output.read_bytes() == b'prior output' and prior_report.read_bytes() == b'prior executor report'
    assert {path.name for path in run.glob('dataset.pipeline.snapshot*.json')} == {sentinel.name}
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def _modern_torchcodec():
    audio = pytest.importorskip('torchaudio')
    try:
        major, minor = (int(part) for part in str(audio.__version__).split('.')[:2])
    except (AttributeError, TypeError, ValueError):
        pytest.skip('recognized modern TorchAudio is required')
    if major != 2 or minor < 9:
        pytest.skip('modern TorchAudio is required')
    return audio, pytest.importorskip('torchcodec')


def _codec_012():
    audio, codec = _modern_torchcodec()
    if not str(codec.__version__).split('+', 1)[0].startswith('0.12.'):
        pytest.skip('this test exercises the recorded TorchCodec 0.12 bindings')
    return audio, codec


def test_recorded_native_exports_and_import_aliases(monkeypatch):
    import importlib
    import importlib.metadata
    import torch
    from torch._ops import OpOverload
    from types import ModuleType
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    _, codec = _codec_012()
    distribution = importlib.metadata.distribution('torchcodec')
    records = {}
    same = '''
        create_from_file encode_audio_to_file encode_audio_to_tensor
        _encode_audio_to_file_like encode_video_to_file encode_video_to_tensor
        _encode_video_to_file_like create_from_tensor _create_from_file_like
        _add_video_stream add_audio_stream seek_to_pts get_next_frame get_frame_at_pts
        get_frame_at_index get_frames_in_range get_frames_by_pts_in_range
        get_frames_by_pts_in_range_audio get_json_metadata _test_frame_pts_equality
        _get_key_frame_indices scan_all_streams_to_update_metadata
        _get_json_ffmpeg_library_versions _get_backend_details
        create_streaming_encoder_to_file streaming_encoder_close
        streaming_encoder_add_video_stream streaming_encoder_add_frames
        set_nvdec_cache_capacity get_nvdec_cache_capacity _get_nvdec_cache_size
        create_wav_decoder_from_file get_wav_samples_in_range get_wav_metadata_from_decoder
    '''.split()
    ops_exports = {name: name for name in same}
    ops_exports.update({
        '_add_video_stream_raw': 'add_video_stream',
        '_get_frames_at_indices_tensor_input': 'get_frames_at_indices',
        '_get_frames_by_pts_tensor_input': 'get_frames_by_pts',
        '_get_container_json_metadata': 'get_container_json_metadata',
        '_get_stream_json_metadata': 'get_stream_json_metadata',
        '_create_streaming_encoder_to_file_like': 'create_streaming_encoder_to_file_like',
    })
    exports = {
        'torchcodec._core.ops': ops_exports,
        'torchcodec._core._metadata': {
            '_get_container_json_metadata': 'get_container_json_metadata',
            '_get_stream_json_metadata': 'get_stream_json_metadata',
            'create_from_file': 'create_from_file',
        },
        'torchcodec._core._decoder_utils': {
            'add_audio_stream': 'add_audio_stream', 'create_from_file': 'create_from_file',
            'create_from_tensor': 'create_from_tensor',
            'create_wav_decoder_from_file': 'create_wav_decoder_from_file',
        },
    }
    assert len(ops_exports) == 40
    for module_name, names in exports.items():
        record = snapshots._installed_audio_module(module_name, 'torchcodec', distribution, records)
        for alias, native_name in names.items():
            assert snapshots._codec_source_op(record, alias, distribution, records) == native_name
            value = vars(record['module'])[alias]
            assert isinstance(value, OpOverload)
            assert value is getattr(torch.ops.torchcodec_ns, native_name).default
            assert snapshots._codec_operator_binding(value, expected=native_name) == {
                'operator': 'torchcodec_ns::' + native_name,
                'overload': 'default', 'binding': 'overload',
            }
    ops = importlib.import_module('torchcodec._core.ops')
    facade = ModuleType('torchcodec._recorded_alias_test')
    facade.__package__ = 'torchcodec'
    facade.renamed_stream = ops._get_stream_json_metadata
    record = {
        'module': facade, 'origin': Path(ops.__file__),
        'source': b'from torchcodec._core.ops import _get_stream_json_metadata as renamed_stream\n',
        'tree': None,
    }
    assert snapshots._codec_source_op(record, 'renamed_stream', distribution, records) == 'get_stream_json_metadata'
    with monkeypatch.context() as patch:
        patch.setattr(facade, 'renamed_stream', ops._get_container_json_metadata)
        with pytest.raises(snapshots._Uncacheable):
            snapshots._codec_source_op(record, 'renamed_stream', distribution, records)

    getter = codec._core.get_ffmpeg_library_versions
    owner = importlib.import_module(getter.__module__)
    version = torch.ops.torchcodec_ns._get_json_ffmpeg_library_versions.default
    assert snapshots._codec_native_versions(getter, owner) == json.loads(version()) == getter()
    for wrong in ('get_json_ffmpeg_library_versions', '__get_json_ffmpeg_library_versions'):
        with pytest.raises(snapshots._Uncacheable):
            snapshots._codec_operator(version, expected=wrong)
    for foreign in (torch.ops.aten.abs.default, version):
        with pytest.raises(snapshots._Uncacheable):
            snapshots._codec_operator(foreign, expected='get_stream_json_metadata')


@pytest.mark.parametrize('shadow', [
    'container_import', 'stream_import', 'container_foreign', 'stream_foreign',
    'stream_packet', 'version_packet', 'version_binding', 'namespace', 'overloads',
    'create_file', 'create_tensor', 'file_like', 'metadata_json', 'local_decoder',
])
def test_real_native_bindings_and_shadow_fallback(tmp_path, monkeypatch, fake_audio, shadow):
    import importlib
    import torch

    _, codec = _codec_012()
    ops = importlib.import_module('torchcodec._core.ops')
    metadata = importlib.import_module('torchcodec._core._metadata')
    decoder_utils = importlib.import_module('torchcodec._core._decoder_utils')
    getter = codec._core.get_ffmpeg_library_versions
    owner = importlib.import_module(getter.__module__)
    container = torch.ops.torchcodec_ns.get_container_json_metadata.default
    stream = torch.ops.torchcodec_ns.get_stream_json_metadata.default
    stream_packet = torch.ops.torchcodec_ns.get_stream_json_metadata
    version_packet = torch.ops.torchcodec_ns._get_json_ffmpeg_library_versions
    version = version_packet.default
    assert metadata._get_container_json_metadata is container
    assert metadata._get_stream_json_metadata is stream
    assert vars(owner)['_get_json_ffmpeg_library_versions'] is version

    source = _dataset(tmp_path)
    _, _, first = _run(tmp_path, source, _steps(), 'first')
    _, _, hit = _run(tmp_path, source, _steps(), 'hit')
    assert first['snapshot']['status'] == 'miss' and hit['snapshot']['status'] == 'hit'
    marker_path = Path(first['snapshot']['generation_dir']) / 'snapshot.json'
    marker = json.loads(marker_path.read_text(encoding='utf-8'))
    bindings = marker['recipe']['dependencies']['torchaudio']['torchcodec_bindings']
    for alias, native_name in (
        ('_get_container_json_metadata', 'get_container_json_metadata'),
        ('_get_stream_json_metadata', 'get_stream_json_metadata'),
    ):
        assert bindings['import:torchcodec._core._metadata:' + alias] == {
            'operator': 'torchcodec_ns::' + native_name,
            'overload': 'default', 'binding': 'overload',
        }
    assert bindings['torchcodec:ffmpeg_version_operator'] == {
        'operator': 'torchcodec_ns::_get_json_ffmpeg_library_versions',
        'overload': 'default', 'binding': 'overload',
    }

    with monkeypatch.context() as patch:
        if shadow == 'container_import':
            patch.setattr(metadata, '_get_container_json_metadata', stream)
        elif shadow == 'stream_import':
            patch.setattr(metadata, '_get_stream_json_metadata', container)
        elif shadow == 'container_foreign':
            patch.setattr(ops, '_get_container_json_metadata', stream)
            patch.setattr(metadata, '_get_container_json_metadata', stream)
        elif shadow == 'stream_foreign':
            patch.setattr(ops, '_get_stream_json_metadata', container)
            patch.setattr(metadata, '_get_stream_json_metadata', container)
        elif shadow == 'stream_packet':
            patch.setattr(stream_packet, 'default', container)
        elif shadow == 'version_packet':
            patch.setattr(version_packet, 'default', container)
        elif shadow == 'version_binding':
            patch.setattr(owner, '_get_json_ffmpeg_library_versions', container)
        elif shadow == 'namespace':
            patch.setattr(torch.ops, 'torchcodec_ns', torch.ops.aten)
        elif shadow == 'overloads':
            patch.setattr(stream_packet, 'overloads', lambda: ['default', 'other'])
        elif shadow == 'create_file':
            patch.setattr(ops, 'create_from_file', ops.create_from_tensor)
            patch.setattr(decoder_utils, 'create_from_file', ops.create_from_tensor)
        elif shadow == 'create_tensor':
            patch.setattr(ops, 'create_from_tensor', ops.create_from_file)
            patch.setattr(decoder_utils, 'create_from_tensor', ops.create_from_file)
        elif shadow == 'file_like':
            patch.setattr(ops, '_create_from_file_like', ops.create_from_file)
        elif shadow == 'metadata_json':
            patch.setattr(metadata, 'json', math)
        else:
            patch.setattr(decoder_utils, 'create_decoder', lambda **kwargs: None)
        for name in ('shadow-one', 'shadow-two'):
            config, _, report = _run(tmp_path, source, _steps(), name)
            assert report['snapshot']['status'] == 'uncacheable' and not report['snapshot']['hit']
            assert 'torchaudio backend versions are unknown' in report['snapshot']['reason']
            assert config.dataset.manifest_csv == Path(report['output_manifest'])
        assert set((tmp_path / 'snapshots').rglob('snapshot.json')) == {marker_path}
    _, _, restored = _run(tmp_path, source, _steps(), 'restored')
    assert restored['snapshot']['hit'] and restored['snapshot']['id'] == first['snapshot']['id']
    assert len(fake_audio) == 6


@pytest.mark.parametrize('change', ['codec', 'ffmpeg', 'extra_library'])
def test_modern_codec_and_native_versions_invalidate_snapshot(tmp_path, monkeypatch, fake_audio, change):
    import importlib.metadata
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    _, codec = _modern_torchcodec()
    real_distribution = importlib.metadata.distribution
    installed = real_distribution('torchcodec').version
    state = {'version': installed, 'native_change': False, 'extra_library': False}

    class DistributionView:
        def __init__(self, actual, version):
            self.actual, self.version = actual, version
        def __getattr__(self, name):
            return getattr(self.actual, name)

    def distribution(name):
        actual = real_distribution(name)
        return DistributionView(actual, state['version']) if name == 'torchcodec' else actual

    original_native = snapshots._codec_native_versions
    def native_versions(*args):
        versions = copy.deepcopy(original_native(*args))
        if state['native_change']:
            parts = list(versions['libavcodec'])
            parts[2] += 1
            versions['libavcodec'] = parts
        if state['extra_library']:
            parts = list(versions.get('libswresample', (4, 4, 100)))
            parts[2] += 1
            versions['libswresample'] = parts
        return versions

    native_versions.__module__ = snapshots.__name__
    monkeypatch.setattr(importlib.metadata, 'distribution', distribution)
    monkeypatch.setattr(snapshots, '_codec_native_versions', native_versions)
    source = _dataset(tmp_path)
    _, _, first = _run(tmp_path, source, _steps(), 'first')
    _, _, hit = _run(tmp_path, source, _steps(), 'unchanged')
    assert first['snapshot']['status'] == 'miss' and hit['snapshot']['status'] == 'hit'
    assert first['snapshot']['id'] == hit['snapshot']['id']

    if change == 'codec':
        version = '99.1.7+test' if codec.__version__ != '99.1.7+test' else '99.1.8+test'
        state['version'] = version
        monkeypatch.setattr(codec, '__version__', version)
    elif change == 'ffmpeg':
        state['native_change'] = True
    else:
        state['extra_library'] = True
    _, _, changed = _run(tmp_path, source, _steps(), 'changed')
    _, _, changed_hit = _run(tmp_path, source, _steps(), 'changed-hit')
    assert changed['snapshot']['status'] == 'miss' and changed_hit['snapshot']['status'] == 'hit'
    assert changed['snapshot']['id'] != first['snapshot']['id']
    assert changed_hit['snapshot']['id'] == changed['snapshot']['id']
    assert len(fake_audio) == 4

    def evidence(report):
        marker = Path(report['snapshot']['generation_dir']) / 'snapshot.json'
        return json.loads(marker.read_text(encoding='utf-8'))['recipe']['dependencies']['torchcodec']

    before, after = evidence(first), evidence(changed)
    if change == 'codec':
        assert before['distribution_version'] != after['distribution_version']
        assert before['runtime_version'] != after['runtime_version']
        assert before['ffmpeg_versions'] == after['ffmpeg_versions']
    elif change == 'ffmpeg':
        assert before['distribution_version'] == after['distribution_version']
        assert before['ffmpeg_versions']['libavcodec'] != after['ffmpeg_versions']['libavcodec']
    else:
        assert before['ffmpeg_versions'].get('libswresample') != after['ffmpeg_versions']['libswresample']


@pytest.mark.parametrize('case', [
    'missing_codec', 'unknown_version', 'mismatched_version', 'shadow_codec', 'bad_source_record',
    'shadow_load', 'shadow_save', 'shadow_hook', 'shadow_decoder',
    'shadow_decoder_method', 'shadow_decoder_helper', 'shadow_getter', 'shadow_json', 'fake_legacy',
    'missing_native', 'nonfinite_native', 'zero_native', 'unknown_native',
])
def test_modern_unknown_or_shadowed_backend_runs_fresh(tmp_path, monkeypatch, fake_audio, case):
    import importlib
    import importlib.metadata
    import importlib.util
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    audio, codec = _modern_torchcodec()
    if case == 'missing_codec':
        find_spec = importlib.util.find_spec
        def missing(name, package=None):
            return None if name == 'torchcodec' else find_spec(name, package)
        monkeypatch.setattr(importlib.util, 'find_spec', missing)
    elif case == 'unknown_version':
        monkeypatch.setattr(codec, '__version__', 'unknown')
    elif case == 'mismatched_version':
        monkeypatch.setattr(codec, '__version__', '99.1.7+test')
    elif case == 'shadow_codec':
        shadow = tmp_path / 'torchcodec.py'
        shadow.write_text('shadowed', encoding='utf-8')
        monkeypatch.setattr(codec, '__file__', str(shadow))
    elif case == 'bad_source_record':
        real_distribution = importlib.metadata.distribution
        actual = real_distribution('torchcodec')
        root = Path(actual.locate_file('')).resolve()
        target = Path(codec.__file__).resolve().relative_to(root).as_posix()
        entries = []
        found = False
        for entry in actual.files or ():
            if entry.as_posix() == target:
                replacement = importlib.metadata.PackagePath(entry.as_posix())
                replacement.size = entry.size
                old_hash = entry.hash.value if entry.hash is not None else ''
                bad_hash = 'A' * 43 if old_hash != 'A' * 43 else 'B' * 43
                replacement.hash = importlib.metadata.FileHash('sha256=' + bad_hash)
                entries.append(replacement)
                found = True
            else:
                entries.append(entry)
        assert found
        class DistributionView:
            def __init__(self, wrapped):
                self.wrapped = wrapped
            @property
            def files(self):
                return entries
            def __getattr__(self, name):
                return getattr(self.wrapped, name)
        def distribution(name):
            wrapped = real_distribution(name)
            return DistributionView(wrapped) if name == 'torchcodec' else wrapped
        monkeypatch.setattr(importlib.metadata, 'distribution', distribution)
    elif case in ('shadow_load', 'shadow_save', 'fake_legacy'):
        def foreign_io(*args, **kwargs):
            raise AssertionError('foreign I/O must not execute')
        foreign_io.__module__ = 'torchaudio'
        monkeypatch.setattr(audio, 'save' if case == 'shadow_save' else 'load', foreign_io)
        if case == 'fake_legacy':
            monkeypatch.setattr(audio, 'list_audio_backends', lambda: ['soundfile'], raising=False)
    elif case == 'shadow_hook':
        monkeypatch.setattr(audio._torchcodec, 'load_with_torchcodec', lambda *args, **kwargs: None)
    elif case == 'shadow_decoder':
        original = codec.decoders.AudioDecoder
        class Foreign:
            pass
        Foreign.__name__ = 'AudioDecoder'
        Foreign.__module__ = original.__module__
        monkeypatch.setattr(codec.decoders, 'AudioDecoder', Foreign)
    elif case == 'shadow_decoder_method':
        decoder = codec.decoders.AudioDecoder
        if not hasattr(decoder, 'get_all_samples'):
            pytest.skip('this TorchCodec decoder has a different public method')
        monkeypatch.setattr(decoder, 'get_all_samples', lambda self: None)
    elif case == 'shadow_decoder_helper':
        owner = importlib.import_module(codec.decoders.AudioDecoder.__module__)
        if not hasattr(owner, 'create_audio_decoder'):
            pytest.skip('this TorchCodec decoder has a different helper binding')
        monkeypatch.setattr(owner, 'create_audio_decoder', lambda *args, **kwargs: None)
    elif case == 'shadow_getter':
        original = codec._core.get_ffmpeg_library_versions
        def foreign_getter():
            return {}
        foreign_getter.__module__ = original.__module__
        foreign_getter.__name__ = 'get_ffmpeg_library_versions'
        monkeypatch.setattr(codec._core, 'get_ffmpeg_library_versions', foreign_getter)
    elif case == 'shadow_json':
        owner = importlib.import_module(codec._core.get_ffmpeg_library_versions.__module__)
        monkeypatch.setattr(owner, 'json', math)
    else:
        original = snapshots._codec_native_versions
        def malformed(*args):
            versions = copy.deepcopy(original(*args))
            if case == 'missing_native':
                versions.pop('libavfilter')
            elif case == 'nonfinite_native':
                versions['libavcodec'] = [62, float('nan'), 100]
            elif case == 'zero_native':
                versions['libavcodec'] = [0, 0, 0]
            else:
                versions['libbogus'] = [1, 2, 3]
            return versions
        monkeypatch.setattr(snapshots, '_codec_native_versions', malformed)

    source = _dataset(tmp_path)
    for name in ('first', 'second'):
        config, _, report = _run(tmp_path, source, _steps(), name)
        assert report['snapshot']['status'] == 'uncacheable' and not report['snapshot']['hit']
        assert 'torchaudio backend versions are unknown' in report['snapshot']['reason']
        assert Path(report['output_manifest']).parent == tmp_path / name
        assert config.dataset.manifest_csv == Path(report['output_manifest'])
    assert len(fake_audio) == 4
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_modern_native_change_during_execution_cannot_publish(tmp_path, monkeypatch, fake_audio):
    from arrietty.data import dataset_snapshot_pipeline as snapshots

    _modern_torchcodec()
    original = snapshots._codec_native_versions
    state = {'changed': False}
    def native_versions(*args):
        versions = copy.deepcopy(original(*args))
        if state['changed']:
            parts = list(versions['libavcodec'])
            parts[2] += 1
            versions['libavcodec'] = parts
        return versions
    native_versions.__module__ = snapshots.__name__
    monkeypatch.setattr(snapshots, '_codec_native_versions', native_versions)
    source = _dataset(tmp_path)
    config = _config(tmp_path, source, _steps())
    run = tmp_path / 'run'
    current = _resolved(config, run)

    def progress(event):
        if event.get('event') == 'plan_completed':
            state['changed'] = True

    with pytest.raises(store.SourceChangedError, match='recipe changed'):
        pipeline.materialize_dataset_pipeline(config, run, identity_manifest=source, progress_callback=progress)
    assert config.dataset.manifest_csv == current and len(fake_audio) == 2
    assert not list((tmp_path / 'snapshots').rglob('snapshot.json'))


def test_legacy_27_backend_profile_keeps_ffmpeg_and_sox_evidence(monkeypatch):
    import importlib.metadata
    from types import ModuleType
    from arrietty.data import dataset_snapshot_pipeline as snapshots, operation_executor as executor

    audio = pytest.importorskip('torchaudio')
    pytest.importorskip('torch')
    pytest.importorskip('soundfile')
    real_distribution = importlib.metadata.distribution

    class DistributionView:
        version = '2.7.0+cpu'
        def __init__(self, actual):
            self.actual = actual
        def __getattr__(self, name):
            return getattr(self.actual, name)

    def distribution(name):
        actual = real_distribution(name)
        return DistributionView(actual) if name == 'torchaudio' else actual

    versions = {
        'libavutil': (57, 2, 100), 'libavcodec': (59, 3, 100),
        'libavformat': (59, 4, 100), 'libavfilter': (8, 2, 100),
    }
    ffmpeg = ModuleType('torchaudio.utils.ffmpeg_utils')
    ffmpeg.get_versions = lambda: versions
    class SoxVersion:
        restype = None
        def __call__(self):
            return b'14.4.2'
    class LibSox:
        sox_version = SoxVersion()
    monkeypatch.setattr(importlib.metadata, 'distribution', distribution)
    monkeypatch.setattr(audio, '__version__', '2.7.0+cpu')
    monkeypatch.setattr(audio, 'list_audio_backends', lambda: ['soundfile', 'ffmpeg', 'sox'], raising=False)
    monkeypatch.setitem(sys.modules, 'torchaudio.utils.ffmpeg_utils', ffmpeg)
    monkeypatch.setattr(snapshots.ctypes.util, 'find_library', lambda name: 'libsox.so')
    monkeypatch.setattr(snapshots.ctypes, 'CDLL', lambda name: LibSox())
    plan = executor.plan_from_preprocess_steps(_steps())
    dependencies = snapshots._dependency_tokens(plan)
    assert {'torch', 'soundfile', 'torchaudio'} <= dependencies.keys()
    assert 'torchcodec' not in dependencies
    assert dependencies['torchaudio']['backends'] == ['soundfile', 'ffmpeg', 'sox']
    assert dependencies['torchaudio']['ffmpeg'] == {name: list(value) for name, value in versions.items()}
    assert dependencies['torchaudio']['sox_version'] == '14.4.2'

    monkeypatch.setattr(audio, 'list_audio_backends', lambda: ['external'])
    with pytest.raises(snapshots._Uncacheable, match='torchaudio backend'):
        snapshots._dependency_tokens(plan)
    monkeypatch.setattr(audio, 'list_audio_backends', lambda: ['ffmpeg'])
    ffmpeg.get_versions = lambda: {'libavcodec': (59, 3, 100)}
    with pytest.raises(snapshots._Uncacheable, match='torchaudio backend'):
        snapshots._dependency_tokens(plan)
    monkeypatch.setattr(audio, 'list_audio_backends', lambda: ['sox'])
    monkeypatch.setattr(snapshots.ctypes.util, 'find_library', lambda name: None)
    with pytest.raises(snapshots._Uncacheable, match='torchaudio backend'):
        snapshots._dependency_tokens(plan)
