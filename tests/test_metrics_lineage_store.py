from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from arrietty.artifact_contracts import AudioRef
from arrietty.training.artifact_index import metric_history, write_artifact_index
from arrietty.training.events import RunEvent
from arrietty.training.metrics_lineage_store import (
    MetricsLineageStore, StaleMetricsRevision, UnsafeMetricsStore, UnsupportedMetricsSchema,
)


def _run(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / 'output' / 'run-one'
    root.mkdir(parents=True)
    (root / 'run.json').write_text(json.dumps({
        'run_id': 'run-one', 'output_dir': str(root), 'stage': 'running', 'status': 'running',
    }), encoding='utf-8')
    (root / 'config.resolved.yaml').write_text('trainer:\n  learning_rate: 0.01\n', encoding='utf-8')
    sample = root / 'samples' / 'epoch-009-step-999.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'RIFF sample')
    index = write_artifact_index(root)
    identifier = next(item['artifact_id'] for item in index['artifacts'] if item['kind'] == 'sample')
    return root, identifier


def _event(root: Path, index: int, kind: str, message: str = '', payload: dict | None = None,
           **extra: object) -> None:
    event = RunEvent(index=index, timestamp='2026-01-01T00:00:00Z', level='info', kind=kind,
                     message=message, payload=payload or {}).to_dict()
    event.update(extra)
    with (root / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(event) + '\n')


def _codes(page: dict) -> set[str]:
    return {item['code'] for item in page['diagnostics']}


def test_reopen_persists_real_steps_stages_config_versions_and_sample_keys(tmp_path: Path) -> None:
    root, identifier = _run(tmp_path)
    _event(root, 0, 'stage', payload={'stage': 'training'})
    _event(root, 1, 'parameter_version', payload={'parameter_version': 7, 'config': {'lr': 0.01}})
    _event(root, 2, 'metric', 'Step 23/100', {'loss': 0.5, 'parameter_version': 7})
    _event(root, 3, 'sample', payload={'artifact_id': identifier, 'step': 23, 'stage': 'training',
                                      'parameter_version': 7})
    originals = {name: (root / name).read_bytes() for name in
                 ('run.json', 'events.jsonl', 'artifacts.json', 'config.resolved.yaml')}
    first = MetricsLineageStore(root, 'run-one').read_page()
    reopened = MetricsLineageStore(root, 'run-one').read_page()
    assert reopened['revision'] == first['revision']
    assert [item['step'] for item in reopened['steps']] == [23, 23]
    assert any(item['stage'] == 'training' and item['observation'] == 'event' for item in reopened['stages'])
    assert reopened['metrics'][0]['metrics'] == {'loss': 0.5}
    declared = next(item for item in reopened['parameter_versions'] if item['type'] == 'declared')
    assert declared['version'] == 7 and declared['snapshots'][0]['value'] == {'lr': 0.01}
    assert reopened['metrics'][0]['parameter_snapshot_sha256'] == declared['snapshots'][0]['sha256']
    assert reopened['samples'][0]['sample_key'] == {'run_id': 'run-one', 'artifact_id': identifier}
    link = next(item for item in reopened['links'] if item['kind'] == 'sample_event')
    assert link['step'] == 23 and link['stage'] == 'training'
    assert all((root / name).read_bytes() == data for name, data in originals.items())

    code = (
        'import builtins,json,sys; from pathlib import Path; '
        'original=builtins.__import__; '
        'exec("def guarded(name,*a,**k):\\n if name.split(\'.\')[0] in (\'torch\',\'transformers\'):\\n  raise AssertionError(name)\\n return original(name,*a,**k)"); '
        'builtins.__import__=guarded; '
        'from arrietty.training.metrics_lineage_store import MetricsLineageStore; '
        'p=MetricsLineageStore(Path(sys.argv[1]),\'run-one\').read_page(); '
        'print(json.dumps([p[\'steps\'],p[\'samples\']]))'
    )
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1] / 'src')
    env['PYTHONPATH'] = src + os.pathsep + env.get('PYTHONPATH', '')
    result = subprocess.run([sys.executable, '-c', code, str(root)], env=env,
                            capture_output=True, text=True, check=True)
    steps, samples = json.loads(result.stdout)
    assert steps[0]['step'] == 23 and samples[0]['sample_key']['artifact_id'] == identifier

    (root / 'config.resolved.yaml').write_text('trainer:\n  learning_rate: 0.02\n', encoding='utf-8')
    changed = MetricsLineageStore(root, 'run-one').read_page()
    observations = [item for item in changed['parameter_versions'] if item['type'] == 'file_observation']
    assert len(observations) == 2
    assert [item['current'] for item in observations] == [False, True]
    assert observations[0]['snapshot']['sha256'] != observations[1]['snapshot']['sha256']
    assert all(item['applies_to_events'] == 'unknown' for item in observations)
    (root / 'config.resolved.yaml').unlink()
    missing = MetricsLineageStore(root, 'run-one').read_page()
    assert missing['coverage']['current_config']['state'] == 'missing'
    assert not any(item.get('current') for item in missing['parameter_versions'])


def test_append_truncate_rewrite_and_conflicting_indices_do_not_leave_ghosts(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    _event(root, 0, 'metric', 'Step 8/10', {'loss': 0.5})
    store = MetricsLineageStore(root, 'run-one')
    initial = store.read_page()
    before_completion = (root / 'events.jsonl').read_bytes()
    _event(root, 1, 'lifecycle', 'Run completed.')
    completed = store.read_page()
    assert completed['completion_event']['state'] == 'observed'
    assert completed['revision'] > initial['revision']
    (root / 'events.jsonl').write_bytes(before_completion)
    _event(root, 1, 'failure', 'Finalization failed.')
    rolled_back = MetricsLineageStore(root, 'run-one').read_page()
    assert rolled_back['completion_event']['state'] == 'missing'
    assert rolled_back['completion_event']['event'] is None
    assert len(rolled_back['metrics']) == 1

    path = root / 'events.jsonl'
    old_stat = path.stat()
    path.write_bytes(path.read_bytes().replace(b'"loss": 0.5', b'"loss": 0.7'))
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    rewritten = store.read_page()
    assert rewritten['metrics'][0]['metrics']['loss'] == 0.7
    _event(root, 0, 'metric', 'Step 8/10', {'loss': 0.9})
    conflicted_bytes = path.read_bytes()
    conflicted = store.read_page()
    assert 'conflicting_event_index' in _codes(conflicted)
    assert conflicted['coverage']['events']['state'] == 'incomplete'
    assert conflicted['metrics'] == []
    assert path.read_bytes() == conflicted_bytes


def test_malformed_future_missing_and_finite_values_are_diagnostic(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    empty = MetricsLineageStore(root, 'run-one').read_page()
    assert empty['coverage']['events']['state'] == 'missing'
    assert empty['steps'] == []
    _event(root, 0, 'metric', 'Step 4/9', {'loss': True, 'accuracy': 0.8})
    _event(root, 1, 'metric', 'Step 5/9', {'loss': 0.2}, version=9)
    with (root / 'events.jsonl').open('ab') as handle:
        handle.write(b'[1,2]\n{"index": 2, "payload": {"loss": NaN}}\n{"index":')
    event_bytes = (root / 'events.jsonl').read_bytes()
    index_path = root / 'artifacts.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    index['version'] = 99
    index_path.write_text(json.dumps(index), encoding='utf-8')
    index_bytes = index_path.read_bytes()
    page = MetricsLineageStore(root, 'run-one').read_page()
    assert {'invalid_metric', 'unsupported_event_schema', 'invalid_event_shape', 'malformed_event',
            'unterminated_event_line', 'unsupported_artifact_index_version'} <= _codes(page)
    assert page['coverage']['events']['state'] == 'incomplete'
    assert page['metrics'][0]['metrics'] == {'accuracy': 0.8}
    assert page['samples'] == []
    assert (root / 'events.jsonl').read_bytes() == event_bytes and index_path.read_bytes() == index_bytes
    # The legacy endpoint remains a list with its original fields and rejects malformed JSON.
    legacy = metric_history(root)
    assert isinstance(legacy, list) and legacy[0]['metrics'] == {'accuracy': 0.8}
    assert set(legacy[0]) == {'index', 'timestamp', 'kind', 'message', 'metrics'}


def test_evaluation_and_typed_event_refs_never_infer_filename_training_lineage(tmp_path: Path) -> None:
    root, identifier = _run(tmp_path)
    relative = 'samples/epoch-009-step-999.wav'
    manifest = {
        'version': 1, 'kind': 'standalone_evaluation_outputs',
        'run_ref': {'kind': 'run', 'version': 1, 'run_id': 'run-one', 'path': str(root)},
        'lineage': {'checkpoint_step': 999, 'model_variant': 'not-training-proof'},
        'attempts': [{'index': 0, 'variant': 'base', 'candidate': 1, 'seed': 7, 'outputs': [identifier]}],
        'outputs': [{'artifact_id': identifier, 'relative_path': relative, 'status': 'generated',
                     'lineage': {'index': 0, 'variant': 'base', 'candidate': 1, 'seed': 7}}],
    }
    (root / 'eval.outputs.json').write_text(json.dumps(manifest), encoding='utf-8')
    page = MetricsLineageStore(root, 'run-one').read_page()
    assert page['steps'] == []
    link = next(item for item in page['links'] if item['kind'] == 'evaluation_output')
    assert (link['attempt_index'], link['candidate'], link['variant']) == (0, 1, 'base')
    assert 'step' not in link and 'checkpoint_step' not in link and 'model' not in link
    assert 'step' not in page['samples'][0]

    (root / 'artifacts.json').unlink()
    ref = AudioRef(path=str(root / relative), artifact_id='explicit-opaque-id').to_dict()
    _event(root, 0, 'sample', payload={'sample_ref': ref, 'step': 12})
    _event(root, 1, 'sample', payload={'artifact_id': 'unindexed-plain-id'})
    typed = MetricsLineageStore(root, 'run-one').read_page()
    assert [item['sample_key']['artifact_id'] for item in typed['samples']] == ['explicit-opaque-id']
    assert typed['samples'][0]['availability'] == 'unindexed'
    assert typed['links'][0]['step'] == 12
    assert 'unmatched_sample_identity' in _codes(typed)


def test_concurrent_refresh_and_revision_bound_pagination(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    for index in range(8):
        _event(root, index, 'metric', f'Step {index + 10}/99', {'loss': index / 10})
    with ThreadPoolExecutor(max_workers=8) as pool:
        pages = list(pool.map(lambda _: MetricsLineageStore(root, 'run-one').read_page(limit=2), range(24)))
    assert len({page['revision'] for page in pages}) == 1
    page = pages[0]
    cursor = page['pagination']['metrics']['next_cursor']
    assert cursor == 2
    second = MetricsLineageStore(root, 'run-one').read_page(limit=2, cursors={'metrics': cursor},
                                                            revision=page['revision'])
    assert [item['step'] for item in second['metrics']] == [12, 13]
    with pytest.raises(ValueError):
        MetricsLineageStore(root, 'run-one').read_page(cursors={'metrics': 2})
    _event(root, 8, 'metric', 'Step 18/99', {'loss': 0.8})
    with pytest.raises(StaleMetricsRevision):
        MetricsLineageStore(root, 'run-one').read_page(cursors={'metrics': 2}, revision=page['revision'])
    refreshed = MetricsLineageStore(root, 'run-one').read_page()
    assert len(refreshed['metrics']) == 9
    assert len({item['event']['index'] for item in refreshed['metrics']}) == 9


def test_future_database_is_preserved_and_symlinks_are_not_followed(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    directory = root / '.metrics-lineage'
    directory.mkdir(mode=0o700)
    database = directory / 'index.sqlite3'
    with sqlite3.connect(database) as connection:
        connection.execute('CREATE TABLE future_data (value TEXT)')
        connection.execute('INSERT INTO future_data VALUES (?)', ('keep',))
        connection.execute('PRAGMA user_version = 42')
    before = database.read_bytes()
    with pytest.raises(UnsupportedMetricsSchema):
        MetricsLineageStore(root, 'run-one').read_page()
    assert database.read_bytes() == before
    with sqlite3.connect(database) as connection:
        assert connection.execute('SELECT value FROM future_data').fetchone() == ('keep',)
        assert connection.execute('PRAGMA user_version').fetchone()[0] == 42

    other = tmp_path / 'other-run'
    other.mkdir()
    outside = tmp_path / 'outside.jsonl'
    outside.write_text('secret', encoding='utf-8')
    try:
        (other / 'events.jsonl').symlink_to(outside)
    except OSError:
        pytest.skip('Symlinks are unavailable')
    page = MetricsLineageStore(other, 'other').read_page()
    assert page['sources']['events.jsonl']['state'] == 'unsafe'
    assert outside.read_text(encoding='utf-8') == 'secret'
    linked = tmp_path / 'linked-run'
    linked.symlink_to(other, target_is_directory=True)
    with pytest.raises(UnsafeMetricsStore):
        MetricsLineageStore(linked, 'other')


def test_cache_identity_mismatch_and_return_to_original_run(tmp_path: Path) -> None:
    root, identifier = _run(tmp_path)
    _event(root, 0, 'parameter_version', payload={'parameter_version': 7, 'config': {'lr': 0.01}})
    _event(root, 1, 'metric', 'Step 23/100', {'loss': 0.5, 'stage': 'training', 'parameter_version': 7})
    _event(root, 2, 'sample', payload={'artifact_id': identifier, 'step': 23, 'stage': 'training',
                                      'parameter_version': 7})
    MetricsLineageStore(root, 'run-one').read_page()
    (root / 'config.resolved.yaml').write_text('trainer:\n  learning_rate: 0.02\n', encoding='utf-8')
    first = MetricsLineageStore(root, 'run-one').read_page()
    observations = [item for item in first['parameter_versions'] if item['type'] == 'file_observation']
    assert len(observations) == 2
    assert first['steps'][0]['step'] == 23
    assert first['samples'][0]['sample_key']['run_id'] == 'run-one'
    names = ('run.json', 'events.jsonl', 'artifacts.json', 'config.resolved.yaml')
    originals = {name: (root / name).read_bytes() for name in names}

    other = MetricsLineageStore(root, 'identityB').read_page()
    assert other['revision'] > first['revision']
    assert other['run_ref']['run_id'] == 'identityB' and other['state'] == 'incomplete'
    mismatch = next(item for item in other['diagnostics']
                    if item['code'] == 'run_identity_mismatch' and item['source'] == 'run.json')
    assert mismatch['field'] == 'run_id'
    assert mismatch['expected_run_id'] == 'identityB' and mismatch['actual_run_id'] == 'run-one'
    categories = ('metrics', 'steps', 'stages', 'parameter_versions', 'samples', 'links')
    assert all(other[name] == [] and other['counts'][name] == 0 for name in categories)
    assert other['sources']['events.jsonl']['sha256'] == first['sources']['events.jsonl']['sha256']

    with pytest.raises(StaleMetricsRevision) as stale:
        MetricsLineageStore(root, 'run-one').read_page(revision=other['revision'])
    reopened = MetricsLineageStore(root, 'run-one').read_page()
    assert reopened['revision'] == stale.value.current_revision > other['revision']
    assert all(reopened[name] == first[name] for name in categories)
    assert all((root / name).read_bytes() == data for name, data in originals.items())


def test_config_history_is_scoped_when_run_metadata_is_absent(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    MetricsLineageStore(root, 'run-one').read_page()
    (root / 'config.resolved.yaml').write_text('trainer:\n  learning_rate: 0.02\n', encoding='utf-8')
    first = MetricsLineageStore(root, 'run-one').read_page()
    first_obs = [item for item in first['parameter_versions'] if item['type'] == 'file_observation']
    assert len(first_obs) == 2
    (root / 'run.json').unlink()
    other = MetricsLineageStore(root, 'identityB').read_page()
    other_obs = [item for item in other['parameter_versions'] if item['type'] == 'file_observation']
    assert len(other_obs) == 1 and '0.02' in other_obs[0]['snapshot']['content']
    assert other_obs[0]['observation_version'] not in {item['observation_version'] for item in first_obs}
    reopened = MetricsLineageStore(root, 'run-one').read_page()
    reopened_obs = [item for item in reopened['parameter_versions'] if item['type'] == 'file_observation']
    assert reopened_obs == first_obs


def test_relocated_store_rechecks_root_identity(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    _event(root, 0, 'metric', 'Step 12/20', {'loss': 0.2})
    original_events = (root / 'events.jsonl').read_bytes()
    first = MetricsLineageStore(root, 'run-one').read_page()
    assert first['steps'][0]['step'] == 12
    relocated = root.with_name('relocated')
    root.rename(relocated)
    page = MetricsLineageStore(relocated, 'run-one').read_page()
    assert page['revision'] > first['revision']
    assert any(item['code'] == 'run_identity_mismatch' and item['source'] == 'run.json'
               and item['field'] == 'output_dir' for item in page['diagnostics'])
    assert all(page[name] == [] for name in ('metrics', 'steps', 'stages', 'parameter_versions', 'samples', 'links'))
    assert (relocated / 'events.jsonl').read_bytes() == original_events


def test_mixed_event_field_coverage_survives_reopen(tmp_path: Path) -> None:
    root, identifier = _run(tmp_path)
    _event(root, 0, 'parameter_version', payload={'parameter_version': 7, 'config': {'lr': 0.01}})
    _event(root, 1, 'metric', 'Step 23/100', {'loss': 0.5, 'stage': 'training', 'parameter_version': 7})
    _event(root, 2, 'metric', payload={'loss': 0.4})
    _event(root, 3, 'metric', payload={'loss': True, 'step': -1, 'stage': False, 'parameter_version': -1})
    _event(root, 4, 'metric', payload={'metrics': {'loss': 0.2}, 'loss': 0.3, 'step': 4,
                                      'global_step': 5, 'stage': 'training', 'parameter_version': 7},
           stage='validation', parameter_version=8)
    _event(root, 5, 'stage')
    _event(root, 6, 'step')
    _event(root, 7, 'sample', payload={'artifact_id': identifier, 'step': 23, 'stage': 'training',
                                      'parameter_version': 7})
    _event(root, 8, 'sample')
    _event(root, 9, 'log', 'unrelated log')
    original_events = (root / 'events.jsonl').read_bytes()
    first = MetricsLineageStore(root, 'run-one').read_page()
    page = MetricsLineageStore(root, 'run-one').read_page()
    assert page == first
    metrics = {item['event']['index']: item for item in page['metrics']}
    assert metrics[1]['step'] == 23 and metrics[1]['stage'] == 'training'
    assert metrics[1]['parameter_snapshot_sha256'] is not None
    assert metrics[1]['field_coverage']['state'] == 'recorded'
    missing = metrics[2]
    assert missing['step'] is None and missing['stage'] is None and missing['parameter_version'] is None
    assert missing['parameter_snapshot_sha256'] is None
    assert missing['field_coverage']['required_missing'] == [
        'step', 'stage', 'parameter_version', 'parameter_snapshot_sha256']
    assert missing['field_coverage']['fields']['metrics'] == 'recorded'
    assert missing['field_coverage']['state'] == 'incomplete'
    assert all(metrics[3]['field_coverage']['fields'][name] == 'invalid'
               for name in ('metrics', 'step', 'stage', 'parameter_version'))
    assert all(metrics[4]['field_coverage']['fields'][name] == 'conflicting'
               for name in ('metrics', 'step', 'stage', 'parameter_version'))
    step = next(item for item in page['steps'] if item['event']['index'] == 6)
    stage = next(item for item in page['stages'] if item['event'] and item['event']['index'] == 5)
    assert step['step'] is None and step['field_coverage']['required_missing'] == ['step']
    assert stage['stage'] is None and stage['field_coverage']['required_missing'] == ['stage']
    links = {item['event']['index']: item for item in page['links'] if item['kind'] == 'sample_event'}
    assert links[7]['sample_key']['artifact_id'] == identifier
    assert links[7]['field_coverage']['state'] == 'recorded'
    assert links[8]['sample_key'] is None and links[8]['field_coverage']['fields']['sample_key'] == 'missing'
    assert page['samples'][0]['field_coverage']['fields']['relative_path'] == 'recorded'
    assert page['coverage']['events']['state'] == 'incomplete'
    assert page['coverage']['events']['incomplete_count'] == 6
    assert page['coverage']['metrics']['incomplete_count'] == 3
    assert page['coverage']['sample_event_links']['state'] == 'incomplete'
    assert page['coverage']['samples']['unresolved_count'] == 1
    assert page['state'] == 'incomplete'
    for name in ('metrics', 'steps', 'stages', 'links'):
        assert all(item.get('event') is None or item['event']['index'] != 9 for item in page[name])
    legacy = metric_history(root)
    assert isinstance(legacy, list) and legacy
    assert all(set(item) == {'index', 'timestamp', 'kind', 'message', 'metrics'} for item in legacy)
    assert (root / 'events.jsonl').read_bytes() == original_events


def test_snapshot_missing_invalid_and_conflicting_are_distinct(tmp_path: Path) -> None:
    root, _ = _run(tmp_path)
    _event(root, 0, 'parameter_version', payload={'parameter_version': 4, 'config': {'lr': 0.1}})
    _event(root, 1, 'parameter_version', payload={'parameter_version': 5, 'config': False})
    _event(root, 2, 'parameter_version', payload={'parameter_version': 6, 'config': {'lr': 0.1}})
    _event(root, 3, 'parameter_version', payload={'parameter_version': 6, 'config': {'lr': 0.2}})
    for index, version in enumerate((4, 5, 6, 7), start=4):
        _event(root, index, 'metric', f'Step {index}/20',
               {'loss': 0.5, 'stage': 'training', 'parameter_version': version})
    _event(root, 8, 'parameter_version', payload={'config': {'lr': 0.9}})
    original_events = (root / 'events.jsonl').read_bytes()
    page = MetricsLineageStore(root, 'run-one').read_page()
    assert [item['step'] for item in page['metrics']] == [4, 5, 6, 7]
    assert [item['field_coverage']['fields']['parameter_snapshot_sha256'] for item in page['metrics']] == [
        'recorded', 'invalid', 'conflicting', 'missing']
    assert page['metrics'][0]['parameter_snapshot_sha256'] is not None
    assert all(item['parameter_snapshot_sha256'] is None for item in page['metrics'][1:])
    declared = [item for item in page['parameter_versions'] if item['type'] == 'declared']
    groups = {item['version']: item for item in declared if item['version'] is not None}
    assert groups[5]['state'] == 'snapshot_invalid'
    assert groups[6]['state'] == 'ambiguous' and len(groups[6]['snapshots']) == 2
    unbound = next(item for item in declared if item['version'] is None)
    assert unbound['state'] == 'version_missing' and unbound['snapshots'][0]['value'] == {'lr': 0.9}
    assert (root / 'events.jsonl').read_bytes() == original_events
