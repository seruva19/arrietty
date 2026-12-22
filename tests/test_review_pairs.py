from __future__ import annotations

import json
import sqlite3
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from arrietty.prompt_suites import PromptSuite
from arrietty.training.artifact_index import write_artifact_index
from arrietty.training.eval_outputs import GenerationOutputs
from arrietty.training.evaluation_grid import GridCheckpoint, _stable_id
from arrietty.training.review_store import ReviewStore, _TABLES
from arrietty.training.run_store import RunStore


BIG_SEED = 9007199254740993


def _suite(style: str) -> PromptSuite:
    return PromptSuite.from_dict({
        'version': 1, 'suite_id': 'paired-fixture', 'cases': [
            {'id': 'same', 'style_prompt': style, 'seeds': [7, 8]},
            {'id': 'other', 'style_prompt': 'other conditioning', 'seeds': [7]},
        ],
    })


def _wav(path: Path, marker: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes((marker % 256, 0)) * 64)


@pytest.fixture
def paired_environment(tmp_path: Path, monkeypatch):
    import arrietty.api as api
    import arrietty.contracts as contracts

    (tmp_path / 'web').mkdir()
    (tmp_path / 'web' / 'index.html').write_text('<div id="root"></div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    registry = RunStore(tmp_path)
    first_suite, changed_suite = _suite('warm strings'), _suite('different strings')
    refs: dict[str, dict[str, str]] = {}
    paths: dict[str, Path] = {}
    checkpoint_paths: dict[str, Path] = {}
    blobs: dict[str, bytes] = {}

    def add_run(run_id: str, workflow: str, specs: list[tuple[str, PromptSuite, str, int, str]], *, mutate: bool = False) -> None:
        output = (tmp_path / 'output' / run_id).resolve()
        output.mkdir(parents=True)
        trainer = SimpleNamespace(backend='musicgen', model_variant='declared-model')
        evaluation = SimpleNamespace(
            adapter_path=None, reference_audio=None, ar_adapter_path=None, nar_adapter_path=None,
            checkpoint_step=None, prompt_id='', lyrics='', style_prompt='', duration_seconds=1,
            seed=7, steps=1, cfg_strength=1.0, candidate_count=1, compare_base=True,
            audio_output=output / 'samples',
        )
        config = SimpleNamespace(trainer=trainer, eval=evaluation, musicgen=SimpleNamespace(adapter_path=None))
        record = SimpleNamespace(run_id=run_id, project_name='demo', model_variant='declared-model',
                                 backend='musicgen', output_dir=output, status='running')
        managed = SimpleNamespace(record=record, stop_event=threading.Event())
        journal = GenerationOutputs(managed, config, output, Path('evaluation'), output / 'samples')
        for number, (name, suite, case_id, seed, variant) in enumerate(specs, 1):
            case = next(item for item in suite.cases if item.id == case_id)
            checkpoint = GridCheckpoint('declared-' + name, tmp_path / 'private-checkpoints' / name,
                                        step=number, label='label-' + name)
            identity = {
                'suite_id': suite.suite_id, 'suite_revision': suite.revision,
                'source_case_id': case.id, 'source_case_revision': case.revision,
                'checkpoint_identity': checkpoint.identity, 'seed': seed,
                'adapter_strength': 1.0, 'variant': variant, 'base_identity': 'declared-base',
            }
            grid = {
                **identity, 'prompt_id': case.id,
                'case_id': _stable_id('grid-case/1', identity),
                'render_id': _stable_id('grid-render/1', identity),
                'checkpoint_path': str(checkpoint.path), 'checkpoint_step': checkpoint.step,
                'checkpoint_label': checkpoint.label,
            }
            directory = output / 'samples' / 'evaluation-grid' / ('generation-' + 'a' * 32) / 'cases' / grid['render_id']
            directory.mkdir(parents=True)
            evaluation.seed = seed
            evaluation.audio_output = directory
            path = directory / 'candidate.wav'
            with journal.attempt(config, variant=variant, candidate=0, scope=directory, grid=grid, require_sample=True):
                _wav(path, number)
            entry = journal.payload['outputs'][-1]
            refs[name] = {'run_id': run_id, 'artifact_id': entry['artifact_id']}
            paths[name] = path
            checkpoint_paths[name] = checkpoint.path
            blobs[name] = path.read_bytes()
        journal.finish()
        if mutate:
            unknown = output / 'samples' / 'unknown.wav'
            _wav(unknown, 240)
        index = write_artifact_index(output)
        if mutate:
            unknown_item = next(item for item in index['artifacts'] if item.get('name') == 'unknown.wav')
            refs['unknown'] = {'run_id': run_id, 'artifact_id': unknown_item['artifact_id']}
        for name, _, _, _, _ in specs:
            assert any(item.get('artifact_id') == refs[name]['artifact_id'] for item in index['artifacts'])
        registry.upsert({'run_id': run_id, 'project_name': 'demo', 'workflow_name': workflow,
                         'output_dir': str(output), 'status': 'completed', 'stage': 'completed',
                         'started_at': '2026-01-01T00:00:00Z'})
        if mutate:
            journal_path = output / 'eval.outputs.json'
            data = json.loads(journal_path.read_text(encoding='utf-8'))
            def rows(name: str):
                attempt = next(item for item in data['attempts'] if item['grid']['checkpoint_identity'] == 'declared-' + name)
                entry = next(item for item in data['outputs'] if item['lineage']['index'] == attempt['index'])
                return attempt, entry
            attempt, entry = rows('bool-seed')
            attempt['seed'] = True
            entry['lineage']['seed'] = True
            attempt['grid']['seed'] = True
            entry['lineage']['grid']['seed'] = True
            attempt, entry = rows('bad-checkpoint')
            attempt['grid']['checkpoint_path'] = ''
            entry['lineage']['grid']['checkpoint_path'] = ''
            attempt, entry = rows('bad-status')
            attempt['status'] = 'failed'
            entry['status'] = 'failed'
            attempt, entry = rows('bad-parent')
            entry['lineage']['seed'] = 99
            attempt, entry = rows('missing-revisions')
            for grid in (attempt['grid'], entry['lineage']['grid']):
                grid.pop('suite_revision')
                grid.pop('source_case_revision')
            journal_path.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')

    add_run('run-one', 'Mix:rock', [
        ('a', first_suite, 'same', 7, 'adapter'),
        ('b', first_suite, 'same', 7, 'adapter'),
        ('base', first_suite, 'same', 7, 'base'),
        ('wrong-prompt', first_suite, 'other', 7, 'adapter'),
        ('wrong-seed', first_suite, 'same', 8, 'adapter'),
        ('wrong-suite', changed_suite, 'same', 7, 'adapter'),
        ('bool-seed', first_suite, 'same', 7, 'adapter'),
        ('bad-checkpoint', first_suite, 'same', 7, 'adapter'),
        ('bad-status', first_suite, 'same', 7, 'adapter'),
        ('bad-parent', first_suite, 'same', 7, 'adapter'),
        ('missing-revisions', first_suite, 'same', 7, 'adapter'),
        ('big-a', first_suite, 'same', BIG_SEED, 'adapter'),
        ('big-b', first_suite, 'same', BIG_SEED, 'adapter'),
    ], mutate=True)
    add_run('run-two', 'Mix:jazz', [('foreign', first_suite, 'same', 7, 'adapter')])
    monkeypatch.setattr(api, 'get_trainer_manager', lambda root: SimpleNamespace(get_run=RunStore(root).get))
    return lambda: api.create_app(tmp_path, trusted_test_client=True), refs, paths, checkpoint_paths, blobs


def _create(client: TestClient, refs: list[dict[str, str]], **extra):
    return client.post('/api/reviews/paired', json={'candidates': refs, **extra})


def _assert_blind(value, refs, checkpoint_paths) -> None:
    text = json.dumps(value)
    for name in ('a', 'b'):
        assert refs[name]['run_id'] not in text
        assert refs[name]['artifact_id'] not in text
        assert str(checkpoint_paths[name]) not in text
        assert 'declared-' + name not in text


def test_invalid_axes_client_claims_and_stale_cached_lineage_are_rejected(paired_environment, tmp_path: Path) -> None:
    app, refs, _, _, _ = paired_environment
    with TestClient(app(), base_url='http://127.0.0.1') as client:
        for name in ('wrong-prompt', 'wrong-seed', 'wrong-suite', 'unknown', 'bool-seed',
                     'bad-checkpoint', 'bad-status', 'bad-parent', 'missing-revisions'):
            response = _create(client, [refs['a'], refs[name]])
            assert response.status_code == 400, (name, response.status_code, response.text)
        assert _create(client, [refs['a'], refs['a']]).status_code == 400
        assert _create(client, [refs['a']]).status_code == 400
        assert _create(client, [refs['a'], refs['b'], refs['base']]).status_code == 400
        assert _create(client, [refs['a'], refs['b']], seed=7).status_code == 400
        assert _create(client, [{**refs['a'], 'checkpoint_path': '/forged'}, refs['b']]).status_code == 400
        assert _create(client, [refs['a'], refs['b']], prompt_id='forged').status_code == 400
    store = ReviewStore(tmp_path)
    with sqlite3.connect(store.path) as db:
        assert db.execute('SELECT COUNT(*) FROM blind_assignments').fetchone()[0] == 0


def test_decisions_restore_by_scope_and_reveal_without_media(paired_environment, tmp_path: Path) -> None:
    app, refs, paths, checkpoints, blobs = paired_environment
    identifier = 'b-' + '1' * 32
    with TestClient(app(), base_url='http://127.0.0.1') as client:
        response = _create(client, [refs['a'], refs['b']], assignment_id=identifier)
        assert response.status_code == 200
        assignment = response.json()
        assert assignment['mode'] == 'paired' and assignment['common_axes']['prompt_id'] == 'same'
        assert assignment['common_axes']['seed'] == '7' and not assignment['revealed']
        _assert_blind(assignment, refs, checkpoints)
        repeated = _create(client, [refs['b'], refs['a']], assignment_id=identifier)
        assert repeated.status_code == 200 and repeated.json() == assignment
        assert _create(client, [refs['a'], refs['base']], assignment_id=identifier).status_code == 409
        assert client.post('/api/reviews/blind', json={'assignment_id': identifier, 'candidates': [refs['a'], refs['b']]}).status_code == 409
        by_blob = {}
        for item in assignment['labels']:
            media = client.get(item['content_url'])
            assert media.status_code == 200
            assert 'blind.wav' in media.headers['content-disposition']
            assert 'etag' not in media.headers and 'last-modified' not in media.headers
            assert str(checkpoints['a']) not in str(media.headers)
            by_blob[media.content] = item['label']
        label_a, label_b = by_blob[blobs['a']], by_blob[blobs['b']]
        first = client.post(f'/api/reviews/blind/{identifier}/decision', json={'label': label_b, 'expected_version': 1})
        assert first.status_code == 200
        second = client.post(f'/api/reviews/blind/{identifier}/decision', json={'label': label_a, 'expected_version': 2})
        assert second.status_code == 200
        blind_record = second.json()['decision_record']
        assert blind_record['visibility'] == 'blind' and blind_record['status'] == 'selected'
        assert blind_record['candidates'] is None and blind_record['chosen_ref'] is None and blind_record['chosen_checkpoint'] is None
        _assert_blind(second.json(), refs, checkpoints)
        history_before = client.get(f'/api/reviews/blind/{identifier}/history').json()
        _assert_blind(history_before, refs, checkpoints)
        assert [event['event_type'] for event in history_before['events']] == ['created', 'decision', 'decision']
        conflict = client.post(f'/api/reviews/blind/{identifier}/reveal', json={'expected_version': 1})
        assert conflict.status_code == 409 and conflict.json()['current_version'] == 3
        assert client.get(f'/api/reviews/blind/{identifier}/history').json() == history_before
        found = client.post('/api/reviews/paired/latest', json={'workflow': 'Mix:rock'}).json()
        assert found['latest_assignment']['assignment_id'] == identifier
        assert found['latest_decision']['decision_id'] == blind_record['decision_id']
        _assert_blind(found, refs, checkpoints)
    full_history = ReviewStore(tmp_path).blind_history(identifier)
    original_records = [event['decision_record'] for event in full_history['events'] if event['event_type'] == 'decision']
    assert original_records[0]['chosen_ref'] == refs['b']
    assert original_records[1]['chosen_checkpoint']['path'] == str(checkpoints['a'])
    paths['a'].unlink()
    paths['b'].unlink()
    with TestClient(app(), base_url='http://127.0.0.1') as fresh:
        found = fresh.post('/api/reviews/paired/latest', json={'workflow': 'Mix:rock'}).json()
        assert found['latest_assignment']['assignment_id'] == identifier
        assert found['latest_decision']['visibility'] == 'blind'
        revealed = fresh.post(f'/api/reviews/blind/{identifier}/reveal', json={'expected_version': 3})
        assert revealed.status_code == 200
        record = revealed.json()['decision_record']
        assert record['visibility'] == 'revealed' and record['chosen_ref'] == refs['a']
        assert record['chosen_checkpoint']['kind'] == 'adapter'
        assert record['chosen_checkpoint']['identity'] == 'declared-a'
        assert record['chosen_checkpoint']['path'] == str(checkpoints['a'])
        assert record['scope']['checkpoint_attestation'] == 'not_performed'
        assert record['scope']['source_provenance'] == record['scope']['model_provenance'] == 'unknown'
        assert record['common_axes']['seed'] == '7'
        history = fresh.get(f'/api/reviews/blind/{identifier}/history').json()
        restored_records = [event['decision_record'] for event in history['events'] if event['event_type'] == 'decision']
        assert [{key: value for key, value in item.items() if key != 'visibility'} for item in restored_records] == original_records
        assert fresh.get(assignment['labels'][0]['content_url']).status_code == 404
        changed = fresh.post(f'/api/reviews/blind/{identifier}/decision', json={'label': label_b, 'expected_version': 4})
        assert changed.status_code == 200 and changed.json()['decision_record']['chosen_ref'] == refs['b']
        cleared = fresh.post(f'/api/reviews/blind/{identifier}/decision', json={'label': None, 'expected_version': 5})
        assert cleared.status_code == 200 and cleared.json()['decision_record']['status'] == 'cleared'
        assert cleared.json()['decision_record']['chosen_checkpoint'] is None
    with TestClient(app(), base_url='http://127.0.0.1') as restored:
        latest = restored.post('/api/reviews/paired/latest', json={'workflow': 'Mix:rock'}).json()
        assert latest['latest_decision']['status'] == 'cleared'
        history = restored.get(f'/api/reviews/blind/{identifier}/history').json()
        decisions = [event['decision_record'] for event in history['events'] if event['event_type'] == 'decision']
        assert [item['decision_id'] for item in decisions[:2]] == [item['decision_id'] for item in original_records]
        assert len(decisions) == 4


def test_base_choice_is_not_the_traced_adapter(paired_environment) -> None:
    app, refs, _, checkpoints, blobs = paired_environment
    with TestClient(app(), base_url='http://127.0.0.1') as client:
        response = _create(client, [refs['a'], refs['base']])
        assert response.status_code == 200
        assignment = response.json()
        identifier = assignment['assignment_id']
        labels = {client.get(item['content_url']).content: item['label'] for item in assignment['labels']}
        selected = client.post(f'/api/reviews/blind/{identifier}/decision', json={'label': labels[blobs['base']], 'expected_version': 1})
        assert selected.status_code == 200 and selected.json()['decision_record']['chosen_checkpoint'] is None
        revealed = client.post(f'/api/reviews/blind/{identifier}/reveal', json={'expected_version': 2}).json()
        checkpoint = revealed['decision_record']['chosen_checkpoint']
        assert checkpoint == {'kind': 'base', 'identity': 'declared-base', 'path': None, 'step': None, 'label': None}
        assert checkpoint['identity'] != 'declared-base' + '-adapter'
        assert str(checkpoints['base']) not in json.dumps(checkpoint)


def test_large_seed_is_decimal_text_on_all_paired_views(paired_environment) -> None:
    app, refs, _, _, _ = paired_environment
    with TestClient(app(), base_url='http://127.0.0.1') as client:
        response = _create(client, [refs['big-a'], refs['big-b']])
        assert response.status_code == 200
        assignment = response.json()
        assert assignment['common_axes']['seed'] == str(BIG_SEED)
        identifier = assignment['assignment_id']
        label = assignment['labels'][0]['label']
        decision = client.post(f'/api/reviews/blind/{identifier}/decision', json={'label': label, 'expected_version': 1}).json()
        assert decision['decision_record']['common_axes']['seed'] == str(BIG_SEED)
        revealed = client.post(f'/api/reviews/blind/{identifier}/reveal', json={'expected_version': 2}).json()
        assert revealed['decision_record']['common_axes']['seed'] == str(BIG_SEED)
        assert isinstance(revealed['decision_record']['common_axes']['seed'], str)


def test_discovery_uses_each_recorded_workflow_and_latest_decision_is_independent(paired_environment) -> None:
    app, refs, _, _, _ = paired_environment
    with TestClient(app(), base_url='http://127.0.0.1') as client:
        cross = _create(client, [refs['a'], refs['foreign']]).json()
        identifier = cross['assignment_id']
        label = cross['labels'][0]['label']
        assert client.post(f'/api/reviews/blind/{identifier}/decision', json={'label': label, 'expected_version': 1}).status_code == 200
        newer = _create(client, [refs['a'], refs['b']]).json()
    with TestClient(app(), base_url='http://127.0.0.1') as fresh:
        rock = fresh.post('/api/reviews/paired/latest', json={'workflow': 'Mix:rock'}).json()
        jazz = fresh.post('/api/reviews/paired/latest', json={'workflow': 'Mix:jazz'}).json()
        assert rock['latest_assignment']['assignment_id'] == newer['assignment_id']
        assert rock['latest_decision']['assignment_id'] == identifier
        assert jazz['latest_assignment']['assignment_id'] == identifier
        assert jazz['latest_decision']['assignment_id'] == identifier
        assert 'Mix:jazz' not in json.dumps(rock)
        empty = fresh.post('/api/reviews/paired/latest', json={'workflow': 'Mix:unused'}).json()
        assert empty['latest_assignment'] is None and empty['latest_decision'] is None


def test_version_one_migration_preserves_unpaired_history_without_backfill(tmp_path: Path) -> None:
    state = tmp_path / '.arrietty'
    state.mkdir()
    path = state / 'reviews.sqlite3'
    identifier = 'b-' + 'a' * 32
    label_a, label_b = 'l-' + 'a' * 32, 'l-' + 'b' * 32
    canonical = json.dumps([['run', 'sample-a'], ['run', 'sample-b']], separators=(',', ':'), ensure_ascii=True)
    with sqlite3.connect(path) as db:
        for name, statement in _TABLES.items():
            db.execute(statement)
            for operation in ('UPDATE', 'DELETE'):
                db.execute(f"CREATE TRIGGER {name}_no_{operation.lower()} BEFORE {operation} ON {name} BEGIN SELECT RAISE(ABORT, 'Review history is append-only'); END")
        db.execute("INSERT INTO rating_events VALUES ('run', 'sample-a', 'Mix:rock', 1, 4, 'legacy', 'time')")
        db.execute('INSERT INTO blind_assignments VALUES (?, ?, 1, ?)', (identifier, canonical, 'time'))
        db.execute('INSERT INTO blind_labels VALUES (?, 0, ?, ?, ?)', (identifier, label_a, 'run', 'sample-a'))
        db.execute('INSERT INTO blind_labels VALUES (?, 1, ?, ?, ?)', (identifier, label_b, 'run', 'sample-b'))
        db.execute("INSERT INTO blind_events VALUES (?, 1, 1, 'created', 0, NULL, NULL, ?)", (identifier, 'time'))
        db.execute("INSERT INTO blind_events VALUES (?, 2, 1, 'decision', 0, ?, 2, ?)", (identifier, label_a, 'time'))
        db.execute('PRAGMA user_version = 1')
    store = ReviewStore(tmp_path)
    assignment = store.get_assignment(identifier)
    assert 'paired_snapshot' not in assignment and assignment['choice_label'] == label_a
    assert all('decision_record' not in item for item in store.blind_history(identifier)['events'])
    assert store.query([('run', 'sample-a', 'Mix:rock')])['ratings'][0]['source'] == 'legacy'
    assert store.reveal(identifier, 2)['revealed']
    with sqlite3.connect(path) as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 3
        assert db.execute('SELECT COUNT(*) FROM paired_assignments').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM paired_decisions').fetchone()[0] == 0
