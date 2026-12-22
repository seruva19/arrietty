from __future__ import annotations

import builtins
import hashlib
import json
import sqlite3
import wave
from pathlib import Path

from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.contracts import discover_project_paths
from arrietty.training.artifact_index import _identity, write_artifact_index
from arrietty.training.evaluation_grid import GridCheckpoint, execute_grid
from arrietty.training.review_store import ReviewStore

PARAMS = {'group_by': ['checkpoint'], 'confidence_percent': 95, 'resamples': 200, 'seed': 7, 'min_samples': 5}


def fixture(tmp_path: Path, *, ratings: bool = True):
    project = tmp_path / 'project'
    root = project / 'output' / 'run-a'
    root.mkdir(parents=True)
    (root / 'run.json').write_text(json.dumps({'run_id': 'run-a', 'output_dir': str(root), 'status': 'completed', 'started_at': '2026-01-01T00:00:00Z'}), encoding='utf-8')
    suite = {'version': 1, 'suite_id': 'private-suite', 'cases': [{'id': 'private-prompt', 'style_prompt': 'secret prompt content', 'lyrics': 'private lyrics', 'seeds': [1, 2, 3, 4, 5, 6]}]}
    point = GridCheckpoint('secret-checkpoint-identity', project / 'private-weights', 10, 'private-label')
    events = []
    def render(request):
        path = request.output_dir / 'sample.wav'
        with wave.open(str(path), 'wb') as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(8000)
            handle.writeframes(bytes((request.seed, 0)) * 8)
        return [path]
    result = execute_grid(suite, [point], root / 'samples' / 'grid', render, on_event=lambda event: events.append(event.to_dict()))
    (root / 'events.jsonl').write_text(''.join(json.dumps({'index': index, 'kind': 'evaluation_grid', 'payload': event}) + '\n' for index, event in enumerate(events)), encoding='utf-8')
    write_artifact_index(root)
    manifest = json.loads(result.manifest_path.read_bytes())
    if ratings:
        store = ReviewStore(project)
        for case in manifest['cases'][:5]:
            relative = (result.generation_dir.relative_to(root) / case['files'][0]['relative_path']).as_posix()
            store.rate('run-a', _identity(relative), 'workflow', (case['seed'] - 1) % 5 + 1, 0)
    discover_project_paths(project).web.mkdir(parents=True, exist_ok=True)
    return project, root, result, create_app(project, trusted_test_client=True)


def request_payload(client: TestClient, result):
    evidence = client.get('/api/evaluation-coverage/evidence/run-a')
    assert evidence.status_code == 200, evidence.text
    item = next(item for item in evidence.json()['evaluations'] if item['execution_id'] == result.execution_id)
    return {'run_id': 'run-a', 'execution_id': result.execution_id, 'manifest_sha256': item['manifest_sha256'], 'params': PARAMS}


def test_real_managed_evidence_publication_download_and_byte_preservation(tmp_path: Path, monkeypatch) -> None:
    project, root, result, app = fixture(tmp_path)
    from arrietty.training.runtime import get_trainer_manager
    manager = get_trainer_manager(project)
    def forbidden(*args, **kwargs):
        raise AssertionError('coverage must not start a job')
    monkeypatch.setattr(manager, 'start_run', forbidden)
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {'torch', 'transformers', 'accelerate'}:
            raise AssertionError('model dependency imported: ' + name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    source_bytes = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    review_path = project / '.arrietty' / 'reviews.sqlite3'
    review_bytes = review_path.read_bytes()
    with TestClient(app) as client:
        assert 'run-a' in {item['run_id'] for item in client.get('/api/runs').json()}
        payload = request_payload(client, result)
        response = client.post('/api/evaluation-coverage', json=payload)
        assert response.status_code == 201, response.text
        publication = response.json()
        report = publication['report']
        assert report['coverage']['overall']['planned'] == report['coverage']['overall']['available'] == 6
        assert report['ratings']['counts']['rated_user'] == 5 and report['ratings']['counts']['absent'] == 1
        user = next(score for score in report['groups'][0]['scores'] if score['source'] == 'user')
        assert user['n'] == 5 and user['interval'] is not None
        downloaded = client.get(publication['report_url'])
        assert downloaded.status_code == 200 and downloaded.json() == report
        assert hashlib.sha256(downloaded.content).hexdigest() == publication['sha256']
        repeated = client.post('/api/evaluation-coverage', json=payload)
        assert repeated.status_code == 201 and repeated.json()['report_id'] == publication['report_id']
        assert client.get(publication['report_url']).content == downloaded.content
        text = downloaded.text
        assert 'secret prompt content' not in text and 'private lyrics' not in text
        assert 'secret-checkpoint-identity' not in text and str(project) not in text
    assert all(path.read_bytes() == data for path, data in source_bytes.items())
    assert review_path.read_bytes() == review_bytes


def test_errors_stale_manifest_missing_media_and_no_rating_store(tmp_path: Path) -> None:
    project, root, result, app = fixture(tmp_path, ratings=False)
    with TestClient(app) as client:
        payload = request_payload(client, result)
        assert client.get('/api/evaluation-coverage/evidence/run-a', headers={'Origin': 'https://evil.example'}).status_code == 403
        assert client.post('/api/evaluation-coverage', json=payload, headers={'Origin': 'https://evil.example'}).status_code == 403
        assert client.post('/api/evaluation-coverage', json={**payload, 'path': '/etc/passwd'}).status_code == 400
        assert client.post('/api/evaluation-coverage', json={**payload, 'run_id': '../escape'}).status_code == 400
        assert client.post('/api/evaluation-coverage', json={**payload, 'run_id': 'unknown'}).status_code == 404
        assert client.post('/api/evaluation-coverage', content='{}', headers={'Content-Type': 'text/plain'}).status_code == 415
        assert client.post('/api/evaluation-coverage', content='{"run_id":1,"run_id":2}', headers={'Content-Type': 'application/json'}).status_code == 400
        assert client.post('/api/evaluation-coverage', content='x' * 17000, headers={'Content-Type': 'application/json'}).status_code == 413
        assert client.get('/api/evaluation-coverage/not-a-digest/download').status_code == 404
        manifest = json.loads(result.manifest_path.read_bytes())
        sample = result.generation_dir / manifest['cases'][0]['files'][0]['relative_path']
        sample.unlink()
        response = client.post('/api/evaluation-coverage', json=payload)
        assert response.status_code == 201, response.text
        report = response.json()['report']
        assert report['coverage']['overall']['generated'] == 6
        assert report['coverage']['overall']['missing_now'] == 1
        assert report['coverage']['overall']['available'] == 5
        assert report['ratings']['store_state'] == 'absent'
        assert report['ratings']['counts']['absent'] == 5
        assert not (project / '.arrietty' / 'reviews.sqlite3').exists()
        before = client.get(response.json()['report_url']).content
        result.manifest_path.write_bytes(result.manifest_path.read_bytes() + b' ')
        assert client.post('/api/evaluation-coverage', json=payload).status_code == 409
        assert client.get(response.json()['report_url']).content == before


def test_unsafe_event_path_unsupported_store_and_report_tampering(tmp_path: Path) -> None:
    project, root, result, app = fixture(tmp_path)
    with TestClient(app) as client:
        payload = request_payload(client, result)
        response = client.post('/api/evaluation-coverage', json=payload)
        assert response.status_code == 201, response.text
        publication = response.json()
        path = project / 'output' / 'evaluation-coverage' / (publication['report_id'] + '.json')
        path.chmod(0o600)
        path.write_bytes(b'changed')
        assert client.get(publication['report_url']).status_code == 409
        review = project / '.arrietty' / 'reviews.sqlite3'
        with sqlite3.connect(review) as db:
            db.execute('PRAGMA user_version = 999')
        assert client.post('/api/evaluation-coverage', json=payload).status_code == 503
        lines = [json.loads(line) for line in (root / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        for line in lines:
            event = line['payload']
            if event['kind'] == 'execution':
                event['execution_dir'] = '/tmp/generation-' + result.execution_id
                event['manifest_path'] = event['execution_dir'] + '/manifest.json'
        (root / 'events.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines), encoding='utf-8')
        assert client.get('/api/evaluation-coverage/evidence/run-a').status_code == 403


def test_catalog_workflow_and_compiler_observer(tmp_path: Path, monkeypatch) -> None:
    project, _, _, app = fixture(tmp_path, ratings=False)
    from arrietty.graph_catalog import _node_type_catalog
    from arrietty.graph_shared import SINK_NODE_TYPES
    from arrietty.graph_templates import _template_graph
    from arrietty.training.runtime import get_trainer_manager
    node_type = next(item for item in _node_type_catalog(project) if item['type'] == 'evaluation_coverage_report')
    assert node_type['role'] == 'evaluation_coverage_observer'
    assert node_type['inputs'] == node_type['outputs'] == []
    assert 'evaluation_coverage_report' not in SINK_NODE_TYPES
    def forbidden(*args, **kwargs):
        raise AssertionError('compilation must not start a job')
    monkeypatch.setattr(get_trainer_manager(project), 'start_run', forbidden)
    graph = _template_graph(project, 'acestep')
    with TestClient(app) as client:
        baseline = client.post('/api/graphs/compile', json={'graph': graph, 'sink_node_id': 'trainer'})
        assert baseline.status_code == 200, baseline.text
        graph['nodes'].append({'id': 'coverage-1', 'type': 'evaluation_coverage_report', 'position': {'x': 0, 'y': 0},
                               'params': {'selected_run_id': 'run-a', 'selected_execution_id': '', 'group_by': '["prompt","checkpoint"]',
                                          'confidence_percent': 95, 'resamples': 200, 'seed': 7, 'min_samples': 5}})
        augmented = client.post('/api/graphs/compile', json={'graph': graph, 'sink_node_id': 'trainer'})
        assert augmented.status_code == 200, augmented.text
        assert augmented.json()['config'] == baseline.json()['config']
        assert augmented.json()['yaml'] == baseline.json()['yaml']
        saved = client.post('/api/graphs/workflows', json={'name': 'Coverage', 'graph': graph})
        assert saved.status_code == 200, saved.text
        loaded = client.get('/api/graphs/workflows/' + saved.json()['slug'])
        assert loaded.status_code == 200
        node = next(item for item in loaded.json()['graph']['nodes'] if item['id'] == 'coverage-1')
        assert node['params']['selected_run_id'] == 'run-a'
