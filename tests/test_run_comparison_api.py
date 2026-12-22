from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.contracts import discover_project_paths
from arrietty.training.artifact_index import write_artifact_index


def make_run(project: Path, run_id: str, steps: list[int], seed: int) -> Path:
    root = project / 'output' / run_id
    root.mkdir(parents=True)
    (root / 'run.json').write_text(json.dumps({'run_id': run_id, 'output_dir': str(root), 'status': 'completed', 'started_at': '2026-01-01T00:00:00Z'}), encoding='utf-8')
    (root / 'config.resolved.yaml').write_text('dataset:\n  manifest_csv: ' + run_id + '.csv\ntrainer:\n  learning_rate: 0.01\n', encoding='utf-8')
    sample = root / 'samples' / 'sample.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'RIFF')
    index = write_artifact_index(root)
    artifact = next(item['artifact_id'] for item in index['artifacts'] if item['kind'] == 'sample')
    events = [{'index': i, 'kind': 'metric', 'payload': {'step': step, 'metrics': {'loss': step / 100}}}
              for i, step in enumerate(steps)]
    events.append({'index': len(events), 'kind': 'sample',
                   'payload': {'artifact_id': artifact, 'prompt': 'recorded prompt', 'seed': seed, 'step': 30}})
    (root / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    return root


def app_fixture(tmp_path: Path):
    project = tmp_path / 'project'
    first = make_run(project, 'run-a', [10, 30], 7)
    second = make_run(project, 'run-b', [20, 30], 7)
    discover_project_paths(project).web.mkdir(parents=True, exist_ok=True)
    return project, first, second, create_app(project, trusted_test_client=True)


def test_real_app_selection_publication_scope_and_stale_revision(tmp_path: Path) -> None:
    project, first, second, app = app_fixture(tmp_path)
    with TestClient(app) as client:
        listed = client.get('/api/runs')
        assert listed.status_code == 200
        assert {'run-a', 'run-b'} <= {item['run_id'] for item in listed.json()}
        assert client.get('/api/run-comparisons/evidence/run-a', headers={'Origin': 'https://evil.example'}).status_code == 403
        revisions = {}
        for run_id in ('run-a', 'run-b'):
            response = client.get('/api/run-comparisons/evidence/' + run_id)
            assert response.status_code == 200
            revisions[run_id] = response.json()['revision']
        files = ('run.json', 'events.jsonl', 'artifacts.json', 'config.resolved.yaml', '.metrics-lineage/index.sqlite3')
        originals = {(root, name): (root / name).read_bytes() for root in (first, second) for name in files}
        payload = {'run_ids': ['run-a', 'run-b'], 'revisions': revisions}
        assert client.post('/api/run-comparisons', json=payload, headers={'Origin': 'https://evil.example'}).status_code == 403
        assert client.post('/api/run-comparisons', json={**payload, 'path': '/etc/passwd'}).status_code == 400
        assert client.post('/api/run-comparisons', json={'run_ids': ['run-a', '../run-b'], 'revisions': {'run-a': 1, '../run-b': 1}}).status_code == 400
        assert client.post('/api/run-comparisons', json={'run_ids': ['run-a', 'unknown'], 'revisions': {'run-a': 1, 'unknown': 1}}).status_code == 404
        response = client.post('/api/run-comparisons', json=payload)
        assert response.status_code == 201
        result = response.json()
        download = client.get(result['report_url'])
        assert download.status_code == 200 and download.json() == result['report']
        rows = {row['step']: row for row in result['report']['metrics']['rows'] if row['metric'] == 'loss'}
        assert rows[10]['runs']['run-b']['state'] == 'missing'
        assert rows[20]['runs']['run-a']['state'] == 'missing'
        assert any(row['state'] == 'matched' for row in result['report']['samples']['rows'])
        assert all((root / name).read_bytes() == data for (root, name), data in originals.items())
        before = download.content
        with (first / 'events.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'index': 3, 'kind': 'metric', 'payload': {'step': 40, 'loss': 0.2}}) + '\n')
        stale = client.post('/api/run-comparisons', json=payload)
        assert stale.status_code == 409
        assert client.get(result['report_url']).content == before
        assert client.get('/api/run-comparisons/not-a-digest/download').status_code == 404


def test_real_catalog_and_workflow_keep_observer_selection(tmp_path: Path) -> None:
    project, _, _, app = app_fixture(tmp_path)
    from arrietty.graph_catalog import _node_type_catalog
    from arrietty.graph_shared import SINK_NODE_TYPES

    definitions = _node_type_catalog(project)
    node_type = next(item for item in definitions if item['type'] == 'cross_run_comparison')
    assert node_type['title'] == 'Cross-run Comparison' and node_type['role'] == 'cross_run_observer'
    assert node_type['inputs'] == [] and node_type['outputs'] == []
    assert 'cross_run_comparison' not in SINK_NODE_TYPES
    selected = json.dumps(['run-a', 'run-b'])
    graph = {'version': 8, 'name': 'Comparison', 'nodes': [
        {'id': 'compare-1', 'type': 'cross_run_comparison', 'position': {'x': 0, 'y': 0},
         'params': {'selected_run_ids': selected}},
    ], 'edges': []}
    with TestClient(app) as client:
        saved = client.post('/api/graphs/workflows', json={'name': 'Comparison', 'graph': graph})
        assert saved.status_code == 200
        loaded = client.get('/api/graphs/workflows/' + saved.json()['slug'])
        assert loaded.status_code == 200
        node = next(item for item in loaded.json()['graph']['nodes'] if item['id'] == 'compare-1')
        assert json.loads(node['params']['selected_run_ids']) == ['run-a', 'run-b']


def test_real_backend_compile_is_unchanged_by_observer(tmp_path: Path, monkeypatch) -> None:
    from arrietty.graph_templates import _template_graph
    from arrietty.training.runtime import get_trainer_manager

    project, first, second, app = app_fixture(tmp_path)

    def no_job(*args, **kwargs):
        raise AssertionError('Compiling a graph must not start a job')

    monkeypatch.setattr(get_trainer_manager(project), 'start_run', no_job)
    graph = _template_graph(project, 'acestep')
    evidence_files = ('run.json', 'config.resolved.yaml', 'events.jsonl', 'artifacts.json', 'samples/sample.wav')
    originals = {(root, name): (root / name).read_bytes()
                 for root in (first, second) for name in evidence_files}

    with TestClient(app) as client:
        baseline_response = client.post(
            '/api/graphs/compile',
            json={'graph': graph, 'sink_node_id': 'trainer'},
        )
        assert baseline_response.status_code == 200, (
            f'Baseline compile failed ({baseline_response.status_code}): {baseline_response.text}'
        )
        baseline = baseline_response.json()
        graph['nodes'].append({
            'id': 'n19-compile-observer', 'type': 'cross_run_comparison',
            'position': {'x': 0, 'y': 0},
            'params': {'selected_run_ids': json.dumps(['run-a', 'run-b'])},
        })
        augmented_response = client.post(
            '/api/graphs/compile',
            json={'graph': graph, 'sink_node_id': 'trainer'},
        )
        assert augmented_response.status_code == 200, (
            f'Compile with observer failed ({augmented_response.status_code}): {augmented_response.text}'
        )
        augmented = augmented_response.json()
        assert isinstance(baseline['config'], dict)
        assert isinstance(baseline['yaml'], str)
        assert augmented['config'] == baseline['config']
        assert augmented['yaml'] == baseline['yaml']

    assert all((root / name).read_bytes() == data
               for (root, name), data in originals.items())


def test_actual_app_comparison_path_blocks_torch_and_job_start(tmp_path: Path) -> None:
    project = tmp_path / 'project'
    make_run(project, 'run-a', [10, 30], 7)
    make_run(project, 'run-b', [20, 30], 7)
    discover_project_paths(project).web.mkdir(parents=True, exist_ok=True)
    code = '''
import builtins, sys
from pathlib import Path
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'accelerate'}:
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from starlette.testclient import TestClient
from arrietty.api import create_app
from arrietty.training.runtime import get_trainer_manager
root = Path(sys.argv[1])
manager = get_trainer_manager(root)
def forbidden(*args, **kwargs): raise AssertionError('job started')
manager.start_run = forbidden
with TestClient(create_app(root, trusted_test_client=True)) as client:
    ids = ['run-a', 'run-b']
    revisions = {}
    for run_id in ids:
        response = client.get('/api/run-comparisons/evidence/' + run_id)
        assert response.status_code == 200, response.text
        revisions[run_id] = response.json()['revision']
    response = client.post('/api/run-comparisons', json={'run_ids': ids, 'revisions': revisions})
    assert response.status_code == 201, response.text
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.run([sys.executable, '-c', code, str(project)], env=env, check=True, capture_output=True, text=True)
