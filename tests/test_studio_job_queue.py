from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from starlette.testclient import TestClient

import arrietty.api as api
from arrietty.cli import build_parser
from arrietty.config import load_run_config
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training import runtime
from arrietty.training.job_queue import JobQueue, snapshot_command
from arrietty.training.runtime import TrainerManager


def graph_for(root: Path, name: str) -> dict:
    definitions = _node_type_map(root)
    graph = _inference_template_graph(root, 'musicgen', definitions)
    graph['name'] = name
    nodes = {node['id']: node for node in graph['nodes']}
    nodes['runtime']['params']['device'] = 'cpu'
    nodes['checkpoint-stack']['params'].update(selected_checkpoint_path=str(root / 'adapter'), selected_checkpoint_step=10)
    nodes['generation-prompt']['params'].update(
        {field['key']: field['default'] for field in definitions['generation_prompt']['fields'] if 'default' in field}
    )
    nodes['generation-prompt']['params'].update(lyrics='original lyrics', style_prompt='')
    target = next((node for node in graph['nodes'] if node['type'] == 'output_target'), None)
    if target is None:
        nodes['inference']['params']['workflow_output_dir'] = str(root / 'workflow-output')
    else:
        target['params']['output_dir'] = str(root / 'workflow-output')
    return graph


def wait_until(predicate, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        threading.Event().wait(0.02)
    raise AssertionError('condition was not met')


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / 'project with spaces'
    (root / 'web').mkdir(parents=True)
    (root / 'web' / 'index.html').write_text('studio', encoding='utf-8')
    manager = TrainerManager(root)
    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: manager)
    monkeypatch.setattr('arrietty.training.artifact_index.write_artifact_index', lambda *_args: None)
    entered: list[str] = []
    releases: dict[str, threading.Event] = {}
    active = [0, 0]
    lock = threading.Lock()

    def execute(self, managed):
        self._reserve(managed, runtime.load_run_config(managed.record.config_path))
        assert managed.record.scheduling['resource'] == 'cpu'
        name = managed.record.workflow_name
        with lock:
            active[0] += 1
            active[1] = max(active[1], active[0])
            entered.append(name)
        try:
            while not releases.setdefault(name, threading.Event()).wait(0.02):
                if managed.stop_event.is_set():
                    break
            managed.completion_ready = True
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(TrainerManager, '_execute_run_body', execute)
    app = api.create_app(root, trusted_test_client=True)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        try:
            yield root, manager, client, entered, releases, active
        finally:
            for event in releases.values():
                event.set()
            for managed in list(manager._runs.values()):
                if managed.thread:
                    managed.thread.join(timeout=10)


def enqueue(client: TestClient, graph: dict) -> dict:
    response = client.post('/api/job-queue', json={'graph': graph, 'sink_node_id': 'inference', 'workflow_id': 'draft:one'})
    assert response.status_code == 201, response.text
    return response.json()


def test_cpu_queue_reorders_cancels_and_restores_snapshot(studio):
    root, manager, client, entered, releases, active = studio
    first = enqueue(client, graph_for(root, 'first'))
    wait_until(lambda: entered == ['first'])
    original = graph_for(root, 'second')
    second = enqueue(client, original)
    third = enqueue(client, graph_for(root, 'third'))
    fourth = enqueue(client, graph_for(root, 'fourth'))
    original['name'] = 'edited after enqueue'
    next(node for node in original['nodes'] if node['id'] == 'generation-prompt')['params']['lyrics'] = 'edited lyrics'

    assert client.post(f"/api/job-queue/{fourth['id']}/move", json={'direction': 'up'}).status_code == 200
    assert client.post(f"/api/job-queue/{second['id']}/cancel").json()['status'] == 'cancelled'

    # A fresh app/manager view sees the saved queue and original immutable snapshot.
    reopened = api.create_app(root, trusted_test_client=True)
    with TestClient(reopened, base_url='http://127.0.0.1') as after_reload:
        jobs = after_reload.get('/api/job-queue').json()['jobs']
        assert next(job for job in jobs if job['id'] == second['id'])['name'] == 'second'
        snapshot = after_reload.get(f"/api/job-queue/{second['id']}/snapshot").json()
        config_path = Path(second['config_path'])
        assert snapshot['yaml'] == config_path.read_text(encoding='utf-8')
        assert yaml.safe_load(snapshot['yaml'])['eval']['lyrics'] == 'original lyrics'
        assert snapshot['command'] == snapshot_command(config_path, 'generate')
        parsed = build_parser().parse_args(['generate', '--config', str(config_path)])
        assert parsed.config == str(config_path)
        assert load_run_config(parsed.config).eval.lyrics == 'original lyrics'
        assert second['sink_node_id'] == 'inference'
        assert json.loads(Path(second['graph_path']).read_text(encoding='utf-8'))['name'] == 'second'
        assert after_reload.post(f"/api/job-queue/{first['id']}/cancel").json()['cancel_requested'] is True
        wait_until(lambda: entered == ['first', 'fourth'])
        assert active[1] == 1

    releases['fourth'].set()
    wait_until(lambda: entered == ['first', 'fourth', 'third'])
    releases['third'].set()
    wait_until(lambda: all(job['status'] in {'completed', 'cancelled'} for job in client.get('/api/job-queue').json()['jobs']))
    statuses = {job['id']: job['status'] for job in client.get('/api/job-queue').json()['jobs']}
    assert statuses == {first['id']: 'cancelled', second['id']: 'cancelled', third['id']: 'completed', fourth['id']: 'completed'}
    assert len(manager.list_runs()) == 3


def test_reload_recovers_dispatch_from_run_registry_and_waits(studio, monkeypatch):
    root, manager, client, entered, releases, _active = studio
    queue = JobQueue(root, manager)
    monkeypatch.setattr(queue, '_ensure_worker', lambda: None)
    graph = graph_for(root, 'existing')
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_storage import materialize_graph_run

    compiled = compile_graph_spec(graph, root)
    config_path, graph_path = materialize_graph_run(compiled, root)
    job = queue.enqueue(config_path=config_path, graph_path=graph_path, name='existing',
                        sink_node_id='inference', workflow_id=None, run_mode='generate')
    queue._update(job['id'], lambda item, _jobs: item.update(status='dispatching'))
    existing = manager.start_run(config_path, graph_path=graph_path, workflow_name='existing', sink_node_id='inference')
    wait_until(lambda: entered == ['existing'])
    fresh = JobQueue(root, manager)
    pending = enqueue(client, graph_for(root, 'after reload'))
    wait_until(lambda: next(item for item in fresh.list() if item['id'] == job['id'])['run_id'] == existing.run_id)
    assert entered == ['existing']
    releases['existing'].set()
    wait_until(lambda: entered == ['existing', 'after reload'])
    releases['after reload'].set()
    wait_until(lambda: next(item for item in fresh.list() if item['id'] == pending['id'])['status'] == 'completed')
    assert len(manager.list_runs()) == 2


def test_snapshot_integrity_and_preview_command(studio):
    root, _manager, client, entered, releases, _active = studio
    graph = graph_for(root, 'preview')
    response = client.post('/api/graphs/snapshot', json={'graph': graph, 'sink_node_id': 'inference'})
    assert response.status_code == 200, response.text
    preview = response.json()
    assert yaml.safe_load(preview['yaml'])['eval']['lyrics'] == 'original lyrics'
    assert 'arrietty generate --config ' in preview['command']
    assert client.post('/api/graphs/snapshot', json={'graph': graph, 'sink_node_id': 'not-a-sink'}).status_code == 400
    enqueue(client, graph_for(root, 'hold'))
    wait_until(lambda: entered == ['hold'])
    altered = enqueue(client, graph_for(root, 'altered'))
    Path(altered['config_path']).write_text('changed: true', encoding='utf-8')
    assert client.get(f"/api/job-queue/{altered['id']}/snapshot").status_code == 409
    releases['hold'].set()
    wait_until(lambda: next(item for item in client.get('/api/job-queue').json()['jobs'] if item['id'] == altered['id'])['status'] == 'failed')
    assert entered == ['hold']


def test_snapshot_selects_requested_sink_and_cli_loads_the_same_config(studio, monkeypatch):
    root, _manager, client, entered, releases, _active = studio
    graph = graph_for(root, 'branches')
    prompt = copy.deepcopy(next(node for node in graph['nodes'] if node['id'] == 'generation-prompt'))
    prompt['id'] = 'alternate-prompt'
    prompt['params']['lyrics'] = 'alternate lyrics'
    sink = copy.deepcopy(next(node for node in graph['nodes'] if node['id'] == 'inference'))
    sink['id'] = 'alternate-inference'
    graph['nodes'].extend([prompt, sink])
    for edge in list(graph['edges']):
        if edge['target'] == 'inference':
            clone = {**edge, 'target': sink['id']}
            if clone['source'] == 'generation-prompt':
                clone['source'] = prompt['id']
            graph['edges'].append(clone)

    response = client.post('/api/job-queue', json={
        'graph': graph, 'sink_node_id': 'alternate-inference', 'workflow_id': 'draft:branches',
    })
    assert response.status_code == 201, response.text
    job = response.json()
    preview = client.get(f"/api/job-queue/{job['id']}/snapshot").json()
    assert yaml.safe_load(preview['yaml'])['eval']['lyrics'] == 'alternate lyrics'
    assert job['sink_node_id'] == 'alternate-inference'
    assert preview['command'] == snapshot_command(Path(job['config_path']), 'generate')

    import arrietty.cli as cli

    captured = []

    class CLIManager:
        def start_run(self, config):
            captured.append(config)
            return SimpleNamespace(run_id='mock', output_dir=root / 'output')

        def iter_events(self, _run_id):
            return []

        def wait_for_run(self, _run_id):
            return {'status': 'completed', 'error': None}

    monkeypatch.setattr(cli, 'get_trainer_manager', lambda: CLIManager())
    args = build_parser().parse_args(['generate', '--config', job['config_path']])
    assert cli._dispatch(args) == 0
    assert captured[0].to_dict() == load_run_config(job['config_path']).to_dict()
    wait_until(lambda: entered == ['branches'])
    releases['branches'].set()
    wait_until(lambda: client.get('/api/job-queue').json()['jobs'][0]['status'] == 'completed')


def test_training_snapshot_command_uses_the_compiled_training_config(studio, monkeypatch):
    root, _manager, client, _entered, _releases, _active = studio
    graph = _template_graph(root, 'musicgen')
    response = client.post('/api/graphs/snapshot', json={'graph': graph, 'sink_node_id': 'trainer'})
    assert response.status_code == 200, response.text
    preview = response.json()
    path = Path(preview['config_path'])
    assert preview['yaml'] == path.read_text(encoding='utf-8')
    assert preview['command'] == snapshot_command(path, 'train')
    assert yaml.safe_load(preview['yaml'])['run_mode'] == 'train'

    import arrietty.cli as cli

    captured = []

    class CLIManager:
        def start_run(self, config_path):
            captured.append(Path(config_path))
            return SimpleNamespace(run_id='mock', output_dir=root / 'output')

        def iter_events(self, _run_id):
            return []

        def wait_for_run(self, _run_id):
            return {'status': 'completed', 'error': None}

    monkeypatch.setattr(cli, 'get_trainer_manager', lambda: CLIManager())
    assert cli._dispatch(build_parser().parse_args(['train', '--config', str(path)])) == 0
    assert captured == [path]
    assert load_run_config(captured[0]).trainer.backend == 'musicgen'


def test_unowned_run_does_not_report_cancelled_or_start_next_early(studio, monkeypatch):
    root, manager, client, entered, releases, _active = studio
    first = enqueue(client, graph_for(root, 'unowned'))
    wait_until(lambda: entered == ['unowned'])
    second = enqueue(client, graph_for(root, 'next'))
    monkeypatch.setattr(manager, 'stop_run', lambda _run_id: False)
    assert client.post(f"/api/job-queue/{first['id']}/cancel").status_code == 200

    def cancellation_message():
        return next(job for job in client.get('/api/job-queue').json()['jobs'] if job['id'] == first['id'])['cancel_error']

    wait_until(cancellation_message)
    assert entered == ['unowned']
    releases['unowned'].set()
    wait_until(lambda: entered == ['unowned', 'next'])
    assert next(job for job in client.get('/api/job-queue').json()['jobs'] if job['id'] == first['id'])['status'] == 'completed'
    releases['next'].set()
    wait_until(lambda: next(job for job in client.get('/api/job-queue').json()['jobs'] if job['id'] == second['id'])['status'] == 'completed')


def test_direct_cpu_launch_and_stop_remain_independent_of_queue(studio):
    root, manager, client, entered, releases, active = studio
    queued = enqueue(client, graph_for(root, 'queued'))
    wait_until(lambda: entered == ['queued'])
    response = client.post('/api/graphs/launch', json={'graph': graph_for(root, 'direct'), 'sink_node_id': 'inference'})
    assert response.status_code == 200, response.text
    run_id = response.json()['run_id']
    wait_until(lambda: entered == ['queued', 'direct'])
    assert active[1] == 2
    assert client.post(f'/api/runs/{run_id}/stop').status_code == 200
    wait_until(lambda: manager.get_run(run_id)['status'] == 'cancelled')
    assert next(job for job in client.get('/api/job-queue').json()['jobs'] if job['id'] == queued['id'])['status'] == 'running'
    releases['queued'].set()
    wait_until(lambda: client.get('/api/job-queue').json()['jobs'][0]['status'] == 'completed')


def test_corrupt_job_queue_recovers_gracefully_without_500(studio):
    root, _manager, client, _entered, _releases, _active = studio
    queue_file = root / 'output' / 'job-queue.json'
    queue_file.parent.mkdir(parents=True, exist_ok=True)
    queue_file.write_text('{not valid json!!!', encoding='utf-8')

    response = client.get('/api/job-queue')
    assert response.status_code == 200
    body = response.json()
    assert body['jobs'] == []
    assert 'warning' in body
    backups = list(queue_file.parent.glob('job-queue.corrupt-*.json'))
    assert len(backups) == 1
    assert not queue_file.exists()
