from __future__ import annotations

import json
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.testclient import TestClient

from arrietty.api_metrics_lineage import build_metrics_lineage_routes
from arrietty.server_security import LocalOnlyMiddleware
from arrietty.training.artifact_index import write_artifact_index
from arrietty.training.events import RunEvent
from arrietty.training.metrics_lineage_store import MetricsLineageStore


class _Manager:
    def __init__(self, records: dict[str, dict]):
        self.records = records

    def get_run(self, run_id: str):
        return self.records.get(run_id)


def _client(project: Path, records: dict[str, dict]) -> TestClient:
    def checked(raw: object) -> Path:
        path = Path(str(raw)).resolve()
        path.relative_to(project.resolve())
        return path

    app = Starlette(routes=build_metrics_lineage_routes(project, _Manager(records), checked),
                    middleware=[Middleware(LocalOnlyMiddleware, trusted_test_client=True)])
    return TestClient(app)


def _fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    project = tmp_path / 'project'
    run = project / 'output' / 'known'
    run.mkdir(parents=True)
    (run / 'run.json').write_text(json.dumps({'run_id': 'known', 'output_dir': str(run),
                                               'stage': 'training', 'status': 'running'}), encoding='utf-8')
    (run / 'config.resolved.yaml').write_text('trainer: {}\n', encoding='utf-8')
    sample = run / 'samples' / 'sample.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'RIFF')
    index = write_artifact_index(run)
    identifier = next(item['artifact_id'] for item in index['artifacts'] if item['kind'] == 'sample')
    events = [
        RunEvent(index=0, timestamp='t', level='info', kind='metric', message='Step 17/100',
                 payload={'loss': 0.25}).to_dict(),
        RunEvent(index=1, timestamp='t', level='info', kind='sample', message='sample',
                 payload={'artifact_id': identifier, 'step': 17}).to_dict(),
    ]
    (run / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    return project, run, identifier


def test_builder_scopes_known_runs_rejects_cross_origin_and_keeps_sources(tmp_path: Path) -> None:
    project, run, identifier = _fixture(tmp_path)
    records = {'known': {'run_id': 'known', 'output_dir': str(run)}}
    originals = {name: (run / name).read_bytes() for name in
                 ('run.json', 'events.jsonl', 'artifacts.json', 'config.resolved.yaml')}
    with _client(project, records) as client:
        denied = client.get('/api/runs/known/metrics-lineage', headers={'Origin': 'https://evil.example'})
        assert denied.status_code == 403
        assert not (run / '.metrics-lineage').exists()
        assert client.get('/api/runs/unknown/metrics-lineage').status_code == 404
        response = client.get('/api/runs/known/metrics-lineage?path=/etc/passwd')
        assert response.status_code == 200
        assert response.headers['cache-control'] == 'no-store'
        page = response.json()
        assert page['schema'] == 'arrietty-metrics-lineage/1'
        assert page['run_ref']['run_id'] == 'known'
        assert page['steps'][0]['step'] == 17
        assert page['samples'][0]['sample_key']['artifact_id'] == identifier
        assert page['links'][0]['sample_key']['artifact_id'] == identifier
        assert client.get('/api/runs/known/metrics-lineage?limit=501').status_code == 400
        assert client.get('/api/runs/known/metrics-lineage?metrics_cursor=1').status_code == 400
    assert all((run / name).read_bytes() == data for name, data in originals.items())


def test_output_scope_and_symlinked_run_directory_are_rejected(tmp_path: Path) -> None:
    project, run, _ = _fixture(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    link = project / 'output' / 'alias'
    try:
        link.symlink_to(run, target_is_directory=True)
    except OSError:
        link = None
    records = {
        'escaped': {'run_id': 'escaped', 'output_dir': str(outside)},
        'wrong': {'run_id': 'different', 'output_dir': str(run)},
        'missing': {'run_id': 'missing', 'output_dir': str(project / 'output' / 'absent')},
    }
    if link is not None:
        records['alias'] = {'run_id': 'alias', 'output_dir': str(link)}
    with _client(project, records) as client:
        assert client.get('/api/runs/escaped/metrics-lineage').status_code == 403
        assert client.get('/api/runs/wrong/metrics-lineage').status_code == 404
        assert client.get('/api/runs/missing/metrics-lineage').status_code == 404
        if link is not None:
            assert client.get('/api/runs/alias/metrics-lineage').status_code == 403
    assert not (outside / '.metrics-lineage').exists()


def test_api_cursor_revision_and_identity_mismatch(tmp_path: Path) -> None:
    project, run, _ = _fixture(tmp_path)
    records = {'known': {'run_id': 'known', 'output_dir': str(run)}}
    with _client(project, records) as client:
        first = client.get('/api/runs/known/metrics-lineage?limit=1').json()
        revision = first['revision']
        with (run / 'events.jsonl').open('a', encoding='utf-8') as handle:
            event = RunEvent(index=2, timestamp='t', level='info', kind='metric',
                             message='Step 18/100', payload={'loss': 0.2})
            handle.write(json.dumps(event.to_dict()) + '\n')
        stale = client.get(f'/api/runs/known/metrics-lineage?metrics_cursor=1&revision={revision}')
        assert stale.status_code == 409
        stale_body = stale.json()
        assert set(stale_body) == {'code', 'message', 'hint', 'current_revision'}
        assert stale_body['code'] == 'stale_revision'
        assert isinstance(stale_body['message'], str) and stale_body['message']
        assert stale_body['hint'] == 'Reload the metrics and retry.'
        assert stale_body['current_revision'] > revision
        (run / 'run.json').write_text(json.dumps({'run_id': 'someone-else', 'output_dir': str(run)}),
                                      encoding='utf-8')
        mismatched = client.get('/api/runs/known/metrics-lineage').json()
        assert mismatched['state'] == 'incomplete'
        assert mismatched['steps'] == [] and mismatched['samples'] == []
        assert 'run_identity_mismatch' in {item['code'] for item in mismatched['diagnostics']}


def test_api_cache_is_bound_to_manager_identity_for_unchanged_evidence(tmp_path: Path) -> None:
    project, run, identifier = _fixture(tmp_path)
    extra = [
        RunEvent(index=2, timestamp='t', level='info', kind='parameter_version', message='',
                 payload={'parameter_version': 11, 'config': {'lr': 0.01}}).to_dict(),
        RunEvent(index=3, timestamp='t', level='info', kind='metric', message='Step 23/100',
                 payload={'loss': 0.2, 'stage': 'training', 'parameter_version': 11}).to_dict(),
    ]
    with (run / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(''.join(json.dumps(event) + '\n' for event in extra))
    records = {
        'known': {'run_id': 'known', 'output_dir': str(run)},
        'identityB': {'run_id': 'identityB', 'output_dir': str(run)},
    }
    names = ('run.json', 'events.jsonl', 'artifacts.json', 'config.resolved.yaml')
    originals = {name: (run / name).read_bytes() for name in names}
    categories = ('metrics', 'steps', 'stages', 'parameter_versions', 'samples', 'links')
    with _client(project, records) as client:
        first_response = client.get('/api/runs/known/metrics-lineage')
        assert first_response.status_code == 200
        first = first_response.json()
        assert first['metrics'][-1]['step'] == 23
        assert first['samples'][0]['sample_key'] == {'run_id': 'known', 'artifact_id': identifier}
        assert any(item['type'] == 'file_observation' for item in first['parameter_versions'])
        assert any(item.get('version') == 11 for item in first['parameter_versions'])
        response = client.get('/api/runs/identityB/metrics-lineage')
        assert response.status_code == 200
        other = response.json()
        assert other['schema'] == first['schema'] and other['run_ref']['run_id'] == 'identityB'
        mismatch = next(item for item in other['diagnostics']
                        if item['code'] == 'run_identity_mismatch' and item['source'] == 'run.json')
        assert mismatch['expected_run_id'] == 'identityB' and mismatch['actual_run_id'] == 'known'
        assert other['state'] == 'incomplete' and other['revision'] > first['revision']
        assert all(other[name] == [] and other['counts'][name] == 0 for name in categories)
        reopened = client.get('/api/runs/known/metrics-lineage').json()
        assert reopened['revision'] > other['revision']
        assert all(reopened[name] == first[name] for name in categories)
    assert all((run / name).read_bytes() == data for name, data in originals.items())


def test_api_reopen_exposes_same_per_record_coverage_as_store(tmp_path: Path) -> None:
    project, run, identifier = _fixture(tmp_path)
    events = [
        RunEvent(index=0, timestamp='t', level='info', kind='parameter_version', message='',
                 payload={'parameter_version': 9, 'config': {'lr': 0.01}}).to_dict(),
        RunEvent(index=1, timestamp='t', level='info', kind='metric', message='Step 21/50',
                 payload={'loss': 0.25, 'stage': 'training', 'parameter_version': 9}).to_dict(),
        RunEvent(index=2, timestamp='t', level='info', kind='metric', message='',
                 payload={'loss': 0.2}).to_dict(),
        RunEvent(index=3, timestamp='t', level='info', kind='sample', message='',
                 payload={'artifact_id': identifier, 'step': 21, 'stage': 'training',
                          'parameter_version': 9}).to_dict(),
        RunEvent(index=4, timestamp='t', level='info', kind='log', message='ordinary log', payload={}).to_dict(),
    ]
    path = run / 'events.jsonl'
    path.write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    original = path.read_bytes()
    records = {'known': {'run_id': 'known', 'output_dir': str(run)}}
    with _client(project, records) as client:
        response = client.get('/api/runs/known/metrics-lineage')
        assert response.status_code == 200
        page = response.json()
        assert page['schema'] == 'arrietty-metrics-lineage/1'
        assert page['metrics'][0]['step'] == 21 and page['metrics'][0]['field_coverage']['state'] == 'recorded'
        assert page['metrics'][1]['field_coverage']['required_missing'] == [
            'step', 'stage', 'parameter_version', 'parameter_snapshot_sha256']
        assert page['coverage']['events']['state'] == 'incomplete'
        assert page['coverage']['events']['incomplete_count'] == 1
        link = next(item for item in page['links'] if item['kind'] == 'sample_event')
        assert link['field_coverage']['state'] == 'recorded' and link['parameter_snapshot_sha256'] is not None
        assert page['samples'][0]['field_coverage']['fields']['sample_key'] == 'recorded'
        assert client.get('/api/runs/known/metrics-lineage').json() == page
        assert MetricsLineageStore(run, 'known').read_page() == page
    assert path.read_bytes() == original
