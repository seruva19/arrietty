from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from arrietty.training.artifact_index import build_artifact_index
from arrietty.training.review_store import ReviewStore
from arrietty.training.run_store import RunStore


@pytest.fixture
def package_api(tmp_path: Path, monkeypatch):
    import arrietty.api as api
    import arrietty.contracts as contracts

    (tmp_path / 'web').mkdir()
    (tmp_path / 'web' / 'index.html').write_text('<div id="root"></div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    registry = RunStore(tmp_path)
    train, evaluation = tmp_path / 'output' / 'train', tmp_path / 'output' / 'eval'
    checkpoint = train / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'actual-checkpoint')
    for root, name, data in ((train, 'other.wav', b'other'), (evaluation, 'chosen.wav', b'chosen'),
                             (evaluation, 'ignored.wav', b'ignored')):
        path = root / 'samples' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for run_id, root in (('train', train), ('eval', evaluation)):
        registry.upsert({'run_id': run_id, 'project_name': 'demo', 'workflow_name': 'Evaluation',
                         'output_dir': str(root), 'status': 'completed', 'stage': 'completed'})
    def item(root: Path, relative: str):
        return next(value for value in build_artifact_index(root)['artifacts'] if value['relative_path'] == relative)
    source = item(train, 'checkpoints/step-1')
    chosen = {'run_id': 'eval', 'artifact_id': item(evaluation, 'samples/chosen.wav')['artifact_id']}
    other = {'run_id': 'train', 'artifact_id': item(train, 'samples/other.wav')['artifact_id']}
    jobs = []
    manager = SimpleNamespace(get_run=registry.get, list_runs=registry.list,
                              start_run=lambda *args, **kwargs: jobs.append((args, kwargs)))
    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: manager)
    app = api.create_app(tmp_path, trusted_test_client=True)
    return app, registry, train, evaluation, source, chosen, other, jobs


def test_real_app_exports_indexes_and_downloads_cross_run_selection(package_api, tmp_path: Path) -> None:
    app, _, train, _, source, chosen, other, jobs = package_api
    store = ReviewStore(tmp_path)
    store.rate(chosen['run_id'], chosen['artifact_id'], 'Evaluation', 5, 0)
    store.mark_best('Evaluation', other['run_id'], other['artifact_id'], True, 0)
    assignment = store.create_assignment(None, [(chosen['run_id'], chosen['artifact_id']),
                                                 (other['run_id'], other['artifact_id'])])
    store.decide(assignment['assignment_id'], assignment['items'][0]['label'], 1)
    body = {'artifact_id': source['artifact_id'], 'package_name': 'release', 'workflow': 'Evaluation',
            'sample_refs': [chosen], 'license_note': 'User note'}
    with TestClient(app, base_url='http://127.0.0.1') as client:
        response = client.post('/api/runs/train/packages', json=body)
        assert response.status_code == 201, response.text
        result = response.json()
        assert result['source']['ref'] == {'run_id': 'train', 'artifact_id': source['artifact_id']}
        assert result['sample_refs'] == [chosen]
        download = client.get(result['package']['content_url'])
        assert download.status_code == 200
        assert hashlib.sha256(download.content).hexdigest() == result['package']['sha256']
        assert len(download.content) == result['package']['size_bytes']
        indexed = client.get('/api/runs/train/artifacts').json()['artifacts']
        assert any(item['artifact_id'] == result['package']['artifact_id'] and item['kind'] == 'package' for item in indexed)
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            assert archive.read('adapter/step-1/weights.pt') == b'actual-checkpoint'
            assert archive.read(manifest['samples'][0]['path']) == b'chosen'
            assert manifest['samples'][0]['ref'] == chosen
            assert manifest['review']['ratings'][0]['value'] == 5
            assert manifest['review']['best']['status'] == 'not_in_selection'
            text = archive.read('manifest.json').decode()
            assert other['artifact_id'] not in text
            assert assignment['assignment_id'] not in text
            assert str(tmp_path) not in text
            assert b'ignored' not in b''.join(archive.read(name) for name in archive.namelist() if not name.endswith('/'))
    assert (train / 'checkpoints' / 'step-1' / 'weights.pt').read_bytes() == b'actual-checkpoint'
    assert jobs == []


def test_malformed_requests_and_untrusted_paths_return_400_without_jobs(package_api, tmp_path: Path) -> None:
    app, registry, train, _, source, chosen, other, jobs = package_api
    body = {'artifact_id': source['artifact_id'], 'package_name': 'release', 'workflow': 'Evaluation', 'sample_refs': [chosen]}
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.mkdir()
    registry.upsert({'run_id': 'outside', 'project_name': 'demo', 'workflow_name': 'Evaluation',
                     'output_dir': str(outside), 'status': 'completed', 'stage': 'completed'})
    cases = [
        {},
        {**body, 'include_samples': True},
        {**body, 'path': str(outside)},
        {**body, 'artifact_id': other['artifact_id']},
        {**body, 'artifact_id': 'missing'},
        {**body, 'sample_refs': [chosen, chosen]},
        {**body, 'sample_refs': [{'run_id': 'train', 'artifact_id': source['artifact_id']}]},
        {**body, 'sample_refs': [{'run_id': 'missing', 'artifact_id': 'x'}]},
        {**body, 'sample_refs': [{'run_id': 'outside', 'artifact_id': 'x'}]},
        {**body, 'sample_refs': [{**chosen, 'path': str(outside)}]},
        {**body, 'sample_refs': 'all'},
        {**body, 'workflow': '/private/workflow'},
        {**body, 'license_note': '/private/license'},
    ]
    with TestClient(app, base_url='http://127.0.0.1') as client:
        for case in cases:
            response = client.post('/api/runs/train/packages', json=case)
            assert response.status_code == 400, (case, response.status_code, response.text)
    assert jobs == []
    assert not (train / 'packages').exists() or not list((train / 'packages').glob('*.zip'))


def test_stale_cached_index_cannot_supply_a_source_path(package_api, tmp_path: Path) -> None:
    app, _, train, _, _, chosen, _, jobs = package_api
    outside = tmp_path / 'secret.pt'
    outside.write_bytes(b'private')
    (train / 'artifacts.json').write_text(json.dumps({'version': 4, 'artifacts': [{
        'artifact_id': 'forged', 'kind': 'weights', 'relative_path': 'forged.pt', 'path': str(outside),
    }]}), encoding='utf-8')
    with TestClient(app, base_url='http://127.0.0.1') as client:
        response = client.post('/api/runs/train/packages', json={
            'artifact_id': 'forged', 'package_name': 'release', 'workflow': 'Evaluation', 'sample_refs': [chosen],
        })
        assert response.status_code == 400
    assert outside.read_bytes() == b'private' and jobs == []
