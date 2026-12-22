from __future__ import annotations

import copy
import hashlib
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from arrietty.config import ConfigError
from arrietty.data.operation_executor import DatasetOperationPlan
from arrietty.data.song_regions import RegionManifest
from arrietty.graph import load_graph_workflow, save_graph_workflow
from arrietty.graph_catalog_data import data_node_definitions
from arrietty.graph_shared import GRAPH_VERSION, ROLE_REGION_EDITOR
from arrietty.graph_validate import _normalize_edges


def make_wav(path: Path) -> None:
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes(8000 * 40 * 2))


def graph(root: Path) -> dict:
    manifest = RegionManifest.from_dict({
        'audio_ref': {'kind': 'audio', 'version': 1, 'path': 'source.wav'},
        'source_id': 'source-declared', 'parent_id': 'parent-declared',
        'parent_bounds': {'start_sec': '10', 'end_sec': '26'},
        'regions': [
            {'id': 'one', 'start_sec': '10.000000001', 'end_sec': '12.5'},
            {'id': 'two', 'start_sec': '18', 'end_sec': '24.000000001'},
        ],
    }, root, create_missing=True).to_dict()
    return {'version': GRAPH_VERSION, 'name': 'Regions', 'edges': [], 'nodes': [
        {'id': 'editor', 'type': 'song_regions_editor', 'params': {'song_regions': manifest}, 'position': {'x': 0, 'y': 0}},
    ]}


def test_workflow_storage_roundtrip_and_validation(tmp_path: Path) -> None:
    audio = tmp_path / 'source.wav'
    make_wav(audio)
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    source_graph = graph(tmp_path)
    saved = save_graph_workflow(source_graph, name='Two regions', project_root=tmp_path)
    reopened = load_graph_workflow(saved.slug, tmp_path)
    actual = reopened.graph['nodes'][0]['params']['song_regions']
    expected = source_graph['nodes'][0]['params']['song_regions']
    assert actual == expected
    assert [(r['start_ns'], r['end_ns']) for r in actual['regions']] == [(10_000_000_001, 12_500_000_000), (18_000_000_000, 24_000_000_001)]
    assert [r['region_id'] for r in actual['regions']] == ['one', 'two']
    assert all(r['source_id'] == 'source-declared' and r['parent_id'] == 'parent-declared' for r in actual['regions'])
    invalid = copy.deepcopy(source_graph)
    invalid['nodes'][0]['params']['song_regions']['regions'][0]['end_sec'] = '99'
    with pytest.raises(ConfigError):
        save_graph_workflow(invalid, name='Invalid', project_root=tmp_path)
    assert hashlib.sha256(audio.read_bytes()).hexdigest() == digest


def test_actual_api_save_and_reopen_after_app_restart(tmp_path: Path, monkeypatch) -> None:
    import arrietty.api as api
    import arrietty.contracts as contracts
    (tmp_path / 'web').mkdir()
    (tmp_path / 'web' / 'index.html').write_text('<div></div>', encoding='utf-8')
    make_wav(tmp_path / 'source.wav')
    before = hashlib.sha256((tmp_path / 'source.wav').read_bytes()).hexdigest()
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: SimpleNamespace())
    original = graph(tmp_path)
    with TestClient(api.create_app(tmp_path, trusted_test_client=True), base_url='http://127.0.0.1') as client:
        response = client.post('/api/graphs/workflows', json={'name': 'Regions restart', 'graph': original})
        assert response.status_code == 200, response.text
        slug = response.json()['slug']
    with TestClient(api.create_app(tmp_path, trusted_test_client=True), base_url='http://127.0.0.1') as client:
        reopened = client.get(f'/api/graphs/workflows/{slug}')
        assert reopened.status_code == 200, reopened.text
        assert reopened.json()['graph']['nodes'][0]['params']['song_regions'] == original['nodes'][0]['params']['song_regions']
    assert hashlib.sha256((tmp_path / 'source.wav').read_bytes()).hexdigest() == before


def test_editor_role_and_port_do_not_form_dataset_operation() -> None:
    definitions = data_node_definitions({'dataset_manifest': ''})
    editor = definitions['song_regions_editor']
    assert editor['role'] == ROLE_REGION_EDITOR
    assert editor['inputs'] == [] and editor['outputs'][0]['kind'] == 'region_manifest'
    nodes = {'editor': {'id': 'editor', 'type': 'song_regions_editor'}, 'filter': {'id': 'filter', 'type': 'dataset_filter'}}
    with pytest.raises(ConfigError, match='Port mismatch'):
        _normalize_edges([{'source': 'editor', 'source_port': 'region_manifest', 'target': 'filter', 'target_port': 'dataset_source'}], node_index=nodes, definitions=definitions)
    with pytest.raises(ConfigError, match='Unsupported dataset operation'):
        DatasetOperationPlan.from_legacy([{'type': 'song_regions_editor', 'params': {}}])
