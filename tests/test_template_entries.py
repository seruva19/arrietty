from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import arrietty.graph_templates as templates
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_shared import GRAPH_VERSION
from arrietty.model_backends.registry import iter_backend_modules


def test_real_descriptors_match_full_entries_without_building_generated_graphs(tmp_path: Path, monkeypatch) -> None:
    definitions = _node_type_map(tmp_path)
    full = templates._graph_templates(tmp_path, definitions)

    def unexpected_builder(*_args, **_kwargs):
        raise AssertionError('Descriptor enumeration built a generated graph')

    with monkeypatch.context() as scoped:
        scoped.setattr(templates, '_template_graph', unexpected_builder)
        scoped.setattr(templates, '_inference_template_graph', unexpected_builder)
        descriptors = templates._template_descriptors(tmp_path, definitions)

    assert len(full) == len(descriptors) >= 787
    assert len({entry['id'] for entry in descriptors}) == len(descriptors)
    modules = list(iter_backend_modules())
    review_ids = {
        f'generated.{templates._id_token(str(module.BACKEND))}.inference-review' for module in modules
    }
    assert review_ids <= {entry['id'] for entry in descriptors}
    assert sum(entry['id'].endswith('.inference-review') for entry in descriptors) == len(modules)
    model_backends = {str(module.MODEL_NODE_TYPE): str(module.BACKEND) for module in modules}
    for descriptor, item in zip(descriptors, full):
        assert set(descriptor) == {'id', 'name', 'backend', 'mode', 'variant'}
        assert descriptor['name'] == item['name']
        graph = item['graph']
        model_nodes = [node for node in graph['nodes'] if node['type'] in model_backends]
        assert len(model_nodes) >= 1, item['name']
        model = next(
            (n for n in model_nodes if model_backends[n['type']] == descriptor['backend']),
            model_nodes[0],
        )
        assert descriptor['backend'] == model_backends[model['type']]
        assert descriptor['variant'] == templates._variant_text(model['params'].get('model_variant'))
        assert descriptor['mode'] == (
            'training' if any(node['id'] == 'trainer' for node in graph['nodes']) else 'inference'
        )

    preset_index = next(
        index for index, item in enumerate(full) if item['name'] == 'EzAudio S3 Inpainting Inference'
    )
    review_index = next(
        index for index, item in enumerate(full)
        if item['name'] == 'EzAudio S3 Inpainting Inference + Review'
    )
    assert descriptors[review_index]['mode'] == 'inference'
    for index in {0, 1, 2, preset_index, review_index, len(full) - 1}:
        detail = templates._template_by_id(tmp_path, descriptors[index]['id'], definitions)
        assert detail == {**descriptors[index], 'graph': full[index]['graph']}


def _fake_registry(tmp_path: Path, monkeypatch):
    presets = tmp_path / 'presets'
    directory = presets / 'demo'
    directory.mkdir(parents=True)
    module = SimpleNamespace(
        BACKEND='demo', GRAPH_NAME='Same', MODEL_NODE_TYPE='model_demo',
        TRAINER_NODE_TYPE='trainer_demo', TRAINING_SUPPORTED=True,
    )
    definitions = {'model_demo': {'fields': [{'key': 'model_variant', 'default': 'v1'}]}}
    monkeypatch.setattr(templates, 'iter_backend_modules', lambda: (module,))
    monkeypatch.setattr(templates, '_template_presets_root', lambda _root: presets)
    return directory, module, definitions


def _write_preset(path: Path, name: str = 'Same', *, training: bool = True) -> dict:
    sink = (
        {'id': 'trainer', 'type': 'trainer_demo', 'params': {}, 'position': {'x': 1, 'y': 0}}
        if training
        else {'id': 'inference', 'type': 'inference_demo', 'params': {}, 'position': {'x': 1, 'y': 0}}
    )
    graph = {
        'version': GRAPH_VERSION,
        'name': name,
        'nodes': [
            {'id': 'model', 'type': 'model_demo', 'params': {'model_variant': 'v1'}, 'position': {'x': 0, 'y': 0}},
            sink,
        ],
        'edges': [],
    }
    path.write_text(json.dumps(graph), encoding='utf-8')
    return graph


def test_ids_distinguish_defaults_and_presets_and_survive_display_renames(tmp_path: Path, monkeypatch) -> None:
    directory, module, definitions = _fake_registry(tmp_path, monkeypatch)
    first_path = directory / 'workflow-a.json'
    first_graph = _write_preset(first_path)
    _write_preset(directory / 'workflow-b.json', training=False)
    before = templates._template_descriptors(tmp_path, definitions)
    assert len(before) == 5
    assert len({entry['id'] for entry in before}) == 5
    assert sum(entry['name'] == 'Same' and entry['mode'] == 'training' and entry['variant'] == 'v1'
               for entry in before) == 1
    token = templates._id_token('demo')
    by_id = {entry['id']: entry for entry in before}
    assert by_id[f'preset.{token}.{templates._id_token("workflow-b.json")}']['mode'] == 'inference'
    assert by_id[f'generated.{token}.training']['name'] == 'Same Training'
    assert by_id[f'generated.{token}.inference']['name'] == 'Same Inference'
    review = by_id[f'generated.{token}.inference-review']
    assert review['name'] == 'Same Inference + Review' and review['mode'] == 'inference'

    module.GRAPH_NAME = 'Renamed default'
    first_graph['name'] = 'Renamed preset'
    first_path.write_text(json.dumps(first_graph), encoding='utf-8')
    after = templates._template_descriptors(tmp_path, definitions)
    assert [entry['id'] for entry in after] == [entry['id'] for entry in before]
    assert {'Renamed default Training', 'Renamed default Inference',
            'Renamed default Inference + Review', 'Renamed preset'} <= {entry['name'] for entry in after}


def test_lookup_reads_or_builds_only_the_selected_entry_and_never_decodes_a_path(tmp_path: Path, monkeypatch) -> None:
    directory, _module, definitions = _fake_registry(tmp_path, monkeypatch)
    first_path = directory / 'workflow-a.json'
    expected = _write_preset(first_path)
    _write_preset(directory / 'workflow-b.json')
    descriptors = templates._template_descriptors(tmp_path, definitions)
    selected_id = f'preset.{templates._id_token("demo")}.{templates._id_token("workflow-a.json")}'
    selected = next(entry for entry in descriptors if entry['id'] == selected_id)
    reads: list[Path] = []
    original_read = templates._read_template_preset

    def read(path: Path):
        reads.append(path)
        return original_read(path)

    monkeypatch.setattr(templates, '_read_template_preset', read)
    detail = templates._template_by_id(tmp_path, selected_id, definitions)
    assert detail == {**selected, 'graph': expected}
    assert reads == [first_path.resolve()]

    reads.clear()
    forged = f'preset.{templates._id_token("demo")}.{templates._id_token("../../secret.json")}'
    assert templates._template_by_id(tmp_path, forged, definitions) is None
    assert reads == []
    for malformed in ('', '../secret', 'preset.demo.bad!', 'generated.demo.other', 'x' * 1025):
        with pytest.raises(ValueError, match='Malformed template ID'):
            templates._template_by_id(tmp_path, malformed, definitions)
    assert reads == []

    builds: list[str] = []

    def build(_root, backend, _definitions):
        builds.append(backend)
        return expected

    def unexpected_inference(*_args, **_kwargs):
        raise AssertionError('Built the wrong template')

    monkeypatch.setattr(templates, '_template_graph', build)
    monkeypatch.setattr(templates, '_inference_template_graph', unexpected_inference)
    generated_id = f'generated.{templates._id_token("demo")}.training'
    assert templates._template_by_id(tmp_path, generated_id, definitions)['graph'] == expected
    assert builds == ['demo']
    assert reads == []

    inference_builds: list[tuple[str, bool]] = []

    def build_inference(_root, backend, _definitions, *, review=False):
        inference_builds.append((backend, review))
        return expected

    monkeypatch.setattr(templates, '_inference_template_graph', build_inference)
    review_id = f'generated.{templates._id_token("demo")}.inference-review'
    assert templates._template_by_id(tmp_path, review_id, definitions)['graph'] == expected
    inference_id = f'generated.{templates._id_token("demo")}.inference'
    assert templates._template_by_id(tmp_path, inference_id, definitions)['graph'] == expected
    assert inference_builds == [('demo', True), ('demo', False)]
    assert reads == []


def test_external_preset_symlink_is_not_read(tmp_path: Path, monkeypatch) -> None:
    directory, _module, definitions = _fake_registry(tmp_path, monkeypatch)
    _write_preset(directory / 'workflow-a.json')
    outside = tmp_path / 'secret.json'
    outside.write_text('not a graph', encoding='utf-8')
    link = directory / 'workflow-escape.json'
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip('Symlinks are unavailable on this filesystem')
    descriptors = templates._template_descriptors(tmp_path, definitions)
    forged = f'preset.{templates._id_token("demo")}.{templates._id_token(link.name)}'
    assert forged not in {item['id'] for item in descriptors}
    assert templates._template_by_id(tmp_path, forged, definitions) is None


def test_public_catalog_and_template_routes(tmp_path: Path, monkeypatch) -> None:
    import arrietty.api as api
    import arrietty.contracts as contracts
    import arrietty.graph as graph_module
    from starlette.testclient import TestClient

    (tmp_path / 'web').mkdir()
    (tmp_path / 'web' / 'index.html').write_text('<div>index</div>', encoding='utf-8')
    monkeypatch.setattr(contracts.sysconfig, 'get_path', lambda _name: str(tmp_path / 'missing-prefix'))
    monkeypatch.setattr(api, 'get_trainer_manager', lambda _root: SimpleNamespace())
    definitions = _node_type_map(tmp_path)
    monkeypatch.setattr(graph_module, '_node_type_map', lambda _root: definitions)
    monkeypatch.setattr(templates, '_node_type_map', lambda _root: definitions)
    saved_graph = {'version': GRAPH_VERSION, 'name': 'Saved', 'nodes': [], 'edges': []}
    monkeypatch.setattr(graph_module, 'list_saved_graph_workflows', lambda _root: [
        SimpleNamespace(to_dict=lambda: {'name': 'Saved', 'slug': 'saved', 'graph': saved_graph}),
    ])

    def unexpected_builder(*_args, **_kwargs):
        raise AssertionError('Public descriptor listing built a generated graph')

    app = api.create_app(tmp_path, trusted_test_client=True)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        with monkeypatch.context() as scoped:
            scoped.setattr(templates, '_template_graph', unexpected_builder)
            scoped.setattr(templates, '_inference_template_graph', unexpected_builder)
            response = client.get('/api/graphs/catalog')
        assert response.status_code == 200
        catalog = response.json()
        assert catalog['version'] == GRAPH_VERSION
        assert len(catalog['templates']) >= 787
        assert all(set(item) == {'id', 'name', 'backend', 'mode', 'variant'} for item in catalog['templates'])
        assert catalog['saved_workflows'] == [{'name': 'Saved', 'slug': 'saved'}]

        descriptor = catalog['templates'][0]
        detail = client.get('/api/graphs/templates/' + descriptor['id'])
        assert detail.status_code == 200
        body = detail.json()
        assert {key: value for key, value in body.items() if key != 'graph'} == descriptor
        assert body['graph']['version'] == GRAPH_VERSION

        review = next(item for item in catalog['templates'] if item['id'].endswith('.inference-review'))
        review_detail = client.get('/api/graphs/templates/' + review['id'])
        assert review_detail.status_code == 200
        review_body = review_detail.json()
        assert {key: value for key, value in review_body.items() if key != 'graph'} == review
        assert review['name'].endswith(' Inference + Review')
        assert review_body['graph']['name'] == review_body['name']

        missing = client.get('/api/graphs/templates/generated.bm9zdWNo.training')
        assert missing.status_code == 404
        assert missing.json() == {
            'code': 'not_found', 'message': 'Template not found.',
            'hint': 'Refresh the workflow library and try again.',
        }
        malformed = client.get('/api/graphs/templates/not-valid!')
        assert malformed.status_code == 400
        assert malformed.json() == {'code': 'invalid_request', 'message': 'Malformed template ID.', 'hint': None}
