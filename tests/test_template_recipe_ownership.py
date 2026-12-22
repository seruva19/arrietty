from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_sink_select import select_graph_sink
from arrietty.graph_templates import (
    _hide_owned_template_recipe_fields,
    _inference_template_graph,
    _template_graph,
)
from arrietty.model_backends.registry import get_backend_module


OWNER_FIELDS = {
    'acestep': {
        'guidance': ('guidance_policy', ('cfg_ratio',)),
    },
    'songbloom': {
        'prompt': ('prompt_policy', ('prompt_seconds', 'random_crop')),
        'lyrics': ('lyrics_policy', ('lyric_processor', 'caption_fallback', 'metadata_fallback')),
        'sketch': ('sketch_policy', ('sketch_method', 'sketch_seed')),
        'loss': ('loss_policy', ('ar_loss_weight', 'nar_loss_weight')),
        'condition_dropout': ('dropout_policy', ('cfg_dropout', 'h_dropout')),
        'timestep': ('timestep_policy', ('timestep_sampler',)),
        'attribute_dropout': ('attribute_policy', ('lyrics_dropout', 'prompt_wav_dropout')),
    },
    'yue': {
        'schema': ('schema_policy', (
            'id_columns', 'codec_columns', 'vocals_codec_columns', 'instrumental_codec_columns',
            'duration_columns', 'msa_json_columns', 'msa_path_columns',
            'segmented_lyrics_json_columns', 'segmented_lyrics_path_columns', 'genres_columns',
            'tags_columns', 'language_columns', 'artist_columns', 'title_columns', 'caption_columns',
        )),
        'preprocess': ('preprocess_policy', (
            'tokenizer_model', 'mmap_dir', 'preprocess_mode', 'audio_prompt_modes',
            'audio_prompt_path', 'prompt_start_time', 'prompt_end_time', 'workers', 'partitions',
            'split_sentences', 'keep_newlines', 'append_eod', 'instruction',
            'instruction_dropout_rate', 'order', 'use_token_level_interleave',
            'keep_sequential_samples', 'audio_prompt_len', 'min_icl_song_duration_sec',
        )),
        'data': ('data_policy', (
            'data_cache_dir', 'data_split', 'sequence_length', 'train_iters',
            'reset_position_ids', 'reset_attention_mask', 'eod_mask_loss', 'enable_shuffle',
        )),
        'tracking': ('tracking_policy', ('model_cache_dir', 'use_wandb', 'wandb_project')),
    },
}

INFERENCE_TRAINING_ONLY = {
    'acestep': set(),
    'songbloom': {'ar_loss_weight', 'nar_loss_weight'},
    'yue': set(OWNER_FIELDS['yue']['schema'][1]) | {
        'data_split', 'train_iters', 'eod_mask_loss', 'enable_shuffle',
        'use_wandb', 'wandb_project',
    },
}

BACKENDS = ('acestep', 'songbloom', 'yue')
MODES = ('train', 'embedded', 'inference')


def _nodes(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {node['id']: node for node in graph['nodes']}


def _graph(root: Path, backend: str, mode: str) -> dict[str, Any]:
    graph = (
        _inference_template_graph(root, backend)
        if mode == 'inference' else _template_graph(root, backend)
    )
    if mode != 'train':
        nodes = _nodes(graph)
        if 'dataset-source' in nodes:
            nodes['dataset-source']['params']['manifest_csv'] = str(root / 'inference.csv')
        nodes['checkpoint-stack']['params'].update(
            selected_checkpoint_path=str(root / 'output' / 'checkpoint'),
            selected_checkpoint_step=1,
        )
    return graph


def _prune_zero_connection_nodes(graph: dict[str, Any]) -> None:
    connected = {
        node_id
        for edge in graph['edges']
        for node_id in (edge['source'], edge['target'])
    }
    graph['nodes'] = [node for node in graph['nodes'] if node['id'] in connected]


def _config(graph: dict[str, Any], root: Path, mode: str) -> dict[str, Any]:
    selected = deepcopy(graph)
    if mode == 'embedded':
        selected = select_graph_sink(selected, 'inference')
    elif mode == 'inference':
        _prune_zero_connection_nodes(selected)
    return compile_graph_spec(selected, project_root=root).config.to_dict()


def _value(config: dict[str, Any], backend: str, field: str) -> Any:
    return config['trainer' if backend == 'acestep' else backend][field]


def _owner(graph: dict[str, Any], sink: str, port: str) -> dict[str, Any]:
    edge = next(edge for edge in graph['edges']
                if edge['target'] == sink and edge['target_port'] == port)
    return _nodes(graph)[edge['source']]


def _native_inference_edges(module: Any, definitions: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    builder = getattr(module, 'build_inference_extra_edges', None)
    if callable(builder):
        return deepcopy(builder())
    inputs = {port['key'] for port in definitions[f'inference_{module.BACKEND}']['inputs']}
    return [
        {**edge, 'target': 'inference' if edge['target'] == 'trainer' else edge['target']}
        for edge in module.build_template_extra_edges()
        if edge['target'] != 'trainer' or edge['target_port'] in inputs
    ]


def _without_inference_ports(
    monkeypatch: Any, module: Any, definitions: dict[str, dict[str, Any]], ports: set[str],
) -> None:
    original = _native_inference_edges(module, definitions)
    remaining = [edge for edge in original
                 if not (edge['target'] == 'inference' and edge['target_port'] in ports)]
    monkeypatch.setattr(module, 'build_inference_extra_edges', lambda: deepcopy(remaining), raising=False)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mode', MODES)
def test_canonical_recipe_visibility_tracks_connected_owners(
    project_root: Path, backend: str, mode: str,
) -> None:
    graph = _graph(project_root, backend, mode)
    nodes = _nodes(graph)
    definitions = _node_type_map(project_root)
    recipe = nodes['recipe']
    recipe_fields = {field['key'] for field in definitions[recipe['type']]['fields']}
    sink = 'trainer' if mode == 'train' else 'inference'
    expected_hidden: set[str] = set()

    for port, (role, fields) in OWNER_FIELDS[backend].items():
        edge = next(edge for edge in graph['edges']
                    if edge['target'] == sink and edge['target_port'] == port)
        owner = nodes[edge['source']]
        definition = definitions[owner['type']]
        assert definition['backend'] == backend
        assert definition['role'] == role
        assert any(output['key'] == edge['source_port'] for output in definition['outputs'])
        duplicate = recipe_fields & set(fields)
        assert duplicate
        assert duplicate <= {field['key'] for field in definition['fields']}
        assert duplicate <= set(owner['params'])
        expected_hidden.update(duplicate)
        owner_hidden = set(owner.get('hidden_fields', []))
        if mode == 'inference':
            irrelevant = duplicate & INFERENCE_TRAINING_ONLY[backend]
            assert irrelevant <= owner_hidden
            assert (duplicate - irrelevant).isdisjoint(owner_hidden)
        else:
            assert duplicate.isdisjoint(owner_hidden)

    assert set(recipe.get('hidden_fields', [])) == expected_hidden
    assert (recipe_fields - expected_hidden).isdisjoint(recipe.get('hidden_fields', []))

    # Hidden presentation metadata must not change any compiled value.
    baseline = _config(graph, project_root, mode)
    unhidden = deepcopy(graph)
    _nodes(unhidden)['recipe'].pop('hidden_fields', None)
    for port in OWNER_FIELDS[backend]:
        _owner(unhidden, sink, port).pop('hidden_fields', None)
    assert _config(unhidden, project_root, mode) == baseline


@pytest.mark.parametrize('backend', BACKENDS)
def test_template_rules_do_not_modify_recipe_catalog(project_root: Path, backend: str) -> None:
    definitions = _node_type_map(project_root)
    recipe_type = f'{backend}_recipe'
    before = deepcopy(definitions[recipe_type])
    _template_graph(project_root, backend, definitions)
    _inference_template_graph(project_root, backend, definitions)
    assert definitions[recipe_type] == before


@pytest.mark.parametrize('mode', MODES)
def test_acestep_unique_recipe_dataset_json_remains_effective(project_root: Path, mode: str) -> None:
    graph = _graph(project_root, 'acestep', mode)
    recipe = _nodes(graph)['recipe']
    assert 'dataset_json' not in recipe.get('hidden_fields', [])
    path = (project_root / 'recipe-dataset.json').resolve()
    recipe['params']['dataset_json'] = str(path)
    assert _config(graph, project_root, mode)['dataset']['dataset_json'] == str(path)


def _exercise_precedence_and_fallback(
    root: Path, backend: str, mode: str, port: str, field: str,
    owner_value: Any, recipe_value: Any, owner_result: Any, recipe_result: Any,
) -> None:
    graph = _graph(root, backend, mode)
    sink = 'trainer' if mode == 'train' else 'inference'
    recipe = _nodes(graph)['recipe']
    owner = _owner(graph, sink, port)
    assert field in recipe.get('hidden_fields', [])
    assert field not in owner.get('hidden_fields', [])

    baseline = _config(graph, root, mode)
    initial_recipe = recipe['params'].get(field)
    shadow_value = owner_value if owner_value != initial_recipe else recipe_value
    assert shadow_value != initial_recipe
    recipe['params'][field] = shadow_value
    assert _config(graph, root, mode) == baseline

    owner['params'][field] = owner_value
    controlled = _config(graph, root, mode)
    assert _value(controlled, backend, field) == owner_result
    assert _value(controlled, backend, field) != _value(baseline, backend, field)
    recipe['params'][field] = recipe_value
    assert _config(graph, root, mode) == controlled

    graph['edges'] = [edge for edge in graph['edges']
                      if not (edge['target'] == sink and edge['target_port'] == port)]
    fallback = _config(graph, root, mode)
    assert _value(fallback, backend, field) == recipe_result
    assert _value(fallback, backend, field) != _value(controlled, backend, field)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize(
    ('backend', 'port', 'field', 'owner_value', 'recipe_value', 'owner_result', 'recipe_result'),
    [
        ('acestep', 'guidance', 'cfg_ratio', 0.4, 0.65, 0.4, 0.65),
        ('songbloom', 'prompt', 'random_crop', False, True, False, True),
        ('songbloom', 'lyrics', 'caption_fallback', False, True, False, True),
        ('songbloom', 'sketch', 'sketch_seed', 23, 29, 23, 29),
        ('yue', 'preprocess', 'prompt_start_time', 5.0, 7.0, 5.0, 7.0),
    ],
)
def test_consumed_policy_precedence_and_recipe_fallback_in_each_mode(
    project_root: Path, mode: str, backend: str, port: str, field: str,
    owner_value: Any, recipe_value: Any, owner_result: Any, recipe_result: Any,
) -> None:
    _exercise_precedence_and_fallback(
        project_root, backend, mode, port, field,
        owner_value, recipe_value, owner_result, recipe_result,
    )


@pytest.mark.parametrize(
    ('backend', 'port', 'field', 'owner_value', 'recipe_value', 'owner_result', 'recipe_result'),
    [
        ('songbloom', 'loss', 'ar_loss_weight', 0.75, 0.5, 0.75, 0.5),
        ('songbloom', 'condition_dropout', 'cfg_dropout', 0.2, 0.1, 0.2, 0.1),
        ('songbloom', 'attribute_dropout', 'lyrics_dropout', 0.2, 0.1, 0.2, 0.1),
        ('yue', 'schema', 'id_columns', 'owner_id', 'recipe_id', ['owner_id'], ['recipe_id']),
        ('yue', 'data', 'enable_shuffle', True, False, True, False),
        ('yue', 'tracking', 'wandb_project', 'owner-project', 'recipe-project', 'owner-project', 'recipe-project'),
    ],
)
def test_training_policy_precedence_and_recipe_fallback(
    project_root: Path, backend: str, port: str, field: str,
    owner_value: Any, recipe_value: Any, owner_result: Any, recipe_result: Any,
) -> None:
    _exercise_precedence_and_fallback(
        project_root, backend, 'train', port, field,
        owner_value, recipe_value, owner_result, recipe_result,
    )


PARTIAL_CASES = [
    ('acestep', 'guidance', 'cfg_ratio', 0.35, 0.15),
    ('songbloom', 'prompt', 'random_crop', False, True),
    ('yue', 'preprocess', 'prompt_start_time', 3.0, 0.0),
]


@pytest.mark.parametrize(('backend', 'port', 'field', 'recipe_value', 'owner_default'), PARTIAL_CASES)
def test_missing_training_owner_keeps_shared_fallback_visible(
    project_root: Path, monkeypatch: Any, backend: str, port: str, field: str,
    recipe_value: Any, owner_default: Any,
) -> None:
    module = get_backend_module(backend)
    definitions = _node_type_map(project_root)
    training = deepcopy(module.build_template_extra_edges())
    inference = _native_inference_edges(module, definitions)
    remaining = [edge for edge in training
                 if not (edge['target'] == 'trainer' and edge['target_port'] == port)]
    monkeypatch.setattr(module, 'build_template_extra_edges', lambda: deepcopy(remaining))
    monkeypatch.setattr(module, 'build_inference_extra_edges', lambda: deepcopy(inference), raising=False)

    graph = _graph(project_root, backend, 'embedded')
    recipe = _nodes(graph)['recipe']
    assert field not in recipe.get('hidden_fields', [])
    assert any(edge['target'] == 'inference' and edge['target_port'] == port for edge in graph['edges'])
    recipe['params'][field] = recipe_value
    assert _value(_config(graph, project_root, 'train'), backend, field) == recipe_value
    assert _value(_config(graph, project_root, 'embedded'), backend, field) == owner_default


@pytest.mark.parametrize(('backend', 'port', 'field', 'recipe_value', 'owner_default'), PARTIAL_CASES)
def test_shared_recipe_ignores_irrelevant_inference_but_keeps_live_fallback(
    project_root: Path, monkeypatch: Any, backend: str, port: str, field: str,
    recipe_value: Any, owner_default: Any,
) -> None:
    module = get_backend_module(backend)
    definitions = _node_type_map(project_root)
    extra = {'songbloom': {'loss'}, 'yue': {'schema', 'data', 'tracking'}}.get(backend, set())
    _without_inference_ports(monkeypatch, module, definitions, {port} | extra)
    graph = _graph(project_root, backend, 'embedded')
    nodes = _nodes(graph)
    recipe = nodes['recipe']
    hidden = set(recipe.get('hidden_fields', []))
    assert field not in hidden
    assert any(edge['target'] == 'trainer' and edge['target_port'] == port for edge in graph['edges'])
    assert not any(edge['target'] == 'inference' and edge['target_port'] == port for edge in graph['edges'])
    if backend == 'songbloom':
        assert 'ar_loss_weight' in hidden
        assert 'ar_loss_weight' not in nodes['loss'].get('hidden_fields', [])
    elif backend == 'yue':
        assert {'id_columns', 'train_iters', 'wandb_project'} <= hidden
        assert 'id_columns' not in nodes['schema'].get('hidden_fields', [])
        assert 'train_iters' not in nodes['data'].get('hidden_fields', [])
        assert 'wandb_project' not in nodes['tracking'].get('hidden_fields', [])
        assert 'sequence_length' not in hidden

    recipe['params'][field] = recipe_value
    assert _value(_config(graph, project_root, 'train'), backend, field) == owner_default
    assert _value(_config(graph, project_root, 'embedded'), backend, field) == recipe_value


@pytest.mark.parametrize(('backend', 'port', 'field', 'recipe_value', 'owner_default'), PARTIAL_CASES)
def test_inference_only_partial_wiring_preserves_consumed_fallback(
    project_root: Path, monkeypatch: Any, backend: str, port: str, field: str,
    recipe_value: Any, owner_default: Any,
) -> None:
    module = get_backend_module(backend)
    definitions = _node_type_map(project_root)
    extra = {'songbloom': {'loss'}, 'yue': {'schema', 'data', 'tracking'}}.get(backend, set())
    _without_inference_ports(monkeypatch, module, definitions, {port} | extra)
    graph = _graph(project_root, backend, 'inference')
    nodes = _nodes(graph)
    recipe = nodes['recipe']
    hidden = set(recipe.get('hidden_fields', []))
    assert field not in hidden
    if backend == 'songbloom':
        assert 'ar_loss_weight' in hidden
        assert 'ar_loss_weight' in nodes['loss'].get('hidden_fields', [])
    elif backend == 'yue':
        assert {'id_columns', 'train_iters', 'wandb_project'} <= hidden
        assert 'id_columns' in nodes['schema'].get('hidden_fields', [])
        assert 'train_iters' in nodes['data'].get('hidden_fields', [])
        assert 'wandb_project' in nodes['tracking'].get('hidden_fields', [])
        assert 'sequence_length' not in hidden

    before = _config(graph, project_root, 'inference')
    assert _value(before, backend, field) == owner_default
    recipe['params'][field] = recipe_value
    after = _config(graph, project_root, 'inference')
    assert _value(after, backend, field) == recipe_value
    assert _value(after, backend, field) != _value(before, backend, field)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mode', ('train', 'inference'))
def test_recipe_only_template_does_not_blanket_hide_fallbacks(
    project_root: Path, monkeypatch: Any, backend: str, mode: str,
) -> None:
    module = get_backend_module(backend)
    definitions = _node_type_map(project_root)
    ports = set(OWNER_FIELDS[backend])
    if mode == 'train':
        training = deepcopy(module.build_template_extra_edges())
        inference = _native_inference_edges(module, definitions)
        remaining = [edge for edge in training
                     if not (edge['target'] == 'trainer' and edge['target_port'] in ports)]
        monkeypatch.setattr(module, 'build_template_extra_edges', lambda: deepcopy(remaining))
        monkeypatch.setattr(module, 'build_inference_extra_edges', lambda: deepcopy(inference), raising=False)
    else:
        _without_inference_ports(monkeypatch, module, definitions, ports)

    graph = _graph(project_root, backend, mode)
    recipe = _nodes(graph)['recipe']
    recipe_fields = {field['key'] for field in definitions[recipe['type']]['fields']}
    duplicates = recipe_fields & {
        field for _, fields in OWNER_FIELDS[backend].values() for field in fields
    }
    hidden = set(recipe.get('hidden_fields', []))
    if mode == 'train':
        assert hidden.isdisjoint(duplicates)
    else:
        assert hidden & duplicates == duplicates & INFERENCE_TRAINING_ONLY[backend]
    assert duplicates - hidden


@pytest.mark.parametrize('problem', ('missing_param', 'wrong_output'))
def test_invalid_owner_does_not_hide_fallback_or_discard_existing_hidden_fields(
    project_root: Path, problem: str,
) -> None:
    graph = _template_graph(project_root, 'acestep')
    nodes = _nodes(graph)
    recipe = nodes['recipe']
    recipe['hidden_fields'] = ['dataset_json']
    if problem == 'missing_param':
        nodes['guidance']['params'].pop('cfg_ratio')
    else:
        for edge in graph['edges']:
            if edge['source'] == 'guidance' and edge['target_port'] == 'guidance':
                edge['source_port'] = 'not-an-output'
    _hide_owned_template_recipe_fields(graph, 'acestep', _node_type_map(project_root))
    assert recipe['hidden_fields'] == ['dataset_json']
