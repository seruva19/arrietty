from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from arrietty.config import ConfigError, RunConfig


def _suite(suite_id: str = 'selected-suite', *, musicgen: bool = False) -> dict:
    cases = [
        {'id': 'p-a', 'style_prompt': 'warm strings', 'seeds': [12, 11]},
        {'id': 'p-b', 'style_prompt': 'bright piano', 'seeds': [14, 13]},
    ]
    if not musicgen:
        for case in cases:
            case.update(lyrics='words', duration_seconds=6, steps=8, cfg_strength=1.5)
    return {'version': 1, 'suite_id': suite_id, 'cases': cases, 'adapter_strengths': [1.0]}


def _training_graph(root: Path) -> dict:
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_templates import _template_graph

    return select_graph_sink(_template_graph(root, 'diffrhythm2'), 'trainer')


def _attach_evaluator_suite(graph: dict, payload: dict | None = None) -> None:
    graph['nodes'].append({
        'id': 'suite', 'type': 'prompt_suite', 'params': {'prompt_suite': payload or _suite()},
        'position': {'x': 1700, 'y': 900},
    })
    for edge in graph['edges']:
        if edge['target'] == 'checkpoint-audio-evaluator' and edge['target_port'] == 'plan':
            edge['source'] = 'suite'
            edge['source_port'] = 'plan'


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph['nodes'] if node['id'] == node_id)


def _preview(compiled) -> dict:
    return next(item['preview'] for item in compiled.diagnostics if item['code'] == 'prompt_suite_preview')


def test_registered_visible_node_uses_existing_plan_port(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_node_order import node_type_order
    from arrietty.graph_shared import ROLE_SAMPLE_PLAN

    definitions = _node_type_map(project_root)
    node = definitions['prompt_suite']
    assert not node.get('ui_hidden', False)
    assert node['role'] == ROLE_SAMPLE_PLAN
    assert node['outputs'] == [{'key': 'plan', 'label': 'sample plan', 'kind': 'sample_plan'}]
    assert node['fields'][0]['key'] == node['fields'][0]['kind'] == 'prompt_suite'
    assert 'prompt_suite' in node_type_order()
    evaluator_plan = next(port for port in definitions['evaluation_matrix']['inputs'] if port['key'] == 'plan')
    assert evaluator_plan['kind'] == 'sample_plan' and ROLE_SAMPLE_PLAN in evaluator_plan['allowed_source_roles']


def test_selected_evaluator_compiles_all_cases_and_exact_binding(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_graph(project_root)
    _attach_evaluator_suite(graph)
    _node(graph, 'sample-plan')['params']['prompt_id'] = 'unrelated-scalar'
    _node(graph, 'checkpoint-audio-evaluator')['params'].update(
        evaluate_saved_checkpoints=True, compare_base=True, compare_base_once=True, seeds_per_prompt=2,
    )
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.prompt_suite.suite_id == 'selected-suite'
    assert compiled.config.eval.prompt_id == '' and compiled.config.eval.style_prompt == ''
    assert compiled.config.eval.evaluate_saved_checkpoints is True
    assert compiled.config.eval.compare_base is True and compiled.config.eval.seeds_per_prompt == 2
    preview = _preview(compiled)
    assert preview['binding'] == {
        'mode': 'checkpoint_evaluator', 'trainer_node_id': 'trainer',
        'output_node_id': 'artifact-output', 'checkpoint_node_id': 'checkpoint-stack',
        'evaluator_node_id': 'checkpoint-audio-evaluator', 'plan_node_id': 'suite',
    }
    assert {(case['case_id'], case['seed']) for case in preview['cases']} == {
        ('p-a', 11), ('p-a', 12), ('p-b', 13), ('p-b', 14),
    }
    assert preview['budget']['cases_per_checkpoint'] == 4
    assert preview['budget']['checkpoint_count'] is None
    assert preview['budget']['planned_renders'] is None
    assert preview['legacy_seeds_per_prompt'] == 2
    assert preview['execution_available'] is True


def test_graph_save_load_yaml_and_eval_ref_roundtrip(project_root: Path, tmp_path: Path) -> None:
    from arrietty.artifact_contracts import EvalRef, eval_ref_from_config
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_storage import load_graph_workflow, save_graph_workflow

    graph = _training_graph(project_root)
    _attach_evaluator_suite(graph)
    original = deepcopy(_node(graph, 'suite')['params']['prompt_suite'])
    saved = save_graph_workflow(graph, name='suite workflow', project_root=tmp_path)
    loaded = load_graph_workflow(saved.slug, project_root=tmp_path)
    assert _node(loaded.graph, 'suite')['params']['prompt_suite'] == original
    imported = json.loads(json.dumps(loaded.graph))
    assert _node(imported, 'suite')['params']['prompt_suite'] == original
    first = compile_graph_spec(graph, project_root=project_root)
    restored = compile_graph_spec(imported, project_root=project_root)
    assert restored.config.eval.prompt_suite == first.config.eval.prompt_suite
    assert _preview(restored)['suite_revision'] == _preview(first)['suite_revision']
    yaml_config = RunConfig.from_dict(yaml.safe_load(restored.yaml_text), base_dir=project_root)
    assert yaml_config.eval.prompt_suite == restored.config.eval.prompt_suite
    assert yaml_config.eval.prompt_suite_base_dir == restored.config.eval.prompt_suite_base_dir
    ref = eval_ref_from_config(yaml_config.eval, eval_id='eval-1', model='base', model_revision='r1')
    replayed = EvalRef.from_json(ref.to_json()).to_eval_config()
    assert replayed.prompt_suite == yaml_config.eval.prompt_suite
    assert replayed.prompt_suite_base_dir == yaml_config.eval.prompt_suite_base_dir


def test_evaluator_scalar_plan_wins_over_other_sample_output_suite(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_graph(project_root)
    graph['nodes'].append({'id': 'other-suite', 'type': 'prompt_suite', 'params': {'prompt_suite': _suite('other')}})
    for edge in graph['edges']:
        if edge['target'] == 'sample-output' and edge['target_port'] == 'plan':
            edge['source'] = 'other-suite'
            edge['source_port'] = 'plan'
    _node(graph, 'sample-plan')['params']['prompt_id'] = 'selected-scalar'
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.prompt_suite is None
    assert compiled.config.eval.prompt_id == 'selected-scalar'
    assert not any(item['code'] == 'prompt_suite_preview' for item in compiled.diagnostics)
    assert 'prompt_suite' not in yaml.safe_load(compiled.yaml_text)['eval']


def _prefixed(graph: dict, prefix: str) -> tuple[dict, dict[str, str]]:
    graph = deepcopy(graph)
    ids = {node['id']: prefix + node['id'] for node in graph['nodes']}
    for node in graph['nodes']:
        node['id'] = ids[node['id']]
    for edge in graph['edges']:
        edge['source'], edge['target'] = ids[edge['source']], ids[edge['target']]
    return graph, ids


def test_selected_component_never_uses_other_evaluator(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink

    chosen = _training_graph(project_root)
    other = _training_graph(project_root)
    _attach_evaluator_suite(chosen, _suite('chosen'))
    _attach_evaluator_suite(other, _suite('other'))
    chosen, chosen_ids = _prefixed(chosen, 'chosen-')
    other, other_ids = _prefixed(other, 'other-')
    combined = {
        'version': chosen['version'], 'name': 'two components',
        'nodes': other['nodes'] + chosen['nodes'], 'edges': other['edges'] + chosen['edges'],
    }
    selected = select_graph_sink(combined, chosen_ids['trainer'])
    assert other_ids['suite'] not in {node['id'] for node in selected['nodes']}
    compiled = compile_graph_spec(selected, project_root=project_root)
    assert compiled.config.eval.prompt_suite.suite_id == 'chosen'
    assert _preview(compiled)['binding']['plan_node_id'] == chosen_ids['suite']


def test_binding_checks_selected_output_before_unrelated_plan() -> None:
    from arrietty.graph_compile_trainers import _checkpoint_evaluator_bindings
    from arrietty.graph_shared import ROLE_CHECKPOINT_COLLECTION, ROLE_OUTPUT_POLICY, ROLE_SAMPLE_PLAN

    definitions = {
        'output_target': {'role': ROLE_OUTPUT_POLICY},
        'checkpoint_index': {'role': ROLE_CHECKPOINT_COLLECTION},
        'sample_plan': {'role': ROLE_SAMPLE_PLAN},
        'evaluation_matrix': {'role': 'sample_collection'},
    }
    nodes = {name: {'id': name, 'type': kind} for name, kind in [
        ('selected-output', 'output_target'), ('other-output', 'output_target'),
        ('selected-stack', 'checkpoint_index'), ('other-stack', 'checkpoint_index'),
        ('selected-plan', 'sample_plan'), ('other-plan', 'sample_plan'),
        ('selected-evaluator', 'evaluation_matrix'), ('other-evaluator', 'evaluation_matrix'),
    ]}
    edges = [
        {'source': 'selected-output', 'source_port': 'artifacts', 'target': 'selected-stack', 'target_port': 'artifacts'},
        {'source': 'other-output', 'source_port': 'artifacts', 'target': 'other-stack', 'target_port': 'artifacts'},
        {'source': 'selected-stack', 'source_port': 'checkpoints', 'target': 'selected-evaluator', 'target_port': 'checkpoints'},
        {'source': 'selected-plan', 'source_port': 'plan', 'target': 'selected-evaluator', 'target_port': 'plan'},
        {'source': 'other-stack', 'source_port': 'checkpoints', 'target': 'other-evaluator', 'target_port': 'checkpoints'},
        {'source': 'other-plan', 'source_port': 'plan', 'target': 'other-evaluator', 'target_port': 'plan'},
        {'source': 'selected-plan', 'source_port': 'plan', 'target': 'other-evaluator', 'target_port': 'plan'},
    ]
    for ordered_nodes, ordered_edges in ((nodes, edges), (dict(reversed(list(nodes.items()))), list(reversed(edges)))):
        bindings = _checkpoint_evaluator_bindings(
            selected_output_node=nodes['selected-output'], node_index=ordered_nodes,
            definitions=definitions, edges=ordered_edges,
        )
        assert bindings == [(nodes['selected-evaluator'], nodes['selected-plan'])]


def _inference_graph(root: Path, *, remove_prompt: bool, review: bool = False) -> dict:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(root, 'musicgen', _node_type_map(root), review=review)
    _node(graph, 'checkpoint-stack')['params']['selected_checkpoint_path'] = str(root / 'selected-adapter')
    if remove_prompt:
        graph['nodes'] = [node for node in graph['nodes'] if node['id'] != 'generation-prompt']
        graph['edges'] = [edge for edge in graph['edges'] if edge['source'] != 'generation-prompt' and edge['target'] != 'generation-prompt']
    return graph


def test_standalone_suite_requires_direct_binding_and_never_loosens_legacy_prompt(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = _inference_graph(project_root, remove_prompt=True)
    graph['nodes'].append({'id': 'suite', 'type': 'prompt_suite', 'params': {'prompt_suite': _suite(musicgen=True)}})
    graph['edges'].append({'source': 'suite', 'source_port': 'plan', 'target': 'inference', 'target_port': 'prompt_suite'})
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.prompt_suite.suite_id == 'selected-suite'
    assert compiled.config.eval.style_prompt == ''
    preview = _preview(compiled)
    assert preview['binding']['checkpoint_node_id'] == 'checkpoint-stack'
    assert len(preview['cases']) == 4 and preview['budget']['checkpoint_count'] == 1
    assert preview['budget']['duration_known'] is False
    assert preview['budget']['planned_requested_audio_seconds'] is None

    missing = _inference_graph(project_root, remove_prompt=True)
    with pytest.raises(ConfigError, match='generation prompt'):
        compile_graph_spec(missing, project_root=project_root)
    unrelated = _inference_graph(project_root, remove_prompt=True, review=True)
    unrelated['nodes'].append({'id': 'suite', 'type': 'prompt_suite', 'params': {'prompt_suite': _suite(musicgen=True)}})
    unrelated['edges'].append({'source': 'suite', 'source_port': 'plan', 'target': 'sample-stack', 'target_port': 'plan'})
    with pytest.raises(ConfigError, match='generation prompt'):
        compile_graph_spec(unrelated, project_root=project_root)
    both = _inference_graph(project_root, remove_prompt=False)
    both['nodes'].append({'id': 'suite', 'type': 'prompt_suite', 'params': {'prompt_suite': _suite(musicgen=True)}})
    both['edges'].append({'source': 'suite', 'source_port': 'plan', 'target': 'inference', 'target_port': 'prompt_suite'})
    with pytest.raises(ConfigError, match='either'):
        compile_graph_spec(both, project_root=project_root)


@pytest.mark.parametrize('mutate', [
    lambda value: value.update(version=2),
    lambda value: value.update(unknown=True),
    lambda value: value['cases'][1].update(id='p-a'),
    lambda value: value['cases'][0].update(seeds=[True]),
])
def test_invalid_suite_has_no_backend_hook_or_save_side_effects(project_root: Path, tmp_path: Path, monkeypatch, mutate) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_storage import save_graph_workflow
    from arrietty.model_backends.registry import get_backend_module

    graph = _training_graph(project_root)
    bad = _suite()
    mutate(bad)
    _attach_evaluator_suite(graph, bad)
    called = []
    monkeypatch.setattr(get_backend_module('diffrhythm2'), 'extend_compile_payload', lambda *args, **kwargs: called.append(True))
    with pytest.raises(ConfigError):
        compile_graph_spec(graph, project_root=project_root)
    assert called == []
    with pytest.raises(ConfigError):
        save_graph_workflow(graph, name='invalid', project_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_suite_materialization_preserves_the_selected_suite_and_base(project_root: Path, tmp_path: Path) -> None:
    from arrietty.config import load_run_config
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_storage import materialize_graph_run

    graph = _training_graph(project_root)
    _attach_evaluator_suite(graph)
    compiled = compile_graph_spec(graph, project_root=project_root)
    config_path, graph_path = materialize_graph_run(compiled, tmp_path)
    loaded = load_run_config(config_path)
    assert graph_path.is_file()
    assert loaded.eval.prompt_suite == compiled.config.eval.prompt_suite
    assert loaded.eval.prompt_suite_base_dir == compiled.config.eval.prompt_suite_base_dir
    assert _preview(compiled)['binding']['plan_node_id'] == 'suite'


def test_invalid_mapped_suite_does_not_materialize(project_root: Path, tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_storage import materialize_graph_run

    graph = _training_graph(project_root)
    value = _suite()
    value['cases'][1]['reference_audio'] = 'relative-reference.wav'
    _attach_evaluator_suite(graph, value)
    compiled = compile_graph_spec(graph, project_root=project_root)
    with pytest.raises(ConfigError, match='overrides style_prompt'):
        materialize_graph_run(compiled, tmp_path)
    assert list(tmp_path.iterdir()) == []
