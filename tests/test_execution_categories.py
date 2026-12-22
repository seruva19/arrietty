from __future__ import annotations

from copy import deepcopy
import importlib

import pytest

catalog = importlib.import_module('arrietty.graph_catalog')


@pytest.fixture(scope='module')
def catalogs(tmp_path_factory):
    root = tmp_path_factory.mktemp('execution-catalog')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(catalog, '_split_execution_categories', lambda definitions: definitions)
        before = catalog._node_type_map(root)
    after = catalog._node_type_map(root)
    return root, before, after


def test_all_current_execution_roles_are_mapped_and_nodes_are_preserved(catalogs):
    root, before, after = catalogs
    execution = {key: node for key, node in before.items() if node.get('category') == 'execution'}
    assert execution
    assert {node.get('role') for node in execution.values()} <= set(catalog._EXECUTION_ROLE_CATEGORIES)
    assert set(before) == set(after)
    assert not any(node.get('category') == 'execution' for node in after.values())
    assert {after[key]['category'] for key in execution} == {'trainer', 'sampler', 'runtime'}
    for key, original in before.items():
        expected = dict(original)
        if key in execution:
            expected['category'] = catalog._EXECUTION_ROLE_CATEGORIES[original['role']]
        # Equality covers ports, fields, defaults, capabilities, hidden flags and
        # all other metadata, not just the visible ordered catalog.
        assert after[key] == expected, key
    assert [node['type'] for node in catalog._node_type_catalog(root, before)] == [
        node['type'] for node in catalog._node_type_catalog(root, after)
    ]


def test_representative_roles_and_ambiguous_settings(catalogs):
    _, before, after = catalogs
    expected = {
        'trainer_yue': 'trainer',
        'checkpointing': 'trainer',
        'songbloom_loss': 'trainer',
        'stable_audio3_lora': 'trainer',
        'minimax_music3_training_target': 'trainer',
        'musemorphose_objective': 'trainer',
        'audiox_prompt': 'sampler',
        'anticipatory_controls': 'sampler',
        'diffrhythm2_style_prompt': 'sampler',
        'songgeneration_output_mode': 'sampler',
        'songbloom_timestep': 'sampler',
        'mulacover_training_conditioning': 'sampler',
        'distributed_runtime': 'runtime',
        'training_log': 'runtime',
        'sample_output': 'runtime',
        'anyaccomp_data': 'runtime',
        'deepafx_st_audio': 'runtime',
        'acestep_recipe': 'runtime',
        'musecontrol_precompute': 'runtime',
        'versband_initialization': 'runtime',
        'yue2_training': 'runtime',
        'yue2_adapter_pair': 'runtime',
    }
    for node_type, category in expected.items():
        assert before[node_type]['category'] == 'execution', node_type
        assert after[node_type]['category'] == category, node_type


def test_projection_is_pure_and_rejects_unknown_roles():
    definitions = {
        'sample': {'type': 'sample', 'category': 'execution', 'role': 'sampler_policy',
                   'fields': [{'key': 'seed', 'default': 0}], 'ui_hidden': True},
        'other': {'type': 'other', 'category': 'data', 'role': 'data_policy'},
    }
    original = deepcopy(definitions)
    projected = catalog._split_execution_categories(definitions)
    assert definitions == original
    assert projected['sample'] == {**original['sample'], 'category': 'sampler'}
    assert projected['other'] == original['other']
    for role in ('unknown_policy', None, ['unhashable']):
        with pytest.raises(ValueError, match='unmapped execution role'):
            catalog._split_execution_categories({'bad': {'category': 'execution', 'role': role}})
