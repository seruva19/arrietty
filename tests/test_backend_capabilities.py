'''CPU-only tests for declared backend capability contracts.'''
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from arrietty.backend_capabilities import (
    CAPABILITY_SCHEMA_VERSION,
    SUPPORTED,
    UNKNOWN,
    UNSUPPORTED,
    backend_capability_contract,
    capability_record,
    prompt_field_capability,
    registered_backend_capabilities,
)
from arrietty.inference_capabilities import (
    BACKEND_INFERENCE_CAPABILITIES,
    _PROMPT_FIELDS,
    inference_capabilities,
    supports_reference_audio,
    unsupported_prompt_fields,
)


def _records(contract):
    records = contract['records']
    indexed = {(record['operation'], record['feature']): record for record in records}
    assert len(indexed) == len(records)
    return indexed


@pytest.mark.parametrize(('backend', 'routes'), [
    ('acestep', {
        'train': ('managed', 'arrietty.training.acestep', 'execute_acestep_training'),
        'generate': ('subprocess', 'arrietty.acestep_runner', 'build_acestep_generate_commands'),
    }),
    ('heartlib', {
        'train': ('native', 'arrietty.training.heartlib', 'train_heartlib_lora'),
        'generate': ('native', 'arrietty.training.heartlib', 'generate_heartlib'),
    }),
    ('stable_audio3', {
        'train': ('managed', 'arrietty.training.stable_audio3', 'execute_stable_audio3_training'),
        'generate': ('subprocess', 'arrietty.training.stable_audio3', 'build_stable_audio3_generate_commands'),
    }),
    ('yue2', {
        'train': ('native', 'arrietty.training.yue2', 'train_yue2_lora'),
        'generate': ('native', 'arrietty.training.yue2', 'generate_yue2'),
    }),
])
def test_runtime_routes_are_declarations_not_verification(backend: str, routes: dict) -> None:
    contract = backend_capability_contract(backend)
    records = _records(contract)
    assert contract['schema_version'] == CAPABILITY_SCHEMA_VERSION
    assert contract['backend'] == backend
    assert records[('train', 'graph')]['status'] == SUPPORTED
    for operation, (mode, implementation, entrypoint) in routes.items():
        record = records[(operation, 'runtime')]
        assert record['status'] == SUPPORTED
        assert record['provenance'] == 'source-declared'
        assert record['verification'] == 'not-verified'
        assert record['verified'] is False
        assert record['value'] == {'mode': mode, 'module': implementation, 'entrypoint': entrypoint}
        assert record['evidence'][0]['source'] == f'src/arrietty/model_backends/{backend}.py'
        assert record['evidence'][0]['symbol'] == 'RUNTIME_CONTRACT'


def test_registry_is_versioned_serializable_and_fresh() -> None:
    from arrietty.model_backends.registry import all_backend_ids

    registry = registered_backend_capabilities()
    assert registry['schema_version'] == CAPABILITY_SCHEMA_VERSION
    assert set(registry['backends']) == set(all_backend_ids())
    assert json.loads(json.dumps(registry)) == registry
    for backend, contract in registry['backends'].items():
        assert contract['backend'] == backend
        assert contract['schema_version'] == CAPABILITY_SCHEMA_VERSION
        for record in _records(contract).values():
            assert record['backend'] == backend
            assert record['schema_version'] == CAPABILITY_SCHEMA_VERSION
            assert record['status'] in {SUPPORTED, UNSUPPORTED, UNKNOWN}
            assert record['verification'] == 'not-verified'
            assert record['verified'] is False
            if record['status'] != UNKNOWN:
                assert record['provenance'] == 'source-declared'
                assert record['evidence']
    fallback = registry['unknown_backend']
    assert fallback['backend'] is None
    assert all(record['status'] == UNKNOWN for record in _records(fallback).values())
    first = backend_capability_contract('acestep')
    first['records'][0]['status'] = 'changed'
    assert backend_capability_contract('acestep')['records'][0]['status'] != 'changed'


def test_existing_inference_declarations_and_field_filtering_are_preserved() -> None:
    for backend, labels in BACKEND_INFERENCE_CAPABILITIES.items():
        assert inference_capabilities(backend) == list(labels)
        record = capability_record(backend, 'generate', 'inference_capabilities')
        assert record['status'] == SUPPORTED
        assert record['value'] == list(labels)
        assert record['evidence'][0]['symbol'] == 'BACKEND_INFERENCE_CAPABILITIES'
        assert record['provenance'] == 'source-declared'
    labels = inference_capabilities('acestep')
    labels.clear()
    assert inference_capabilities('acestep') == list(BACKEND_INFERENCE_CAPABILITIES['acestep'])

    for backend, supported in _PROMPT_FIELDS.items():
        fields = sorted(set(supported) | {'reference_audio', 'style_prompt', 'candidate_count', 'future_field'})
        assert unsupported_prompt_fields(backend, fields) == [field for field in fields if field not in supported]
        for field in fields:
            record = prompt_field_capability(backend, field)
            assert record['status'] == (SUPPORTED if field in supported else UNSUPPORTED)
            assert record['provenance'] == 'source-declared'
            assert record['verification'] == 'not-verified'


@pytest.mark.parametrize('backend', ['songbloom', 'musicgen_style', 'diffrhythm', 'diffrhythm2'])
def test_existing_reference_audio_declarations_remain_supported(backend: str) -> None:
    assert supports_reference_audio(backend)
    assert unsupported_prompt_fields(backend, ['reference_audio']) == []
    record = prompt_field_capability(backend, 'reference_audio')
    assert record['status'] == SUPPORTED
    assert {item['symbol'] for item in record['evidence']} == {'_PROMPT_FIELDS', '_REFERENCE_AUDIO_BACKENDS'}


def test_unknown_prompt_fields_are_not_treated_as_supported() -> None:
    fields = ['style_prompt', 'candidate_count', 'reference_audio', 'future_field']
    for backend in ('f01_missing_backend', 'mulacover'):
        assert unsupported_prompt_fields(backend, fields) == fields
        assert not supports_reference_audio(backend)
        assert capability_record(backend, 'generate', 'prompt_fields')['status'] == UNKNOWN
        for field in fields:
            record = prompt_field_capability(backend, field)
            assert record['status'] == UNKNOWN
            assert record['provenance'] == 'unknown'
            assert record['evidence'][0]['symbol'] == '_PROMPT_FIELDS'
    assert inference_capabilities('f01_missing_backend') == ['inference capabilities unknown']
    assert inference_capabilities('yue2') == list(BACKEND_INFERENCE_CAPABILITIES['yue2'])
    assert inference_capabilities('mulacover') == list(BACKEND_INFERENCE_CAPABILITIES['mulacover'])


def test_yue2_declares_only_source_backed_generic_fields() -> None:
    for field in ('style_prompt', 'lyrics', 'seed', 'duration_seconds', 'steps', 'cfg_strength'):
        assert prompt_field_capability('yue2', field)['status'] == SUPPORTED
    assert prompt_field_capability('yue2', 'reference_audio')['status'] == UNSUPPORTED
    assert prompt_field_capability('yue2', 'candidate_count')['status'] == UNSUPPORTED
    assert prompt_field_capability('f01_missing_backend', 'style_prompt')['status'] == UNKNOWN


def test_conflicting_reference_declarations_remain_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_PROMPT_FIELDS, 'f01_reference_conflict', frozenset({'reference_audio'}))
    record = prompt_field_capability('f01_reference_conflict', 'reference_audio')
    assert record['status'] == UNKNOWN
    assert len(record['evidence']) == 2
    assert not supports_reference_audio('f01_reference_conflict')
    assert unsupported_prompt_fields('f01_reference_conflict', ['reference_audio']) == ['reference_audio']


def test_prompt_helpers_do_not_resolve_the_backend_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    import arrietty.backend_capabilities as capabilities

    def fail(_backend):
        raise AssertionError('Prompt helpers must not enumerate backend modules')

    monkeypatch.setattr(capabilities, '_backend_module', fail)
    assert inference_capabilities('acestep') == list(BACKEND_INFERENCE_CAPABILITIES['acestep'])
    assert unsupported_prompt_fields('f01_missing_backend', ['style_prompt']) == ['style_prompt']
    assert supports_reference_audio('songbloom')


def test_registration_alone_does_not_declare_support(monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.model_backends import registry

    module = ModuleType('arrietty.model_backends.f01_registered_new')
    module.BACKEND = 'f01_registered_new'
    monkeypatch.setattr(registry, 'iter_backend_modules', lambda: (module,))
    contract = registered_backend_capabilities()['backends']['f01_registered_new']
    assert all(record['status'] == UNKNOWN for record in _records(contract).values())

    module.TRAINING_SUPPORTED = False
    records = _records(backend_capability_contract('f01_registered_new'))
    assert records[('train', 'graph')]['status'] == UNSUPPORTED
    assert records[('train', 'runtime')]['status'] == UNKNOWN
    assert records[('train', 'graph')]['evidence'][0]['symbol'] == 'TRAINING_SUPPORTED'

    module.RUNTIME_CONTRACT = {
        'train': ('future-mode', 'example.training', 'train'),
        'generate': ('native', 'example.generation', 'render'),
    }
    records = _records(backend_capability_contract('f01_registered_new'))
    assert records[('train', 'runtime')]['status'] == UNKNOWN
    assert records[('train', 'runtime')]['value']['mode'] == 'future-mode'
    assert records[('generate', 'runtime')]['status'] == SUPPORTED
    assert records[('generate', 'runtime')]['value']['entrypoint'] == 'render'
    assert records[('generate', 'prompt_fields')]['status'] == UNKNOWN


def test_unproven_extension_slots_do_not_follow_from_adapter_policy() -> None:
    records = _records(backend_capability_contract('heartlib'))
    slots = [
        ('train', 'optimizer'), ('train', 'adapter'), ('generate', 'adapter'),
        ('generate', 'adapter_strength'), ('generate', 'adapter_stacking'),
        ('train', 'resume'), ('train', 'validation_loss'),
    ]
    assert all(records[slot]['status'] == UNKNOWN for slot in slots)
    assert capability_record('heartlib', 'train', 'optimizer.adamw')['status'] == UNKNOWN
    assert capability_record('heartlib', 'generate', 'adapter.custom')['status'] == UNKNOWN
    required = capability_record('musecontrollite', 'generate', 'adapter_policy')
    assert required['status'] == SUPPORTED and required['value'] == 'required'
    assert required['evidence'][0]['symbol'] == 'GENERATION_ADAPTER_POLICIES'
    assert capability_record('yue2', 'generate', 'adapter_policy')['value'] == 'branch-specific'
    assert capability_record('acestep', 'generate', 'adapter')['status'] == UNKNOWN


def test_schema_availability_is_not_dataset_compatibility(tmp_path: Path) -> None:
    from arrietty.data.dataset_validation import validate_canonical_dataset

    record = capability_record('acestep', 'train', 'canonical_dataset_schema')
    assert record['status'] == SUPPORTED
    assert record['evidence'][0]['symbol'] == 'REQUIREMENTS'
    assert capability_record('f01_missing_backend', 'train', 'canonical_dataset_schema')['status'] == UNKNOWN
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text(chr(10).join(['id,audio_path,caption', 'example,clip.wav,hello', '']), encoding='utf-8')
    assert validate_canonical_dataset(manifest, target_backend='acestep', check_files=False)['compatible']
    manifest.write_text(chr(10).join(['id,audio_path,caption', 'example,clip.wav,', '']), encoding='utf-8')
    assert not validate_canonical_dataset(manifest, target_backend='acestep', check_files=False)['compatible']
    assert capability_record('acestep', 'train', 'canonical_dataset_schema') == record


def test_graph_catalog_and_preflight_expose_separate_contracts(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map

    catalog = _node_type_map(project_root)
    inference = catalog['inference_acestep']
    trainer = catalog['trainer_acestep']
    model = catalog['model_acestep']
    preflight = catalog['training_preflight']['capability_contracts']
    assert inference['capabilities'] == list(BACKEND_INFERENCE_CAPABILITIES['acestep'])
    assert all(isinstance(label, str) for label in inference['capabilities'])
    assert preflight['schema_version'] == CAPABILITY_SCHEMA_VERSION
    assert inference['capability_contract'] == trainer['capability_contract'] == model['capability_contract']
    assert inference['capability_contract'] == preflight['backends']['acestep']
    assert _records(inference['capability_contract'])[('generate', 'prompt.reference_audio')]['status'] == UNSUPPORTED
    yue2 = catalog['inference_yue2']
    assert yue2['capabilities'] == list(BACKEND_INFERENCE_CAPABILITIES['yue2'])
    assert _records(yue2['capability_contract'])[('generate', 'prompt.style_prompt')]['status'] == SUPPORTED
    assert preflight['unknown_backend']['backend'] is None
    assert all(record['status'] == UNKNOWN for record in _records(preflight['unknown_backend']).values())
    inference['capability_contract']['records'][0]['status'] = 'changed'
    assert trainer['capability_contract']['records'][0]['status'] != 'changed'
    assert preflight['backends']['acestep']['records'][0]['status'] != 'changed'


def test_graph_templates_still_compile_with_catalog_metadata(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    training = compile_graph_spec(_template_graph(project_root, 'acestep'), project_root=project_root).config
    graph = _inference_template_graph(project_root, 'acestep')
    checkpoint = next(node for node in graph['nodes'] if node['id'] == 'checkpoint-stack')
    checkpoint['params']['selected_checkpoint_path'] = str(project_root / 'output' / 'checkpoint')
    generation = compile_graph_spec(graph, project_root=project_root).config
    assert training.run_mode == 'train' and training.trainer.backend == 'acestep'
    assert generation.run_mode == 'generate' and generation.trainer.backend == 'acestep'


def _objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


def _definition(payload, node_type: str, marker: str):
    return next(item for item in _objects(payload) if item.get('type') == node_type and marker in item)


def test_catalog_api_exposes_known_and_unknown_evidence(project_root: Path) -> None:
    from starlette.testclient import TestClient
    from arrietty.api import create_app

    with TestClient(create_app(project_root=project_root, trusted_test_client=True)) as client:
        response = client.get('/api/graphs/catalog')
    assert response.status_code == 200
    payload = response.json()
    known = _definition(payload, 'inference_acestep', 'capability_contract')
    unknown = _definition(payload, 'inference_yue2', 'capability_contract')
    preflight = _definition(payload, 'training_preflight', 'capability_contracts')
    assert known['capabilities'] == list(BACKEND_INFERENCE_CAPABILITIES['acestep'])
    assert known['capability_contract']['schema_version'] == CAPABILITY_SCHEMA_VERSION
    known_record = _records(known['capability_contract'])[('generate', 'prompt.style_prompt')]
    assert known_record['status'] == SUPPORTED and known_record['evidence']
    unknown_record = _records(unknown['capability_contract'])[('generate', 'prompt.style_prompt')]
    assert unknown_record['status'] == SUPPORTED and unknown_record['evidence']
    fallback = preflight['capability_contracts']['unknown_backend']
    assert fallback['schema_version'] == CAPABILITY_SCHEMA_VERSION
    assert _records(fallback)[('generate', 'prompt.style_prompt')]['status'] == UNKNOWN
    assert _records(fallback)[('generate', 'prompt.style_prompt')]['evidence']


def test_config_then_capability_import_has_no_cycle(project_root: Path) -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(project_root / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    code = '; '.join([
        'import arrietty.config',
        'from arrietty.inference_capabilities import unsupported_prompt_fields',
        'from arrietty.backend_capabilities import backend_capability_contract',
        'unsupported_prompt_fields(str(), [str()])',
        'backend_capability_contract(str())',
    ])
    subprocess.run([sys.executable, '-c', code], cwd=project_root, env=env, check=True, capture_output=True, text=True)
