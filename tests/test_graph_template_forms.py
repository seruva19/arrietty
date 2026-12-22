from __future__ import annotations

import json
import wave
from collections import defaultdict
from pathlib import Path

import pytest


def test_all_generated_inference_forms_preserve_inputs_and_outputs(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_templates import (
        _inference_review_node_types, _inference_template_graph, _symbolic_inference_output,
    )
    from arrietty.model_backends.registry import iter_backend_modules

    definitions = _node_type_map(project_root)
    for module in iter_backend_modules():
        backend = str(module.BACKEND)
        simple = _inference_template_graph(project_root, backend, definitions)
        review = _inference_template_graph(project_root, backend, definitions, review=True)
        assert simple['name'] == f'{module.GRAPH_NAME} Inference'
        assert review['name'] == f'{module.GRAPH_NAME} Inference + Review'
        simple_nodes = {node['id']: node for node in simple['nodes']}
        review_nodes = {node['id']: node for node in review['nodes']}
        review_types = _inference_review_node_types(module)
        assert not any(node['type'] in review_types for node in simple['nodes'])
        assert review_nodes['adapter-quality']['type'] == 'adapter_quality_gate'
        assert review_nodes['inference-monitor']['type'] == 'training_monitor'
        assert ('audio-quality' not in review_nodes) is _symbolic_inference_output(module)
        assert simple_nodes['inference']['params']['compare_base'] is False
        assert review_nodes['inference']['params']['compare_base'] is True
        assert simple_nodes['checkpoint-stack']['params']['workflow_name'] == f'{module.GRAPH_NAME} Training'
        assert review_nodes['checkpoint-stack']['params']['workflow_name'] == f'{module.GRAPH_NAME} Training'
        for node_id in ('sample-stack', 'inference-monitor'):
            assert review_nodes[node_id]['params']['workflow_name'] == review['name']
        assert set(simple_nodes) == {node_id for node_id, node in review_nodes.items() if node['type'] not in review_types}
        for node_id, node in simple_nodes.items():
            other = review_nodes[node_id]
            assert node['type'] == other['type']
            params = dict(node.get('params', {}))
            other_params = dict(other.get('params', {}))
            if node_id == 'inference':
                params.pop('compare_base')
                other_params.pop('compare_base')
            assert params == other_params
            assert node.get('hidden_fields', []) == other.get('hidden_fields', [])
        for graph, nodes in ((simple, simple_nodes), (review, review_nodes)):
            for edge in graph['edges']:
                assert edge['source'] in nodes and edge['target'] in nodes
                source = definitions[nodes[edge['source']]['type']]
                target = definitions[nodes[edge['target']]['type']]
                assert edge['source_port'] in {port['key'] for port in source.get('outputs', [])}
                assert edge['target_port'] in {port['key'] for port in target.get('inputs', [])}
            incoming = {edge['target_port'] for edge in graph['edges'] if edge['target'] == 'inference'}
            required = {port['key'] for port in definitions[f'inference_{backend}']['inputs']
                        if port.get('required', True)}
            assert required <= incoming
            assert {'model', 'assets', 'runtime', 'optimization', 'checkpoints'} <= incoming
            sink = nodes['inference']['params']
            assert sink['output_policy'] == 'run_relative'
            if 'artifact-output' in nodes:
                assert nodes['artifact-output']['params']['output_dir']
                assert any(edge['source'] == 'artifact-output' and edge['target'] == 'inference'
                           and edge['target_port'] == 'workflow_output' for edge in graph['edges'])
            else:
                assert sink['workflow_output_dir']
        common_inputs = lambda graph: {
            (edge['source'], edge['source_port'], edge['target_port']) for edge in graph['edges']
            if edge['target'] == 'inference' and edge['target_port'] != 'checkpoints'
        }
        assert common_inputs(simple) == common_inputs(review)
        assert any(edge['source'] == 'checkpoint-stack' and edge['target'] == 'inference'
                   and edge['target_port'] == 'checkpoints' for edge in simple['edges'])


@pytest.mark.parametrize('backend', [
    'folkrnn', 'midigpt', 'ultimate_drums', 'aria', 'magenta_rnn', 'notagen', 'textune', 'midi_llm',
])
def test_symbolic_review_never_requires_an_audio_gate(project_root: Path, backend: str) -> None:
    from arrietty.graph_templates import _inference_template_graph

    graph = _inference_template_graph(project_root, backend, review=True)
    assert all(node['type'] != 'audio_quality_gate' for node in graph['nodes'])
    assert any(edge['source'] == 'inference' and edge['target'] == 'sample-stack'
               and edge['target_port'] == 'samples' for edge in graph['edges'])


# MuseGran produces WAV; PhraseLDM produces symbolic output.
@pytest.mark.parametrize(
    ('backend', 'review_has_audio_gate'),
    [('musegran', True), ('phraseldm', False)],
)
def test_review_audio_gate_matches_native_output(
    project_root: Path, backend: str, review_has_audio_gate: bool,
) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_templates import _inference_template_graph, _review_inference_from_simple
    from arrietty.model_backends.registry import get_backend_module

    definitions = _node_type_map(project_root)
    simple = _inference_template_graph(project_root, backend, definitions)
    review = _inference_template_graph(project_root, backend, definitions, review=True)
    rebuilt = _review_inference_from_simple(simple, get_backend_module(backend), project_root, definitions)
    simple_nodes = {node['id']: node for node in simple['nodes']}
    simple_types = {node['type'] for node in simple['nodes']}
    assert 'audio_quality_gate' not in simple_types
    assert 'adapter_quality_gate' not in simple_types
    assert simple_nodes['inference']['params']['compare_base'] is False
    assert {'source': 'checkpoint-stack', 'source_port': 'checkpoints',
            'target': 'inference', 'target_port': 'checkpoints'} in simple['edges']
    for graph in (review, rebuilt):
        nodes = {node['id']: node for node in graph['nodes']}
        gates = [node for node in graph['nodes'] if node['type'] == 'audio_quality_gate']
        assert len(gates) == (1 if review_has_audio_gate else 0)
        assert nodes['adapter-quality']['type'] == 'adapter_quality_gate'
        assert nodes['inference']['params']['compare_base'] is True
        if review_has_audio_gate:
            gate_id = gates[0]['id']
            assert {'source': 'inference', 'source_port': 'samples',
                    'target': gate_id, 'target_port': 'samples'} in graph['edges']
            assert {'source': gate_id, 'source_port': 'samples',
                    'target': 'sample-stack', 'target_port': 'samples'} in graph['edges']
        else:
            assert {'source': 'inference', 'source_port': 'samples',
                    'target': 'sample-stack', 'target_port': 'samples'} in graph['edges']


def test_metadata_ids_loading_and_preset_scopes(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_templates import (
        _id_token, _inference_review_node_types, _symbolic_inference_output,
        _template_by_id, _template_descriptors, _template_entries,
    )
    from arrietty.model_backends.registry import iter_backend_modules

    definitions = _node_type_map(project_root)
    entries = _template_entries(project_root)
    descriptors = _template_descriptors(project_root, definitions)
    by_id = {item['id']: item for item in descriptors}
    assert len(by_id) == len(entries) == len(descriptors)
    # Named recipes can share the backend's training history. Pin their titles and scopes.
    recipes = {
        ('acemusic_flash', 'workflow-dataset-prep-lora.json'): 'ACE Music V1 Flash Raw Audio -> Clean Dataset -> LoRA',
        ('acemusic_flash', 'workflow-preference-rl-simpo-crpo.json'): 'ACE Music V1 Flash Studio A/B Review -> SimPO + CRPO Flow-DPO',
        ('acemusic_flash', 'workflow-training-colab-t4.json'): 'ACE Music V1 Flash Colab T4 Low-VRAM',
        ('acemusic_flash', 'workflow-training-dora-dop.json'): 'ACE Music V1 Flash DoRA+DOP Training',
        ('acemusic_flash', 'workflow-training-lokr-style.json'): 'ACE Music V1 Flash LoKR Fast Style',
        ('acemusic_flash', 'workflow-inference-edit-cover.json'): 'ACE Music V1 Flash Repaint / Extend / Cover',
        ('acemusic_flash', 'workflow-inference-multilora-apg.json'): 'ACE Music V1 Flash Inference - Voice + Genre Multi-LoRA + APG',
        ('acemusic_flash', 'workflow-quickstart-music-gen.json'): '60-Second Quickstart: Text-to-Music Generation (ACE Music V1 Flash)',
        ('acestep', 'workflow-quickstart-lora-micro-train.json'): '60-Second Quickstart: Micro-LoRA Fine-Tuning (ACE-Step)',
        ('basic_pitch', 'workflow-quickstart-audio-to-midi.json'): '60-Second Quickstart: Audio to MIDI to Synth',
        ('demucs', 'workflow-batch-folder-stem-separation.json'): 'Batch Folder Stem Separation',
        ('demucs', 'workflow-quickstart-stem-split-mixback.json'): '60-Second Quickstart: Stem Split and Mixback',
        ('fluidsynth', 'workflow-quickstart-midi-to-audio.json'): '60-Second Quickstart: MIDI to Audio (FluidSynth)',
        ('diffrhythm', 'workflow-training-preferences.json'): 'DiffRhythm Projected Guidance and Preference Training',
        ('musicgen', 'workflow-training-preferences.json'): 'MusicGen ORPO Training',
        ('tangoflux', 'workflow-training-preferences.json'): 'TangoFlux Flow-DPO Training',
        ('yue2', 'workflow-training-preferences.json'): 'YuE2 Joint Training with SimPO',
    }
    loaded = []
    training_names = defaultdict(set)
    for entry in entries:
        detail = _template_by_id(project_root, entry.template_id, definitions)
        assert detail is not None
        assert {key: detail[key] for key in ('id', 'name', 'backend', 'mode', 'variant')} == by_id[entry.template_id]
        assert detail['name'] == detail['graph']['name']
        assert detail['mode'] in {'training', 'inference'}
        loaded.append((entry, detail))
        key = (entry.backend, entry.path.name if entry.path else None)
        if key in recipes:
            assert detail['name'] == recipes[key]
            if not key[1].startswith('workflow-quickstart-'):
                assert detail['mode'] == (
                    'inference'
                    if key[1].startswith(('workflow-inference-', 'workflow-batch-'))
                    else 'training'
                )
        if detail['mode'] == 'training':
            scope = detail['name']
            if key[1] == 'workflow-training-preferences.json':
                scope = f'{entry.module.GRAPH_NAME} Training'
            elif key not in recipes:
                assert detail['name'].endswith(' Training')
            elif entry.backend != 'acemusic_flash' or not key[1].startswith('workflow-training-'):
                scope = f'{entry.module.GRAPH_NAME} Training'
            training_names[(entry.backend, detail['variant'])].add(detail['name'])
            scoped = {'checkpoint_index', 'training_monitor', 'epoch_sample_stack',
                      str(getattr(entry.module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack'))}
            assert all(node.get('params', {}).get('workflow_name') == scope
                       for node in detail['graph']['nodes'] if node['type'] in scoped)
    names = [detail['name'] for _, detail in loaded]
    assert len(names) == len(set(names))
    inference_names = {(entry.backend, detail['name']) for entry, detail in loaded if detail['mode'] == 'inference'}
    for entry, detail in loaded:
        if detail['mode'] != 'inference':
            continue
        graph = detail['graph']
        nodes = {node['id']: node for node in graph['nodes']}
        is_chain = bool(entry.path and entry.path.name.startswith('workflow-chain-'))
        if is_chain:
            ids = set(nodes)
            assert all(edge['source'] in ids and edge['target'] in ids for edge in graph['edges'])
            continue
        sink = next(node for node in graph['nodes'] if node['type'] == f'inference_{entry.backend}')
        types = {node['type'] for node in graph['nodes']}
        if sink['params']['compare_base']:
            assert detail['name'].endswith(' Inference + Review')
            assert 'adapter_quality_gate' in types and 'training_monitor' in types
            assert (entry.backend, detail['name'].removesuffix(' + Review')) in inference_names
            for node in graph['nodes']:
                if node['type'] in {'training_monitor', 'epoch_sample_stack',
                                    str(getattr(entry.module, 'SAMPLE_REVIEW_NODE_TYPE', 'epoch_sample_stack'))}:
                    assert node['params']['workflow_name'] == detail['name']
            if _symbolic_inference_output(entry.module):
                assert 'audio_quality_gate' not in types
        else:
            assert not types.intersection(_inference_review_node_types(entry.module))
            if (entry.backend, entry.path.name if entry.path else None) in recipes:
                assert (entry.backend, f'{entry.module.GRAPH_NAME} Inference + Review') in inference_names
            else:
                assert detail['name'].endswith(' Inference')
                assert (entry.backend, f"{detail['name']} + Review") in inference_names
        stacks = [node for node in graph['nodes'] if node['type'] == 'checkpoint_index']
        is_quickstart = bool(entry.path and entry.path.name.startswith('workflow-quickstart-'))
        if is_quickstart:
            assert len(stacks) >= 1
            if getattr(entry.module, 'TRAINING_SUPPORTED', True):
                assert any(stack['params']['workflow_name'] in training_names[(entry.backend, detail['variant'])]
                           for stack in stacks)
        else:
            assert len(stacks) == 1
            if getattr(entry.module, 'TRAINING_SUPPORTED', True):
                assert stacks[0]['params']['workflow_name'] in training_names[(entry.backend, detail['variant'])]
        ids = set(nodes)
        assert all(edge['source'] in ids and edge['target'] in ids for edge in graph['edges'])
    for module in iter_backend_modules():
        token = _id_token(str(module.BACKEND))
        assert by_id[f'generated.{token}.inference']['mode'] == 'inference'
        assert by_id[f'generated.{token}.inference-review']['mode'] == 'inference'
        if getattr(module, 'TRAINING_SUPPORTED', True):
            assert by_id[f'generated.{token}.training']['name'] == f'{module.GRAPH_NAME} Training'


def test_metadata_is_lazy_and_generated_ids_do_not_depend_on_names(project_root: Path, monkeypatch) -> None:
    import arrietty.graph_templates as templates
    from arrietty.graph_catalog import _node_type_map
    from arrietty.model_backends.registry import iter_backend_modules

    definitions = _node_type_map(project_root)
    before = {entry.template_id for entry in templates._template_entries(project_root)}
    module = iter_backend_modules()[0]
    monkeypatch.setattr(module, 'GRAPH_NAME', f'{module.GRAPH_NAME} renamed')
    assert before == {entry.template_id for entry in templates._template_entries(project_root)}
    def fail(*args, **kwargs):
        raise AssertionError('metadata listing constructed a graph body')
    monkeypatch.setattr(templates, '_build_template_entry', fail)
    monkeypatch.setattr(templates, '_template_graph', fail)
    monkeypatch.setattr(templates, '_inference_template_graph', fail)
    assert templates._template_descriptors(project_root, definitions)


@pytest.mark.parametrize(
    ('backend', 'expected_audio_fail_run'),
    [
        ('acestep', True),
        ('musicgen', True),
        ('folkrnn', False),
        ('deepafx_st', False),
        ('musegran', True),
    ],
)
def test_bound_compilation_distinguishes_simple_and_review(
    project_root: Path, tmp_path: Path, backend: str, expected_audio_fail_run: bool,
) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    simple = _inference_template_graph(project_root, backend)
    review = _inference_template_graph(project_root, backend, review=True)
    audio = tmp_path / 'source.wav'
    with wave.open(str(audio), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b'\0\0' * 1600)
    for graph in (simple, review):
        nodes = {node['id']: node for node in graph['nodes']}
        nodes['checkpoint-stack']['params'].update(selected_checkpoint_path=str(tmp_path / 'adapter'),
                                                   selected_checkpoint_step=10)
        if backend == 'deepafx_st':
            nodes['audio-pair']['params'].update(source_wav_path=str(audio), reference_wav_path=str(audio))
    review_nodes = {node['id']: node for node in review['nodes']}
    if backend == 'musegran':
        assert review_nodes.get('audio-quality', {}).get('type') == 'audio_quality_gate'
    review_nodes['adapter-quality']['params']['minimum_bytes'] = 4096
    if 'audio-quality' in review_nodes:
        review_nodes['audio-quality']['params']['minimum_rms'] = 0.0002
    simple_config = compile_graph_spec(simple, project_root=project_root).config
    review_config = compile_graph_spec(review, project_root=project_root).config
    assert simple_config.run_mode == review_config.run_mode == 'generate'
    assert simple_config.eval.compare_base is False and review_config.eval.compare_base is True
    assert simple_config.eval.adapter_path == review_config.eval.adapter_path == tmp_path / 'adapter'
    assert simple_config.eval.output_policy == review_config.eval.output_policy == 'run_relative'
    # Missing graph gates do not override each backend's native audio policy:
    # folk-rnn and DeepAFx-ST intentionally disable it in their compile hooks.
    assert simple_config.quality.audio_fail_run is expected_audio_fail_run
    assert review_config.quality.audio_fail_run is expected_audio_fail_run
    assert simple_config.quality.adapter_fail_run is True
    assert simple_config.quality.adapter_minimum_bytes != 4096
    assert review_config.quality.adapter_minimum_bytes == 4096
    if 'audio-quality' in review_nodes:
        assert simple_config.quality.audio_minimum_rms != 0.0002
        assert review_config.quality.audio_minimum_rms == 0.0002


def test_example_generator_preserves_custom_variants_and_recreates_counterparts(tmp_path: Path, monkeypatch) -> None:
    from scripts import generate_backend_examples as generator

    directory = tmp_path / 'configs' / 'musicgen'
    directory.mkdir(parents=True)
    (directory / 'example.yaml').write_text('trainer:\n  model_variant: musicgen-small\n', encoding='utf-8')
    (directory / 'stereo-small.yaml').write_text('trainer:\n  model_variant: musicgen-stereo-small\n', encoding='utf-8')
    monkeypatch.setattr(generator, '_variant_options', lambda module, definitions: ['musicgen-small', 'musicgen-stereo-small'])
    generator.generate(tmp_path, backend_filter='musicgen')
    training = json.loads((directory / 'workflow-training-stereo-small.json').read_text(encoding='utf-8'))
    simple_path = directory / 'workflow-inference-stereo-small.json'
    review_path = directory / 'workflow-inference-review-stereo-small.json'
    simple = json.loads(simple_path.read_text(encoding='utf-8'))
    review = json.loads(review_path.read_text(encoding='utf-8'))
    assert training['name'] == 'MusicGen Stereo Small Training'
    assert simple['name'] == 'MusicGen Stereo Small Inference'
    assert review['name'] == 'MusicGen Stereo Small Inference + Review'
    for graph in (simple, review):
        nodes = {node['id']: node for node in graph['nodes']}
        assert nodes['checkpoint-stack']['params']['workflow_name'] == training['name']
        nodes['generation-prompt']['params']['style_prompt'] = 'custom preserved prompt'
    simple_path.write_text(json.dumps(simple, indent=2) + '\n', encoding='utf-8')
    review_path.write_text(json.dumps(review, indent=2) + '\n', encoding='utf-8')
    generator.generate(tmp_path, backend_filter='musicgen')
    assert json.loads(simple_path.read_text(encoding='utf-8')) == simple
    assert json.loads(review_path.read_text(encoding='utf-8')) == review
    review_path.unlink()
    generator.generate(tmp_path, backend_filter='musicgen')
    rebuilt = json.loads(review_path.read_text(encoding='utf-8'))
    nodes = {node['id']: node for node in rebuilt['nodes']}
    assert nodes['generation-prompt']['params']['style_prompt'] == 'custom preserved prompt'
    assert nodes['checkpoint-stack']['params']['workflow_name'] == training['name']
    assert nodes['sample-stack']['params']['workflow_name'] == rebuilt['name']
    assert nodes['inference']['params']['compare_base'] is True


def test_setup_graph_edits_round_trip_for_each_task_group(project_root: Path, tmp_path: Path) -> None:
    from copy import deepcopy
    from hashlib import sha256

    from arrietty.config_audio_midi import VOCAL_VARIANTS
    from arrietty.config_music_captioning import MODELS as CAPTION_MODELS

    from arrietty.backend_summary import backend_summaries
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_normalize import normalize_graph_spec
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_storage import load_graph_workflow, save_graph_workflow
    from arrietty.graph_templates import _template_graph

    backends = [
        'anyaccomp', 'dance_diffusion', 'ddsp_timbre', 'musecontrollite', 'ddsp_piano',
        'diffsinger', 'acestep', 'arranger', 'anticipatory', 'audiogen', 'fluxmusic',
        'vidmuse', 'ddsp_svc', 'fluidsynth', 'demucs', 'apollo', 'basic_pitch', 'mert_v2', 'mt3', 'muscriptor', 'sheetsage2', 'clamp3', 'muq',
        'mmaudio', 'thinksound', 'hunyuanvideo_foley', 'so_vits_svc',
        'melodyflow', 'jam_0_5', 'make_an_audio_2', 'auffusion', 'mmt',
        'xcodec2', 'step_audio_editx', 'omniaudio_360', 'kimi_audio',
        *VOCAL_VARIANTS, 'yingmusic_singer', *CAPTION_MODELS,
    ]
    summaries = backend_summaries()
    assert {summaries[backend]['task']['group'] for backend in backends} == {
        summary['task']['group'] for summary in summaries.values()
    }
    definitions = _node_type_map(project_root)
    variants = {**VOCAL_VARIANTS, **CAPTION_MODELS}
    for backend, variant in ((name, value) for name in backends for value in variants.get(name, (None,))):
        graph = _template_graph(project_root, backend, definitions)
        model = next(node for node in graph['nodes'] if node['id'] == 'model')
        if variant is not None:
            model['params']['model_variant'] = variant
        model['params']['future_unknown_parameter'] = {'nested': [backend, 17]}
        before = compile_graph_spec(select_graph_sink(graph, 'trainer'), project_root).yaml_text
        edited = deepcopy(graph)
        runtime = next(node for node in edited['nodes'] if node['id'] == 'runtime')
        runtime['params']['epochs'] += 1
        expected = compile_graph_spec(select_graph_sink(edited, 'trainer'), project_root).yaml_text
        saved = save_graph_workflow(edited, name=edited['name'], project_root=tmp_path)
        loaded = load_graph_workflow(saved.slug, tmp_path).graph
        digest = lambda value: sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        assert digest(loaded) == digest(normalize_graph_spec(edited, tmp_path))
        assert loaded['edges'] == graph['edges']
        assert [(node['id'], node['params'], node.get('hidden_fields')) for node in loaded['nodes']] == [
            (node['id'], node['params'], node.get('hidden_fields')) for node in edited['nodes']
        ]
        assert compile_graph_spec(select_graph_sink(loaded, 'trainer'), project_root).yaml_text == expected
        # Undo restores the original canonical graph and therefore its compiled YAML.
        assert compile_graph_spec(select_graph_sink(graph, 'trainer'), project_root).yaml_text == before


def test_explicit_sink_survives_saved_multisink_graph_and_rejects_stale_ids(project_root: Path, tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_storage import load_graph_workflow, save_graph_workflow
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    graph = _template_graph(project_root, 'acestep')
    stack = next(node for node in graph['nodes'] if node['id'] == 'checkpoint-stack')
    stack['params'].update(selected_checkpoint_path=str(tmp_path / 'adapter'), selected_checkpoint_step=1)
    expected = {
        sink: compile_graph_spec(select_graph_sink(graph, sink), project_root).yaml_text
        for sink in ('trainer', 'inference')
    }
    saved = save_graph_workflow(graph, name=graph['name'], project_root=tmp_path)
    loaded = load_graph_workflow(saved.slug, tmp_path).graph
    assert {node['id'] for node in loaded['nodes']} == {node['id'] for node in graph['nodes']}
    assert loaded['edges'] == graph['edges']
    for sink in ('trainer', 'inference'):
        assert compile_graph_spec(select_graph_sink(loaded, sink), project_root).yaml_text == expected[sink]
    assert expected['trainer'] != expected['inference']
    single_sink = _inference_template_graph(project_root, 'acestep')
    for candidate in (graph, single_sink):
        with pytest.raises(ConfigError, match='Runnable node not found'):
            select_graph_sink(candidate, 'stale-sink')
