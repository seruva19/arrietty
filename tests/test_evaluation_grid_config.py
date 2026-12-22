from __future__ import annotations

import builtins
import copy
import random
import sys
import types
from dataclasses import MISSING, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import numpy as np
import pytest

from arrietty import backend_capabilities
from arrietty.config import ConfigError, RunConfig
from arrietty.config_eval import BACKEND_OUTPUT_FIELDS
from arrietty.prompt_suites import PromptSuite
from arrietty.training.eval_outputs import GenerationOutputs
from arrietty.training.evaluation_grid import GridCheckpoint, GridRenderRequest, execute_grid
from arrietty.training.evaluation_grid_config import (
    SCALAR_ROUTES, ChatMusicianPromptPolicy, isolated_global_rng,
    map_grid_render_config, validate_grid_mapping,
)


ROUTES = (
    'acemusic_flash', 'acestep', 'audiogen', 'audioldm', 'audioldm2', 'audiox', 'chatmusician',
    'diffrhythm', 'diffrhythm2', 'fluxmusic', 'heartlib', 'jasco', 'llambada',
    'lumina_t2music', 'magnet', 'midi_llm', 'minimax_music3', 'mupt',
    'musecontrollite', 'musicgen', 'musicgen_style', 'musicldm', 'mustango',
    'notagen', 'openmusic', 'shao', 'songbloom', 'songcomposer', 'songecho',
    'songgen', 'songgeneration', 'stable_audio3', 'stable_audio_open', 'tango',
    'tango2', 'tangoflux', 'versband', 'yue', 'yue2',
)
DURATION = {
    'acemusic_flash', 'acestep', 'audiogen', 'audioldm', 'audioldm2', 'diffrhythm', 'diffrhythm2',
    'fluxmusic', 'heartlib', 'jasco', 'llambada', 'magnet', 'musicgen_style', 'musicldm',
    'mustango', 'openmusic', 'shao', 'songbloom', 'songgen', 'songgeneration',
    'stable_audio3', 'stable_audio_open', 'tango', 'tango2', 'versband', 'yue', 'yue2',
}
STEPS = {
    'acemusic_flash', 'acestep', 'audioldm', 'audioldm2', 'audiox', 'diffrhythm', 'diffrhythm2',
    'heartlib', 'lumina_t2music', 'musecontrollite', 'musicldm', 'songbloom',
    'stable_audio3', 'stable_audio_open', 'tango', 'tango2', 'versband', 'yue2',
}
CFG = {
    'acemusic_flash', 'acestep', 'audiogen', 'audioldm', 'audioldm2', 'audiox', 'diffrhythm',
    'diffrhythm2', 'fluxmusic', 'heartlib', 'jasco', 'lumina_t2music', 'magnet',
    'musicgen_style', 'musicldm', 'mustango', 'openmusic', 'songbloom',
    'songgeneration', 'stable_audio3', 'stable_audio_open', 'tango', 'tango2', 'versband', 'yue2',
}
LYRICS = {
    'acemusic_flash', 'acestep', 'diffrhythm', 'diffrhythm2', 'heartlib', 'minimax_music3',
    'songbloom', 'songgen', 'songgeneration', 'yue', 'yue2',
}
REFERENCES = {'diffrhythm', 'diffrhythm2', 'musicgen_style', 'songbloom', 'versband'}

# Independent expectations for fields consumed from backend sections.
BINDINGS = {
    'acemusic_flash': {'steps': ('acemusic_flash', 'dit_steps'),
                       'cfg_strength': ('acemusic_flash', 'cfg_scale')},
    **{name: {'duration_seconds': ('audio_diffusion', 'duration_seconds'),
              'steps': ('audio_diffusion', 'inference_steps'),
              'cfg_strength': ('audio_diffusion', 'guidance_scale')}
       for name in ('audioldm', 'audioldm2', 'tango', 'tango2')},
    **{name: {'duration_seconds': ('audiocraft', 'duration_seconds'),
              'cfg_strength': ('audiocraft', 'guidance_scale')}
       for name in ('audiogen', 'jasco', 'magnet')},
    'musicgen_style': {'duration_seconds': ('audiocraft', 'duration_seconds'),
                       'cfg_strength': ('audiocraft', 'guidance_scale'),
                       'reference_audio': ('audiocraft', 'reference_audio')},
    'audiox': {'style_prompt': ('audiox', 'prompt'), 'seed': ('audiox', 'seed'),
               'steps': ('audiox', 'steps'), 'cfg_strength': ('audiox', 'cfg_scale')},
    'chatmusician': {'style_prompt': ('chatmusician', 'instruction')},
    'diffrhythm': {'duration_seconds': ('diffrhythm', 'duration_seconds'),
                   'steps': ('diffrhythm', 'sample_steps'),
                   'cfg_strength': ('diffrhythm', 'guidance_scale')},
    'fluxmusic': {'duration_seconds': ('fluxmusic', 'duration_seconds'),
                  'cfg_strength': ('fluxmusic', 'guidance_scale')},
    'llambada': {'style_prompt': ('llambada', 'caption'),
                 'duration_seconds': ('llambada', 'seconds')},
    'lumina_t2music': {'style_prompt': ('lumina_t2music', 'prompt'),
                       'seed': ('lumina_t2music', 'seed'),
                       'steps': ('lumina_t2music', 'num_inference_steps'),
                       'cfg_strength': ('lumina_t2music', 'cfg_scale')},
    'musecontrollite': {'steps': ('musecontrol', 'denoise_steps')},
    'musicldm': {'duration_seconds': ('musicldm', 'duration_seconds'),
                 'steps': ('musicldm', 'inference_steps'),
                 'cfg_strength': ('musicldm', 'guidance_scale')},
    'mustango': {'duration_seconds': ('mustango', 'duration_seconds'),
                 'cfg_strength': ('mustango', 'guidance_scale')},
    'openmusic': {'duration_seconds': ('openmusic', 'duration_seconds'),
                  'cfg_strength': ('openmusic', 'guidance_scale')},
    'songcomposer': {'style_prompt': ('songcomposer', 'question')},
    'songgen': {'duration_seconds': ('songgen', 'duration_seconds')},
    'stable_audio_open': {'duration_seconds': ('stable_audio_open', 'duration_seconds'),
                          'steps': ('stable_audio_open', 'inference_steps'),
                          'cfg_strength': ('stable_audio_open', 'guidance_scale')},
    'versband': {'reference_audio': ('versband', 'reference_audio_path'),
                 'duration_seconds': ('versband', 'duration_seconds'),
                 'steps': ('versband', 'inference_steps'),
                 'cfg_strength': ('versband', 'guidance_scale')},
    'yue2': {'steps': ('yue2', 'ode_steps'),
             'cfg_strength': ('yue2', 'guidance_scale')},
}


def _required_value(annotation: Any, name: str, root: Path) -> Any:
    '''Construct actual dataclass defaults even when a RunConfig field is required.'''
    if name in {'output_dir', 'checkpoints_dir', 'precompute_cache_dir'}:
        return root
    if name in {'project_name', 'name'}:
        return 'grid'
    if name == 'run_mode':
        return 'generate'
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        if type(None) in args:
            return None
        return _required_value(args[0], name, root)
    if origin is Literal:
        return args[0]
    if origin in (list, tuple, dict, set):
        return origin()
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _construct(annotation, root)
    if annotation is Path:
        return root
    if annotation is str:
        return 'grid'
    if annotation is int:
        return 1
    if annotation is float:
        return 1.0
    if annotation is bool:
        return False
    return None


def _construct(cls: type, root: Path) -> Any:
    hints = get_type_hints(cls)
    kwargs = {}
    for item in fields(cls):
        if not item.init or item.default is not MISSING or item.default_factory is not MISSING:
            continue
        kwargs[item.name] = _required_value(hints.get(item.name, item.type), item.name, root)
    return cls(**kwargs)


def _config(backend: str, root: Path) -> RunConfig:
    config = _construct(RunConfig, root)
    config.output_dir = root
    config.trainer.backend = backend
    if backend == 'chatmusician':
        from arrietty.config_chatmusician import INSTRUCTION_TUNED
        config.trainer.model_variant = next(key for key, tuned in INSTRUCTION_TUNED.items() if tuned)
    config.eval.style_prompt = 'stale style'
    config.eval.lyrics = 'stale lyrics'
    config.eval.reference_audio = root / 'stale-reference.wav'
    config.eval.seed = 999
    config.eval.duration_seconds = 23.5
    config.eval.steps = 87
    config.eval.cfg_strength = 8.5
    config.eval.audio_output = root / 'stale-output.wav'
    config.eval._requested_audio_output = Path('old-request')
    config.eval._output_bound = True
    config.eval.adapter_path = root / 'old-adapter'
    config.eval.checkpoint_step = 8
    config.eval.prompt_id = 'old-prompt'
    config.eval.prompt_suite = {'old': 'suite'}
    config.eval.compare_base = True
    config.eval.candidate_count = 3
    config.eval.evaluate_saved_checkpoints = True
    config.lora.target_modules = ['original']
    for field, suffix in BACKEND_OUTPUT_FIELDS.get(backend, {}).items():
        setattr(getattr(config, backend), field, root / ('stale' + suffix))
    return config


def _suite(backend: str) -> PromptSuite:
    case = {'id': 'case', 'style_prompt': 'case style', 'seeds': [17]}
    if backend in LYRICS:
        case['lyrics'] = '[verse]\ncase lyrics'
    if backend in REFERENCES:
        case['reference_audio'] = 'refs/example.wav'
    if backend in {'diffrhythm', 'diffrhythm2', 'songbloom'}:
        case['style_prompt'] = ''
    if backend in DURATION:
        case['duration_seconds'] = 4.5
    if backend in STEPS:
        case['steps'] = 13
    if backend in CFG:
        case['cfg_strength'] = 3.25
    return PromptSuite.from_dict({'version': 1, 'suite_id': 'suite', 'cases': [case]})


def _request(plan, root: Path, *, variant: str = 'adapter') -> GridRenderRequest:
    case = plan.suite.cases[0]
    return GridRenderRequest(
        suite_id=plan.suite.suite_id, suite_revision=plan.suite.revision,
        source_case_id=case.id, source_case_revision=case.revision,
        case_id='case-id', render_id='render-id', checkpoint_identity='checkpoint',
        checkpoint_path=root / 'checkpoint', checkpoint_step=123, checkpoint_label='step-123',
        seed=case.seeds[0], adapter_strength=plan.suite.adapter_strengths[0],
        variant=variant, base_identity='base-model' if variant == 'base' else None,
        style_prompt=case.style_prompt, lyrics=case.lyrics, reference_audio=case.reference_audio,
        duration_seconds=case.duration_seconds, steps=case.steps, cfg_strength=case.cfg_strength,
        output_dir=root / 'case-output',
    )


def _map(config, plan, request, adapter):
    return map_grid_render_config(config, request, validated=plan, resolved_adapter_path=adapter)


def _journal(config, root):
    record = types.SimpleNamespace(run_id='grid', project_name=config.project_name,
                                   model_variant=config.trainer.model_variant, backend=config.trainer.backend)
    return GenerationOutputs(types.SimpleNamespace(record=record), config, root, Path('samples'), root / 'samples')


def test_route_inventory_is_explicit():
    assert len(ROUTES) == 39
    assert SCALAR_ROUTES == set(ROUTES)


@pytest.mark.parametrize('backend', ROUTES)
def test_actual_executor_requests_and_config_mappings_for_every_declared_route(backend, tmp_path):
    root = tmp_path.resolve()
    config = _config(backend, root)
    before = copy.deepcopy(config)
    suite = _suite(backend)
    base = root / 'captured-suite-base'
    policy = ChatMusicianPromptPolicy('instruction', 'fixed input') if backend == 'chatmusician' else None
    plan = validate_grid_mapping(suite, config, suite_base=base, chatmusician_policy=policy)
    checkpoint = GridCheckpoint('checkpoint', root / 'checkpoint', 123, 'step-123')
    journal = _journal(config, root)
    seen = []

    def render(request):
        assert isinstance(request, GridRenderRequest)
        mapped = _map(config, plan, request, root / 'resolved-adapter')
        routed = journal.route_config(mapped)
        seen.append(mapped)
        assert mapped is not config and mapped.eval is not config.eval
        assert mapped.lora is not config.lora and mapped.trainer is not config.trainer
        assert mapped.run_mode == 'generate'
        assert mapped.eval.style_prompt == request.style_prompt
        assert mapped.eval.lyrics == request.lyrics
        reference = base / request.reference_audio if request.reference_audio else None
        assert mapped.eval.reference_audio == reference
        assert mapped.eval.seed == request.seed == 17
        for field in ('duration_seconds', 'steps', 'cfg_strength'):
            requested = getattr(request, field)
            assert getattr(mapped.eval, field) == (getattr(config.eval, field) if requested is None else requested)
        assert mapped.eval.adapter_path == root / 'resolved-adapter'
        assert mapped.eval.adapter_path != request.checkpoint_path
        assert mapped.eval.checkpoint_step == 123
        assert mapped.eval.prompt_id == 'case'
        assert mapped.eval.prompt_suite is None
        assert mapped.eval.compare_base is False and mapped.eval.candidate_count == 1
        assert mapped.eval.evaluate_saved_checkpoints is False
        assert mapped.eval.audio_output == request.output_dir
        assert mapped.eval._requested_audio_output is None and mapped.eval._output_bound is True
        for logical, (section, field) in BINDINGS.get(backend, {}).items():
            value = reference if logical == 'reference_audio' else getattr(request, logical)
            if logical in {'duration_seconds', 'steps', 'cfg_strength'} and value is None:
                value = getattr(getattr(config, section), field)
            assert getattr(getattr(mapped, section), field) == value
        if backend == 'chatmusician':
            assert mapped.chatmusician.instruction_input == 'fixed input'
        if backend == 'stable_audio3':
            assert mapped.stable_audio3.lora_strength == 1.0
        for field, suffix in BACKEND_OUTPUT_FIELDS.get(backend, {}).items():
            expected = request.output_dir / ('generated' + suffix)
            assert getattr(getattr(mapped, backend), field) == expected
            assert getattr(getattr(routed, backend), field) == expected
        # The executor validates this nonempty MIDI as output evidence only.
        output = request.output_dir / 'stub.mid'
        output.write_bytes(b'MThd-stub')
        return [output]

    result = execute_grid(plan.suite, [checkpoint], root / 'grid', render)
    assert result.counts.generated == 1 and len(seen) == 1
    assert config == before
    seen[0].lora.target_modules.append('changed')
    assert config.lora.target_modules == ['original']


def test_independent_copies_and_preserved_optional_defaults(tmp_path):
    root = tmp_path.resolve()
    config = _config('audioldm', root)
    config.audio_diffusion.duration_seconds = 19.0
    config.audio_diffusion.inference_steps = 91
    config.audio_diffusion.guidance_scale = 6.5
    suite = PromptSuite.from_dict({'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'only style', 'seeds': [4]},
    ]})
    plan = validate_grid_mapping(suite, config, suite_base=root / 'suite-base')
    request = _request(plan, root)
    before = copy.deepcopy(config)
    first = _map(config, plan, request, root / 'adapter')
    second = _map(config, plan, request, root / 'adapter')
    assert (first.audio_diffusion.duration_seconds, first.audio_diffusion.inference_steps,
            first.audio_diffusion.guidance_scale) == (19.0, 91, 6.5)
    assert (first.eval.duration_seconds, first.eval.steps, first.eval.cfg_strength) == (23.5, 87, 8.5)
    assert first.eval.lyrics == '' and first.eval.reference_audio is None
    assert first.audio_diffusion is not second.audio_diffusion
    assert first.lora.target_modules is not second.lora.target_modules
    first.lora.target_modules.append('first-only')
    first.audio_diffusion.guidance_scale = 100
    assert second.lora.target_modules == ['original']
    assert second.audio_diffusion.guidance_scale == 6.5
    assert config == before


def test_references_are_captured_and_fallbacks_are_cleared(tmp_path):
    root = tmp_path.resolve()
    base = root / 'suite-base'
    config = _config('musicgen_style', root)
    config.audiocraft.reference_audio = root / 'stale-section.wav'
    suite = PromptSuite.from_dict({'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'text', 'reference_audio': 'sub/../ref.wav', 'seeds': [1]},
    ]})
    plan = validate_grid_mapping(suite, config, suite_base=base)
    mapped = _map(config, plan, _request(plan, root), None)
    assert mapped.eval.reference_audio == base / 'ref.wav'
    assert mapped.audiocraft.reference_audio == base / 'ref.wav'
    assert config.audiocraft.reference_audio == root / 'stale-section.wav'

    no_reference = PromptSuite.from_dict({'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'text', 'seeds': [1]},
    ]})
    plan = validate_grid_mapping(no_reference, config, suite_base=base)
    request = replace(_request(plan, root), reference_audio='')
    mapped = _map(config, plan, request, None)
    assert mapped.eval.reference_audio is None and mapped.audiocraft.reference_audio is None
    assert mapped.eval.lyrics == ''


def test_output_dotted_directory_and_existing_journal_routing(tmp_path):
    root = tmp_path.resolve()
    config = _config('audiox', root)
    plan = validate_grid_mapping(_suite('audiox'), config, suite_base=root / 'base')
    request = replace(_request(plan, root), output_dir=root / 'case.v1')
    mapped = _map(config, plan, request, root / 'adapter')
    assert mapped.eval.audio_output == request.output_dir / 'output'
    journal = _journal(config, root)
    routed = journal.route_config(mapped)
    for field, suffix in BACKEND_OUTPUT_FIELDS.get('audiox', {}).items():
        path = getattr(routed.audiox, field)
        assert path == request.output_dir / 'output' / ('generated' + suffix)
        assert request.output_dir in path.parents
    assert mapped.audiox.seed == request.seed


def test_adapter_resolution_is_controller_owned(tmp_path):
    root = tmp_path.resolve()
    config = _config('audioldm', root)
    plan = validate_grid_mapping(_suite('audioldm'), config, suite_base=root / 'base')
    request = _request(plan, root)
    adapter = _map(config, plan, request, root / 'actual-adapter')
    assert adapter.eval.adapter_path == root / 'actual-adapter'
    assert adapter.eval.checkpoint_step == 123
    base = replace(request, variant='base', base_identity='base-model')
    without_adapter = _map(config, plan, base, None)
    zero_adapter = _map(config, plan, base, root / 'materialized-zero')
    assert without_adapter.eval.adapter_path is None
    assert zero_adapter.eval.adapter_path == root / 'materialized-zero'
    assert without_adapter.eval.checkpoint_step is None and zero_adapter.eval.checkpoint_step is None
    assert config.eval.adapter_path == root / 'old-adapter'


def test_stable_audio3_adapter_strength_is_not_cfg(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    config = _config('stable_audio3', root)
    before = copy.deepcopy(config)
    suite = PromptSuite.from_dict({'version': 1, 'suite_id': 'suite', 'adapter_strengths': [0.5],
                                   'cases': [{'id': 'case', 'style_prompt': 'text', 'seeds': [2],
                                              'cfg_strength': 4.75}]})
    record = backend_capabilities.capability_record('stable_audio3', 'generate', 'adapter_strength')
    assert record['status'] == backend_capabilities.SUPPORTED and record['verified'] is False
    assert any(item['source'] == 'src/arrietty/training/stable_audio3.py'
               and item['symbol'] == 'build_stable_audio3_generate_commands'
               for item in record['evidence'])
    plan = validate_grid_mapping(suite, config, suite_base=root / 'base')

    original = backend_capabilities._record_for
    for denied_status in (backend_capabilities.UNKNOWN, backend_capabilities.UNSUPPORTED):
        with monkeypatch.context() as patch:
            def denied(backend, operation, feature, *args, **kwargs):
                result = original(backend, operation, feature, *args, **kwargs)
                if (backend, operation, feature) == ('stable_audio3', 'generate', 'adapter_strength'):
                    return {**result, 'status': denied_status}
                return result

            patch.setattr(backend_capabilities, '_record_for', denied)
            assert backend_capabilities.capability_record(
                'stable_audio3', 'generate', 'adapter_strength',
            )['status'] == denied_status
            with pytest.raises(ConfigError) as rejected:
                validate_grid_mapping(suite, config, suite_base=root / 'base')
            assert 'adapter strength' in str(rejected.value).lower()

    request = _request(plan, root)
    adapter = _map(config, plan, request, root / 'adapter')
    assert adapter.stable_audio3.lora_strength == 0.5
    assert adapter.eval.cfg_strength == 4.75
    base_config = copy.deepcopy(config)
    base_config.stable_audio3.lora_strength = 0.0
    base_before = copy.deepcopy(base_config)
    base_request = replace(request, variant='base', base_identity='base-model')
    base = _map(base_config, plan, base_request, root / 'adapter')
    assert base.stable_audio3.lora_strength == 0.0
    assert base.eval.cfg_strength == 4.75
    assert config == before and base_config == base_before


def test_yue2_source_backed_fields_and_capability_gates(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    config = _config('yue2', root)
    config.yue2.ode_steps = 101
    config.yue2.guidance_scale = 9.0
    config.yue2.ar_scale = 0.4
    config.yue2.nar_scale = 0.6
    config.eval.ar_adapter_path = root / 'ar-adapter'
    config.eval.nar_adapter_path = root / 'nar-adapter'
    before = copy.deepcopy(config)
    suite = PromptSuite.from_dict({'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'text', 'lyrics': 'words', 'seeds': [31],
         'duration_seconds': 8, 'steps': 12, 'cfg_strength': 3.5},
    ]})
    for field in ('style_prompt', 'lyrics', 'seed', 'duration_seconds', 'steps', 'cfg_strength'):
        record = backend_capabilities.prompt_field_capability('yue2', field)
        assert record['status'] == backend_capabilities.SUPPORTED and record['verified'] is False
        assert any(item['source'] == 'src/arrietty/inference_capabilities.py'
                   and item['symbol'] == '_PROMPT_FIELDS' for item in record['evidence'])
    assert backend_capabilities.prompt_field_capability('yue2', 'reference_audio')['status'] == (
        backend_capabilities.UNSUPPORTED
    )
    plan = validate_grid_mapping(suite, config, suite_base=root / 'base')

    original = backend_capabilities._record_for
    for denied_status in (backend_capabilities.UNKNOWN, backend_capabilities.UNSUPPORTED):
        with monkeypatch.context() as patch:
            def denied(backend, operation, feature, *args, **kwargs):
                result = original(backend, operation, feature, *args, **kwargs)
                if (backend, operation, feature) == ('yue2', 'generate', 'prompt.steps'):
                    return {**result, 'status': denied_status}
                return result

            patch.setattr(backend_capabilities, '_record_for', denied)
            assert backend_capabilities.prompt_field_capability('yue2', 'steps')['status'] == denied_status
            with pytest.raises(ConfigError):
                validate_grid_mapping(suite, config, suite_base=root / 'base')

    mapped = _map(config, plan, _request(plan, root), root / 'bundle')
    assert (mapped.eval.style_prompt, mapped.eval.lyrics, mapped.eval.seed,
            mapped.eval.duration_seconds, mapped.eval.steps, mapped.eval.cfg_strength) == (
        'text', 'words', 31, 8, 12, 3.5,
    )
    assert mapped.yue2.ode_steps == 12 and mapped.yue2.guidance_scale == 3.5
    assert mapped.yue2.ar_scale == 0.4 and mapped.yue2.nar_scale == 0.6
    assert mapped.eval.ar_adapter_path == root / 'ar-adapter'
    assert mapped.eval.nar_adapter_path == root / 'nar-adapter'
    assert config == before

    base_config = copy.deepcopy(config)
    base_config.eval.ar_adapter_path = None
    base_config.eval.nar_adapter_path = None
    base_config.yue2.generation_mode = 'base'
    base_config.yue2.nar_companion = 'none'
    base_before = copy.deepcopy(base_config)
    base_request = _request(plan, root, variant='base')
    base = _map(base_config, plan, base_request, None)
    assert base.eval.adapter_path is None and base.eval.checkpoint_step is None
    assert base.eval.ar_adapter_path is None and base.eval.nar_adapter_path is None
    assert base.yue2.generation_mode == 'base' and base.yue2.nar_companion == 'none'
    assert base.yue2.ar_scale == 0.4 and base.yue2.nar_scale == 0.6
    assert config == before and base_config == base_before


def test_chatmusician_requires_explicit_instruction_policy(tmp_path):
    root = tmp_path.resolve()
    config = _config('chatmusician', root)
    suite = _suite('chatmusician')
    with pytest.raises(ConfigError, match='explicit prompt policy'):
        validate_grid_mapping(suite, config, suite_base=root / 'base')
    policy = ChatMusicianPromptPolicy('instruction_input', 'compose music')
    plan = validate_grid_mapping(suite, config, suite_base=root / 'base', chatmusician_policy=policy)
    mapped = _map(config, plan, _request(plan, root), root / 'adapter')
    assert mapped.chatmusician.instruction == 'compose music'
    assert mapped.chatmusician.instruction_input == 'case style'
    with pytest.raises(ConfigError):
        ChatMusicianPromptPolicy('unknown')


def test_whole_suite_validation_is_pure_and_rejects_late_invalid_cases(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    config = _config('audiox', root)
    before = copy.deepcopy(config)
    good = {'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'a', 'style_prompt': 'text', 'seeds': [1]},
    ]}
    bad = {'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'a', 'style_prompt': 'text', 'seeds': [1]},
        {'id': 'z', 'style_prompt': 'text', 'seeds': [2], 'duration_seconds': 5},
    ]}

    def forbidden(*args, **kwargs):
        raise AssertionError('validation must not inspect or create filesystem paths')

    with monkeypatch.context() as patch:
        for name in ('mkdir', 'open', 'resolve', 'is_file', 'exists'):
            patch.setattr(Path, name, forbidden)
        plan = validate_grid_mapping(good, config, suite_base=root / 'not-created')
        assert plan.suite.cases[0].id == 'a'
        with pytest.raises(ConfigError):
            validate_grid_mapping(bad, config, suite_base=root / 'not-created')
    assert config == before
    assert not (root / 'not-created').exists()


def test_unsupported_unknown_and_source_conflicts_fail_before_mapping(tmp_path):
    root = tmp_path.resolve()
    config = _config('audiox', root)
    before = copy.deepcopy(config)
    unknown_key = {'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'text', 'seeds': [1], 'temperature': 0.7},
    ]}
    with pytest.raises(ConfigError, match='unsupported field'):
        validate_grid_mapping(unknown_key, config, suite_base=root / 'base')
    unknown_backend = _config('not-a-route', root)
    with pytest.raises(ConfigError, match='Unknown or unmapped'):
        validate_grid_mapping(_suite('audiox'), unknown_backend, suite_base=root / 'base')
    oversized = {'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'text', 'seeds': [2**64]},
    ]}
    with pytest.raises(ConfigError, match='seed range'):
        validate_grid_mapping(oversized, config, suite_base=root / 'base')
    assert config == before

    for field in ('duration_seconds', 'cfg_strength'):
        control = _config('musecontrollite', root)
        suite = {'version': 1, 'suite_id': 'suite', 'cases': [
            {'id': 'case', 'style_prompt': 'text', 'seeds': [1], field: 2.0},
        ]}
        with pytest.raises(ConfigError, match=f'field.*{field}.*unsupported'):
            validate_grid_mapping(suite, control, suite_base=root / 'base')
    songbloom = _config('songbloom', root)
    with pytest.raises(ConfigError, match='does not consume ordinary style text'):
        validate_grid_mapping({'version': 1, 'suite_id': 'suite', 'cases': [
            {'id': 'case', 'style_prompt': 'ordinary prose', 'seeds': [1]},
        ]}, songbloom, suite_base=root / 'base')
    diff = _config('diffrhythm2', root)
    with pytest.raises(ConfigError, match='overrides style_prompt'):
        validate_grid_mapping({'version': 1, 'suite_id': 'suite', 'cases': [
            {'id': 'case', 'style_prompt': 'text', 'reference_audio': 'ref.wav', 'seeds': [1]},
        ]}, diff, suite_base=root / 'base')
    versband = _config('versband', root)
    plan = validate_grid_mapping({'version': 1, 'suite_id': 'suite', 'cases': [
        {'id': 'case', 'style_prompt': 'text', 'reference_audio': 'ref.wav', 'seeds': [1]},
    ]}, versband, suite_base=root / 'base')
    mapped = _map(versband, plan, _request(plan, root), None)
    assert mapped.eval.reference_audio == root / 'base' / 'ref.wav'
    assert mapped.versband.reference_audio_path == mapped.eval.reference_audio


def test_request_mismatch_and_bad_output_leave_source_unchanged(tmp_path):
    root = tmp_path.resolve()
    config = _config('audiox', root)
    before = copy.deepcopy(config)
    plan = validate_grid_mapping(_suite('audiox'), config, suite_base=root / 'base')
    request = _request(plan, root)
    with pytest.raises(ConfigError, match='differs from the validated suite'):
        _map(config, plan, replace(request, style_prompt='different'), None)
    with pytest.raises(ConfigError, match='absolute Path'):
        _map(config, plan, replace(request, output_dir=Path('relative')), None)
    with pytest.raises(ConfigError, match='absolute Path'):
        _map(config, plan, request, Path('relative-adapter'))
    assert config == before


def _same_numpy_state(left, right):
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and left[2:] == right[2:]


def test_python_numpy_rng_repeatability_and_exception_restoration():
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    with pytest.raises(RuntimeError, match='renderer failed'):
        with isolated_global_rng(123):
            first = (random.random(), np.random.random())
            raise RuntimeError('renderer failed')
    assert random.getstate() == python_before
    assert _same_numpy_state(np.random.get_state(), numpy_before)
    with isolated_global_rng(123):
        second = (random.random(), np.random.random())
    assert first == second
    assert random.getstate() == python_before
    assert _same_numpy_state(np.random.get_state(), numpy_before)


class _FakeGenerator:
    def __init__(self):
        self.state = 71

    def manual_seed(self, seed):
        self.state = seed


class _FakeCuda:
    def __init__(self, initialized):
        self.initialized = initialized
        self.states = ['gpu0-before', 'gpu1-before']
        self.calls = []

    def is_initialized(self):
        return self.initialized

    def get_rng_state_all(self):
        assert self.initialized
        self.calls.append('get')
        return list(self.states)

    def manual_seed_all(self, seed):
        assert self.initialized
        self.calls.append('seed')
        self.states = [f'{seed}-0', f'{seed}-1']

    def set_rng_state_all(self, states):
        assert self.initialized
        self.calls.append('set')
        self.states = list(states)


def _fake_torch(initialized):
    module = types.ModuleType('torch')
    module.default_generator = _FakeGenerator()
    module.cuda = _FakeCuda(initialized)
    module.get_rng_state = lambda: module.default_generator.state
    module.set_rng_state = lambda state: setattr(module.default_generator, 'state', state)
    return module


class _FakeCudaGenerator:
    def __init__(self, cuda, index):
        self.cuda = cuda
        self.index = index

    def manual_seed(self, seed):
        self.cuda.calls.append(('seed', self.index))
        self.cuda.states[self.index] = f'{seed}-{self.index}'
        return self


class _SelectedFakeCuda(_FakeCuda):
    def __init__(self, initialized):
        super().__init__(initialized)
        self.current = 1
        self.default_generators = tuple(_FakeCudaGenerator(self, index) for index in range(2))

    def current_device(self):
        return self.current

    def get_rng_state(self, index):
        assert self.initialized
        self.calls.append(('get', index))
        return self.states[index]

    def set_rng_state(self, state, index):
        assert self.initialized
        self.calls.append(('set', index))
        self.states[index] = state

    def manual_seed(self, seed):
        self.default_generators[self.current].manual_seed(seed)


def _selected_fake_torch(initialized):
    module = _fake_torch(initialized)
    module.cuda = _SelectedFakeCuda(initialized)

    def manual_seed(seed):
        module.cuda.manual_seed_all(seed)
        module.default_generator.manual_seed(seed)
        return module.default_generator

    module.manual_seed = manual_seed
    return module


def test_explicit_cpu_scope_ignores_initialized_cuda_and_broadcast_seeds(monkeypatch):
    torch = _selected_fake_torch(True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    cuda_before = list(torch.cuda.states)
    seed_all_before = torch.cuda.manual_seed_all
    seed_current_before = torch.cuda.manual_seed
    with pytest.raises(RuntimeError, match='cpu renderer'):
        with isolated_global_rng(44, require_torch=True, cuda_devices=()):
            assert torch.default_generator.state == 44
            torch.manual_seed(99)
            torch.cuda.manual_seed(100)
            assert torch.default_generator.state == 99
            assert torch.cuda.states == cuda_before and torch.cuda.calls == []
            random.random()
            np.random.random()
            raise RuntimeError('cpu renderer')
    assert torch.default_generator.state == 71
    assert torch.cuda.states == cuda_before and torch.cuda.calls == []
    assert torch.cuda.manual_seed_all == seed_all_before
    assert torch.cuda.manual_seed == seed_current_before
    assert random.getstate() == python_before
    assert _same_numpy_state(np.random.get_state(), numpy_before)


def test_explicit_gpu_scope_touches_only_selected_and_restores_on_exception(monkeypatch):
    torch = _selected_fake_torch(True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    cuda_before = list(torch.cuda.states)
    with pytest.raises(RuntimeError, match='gpu renderer'):
        with isolated_global_rng(44, require_torch=True, require_cuda=True, cuda_devices=(1,)):
            assert torch.cuda.states == ['gpu0-before', '44-1']
            torch.manual_seed(45)
            torch.cuda.manual_seed_all(46)
            torch.cuda.manual_seed(47)
            assert torch.cuda.states == ['gpu0-before', '47-1']
            torch.cuda.current = 0
            with pytest.raises(ConfigError, match='outside the selected RNG scope'):
                torch.cuda.manual_seed(48)
            torch.cuda.current = 1
            random.random()
            np.random.random()
            raise RuntimeError('gpu renderer')
    assert torch.default_generator.state == 71
    assert torch.cuda.states == cuda_before
    assert torch.cuda.calls == [
        ('get', 1), ('seed', 1), ('seed', 1), ('seed', 1), ('seed', 1), ('set', 1),
    ]
    assert random.getstate() == python_before
    assert _same_numpy_state(np.random.get_state(), numpy_before)


@pytest.mark.parametrize('devices', [(-1,), (True,), (1, 1), [1, '0'], 'cuda:1'])
def test_explicit_cuda_selection_rejects_invalid_indices_before_state_access(monkeypatch, devices):
    torch = _selected_fake_torch(True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    with pytest.raises(ConfigError, match='cuda_devices'):
        with isolated_global_rng(3, require_torch=True, cuda_devices=devices):
            pass
    assert torch.cuda.calls == [] and torch.cuda.states == ['gpu0-before', 'gpu1-before']


def test_explicit_cuda_selection_requires_initialized_known_device(monkeypatch):
    torch = _selected_fake_torch(False)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    with pytest.raises(ConfigError, match='already be initialized'):
        with isolated_global_rng(3, cuda_devices=(1,)):
            pass
    assert torch.cuda.calls == [] and not torch.cuda.initialized
    torch.cuda.initialized = True
    with pytest.raises(ConfigError, match='selected CUDA generators'):
        with isolated_global_rng(3, cuda_devices=(2,)):
            pass
    with pytest.raises(ConfigError, match='requires at least one selected CUDA device'):
        with isolated_global_rng(3, require_cuda=True, cuda_devices=()):
            pass
    assert torch.cuda.calls == [] and torch.cuda.states == ['gpu0-before', 'gpu1-before']
    monkeypatch.setitem(sys.modules, 'torch', None)
    with pytest.raises(ConfigError, match='already be loaded'):
        with isolated_global_rng(3, cuda_devices=(1,)):
            pass


def test_loaded_torch_cpu_and_initialized_cuda_restore_on_exception(monkeypatch):
    torch = _fake_torch(True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    with pytest.raises(RuntimeError, match='boom'):
        with isolated_global_rng(44, require_torch=True, require_cuda=True):
            assert torch.default_generator.state == 44
            assert torch.cuda.states == ['44-0', '44-1']
            random.random()
            np.random.random()
            raise RuntimeError('boom')
    assert torch.default_generator.state == 71
    assert torch.cuda.states == ['gpu0-before', 'gpu1-before']
    assert torch.cuda.calls == ['get', 'seed', 'set']
    assert random.getstate() == python_before
    assert _same_numpy_state(np.random.get_state(), numpy_before)


def test_no_lazy_torch_import_or_cuda_initialization(monkeypatch):
    torch = _fake_torch(False)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    with isolated_global_rng(3, require_torch=True):
        assert torch.default_generator.state == 3
    assert torch.default_generator.state == 71 and torch.cuda.calls == []
    with pytest.raises(ConfigError, match='already be initialized'):
        with isolated_global_rng(3, require_cuda=True):
            pass
    assert torch.cuda.calls == []

    monkeypatch.setitem(sys.modules, 'torch', None)
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('RNG context must not import Torch')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded)
    with isolated_global_rng(5):
        random.random()
        np.random.random()
    with pytest.raises(ConfigError, match='already be loaded'):
        with isolated_global_rng(5, require_torch=True):
            pass


def test_late_torch_load_is_reported_and_other_rngs_restored(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    with pytest.raises(ConfigError, match='loaded inside'):
        with isolated_global_rng(7):
            monkeypatch.setitem(sys.modules, 'torch', _fake_torch(False))
    assert random.getstate() == python_before
    assert _same_numpy_state(np.random.get_state(), numpy_before)


def test_real_torch_cpu_rng_when_available():
    try:
        import torch
    except (ImportError, OSError):
        pytest.skip('Torch is not available')
    if torch.cuda.is_initialized():
        pytest.skip('CPU-only test does not touch an already initialized CUDA runtime')
    before = torch.get_rng_state()
    with isolated_global_rng(1234, require_torch=True):
        first = torch.rand(4)
    assert torch.equal(torch.get_rng_state(), before)
    with isolated_global_rng(1234, require_torch=True):
        second = torch.rand(4)
    assert torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), before)
    assert not torch.cuda.is_initialized()
