from __future__ import annotations

import json
import sys
import types
from contextlib import nullcontext
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from arrietty.backend_capabilities import SUPPORTED, UNSUPPORTED, prompt_field_capability
from arrietty.config import ConfigError, RunConfig
from arrietty.config_llambada import validate_llambada_config
from arrietty.config_versband import validate_versband_config
from arrietty.inference_capabilities import inference_capabilities, supports_reference_audio, unsupported_prompt_fields
from arrietty.model_backends.registry import get_backend_module
from arrietty.prompt_suites import compile_prompt_suite, suite_preview_diagnostic
from arrietty.training.evaluation_grid import GridRenderRequest
from arrietty.training.evaluation_grid_config import map_grid_render_config
from arrietty.training.evaluation_grid_runtime import preflight_grid


_VARIANTS = {
    'musecontrollite': 'musecontrollite-stable-audio-open-1.0',
    'songbloom': 'songbloom_full_150s',
    'llambada': 'llambada-v0.1',
    'versband': 'accompband',
}


def _config(root: Path, backend: str, cases: list[dict], *, manifest: Path | None = None) -> RunConfig:
    root = root.resolve()
    return RunConfig.from_dict({
        'project_name': 'routes', 'output_dir': str(root / 'output'), 'run_mode': 'generate',
        'dataset': {'manifest_csv': str(manifest) if manifest is not None else None, 'max_duration': 20},
        'trainer': {
            'backend': backend, 'model_variant': _VARIANTS[backend],
            'vendor_repo': str(root / 'vendor'), 'checkpoints_dir': str(root / 'models'),
            'device': 'cuda:0' if backend == 'musecontrollite' else 'cpu', 'precision': 'fp32',
        },
        'eval': {
            'adapter_path': str(root / 'adapter'), 'prompt_suite_base_dir': str(root),
            'prompt_suite': {'version': 1, 'suite_id': 'routes', 'cases': cases},
        },
    }, base_dir=root, validate=False)


def _mapped(config: RunConfig, plan, case_id: str):
    case = next(item for item in plan.suite.cases if item.id == case_id)
    request = GridRenderRequest(
        suite_id=plan.suite.suite_id, suite_revision=plan.suite.revision,
        source_case_id=case.id, source_case_revision=case.revision,
        case_id='case-id', render_id='render-id', checkpoint_identity='checkpoint',
        checkpoint_path=config.output_dir.parent / 'checkpoint', checkpoint_step=1,
        checkpoint_label='selected', seed=case.seeds[0],
        adapter_strength=plan.suite.adapter_strengths[0], variant='adapter', base_identity=None,
        style_prompt=case.style_prompt, lyrics=case.lyrics, reference_audio=case.reference_audio,
        duration_seconds=case.duration_seconds, steps=case.steps, cfg_strength=case.cfg_strength,
        output_dir=config.output_dir / 'case' / case.id,
    )
    return map_grid_render_config(config, request, validated=plan, resolved_adapter_path=config.eval.adapter_path)


def _diagnostic(config: RunConfig):
    compiled = compile_prompt_suite(config.eval.prompt_suite, backend=config.trainer.backend)
    return suite_preview_diagnostic(
        compiled, backend=config.trainer.backend, node_id='suite', checkpoint_count=1,
        compare_base=False, compare_base_once=True, legacy_seeds_per_prompt=1,
        binding={'mode': 'standalone'},
    )


@pytest.mark.parametrize(('backend', 'supported', 'unsupported'), [
    ('musecontrollite', ('style_prompt', 'seed', 'steps', 'candidate_count'),
     ('lyrics', 'reference_audio', 'duration_seconds', 'cfg_strength')),
    ('songbloom', ('lyrics', 'reference_audio', 'duration_seconds', 'seed', 'steps', 'cfg_strength'),
     ('style_prompt',)),
    ('llambada', ('style_prompt', 'seed', 'duration_seconds'), ('temperature',)),
    ('versband', ('style_prompt', 'reference_audio', 'duration_seconds', 'seed', 'steps', 'cfg_strength'), ()),
])
def test_capability_records_are_consistent_and_unverified(backend, supported, unsupported):
    for field in supported:
        record = prompt_field_capability(backend, field)
        assert record['status'] == SUPPORTED and record['verified'] is False
    for field in unsupported:
        record = prompt_field_capability(backend, field)
        assert record['status'] == UNSUPPORTED and record['verified'] is False
    reference = prompt_field_capability(backend, 'reference_audio')
    expected = backend in {'songbloom', 'versband'}
    assert supports_reference_audio(backend) is expected
    assert reference['status'] == (SUPPORTED if expected else UNSUPPORTED)
    assert any(item['symbol'] == '_REFERENCE_AUDIO_BACKENDS' and 'agrees' in item['detail']
               for item in reference['evidence'])


def test_labels_and_declared_generate_validators():
    assert 'independent control CFG' in inference_capabilities('musecontrollite')
    assert 'prompt audio' in inference_capabilities('songbloom')
    assert unsupported_prompt_fields('musecontrollite', ['style_prompt', 'duration_seconds', 'steps', 'cfg_strength']) == [
        'duration_seconds', 'cfg_strength',
    ]
    assert unsupported_prompt_fields('songbloom', ['style_prompt', 'reference_audio']) == ['style_prompt']
    assert get_backend_module('llambada').CONFIG_VALIDATOR is validate_llambada_config
    assert get_backend_module('versband').CONFIG_VALIDATOR is validate_versband_config


def _muse_manifest(root: Path, control: str = 'control.wav') -> Path:
    for name in ('control.wav', 'fallback.wav', 'other.wav'):
        (root / name).write_bytes(b'fixture')
    manifest = root / 'muse.csv'
    manifest.write_text(
        'audio_path,control,caption\n'
        f'fallback.wav,{control},training row caption\n'
        'other.wav,other.wav,second row caption\n', encoding='utf-8',
    )
    return manifest


def test_muse_suite_maps_and_forwards_distinct_text_with_shared_first_row_control(tmp_path, monkeypatch):
    from arrietty.training import musecontrollite as muse

    manifest = _muse_manifest(tmp_path)
    config = _config(tmp_path, 'musecontrollite', [
        {'id': 'a', 'style_prompt': 'warm strings', 'seeds': [3], 'steps': 9},
        {'id': 'b', 'style_prompt': 'bright piano', 'seeds': [7], 'steps': 13},
    ], manifest=manifest)
    config.musecontrol.reference_audio_column = 'control'
    config.musecontrol.guidance_text = 3.75
    config.musecontrol.guidance_control = 1.25
    config.musecontrol.guidance_audio = 0.5
    config.musecontrol.audio_mask_end_seconds = 19
    before = deepcopy(config.to_dict())
    plan = preflight_grid(config)
    diagnostic = _diagnostic(config)
    assert diagnostic['status'] == 'available'
    assert 'first manifest row' in diagnostic['message'] and 'case text is separate' in diagnostic['message']
    assert muse._first_reference(config) == tmp_path / 'control.wav'

    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    for name in ('model.safetensors', 'model_1.safetensors'):
        (adapter / name).write_bytes(b'fixture')
    vendor = tmp_path / 'vendor'
    vendor.mkdir()
    (vendor / 'MuseControlLite_setup.py').write_text('', encoding='utf-8')
    payloads = []

    def intercept(command, cwd, env, log_event, stage):
        assert stage == 'inference' and command[-1] == 'inference'
        assert cwd.is_dir()
        payload = json.loads(Path(command[command.index('--config') + 1]).read_text(encoding='utf-8'))
        payloads.append(payload)
        generated = Path(payload['output_dir']) / 'test_0.wav'
        generated.parent.mkdir(parents=True)
        generated.write_bytes(b'boundary fixture')

    monkeypatch.setattr(muse, '_run', intercept)
    monkeypatch.setattr(muse, 'python_executable', lambda: 'python')
    mapped = []
    for case_id in ('a', 'b'):
        item = _mapped(config, plan, case_id)
        mapped.append(item)
        muse.generate_musecontrollite(item, run_dir=tmp_path / ('work-' + case_id),
                                      log_event=lambda *args: None, update_metrics=lambda *args: None)
        assert (item.eval.audio_output / 'musecontrollite.wav').is_file()
    assert [(p['text'], p['seed'], p['denoise_step']) for p in payloads] == [
        (['warm strings'], 3, 9), (['bright piano'], 7, 13),
    ]
    assert all(p['audio_files'] == [str(tmp_path / 'control.wav')] and p['no_text'] is False for p in payloads)
    assert all((p['guidance_scale_text'], p['guidance_scale_con'], p['guidance_scale_audio']) == (3.75, 1.25, 0.5)
               and p['audio_mask_end_seconds'] == 19 for p in payloads)
    assert all('training row caption' not in p['text'] for p in payloads)
    blank = deepcopy(mapped[0])
    blank.eval.style_prompt = ''
    assert muse._inference_payload(blank, adapter, tmp_path / 'control.wav', tmp_path)['text'] == ['instrumental music']
    blank.eval.style_prompt = '  '
    assert muse._inference_payload(blank, adapter, tmp_path / 'control.wav', tmp_path)['text'] == ['  ']
    assert config.to_dict() == before


def test_muse_included_vendor_forwards_prompt_and_respects_no_text(tmp_path, monkeypatch):
    from arrietty.musecontrol_runner import _execute_vendor_script
    from arrietty.training import musecontrollite as muse

    manifest = _muse_manifest(tmp_path)
    config = _config(tmp_path, 'musecontrollite', [
        {'id': 'case', 'style_prompt': 'case text', 'seeds': [23], 'steps': 11},
    ], manifest=manifest)
    config.musecontrol.reference_audio_column = 'control'
    mapped = _mapped(config, preflight_grid(config), 'case')
    payload = muse._inference_payload(mapped, tmp_path / 'adapter', muse._first_reference(config), tmp_path / 'probe')
    without_text = {**payload, 'no_text': True, 'output_dir': str(tmp_path / 'no-text')}
    model_calls, seeds = [], []

    class Wave:
        @property
        def T(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return [0.0]

    class PipelineProbe:
        vae = types.SimpleNamespace(sampling_rate=44100)

        def to(self, device):
            return self

        def __call__(self, **kwargs):
            model_calls.append(kwargs)
            return types.SimpleNamespace(audios=[Wave()])

    class GeneratorProbe:
        def manual_seed(self, seed):
            seeds.append(seed)
            return self

    torch = types.ModuleType('torch')
    torch.float32, torch.float16 = 'float32', 'float16'
    torch.no_grad, torch.Generator = nullcontext, GeneratorProbe
    soundfile = types.ModuleType('soundfile')
    soundfile.write = lambda *args, **kwargs: None
    setup = types.ModuleType('MuseControlLite_setup')
    setup.initialize_condition_extractors = lambda *_: (None, None)
    setup.setup_MuseControlLite = lambda *_: PipelineProbe()
    setup.process_musical_conditions = lambda *_: ('music-condition', 'audio-condition')
    setup.evaluate_and_plot_results = lambda *_: (0, 0, 0)
    setup.load_audio_file = lambda *_: None
    shim = types.ModuleType('config_inference')
    current = {'config': payload}
    shim.get_config = lambda: current['config']
    source = Path(__file__).resolve().parents[1] / 'vendor' / 'MuseControlLite' / 'MuseControlLite_inference.py'
    with monkeypatch.context() as patch:
        for name, module in (('torch', torch), ('soundfile', soundfile), ('numpy', types.ModuleType('numpy')),
                             ('MuseControlLite_setup', setup), ('config_inference', shim)):
            patch.setitem(sys.modules, name, module)
        patch.setenv('CUDA_VISIBLE_DEVICES', 'test-only')
        _execute_vendor_script(source, payload)
        current['config'] = without_text
        _execute_vendor_script(source, without_text)
    assert payload['no_text'] is False
    assert [call['prompt'] for call in model_calls] == ['case text', '']
    assert [call['num_inference_steps'] for call in model_calls] == [11, 11]
    assert seeds == [23, 23]
    assert (Path(without_text['output_dir']) / 'description.txt').read_text().strip() == 'case text'


@pytest.mark.parametrize(('field', 'value'), [
    ('lyrics', 'words'), ('reference_audio', 'case.wav'), ('duration_seconds', 5), ('cfg_strength', 2),
])
def test_muse_rejects_unmapped_case_controls_before_outputs(tmp_path, field, value):
    manifest = _muse_manifest(tmp_path)
    case = {'id': 'case', 'style_prompt': 'text', 'seeds': [1], field: value}
    config = _config(tmp_path, 'musecontrollite', [case], manifest=manifest)
    config.musecontrol.reference_audio_column = 'control'
    with pytest.raises(ConfigError) as caught:
        preflight_grid(config)
    assert field in str(caught.value) and 'unsupported' in str(caught.value)
    assert not config.output_dir.exists()


@pytest.mark.parametrize(('owner', 'name', 'value', 'message'), [
    ('trainer', 'model_variant', 'wrong', 'Stable Audio'),
    ('trainer', 'vendor_repo', None, 'official source'),
    ('musecontrol', 'condition_types', ('unknown',), 'conditions must'),
    ('musecontrol', 'stereo_melody', True, 'Stereo melody'),
    ('musecontrol', 'denoise_steps', 0, 'positive denoise'),
    ('dataset', 'max_duration', 48, 'at most 47'),
])
def test_muse_suite_applies_existing_native_constraints(tmp_path, owner, name, value, message):
    manifest = _muse_manifest(tmp_path)
    config = _config(tmp_path, 'musecontrollite', [{'id': 'case', 'style_prompt': 'text', 'seeds': [1]}], manifest=manifest)
    config.musecontrol.reference_audio_column = 'control'
    if name == 'stereo_melody':
        config.musecontrol.condition_types = ('melody', 'rhythm')
    setattr(getattr(config, owner), name, value)
    with pytest.raises(ConfigError, match=message):
        preflight_grid(config)
    assert not config.output_dir.exists()


def test_muse_preflight_checks_actual_selection_and_fallback(tmp_path):
    from arrietty.training.musecontrollite import _first_reference

    manifest = _muse_manifest(tmp_path, 'missing.wav')
    config = _config(tmp_path, 'musecontrollite', [{'id': 'case', 'style_prompt': 'text', 'seeds': [1]}], manifest=manifest)
    config.musecontrol.reference_audio_column = 'control'
    with pytest.raises(ConfigError, match='control audio file') as caught:
        preflight_grid(config)
    assert str(tmp_path / 'missing.wav') in str(caught.value)
    _muse_manifest(tmp_path, '')
    assert _first_reference(config) == tmp_path / 'fallback.wav'
    preflight_grid(config)
    manifest.write_text('audio_path,control,caption\n,,first\nother.wav,other.wav,second\n', encoding='utf-8')
    with pytest.raises(ConfigError, match='first manifest row'):
        preflight_grid(config)
    manifest.unlink()
    with pytest.raises(ConfigError, match='cannot read control-audio manifest'):
        preflight_grid(config)
    assert not config.output_dir.exists()


def _songbloom_module(monkeypatch, calls):
    class Wave:
        def __init__(self, path):
            self.path = path

        def to(self, device):
            return self

    torch = types.ModuleType('torch')
    torch.zeros = lambda *shape, device=None: ('silence', shape, device)
    audio = types.ModuleType('torchaudio')

    def load(path):
        calls.append(('load', path))
        return Wave(path), 8000

    def resample(wave, source, target):
        calls.append(('resample', source, target))
        return wave

    audio.load = load
    audio.functional = types.SimpleNamespace(resample=resample)
    pos = types.ModuleType('arrietty.songbloom_pos_assets')
    pos.with_songbloom_pos = lambda fn: fn
    support = types.ModuleType('arrietty.training.songbloom_support')
    support.SongBloomBootstrap = object
    support.bootstrap_songbloom_model = lambda *args, **kwargs: None
    support.precision_dtype = lambda *args, **kwargs: None
    peft = types.ModuleType('peft')
    peft.load_peft_weights = lambda *args, **kwargs: None
    peft.set_peft_model_state_dict = lambda *args, **kwargs: None
    sampler = types.ModuleType('arrietty.vendors.songbloom.models.songbloom.songbloom_pl')
    sampler.SongBloom_Sampler = object
    for name, module in (('torch', torch), ('torchaudio', audio), ('arrietty.songbloom_pos_assets', pos),
                         ('arrietty.training.songbloom_support', support), ('peft', peft),
                         ('arrietty.vendors.songbloom.models.songbloom.songbloom_pl', sampler)):
        monkeypatch.setitem(sys.modules, name, module)
    source = Path(__file__).resolve().parents[1] / 'src' / 'arrietty' / 'training' / 'songbloom_generate.py'
    spec = spec_from_file_location('songbloom_boundary_fixture', source)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_songbloom_suite_and_scalar_audio_prompt_boundary(tmp_path, monkeypatch):
    reference, legacy = tmp_path / 'reference.wav', tmp_path / 'legacy.wav'
    reference.write_bytes(b'reference')
    legacy.write_bytes(b'legacy')
    config = _config(tmp_path, 'songbloom', [
        {'id': 'ref', 'reference_audio': 'reference.wav', 'lyrics': 'words', 'seeds': [5],
         'duration_seconds': 4, 'steps': 4, 'cfg_strength': 2},
    ])
    mapped = _mapped(config, preflight_grid(config), 'ref')
    assert mapped.eval.reference_audio == reference and mapped.eval.style_prompt == ''
    assert _diagnostic(config)['status'] == 'available'
    lyrics_only = _config(tmp_path, 'songbloom', [{'id': 'lyrics', 'lyrics': 'la', 'seeds': [2]}])
    lyrics_mapped = _mapped(lyrics_only, preflight_grid(lyrics_only), 'lyrics')
    with pytest.raises(ConfigError, match='use reference_audio'):
        compile_prompt_suite({'version': 1, 'suite_id': 'bad', 'cases': [
            {'id': 'text', 'style_prompt': 'ordinary prose', 'seeds': [1]},
        ]}, backend='songbloom')

    calls = []
    loader = _songbloom_module(monkeypatch, calls)._load_style_prompt
    assert loader(mapped.eval.reference_audio, mapped.eval.style_prompt, 16000, 'cpu').path == str(reference)
    assert calls == [('load', str(reference)), ('resample', 8000, 16000)]
    calls.clear()
    assert loader(reference, str(legacy), 16000, 'cpu').path == str(reference)
    assert calls[0] == ('load', str(reference))
    calls.clear()
    assert loader(None, str(legacy), 16000, 'cpu').path == str(legacy)
    assert calls[0] == ('load', str(legacy))
    calls.clear()
    assert loader(lyrics_mapped.eval.reference_audio, lyrics_mapped.eval.style_prompt, 16000, 'cpu') == (
        'silence', (1, 16000), 'cpu',
    )
    assert loader(None, 'ordinary style prose', 16000, 'cpu') == ('silence', (1, 16000), 'cpu')
    with pytest.raises(ConfigError, match='reference audio does not exist'):
        loader(tmp_path / 'missing.wav', str(legacy), 16000, 'cpu')
    assert calls == []


@pytest.mark.parametrize('seconds', [1.0, 10.0])
def test_llambada_case_duration_and_omission(seconds, tmp_path):
    config = _config(tmp_path, 'llambada', [
        {'id': 'case', 'style_prompt': 'caption', 'seeds': [7], 'duration_seconds': seconds},
    ])
    config.llambada.seconds = 6.5
    config.llambada.semantic_temperature = 0.7
    config.llambada.coarse_temperature = 1.2
    mapped = _mapped(config, preflight_grid(config), 'case')
    assert mapped.llambada.seconds == seconds and mapped.llambada.caption == 'caption'
    assert mapped.eval.seed == 7
    assert (mapped.llambada.semantic_temperature, mapped.llambada.coarse_temperature) == (0.7, 1.2)
    assert _diagnostic(config)['status'] == 'available'
    omitted = _config(tmp_path, 'llambada', [{'id': 'case', 'style_prompt': 'caption', 'seeds': [7]}])
    omitted.llambada.seconds = 6.5
    mapped_omitted = _mapped(omitted, preflight_grid(omitted), 'case')
    assert mapped_omitted.llambada.seconds == 6.5 and mapped_omitted.eval.duration_seconds == 30.0


@pytest.mark.parametrize('seconds', [0.5, 10.01])
def test_llambada_out_of_range_case_fails_mapped_validation(tmp_path, seconds):
    config = _config(tmp_path, 'llambada', [
        {'id': 'case', 'style_prompt': 'caption', 'seeds': [1], 'duration_seconds': seconds},
    ])
    config.validate()
    assert _diagnostic(config)['status'] == 'unavailable'
    with pytest.raises(ConfigError, match='llambada.seconds must be in'):
        preflight_grid(config)
    assert not config.output_dir.exists()


def test_llambada_native_wrapper_uses_mapped_seconds_and_stage_controls(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from arrietty.training import llambada

    config = _config(tmp_path, 'llambada', [
        {'id': 'case', 'style_prompt': 'case caption', 'seeds': [7], 'duration_seconds': 3.25},
    ])
    config.llambada.semantic_temperature, config.llambada.coarse_temperature = 0.7, 1.2
    config.llambada.mix_vocal = False
    config.llambada.vocal_path = tmp_path / 'vocal.wav'
    config.llambada.vocal_path.write_bytes(b'fixture')
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    (adapter / 'adapter_config.json').write_text(json.dumps({'stage': 'semantic'}), encoding='utf-8')
    mapped = _mapped(config, preflight_grid(config), 'case')
    trace = {'stages': {}}

    def prepare(path, seconds):
        trace['clip'] = (path, seconds)
        return {'mert': torch.zeros(8), 'encodec': torch.zeros(8)}

    class Codec:
        def __call__(self, audio):
            return None, torch.zeros((1, 4, 3), dtype=torch.long)

        def decode_from_codebook_indices(self, indices):
            return torch.ones((1, 1, 11 * 24000))

    def clap(*, text_input):
        trace['caption'] = text_input
        return torch.zeros((1, 3), dtype=torch.long)

    tokenizers = types.SimpleNamespace(
        wav2vec=lambda *args, **kwargs: torch.zeros((1, 3), dtype=torch.long),
        codec=Codec(), clap=clap,
    )

    class Stage:
        def __init__(self, stage):
            self.stage = stage
            self.base_transformer = self

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            trace['stages'][self.stage] = kwargs
            return torch.zeros((1, 4), dtype=torch.long)

    monkeypatch.setattr(llambada, 'prepare_clip', prepare)
    monkeypatch.setattr(llambada, '_seed', lambda seed: trace.update(seed=seed))
    monkeypatch.setattr(llambada, 'vendor_root', lambda config: tmp_path)
    monkeypatch.setattr(llambada, 'roberta_dir', lambda path: None)
    monkeypatch.setattr(llambada, 'vendor_context', lambda *args: nullcontext(object()))
    monkeypatch.setattr(llambada, 'build_tokenizers', lambda *args: tokenizers)
    monkeypatch.setattr(llambada, 'build_transformer', lambda upstream, config, stage: stage)
    monkeypatch.setattr(llambada, 'load_adapter', lambda *args: None)
    monkeypatch.setattr(llambada, 'wrap_stage', lambda upstream, stage, transformer, tokens: Stage(stage))
    soundfile = types.ModuleType('soundfile')
    soundfile.write = lambda path, audio, rate, **kwargs: trace.update(written=(len(audio), rate))
    monkeypatch.setitem(sys.modules, 'soundfile', soundfile)
    llambada.generate_llambada(mapped, run_dir=tmp_path / 'run',
                               log_event=lambda *args: None, update_metrics=lambda *args: None)
    assert trace['clip'] == (config.llambada.vocal_path, 3.25)
    assert trace['caption'] == ['case caption'] and trace['seed'] == 7
    assert trace['stages']['semantic']['max_time_steps'] == int(3.25 * 50)
    assert trace['stages']['coarse']['max_time_steps'] == int(3.25 * 75)
    assert trace['stages']['semantic']['temperature'] == 0.7
    assert trace['stages']['coarse']['temperature'] == 1.2
    assert trace['written'] == (int(3.25 * 24000), 24000)


def _vers_manifest(root: Path) -> Path:
    for name in ('fallback.wav', 'chosen.wav', 'fallback-midi.npy', 'fallback-beats.npy',
                 'chosen-midi.npy', 'chosen-beats.npy'):
        (root / name).write_bytes(b'fixture')
    manifest = root / 'vers.csv'
    manifest.write_text(
        'vocal_audio_path,midi_path,beats_path\n'
        'fallback.wav,fallback-midi.npy,fallback-beats.npy\n'
        'chosen.wav,chosen-midi.npy,chosen-beats.npy\n', encoding='utf-8',
    )
    return manifest


def _probe_versband(monkeypatch, calls):
    from arrietty.training import versband_data

    class Mel:
        shape = (20, 5)

        def __getitem__(self, key):
            return self

    class Feature:
        def unsqueeze(self, axis):
            return self

    def load(path, duration):
        calls.append(('audio', path, duration))
        return path

    def feature(path, audio, *, kind, frames):
        calls.append((kind, path, audio))
        return Feature()

    monkeypatch.setattr(versband_data, '_load_audio', load)
    monkeypatch.setattr(versband_data, '_mel', lambda audio: Mel())
    monkeypatch.setattr(versband_data, '_array_or_features', feature)
    monkeypatch.setattr(versband_data, 'collate_versband', lambda items: items[0])
    return versband_data


def test_versband_suite_and_scalar_reference_precedence_and_feature_matching(tmp_path, monkeypatch):
    manifest = _vers_manifest(tmp_path)
    config = _config(tmp_path, 'versband', [
        {'id': 'explicit', 'style_prompt': 'vocal jazz', 'reference_audio': 'chosen.wav', 'seeds': [2],
         'duration_seconds': 8, 'steps': 9, 'cfg_strength': 4},
        {'id': 'fallback', 'style_prompt': 'other caption', 'seeds': [3]},
    ], manifest=manifest)
    config.versband.reference_audio_path = tmp_path / 'fallback.wav'
    config.eval.reference_audio = tmp_path / 'stale-scalar.wav'
    plan = preflight_grid(config)
    diagnostic = _diagnostic(config)
    assert diagnostic['status'] == 'available' and 'versband.reference_audio_path' in diagnostic['message']
    explicit, fallback = _mapped(config, plan, 'explicit'), _mapped(config, plan, 'fallback')
    assert explicit.eval.reference_audio == explicit.versband.reference_audio_path == tmp_path / 'chosen.wav'
    assert fallback.eval.reference_audio is None and fallback.versband.reference_audio_path == tmp_path / 'fallback.wav'
    assert (explicit.versband.duration_seconds, explicit.versband.inference_steps, explicit.versband.guidance_scale) == (8, 9, 4)
    calls = []
    data = _probe_versband(monkeypatch, calls)
    assert data.build_versband_inference_batch(explicit)['name'] == 'chosen'
    assert data.build_versband_inference_batch(fallback)['name'] == 'fallback'
    assert calls == [
        ('audio', tmp_path / 'chosen.wav', 8),
        ('midi', tmp_path / 'chosen-midi.npy', tmp_path / 'chosen.wav'),
        ('beats', tmp_path / 'chosen-beats.npy', tmp_path / 'chosen.wav'),
        ('audio', tmp_path / 'fallback.wav', 20),
        ('midi', tmp_path / 'fallback-midi.npy', tmp_path / 'fallback.wav'),
        ('beats', tmp_path / 'fallback-beats.npy', tmp_path / 'fallback.wav'),
    ]

    scalar = deepcopy(config)
    scalar.eval.prompt_suite = None
    scalar.eval.prompt_suite_base_dir = None
    scalar.eval.reference_audio = tmp_path / 'chosen.wav'
    scalar.versband.reference_audio_path = tmp_path / 'missing-native.wav'
    scalar.validate()
    assert data.build_versband_inference_batch(scalar)['name'] == 'chosen'
    scalar.eval.reference_audio = None
    scalar.versband.reference_audio_path = tmp_path / 'fallback.wav'
    scalar.validate()
    assert data.build_versband_inference_batch(scalar)['name'] == 'fallback'
    scalar.eval.reference_audio = tmp_path / 'missing-explicit.wav'
    with pytest.raises(ConfigError, match='Reference Vocal Audio') as caught:
        scalar.validate()
    assert str(scalar.eval.reference_audio) in str(caught.value)
    with pytest.raises(ConfigError, match='Reference Vocal Audio'):
        data.build_versband_inference_batch(scalar)
    scalar.eval.reference_audio = tmp_path / 'chosen.wav'
    (tmp_path / 'chosen-midi.npy').unlink()
    with pytest.raises(ConfigError, match='Missing VersBand inference midi'):
        data.build_versband_inference_batch(scalar)


def test_versband_missing_effective_reference_fails_before_journal(tmp_path, monkeypatch):
    from arrietty.training import evaluation_grid_runtime as runtime

    (tmp_path / 'chosen.wav').write_bytes(b'fixture')
    config = _config(tmp_path, 'versband', [
        {'id': 'a', 'reference_audio': 'chosen.wav', 'seeds': [1]},
        {'id': 'z', 'style_prompt': 'no case reference', 'seeds': [2]},
    ])
    config.eval.reference_audio = tmp_path / 'chosen.wav'
    monkeypatch.setattr(runtime, 'prepare_grid_outputs', lambda *args, **kwargs: pytest.fail('journal created'))
    with pytest.raises(ConfigError, match='Reference Vocal Audio'):
        runtime.execute_prompt_grid(object(), config, [], lambda *args, **kwargs: None)
    assert not config.output_dir.exists()
    explicit_missing = _config(tmp_path, 'versband', [
        {'id': 'case', 'reference_audio': 'missing.wav', 'seeds': [1]},
    ])
    explicit_missing.versband.reference_audio_path = tmp_path / 'chosen.wav'
    with pytest.raises(ConfigError, match='Reference Vocal Audio') as caught:
        preflight_grid(explicit_missing)
    assert str(tmp_path / 'missing.wav') in str(caught.value)
    assert not explicit_missing.output_dir.exists()


@pytest.mark.parametrize(('override', 'message'), [
    ({'duration_seconds': 20.01}, 'duration_seconds'),
    ({'steps': 1}, 'sampling controls'),
    ({'cfg_strength': 0}, 'sampling controls'),
])
def test_versband_mapped_generate_validator_rejects_invalid_case(tmp_path, override, message):
    (tmp_path / 'chosen.wav').write_bytes(b'fixture')
    case = {'id': 'case', 'style_prompt': 'text', 'reference_audio': 'chosen.wav', 'seeds': [1]}
    case.update(override)
    config = _config(tmp_path, 'versband', [case])
    config.validate()
    assert _diagnostic(config)['status'] == 'unavailable'
    with pytest.raises(ConfigError, match=message):
        preflight_grid(config)
    assert not config.output_dir.exists()
