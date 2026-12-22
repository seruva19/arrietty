import asyncio
import hashlib
import importlib
import importlib.util
import json
import os
import struct
import sys
import wave
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torchaudio  # noqa: F401 -- these are real Linux CPU audio tests

from arrietty.training.acestep_cache_inputs import current_input_probe

try:
    from test_acestep_cache_session import scenario
except ModuleNotFoundError as exc:
    if exc.name != 'test_acestep_cache_session':
        raise
    spec = importlib.util.spec_from_file_location(
        '_cache_inputs_session_fixture', Path(__file__).with_name('test_acestep_cache_session.py'),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load the Session test fixture')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scenario = module.scenario


def _wav(path, *, rate, channels, frames, offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = [offset + frame * 3 + channel * 23
              for frame in range(frames) for channel in range(channels)]
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack('<' + str(len(values)) + 'h', *values))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def complex_scenario(scenario):
    _wav(scenario.audio[1], rate=24000, channels=2, frames=120, offset=300)
    third = scenario.dataset.parent / 'c' / 'song.wav'
    _wav(third, rate=48000, channels=2, frames=50, offset=600)
    scenario.audio.append(third)
    rows = [
        {'id': 'duplicate', 'audio_path': 'b/song.wav', 'filename': 'song.wav',
         'caption': 'beta caption', 'genre': 'beta genre', 'lyrics': 'beta lyric'},
        {'id': 'duplicate', 'audio_path': 'a/song.wav', 'filename': 'song.wav',
         'caption': 'alpha first', 'genre': 'alpha genre', 'lyrics': 'first lyric',
         'prompt_override': 'caption', 'opaque': {'keep': [1, 2]}},
        {'id': 'duplicate', 'audio_path': 'a/song.wav', 'filename': 'song.wav',
         'caption': 'alpha second', 'genre': 'second genre', 'lyrics': 'second lyric',
         'prompt_override': 'genre'},
        {'id': 'duplicate', 'audio_path': 'c/song.wav', 'filename': 'song.wav',
         'caption': 'gamma caption', 'genre': 'gamma genre', 'lyrics': '[Instrumental]'},
    ]
    scenario.dataset.write_text(json.dumps({
        'name': 'whole original header', 'extra': {'nested': ['preserved', 7]},
        'metadata': {'tag_position': 'append', 'genre_ratio': 50, 'custom_tag': 'tag',
                     'other': {'preserved': True}},
        'samples': rows,
    }), encoding='utf-8')
    return scenario


def _args(scenario, **overrides):
    args = dict(audio_dir=None, checkpoint_dir=str(scenario.checkpoints), variant='base',
                dataset_json=str(scenario.dataset), device='cpu', precision='fp32',
                max_duration=0.002, vae_sampling_seed=77, vae_chunk_size=64, vae_overlap=16)
    args.update(overrides)
    return args


def _json_dataclass(value):
    return json.loads(json.dumps(asdict(value)))


def _complete(**args):
    probe = current_input_probe(**args)
    doc = probe.as_dict()
    assert probe.status == 'complete', probe.issues
    assert doc['issues'] == [] and probe.input_sha256 == doc['input_sha256']
    return probe, doc


def _compare(doc, cold, controller, args, *, expected_device='cpu'):
    receipt = doc['receipt']
    evidence = cold.evidence
    assert doc['explicit_kwargs'] == args
    assert doc['dataset_snapshot'] == _json_dataclass(controller._dataset_watch[0])
    assert receipt['dataset_header'] == evidence.dataset_header
    assert receipt['effective_dataset_metadata'] == evidence.effective_dataset_metadata
    controls = receipt['controls']
    assert controls['max_duration_seconds'] == evidence.execution.max_duration_seconds
    assert controls['vae_chunk_size'] == evidence.execution.tile_chunk_samples
    assert controls['vae_overlap'] == evidence.execution.tile_overlap_samples
    assert controls['projected_vae_input_dtype'] == evidence.execution.vae_dtype
    assert doc['selection']['projected_device'] == evidence.execution.device == expected_device
    assert len(receipt['samples']) == len(evidence.samples)
    for index, (projected, actual) in enumerate(zip(receipt['samples'], evidence.samples)):
        assert projected['discovery_path'] == str(controller._files[index])
        assert projected['identity'] == _json_dataclass(actual.identity)
        assert projected['effective_metadata'] == actual.effective_metadata
        assert projected['transform'] == _json_dataclass(actual.transform)
        assert projected['audio'] == _json_dataclass(actual.audio)
        assert projected['prompt'] == _json_dataclass(actual.prompt)
        for field in ('seed', 'rng_state_sha256', 'rng_device'):
            assert projected['sampling'][field] == getattr(actual.sampling, field)
        first_event = controller.boundary.sample_events[index][0]
        assert first_event['phase'] == 'before'
        assert projected['sampling']['generator_class'] == first_event['generator_class']
        assert cold.read_sample(index)['metadata']['audio_path'] == projected['discovery_path']


def _forbid_neural_loads(patch):
    def forbidden(*args, **kwargs):
        pytest.fail('probe attempted weight loading or a neural loader')
    patch.setattr(torch, 'load', forbidden)
    loader = importlib.import_module('acestep.training_v2.model_loader')
    for name in ('load_vae', 'load_text_encoder', 'load_decoder_for_training',
                 'load_silence_latent', 'load_preprocessing_models'):
        patch.setattr(loader, name, forbidden)
    read_bytes = Path.read_bytes

    def guarded_read_bytes(path):
        if path.name in ('weights.safetensors', 'silence_latent.pt'):
            pytest.fail('probe read fake local model weights')
        return read_bytes(path)

    patch.setattr(Path, 'read_bytes', guarded_read_bytes)


def _forbid_cuda_and_loads(patch):
    def forbidden(*args, **kwargs):
        pytest.fail('probe attempted CUDA selection')
    for name in ('init', '_lazy_init', 'device_count', 'is_available', 'current_device',
                 'get_device_properties'):
        patch.setattr(torch.cuda, name, forbidden, raising=False)
    _forbid_neural_loads(patch)


def test_fresh_probe_matches_actual_cold_boundaries_without_neural_constructors(
    complex_scenario, monkeypatch,
):
    scenario = complex_scenario
    transformers = sys.modules['transformers']
    autoencoder = scenario.diffusers.models.AutoencoderOobleck
    model_original = transformers.AutoModel.from_pretrained
    vae_original = autoencoder.from_pretrained
    tokenizer_original = transformers.AutoTokenizer.from_pretrained
    counts = {'model': 0, 'vae': 0, 'tokens': 0}
    tokenizer_loads = []

    class CountingTokenizer:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, *args, **kwargs):
            counts['tokens'] += 1
            return self.inner(*args, **kwargs)

    def model(path, **kwargs):
        counts['model'] += 1
        return model_original(path, **kwargs)

    def vae(path, **kwargs):
        counts['vae'] += 1
        return vae_original(path, **kwargs)

    def tokenizer(path, **kwargs):
        tokenizer_loads.append((path, dict(kwargs)))
        return CountingTokenizer(tokenizer_original(path, **kwargs))

    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', model)
    monkeypatch.setattr(autoencoder, 'from_pretrained', vae)
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', tokenizer)
    paths = [scenario.dataset, *scenario.audio]
    before_files = {path: _sha(path) for path in paths}
    cuda_before = torch.cuda.is_initialized()
    controller = scenario.session()
    cold = scenario.run(controller)
    assert counts['model'] == 2 and counts['vae'] == 1
    assert cold.producer_result['processed'] == cold.producer_result['total'] == 4
    assert cold.producer_result['failed'] == 0
    counts.update({key: 0 for key in counts})
    tokenizer_loads.clear()
    rng_before = torch.random.get_rng_state().clone()
    args = _args(scenario)
    with monkeypatch.context() as patch:
        _forbid_cuda_and_loads(patch)
        probe, doc = _complete(**args)
    assert counts == {'model': 0, 'vae': 0, 'tokens': 8}
    assert tokenizer_loads == [(str(scenario.checkpoints / 'Qwen3-Embedding-0.6B'),
                                {'local_files_only': True})]
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert torch.cuda.is_initialized() == cuda_before
    assert {path: _sha(path) for path in paths} == before_files
    _compare(doc, cold, controller, args)
    samples = doc['receipt']['samples']
    assert [item['identity']['sample_fields']['caption'] for item in samples] == [
        'alpha first', 'alpha second', 'beta caption', 'gamma caption',
    ]
    assert len({item['identity']['sample_id'] for item in samples}) == 4
    assert samples[0]['identity']['source'] == samples[1]['identity']['source']
    assert samples[0]['sampling']['seed'] != samples[1]['sampling']['seed']
    assert [item['transform']['input_channels'] for item in samples] == [1, 1, 2, 2]
    assert samples[2]['transform']['input_sample_rate'] == 24000
    assert samples[2]['transform']['resampler'] != 'not_applied'
    assert [item['transform']['crop']['mode'] for item in samples] == [
        'fixed', 'fixed', 'fixed', 'none',
    ]
    assert [item['audio']['shape'][-1] for item in samples] == [96, 96, 96, 50]
    doc['receipt']['samples'][0]['effective_metadata']['caption'] = 'local mutation'
    assert probe.as_dict()['receipt']['samples'][0]['effective_metadata']['caption'] == 'alpha first'


def test_injected_tokenizer_is_only_a_fixture_and_has_the_same_input_facets(
    complex_scenario, monkeypatch,
):
    scenario = complex_scenario
    args = _args(scenario)
    _, default = _complete(**args)
    cls = sys.modules['transformers'].AutoTokenizer
    inner = cls.from_pretrained(str(scenario.checkpoints / 'Qwen3-Embedding-0.6B'))
    calls = []

    class FixtureTokenizer:
        def __call__(self, text, **kwargs):
            calls.append((text, kwargs))
            return inner(text, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail('injected tokenizer invoked a tokenizer or neural constructor')

    cuda_before = torch.cuda.is_initialized()
    with monkeypatch.context() as patch:
        _forbid_cuda_and_loads(patch)
        patch.setattr(cls, 'from_pretrained', forbidden)
        patch.setattr(sys.modules['transformers'].AutoModel, 'from_pretrained', forbidden)
        patch.setattr(scenario.diffusers.models.AutoencoderOobleck, 'from_pretrained', forbidden)
        _, injected = _complete(**args, tokenizer=FixtureTokenizer())
    assert len(calls) == 8
    assert injected['selection']['tokenizer_origin'] == 'injected'
    assert default['selection']['tokenizer_origin'] == 'selected-text-directory'
    assert injected['receipt'] == default['receipt']
    assert injected['input_sha256'] == default['input_sha256']
    assert torch.cuda.is_initialized() == cuda_before


@pytest.mark.parametrize('change', (
    'header', 'sample_metadata', 'caption', 'lyrics', 'audio', 'order', 'genre',
    'genre_ratio', 'tag_position', 'max_duration', 'precision', 'seed', 'chunk', 'overlap',
))
def test_input_changes_affect_the_right_facets_and_match_a_new_cold_session(
    complex_scenario, change,
):
    scenario = complex_scenario
    args = _args(scenario)
    _, before = _complete(**args)
    data = json.loads(scenario.dataset.read_text(encoding='utf-8'))
    if change == 'header':
        data['extra']['nested'].append('changed')
    elif change == 'sample_metadata':
        data['samples'][1]['opaque']['keep'].append(3)
    elif change == 'caption':
        data['samples'][1]['caption'] = 'changed alpha caption'
    elif change == 'lyrics':
        data['samples'][1]['lyrics'] = 'changed alpha lyric'
    elif change == 'audio':
        _wav(scenario.audio[0], rate=48000, channels=1, frames=160, offset=1500)
    elif change == 'order':
        data['samples'][1], data['samples'][2] = data['samples'][2], data['samples'][1]
    elif change == 'genre':
        data['samples'][2]['genre'] = 'changed second genre'
    elif change == 'genre_ratio':
        data['metadata']['genre_ratio'] = 100
    elif change == 'tag_position':
        data['metadata']['tag_position'] = 'replace'
    elif change == 'max_duration':
        args['max_duration'] = 0.001
    elif change == 'precision':
        args['precision'] = 'bf16'
    elif change == 'seed':
        args['vae_sampling_seed'] = 78
    elif change == 'chunk':
        args['vae_chunk_size'] = 96
    elif change == 'overlap':
        args['vae_overlap'] = 8
    if change in ('header', 'sample_metadata', 'caption', 'lyrics', 'order',
                  'genre', 'genre_ratio', 'tag_position'):
        scenario.dataset.write_text(json.dumps(data), encoding='utf-8')
    _, after = _complete(**args)
    assert before['input_sha256'] != after['input_sha256']
    left, right = before['receipt']['samples'], after['receipt']['samples']
    if change == 'header':
        assert left == right
        assert before['receipt']['dataset_header'] != after['receipt']['dataset_header']
    elif change == 'sample_metadata':
        assert left[0]['identity']['sample_fields'] != right[0]['identity']['sample_fields']
        assert left[0]['prompt'] == right[0]['prompt'] and left[0]['audio'] == right[0]['audio']
    elif change in ('caption', 'order'):
        assert left[0]['prompt']['text_tokens_sha256'] != right[0]['prompt']['text_tokens_sha256']
    elif change == 'lyrics':
        assert left[0]['prompt']['lyric_tokens_sha256'] != right[0]['prompt']['lyric_tokens_sha256']
    elif change == 'genre':
        assert left[1]['prompt']['text_tokens_sha256'] != right[1]['prompt']['text_tokens_sha256']
    elif change in ('genre_ratio', 'tag_position'):
        assert any(a['prompt']['text'] != b['prompt']['text'] for a, b in zip(left, right))
    elif change == 'audio':
        assert left[0]['identity']['source']['sha256'] != right[0]['identity']['source']['sha256']
        assert left[0]['audio']['sha256'] != right[0]['audio']['sha256']
        assert left[0]['sampling'] == right[0]['sampling']
    elif change == 'max_duration':
        assert left[0]['transform']['crop']['length'] == 96
        assert right[0]['transform']['crop']['length'] == 48
        assert left[0]['audio']['sha256'] != right[0]['audio']['sha256']
    elif change == 'precision':
        assert left[0]['audio']['dtype'] == 'torch.float32'
        assert right[0]['audio']['dtype'] == 'torch.bfloat16'
        assert left[0]['audio']['sha256'] != right[0]['audio']['sha256']
    elif change == 'seed':
        assert left[0]['sampling']['seed'] != right[0]['sampling']['seed']
        assert left[0]['sampling']['rng_state_sha256'] != right[0]['sampling']['rng_state_sha256']
        assert left[0]['audio'] == right[0]['audio'] and left[0]['prompt'] == right[0]['prompt']
    else:
        assert left == right
    controller = scenario.session()
    cold = scenario.run(controller, **args)
    _compare(after, cold, controller, args)


@pytest.mark.parametrize(('override', 'issue'), (
    ({'device': 'auto'}, 'device selection'),
    ({'device': 'cuda:-1'}, 'device selection'),
    ({'device': 'cuda:'}, 'device selection'),
    ({'device': 'cuda:01'}, 'device selection'),
    ({'device': 'cuda:abc'}, 'device selection'),
    ({'device': 'cpu:0'}, 'device selection'),
    ({'device': None}, 'device selection'),
    ({'device': 'mps'}, 'device selection'),
    ({'precision': 'auto'}, 'precision selection'),
    ({'vae_sampling_seed': None}, 'sampling seed'),
    ({'vae_chunk_size': None}, 'chunk and overlap'),
    ({'vae_chunk_size': 32, 'vae_overlap': 16}, 'chunk and overlap'),
    ({'max_duration': float('nan')}, 'maximum duration'),
))
def test_unknown_or_invalid_controls_are_uncacheable_without_cuda(
    complex_scenario, monkeypatch, override, issue,
):
    scenario = complex_scenario
    cuda_before = torch.cuda.is_initialized()
    with monkeypatch.context() as patch:
        _forbid_cuda_and_loads(patch)
        probe = current_input_probe(**_args(scenario, **override))
    doc = probe.as_dict()
    assert doc['status'] == 'uncacheable' and any(issue in item for item in doc['issues'])
    assert doc['receipt'] is None and doc['input_sha256'] is None
    assert torch.cuda.is_initialized() == cuda_before


@pytest.mark.parametrize('device', (
    'auto', 'mps', 'cuda:-1', 'cuda:', 'cuda:01', 'cuda:abc',
    'cuda:18446744073709551616', 'cuda', 'cuda:0',
))
def test_bad_or_unavailable_device_has_no_neural_or_cpu_rng_fallback(
    complex_scenario, monkeypatch, device,
):
    scenario = complex_scenario
    module = importlib.import_module('arrietty.training.acestep_cache_inputs')
    transformers = sys.modules['transformers']
    autoencoder = scenario.diffusers.models.AutoencoderOobleck
    counts = {'model': 0, 'vae': 0, 'tokenizer': 0, 'sampling': 0}

    def forbidden(kind):
        def fail(*args, **kwargs):
            counts[kind] += 1
            pytest.fail('unexpected ' + kind)
        return fail

    cuda_before = torch.cuda.is_initialized()
    rng_before = torch.random.get_rng_state().clone()
    with monkeypatch.context() as patch:
        _forbid_cuda_and_loads(patch)
        patch.setattr(torch.cuda, 'is_initialized', lambda: False)
        patch.setattr(transformers.AutoModel, 'from_pretrained', forbidden('model'))
        patch.setattr(autoencoder, 'from_pretrained', forbidden('vae'))
        patch.setattr(transformers.AutoTokenizer, 'from_pretrained', forbidden('tokenizer'))
        patch.setattr(module, '_sampling', forbidden('sampling'))
        result = current_input_probe(**_args(scenario, device=device)).as_dict()
    assert result['status'] == 'uncacheable'
    assert any('device' in issue.lower() for issue in result['issues'])
    if device in ('cuda', 'cuda:0'):
        assert any('unavailable' in issue.lower() for issue in result['issues'])
    assert result['receipt'] is None and result['input_sha256'] is None
    assert result['selection'] is None
    assert counts == {'model': 0, 'vae': 0, 'tokenizer': 0, 'sampling': 0}
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert torch.cuda.is_initialized() == cuda_before


def test_tokenizer_requires_cpu_tensors(complex_scenario, monkeypatch):
    def meta_tokenizer(_text, **kwargs):
        shape = (1, kwargs['max_length'])
        return SimpleNamespace(
            input_ids=torch.zeros(shape, dtype=torch.long, device='meta'),
            attention_mask=torch.zeros(shape, dtype=torch.long, device='meta'))

    with monkeypatch.context() as patch:
        _forbid_cuda_and_loads(patch)
        result = current_input_probe(**_args(complex_scenario), tokenizer=meta_tokenizer).as_dict()
    assert result['status'] == 'uncacheable'
    assert any('CPU' in issue for issue in result['issues'])
    assert result['receipt'] is None and result['input_sha256'] is None


def test_unknown_metadata_and_missing_sources_are_uncacheable(complex_scenario):
    scenario = complex_scenario
    data = json.loads(scenario.dataset.read_text(encoding='utf-8'))
    data['metadata']['genre_ratio'] = None
    scenario.dataset.write_text(json.dumps(data), encoding='utf-8')
    result = current_input_probe(**_args(scenario)).as_dict()
    assert result['status'] == 'uncacheable' and result['issues']
    assert result['receipt'] is None and result['input_sha256'] is None
    data['metadata']['genre_ratio'] = 50
    data['samples'][0]['audio_path'] = 'missing/song.wav'
    scenario.dataset.write_text(json.dumps(data), encoding='utf-8')
    result = current_input_probe(**_args(scenario)).as_dict()
    assert result['status'] == 'uncacheable' and result['issues']
    assert result['receipt'] is None and result['input_sha256'] is None


def test_cancel_after_one_file_returns_no_partial_receipt(complex_scenario, monkeypatch):
    scenario = complex_scenario
    module = importlib.import_module('acestep.training.dataset_builder_modules.preprocess_audio')
    original = module.load_audio_stereo
    decoded = []

    def load(*args, **kwargs):
        value = original(*args, **kwargs)
        decoded.append(args[0])
        return value

    monkeypatch.setattr(module, 'load_audio_stereo', load)
    cuda_before = torch.cuda.is_initialized()
    result = current_input_probe(**_args(scenario), cancel_check=lambda: bool(decoded)).as_dict()
    assert len(decoded) == 1
    assert result['status'] == 'uncacheable' and any('cancelled' in item for item in result['issues'])
    assert result['receipt'] is None and result['input_sha256'] is None
    assert torch.cuda.is_initialized() == cuda_before


@pytest.mark.parametrize('target', ('dataset', 'audio', 'same_bytes'))
def test_changed_reads_are_rejected(complex_scenario, monkeypatch, target):
    scenario = complex_scenario
    changed = []
    if target == 'dataset':
        original = scenario.producer._load_sample_metadata

        def load(*args, **kwargs):
            value = original(*args, **kwargs)
            data = json.loads(scenario.dataset.read_text(encoding='utf-8'))
            data['name'] = 'changed during discovery'
            scenario.dataset.write_text(json.dumps(data), encoding='utf-8')
            changed.append(1)
            return value

        monkeypatch.setattr(scenario.producer, '_load_sample_metadata', load)
    else:
        module = importlib.import_module('acestep.training.dataset_builder_modules.preprocess_audio')
        original = module.load_audio_stereo

        def load(*args, **kwargs):
            value = original(*args, **kwargs)
            if not changed:
                path = Path(args[0])
                if target == 'same_bytes':
                    replacement = path.with_name(path.name + '.replacement')
                    replacement.write_bytes(path.read_bytes())
                    os.replace(replacement, path)
                else:
                    _wav(path, rate=48000, channels=1, frames=160, offset=2000)
                changed.append(1)
            return value

        monkeypatch.setattr(module, 'load_audio_stereo', load)
    result = current_input_probe(**_args(scenario)).as_dict()
    assert changed == [1]
    assert result['status'] == 'uncacheable'
    assert any('changed' in item for item in result['issues'])
    assert result['receipt'] is None and result['input_sha256'] is None


@pytest.mark.parametrize('precision', ('fp32', 'fp16'))
def test_real_cuda_probe_matches_cold_boundaries_and_alias(complex_scenario, monkeypatch, precision):
    if not torch.cuda.is_available():
        pytest.skip('real CUDA unavailable; this skip is not GPU verification')
    # The test runner must already own a lease for the selected GPU.
    scenario = complex_scenario
    index = torch.cuda.current_device()
    device = f'cuda:{index}'
    assert torch.cuda.is_initialized()
    expected_dtype = {'fp32': torch.float32, 'fp16': torch.float16}[precision]
    transformers = sys.modules['transformers']
    autoencoder = scenario.diffusers.models.AutoencoderOobleck
    model_original = transformers.AutoModel.from_pretrained
    vae_original = autoencoder.from_pretrained
    tokenizer_original = transformers.AutoTokenizer.from_pretrained
    counts = {'model': 0, 'vae': 0}
    token_calls = []

    class CPUTokenizer:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, text, **kwargs):
            value = self.inner(text, **kwargs)
            assert value.input_ids.device.type == 'cpu'
            assert value.attention_mask.device.type == 'cpu'
            token_calls.append((text, dict(kwargs)))
            return value

    def model(path, **kwargs):
        counts['model'] += 1
        return model_original(path, **kwargs)

    def vae(path, **kwargs):
        counts['vae'] += 1
        return vae_original(path, **kwargs)

    def tokenizer(path, **kwargs):
        return CPUTokenizer(tokenizer_original(path, **kwargs))

    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', model)
    monkeypatch.setattr(autoencoder, 'from_pretrained', vae)
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', tokenizer)
    args = _args(scenario, device='cuda', precision=precision)
    controller = scenario.session()
    cold = scenario.run(controller, **args)
    assert cold.producer_result['processed'] == cold.producer_result['total'] == 4
    assert cold.producer_result['failed'] == 0
    assert counts == {'model': 2, 'vae': 1}
    assert cold.asset_observation is not None
    for role in ('vae', 'text_encoder', 'condition_encoder'):
        assert cold.asset_observation.returns[role]['device'] == device
    assert cold.evidence.execution.vae_dtype == str(expected_dtype)

    counts.update({'model': 0, 'vae': 0})
    token_calls.clear()
    module = importlib.import_module('arrietty.training.acestep_cache_inputs')
    original_prepare = module._prepare_audio
    prepared = []

    def observe_prepare(audio, selected, dtype):
        value = original_prepare(audio, selected, dtype)
        assert isinstance(value, torch.Tensor)
        assert selected == str(value.device) == device
        assert value.dtype == dtype == expected_dtype
        prepared.append((str(value.device), str(value.dtype)))
        return value

    def forbidden_model(*args, **kwargs):
        counts['model'] += 1
        pytest.fail('probe constructed a neural model')

    def forbidden_vae(*args, **kwargs):
        counts['vae'] += 1
        pytest.fail('probe constructed a VAE')

    def forbidden_query(*args, **kwargs):
        pytest.fail('probe enumerated or switched unrelated GPUs')

    real_current = torch.cuda.current_device
    current_calls = []

    def record_current():
        value = real_current()
        current_calls.append(value)
        return value

    cpu_rng = torch.random.get_rng_state().clone()
    gpu_rng = torch.cuda.get_rng_state(device=device).clone()
    alias_args = dict(args, device=device)
    with monkeypatch.context() as patch:
        _forbid_neural_loads(patch)
        patch.setattr(transformers.AutoModel, 'from_pretrained', forbidden_model)
        patch.setattr(autoencoder, 'from_pretrained', forbidden_vae)
        patch.setattr(module, '_prepare_audio', observe_prepare)
        patch.setattr(torch.cuda, 'current_device', record_current)
        for name in ('device_count', 'is_available', 'get_device_properties', 'set_device'):
            patch.setattr(torch.cuda, name, forbidden_query)
        _, doc = _complete(**args)
        _, alias_doc = _complete(**alias_args)
    assert current_calls == [index]
    assert counts == {'model': 0, 'vae': 0}
    count = len(cold.evidence.samples)
    assert len(prepared) == count * 2 and len(token_calls) == count * 4
    assert torch.equal(torch.random.get_rng_state(), cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state(device=device), gpu_rng)
    _compare(doc, cold, controller, args, expected_device=device)
    _compare(alias_doc, cold, controller, alias_args, expected_device=device)
    assert doc['receipt']['controls']['device'] == 'cuda'
    assert alias_doc['receipt']['controls']['device'] == device
    assert doc['selection']['projected_device'] == alias_doc['selection']['projected_device'] == device
    assert doc['receipt']['samples'] == alias_doc['receipt']['samples']
    assert doc['input_sha256'] != alias_doc['input_sha256']
    for sample_index, item in enumerate(doc['receipt']['samples']):
        tile = controller.boundary.tile_events[sample_index][0]
        assert tile['audio_device'] == tile['vae_device'] == device
        assert tile['audio_dtype'] == tile['vae_dtype'] == str(expected_dtype)
        sampling = item['sampling']
        generator = torch.Generator(device=device).manual_seed(sampling['seed'])
        state = generator.get_state().detach().cpu()
        assert sampling['rng_device'] == str(generator.device) == device
        assert sampling['rng_state_sha256'] == hashlib.sha256(bytes(state.tolist())).hexdigest()


def test_real_cuda_out_of_range_ordinal_is_uncacheable(complex_scenario, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('real CUDA unavailable; this skip is not GPU verification')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible or torch.cuda.device_count() != 1:
        pytest.skip('requires an externally leased single-device visibility mask')
    torch.cuda.current_device()
    scenario = complex_scenario
    module = importlib.import_module('arrietty.training.acestep_cache_inputs')
    transformers = sys.modules['transformers']
    autoencoder = scenario.diffusers.models.AutoencoderOobleck
    counts = {'model': 0, 'vae': 0, 'sampling': 0}

    def forbidden(kind):
        def fail(*args, **kwargs):
            counts[kind] += 1
            pytest.fail('unexpected ' + kind)
        return fail

    def forbidden_query(*args, **kwargs):
        pytest.fail('probe enumerated or switched unrelated GPUs')

    rng_before = torch.random.get_rng_state().clone()
    with monkeypatch.context() as patch:
        _forbid_neural_loads(patch)
        patch.setattr(transformers.AutoModel, 'from_pretrained', forbidden('model'))
        patch.setattr(autoencoder, 'from_pretrained', forbidden('vae'))
        patch.setattr(module, '_sampling', forbidden('sampling'))
        for name in ('device_count', 'is_available', 'get_device_properties',
                     'current_device', 'set_device'):
            patch.setattr(torch.cuda, name, forbidden_query)
        result = current_input_probe(**_args(scenario, device='cuda:1')).as_dict()
    assert result['status'] == 'uncacheable'
    assert any('CUDA' in issue for issue in result['issues'])
    assert result['receipt'] is None and result['input_sha256'] is None
    assert counts == {'model': 0, 'vae': 0, 'sampling': 0}
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_control_signal_is_not_swallowed(complex_scenario):
    signal = KeyboardInterrupt('stop')

    def cancel():
        raise signal

    with pytest.raises(KeyboardInterrupt) as caught:
        current_input_probe(**_args(complex_scenario), cancel_check=cancel)
    assert caught.value is signal


@pytest.mark.parametrize('signal_type', (SystemExit, asyncio.CancelledError, FutureCancelledError))
def test_other_control_and_cancellation_signals_are_not_swallowed(complex_scenario, signal_type):
    signal = signal_type('stop')

    def cancel():
        raise signal

    with pytest.raises(signal_type) as caught:
        current_input_probe(**_args(complex_scenario), cancel_check=cancel)
    assert caught.value is signal


def test_cuda_cancellation_precedes_backend_access(complex_scenario, monkeypatch):
    def forbidden():
        pytest.fail('cancelled probe touched the CUDA backend')

    monkeypatch.setattr(torch.cuda, 'is_initialized', forbidden)
    result = current_input_probe(
        **_args(complex_scenario, device='cuda'), cancel_check=lambda: True).as_dict()
    assert result['status'] == 'uncacheable'
    assert any('cancelled' in issue for issue in result['issues'])
    assert result['receipt'] is None and result['input_sha256'] is None


@pytest.mark.parametrize('signal_type', (
    KeyboardInterrupt, SystemExit, asyncio.CancelledError, FutureCancelledError,
))
def test_cuda_resolution_propagates_control_signals(complex_scenario, monkeypatch, signal_type):
    signal = signal_type('stop')

    def interrupted():
        raise signal

    monkeypatch.setattr(torch.cuda, 'is_initialized', interrupted)
    with pytest.raises(signal_type) as caught:
        current_input_probe(**_args(complex_scenario, device='cuda'))
    assert caught.value is signal
