from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys

import pytest

from arrietty.training.acestep_cache_pipeline import (
    REQUIRED_ROLES, AceStepCacheStore, AudioTransform, CacheValidationError,
    CropReceipt, DecoderUnavailable, ExecutionReceipt, FileSnapshot, FinalPayload,
    ProducerEvidence, PromptReceipt, SampleIdentity, SampleReceipt, SamplingReceipt,
    TensorReceipt, UnsafeCachePath, capture_audio_boundary, inspect_torch_payload,
)
from arrietty.training.cache_evidence import capture_revision_evidence


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _revision(assets, source_revision='source-v1'):
    return capture_revision_evidence(
        assets, required_roles=tuple(sorted(REQUIRED_ROLES)),
        source_revision=source_revision, model_revision='model-v1',
        transform_revision=None, transform_parameters=None,
    )


def _scenario(tmp_path: Path):
    source = tmp_path / 'source' / 'song.wav'
    source.parent.mkdir()
    source.write_bytes(b'local audio bytes')
    assets = {}
    for role in REQUIRED_ROLES:
        path = tmp_path / ('asset-' + role)
        path.write_bytes(('asset ' + role).encode())
        assets[role] = path
    metadata = {'tag_position': 'prepend', 'genre_ratio': 50, 'custom_tag': 'tag'}
    identity = SampleIdentity('first', FileSnapshot.capture(source),
                              {'id': 'first', 'audio_path': str(source), 'caption': 'music'})
    transform = AudioTransform(48000, 2, 48000, 'stereo', 'torchaudio.load',
                               'not_applied', CropReceipt('fixed', 0, 8))
    audio = TensorReceipt(_sha(b'prepared audio'), 'torch.float32', (1, 2, 8))
    prompt = PromptReceipt(
        'formatted prompt', '[Instrumental]', _sha(b'text ids and mask'),
        _sha(b'lyric ids and mask'),
        {'text_max_length': 256, 'lyric_max_length': 512, 'padding': 'max_length',
         'truncation': True, 'return_tensors': 'pt'},
    )
    sampling = SamplingReceipt('latent_dist.sample', 123, _sha(b'rng state'),
                               'cpu-generator', 'cpu', True)
    sample = SampleReceipt(identity, {'caption': 'music', 'lyrics': '[Instrumental]'},
                           transform, audio, prompt, sampling)
    execution = ExecutionReceipt(
        preprocess_revision='preprocess-v1', device='cpu', encoder_device='cpu',
        device_fingerprint='fixture-cpu', vae_dtype='torch.float32',
        output_dtype='torch.float32', encoder_dtype='torch.float32',
        attention_implementation='eager', tile_chunk_samples=720000,
        tile_overlap_samples=96000, max_duration_seconds=240.0,
        dependencies={'python': 'fixture', 'torch': 'fixture', 'torchaudio': 'fixture',
                      'transformers': 'fixture', 'diffusers': 'fixture'},
        math_policy={'deterministic_algorithms': True, 'allow_tf32': False,
                     'matmul_precision': 'highest'},
    )
    evidence = ProducerEvidence({'metadata': dict(metadata)}, dict(metadata), (sample,),
                                _revision(assets), True, execution)
    return evidence, assets, source


def _schema(context_channels=128):
    def tensor(shape, dtype='torch.float32'):
        return {'type': 'tensor', 'shape': shape, 'dtype': dtype, 'layout': 'torch.strided'}
    return {'type': 'dict', 'items': {
        'target_latents': tensor([4, 64]), 'attention_mask': tensor([4]),
        'encoder_hidden_states': tensor([3, 6]),
        'encoder_attention_mask': tensor([3]),
        'context_latents': tensor([4, context_channels]),
        'metadata': {'type': 'dict', 'items': {}},
    }}


def _controlled_inspector(handle):
    # This deliberately is not a Torch decoder. Its scope is storage testing.
    return json.load(handle)['schema']


def _store(tmp_path: Path):
    return AceStepCacheStore(tmp_path / 'cache', inspector=_controlled_inspector,
                             inspector_id='controlled-json-fixture-v1')


def _write_controlled(generation, sample_id, schema=None):
    data = json.dumps({'schema': _schema() if schema is None else schema}).encode()
    generation.payload_path(sample_id).write_bytes(data)
    return data


def _build_controlled(store, evidence):
    generation = store.begin([s.identity for s in evidence.samples])
    for sample in evidence.samples:
        _write_controlled(generation, sample.identity.sample_id)
    result = store.publish(generation, evidence,
                           [generation.record(s.identity.sample_id) for s in evidence.samples])
    assert result.decision == 'published'
    return generation, result


def test_controlled_roundtrip_is_scoped_and_preserves_legacy_bytes(tmp_path):
    evidence, _, _ = _scenario(tmp_path)
    store = _store(tmp_path)
    store.root.mkdir()
    legacy = store.root / 'song.pt'
    legacy.write_bytes(b'legacy payload')
    legacy_manifest = store.root / 'manifest.json'
    legacy_manifest.write_bytes(b'legacy manifest')
    generation, published = _build_controlled(store, evidence)
    hit = store.lookup(evidence)
    assert hit.decision == 'hit' and hit.storage_hit
    assert hit.generation == generation.directory
    assert hit.evidence.payload_integrity.valid and hit.evidence.expected_schema.valid
    assert hit.tensor_decoder.status == 'unknown' and not hit.training_usable
    assert published.tensor_decoder.status == 'unknown' and not published.training_usable
    assert hit.loaded_model_provenance.status == 'unknown' and not hit.verified
    manifest = json.loads((generation.directory / 'manifest.json').read_text())
    assert manifest['samples'] == [generation.payload_path('first').name]
    assert legacy.read_bytes() == b'legacy payload'
    assert legacy_manifest.read_bytes() == b'legacy manifest'


@pytest.mark.parametrize('change', [
    'source', 'revision', 'asset', 'metadata', 'transform', 'crop', 'seed',
    'tile', 'dtype', 'dependency', 'prompt', 'tokenizer',
])
def test_bound_changes_miss_without_repair(tmp_path, change):
    evidence, assets, source = _scenario(tmp_path)
    store = _store(tmp_path)
    generation, _ = _build_controlled(store, evidence)
    old = {p.name: p.read_bytes() for p in generation.directory.iterdir()}
    sample = evidence.samples[0]
    changed = evidence
    if change == 'source':
        source.write_bytes(b'changed source bytes')
        sample = replace(sample, identity=replace(sample.identity, source=FileSnapshot.capture(source)))
        changed = replace(evidence, samples=(sample,))
    elif change == 'revision':
        changed = replace(evidence, revisions=_revision(assets, 'source-v2'))
    elif change == 'asset':
        assets['vae'].write_bytes(b'new vae bytes')
        changed = replace(evidence, revisions=_revision(assets))
    elif change == 'metadata':
        meta = {**evidence.effective_dataset_metadata, 'custom_tag': 'different'}
        changed = replace(evidence, dataset_header={'metadata': meta}, effective_dataset_metadata=meta)
    elif change == 'transform':
        changed = replace(evidence, samples=(replace(sample, transform=replace(sample.transform, decoder='decoder-v2')),))
    elif change == 'crop':
        crop = replace(sample.transform.crop, start=1)
        changed = replace(evidence, samples=(replace(sample, transform=replace(sample.transform, crop=crop)),))
    elif change == 'seed':
        changed = replace(evidence, samples=(replace(sample, sampling=replace(sample.sampling, seed=124)),))
    elif change == 'tile':
        changed = replace(evidence, execution=replace(evidence.execution, tile_chunk_samples=1440000))
    elif change == 'dtype':
        sample = replace(sample, audio=replace(sample.audio, dtype='torch.bfloat16'))
        changed = replace(evidence, samples=(sample,), execution=replace(evidence.execution, vae_dtype='torch.bfloat16'))
    elif change == 'dependency':
        deps = {**evidence.execution.dependencies, 'torch': 'other-version'}
        changed = replace(evidence, execution=replace(evidence.execution, dependencies=deps))
    elif change == 'prompt':
        changed = replace(evidence, samples=(replace(sample, prompt=replace(sample.prompt, text='other prompt')),))
    elif change == 'tokenizer':
        params = {**sample.prompt.tokenizer_parameters, 'text_max_length': 128}
        changed = replace(evidence, samples=(replace(sample, prompt=replace(sample.prompt, tokenizer_parameters=params)),))
    result = store.lookup(changed)
    assert result.decision == 'miss' and not result.training_usable
    assert {p.name: p.read_bytes() for p in generation.directory.iterdir()} == old


@pytest.mark.parametrize('missing', ['crop', 'audio', 'transform', 'seed', 'rng', 'stochastic', 'asset', 'device', 'tokens'])
def test_missing_observations_bypass(tmp_path, missing):
    evidence, assets, _ = _scenario(tmp_path)
    store = _store(tmp_path)
    generation, _ = _build_controlled(store, evidence)
    sample = evidence.samples[0]
    if missing == 'crop':
        sample = replace(sample, transform=replace(sample.transform, crop=None))
    elif missing == 'audio':
        sample = replace(sample, audio=None)
    elif missing == 'transform':
        sample = replace(sample, transform=replace(sample.transform, decoder=None))
    elif missing == 'seed':
        sample = replace(sample, sampling=replace(sample.sampling, seed=None))
    elif missing == 'rng':
        sample = replace(sample, sampling=replace(sample.sampling, rng_state_sha256=None))
    elif missing == 'stochastic':
        sample = replace(sample, sampling=replace(sample.sampling, deterministic=False))
    elif missing == 'asset':
        assets['vae'].unlink()
    elif missing == 'device':
        evidence = replace(evidence, execution=replace(evidence.execution, device=None))
    elif missing == 'tokens':
        sample = replace(sample, prompt=replace(sample.prompt, text_tokens_sha256=None))
    evidence = replace(evidence, samples=(sample,))
    result = store.lookup(evidence)
    assert result.decision == 'bypass' and not result.verified and not result.training_usable
    assert generation.directory.exists()


def test_changed_decoded_tensor_with_identical_source_bytes(tmp_path):
    evidence, _, source = _scenario(tmp_path)
    before = source.read_bytes()
    try:
        import torch
    except (ImportError, OSError, RuntimeError):
        torch = None
    sample = evidence.samples[0]
    if torch is None:
        # Controlled receipts exercise identity storage only, not Torch decoding.
        first = replace(sample.audio, sha256=_sha(b'decoded one'))
        second = replace(sample.audio, sha256=_sha(b'decoded two'))
    else:
        first, first_snapshot = capture_audio_boundary(torch.zeros((1, 2, 8)))
        second, second_snapshot = capture_audio_boundary(torch.ones((1, 2, 8)))
        first_snapshot.assert_unchanged()
        second_snapshot.assert_unchanged()
    evidence = replace(evidence, samples=(replace(sample, audio=first),))
    store = _store(tmp_path)
    _build_controlled(store, evidence)
    changed = replace(evidence, samples=(replace(evidence.samples[0], audio=second),))
    assert source.read_bytes() == before
    assert store.lookup(changed).decision == 'miss'
    assert store.lookup(evidence).tensor_decoder.status == 'unknown'


@pytest.mark.parametrize('failure', ['corrupt', 'truncated', 'wrong-schema', 'extra', 'tmp', 'missing'])
def test_bad_or_incomplete_outputs_never_publish(tmp_path, failure):
    evidence, _, _ = _scenario(tmp_path)
    store = _store(tmp_path)
    generation = store.begin([evidence.samples[0].identity])
    payload = generation.payload_path('first')
    if failure != 'missing':
        _write_controlled(generation, 'first', _schema(65) if failure == 'wrong-schema' else None)
    if failure == 'corrupt':
        payload.write_bytes(b'not json')
    elif failure == 'truncated':
        payload.write_bytes(b'{')
    elif failure == 'extra':
        (generation.directory / 'extra.pt').write_bytes(b'extra')
    elif failure == 'tmp':
        (generation.directory / 'song.tmp.pt').write_bytes(b'partial')
    preserved = {p.name: p.read_bytes() for p in generation.directory.iterdir()}
    with pytest.raises((CacheValidationError, json.JSONDecodeError)):
        store.publish(generation, evidence, [generation.record('first')])
    assert not (generation.directory / 'manifest.json').exists()
    assert {p.name: p.read_bytes() for p in generation.directory.iterdir()} == preserved


@pytest.mark.parametrize('failure', [
    'payload', 'truncated', 'missing', 'extra', 'tmp', 'wrong-schema',
    'duplicate-record', 'duplicate-sample', 'future', 'bad-json', 'wrong-hash', 'unsafe-path',
])
def test_tampered_published_generation_is_not_a_hit(tmp_path, failure):
    evidence, _, _ = _scenario(tmp_path)
    store = _store(tmp_path)
    generation, _ = _build_controlled(store, evidence)
    manifest_path = generation.directory / 'manifest.json'
    payload = generation.payload_path('first')
    doc = json.loads(manifest_path.read_text())
    if failure == 'payload':
        payload.write_bytes(payload.read_bytes() + b'changed')
    elif failure == 'truncated':
        payload.write_bytes(b'{')
    elif failure == 'missing':
        payload.unlink()
    elif failure == 'extra':
        (generation.directory / 'extra.pt').write_bytes(b'extra')
    elif failure == 'tmp':
        (generation.directory / 'partial.tmp.pt').write_bytes(b'partial')
    elif failure == 'wrong-schema':
        doc['records'][0]['schema']['items']['context_latents']['shape'][1] = 65
    elif failure == 'duplicate-record':
        doc['records'].append(doc['records'][0])
        doc['samples'].append(doc['samples'][0])
        doc['num_samples'] = 2
    elif failure == 'duplicate-sample':
        doc['samples'].append(doc['samples'][0])
    elif failure == 'future':
        doc['version'] = 2
    elif failure == 'wrong-hash':
        doc['records'][0]['sha256'] = _sha(b'wrong')
    elif failure == 'unsafe-path':
        doc['samples'][0] = '../outside.pt'
        doc['records'][0]['file'] = '../outside.pt'
    if failure == 'bad-json':
        manifest_path.write_bytes(b'{')
    elif failure in ('wrong-schema', 'duplicate-record', 'duplicate-sample', 'future', 'wrong-hash', 'unsafe-path'):
        manifest_path.write_text(json.dumps(doc))
    preserved = {p.name: p.read_bytes() for p in generation.directory.iterdir()}
    result = store.lookup(evidence)
    assert result.decision == 'miss' and not result.training_usable and result.errors
    assert {p.name: p.read_bytes() for p in generation.directory.iterdir()} == preserved


def test_duplicate_stems_and_rebuild_use_fresh_generations(tmp_path):
    evidence, _, _ = _scenario(tmp_path)
    other = tmp_path / 'other' / 'song.wav'
    other.parent.mkdir()
    other.write_bytes(b'different source')
    sample = evidence.samples[0]
    second = replace(sample, identity=SampleIdentity(
        'second', FileSnapshot.capture(other), {'id': 'second', 'audio_path': str(other)}))
    evidence = replace(evidence, samples=(sample, second))
    store = _store(tmp_path)
    with pytest.raises(CacheValidationError):
        store.begin([sample.identity, sample.identity])
    first, _ = _build_controlled(store, evidence)
    assert first.payload_path('first').name != first.payload_path('second').name
    old = {p.name: p.read_bytes() for p in first.directory.iterdir()}
    second_generation, _ = _build_controlled(store, evidence)
    assert second_generation.directory != first.directory
    assert {p.name: p.read_bytes() for p in first.directory.iterdir()} == old
    assert store.lookup(evidence).storage_hit


def test_reject_duplicate_missing_extra_and_unsafe_records(tmp_path):
    evidence, _, _ = _scenario(tmp_path)
    store = _store(tmp_path)
    generation = store.begin([evidence.samples[0].identity])
    _write_controlled(generation, 'first')
    record = generation.record('first')
    for records in ([record, record], [], [FinalPayload('other', record.filename)],
                    [FinalPayload('first', '../outside.pt')]):
        with pytest.raises(CacheValidationError):
            store.publish(generation, evidence, records)
    assert not (generation.directory / 'manifest.json').exists()
    assert store.publish(generation, evidence, [record]).decision == 'published'


def test_symlinks_cannot_escape_and_are_not_repaired(tmp_path):
    evidence, _, _ = _scenario(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    sentinel = outside / 'sentinel.pt'
    sentinel.write_bytes(b'outside bytes')
    root_link = tmp_path / 'linked-cache'
    root_link.symlink_to(outside, target_is_directory=True)
    linked = AceStepCacheStore(root_link, inspector=_controlled_inspector, inspector_id='controlled')
    with pytest.raises(UnsafeCachePath):
        linked.begin([evidence.samples[0].identity])
    store = _store(tmp_path)
    generation = store.begin([evidence.samples[0].identity])
    generation.payload_path('first').symlink_to(sentinel)
    with pytest.raises(UnsafeCachePath):
        store.publish(generation, evidence, [generation.record('first')])
    assert generation.payload_path('first').is_symlink()
    assert sentinel.read_bytes() == b'outside bytes'
    assert not (generation.directory / 'manifest.json').exists()


def test_original_inspector_exception_and_partial_bytes_are_retained(tmp_path):
    evidence, _, _ = _scenario(tmp_path)
    original = RuntimeError('producer inspection failed')
    def fail(_handle):
        raise original
    store = AceStepCacheStore(tmp_path / 'cache', inspector=fail, inspector_id='failing-fixture')
    generation = store.begin([evidence.samples[0].identity])
    payload = generation.payload_path('first')
    payload.write_bytes(b'partial evidence')
    with pytest.raises(RuntimeError) as raised:
        store.publish(generation, evidence, [generation.record('first')])
    assert raised.value is original
    assert payload.read_bytes() == b'partial evidence'
    assert not (generation.directory / 'manifest.json').exists()


def test_unavailable_decoder_is_explicitly_unknown(tmp_path, monkeypatch):
    evidence, _, _ = _scenario(tmp_path)
    store = AceStepCacheStore(tmp_path / 'cache')
    generation = store.begin([evidence.samples[0].identity])
    payload = generation.payload_path('first')
    payload.write_bytes(b'not decoded')
    monkeypatch.setitem(sys.modules, 'torch', None)
    with pytest.raises(DecoderUnavailable) as raised:
        inspect_torch_payload(io.BytesIO(b'anything'))
    assert raised.value.status == 'unknown' and raised.value.__cause__ is not None
    with pytest.raises(DecoderUnavailable):
        store.publish(generation, evidence, [generation.record('first')])
    assert payload.read_bytes() == b'not decoded'
    assert not (generation.directory / 'manifest.json').exists()


def test_real_cpu_torch_roundtrip_and_actual_schema_when_available(tmp_path, monkeypatch):
    evidence, _, _ = _scenario(tmp_path)
    try:
        import torch
    except (ImportError, OSError, RuntimeError):
        torch = None
    if torch is None:
        # No skip and no simulated claim that a Torch payload was decoded.
        store = _store(tmp_path)
        _, published = _build_controlled(store, evidence)
        assert published.tensor_decoder.status == 'unknown' and not published.training_usable
        return

    def payload(context=128):
        return {
            'target_latents': torch.zeros(4, 64), 'attention_mask': torch.ones(4),
            'encoder_hidden_states': torch.zeros(3, 6), 'encoder_attention_mask': torch.ones(3),
            'context_latents': torch.zeros(4, context), 'metadata': {'caption': 'music'},
        }

    store = AceStepCacheStore(tmp_path / 'real-cache')
    generation = store.begin([evidence.samples[0].identity])
    torch.save(payload(), generation.payload_path('first'))
    published = store.publish(generation, evidence, [generation.record('first')])
    assert published.training_usable and published.tensor_decoder.valid and not published.verified
    hit = store.lookup(evidence)
    assert hit.decision == 'hit' and hit.training_usable
    assert hit.loaded_model_provenance.status == 'unknown'
    loaded = torch.load(generation.payload_path('first'), map_location='cpu', weights_only=True)
    assert tuple(loaded['context_latents'].shape) == (4, 128)
    assert torch.equal(loaded['target_latents'], payload()['target_latents'])

    for index, bad in enumerate(('context', 'missing', 'rank', 'dtype')):
        bad_store = AceStepCacheStore(tmp_path / ('bad-' + str(index)))
        bad_generation = bad_store.begin([evidence.samples[0].identity])
        value = payload(65 if bad == 'context' else 128)
        if bad == 'missing':
            del value['encoder_attention_mask']
        elif bad == 'rank':
            value['attention_mask'] = torch.ones(4, 1)
        elif bad == 'dtype':
            value['target_latents'] = torch.zeros(4, 64, dtype=torch.int64)
        torch.save(value, bad_generation.payload_path('first'))
        with pytest.raises(CacheValidationError):
            bad_store.publish(bad_generation, evidence, [bad_generation.record('first')])
        assert not (bad_generation.directory / 'manifest.json').exists()

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, 'torch', None)
        unavailable = store.lookup(evidence)
        assert unavailable.decision == 'bypass' and unavailable.tensor_decoder.status == 'unknown'
        assert not unavailable.training_usable and unavailable.errors


def test_generation_id_is_independent_of_original_dataset_id(tmp_path):
    evidence, _, _ = _scenario(tmp_path)
    sample = evidence.samples[0]
    identity = replace(sample.identity, sample_id='discovery-index-0')
    assert identity.sample_fields['id'] == 'first'
    evidence = replace(evidence, samples=(replace(sample, identity=identity),))
    store = _store(tmp_path)
    generation, _ = _build_controlled(store, evidence)
    assert store.lookup(evidence).generation == generation.directory


@pytest.mark.parametrize('field', [
    'target_latents', 'attention_mask', 'encoder_hidden_states',
    'encoder_attention_mask', 'context_latents',
])
def test_real_torch_nonfinite_payload_is_not_published(tmp_path, field):
    torch = pytest.importorskip('torch')
    evidence, _, _ = _scenario(tmp_path)
    store = AceStepCacheStore(tmp_path / 'cache')
    generation = store.begin([evidence.samples[0].identity])
    value = {
        'target_latents': torch.zeros(4, 64), 'attention_mask': torch.ones(4),
        'encoder_hidden_states': torch.zeros(3, 6), 'encoder_attention_mask': torch.ones(3),
        'context_latents': torch.zeros(4, 128), 'metadata': {},
    }
    value[field].reshape(-1)[0] = float('nan')
    torch.save(value, generation.payload_path('first'))
    with pytest.raises(CacheValidationError, match='non-finite'):
        store.publish(generation, evidence, [generation.record('first')])
    assert not (generation.directory / 'manifest.json').exists()


def test_seeded_real_two_pass_entrypoint_with_cpu_fake_models(tmp_path, monkeypatch, capsys):
    import importlib
    import struct
    import wave
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    pytest.importorskip('torchaudio')
    vendor = Path(__file__).resolve().parents[1] / 'vendor' / 'ACE-Step-1.5'
    monkeypatch.syspath_prepend(str(vendor))
    producer = importlib.import_module('acestep.training_v2.preprocess')
    loaders = importlib.import_module('acestep.training_v2.model_loader')
    from arrietty.training.acestep_train import _install_preprocessing_sampling

    calls = []

    class Posterior:
        def __init__(self, mean):
            self.mean = mean
        def sample(self, generator=None):
            calls.append(generator is not None)
            return self.mean + torch.randn(
                self.mean.shape, generator=generator, device=self.mean.device, dtype=self.mean.dtype
            ) * 0.01

    class VAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        @property
        def dtype(self):
            return self.weight.dtype
        def encode(self, audio):
            return SimpleNamespace(latent_dist=Posterior(audio[:, :1, :].repeat(1, 64, 1)))

    class Tokenizer:
        def __call__(self, text, *, padding, max_length, truncation, return_tensors):
            ids = torch.zeros(1, max_length, dtype=torch.long)
            values = [ord(char) % 127 for char in text[:max_length]]
            if values:
                ids[0, :len(values)] = torch.tensor(values)
            return SimpleNamespace(input_ids=ids, attention_mask=(ids != 0).long())

    class TextEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def embed_tokens(self, ids):
            return torch.nn.functional.one_hot(ids % 8, num_classes=8).to(self.weight.dtype)
        def forward(self, ids):
            return SimpleNamespace(last_hidden_state=self.embed_tokens(ids))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def encoder(self, *, text_hidden_states, text_attention_mask, **_kwargs):
            return text_hidden_states, text_attention_mask

    monkeypatch.setattr(loaders, 'load_vae', lambda *_a, **_k: VAE())
    monkeypatch.setattr(loaders, 'load_text_encoder', lambda *_a, **_k: (Tokenizer(), TextEncoder()))
    monkeypatch.setattr(loaders, 'load_silence_latent', lambda *_a, **_k: torch.zeros(1, 256, 64))
    monkeypatch.setattr(loaders, 'load_decoder_for_training', lambda *_a, **_k: Model())
    monkeypatch.setattr(loaders, 'unload_models', lambda *_a: None)

    audio = tmp_path / 'clip.wav'
    with wave.open(str(audio), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(struct.pack('<160h', *range(160)))
    dataset = tmp_path / 'dataset.json'
    dataset.write_text(json.dumps({
        'metadata': {'tag_position': 'prepend', 'genre_ratio': 0, 'custom_tag': 'tag'},
        'samples': [{'audio_path': str(audio), 'caption': 'music', 'lyrics': '[Instrumental]'}],
    }))

    original = producer.preprocess_audio_files
    monkeypatch.setattr(producer, 'preprocess_audio_files', original)
    _install_preprocessing_sampling(77, 64, 16)
    before = torch.get_rng_state().clone()
    outputs = []
    for name in ('first', 'second'):
        directory = tmp_path / name
        result = producer.preprocess_audio_files(
            audio_dir=None, output_dir=str(directory), checkpoint_dir=str(tmp_path),
            variant='base', dataset_json=str(dataset), device='cpu', precision='fp32',
        )
        assert result['processed'] == result['total'] == 1 and result['failed'] == 0
        outputs.append(torch.load(directory / 'clip.pt', map_location='cpu', weights_only=True))
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(outputs[0]['target_latents'], outputs[1]['target_latents'])
    assert tuple(outputs[0]['context_latents'].shape) == (160, 128)
    assert calls and all(calls)
    assert '"mode": "tiled"' in capsys.readouterr().out

    monkeypatch.setattr(producer, 'preprocess_audio_files', original)
    _install_preprocessing_sampling(78, 64, 16)
    directory = tmp_path / 'third'
    producer.preprocess_audio_files(
        audio_dir=None, output_dir=str(directory), checkpoint_dir=str(tmp_path),
        variant='base', dataset_json=str(dataset), device='cpu', precision='fp32',
    )
    changed = torch.load(directory / 'clip.pt', map_location='cpu', weights_only=True)
    assert not torch.equal(outputs[0]['target_latents'], changed['target_latents'])


@pytest.fixture
def ace_reader_with_tmp_safe_root(tmp_path, monkeypatch):
    import importlib

    torch = pytest.importorskip('torch')
    pytest.importorskip('torchaudio')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'vendor' / 'ACE-Step-1.5'))
    path_safety = importlib.import_module('acestep.training.path_safety')
    original_root = path_safety.get_safe_root()
    path_safety.set_safe_root(str(tmp_path))
    try:
        assert Path(path_safety.get_safe_root()) == tmp_path.resolve()
        with pytest.raises(ValueError, match='Path escapes safe root'):
            path_safety.safe_path(str(tmp_path.parent))
        data_module = importlib.import_module('acestep.training.data_module')
        yield torch, data_module
    finally:
        path_safety.set_safe_root(original_root)


def test_actual_ace_reader_rechecks_bound_payload_at_getitem(tmp_path, monkeypatch, ace_reader_with_tmp_safe_root):
    import pickle

    torch, data_module = ace_reader_with_tmp_safe_root
    from arrietty.training.acestep_train import IntegrityBoundDataset, _install_generation_reader

    evidence, _, _ = _scenario(tmp_path)
    store = AceStepCacheStore(tmp_path / 'cache')
    generation = store.begin([evidence.samples[0].identity])
    payload = generation.payload_path('first')
    torch.save({
        'target_latents': torch.zeros(4, 64), 'attention_mask': torch.ones(4),
        'encoder_hidden_states': torch.zeros(3, 6), 'encoder_attention_mask': torch.ones(3),
        'context_latents': torch.zeros(4, 128), 'metadata': {},
    }, payload)
    assert store.publish(generation, evidence, [generation.record('first')]).training_usable

    upstream = data_module.PreprocessedTensorDataset
    reader = upstream(str(generation.directory))
    assert [Path(path).name for path in reader.valid_paths] == [payload.name]
    monkeypatch.setattr(data_module, 'PreprocessedTensorDataset', upstream)
    _install_generation_reader()
    module = data_module.PreprocessedDataModule(str(generation.directory), num_workers=0)
    module.setup('fit')
    bound = module.train_dataset
    assert isinstance(bound, IntegrityBoundDataset)
    restored = pickle.loads(pickle.dumps(bound))
    assert tuple(restored[0]['context_latents'].shape) == (4, 128)
    payload.write_bytes(payload.read_bytes() + b'corruption')
    with pytest.raises(CacheValidationError):
        restored[0]
