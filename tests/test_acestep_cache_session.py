import importlib
import json
import os
import struct
import sys
import types
import wave
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')

from arrietty.training.acestep_cache_assets import DirectoryInventory
from arrietty.training.acestep_cache_pipeline import AceStepCacheStore, CacheValidationError
from arrietty.training.acestep_cache_session import AceStepCacheSession
from arrietty.training.cache_evidence import PreparedEvidenceChanged


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor' / 'ACE-Step-1.5'


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(VENDOR))
    producer = importlib.import_module('acestep.training_v2.preprocess')
    controls = types.SimpleNamespace(mutate_audio=False, missing_attention=None)

    class Posterior:
        def __init__(self, mean):
            self.mean = mean

        def sample(self, generator=None):
            return self.mean + torch.randn(self.mean.shape, generator=generator,
                                           device=self.mean.device, dtype=self.mean.dtype) * 0.01

    class VAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            # AutoencoderOobleck's config has no attention implementation flag.
            self.config = types.SimpleNamespace(audio_channels=2, sampling_rate=48000)

        @property
        def dtype(self):
            return self.weight.dtype

        def encode(self, audio):
            if controls.mutate_audio:
                audio.add_(1)
            return types.SimpleNamespace(latent_dist=Posterior(audio[:, :1, :].repeat(1, 64, 1)))

    class Tokenizer:
        def __call__(self, text, *, padding, max_length, truncation, return_tensors):
            ids = torch.zeros(1, max_length, dtype=torch.long)
            values = [ord(char) % 127 for char in text[:max_length]]
            if values:
                ids[0, :len(values)] = torch.tensor(values)
            return types.SimpleNamespace(input_ids=ids, attention_mask=(ids != 0).long())

    class TextEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.config = types.SimpleNamespace()
            if controls.missing_attention != 'text_encoder':
                self.config._attn_implementation = 'eager'

        def embed_tokens(self, ids):
            return torch.nn.functional.one_hot(ids % 8, num_classes=8).to(self.weight.dtype)

        def forward(self, ids):
            return types.SimpleNamespace(last_hidden_state=self.embed_tokens(ids))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.config = types.SimpleNamespace()
            if controls.missing_attention != 'condition_encoder':
                self.config._attn_implementation = 'eager'

        def encoder(self, *, text_hidden_states, text_attention_mask, **kwargs):
            return text_hidden_states, text_attention_mask

    class AutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            (Path(path) / 'weights.safetensors').read_bytes()
            return TextEncoder() if Path(path).name == 'Qwen3-Embedding-0.6B' else Model()

    class AutoTokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            (Path(path) / 'tokenizer.json').read_bytes()
            return Tokenizer()

    class AutoencoderOobleck:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            (Path(path) / 'weights.safetensors').read_bytes()
            return VAE()

    # These versions identify the actual test stub modules, not installed packages.
    transformers = types.ModuleType('transformers')
    transformers.__version__ = 'test-transformers-stub-1'
    transformers.AutoModel = AutoModel
    transformers.AutoTokenizer = AutoTokenizer
    diffusers = types.ModuleType('diffusers')
    diffusers.__version__ = 'test-diffusers-stub-1'
    models = types.ModuleType('diffusers.models')
    models.AutoencoderOobleck = AutoencoderOobleck
    diffusers.models = models
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setitem(sys.modules, 'diffusers', diffusers)
    monkeypatch.setitem(sys.modules, 'diffusers.models', models)

    checkpoints = tmp_path / 'checkpoints'
    for name in ('vae', 'Qwen3-Embedding-0.6B', 'acestep-v15-base'):
        directory = checkpoints / name
        directory.mkdir(parents=True)
        (directory / 'config.json').write_bytes(b'{}')
        (directory / 'weights.safetensors').write_bytes(('weights-' + name).encode())
    (checkpoints / 'Qwen3-Embedding-0.6B' / 'tokenizer.json').write_bytes(b'tokenizer')
    torch.save(torch.zeros(1, 64, 256), checkpoints / 'silence_latent.pt')

    audio = []
    for folder, offset in (('a', 0), ('b', 20)):
        path = tmp_path / folder / 'song.wav'
        path.parent.mkdir()
        with wave.open(str(path), 'wb') as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(struct.pack('<160h', *(offset + i for i in range(160))))
        audio.append(path)
    dataset = tmp_path / 'dataset.json'
    dataset.write_text(json.dumps({
        'name': 'original header',
        'metadata': {'tag_position': 'append', 'genre_ratio': 0, 'custom_tag': 'tag'},
        'samples': [
            {'id': 'duplicate', 'audio_path': str(audio[1]), 'caption': 'second', 'lyrics': '[Instrumental]'},
            {'id': 'duplicate', 'audio_path': str(audio[0]), 'caption': 'first', 'lyrics': '[Instrumental]'},
        ],
    }), encoding='utf-8')
    pkg = VENDOR / 'acestep'
    source_files = tuple(pkg / name for name in (
        'training_v2/model_loader.py', 'training_v2/preprocess.py',
        'training_v2/preprocess_discovery.py', 'training_v2/preprocess_prompt.py',
        'training_v2/preprocess_vae.py', 'training_v2/gpu_utils.py', 'constants.py',
        'training/dataset_builder_modules/preprocess_audio.py',
        'training/dataset_builder_modules/preprocess_text.py',
        'training/dataset_builder_modules/preprocess_lyrics.py',
        'training/dataset_builder_modules/preprocess_encoder.py',
        'training/dataset_builder_modules/preprocess_context.py',
    )) + (ROOT / 'src/arrietty/training/acestep_cache_session.py', Path(__file__).resolve())
    inventories = {
        'vae': DirectoryInventory(('config.json', 'weights.safetensors')),
        'text_encoder': DirectoryInventory(('config.json', 'weights.safetensors', 'tokenizer.json')),
        'tokenizer': DirectoryInventory(('config.json', 'weights.safetensors', 'tokenizer.json')),
        'condition_encoder': DirectoryInventory(('config.json', 'weights.safetensors')),
    }
    root = tmp_path / 'cache'

    def session():
        return AceStepCacheSession(AceStepCacheStore(root), source_files=source_files,
                                   inventories=inventories, source_identity='test-declaration')

    def run(controller, **overrides):
        kwargs = dict(audio_dir=None, checkpoint_dir=str(checkpoints), variant='base',
                      dataset_json=str(dataset), device='cpu', precision='fp32',
                      max_duration=0.002, vae_sampling_seed=77, vae_chunk_size=64, vae_overlap=16)
        kwargs.update(overrides)
        return controller.run(**kwargs)

    return types.SimpleNamespace(producer=producer, controls=controls, checkpoints=checkpoints,
                                 audio=audio, dataset=dataset, root=root, session=session,
                                 run=run, diffusers=diffusers, inventories=inventories,
                                 source_files=source_files)


def _no_manifest(root):
    assert not list(root.glob('gen-*/manifest.json'))


@pytest.mark.parametrize(
    ('violation', 'message'),
    (
        ('unexpected_path', 'unexpected intermediate path'),
        ('wrong_index', 'unexpected intermediate path'),
        ('escape', 'unexpected intermediate path'),
        ('negative', 'duplicate or unknown intermediate'),
        ('out_of_range', 'duplicate or unknown intermediate'),
        ('boolean', 'duplicate or unknown intermediate'),
        ('duplicate', 'duplicate or unknown intermediate'),
        ('missing', 'intermediate is missing or unsafe'),
        ('symlink', 'intermediate must be a regular non-symlink file'),
        ('nonregular', 'intermediate must be a regular non-symlink file'),
        ('work_symlink', 'intermediate work directory is not a real directory'),
    ),
)
def test_written_intermediate_rejects_invalid_observations(scenario, monkeypatch, violation, message):
    controller = scenario.session()
    written = controller.intermediate_written
    rejected = []

    def inject(index, path):
        if index != 0:
            return written(index, path)
        bad_index, bad_path = index, path
        if violation == 'unexpected_path':
            bad_path = path.with_name('unplanned.tmp.pt')
            bad_path.write_bytes(path.read_bytes())
        elif violation == 'wrong_index':
            bad_index = 1
        elif violation == 'escape':
            outside = scenario.root / 'outside.tmp.pt'
            outside.write_bytes(path.read_bytes())
            bad_path = path.parent / '..' / outside.name
        elif violation == 'negative':
            bad_index = -1
        elif violation == 'out_of_range':
            bad_index = len(controller._plans)
        elif violation == 'boolean':
            bad_index = False
        elif violation == 'duplicate':
            written(index, path)
        elif violation == 'missing':
            path.unlink()
        elif violation == 'symlink':
            path.unlink()
            path.symlink_to(scenario.audio[0])
        elif violation == 'nonregular':
            path.unlink()
            path.mkdir()
        elif violation == 'work_symlink':
            relocated = scenario.root.parent / 'relocated-work'
            path.parent.rename(relocated)
            path.parent.symlink_to(relocated, target_is_directory=True)

        if violation in ('negative', 'out_of_range', 'boolean', 'duplicate'):
            with pytest.raises(CacheValidationError, match='duplicate or unknown intermediate'):
                controller.intermediate_path(bad_index)
        try:
            written(bad_index, bad_path)
        except CacheValidationError as exc:
            rejected.append(str(exc))
            raise
        pytest.fail('accepted an invalid intermediate observation')

    monkeypatch.setattr(controller, 'intermediate_written', inject)
    with pytest.raises(RuntimeError, match='Incomplete seeded preprocessing'):
        scenario.run(controller)
    assert len(rejected) == 1 and message in rejected[0]
    assert (0 in controller._temps) == (violation == 'duplicate')
    _no_manifest(scenario.root)


@pytest.mark.parametrize('change', ('dataset', 'source', 'bound_metadata', 'during_snapshot'))
def test_intermediate_recording_checks_bound_inputs(scenario, monkeypatch, change):
    controller = scenario.session()
    written = controller.intermediate_written
    applied = []
    rejected = []

    def mutate():
        if change in ('dataset', 'during_snapshot'):
            data = json.loads(scenario.dataset.read_text(encoding='utf-8'))
            data['name'] = 'changed while recording'
            scenario.dataset.write_text(json.dumps(data), encoding='utf-8')
        elif change == 'source':
            scenario.audio[0].write_bytes(b'changed after encoding')
        else:
            controller._metadata['effective'][0]['caption'] = 'changed in memory'
        applied.append(change)

    if change == 'during_snapshot':
        module = sys.modules[AceStepCacheSession.__module__]
        watch = module._watch

        def watch_with_change(path):
            observed = watch(path)
            if not applied and Path(path).name.endswith('.tmp.pt'):
                mutate()
            return observed

        monkeypatch.setattr(module, '_watch', watch_with_change)

    def inject(index, path):
        if index != 0:
            return written(index, path)
        if change != 'during_snapshot':
            mutate()
        try:
            written(index, path)
        except PreparedEvidenceChanged:
            rejected.append(index)
            raise
        pytest.fail('accepted an intermediate after a bound input changed')

    monkeypatch.setattr(controller, 'intermediate_written', inject)
    with pytest.raises(RuntimeError, match='Incomplete seeded preprocessing'):
        scenario.run(controller)
    assert applied == [change] and rejected == [0]
    assert 0 not in controller._temps
    _no_manifest(scenario.root)


def test_identical_byte_intermediate_replacement_is_rejected(scenario, monkeypatch):
    controller = scenario.session()
    before = controller.before_intermediate
    replaced = []
    rejected = []

    def checked(path):
        try:
            return before(path)
        except PreparedEvidenceChanged:
            rejected.append(Path(path))
            raise

    def progress(current, total, message):
        if not replaced and message.startswith('[Pass 2] '):
            path = controller._temps[0][0]
            replacement = path.with_name(path.name + '.replacement')
            replacement.write_bytes(path.read_bytes())
            os.replace(replacement, path)
            replaced.append(path)

    monkeypatch.setattr(controller, 'before_intermediate', checked)
    with pytest.raises(RuntimeError, match='Incomplete seeded preprocessing'):
        scenario.run(controller, progress_callback=progress)
    assert len(replaced) == 1 and rejected == replaced
    _no_manifest(scenario.root)


def test_actual_two_pass_publication_and_duplicate_names(scenario):
    controller = scenario.session()
    cuda_before = torch.cuda.is_initialized()
    prior = torch.are_deterministic_algorithms_enabled()
    result = scenario.run(controller)
    assert torch.cuda.is_initialized() == cuda_before
    assert torch.are_deterministic_algorithms_enabled() == prior
    assert result.producer_result['processed'] == result.producer_result['total'] == 2
    assert result.producer_result['failed'] == 0
    assert len({p.name for p in result.sample_paths}) == 2
    assert all(p.name.startswith('sample-') and p.suffix == '.pt' for p in result.sample_paths)
    assert len(list(result.work_dir.glob('*.tmp.pt'))) == 2
    assert not list(result.generation_dir.glob('*.tmp.pt'))
    samples = result.evidence.samples
    assert [s.identity.sample_fields['id'] for s in samples] == ['duplicate', 'duplicate']
    assert [s.identity.sample_fields['caption'] for s in samples] == ['first', 'second']
    assert len({s.identity.sample_id for s in samples}) == 2
    assert result.evidence.dataset_header['name'] == 'original header'
    assert [result.read_sample(i)['metadata']['caption'] for i in range(2)] == ['first', 'second']
    assert all(s.transform.input_channels == 1 and s.transform.crop.length == 96 for s in samples)
    assert all(s.prompt.text_tokens_sha256 and s.prompt.lyric_tokens_sha256 for s in samples)
    assert all(s.sampling.seed is not None and s.sampling.rng_state_sha256 for s in samples)
    assert all(s.sampling.rng_device == 'cpu' for s in samples)
    assert result.evidence.execution.math_policy['deterministic_algorithms'] is True
    observation = result.asset_observation
    assert observation is not None and observation.selected_assets_complete
    # Declared-file completeness is not loaded-model provenance.
    assert 'config_attention_implementation' in observation.returns['vae']
    assert observation.returns['vae']['config_attention_implementation'] is None
    assert observation.returns['text_encoder']['config_attention_implementation'] == 'eager'
    assert observation.returns['condition_encoder']['config_attention_implementation'] == 'eager'
    assert result.evidence.execution.attention_implementation == (
        'text_encoder=eager;condition_encoder=eager')
    assert result.evidence.execution.dependencies['diffusers'] == 'test-diffusers-stub-1'
    assert {call['role'] for call in observation.record['calls']} == {
        'vae', 'tokenizer', 'text_encoder', 'silence_latent', 'condition_encoder'}
    assert result.store_result.loaded_model_provenance.status == 'unknown'
    assert not result.store_result.verified
    assert result.status == 'published', result.diagnostics
    assert result.store_result.decision == 'published'
    assert result.store_result.training_usable
    assert (result.generation_dir / 'manifest.json').is_file()
    hit = controller.store.lookup(result.evidence)
    assert hit.decision == 'hit' and hit.training_usable
    assert hit.loaded_model_provenance.status == 'unknown'


@pytest.mark.parametrize('role', ('text_encoder', 'condition_encoder'))
def test_missing_transformer_attention_is_usable_run_only_not_published(scenario, role):
    scenario.controls.missing_attention = role
    result = scenario.run(scenario.session())
    assert result.status == 'run-only' and result.store_result.decision == 'bypass'
    observation = result.asset_observation
    assert observation is not None and observation.selected_assets_complete
    assert observation.returns['vae']['config_attention_implementation'] is None
    assert observation.returns[role]['config_attention_implementation'] is None
    other = 'condition_encoder' if role == 'text_encoder' else 'text_encoder'
    assert observation.returns[other]['config_attention_implementation'] == 'eager'
    assert result.evidence.execution.attention_implementation is None
    assert any(issue == 'execution.attention_implementation unavailable for: ' + role
               for issue in result.diagnostics)
    marker = json.loads((result.output_dir / 'run-only.json').read_text())
    assert marker['status'] == 'run-only' and marker['reusable'] is False
    _no_manifest(scenario.root)
    assert len(list(result.work_dir.glob('*.tmp.pt'))) == 2
    assert tuple(result.read_sample(0)['context_latents'].shape) == (96, 128)
    assert result.store_result.loaded_model_provenance.status == 'unknown'
    assert not result.store_result.verified


@pytest.mark.parametrize(
    ('role', 'problem', 'fields'),
    (
        ('vae', 'device', ('device',)),
        ('vae', 'dtype', ('vae_dtype',)),
        ('vae', 'module_dtype', ('vae_dtype',)),
        ('text_encoder', 'device', ('device',)),
        ('text_encoder', 'dtype', ('output_dtype',)),
        ('condition_encoder', 'device', ('encoder_device',)),
        ('condition_encoder', 'dtype', ('encoder_dtype',)),
        ('vae', 'parameter_or_buffer_runtime_metadata_missing_or_mixed',
         ('device', 'vae_dtype')),
        ('text_encoder', 'runtime_readback_error:injected', ('device', 'output_dtype')),
        ('condition_encoder', 'runtime_readback_error:injected',
         ('encoder_device', 'encoder_dtype')),
    ),
)
def test_other_runtime_gaps_still_force_run_only(scenario, monkeypatch, role, problem, fields):
    controller = scenario.session()
    original_evidence = controller._evidence

    class RuntimeGap:
        def __init__(self, observation):
            self._observation = observation
            self.returns = dict(observation.returns)
            runtime = dict(self.returns[role])
            if problem in ('device', 'dtype', 'module_dtype'):
                runtime[problem] = None
            else:
                runtime['errors'] = list(runtime.get('errors') or ()) + [problem]
            self.returns[role] = runtime

        def __getattr__(self, name):
            return getattr(self._observation, name)

    def evidence_with_gap(observation, policy):
        assert observation is not None
        return original_evidence(RuntimeGap(observation), policy)

    # Inject only a runtime readback gap; retain the actual file and source report.
    monkeypatch.setattr(controller, '_evidence', evidence_with_gap)
    result = scenario.run(controller)
    assert result.status == 'run-only' and result.store_result.decision == 'bypass'
    assert result.asset_observation.selected_assets_complete
    assert result.evidence.execution.attention_implementation == (
        'text_encoder=eager;condition_encoder=eager')
    for field in fields:
        assert getattr(result.evidence.execution, field) is None
        assert any(issue.startswith('execution.' + field + ' is unavailable or inconsistent:')
                   for issue in result.diagnostics)
    assert result.read_sample(0)['metadata']['caption'] == 'first'
    assert result.store_result.loaded_model_provenance.status == 'unknown'
    _no_manifest(scenario.root)


def test_unknown_dependency_and_unseeded_sampling_do_not_fail_training(scenario):
    del scenario.diffusers.__version__
    result = scenario.run(scenario.session(), vae_sampling_seed=None)
    assert result.status == 'run-only' and result.store_result.decision == 'bypass'
    assert 'diffusers' not in result.evidence.execution.dependencies
    assert any('dependency diffusers' in issue for issue in result.diagnostics)
    assert all(s.sampling.seed is None and s.sampling.rng_state_sha256 is None
               for s in result.evidence.samples)
    assert result.read_sample(1)['metadata']['caption'] == 'second'
    _no_manifest(scenario.root)


def test_unavailable_math_readback_runs_only(scenario, monkeypatch):
    monkeypatch.setattr(torch, 'is_deterministic_algorithms_warn_only_enabled', None)
    result = scenario.run(scenario.session())
    assert result.status == 'run-only'
    assert result.evidence.execution.math_policy is None
    assert any('math policy' in issue for issue in result.diagnostics)
    assert result.read_sample(0)['metadata']['caption'] == 'first'
    _no_manifest(scenario.root)


def test_seeded_audio_mutation_fails_and_retains_artifacts(scenario):
    scenario.controls.mutate_audio = True
    with pytest.raises(RuntimeError, match='Incomplete seeded preprocessing'):
        scenario.run(scenario.session())
    _no_manifest(scenario.root)
    assert list(scenario.root.glob('work-gen-*'))


@pytest.mark.parametrize('change', ('metadata', 'same_bytes', 'audio', 'intermediate'))
def test_input_or_intermediate_mutation_never_publishes(scenario, change):
    changed = False

    def callback(current, total, message):
        nonlocal changed
        if changed:
            return
        if change in ('metadata', 'same_bytes') and message.startswith('[Pass 1] '):
            if change == 'metadata':
                data = json.loads(scenario.dataset.read_text())
                data['name'] = 'changed during run'
                scenario.dataset.write_text(json.dumps(data))
            else:
                info = scenario.dataset.stat()
                os.utime(scenario.dataset, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
            changed = True
        elif change in ('audio', 'intermediate') and message.startswith('[Pass 2] '):
            if change == 'audio':
                scenario.audio[0].write_bytes(b'changed audio')
            else:
                temp = next(scenario.root.glob('work-gen-*/*.tmp.pt'))
                temp.write_bytes(temp.read_bytes() + b'changed')
            changed = True

    with pytest.raises((RuntimeError, PreparedEvidenceChanged, CacheValidationError)):
        scenario.run(scenario.session(), progress_callback=callback)
    assert changed
    _no_manifest(scenario.root)
    assert list(scenario.root.glob('work-gen-*'))


@pytest.mark.parametrize('failure', ('extra', 'missing', 'mutated_final'))
def test_actual_output_set_is_checked_even_with_unknown_evidence(scenario, failure):
    scenario.controls.missing_attention = 'text_encoder'
    injected = False

    def callback(current, total, message):
        nonlocal injected
        if message != '[Pass 2] Done' or injected:
            return
        generation = next(scenario.root.glob('gen-*'))
        payload = next(generation.glob('sample-*.pt'))
        if failure == 'extra':
            (generation / 'extra.pt').write_bytes(b'extra')
        elif failure == 'missing':
            payload.unlink()
        else:
            payload.write_bytes(payload.read_bytes() + b'changed')
        injected = True

    with pytest.raises((CacheValidationError, PreparedEvidenceChanged)):
        scenario.run(scenario.session(), progress_callback=callback)
    assert injected
    _no_manifest(scenario.root)
    assert len(list(scenario.root.glob('work-gen-*/*.tmp.pt'))) == 2


def test_partial_cancel_and_late_cancel_do_not_publish(scenario):
    calls = 0

    def cancel_partial():
        nonlocal calls
        calls += 1
        return calls > 1

    with pytest.raises(RuntimeError, match='Incomplete seeded preprocessing'):
        scenario.run(scenario.session(), cancel_check=cancel_partial)
    _no_manifest(scenario.root)
    assert len(list(scenario.root.glob('work-gen-*/*.tmp.pt'))) == 1

    cancelled = False

    def progress(current, total, message):
        nonlocal cancelled
        if message == '[Pass 2] Done':
            cancelled = True

    with pytest.raises(RuntimeError, match='Cancelled cache session'):
        scenario.run(scenario.session(), progress_callback=progress, cancel_check=lambda: cancelled)
    _no_manifest(scenario.root)
    assert len(list(scenario.root.glob('work-gen-*/*.tmp.pt'))) == 3


def test_control_signal_is_preserved_and_work_is_not_removed(scenario):
    signal = KeyboardInterrupt('stop')
    prior = torch.are_deterministic_algorithms_enabled()

    def progress(current, total, message):
        if message == '[Pass 1] Done':
            raise signal

    with pytest.raises(KeyboardInterrupt) as caught:
        scenario.run(scenario.session(), progress_callback=progress)
    assert caught.value is signal
    assert torch.are_deterministic_algorithms_enabled() == prior
    assert len(list(scenario.root.glob('work-gen-*/*.tmp.pt'))) == 2
    _no_manifest(scenario.root)


def test_returned_counts_are_checked_without_seed(scenario, monkeypatch):
    original = scenario.producer._pass2_heavy

    def wrong_count(*args, **kwargs):
        processed, failed = original(*args, **kwargs)
        return processed + 1, failed

    monkeypatch.setattr(scenario.producer, '_pass2_heavy', wrong_count)
    with pytest.raises(CacheValidationError, match='producer count processed'):
        scenario.run(scenario.session(), vae_sampling_seed=None)
    assert len(list(scenario.root.glob('work-gen-*/*.tmp.pt'))) == 2
    _no_manifest(scenario.root)


def test_legacy_call_keeps_stem_layout_and_cleanup(scenario, tmp_path):
    dataset = tmp_path / 'legacy.json'
    dataset.write_text(json.dumps({'samples': [{'audio_path': str(scenario.audio[0]),
                                                'caption': 'legacy', 'lyrics': '[Instrumental]'}]}))
    out = tmp_path / 'legacy-output'
    result = scenario.producer.preprocess_audio_files(
        audio_dir=None, output_dir=str(out), checkpoint_dir=str(scenario.checkpoints),
        variant='base', dataset_json=str(dataset), device='cpu', precision='fp32',
        max_duration=0.002,
    )
    assert result['processed'] == result['total'] == 1 and result['failed'] == 0
    assert {path.name for path in out.iterdir()} == {'song.pt'}
    assert torch.load(out / 'song.pt', map_location='cpu', weights_only=True)['metadata']['caption'] == 'legacy'
    assert not scenario.root.exists()


def _test_nvidia_report(version='615.71.09', compiler='12.3.0'):
    return (f'NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {version}  '
            'Release Build  (PRIVATE-BUILDER@PRIVATE-HOST)\n'
            f'GCC version:  gcc version {compiler} (PRIVATE-HOST)\n')


@pytest.fixture
def fake_initialized_cuda(tmp_path, monkeypatch):
    module = sys.modules[AceStepCacheSession.__module__]
    report = tmp_path / 'nvidia-version'
    host = {'fixture': 'cpu-build'}
    actual_is_initialized = torch.cuda.is_initialized
    before = actual_is_initialized()
    monkeypatch.setattr(module, '_NVIDIA_KERNEL_MODULE_REPORT_PATH', report)
    monkeypatch.setattr(module, '_host_material', lambda: (host, None))
    monkeypatch.delattr(torch._C, '_cuda_getDriverVersion', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.version, 'cuda', '12.6')
    monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: 91000)

    calls, current_calls = [], []
    props = types.SimpleNamespace(name='Synthetic GPU', major=9, minor=0,
                                  total_memory=16_000_000, multi_processor_count=12)

    def selected_properties(index):
        assert type(index) is int and index in (0, 1)
        calls.append(index)
        return props

    def current_device():
        current_calls.append(0)
        return 0

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CUDA initialization or device enumeration')

    for name in ('init', '_lazy_init', 'device_count', 'is_available', 'get_device_properties'):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    for name in ('_cuda_init', '_cuda_getDeviceCount'):
        monkeypatch.setattr(torch._C, name, forbidden, raising=False)
    monkeypatch.setattr(torch.cuda, 'current_device', current_device)
    monkeypatch.setattr(torch.cuda, '_get_device_properties', selected_properties, raising=False)
    yield types.SimpleNamespace(module=module, report=report, host=host, props=props,
                                calls=calls, current_calls=current_calls)
    assert actual_is_initialized() == before


def test_nvidia_report_fingerprint_without_private_driver_api(fake_initialized_cuda, monkeypatch):
    fake = fake_initialized_cuda
    text = _test_nvidia_report()
    fake.report.write_text(text, encoding='utf-8')
    captured = []
    canonical = fake.module.canonical_bytes

    def capture(material):
        captured.append(material)
        return canonical(material)

    monkeypatch.setattr(fake.module, 'canonical_bytes', capture)
    fingerprint, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
    assert not hasattr(torch._C, '_cuda_getDriverVersion')
    assert issue is None and fingerprint is not None
    prefix = 'observed-device-sha256:'
    assert fingerprint.startswith(prefix) and fake.module.is_sha256(fingerprint[len(prefix):])
    normalized = '\n'.join(' '.join(line.split()) for line in text.splitlines())
    report_hash = fake.module.hashlib.sha256(normalized.encode('utf-8')).hexdigest()
    assert captured[0]['host'] == fake.host
    assert captured[0]['devices']['cuda:0'] == {
        'backend': 'cuda', 'name': 'Synthetic GPU', 'major': 9, 'minor': 0,
        'total_memory': 16_000_000, 'multiprocessors': 12,
        'nvidia_kernel_module_report_sha256': report_hash, 'cuda_build': '12.6', 'cudnn': 91000,
    }
    assert 'PRIVATE' not in json.dumps(captured[0]) and 'PRIVATE' not in fingerprint
    assert fake.calls == [0] and fake.current_calls == []


def test_nvidia_report_normalization_and_changes_affect_fingerprint(fake_initialized_cuda):
    fake = fake_initialized_cuda
    text = _test_nvidia_report()

    def fingerprint():
        value, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
        assert issue is None and value is not None
        return value

    fake.report.write_text(text, encoding='utf-8')
    original = fingerprint()
    equivalent = '\n  ' + text.replace('  ', '\t').replace('\n', '\r\n') + '\n'
    fake.report.write_bytes(equivalent.encode('utf-8'))
    assert fingerprint() == original
    for changed in (text.replace('615.71.09', '615.71.10'),
                    text.replace('12.3.0', '12.4.0'),
                    text.replace('PRIVATE-BUILDER', 'OTHER-BUILDER')):
        fake.report.write_text(changed, encoding='utf-8')
        assert fingerprint() != original


def test_nvidia_report_accepts_proprietary_linux_layout(fake_initialized_cuda):
    fake = fake_initialized_cuda
    fake.report.write_text(
        'NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.15  Fri Feb 2 18:44:47 UTC 2024\n'
        'GCC version:  11.4.0\n', encoding='utf-8')
    fingerprint, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
    assert fingerprint is not None and issue is None


@pytest.mark.parametrize('case', (
    'missing', 'directory', 'empty', 'blank', 'bad_header', 'bad_version',
    'truncated', 'bad_gcc', 'invalid_utf8', 'control', 'extra_line', 'oversize',
))
def test_nvidia_report_unknown_for_missing_empty_or_malformed(fake_initialized_cuda, case):
    fake = fake_initialized_cuda
    raw = _test_nvidia_report().encode('utf-8')
    if case == 'directory':
        fake.report.mkdir()
    elif case != 'missing':
        if case == 'empty':
            raw = b''
        elif case == 'blank':
            raw = b' \t\r\n'
        elif case == 'bad_header':
            raw = raw.replace(b'NVRM version:', b'WRONG version:')
        elif case == 'bad_version':
            raw = raw.replace(b'615.71.09', b'unknown')
        elif case == 'truncated':
            raw = raw.split(b'\n', 1)[0] + b'\n'
        elif case == 'bad_gcc':
            raw = raw.replace(b'gcc version 12.3.0', b'unknown')
        elif case == 'invalid_utf8':
            raw += b'\xff'
        elif case == 'control':
            raw += b'\x00'
        elif case == 'extra_line':
            raw += b'extra PRIVATE-BUILDER\n'
        elif case == 'oversize':
            raw = b'x' * (fake.module._NVIDIA_KERNEL_MODULE_REPORT_MAX_BYTES + 1)
        fake.report.write_bytes(raw)
    fingerprint, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
    assert fingerprint is None and issue
    category = ('unavailable' if case in ('missing', 'directory') else
                'empty' if case in ('empty', 'blank') else
                'exceeds' if case == 'oversize' else 'malformed')
    assert 'Linux NVIDIA kernel module report' in issue and category in issue
    assert 'PRIVATE' not in issue
    assert fake.calls == [] and fake.current_calls == []


def test_cuda_fingerprint_requires_existing_initialization(fake_initialized_cuda, monkeypatch):
    fake = fake_initialized_cuda

    def forbidden(*args, **kwargs):
        pytest.fail('report was read before the CUDA initialization guard')

    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(fake.module, '_nvidia_kernel_module_report_sha256', forbidden)
    fingerprint, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
    assert fingerprint is None
    assert issue == 'CUDA was not initialized at the observed device boundary'
    assert fake.calls == [] and fake.current_calls == []


def test_cpu_device_fingerprint_is_unchanged(fake_initialized_cuda, monkeypatch):
    fake = fake_initialized_cuda

    def forbidden(*args, **kwargs):
        pytest.fail('CPU fingerprint touched CUDA or the NVIDIA report')

    monkeypatch.setattr(torch.cuda, 'is_initialized', forbidden)
    monkeypatch.setattr(fake.module, '_nvidia_kernel_module_report_sha256', forbidden)
    material = {'host': fake.host, 'devices': {'cpu': {'backend': 'cpu'}}}
    expected = 'observed-device-sha256:' + fake.module.hashlib.sha256(
        fake.module.canonical_bytes(material)).hexdigest()
    assert fake.module._device_fingerprint('cpu', 'cpu') == (expected, None)
    assert fake.calls == [] and fake.current_calls == []


@pytest.mark.parametrize('gap', ('cuda_build', 'cudnn', 'gpu_name'))
def test_nvidia_report_does_not_override_other_cuda_guards(fake_initialized_cuda, monkeypatch, gap):
    fake = fake_initialized_cuda
    fake.report.write_text(_test_nvidia_report(), encoding='utf-8')
    if gap == 'cuda_build':
        monkeypatch.setattr(torch.version, 'cuda', None)
    elif gap == 'cudnn':
        monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: None)
    else:
        fake.props.name = 'unknown'
    fingerprint, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
    assert fingerprint is None
    assert issue == 'CUDA properties, build or cuDNN readback is unavailable'


def test_cuda_fingerprint_requires_initialized_property_reader(fake_initialized_cuda, monkeypatch):
    fake = fake_initialized_cuda
    fake.report.write_text(_test_nvidia_report(), encoding='utf-8')
    monkeypatch.delattr(torch.cuda, '_get_device_properties')
    fingerprint, issue = fake.module._device_fingerprint('cuda:0', 'cuda:0')
    assert fingerprint is None and 'properties readback is unavailable' in issue
    assert fake.calls == []


def test_nvidia_report_read_once_for_selected_cuda_devices(fake_initialized_cuda, monkeypatch):
    fake = fake_initialized_cuda
    fake.report.write_text(_test_nvidia_report(), encoding='utf-8')
    reads = []
    original = fake.module._nvidia_kernel_module_report_sha256

    def read_report():
        reads.append(1)
        return original()

    monkeypatch.setattr(fake.module, '_nvidia_kernel_module_report_sha256', read_report)
    fingerprint, issue = fake.module._device_fingerprint('cuda:1', 'cuda:0')
    assert fingerprint is not None and issue is None
    assert reads == [1] and fake.calls == [0, 1] and fake.current_calls == []
    fake.calls.clear()
    fingerprint, issue = fake.module._device_fingerprint('cuda', 'cuda')
    assert fingerprint is not None and issue is None
    assert reads == [1, 1] and fake.calls == [0] and fake.current_calls == [0]


@pytest.mark.parametrize('case', ('missing', 'empty', 'malformed'))
def test_nvidia_report_unknown_forces_session_run_only(scenario, tmp_path, monkeypatch, case):
    module = sys.modules[AceStepCacheSession.__module__]
    report = tmp_path / 'nvidia-session-version'
    if case == 'empty':
        report.write_bytes(b'')
    elif case == 'malformed':
        report.write_bytes(b'PRIVATE-BUILDER is not a kernel module report')
    monkeypatch.setattr(module, '_NVIDIA_KERNEL_MODULE_REPORT_PATH', report)
    original_fingerprint = module._device_fingerprint
    actual_is_initialized = torch.cuda.is_initialized
    before = actual_is_initialized()

    # Inject only the metadata readback at the publication boundary. The
    # producer itself remains CPU-only; this is not a real CUDA producer test.
    def synthetic_cuda_fingerprint(_device, _encoder_device):
        def forbidden(*args, **kwargs):
            pytest.fail('unexpected CUDA initialization, enumeration or property access')

        with monkeypatch.context() as patch:
            patch.setattr(module, '_host_material', lambda: ({'fixture': 'host'}, None))
            patch.setattr(torch.cuda, 'is_initialized', lambda: True)
            for name in ('init', '_lazy_init', 'device_count', 'is_available',
                         'get_device_properties', 'current_device', '_get_device_properties'):
                patch.setattr(torch.cuda, name, forbidden, raising=False)
            for name in ('_cuda_init', '_cuda_getDeviceCount'):
                patch.setattr(torch._C, name, forbidden, raising=False)
            patch.delattr(torch._C, '_cuda_getDriverVersion', raising=False)
            return original_fingerprint('cuda:0', 'cuda:0')

    monkeypatch.setattr(module, '_device_fingerprint', synthetic_cuda_fingerprint)
    result = scenario.run(scenario.session())
    assert result.status == 'run-only' and result.store_result.decision == 'bypass'
    assert result.evidence.execution.device_fingerprint is None
    assert any('execution.device_fingerprint: Linux NVIDIA kernel module report' in issue
               for issue in result.diagnostics)
    assert all('PRIVATE-BUILDER' not in issue for issue in result.diagnostics)
    assert result.read_sample(0)['metadata']['caption'] == 'first'
    assert actual_is_initialized() == before
    _no_manifest(scenario.root)
