import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
LOADER = ROOT / 'vendor' / 'ACE-Step-1.5' / 'acestep' / 'training_v2' / 'model_loader.py'

import arrietty.training.acestep_cache_assets as assets
from arrietty.training.acestep_cache_assets import (
    AceStepAssetObserver, DirectoryInventory, MathPolicyChanged, MathPolicyRestoreError,
    MathPolicyUnavailable, deterministic_math_policy,
)
from arrietty.training.acestep_cache_pipeline import FileSnapshot


@pytest.fixture(scope='module')
def real_torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        pytest.skip('PyTorch unavailable; real loader and CPU Torch tests are not exercised: ' + type(exc).__name__)
    return torch


def _loader(path=LOADER):
    spec = importlib.util.spec_from_file_location('asset_test_model_loader', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _layout(tmp_path, torch):
    root = tmp_path / 'checkpoints'
    for name in ('vae', 'Qwen3-Embedding-0.6B', 'acestep-v15-base'):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / 'config.json').write_bytes(b'{}')
        (directory / 'weights.safetensors').write_bytes(('weights-' + name).encode())
    (root / 'Qwen3-Embedding-0.6B' / 'tokenizer.json').write_bytes(b'tokenizer-data')
    torch.save(torch.arange(128, dtype=torch.float32).reshape(1, 64, 2), root / 'silence_latent.pt')
    return root


def _observer(source=LOADER, inventories=None):
    if inventories is None:
        inventories = {
            'vae': DirectoryInventory(('config.json', 'weights.safetensors')),
            'text_encoder': DirectoryInventory(('config.json', 'weights.safetensors', 'tokenizer.json')),
            'tokenizer': DirectoryInventory(('config.json', 'weights.safetensors', 'tokenizer.json')),
            'condition_encoder': DirectoryInventory(('config.json', 'weights.safetensors')),
        }
    return AceStepAssetObserver(source_files=(source,), inventories=inventories, source_identity='loader-test')


def _install_constructors(monkeypatch, torch, *, on_call=None, mutate=None, failure=None,
                          placement_failure=None, attention='eager', vae_without_attention=False,
                          vae_without_module_dtype=False, actions=None):
    calls = []

    class Tiny(torch.nn.Module):
        def __init__(self, role):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.config = (types.SimpleNamespace() if role == 'vae' and vae_without_attention
                           else types.SimpleNamespace(_attn_implementation=attention))
            self.role = role

        @property
        def dtype(self):
            if self.role == 'vae' and vae_without_module_dtype:
                return None
            return self.weight.dtype

        def to(self, *args, **kwargs):
            if actions is not None:
                actions.append(('place', self.role))
            if placement_failure is not None and self.role == placement_failure[0]:
                raise placement_failure[1]
            return super().to(*args, **kwargs)

    class Tokenizer:
        pass

    def construct(role, path, kwargs):
        if actions is not None:
            actions.append(('construct', role))
        directory = Path(path)
        if failure is not None and role == failure[0]:
            raise failure[1]
        if on_call is not None:
            on_call(role, directory, kwargs)
        name = 'tokenizer.json' if role == 'tokenizer' else 'weights.safetensors'
        content = (directory / name).read_bytes()
        calls.append((role, str(directory.resolve()), content, dict(kwargs)))
        if mutate is not None:
            mutate(role, directory)
        return Tokenizer() if role == 'tokenizer' else Tiny(role)

    class AutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            role = 'text_encoder' if Path(path).name == 'Qwen3-Embedding-0.6B' else 'condition_encoder'
            return construct(role, path, kwargs)

    class AutoTokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return construct('tokenizer', path, kwargs)

    class AutoencoderOobleck:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return construct('vae', path, kwargs)

    transformers = types.ModuleType('transformers')
    transformers.AutoModel = AutoModel
    transformers.AutoTokenizer = AutoTokenizer
    diffusers = types.ModuleType('diffusers')
    models = types.ModuleType('diffusers.models')
    models.AutoencoderOobleck = AutoencoderOobleck
    diffusers.models = models
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setitem(sys.modules, 'diffusers', diffusers)
    monkeypatch.setitem(sys.modules, 'diffusers.models', models)
    return calls


def _sequential(loader, root, observer):
    vae = loader.load_vae(root, 'cpu', 'fp16', asset_observer=observer)
    tokenizer, encoder = loader.load_text_encoder(root, 'cpu', 'fp16', asset_observer=observer)
    silence = loader.load_silence_latent(root, 'cpu', 'fp16', variant='base', asset_observer=observer)
    model = loader.load_decoder_for_training(root, 'base', 'cpu', 'fp16', asset_observer=observer)
    return vae, tokenizer, encoder, silence, model


def _other_roles(loader, root, observer):
    loader.load_text_encoder(root, 'cpu', 'fp32', asset_observer=observer)
    loader.load_silence_latent(root, 'cpu', 'fp32', variant='base', asset_observer=observer)
    loader.load_decoder_for_training(root, 'base', 'cpu', 'fp32', asset_observer=observer)


def _assert_other_roles_complete(report):
    roles = report.revisions.as_dict()['roles']
    for role in ('text_encoder', 'tokenizer', 'condition_encoder', 'silence_latent'):
        assert roles[role]['status'] == 'complete'


def _assert_boundary_scopes(report):
    assert report.loaded_model_provenance.status == 'unknown'
    record = report.record
    assert record['loaded_model_provenance'] == 'unknown'
    assert not set(record).intersection({
        'session', 'execution_receipt', 'producer_evidence', 'publication', 'cache_hit',
    })
    transform = report.revisions.as_dict()['transform']
    assert transform['revision']['status'] == 'unknown'
    assert transform['revision']['value'] is None
    assert transform['parameters'] is None


def _has_runtime_issue(report, role, boundary, error):
    return any(item['role'] == role and item['boundary'] == boundary
               and item['status'] == 'unknown' and error in item['errors']
               for item in report.runtime_issues)


def test_real_component_boundaries_and_returned_runtime(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    observer = _observer()
    original_source = LOADER.read_bytes()
    original_weights = (root / 'vae' / 'weights.safetensors').read_bytes()
    seen = []

    def at_constructor(role, path, kwargs):
        call = observer.report().record['calls'][-1]
        assert call['role'] == role and call['after'] is None
        assert call['before']['selection']['path'] == str(path.resolve())
        assert call['before']['selection']['files']
        seen.append(role)

    _install_constructors(monkeypatch, real_torch, on_call=at_constructor)
    vae, tokenizer, encoder, silence, model = _sequential(loader, root, observer)
    report = observer.report()
    assert seen == ['vae', 'tokenizer', 'text_encoder', 'condition_encoder']
    assert report.selected_assets_complete
    assert report.loaded_model_provenance.status == 'unknown'
    assert report.revisions.revision_report().valid
    calls = {call['role']: call for call in report.record['calls']}
    assert set(calls) == {'vae', 'tokenizer', 'text_encoder', 'condition_encoder', 'silence_latent'}
    for call in calls.values():
        assert call['after']['outcome'] == 'ok'
        assert call['before']['selection'] == call['after']['point']['selection']
        assert call['before']['selection'] == call['returned']['point']['selection']
    assert calls['condition_encoder']['options']['attn_implementation'] == 'sdpa'
    assert report.returns['condition_encoder']['config_attention_implementation'] == 'eager'
    assert report.returns['vae']['device'] == 'cpu'
    assert report.returns['vae']['dtype'] == report.returns['vae']['module_dtype'] == 'torch.float16'
    assert report.returns['text_encoder']['dtype'] == 'torch.float16'
    assert report.returns['silence_latent']['shape'] == [1, 2, 64]
    assert str(silence.dtype) == 'torch.float16'
    assert not model.training and not encoder.training and not vae.training
    labels = report.revisions.as_dict()['revisions']
    assert labels['source_revision']['value'].startswith('selected-source-sha256:')
    assert labels['model_revision']['value'].startswith('selected-assets-sha256:')
    assert LOADER.read_bytes() == original_source
    assert (root / 'vae' / 'weights.safetensors').read_bytes() == original_weights


def test_combined_loader_and_legacy_default(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    observer = _observer()
    models = loader.load_preprocessing_models(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    loader.load_silence_latent(root, 'cpu', 'fp32', variant='base', asset_observer=observer)
    assert set(models) == {'model', 'vae', 'text_tokenizer', 'text_encoder'}
    assert observer.report().selected_assets_complete
    legacy = loader.load_preprocessing_models(root, 'base', 'cpu', 'fp32')
    assert legacy['vae'] is not None and legacy['text_encoder'] is not None
    assert loader.load_silence_latent(root, 'cpu', 'fp32', variant='base').shape == (1, 2, 64)


def test_changed_weights_at_same_path_change_revision(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    first_observer = _observer()
    _sequential(loader, root, first_observer)
    first = first_observer.report()
    weight = root / 'vae' / 'weights.safetensors'
    weight.write_bytes(b'new-temporary-weight-bytes')
    second_observer = _observer()
    _sequential(loader, root, second_observer)
    second = second_observer.report()
    assert first.selected_assets_complete and second.selected_assets_complete
    first_doc, second_doc = first.revisions.as_dict(), second.revisions.as_dict()
    before = next(item for item in first_doc['roles']['vae']['files'] if item['path'] == str(weight.resolve()))
    after = next(item for item in second_doc['roles']['vae']['files'] if item['path'] == str(weight.resolve()))
    assert before['path'] == after['path'] and before['sha256'] != after['sha256']
    assert first_doc['revisions']['model_revision'] != second_doc['revisions']['model_revision']


def test_vae_without_attention_keeps_selected_revisions_valid(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    reference_observer = _observer()
    _sequential(loader, root, reference_observer)
    reference = reference_observer.report()

    _install_constructors(monkeypatch, real_torch, vae_without_attention=True)
    observer = _observer()
    vae, tokenizer, encoder, silence, model = _sequential(loader, root, observer)
    report = observer.report()
    assert isinstance(vae, real_torch.nn.Module)
    assert not hasattr(vae.config, '_attn_implementation')
    assert not hasattr(vae.config, 'attn_implementation')
    assert reference.selected_assets_complete and report.selected_assets_complete
    assert reference.revisions.revision_report().valid
    assert report.revisions.revision_report().valid
    document = report.revisions.as_dict()
    reference_document = reference.revisions.as_dict()
    assert document['roles'] == reference_document['roles']
    assert document['revisions'] == reference_document['revisions']
    assert all(role['status'] == 'complete' for role in document['roles'].values())
    assert document['revisions']['source_revision']['status'] == 'declared'
    assert document['revisions']['source_revision']['value'].startswith('selected-source-sha256:')
    assert document['revisions']['model_revision']['status'] == 'declared'
    assert document['revisions']['model_revision']['value'].startswith('selected-assets-sha256:')

    calls = {call['role']: call for call in report.record['calls']}
    for call in calls.values():
        assert call['after']['outcome'] == 'ok'
        assert call['before']['selection'] == call['after']['point']['selection']
        assert call['before']['selection'] == call['returned']['point']['selection']
    assert calls['vae']['after']['runtime']['config_attention_implementation'] is None
    runtime = report.returns['vae']
    assert runtime['config_attention_implementation'] is None
    assert runtime['status'] == 'unknown'
    assert 'config_attention_implementation_unavailable' in runtime['errors']
    assert _has_runtime_issue(report, 'vae', 'after_load', 'config_attention_implementation_unavailable')
    assert _has_runtime_issue(report, 'vae', 'returned', 'config_attention_implementation_unavailable')
    assert report.runtime_issues == tuple(report.record['runtime_issues'])
    assert 'vae: returned runtime metadata unknown' in report.issues
    assert 'vae: returned runtime: config_attention_implementation_unavailable' in report.issues
    assert calls['condition_encoder']['options']['attn_implementation'] == 'sdpa'
    assert report.returns['condition_encoder']['config_attention_implementation'] == 'eager'
    _assert_boundary_scopes(report)


def test_missing_vae_module_dtype_is_runtime_only(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch, vae_without_module_dtype=True)
    observer = _observer()
    vae, tokenizer, encoder, silence, model = _sequential(loader, root, observer)
    report = observer.report()
    assert vae.dtype is None
    assert report.selected_assets_complete
    assert report.revisions.revision_report().valid
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'complete'
    runtime = report.returns['vae']
    assert runtime['device'] == 'cpu'
    assert runtime['dtype'] == 'torch.float16'
    assert runtime['module_dtype'] is None
    assert runtime['config_attention_implementation'] == 'eager'
    assert runtime['status'] == 'unknown'
    assert 'vae_dtype_property_missing_or_mixed' in runtime['errors']
    assert _has_runtime_issue(report, 'vae', 'returned', 'vae_dtype_property_missing_or_mixed')
    assert 'vae: returned runtime: vae_dtype_property_missing_or_mixed' in report.issues
    _assert_boundary_scopes(report)


def test_unknown_parameter_device_and_dtype_are_runtime_only(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    observer = _observer()

    class BufferOnlyVAE(real_torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('weight', real_torch.ones(1))
            self.config = types.SimpleNamespace(_attn_implementation='eager')

        @property
        def dtype(self):
            return self.weight.dtype

    path = root / 'vae'
    token = observer.before_load(role='vae', path=path, operation='from_pretrained',
                                 options={}, source_path=LOADER)
    value = BufferOnlyVAE()
    observer.after_load(token=token, role='vae', path=path, source_path=LOADER,
                        value=value, error_type=None)
    observer.returned(role='vae', path=path, source_path=LOADER, value=value)
    _other_roles(loader, root, observer)
    report = observer.report()
    assert report.selected_assets_complete
    assert report.revisions.revision_report().valid
    runtime = report.returns['vae']
    assert runtime['device'] is None and runtime['dtype'] is None
    assert runtime['status'] == 'unknown'
    assert 'parameter_or_buffer_runtime_metadata_missing_or_mixed' in runtime['errors']
    assert _has_runtime_issue(report, 'vae', 'returned',
                              'parameter_or_buffer_runtime_metadata_missing_or_mixed')
    assert ('vae: returned runtime: parameter_or_buffer_runtime_metadata_missing_or_mixed'
            in report.issues)
    _assert_boundary_scopes(report)


def test_weight_change_during_load_is_partial(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    observer = _observer()
    def mutate(role, directory):
        if role == 'vae':
            (directory / 'weights.safetensors').write_bytes(b'changed-during-load')
    _install_constructors(monkeypatch, real_torch, mutate=mutate)
    assert loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer) is not None
    report = observer.report()
    call = report.record['calls'][0]
    assert call['before']['selection']['files'] != call['after']['point']['selection']['files']
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'partial'
    assert not report.selected_assets_complete


@pytest.mark.parametrize('case', (
    'mutation', 'missing_file', 'missing_inventory', 'empty_inventory', 'hash_error',
))
def test_full_run_file_failures_remain_incomplete(case, tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    inventories = dict(_observer()._inventories)
    if case == 'missing_file':
        inventories['vae'] = DirectoryInventory(('config.json', 'weights.safetensors', 'absent.safetensors'))
    elif case == 'missing_inventory':
        del inventories['vae']
    elif case == 'empty_inventory':
        inventories['vae'] = DirectoryInventory(())

    def mutate(role, directory):
        if case == 'mutation' and role == 'vae':
            (directory / 'weights.safetensors').write_bytes(b'changed-during-boundary')

    if case == 'hash_error':
        original_capture = FileSnapshot.capture
        target = (root / 'vae' / 'weights.safetensors').resolve()
        def fail_capture(path):
            if Path(path) == target:
                raise OSError('simulated snapshot failure')
            return original_capture(path)
        monkeypatch.setattr(FileSnapshot, 'capture', staticmethod(fail_capture))

    _install_constructors(monkeypatch, real_torch, mutate=mutate, vae_without_attention=True)
    observer = _observer(inventories=inventories)
    vae, tokenizer, encoder, silence, model = _sequential(loader, root, observer)
    assert vae is not None
    report = observer.report()
    roles = report.revisions.as_dict()['roles']
    expected_status = 'missing' if case in ('missing_inventory', 'empty_inventory') else 'partial'
    expected_error = {
        'mutation': 'selected files changed across load boundary',
        'missing_file': 'FileNotFoundError',
        'missing_inventory': 'DirectoryInventoryMissing',
        'empty_inventory': 'DirectoryInventoryMissing',
        'hash_error': 'OSError',
    }[case]
    assert roles['vae']['status'] == expected_status
    assert expected_error in {failure['error'] for failure in roles['vae']['failures']}
    assert roles['preprocess']['status'] == 'complete'
    _assert_other_roles_complete(report)
    assert not report.selected_assets_complete
    assert not report.revisions.revision_report().valid
    assert _has_runtime_issue(report, 'vae', 'returned', 'config_attention_implementation_unavailable')
    _assert_boundary_scopes(report)


def test_missing_files_directories_and_runtime_metadata(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch, attention=None)
    observer = _observer(inventories={'vae': DirectoryInventory(('config.json', 'absent.safetensors'))})
    loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    report = observer.report()
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'partial'
    assert report.returns['vae']['config_attention_implementation'] is None
    assert report.returns['vae']['status'] == 'unknown'
    assert not report.selected_assets_complete
    missing = _observer()
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match='VAE directory not found'):
        loader.load_vae(empty, asset_observer=missing)
    with pytest.raises(FileNotFoundError, match='Text encoder directory not found'):
        loader.load_text_encoder(empty, asset_observer=missing)
    record = missing.report().record
    assert record['missing']['vae'][0]['reason'] == 'vae_directory_missing'
    assert record['missing']['tokenizer'][0]['reason'] == 'text_directory_missing'
    assert record['missing']['text_encoder'][0]['reason'] == 'text_directory_missing'
    assert not missing.report().selected_assets_complete


def test_silence_search_fallback_and_absent_generated_fallback(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    fallback_dir = root / 'acestep-v15-turbo'
    fallback_dir.mkdir()
    fallback = fallback_dir / 'silence_latent.pt'
    (root / 'silence_latent.pt').replace(fallback)
    observer = _observer()
    result = loader.load_silence_latent(root, 'cpu', 'fp32', variant='base', asset_observer=observer)
    call = observer.report().record['calls'][0]
    assert call['before']['selection']['path'] == str(fallback.resolve())
    assert call['operation'] == 'torch.load' and tuple(result.shape) == (1, 2, 64)
    fallback.unlink()
    absent = _observer()
    with pytest.raises(FileNotFoundError, match='silence_latent.pt not found'):
        loader.load_silence_latent(root, 'cpu', 'fp32', variant='base', asset_observer=absent)
    generated_by_an_external_caller = real_torch.zeros(1, 2, 64)
    assert tuple(generated_by_an_external_caller.shape) == (1, 2, 64)
    report = absent.report()
    assert report.record['missing']['silence_latent'][0]['reason'] == 'silence_file_not_found_in_search'
    assert report.revisions.as_dict()['roles']['silence_latent']['files'] == []
    assert not report.selected_assets_complete


def test_original_loader_error_and_observer_error_are_separate(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    original = RuntimeError('constructor failure')
    _install_constructors(monkeypatch, real_torch, failure=('vae', original))
    class BrokenObserver(AceStepAssetObserver):
        def before_load(self, **kwargs):
            raise RuntimeError('observer failure')
    base = _observer()
    observer = BrokenObserver(source_files=(LOADER,), inventories=base._inventories, source_identity='loader-test')
    with pytest.raises(RuntimeError) as caught:
        loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is original
    report = observer.report()
    assert any('observer_error:before_load:RuntimeError' in issue for issue in report.issues)
    assert not report.selected_assets_complete


@pytest.mark.parametrize('event', ('before_load', 'after_load', 'returned'))
def test_observer_exceptions_allow_loading_but_mark_selection_unknown(event, tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    actions = []
    _install_constructors(monkeypatch, real_torch, actions=actions)
    observer = _observer()
    original = getattr(observer, event)

    def fail_after_observing(**details):
        result = original(**details)
        if details.get('role') == 'vae':
            raise ValueError('observer failure')
        return result

    monkeypatch.setattr(observer, event, fail_after_observing)
    vae, tokenizer, encoder, silence, model = _sequential(loader, root, observer)
    assert all(value is not None for value in (vae, tokenizer, encoder, silence, model))
    assert [role for action, role in actions if action == 'construct'] == [
        'vae', 'tokenizer', 'text_encoder', 'condition_encoder',
    ]
    report = observer.report()
    assert 'observer_error:' + event + ':ValueError' in report.issues
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'partial'
    assert report.revisions.as_dict()['revisions']['model_revision']['status'] == 'unknown'
    assert not report.selected_assets_complete
    _assert_other_roles_complete(report)
    if event != 'before_load':
        assert report.returns['vae']['status'] == 'complete'
    _assert_boundary_scopes(report)


def test_runtime_readback_exception_does_not_invalidate_selected_files(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    observer = _observer()

    class BadMetadata:
        def parameters(self):
            raise RuntimeError('runtime readback failure')

    path = root / 'vae'
    token = observer.before_load(role='vae', path=path, operation='from_pretrained',
                                 options={}, source_path=LOADER)
    value = BadMetadata()
    observer.after_load(token=token, role='vae', path=path, source_path=LOADER,
                        value=value, error_type=None)
    observer.returned(role='vae', path=path, source_path=LOADER, value=value)
    _other_roles(loader, root, observer)
    report = observer.report()
    assert report.selected_assets_complete
    assert report.revisions.revision_report().valid
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'complete'
    assert _has_runtime_issue(report, 'vae', 'after_load', 'runtime_readback_error:RuntimeError')
    assert _has_runtime_issue(report, 'vae', 'returned', 'runtime_readback_error:RuntimeError')
    _assert_boundary_scopes(report)


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('event', ('before_load', 'after_load', 'returned'))
def test_observer_control_stops_subsequent_construction_and_placement(
    signal_type, event, tmp_path, monkeypatch, real_torch,
):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    actions = []
    _install_constructors(monkeypatch, real_torch, actions=actions)
    observer = _observer()
    original = getattr(observer, event)
    signal = signal_type('observer control')

    def interrupt(**details):
        if details.get('role') == 'condition_encoder':
            raise signal
        return original(**details)

    monkeypatch.setattr(observer, event, interrupt)
    with pytest.raises(signal_type) as caught:
        loader.load_preprocessing_models(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is signal
    expected = {
        'before_load': [],
        'after_load': [('construct', 'condition_encoder')],
        'returned': [('construct', 'condition_encoder'), ('place', 'condition_encoder')],
    }
    assert actions == expected[event]
    assert not observer.report().selected_assets_complete


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('stage', ('reporter', 'logger'))
def test_observer_error_reporting_does_not_swallow_control(
    signal_type, stage, tmp_path, monkeypatch, real_torch,
):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    actions = []
    _install_constructors(monkeypatch, real_torch, actions=actions)
    observer = _observer()
    signal = signal_type('reporting control')

    def fail(**details):
        raise ValueError('observer failure')

    def interrupt(*args, **kwargs):
        raise signal

    monkeypatch.setattr(observer, 'before_load', fail)
    if stage == 'reporter':
        monkeypatch.setattr(observer, 'observation_error', interrupt)
    else:
        monkeypatch.setattr(loader.logger, 'warning', interrupt)
    with pytest.raises(signal_type) as caught:
        loader.load_preprocessing_models(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is signal
    assert actions == []
    if stage == 'logger':
        assert 'observer_error:before_load:ValueError' in observer.report().issues


def test_ordinary_after_observer_error_preserves_loader_error(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    original = RuntimeError('constructor failure')
    actions = []
    _install_constructors(monkeypatch, real_torch, failure=('vae', original), actions=actions)
    observer = _observer()

    def fail(**details):
        raise ValueError('observer failure')

    monkeypatch.setattr(observer, 'after_load', fail)
    with pytest.raises(RuntimeError) as caught:
        loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is original
    assert actions == [('construct', 'vae')]
    assert 'observer_error:after_load:ValueError' in observer.report().issues
    assert not observer.report().selected_assets_complete


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
def test_control_reporting_failed_constructor_stops_attention_retry(signal_type, tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    original = RuntimeError('constructor failure')
    actions = []
    _install_constructors(monkeypatch, real_torch, failure=('condition_encoder', original), actions=actions)
    observer = _observer()
    signal = signal_type('observer control')

    def interrupt(**details):
        assert details['error_type'] == 'RuntimeError'
        raise signal

    monkeypatch.setattr(observer, 'after_load', interrupt)
    with pytest.raises(signal_type) as caught:
        loader.load_preprocessing_models(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is signal
    assert actions == [('construct', 'condition_encoder')]


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
def test_constructor_control_keeps_failure_boundary(signal_type, tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    signal = signal_type('constructor control')
    actions = []
    _install_constructors(monkeypatch, real_torch, failure=('vae', signal), actions=actions)
    observer = _observer()
    with pytest.raises(signal_type) as caught:
        loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is signal
    assert actions == [('construct', 'vae')]
    call = observer.report().record['calls'][0]
    assert call['after']['outcome'] == 'error'
    assert call['after']['error_type'] == signal_type.__name__
    assert call['returned'] is None


def test_failed_loader_boundary_remains_incomplete_with_other_roles(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    original = RuntimeError('constructor failure')
    _install_constructors(monkeypatch, real_torch, failure=('vae', original))
    observer = _observer()
    with pytest.raises(RuntimeError) as caught:
        loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is original
    _other_roles(loader, root, observer)
    report = observer.report()
    call = next(call for call in report.record['calls'] if call['role'] == 'vae')
    assert call['after']['outcome'] == 'error'
    assert call['returned'] is None
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'partial'
    _assert_other_roles_complete(report)
    assert not report.selected_assets_complete
    assert not report.revisions.revision_report().valid
    _assert_boundary_scopes(report)


@pytest.mark.parametrize(('state', 'expected_error'), (
    ('open', 'loader boundary still open'),
    ('no_return', 'loader return not observed'),
    ('after_none', 'loader returned object missing'),
    ('return_none', 'returned object missing'),
))
def test_missing_or_unclosed_return_remains_incomplete(state, expected_error, tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch)
    observer = _observer()
    _other_roles(loader, root, observer)

    class PresentVAE(real_torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = real_torch.nn.Parameter(real_torch.ones(1))
            self.config = types.SimpleNamespace(_attn_implementation='eager')

        @property
        def dtype(self):
            return self.weight.dtype

    path = root / 'vae'
    token = observer.before_load(role='vae', path=path, operation='from_pretrained',
                                 options={}, source_path=LOADER)
    value = PresentVAE()
    if state != 'open':
        observer.after_load(token=token, role='vae', path=path, source_path=LOADER,
                            value=None if state == 'after_none' else value, error_type=None)
        if state != 'no_return':
            observer.returned(role='vae', path=path, source_path=LOADER,
                              value=None if state == 'return_none' else value)
    report = observer.report()
    roles = report.revisions.as_dict()['roles']
    assert roles['vae']['status'] == 'partial'
    assert expected_error in {failure['error'] for failure in roles['vae']['failures']}
    assert roles['preprocess']['status'] == ('partial' if state == 'open' else 'complete')
    _assert_other_roles_complete(report)
    assert not report.selected_assets_complete
    assert not report.revisions.revision_report().valid
    if state in ('open', 'no_return'):
        assert report.returns['vae'] is None
    elif state == 'after_none':
        assert report.returns['vae'] is not None
        assert _has_runtime_issue(report, 'vae', 'after_load', 'returned_object_missing')
    else:
        assert report.returns['vae']['status'] == 'unknown'
        assert _has_runtime_issue(report, 'vae', 'returned', 'returned_object_missing')
    _assert_boundary_scopes(report)


def test_duplicate_role_loads_remain_ambiguous(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    _install_constructors(monkeypatch, real_torch, vae_without_attention=True)
    observer = _observer()
    assert loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer) is not None
    assert loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer) is not None
    _other_roles(loader, root, observer)
    report = observer.report()
    vae_role = report.revisions.as_dict()['roles']['vae']
    assert vae_role['status'] == 'partial'
    assert 'expected exactly one loader boundary for role' in {
        failure['error'] for failure in vae_role['failures']
    }
    assert report.returns['vae'] is None
    _assert_other_roles_complete(report)
    assert not report.selected_assets_complete
    assert not report.revisions.revision_report().valid
    _assert_boundary_scopes(report)


def test_post_load_error_is_not_a_return(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    loader = _loader()
    original = ValueError('placement failure')
    _install_constructors(monkeypatch, real_torch, placement_failure=('vae', original))
    observer = _observer()
    with pytest.raises(ValueError) as caught:
        loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is original
    call = observer.report().record['calls'][0]
    assert call['after']['outcome'] == 'ok' and call['returned'] is None
    assert call['post_error']['stage'] == 'placement_or_eval'
    assert observer.report().revisions.as_dict()['roles']['vae']['status'] == 'partial'
    _other_roles(loader, root, observer)
    report = observer.report()
    _assert_other_roles_complete(report)
    assert not report.selected_assets_complete
    assert not report.revisions.revision_report().valid
    _assert_boundary_scopes(report)


def test_active_source_change_is_detected_without_editing_vendor(tmp_path, monkeypatch, real_torch):
    root = _layout(tmp_path, real_torch)
    original = LOADER.read_bytes()
    copied = tmp_path / 'model_loader_copy.py'
    copied.write_bytes(original)
    loader = _loader(copied)
    observer = _observer(copied)
    def mutate(role, directory):
        if role == 'vae':
            copied.write_bytes(copied.read_bytes() + bytes([10]) + b'# test mutation' + bytes([10]))
    _install_constructors(monkeypatch, real_torch, mutate=mutate)
    loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    _other_roles(loader, root, observer)
    report = observer.report()
    assert report.revisions.as_dict()['roles']['preprocess']['status'] == 'partial'
    assert not report.selected_assets_complete
    assert LOADER.read_bytes() == original
    assert report.revisions.as_dict()['roles']['vae']['status'] == 'complete'
    _assert_other_roles_complete(report)
    assert not report.revisions.revision_report().valid
    _assert_boundary_scopes(report)


def test_inventory_rejects_unsafe_or_credential_paths():
    for name in (
        '../weights.bin',
        '/absolute.bin',
        r'\rooted.bin',
        'C:/rooted.bin',
        '.env',
        'credentials.json',
        'private.pem',
    ):
        with pytest.raises(ValueError):
            DirectoryInventory((name,))
    DirectoryInventory(('nested/weights.bin',))


def test_vendor_import_does_not_import_arrietty(real_torch):
    code = 'import runpy,sys; runpy.run_path(sys.argv[1]); assert "arrietty" not in sys.modules'
    subprocess.run([sys.executable, '-c', code, str(LOADER)], check=True)


class _Matmul:
    def __init__(self, owner):
        self.owner = owner

    @property
    def allow_tf32(self):
        return self.owner.allow_tf32

    @allow_tf32.setter
    def allow_tf32(self, value):
        self.owner.allow_tf32 = value
        self.owner.precision = 'high' if value else 'highest'


class _FakeTorch:
    def __init__(self):
        self.deterministic = False
        self.warn_only = True
        self.precision = 'medium'
        self.allow_tf32 = True
        self.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=_Matmul(self)),
            cudnn=types.SimpleNamespace(allow_tf32=True, deterministic=False, benchmark=True, enabled=False),
        )

    def are_deterministic_algorithms_enabled(self):
        return self.deterministic

    def is_deterministic_algorithms_warn_only_enabled(self):
        return self.warn_only

    def use_deterministic_algorithms(self, value, *, warn_only=False):
        self.deterministic = value
        self.warn_only = warn_only

    def get_float32_matmul_precision(self):
        return self.precision

    def set_float32_matmul_precision(self, value):
        self.precision = value
        self.allow_tf32 = value != 'highest'


def _flags(torch):
    return {
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'matmul_precision': torch.get_float32_matmul_precision(),
        'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_enabled': torch.backends.cudnn.enabled,
    }


class _SignalTorch(_FakeTorch):
    def __init__(self):
        super().__init__()
        self.reads_until_signal = None
        self.read_signal = None
        self.restore_signal = None
        self.persistent_restore_signal = False

    def get_float32_matmul_precision(self):
        if self.reads_until_signal is not None:
            if self.reads_until_signal == 0:
                self.reads_until_signal = None
                raise self.read_signal
            self.reads_until_signal -= 1
        return super().get_float32_matmul_precision()

    def use_deterministic_algorithms(self, value, *, warn_only=False):
        if value is False and self.restore_signal is not None:
            signal = self.restore_signal
            if not self.persistent_restore_signal:
                self.restore_signal = None
            raise signal
        super().use_deterministic_algorithms(value, warn_only=warn_only)


def _arm_math_signal(torch, where, signal, *, persistent=False):
    if where == 'end_read':
        torch.read_signal = signal
        torch.reads_until_signal = 0
    elif where == 'restore_read':
        torch.read_signal = signal
        torch.reads_until_signal = 1
    elif where == 'restore_setter':
        torch.restore_signal = signal
        torch.persistent_restore_signal = persistent
    else:
        raise AssertionError(where)


def _math_issue_for(where, signal_type):
    label = {
        'end_read': 'math end readback error:',
        'restore_read': 'math restore readback error:',
        'restore_setter': 'determinism restore: ',
    }[where]
    return label + signal_type.__name__


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('where', ('end_read', 'restore_read', 'restore_setter'))
def test_math_cleanup_control_propagates_after_best_effort_restore(signal_type, where):
    torch = _SignalTorch()
    prior = _flags(torch)
    signal = signal_type('cleanup control')
    with pytest.raises(signal_type) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            _arm_math_signal(torch, where, signal)
    assert caught.value is signal
    assert _flags(torch) == prior and receipt.restored == prior
    assert receipt.status == 'unknown' and receipt.execution_policy is None
    assert _math_issue_for(where, signal_type) in receipt.issues
    with pytest.raises(RuntimeError, match='not active'):
        receipt.assert_unchanged()


@pytest.mark.parametrize('primary_type', (ValueError, KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('where', ('end_read', 'restore_read', 'restore_setter'))
def test_math_cleanup_control_preserves_body_error_with_note(primary_type, signal_type, where):
    torch = _SignalTorch()
    prior = _flags(torch)
    primary = primary_type('producer failure')
    signal = signal_type('cleanup control')
    with pytest.raises(primary_type) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            _arm_math_signal(torch, where, signal)
            raise primary
    assert caught.value is primary
    assert _flags(torch) == prior and receipt.restored == prior
    assert receipt.status == 'unknown' and receipt.execution_policy is None
    issue = _math_issue_for(where, signal_type)
    assert issue in receipt.issues
    assert any(issue in note for note in getattr(primary, '__notes__', ()))


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('primary_type', (None, ValueError, GeneratorExit))
def test_persistent_restore_control_attempts_other_flags_and_never_masks_primary(signal_type, primary_type):
    torch = _SignalTorch()
    prior = _flags(torch)
    signal = signal_type('persistent restore control')
    primary = primary_type('producer failure') if primary_type else None
    expected = primary if primary is not None else signal
    with pytest.raises(type(expected)) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            _arm_math_signal(torch, 'restore_setter', signal, persistent=True)
            if primary is not None:
                raise primary
    assert caught.value is expected
    current = _flags(torch)
    assert current['deterministic_algorithms'] is True
    for key in prior.keys() - {'deterministic_algorithms', 'deterministic_warn_only'}:
        assert current[key] == prior[key]
    assert receipt.restored == current and receipt.restored != prior
    assert 'prior math flags were not restored' in receipt.issues
    assert receipt.status == 'unknown' and receipt.execution_policy is None
    notes = getattr(expected, '__notes__', ())
    assert any(_math_issue_for('restore_setter', signal_type) in note for note in notes)
    assert any('restoration failed' in note for note in notes)


def test_ordinary_math_end_read_failure_is_unknown_but_restored():
    torch = _SignalTorch()
    prior = _flags(torch)
    with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
        _arm_math_signal(torch, 'end_read', RuntimeError('read failure'))
    assert _flags(torch) == prior and receipt.restored == prior
    assert receipt.end['matmul_precision'] is None
    assert 'matmul_precision: RuntimeError' in receipt.issues
    assert receipt.status == 'unknown' and receipt.execution_policy is None


@pytest.mark.parametrize('primary_type', (None, ValueError, KeyboardInterrupt))
def test_ordinary_restore_failure_preserves_body_error_or_raises_restore_error(primary_type):
    torch = _SignalTorch()
    prior = _flags(torch)
    primary = primary_type('producer failure') if primary_type else None
    expected_type = primary_type if primary_type else MathPolicyRestoreError
    with pytest.raises(expected_type) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            _arm_math_signal(torch, 'restore_setter', RuntimeError('setter failure'))
            if primary is not None:
                raise primary
    if primary is None:
        assert caught.value.receipt is receipt
    else:
        assert caught.value is primary
        assert any('determinism restore: RuntimeError' in note for note in getattr(primary, '__notes__', ()))
        assert any('restoration failed' in note for note in getattr(primary, '__notes__', ()))
    current = _flags(torch)
    assert receipt.restored == current and current != prior
    assert 'determinism restore: RuntimeError' in receipt.issues
    assert receipt.status == 'unknown' and receipt.execution_policy is None


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('body_fails', (False, True))
def test_unexpected_restore_routine_control_still_attempts_flags(signal_type, body_fails, monkeypatch):
    torch = _FakeTorch()
    prior = _flags(torch)
    signal = signal_type('restore routine control')
    primary = ValueError('producer failure') if body_fails else None
    expected = primary if primary is not None else signal

    def interrupt(*args):
        raise signal

    monkeypatch.setattr(assets, '_restore_math', interrupt)
    with pytest.raises(type(expected)) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            if primary is not None:
                raise primary
    assert caught.value is expected
    assert _flags(torch) == prior and receipt.restored == prior
    issue = 'math restore error:' + signal_type.__name__
    assert issue in receipt.issues
    assert any(issue in note for note in getattr(expected, '__notes__', ()))
    assert receipt.status == 'unknown' and receipt.execution_policy is None


def test_first_cleanup_control_wins_over_later_control():
    torch = _SignalTorch()
    prior = _flags(torch)
    first = KeyboardInterrupt('end read')
    second = SystemExit('restore')
    with pytest.raises(KeyboardInterrupt) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            _arm_math_signal(torch, 'end_read', first)
            _arm_math_signal(torch, 'restore_setter', second)
    assert caught.value is first
    assert _flags(torch) == prior and receipt.restored == prior
    assert any('determinism restore: SystemExit' in note for note in getattr(first, '__notes__', ()))
    assert receipt.status == 'unknown'


@pytest.mark.parametrize('signal_type', (KeyboardInterrupt, SystemExit, GeneratorExit))
@pytest.mark.parametrize('setup_is_control', (False, True))
def test_setup_cleanup_control_is_not_swallowed(signal_type, setup_is_control):
    signal = signal_type('restore control')
    setup_error = KeyboardInterrupt('setup control') if setup_is_control else ValueError('setup failure')

    class SetupFailure(_SignalTorch):
        def use_deterministic_algorithms(self, value, *, warn_only=False):
            if value:
                super().use_deterministic_algorithms(value, warn_only=warn_only)
                self.restore_signal = signal
                raise setup_error
            super().use_deterministic_algorithms(value, warn_only=warn_only)

    torch = SetupFailure()
    prior = _flags(torch)
    expected = setup_error if setup_is_control else signal
    entered = []
    with pytest.raises(type(expected)) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch):
            entered.append(True)
    assert caught.value is expected
    assert not entered and _flags(torch) == prior
    assert any('determinism restore: ' + signal_type.__name__ in note
               for note in getattr(expected, '__notes__', ()))


def test_fake_math_policy_readback_restore_and_exception():
    torch = _FakeTorch()
    prior = _flags(torch)
    with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
        assert receipt.status == 'open' and receipt.execution_policy is None
        assert receipt.readback['deterministic_algorithms'] is True
        assert receipt.readback['deterministic_warn_only'] is False
        assert receipt.readback['matmul_precision'] == 'highest'
        assert receipt.readback['allow_tf32'] is False
        receipt.assert_unchanged()
    assert _flags(torch) == prior and receipt.restored == prior
    assert receipt.status == 'complete' and receipt.execution_policy == receipt.readback
    original = ValueError('producer failure')
    with pytest.raises(ValueError) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch) as failed:
            raise original
    assert caught.value is original and _flags(torch) == prior
    assert failed.status == 'unknown' and failed.execution_policy is None


def test_fake_math_change_and_unsupported_api_fail_closed():
    torch = _FakeTorch()
    prior = _flags(torch)
    with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
        torch.backends.cudnn.benchmark = True
        with pytest.raises(MathPolicyChanged):
            receipt.assert_unchanged()
    assert _flags(torch) == prior and receipt.execution_policy is None
    class MissingWarn(_FakeTorch):
        is_deterministic_algorithms_warn_only_enabled = None
    missing = MissingWarn()
    before = (missing.deterministic, missing.warn_only, missing.precision, missing.allow_tf32)
    with pytest.raises(MathPolicyUnavailable) as caught:
        with deterministic_math_policy(configure=True, torch_module=missing):
            pass
    assert caught.value.receipt.readback['deterministic_warn_only'] is None
    assert caught.value.receipt.execution_policy is None
    assert (missing.deterministic, missing.warn_only, missing.precision, missing.allow_tf32) == before


def test_fake_partial_setup_is_restored():
    class FailOnce(_FakeTorch):
        def __init__(self):
            super().__init__()
            self.fail_once = True
        def use_deterministic_algorithms(self, value, *, warn_only=False):
            super().use_deterministic_algorithms(value, warn_only=warn_only)
            if value and self.fail_once:
                self.fail_once = False
                raise RuntimeError('unsupported setter')
    torch = FailOnce()
    prior = _flags(torch)
    with pytest.raises(MathPolicyUnavailable) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch):
            pass
    assert _flags(torch) == prior
    assert caught.value.receipt.status == 'unknown'


def test_real_cpu_math_restore_and_no_cuda_initialization(real_torch):
    torch = real_torch
    cuda_before = torch.cuda.is_initialized()
    try:
        with deterministic_math_policy(torch_module=torch):
            pass
    except MathPolicyUnavailable as exc:
        assert exc.receipt.execution_policy is None
        assert torch.cuda.is_initialized() == cuda_before
        return
    prior = _flags(torch)
    try:
        with deterministic_math_policy(configure=True, torch_module=torch) as receipt:
            assert receipt.readback['deterministic_algorithms'] is True
            assert receipt.readback['deterministic_warn_only'] is False
            receipt.assert_unchanged()
    except MathPolicyUnavailable as exc:
        assert exc.receipt.execution_policy is None
        assert _flags(torch) == prior
        assert torch.cuda.is_initialized() == cuda_before
        return
    assert receipt.execution_policy is not None and _flags(torch) == prior
    original = RuntimeError('producer exception')
    with pytest.raises(RuntimeError) as caught:
        with deterministic_math_policy(configure=True, torch_module=torch):
            raise original
    assert caught.value is original and _flags(torch) == prior
    assert torch.cuda.is_initialized() == cuda_before
