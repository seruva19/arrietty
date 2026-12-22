import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
VENDOR = ROOT / 'vendor' / 'ACE-Step-1.5'
LOADER = VENDOR / 'acestep' / 'training_v2' / 'model_loader.py'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arrietty.training import acestep_cache_selected_assets as selected
from arrietty.training.acestep_cache_pipeline import FileSnapshot


needs_fd = pytest.mark.skipif(not selected._FD_SAFE, reason='safe directory-fd traversal unavailable')
VARIANTS = (
    ('turbo', 'acestep-v15-turbo'),
    ('base', 'acestep-v15-base'),
    ('sft', 'acestep-v15-sft'),
    ('xl_turbo', 'acestep-v15-xl-turbo'),
    ('xl_base', 'acestep-v15-xl-base'),
    ('xl_sft', 'acestep-v15-xl-sft'),
)


@pytest.fixture
def fake_loader(monkeypatch):
    torch = types.ModuleType('torch')
    torch.bfloat16 = 'torch.bfloat16'
    torch.float16 = 'torch.float16'
    torch.float32 = 'torch.float32'
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    loads = []

    class Tensor:
        def __init__(self):
            self.shape = (1, 64, 2)
            self.device = 'cpu'
            self.dtype = 'torch.float32'

        def transpose(self, first, second):
            shape = list(self.shape)
            shape[first], shape[second] = shape[second], shape[first]
            self.shape = tuple(shape)
            return self

        def to(self, *, device, dtype):
            self.device, self.dtype = device, dtype
            return self

    def load(path, *, weights_only):
        assert weights_only is True
        loads.append(path)
        return Tensor()

    torch.Tensor = Tensor
    torch.device = lambda d: types.SimpleNamespace(type=str(d).split(':', 1)[0])
    torch.isfinite = lambda _t: types.SimpleNamespace(all=lambda: True)
    torch.load = load
    monkeypatch.setitem(sys.modules, 'torch', torch)
    spec = importlib.util.spec_from_file_location('selected_assets_test_loader', LOADER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return types.SimpleNamespace(module=module, torch=torch, loads=loads)


def _tree(path):
    path.mkdir(parents=True, exist_ok=True)
    files = (
        ('config.json', b'{}'),
        ('model.safetensors.index.json', json.dumps({
            'weight_map': {'w': 'model-00001-of-00002.safetensors'},
        }).encode()),
        ('model-00001-of-00002.safetensors', b'shard-one'),
        ('model-00002-of-00002.safetensors', b'shard-two'),
        ('tokenizer.json', b'{}'),
        ('code/modeling.py', b'# local model code'),
        ('code/pkg/helper.py', b'# nested local code'),
    )
    for name, data in files:
        destination = path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)


def _layout(tmp_path, loader, variant='base', literal=False):
    root = tmp_path / 'checkpoints'
    model_name = variant if literal else loader._VARIANT_DIR.get(variant, variant)
    _tree(root / model_name)
    _tree(loader._vae_dir(root))
    _tree(loader._text_dir(root))
    (root / 'silence_latent.pt').write_bytes(b'silence fixture')
    return root


def _constructors(monkeypatch, text_path, *, on_call=None, fail_sdpa=False):
    calls = []

    class Parameter:
        def __init__(self):
            self.device = 'cpu'
            self.dtype = 'torch.float32'
            self.requires_grad = True

    class Tiny:
        def __init__(self):
            self.weight = Parameter()
            self.config = types.SimpleNamespace(_attn_implementation='eager')
            self.evaluated = False

        @property
        def device(self):
            return self.weight.device

        @property
        def dtype(self):
            return self.weight.dtype

        def parameters(self):
            return iter((self.weight,))

        def named_parameters(self):
            return iter((("weight", self.weight),))

        def buffers(self):
            return iter(())

        def named_buffers(self):
            return iter(())

        def modules(self):
            return iter((self,))

        def named_modules(self):
            return iter((("", self),))

        def to(self, *, device, dtype):
            self.weight.device, self.weight.dtype = device, dtype
            return self

        def eval(self):
            self.evaluated = True
            return self

    class Tokenizer:
        pass

    def construct(role, path, kwargs):
        calls.append((role, path, dict(kwargs)))
        if on_call is not None:
            on_call(role, Path(path), kwargs)
        if role == 'condition_encoder' and fail_sdpa and kwargs.get('attn_implementation') == 'sdpa':
            raise ValueError('synthetic sdpa failure')
        return Tokenizer() if role == 'tokenizer' else Tiny()

    class AutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            role = 'text_encoder' if Path(path).absolute() == Path(text_path).absolute() else 'condition_encoder'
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


def _observer(plan):
    return selected.SelectedAssetsObserver(
        source_files=(LOADER, Path(selected.__file__)), selected=plan,
    )


@needs_fd
@pytest.mark.parametrize(('variant', 'mapped'), VARIANTS)
@pytest.mark.parametrize('literal', (False, True))
def test_all_variants_match_actual_loader_and_full_tree(
    tmp_path, monkeypatch, fake_loader, variant, mapped, literal,
):
    loader = fake_loader.module
    root = _layout(tmp_path, loader, variant, literal=literal)
    expected = root / (variant if literal else mapped)
    if not literal:
        # A dangerous literal alternative must not be walked when the mapped
        # directory is selected first.
        other = root / variant
        other.mkdir()
        (other / '.env').write_bytes(b'unselected secret')
    unselected = root / 'unselected-tree'
    unselected.mkdir()
    (unselected / 'credentials.json').write_bytes(b'unselected secret')
    plan = selected.select_assets(root, variant, loader)
    assert not plan.unknown
    assert plan.paths['condition_encoder'] == expected
    assert plan.paths['vae'] == loader._vae_dir(root)
    assert plan.paths['text_encoder'] == plan.paths['tokenizer'] == loader._text_dir(root)
    assert plan.inventories['text_encoder'] is plan.inventories['tokenizer']
    files = plan.inventories['condition_encoder'].files
    assert files == tuple(sorted(files))
    assert {'config.json', 'model.safetensors.index.json',
            'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
            'code/modeling.py', 'code/pkg/helper.py'} <= set(files)

    calls = _constructors(monkeypatch, loader._text_dir(root))
    observer = _observer(plan)
    vae = loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    tokenizer, text = loader.load_text_encoder(root, 'cpu', 'fp32', asset_observer=observer)
    silence = loader.load_silence_latent(root, 'cpu', 'fp32', variant=variant, asset_observer=observer)
    model = loader.load_decoder_for_training(root, variant, 'cpu', 'fp32', asset_observer=observer)
    assert vae.evaluated and text.evaluated and model.evaluated and tokenizer is not None
    assert model.weight.requires_grad is False and model.dtype == 'torch.float32'
    assert silence.shape == (1, 2, 64)
    assert [call[0] for call in calls] == ['vae', 'tokenizer', 'text_encoder', 'condition_encoder']
    assert calls[-1][1] == str(expected)
    assert calls[-1][2] == {
        'trust_remote_code': True, 'attn_implementation': 'sdpa', 'dtype': 'torch.float32',
        'output_loading_info': True,
    }
    report = observer.report()
    document = report.revisions.as_dict()
    for role in ('vae', 'text_encoder', 'tokenizer', 'condition_encoder', 'silence_latent'):
        assert document['roles'][role]['status'] == 'complete'
    for call in report.record['calls']:
        assert call['before']['selection']['path'] == str(plan.paths[call['role']])
    assert document['revisions']['model_revision']['status'] == 'declared'
    assert document['revisions']['source_revision'] == {'status': 'unknown', 'value': None}
    assert report.record['source_identity'] is None
    assert not report.selected_assets_complete
    assert report.loaded_model_provenance.status == 'unknown'


@needs_fd
def test_inventory_never_opens_model_files_or_deserializes(tmp_path, monkeypatch, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)

    def forbidden(*args, **kwargs):
        pytest.fail('inventory attempted to read or deserialize file content')

    real_open = os.open
    def directories_only(path, flags, *args, **kwargs):
        assert flags & os.O_DIRECTORY
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(FileSnapshot, 'capture', staticmethod(forbidden))
    monkeypatch.setattr(fake_loader.torch, 'load', forbidden)
    monkeypatch.setattr(os, 'open', directories_only)
    plan = selected.select_assets(root, 'base', loader)
    assert not plan.unknown and len(plan.inventories) == 4


@needs_fd
def test_file_limit_is_inclusive_and_never_returns_a_partial_inventory(tmp_path, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    vae = loader._vae_dir(root)
    existing = sum(1 for path in vae.rglob('*') if path.is_file())
    for index in range(4096 - existing):
        (vae / f'extra-{index:04d}.bin').touch()
    bounded = selected.select_assets(root, 'base', loader)
    assert len(bounded.inventories['vae'].files) == 4096
    (vae / 'extra-over.bin').touch()
    too_large = selected.select_assets(root, 'base', loader)
    assert too_large.unknown['vae'] == 'file_limit'
    assert 'vae' not in too_large.inventories
    assert 'condition_encoder' in too_large.inventories


@needs_fd
@pytest.mark.parametrize(('case', 'reason'), (
    ('credential', 'unsafe_name'), ('symlink', 'symlink'), ('root_symlink', 'symlink'),
    ('fifo', 'non_regular'), ('missing', 'missing'), ('empty', 'empty_tree'),
))
def test_unknown_tree_does_not_stop_actual_combined_loader(
    tmp_path, monkeypatch, fake_loader, case, reason,
):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    vae = loader._vae_dir(root)
    if case == 'credential':
        (vae / 'nested').mkdir()
        (vae / 'nested' / '.env').write_bytes(b'PRIVATE-CREDENTIAL-CONTENT')
    elif case == 'symlink':
        (vae / 'shortcut').symlink_to('config.json')
    elif case == 'root_symlink':
        moved = tmp_path / 'real-vae'
        vae.rename(moved)
        vae.symlink_to(moved, target_is_directory=True)
    elif case == 'fifo':
        if not hasattr(os, 'mkfifo'):
            pytest.skip('FIFO unavailable')
        os.mkfifo(vae / 'pipe')
    elif case in ('missing', 'empty'):
        shutil.rmtree(vae)
        if case == 'empty':
            vae.mkdir()
    plan = selected.select_assets(root, 'base', loader)
    assert plan.unknown['vae'] == reason and 'vae' not in plan.inventories
    assert 'condition_encoder' in plan.inventories and 'text_encoder' in plan.inventories
    _constructors(monkeypatch, loader._text_dir(root))
    observer = _observer(plan)
    models = loader.load_preprocessing_models(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    assert models['model'] is not None and models['text_encoder'] is not None
    assert (models['vae'] is None) == (case == 'missing')
    report = observer.report()
    role = report.revisions.as_dict()['roles']['vae']
    assert role['status'] == 'missing' and role['files'] == []
    assert report.record['selected_assets_unknown']['vae'] == reason
    assert 'PRIVATE-CREDENTIAL-CONTENT' not in json.dumps(report.record)
    assert not report.selected_assets_complete


@needs_fd
def test_checkpoint_ancestor_symlink_and_escape_are_unknown(tmp_path, monkeypatch, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    link = tmp_path / 'checkpoint-link'
    link.symlink_to(root, target_is_directory=True)
    linked = selected.select_assets(link, 'base', loader)
    assert all(reason == 'symlink' for reason in linked.unknown.values())
    assert not linked.inventories

    outside = tmp_path / 'outside-model'
    _tree(outside)
    plan = selected.select_assets(root, '../outside-model', loader)
    assert plan.unknown['condition_encoder'] == 'unsafe_path'
    assert 'condition_encoder' not in plan.inventories
    _constructors(monkeypatch, loader._text_dir(root))
    observer = _observer(plan)
    model = loader.load_decoder_for_training(root, '../outside-model', 'cpu', 'fp32', asset_observer=observer)
    assert model.evaluated
    assert observer.report().revisions.as_dict()['roles']['condition_encoder']['files'] == []
    root_plan = selected.select_assets(root, '.', loader)
    assert root_plan.unknown['condition_encoder'] == 'outside_or_root'


@needs_fd
def test_silence_fallback_order_and_custom_variant_quirk(tmp_path, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    base = root / loader._VARIANT_DIR['base'] / 'silence_latent.pt'
    turbo = root / loader._VARIANT_DIR['turbo'] / 'silence_latent.pt'
    sft = root / loader._VARIANT_DIR['sft'] / 'silence_latent.pt'
    for path in (base, turbo, sft):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fallback')
    custom = root / 'my-tune'
    _tree(custom)
    (custom / 'silence_latent.pt').write_bytes(b'ignored by the original custom search')
    derived = root / 'acestep-v15-my-tune' / 'silence_latent.pt'
    derived.parent.mkdir()
    derived.write_bytes(b'custom fallback')

    def check(variant, expected):
        plan = selected.select_assets(root, variant, loader)
        assert plan.paths['silence_latent'] == expected
        observer = _observer(plan)
        value = loader.load_silence_latent(root, 'cpu', 'fp32', variant=variant, asset_observer=observer)
        assert value.shape == (1, 2, 64) and fake_loader.loads[-1] == str(expected)
        call = observer.report().record['calls'][-1]
        assert call['before']['selection']['path'] == str(expected)

    root_silence = root / 'silence_latent.pt'
    check('base', root_silence)
    root_silence.unlink()
    check('base', base)
    base.unlink()
    check('base', turbo)
    turbo.unlink()
    check('base', sft)
    check('my-tune', derived)
    derived.unlink()
    check('my-tune', sft)


@needs_fd
def test_symlinked_silence_is_unknown_but_loader_still_runs(tmp_path, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    silence = root / 'silence_latent.pt'
    silence.unlink()
    outside = tmp_path / 'external-silence.pt'
    outside.write_bytes(b'external')
    silence.symlink_to(outside)
    plan = selected.select_assets(root, 'base', loader)
    assert plan.unknown['silence_latent'] == 'symlink'
    observer = _observer(plan)
    assert loader.load_silence_latent(root, variant='base', asset_observer=observer).shape == (1, 2, 64)
    report = observer.report()
    assert report.revisions.as_dict()['roles']['silence_latent']['files'] == []
    assert fake_loader.loads[-1] == str(silence)


@needs_fd
def test_changed_tree_and_changed_loader_selection_are_not_complete(tmp_path, monkeypatch, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    plan = selected.select_assets(root, 'base', loader)
    def add_file(role, path, kwargs):
        if role == 'vae':
            (path / 'new-local-code.py').write_bytes(b'# appeared during load')
    _constructors(monkeypatch, loader._text_dir(root), on_call=add_file)
    observer = _observer(plan)
    assert loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer).evaluated
    report = observer.report()
    assert report.record['selected_assets_unknown']['vae'] == 'tree_changed'
    assert report.revisions.as_dict()['roles']['vae']['files'] == []
    assert 'vae' not in report.record['inventories']

    literal = root / 'base'
    _tree(literal)
    plan = selected.select_assets(root, 'base', loader)
    (root / loader._VARIANT_DIR['base']).rename(tmp_path / 'moved-model')
    calls = _constructors(monkeypatch, loader._text_dir(root))
    observer = _observer(plan)
    assert loader.load_decoder_for_training(root, 'base', 'cpu', 'fp32', asset_observer=observer).evaluated
    assert calls[-1][1] == str(literal)
    report = observer.report()
    assert report.record['selected_assets_unknown']['condition_encoder'] == 'loader_path_changed'
    assert report.revisions.as_dict()['roles']['condition_encoder']['files'] == []


@needs_fd
def test_attention_retry_precision_and_observer_calls_are_retained(tmp_path, monkeypatch, fake_loader):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    plan = selected.select_assets(root, 'base', loader)
    calls = _constructors(monkeypatch, loader._text_dir(root), fail_sdpa=True)
    observer = _observer(plan)
    model = loader.load_decoder_for_training(root, 'base', 'cpu', 'fp16', asset_observer=observer)
    assert [call[2]['attn_implementation'] for call in calls] == ['sdpa', 'eager']
    assert all(call[2]['dtype'] == 'torch.float16' for call in calls)
    assert model.evaluated and model.weight.requires_grad is False and model.dtype == 'torch.float16'
    boundaries = observer.report().record['calls']
    assert [call['after']['outcome'] for call in boundaries] == ['error', 'ok']
    assert observer.report().revisions.as_dict()['roles']['condition_encoder']['status'] == 'partial'


def test_helper_import_and_unknown_resolution_do_not_import_host_torch(tmp_path):
    code = '''
import importlib.abc
import sys
from pathlib import Path
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.', 1)[0] in ('torch', 'torchaudio'):
            raise AssertionError('host attempted Torch import')
        return None
sys.meta_path.insert(0, BlockTorch())
sys.path.insert(0, sys.argv[1])
from arrietty.training.acestep_cache_selected_assets import select_assets
plan = select_assets(Path(sys.argv[2]), 'base', None)
assert not plan.inventories
assert set(plan.unknown.values()) == {'resolver_unavailable'}
assert not any(name.split('.', 1)[0] in ('torch', 'torchaudio') for name in sys.modules)
'''
    subprocess.run([sys.executable, '-c', code, str(SRC), str(tmp_path / 'checkpoints')],
                   check=True, timeout=30)


def _session_scenario(tmp_path, monkeypatch):
    path = Path(__file__).with_name('test_acestep_cache_session.py')
    spec = importlib.util.spec_from_file_location('_selected_assets_session_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.scenario.__wrapped__(tmp_path, monkeypatch)


@needs_fd
@pytest.mark.parametrize('case', ('complete', 'credential', 'symlink'))
def test_actual_wrapper_session_uses_inventories_and_keeps_source_unknown(
    tmp_path, monkeypatch, case,
):
    scenario = _session_scenario(tmp_path, monkeypatch)
    from arrietty.training import acestep_train as wrapper, acestep_cache_session as session_module
    from arrietty.training.acestep_cache_protocol import create_host_request, open_current_handoff

    vae = scenario.checkpoints / 'vae'
    if case == 'credential':
        (vae / '.env').write_bytes(b'PRIVATE-WRAPPER-CREDENTIAL')
    elif case == 'symlink':
        (vae / 'shortcut').symlink_to('config.json')
    run = tmp_path / 'wrapper-run'
    run.mkdir()
    dataset = run / 'dataset.json'
    dataset.write_bytes(scenario.dataset.read_bytes())
    request = create_host_request(
        run_root=run, cache_root=scenario.root, dataset_json=dataset, audio_dir=None,
        checkpoint_dir=scenario.checkpoints, variant='base', max_duration=0.002,
        device='cpu', precision='fp32',
    )
    captured = []
    original_run = session_module.AceStepCacheSession.run
    def capture(controller, **kwargs):
        inventories = dict(controller.assets._inventories)
        result = original_run(controller, **kwargs)
        captured.append((inventories, result))
        return result
    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', capture)
    state, restore = wrapper._install_session_preprocessor(VENDOR, request)
    p = request.preprocess
    try:
        produced = scenario.producer.preprocess_audio_files(
            audio_dir=p.audio_dir, output_dir=p.output_dir, checkpoint_dir=p.checkpoint_dir,
            variant=p.variant, max_duration=p.max_duration, dataset_json=p.dataset_json,
            device=p.device, precision=p.precision,
        )
    finally:
        restore()
    assert state == {'started': True, 'success': True}
    assert produced['processed'] == produced['total'] == 2 and produced['failed'] == 0
    assert len(captured) == 1
    inventories, result = captured[0]
    assert {'condition_encoder', 'text_encoder', 'tokenizer'} <= set(inventories)
    assert inventories['text_encoder'] is inventories['tokenizer']
    assert ('vae' in inventories) == (case == 'complete')
    observation = result.asset_observation
    document = observation.revisions.as_dict()
    assert document['roles']['condition_encoder']['status'] == 'complete'
    assert document['roles']['text_encoder']['status'] == 'complete'
    assert document['roles']['tokenizer']['status'] == 'complete'
    assert document['roles']['silence_latent']['status'] == 'complete'
    assert document['roles']['vae']['status'] == ('complete' if case == 'complete' else 'missing')
    assert document['revisions']['source_revision'] == {'status': 'unknown', 'value': None}
    assert observation.record['source_identity'] is None and not observation.selected_assets_complete
    assert 'PRIVATE-WRAPPER-CREDENTIAL' not in json.dumps(observation.record)
    assert Path(selected.__file__).resolve() in {path.resolve() for path in wrapper._known_sources(VENDOR)}
    assert LOADER.resolve() in {path.resolve() for path in wrapper._known_sources(VENDOR)}
    assert result.status == 'run-only' and result.store_result.decision == 'bypass'
    reader = open_current_handoff(request)
    assert reader.status == 'run-only' and reader.output_dir == result.output_dir
    assert len(reader) == 2 and result.read_sample(0)['metadata']['caption'] == 'first'
    assert not list(scenario.root.glob('gen-*/manifest.json'))


@needs_fd
@pytest.mark.parametrize(('case', 'expected'), (
    ('clean', 'reported-complete'),
    ('missing', 'reported-incomplete'),
    ('unexpected', 'reported-incomplete'),
    ('mismatched', 'reported-incomplete'),
    ('error', 'reported-incomplete'),
    ('missing-field', 'unknown'),
    ('invalid-value', 'unknown'),
    ('extra-field', 'unknown'),
    ('plain-model', 'unknown'),
    ('unsupported', 'unknown'),
    ('long-tuple', 'unknown'),
))
def test_managed_loader_records_actual_loading_info_without_attesting_state(
    tmp_path, monkeypatch, fake_loader, case, expected,
):
    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    plan = selected.select_assets(root, 'base', loader)
    _constructors(monkeypatch, loader._text_dir(root))
    transformers = sys.modules['transformers']
    autoencoder = sys.modules['diffusers.models'].AutoencoderOobleck
    original_model = transformers.AutoModel.from_pretrained
    original_vae = autoencoder.from_pretrained
    vae_attempts = []

    def clean_info():
        return {'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}

    def model(path, **kwargs):
        value = original_model(path, **kwargs)
        return (value, clean_info()) if kwargs.get('output_loading_info') is True else value

    def vae(path, **kwargs):
        vae_attempts.append(dict(kwargs))
        if case == 'unsupported' and kwargs.get('output_loading_info') is True:
            raise TypeError("from_pretrained() got an unexpected keyword argument 'output_loading_info'")
        value = original_vae(path, **kwargs)
        if kwargs.get('output_loading_info') is not True:
            return value
        if case == 'plain-model':
            return value
        info = clean_info()
        if case == 'missing':
            info['missing_keys'] = ['weight']
        elif case == 'unexpected':
            info['unexpected_keys'] = ['other.weight']
        elif case == 'mismatched':
            info['mismatched_keys'] = [('weight', [1], [2])]
        elif case == 'error':
            info['error_msgs'] = ['checkpoint loading error']
        elif case == 'missing-field':
            del info['error_msgs']
        elif case == 'invalid-value':
            info['missing_keys'] = None
        elif case == 'extra-field':
            info['unrecognized'] = []
        elif case == 'long-tuple':
            return value, info, 'extra'
        return value, info

    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', model)
    monkeypatch.setattr(autoencoder, 'from_pretrained', vae)
    observer = _observer(plan)
    loaded_vae = loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    tokenizer, text = loader.load_text_encoder(root, 'cpu', 'fp32', asset_observer=observer)
    silence = loader.load_silence_latent(root, 'cpu', 'fp32', variant='base', asset_observer=observer)
    condition = loader.load_decoder_for_training(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    assert loaded_vae.evaluated and text.evaluated and condition.evaluated
    assert tokenizer is not None and silence.shape == (1, 2, 64)
    report = observer.report()
    loading = report.record['neural_loading_info']
    assert loading['scope'] == 'loader-reported-completeness-only'
    assert loading['roles']['vae']['status'] == expected
    assert loading['roles']['text_encoder']['status'] == 'reported-complete'
    assert loading['roles']['condition_encoder']['status'] == 'reported-complete'
    assert loading['status'] == expected
    if case in ('missing', 'unexpected', 'mismatched', 'error'):
        field = {'missing': 'missing_keys', 'unexpected': 'unexpected_keys',
                 'mismatched': 'mismatched_keys', 'error': 'error_msgs'}[case]
        assert loading['roles']['vae']['counts'][field] == 1
    if case == 'unsupported':
        assert vae_attempts[:2] == [{'output_loading_info': True}, {}]
    assert report.loaded_model_provenance.status == 'unknown'
    assert report.revisions.as_dict()['revisions']['source_revision']['status'] == 'unknown'
    assert not report.selected_assets_complete
    # The ordinary non-observed loader still receives no extra keyword.
    assert loader.load_vae(root, 'cpu', 'fp32').evaluated
    assert vae_attempts[-1] == {}


@needs_fd
@pytest.mark.parametrize('kind', ('future', 'asyncio'))
def test_loading_info_cancellation_stops_attention_retry(tmp_path, monkeypatch, fake_loader, kind):
    from asyncio import CancelledError as AsyncCancelledError
    from concurrent.futures import CancelledError as FutureCancelledError

    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    plan = selected.select_assets(root, 'base', loader)
    calls = _constructors(monkeypatch, loader._text_dir(root))
    observer = _observer(plan)
    signal_type = FutureCancelledError if kind == 'future' else AsyncCancelledError
    signal = signal_type('cancel loading-info observation')

    def cancel(**details):
        raise signal

    monkeypatch.setattr(observer, 'loading_info', cancel)
    with pytest.raises(signal_type) as caught:
        loader.load_decoder_for_training(root, 'base', 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is signal
    assert [call[2]['attn_implementation'] for call in calls] == ['sdpa']


@needs_fd
def test_cancelled_runtime_readback_is_not_recorded_as_unknown(tmp_path, monkeypatch, fake_loader):
    from concurrent.futures import CancelledError

    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    plan = selected.select_assets(root, 'base', loader)
    _constructors(monkeypatch, loader._text_dir(root))
    autoencoder = sys.modules['diffusers.models'].AutoencoderOobleck
    original = autoencoder.from_pretrained
    signal = CancelledError('cancel runtime readback')

    def vae(path, **kwargs):
        value = original(path, **kwargs)
        def parameters():
            raise signal
        value.parameters = parameters
        info = {'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}
        return value, info

    monkeypatch.setattr(autoencoder, 'from_pretrained', vae)
    observer = _observer(plan)
    with pytest.raises(CancelledError) as caught:
        loader.load_vae(root, 'cpu', 'fp32', asset_observer=observer)
    assert caught.value is signal
    assert observer.report().record['neural_loading_info']['roles']['vae']['status'] == 'unknown'


@needs_fd
def test_cancelled_resolver_is_not_converted_to_unknown_selection(tmp_path, monkeypatch, fake_loader):
    from concurrent.futures import CancelledError

    loader = fake_loader.module
    root = _layout(tmp_path, loader)
    signal = CancelledError('cancel asset selection')

    def cancel(*args):
        raise signal

    monkeypatch.setattr(loader, '_resolve_model_dir', cancel)
    with pytest.raises(CancelledError) as caught:
        selected.select_assets(root, 'base', loader)
    assert caught.value is signal


def test_cancelled_asset_report_propagates_after_cold_producer(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError

    scenario = _session_scenario(tmp_path, monkeypatch)
    controller = scenario.session()
    signal = CancelledError('cancel asset report')

    def cancel():
        raise signal

    monkeypatch.setattr(controller.assets, 'report', cancel)
    with pytest.raises(CancelledError) as caught:
        scenario.run(controller)
    assert caught.value is signal
    assert not list(scenario.root.glob('gen-*/manifest.json'))


@needs_fd
def test_two_managed_sessions_with_unreported_loading_info_remain_cold(tmp_path, monkeypatch):
    scenario = _session_scenario(tmp_path, monkeypatch)
    from arrietty.training import acestep_train as wrapper, acestep_cache_session as session_module
    from arrietty.training.acestep_cache_protocol import create_host_request, open_current_handoff

    transformers = sys.modules['transformers']
    autoencoder = scenario.diffusers.models.AutoencoderOobleck
    original_model = transformers.AutoModel.from_pretrained
    original_vae = autoencoder.from_pretrained
    counts = {'model': 0, 'vae': 0}

    def model(path, **kwargs):
        counts['model'] += 1
        return original_model(path, **kwargs)

    def vae(path, **kwargs):
        counts['vae'] += 1
        return original_vae(path, **kwargs)

    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', model)
    monkeypatch.setattr(autoencoder, 'from_pretrained', vae)
    results = []
    original_run = session_module.AceStepCacheSession.run

    def capture(controller, **kwargs):
        result = original_run(controller, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', capture)
    run = tmp_path / 'two-managed-runs'
    run.mkdir(mode=0o700)
    dataset = run / 'dataset.json'
    dataset.write_bytes(scenario.dataset.read_bytes())
    requests = []
    readers = []
    for _ in range(2):
        request = create_host_request(
            run_root=run, cache_root=scenario.root, dataset_json=dataset, audio_dir=None,
            checkpoint_dir=scenario.checkpoints, variant='base', max_duration=0.002,
            device='cpu', precision='fp32', reuse=True, rebuild=False,
        )
        state, restore = wrapper._install_session_preprocessor(VENDOR, request)
        p = request.preprocess
        try:
            produced = scenario.producer.preprocess_audio_files(
                audio_dir=p.audio_dir, output_dir=p.output_dir, checkpoint_dir=p.checkpoint_dir,
                variant=p.variant, max_duration=p.max_duration, dataset_json=p.dataset_json,
                device=p.device, precision=p.precision,
            )
        finally:
            restore()
        assert state == {'started': True, 'success': True}
        assert produced['processed'] == produced['total'] == 2 and produced['failed'] == 0
        requests.append(request)
        readers.append(open_current_handoff(request))
    assert counts == {'model': 4, 'vae': 2}
    assert len(results) == 2 and all(result.status == 'run-only' for result in results)
    assert all(result.asset_observation.record['neural_loading_info']['status'] == 'unknown'
               for result in results)
    assert requests[0].paths.result_path != requests[1].paths.result_path
    assert requests[0].sha256 != requests[1].sha256
    assert readers[0].output_dir != readers[1].output_dir
    assert [reader.read_sample(0)['metadata']['caption'] for reader in readers] == ['first', 'first']
    assert not list(scenario.root.glob('gen-*/manifest.json'))
