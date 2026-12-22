'''CPU-only cold integration using real small files and Torch state dictionaries.

The private package-set injection deliberately isolates fingerprinting to a
small temporary distribution. The fake model implementations are test fixtures,
not a proof of the full canonical ACE runtime installation.
'''
import functools
import hashlib
import importlib
import importlib.util
import json
import sys
import types
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
VENDOR = ROOT / 'vendor' / 'ACE-Step-1.5'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arrietty.cache_integrity import canonical_bytes
from arrietty.training import acestep_cache_profile as profile_module
from arrietty.training import acestep_cache_selected_assets as selected
from arrietty.training import acestep_cache_session as session_module
from arrietty.training import acestep_train as wrapper
from arrietty.training.acestep_cache_pipeline import AceStepCacheStore
from arrietty.training.acestep_cache_profile import ManagedProducerProfile, ManagedProfileCancelled
from arrietty.training.acestep_cache_protocol import create_host_request, open_current_handoff
from arrietty.training.cache_evidence import PreparedEvidenceChanged


pytestmark = pytest.mark.skipif(not selected._FD_SAFE, reason='safe directory-fd traversal unavailable')


def _scenario(tmp_path, monkeypatch):
    path = Path(__file__).with_name('test_acestep_cache_session.py')
    spec = importlib.util.spec_from_file_location('_profile_session_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.scenario.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    scenario = _scenario(tmp_path, monkeypatch)
    site = tmp_path / 'fixture-site'
    package = site / 'ace_profile_fixture'
    package.mkdir(parents=True)
    init = package / '__init__.py'
    init.write_text('VERSION = 1\n', encoding='utf-8')
    dist = site / 'ace_profile_fixture-1.0.dist-info'
    dist.mkdir()
    metadata = dist / 'METADATA'
    metadata.write_text('Metadata-Version: 2.1\nName: ace-profile-fixture\nVersion: 1.0\n',
                        encoding='utf-8')
    listed = ('ace_profile_fixture/__init__.py',
              'ace_profile_fixture-1.0.dist-info/METADATA',
              'ace_profile_fixture-1.0.dist-info/RECORD')
    (dist / 'RECORD').write_text(''.join(name + ',,\n' for name in listed), encoding='utf-8')
    monkeypatch.syspath_prepend(str(site))
    spec = importlib.util.spec_from_file_location(
        'ace_profile_fixture', init, submodule_search_locations=[str(package)])
    dependency = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'ace_profile_fixture', dependency)
    spec.loader.exec_module(dependency)
    monkeypatch.setattr(wrapper, '_MANAGED_PACKAGES', (
        ('ace-profile-fixture', 'ace_profile_fixture', 'ace_profile_fixture/__init__.py'),
    ))
    monkeypatch.setattr(wrapper, '_OPTIONAL_MANAGED_PACKAGES', ())
    monkeypatch.setattr(wrapper, '_installed_nvidia_distributions', lambda: ())

    models = sys.modules['transformers'].AutoModel
    vae_class = scenario.diffusers.models.AutoencoderOobleck
    original_model = models.from_pretrained
    original_vae = vae_class.from_pretrained
    paths = {
        'vae': scenario.checkpoints / 'vae',
        'text_encoder': scenario.checkpoints / 'Qwen3-Embedding-0.6B',
        'condition_encoder': scenario.checkpoints / 'acestep-v15-base',
    }
    for role, path in paths.items():
        value = original_vae(str(path)) if role == 'vae' else original_model(str(path))
        with torch.no_grad():
            value.weight.fill_(0.375)
        torch.save(value.state_dict(), path / 'tiny-state.pt')

    behavior = types.SimpleNamespace(case='clean', loads=[], after_condition=None)

    def load_state(value, path, role, kwargs):
        state = dict(torch.load(path / 'tiny-state.pt', map_location='cpu', weights_only=True))
        case = behavior.case if role == 'vae' else 'clean'
        mismatched = []
        errors = []
        if case == 'missing':
            state.pop('weight')
        elif case == 'unexpected':
            state['extra.weight'] = torch.ones(1)
        elif case == 'mismatched':
            state['weight'] = torch.ones((2, 2))
        elif case == 'error':
            state['weight'] = 'not a tensor'
        try:
            incompatible = value.load_state_dict(state, strict=False)
        except RuntimeError as exc:
            if case not in ('mismatched', 'error'):
                raise
            errors.append(str(exc))
            if case == 'mismatched':
                mismatched.append(('weight', tuple(state['weight'].shape), tuple(value.weight.shape)))
            state.pop('weight', None)
            incompatible = value.load_state_dict(state, strict=False)
        info = {
            'missing_keys': list(incompatible.missing_keys),
            'unexpected_keys': list(incompatible.unexpected_keys),
            'mismatched_keys': mismatched, 'error_msgs': errors,
        }
        if case == 'mismatched':
            assert info['error_msgs'] and info['mismatched_keys'], (
                'mismatched fixture must trigger and report a rejected tensor shape')
        behavior.loads.append({'role': role, 'info': info, 'weight': float(value.weight.detach())})
        if role == 'condition_encoder' and behavior.after_condition is not None:
            action = behavior.after_condition
            behavior.after_condition = None
            action()
        if kwargs.get('output_loading_info') is not True or case == 'unreported':
            return value
        if case == 'malformed':
            info = dict(info)
            del info['error_msgs']
        return value, info

    def model(path, **kwargs):
        value = original_model(path, **kwargs)
        role = 'text_encoder' if Path(path).name == 'Qwen3-Embedding-0.6B' else 'condition_encoder'
        return load_state(value, Path(path), role, kwargs)

    def vae(path, **kwargs):
        return load_state(original_vae(path, **kwargs), Path(path), 'vae', kwargs)

    monkeypatch.setattr(models, 'from_pretrained', model)
    monkeypatch.setattr(vae_class, 'from_pretrained', vae)
    return types.SimpleNamespace(scenario=scenario, dependency=dependency, init=init,
                                 metadata=metadata, behavior=behavior, paths=paths)


def _managed_session(env):
    scenario = env.scenario
    resolver = importlib.import_module('acestep.training_v2.model_loader')
    plan = selected.select_assets(scenario.checkpoints, 'base', resolver)
    assert not plan.unknown
    profile, binding = wrapper._owned_managed_profile(
        VENDOR, scenario.producer, scenario.producer.preprocess_audio_files, resolver,
        selected=plan, checkpoint_dir=str(scenario.checkpoints), variant='base',
        progress_callback=None, cancel_check=None,
    )
    assert profile is not None and profile.known and binding is not None
    assert profile._dependency_names == ('ace-profile-fixture',)
    assert not env.behavior.loads, 'profile capture must not construct neural models'
    sources = wrapper._known_sources(VENDOR)
    assert Path(profile_module.__file__).resolve() in {path.resolve() for path in sources}
    controller = session_module.AceStepCacheSession(
        AceStepCacheStore(scenario.root), source_files=sources,
        inventories=dict(plan.inventories), managed_profile=profile,
        _managed_binding_check=binding,
    )
    controller.assets = selected.SelectedAssetsObserver(
        source_files=sources, selected=plan, managed_profile=profile,
    )
    return profile, controller, plan


def _request(env, tmp_path):
    run = tmp_path / 'owned-run'
    run.mkdir()
    dataset = run / 'dataset.json'
    dataset.write_bytes(env.scenario.dataset.read_bytes())
    return create_host_request(
        run_root=run, cache_root=env.scenario.root, dataset_json=dataset, audio_dir=None,
        checkpoint_dir=env.scenario.checkpoints, variant='base', max_duration=0.002,
        device='cpu', precision='fp32', reuse=True, rebuild=False,
    )


def _invoke(env, request, **hooks):
    state, restore = wrapper._install_session_preprocessor(VENDOR, request)
    p = request.preprocess
    try:
        produced = env.scenario.producer.preprocess_audio_files(
            audio_dir=p.audio_dir, output_dir=p.output_dir, checkpoint_dir=p.checkpoint_dir,
            variant=p.variant, max_duration=p.max_duration, dataset_json=p.dataset_json,
            device=p.device, precision=p.precision, **hooks,
        )
    finally:
        restore()
    return state, produced


def _no_markers(env, request=None):
    assert not list(env.scenario.root.glob('gen-*/manifest.json'))
    assert not list(env.scenario.root.glob('run-only-*/run-only.json'))
    if request is not None:
        assert not request.paths.result_path.exists()


def test_actual_selected_observer_and_cold_session_publish(isolated, monkeypatch):
    profile, controller, plan = _managed_session(isolated)
    calls = []
    original = ManagedProducerProfile.assert_unchanged

    def counted(self, cancel_check=None):
        calls.append(self.identity)
        return original(self, cancel_check=cancel_check)

    monkeypatch.setattr(ManagedProducerProfile, 'assert_unchanged', counted)
    result = isolated.scenario.run(controller)
    # The publication bookend and the companion bookend are both bounded
    # whole-profile checks, not per-tile checks.
    assert calls == [profile.identity, profile.identity]
    assert result.status == 'published', result.diagnostics
    assert result.store_result.decision == 'published' and result.store_result.training_usable
    assert result.store_result.loaded_model_provenance.status == 'unknown'
    assert not result.store_result.verified
    assert result.read_sample(0)['metadata']['caption'] == 'first'
    assert {item['role'] for item in isolated.behavior.loads} == {
        'vae', 'text_encoder', 'condition_encoder'}
    assert all(item['weight'] == pytest.approx(0.375) for item in isolated.behavior.loads)
    assert all(not any(item['info'].values()) for item in isolated.behavior.loads)

    observation = result.asset_observation
    document = observation.revisions.as_dict()
    assert observation.selected_assets_complete
    assert observation.record['managed_profile']['status'] == 'revalidated'
    assert observation.record['neural_loading_info']['status'] == 'reported-complete'
    assert all(observation.record['neural_loading_info']['roles'][role]['status'] == 'reported-complete'
               for role in ('vae', 'text_encoder', 'condition_encoder'))
    assert any(item['path'] == str(plan.paths['vae'] / 'tiny-state.pt')
               for item in document['roles']['vae']['files'])
    full_identity = 'managed-profile-sha256:' + profile.identity
    assert observation.record['source_identity'] == full_identity
    material = {'kind': 'selected-active-source-files-v1', 'identity': full_identity,
                'files': document['roles']['preprocess']['files']}
    source_revision = 'selected-source-sha256:' + hashlib.sha256(canonical_bytes(material)).hexdigest()
    assert document['revisions']['source_revision']['value'] == source_revision
    manifest = json.loads((result.generation_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['identity']['model']['selected_files']['revisions']['source_revision']['value'] == source_revision


@pytest.mark.parametrize(('case', 'status'), (
    ('missing', 'reported-incomplete'), ('unexpected', 'reported-incomplete'),
    ('mismatched', 'reported-incomplete'), ('error', 'reported-incomplete'),
    ('unreported', 'unknown'), ('malformed', 'unknown'),
))
def test_known_profile_does_not_override_bad_actual_loading_info(isolated, case, status):
    isolated.behavior.case = case
    profile, controller, _ = _managed_session(isolated)
    result = isolated.scenario.run(controller)
    assert profile.known and result.status == 'run-only'
    assert result.store_result.decision == 'bypass'
    observation = result.asset_observation
    assert not observation.selected_assets_complete
    assert observation.record['managed_profile']['status'] == 'revalidated'
    assert observation.record['neural_loading_info']['roles']['vae']['status'] == status
    revisions = observation.revisions.as_dict()['revisions']
    assert revisions['source_revision'] == {'status': 'unknown', 'value': None}
    assert revisions['model_revision'] == {'status': 'unknown', 'value': None}
    assert {item['role'] for item in isolated.behavior.loads} == {
        'vae', 'text_encoder', 'condition_encoder'}
    assert result.read_sample(0)['metadata']['caption'] == 'first'
    assert not list(isolated.scenario.root.glob('gen-*/manifest.json'))


def test_profile_and_selected_proof_flow_through_owned_wrapper(isolated, tmp_path, monkeypatch):
    results = []
    original = session_module.AceStepCacheSession.run

    def track(controller, **kwargs):
        result = original(controller, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', track)
    request = _request(isolated, tmp_path)
    state, produced = _invoke(isolated, request)
    assert state == {'started': True, 'success': True}
    assert produced['processed'] == produced['total'] == 2 and produced['failed'] == 0
    assert len(results) == 1
    observation = results[0].asset_observation
    assert observation.selected_assets_complete
    assert observation.record['managed_profile']['status'] == 'revalidated'
    assert observation.record['neural_loading_info']['status'] == 'reported-complete'
    assert observation.revisions.as_dict()['revisions']['source_revision']['status'] == 'declared'
    reader = open_current_handoff(request)
    assert reader.status == results[0].status and reader.output_dir == results[0].output_dir
    assert reader.read_sample(0)['metadata']['caption'] == 'first'


@pytest.mark.parametrize('failure', ('preprocess', 'resolver', 'module-origin', 'missing-metadata'))
def test_unknown_initial_profile_still_runs_actual_producer(isolated, tmp_path, monkeypatch, failure):
    called = []
    if failure == 'preprocess':
        actual = isolated.scenario.producer.preprocess_audio_files

        @functools.wraps(actual)
        def custom(*args, **kwargs):
            called.append('preprocess')
            return actual(*args, **kwargs)

        monkeypatch.setattr(isolated.scenario.producer, 'preprocess_audio_files', custom)
    elif failure == 'resolver':
        resolver = importlib.import_module('acestep.training_v2.model_loader')
        actual = resolver._resolve_model_dir

        @functools.wraps(actual)
        def custom(*args, **kwargs):
            called.append('resolver')
            return actual(*args, **kwargs)

        monkeypatch.setattr(resolver, '_resolve_model_dir', custom)
    elif failure == 'module-origin':
        other = tmp_path / 'foreign.py'
        other.write_text('FOREIGN = True\n', encoding='utf-8')
        monkeypatch.setattr(isolated.dependency, '__file__', str(other))
    else:
        isolated.metadata.unlink()
    request = _request(isolated, tmp_path)
    state, produced = _invoke(isolated, request)
    assert state == {'started': True, 'success': True}
    assert produced['processed'] == produced['total'] == 2 and produced['failed'] == 0
    assert {item['role'] for item in isolated.behavior.loads} == {
        'vae', 'text_encoder', 'condition_encoder'}
    if failure in ('preprocess', 'resolver'):
        assert called
    reader = open_current_handoff(request)
    assert reader.status == 'run-only' and reader.read_sample(0)['metadata']['caption'] == 'first'
    assert not list(isolated.scenario.root.glob('gen-*/manifest.json'))


def test_custom_progress_hook_is_functional_but_not_managed(isolated, tmp_path):
    messages = []
    request = _request(isolated, tmp_path)
    state, produced = _invoke(
        isolated, request, progress_callback=lambda current, total, message: messages.append(message))
    assert state['success'] and produced['processed'] == 2 and messages
    assert open_current_handoff(request).status == 'run-only'
    assert not list(isolated.scenario.root.glob('gen-*/manifest.json'))


@pytest.mark.parametrize('change', ('source-file', 'dependency-file', 'package-origin'))
@pytest.mark.parametrize('loading_case', ('clean', 'missing'))
def test_changed_profile_aborts_before_publication_or_handoff(
    isolated, tmp_path, monkeypatch, change, loading_case,
):
    isolated.behavior.case = loading_case
    watched = None
    if change == 'source-file':
        watched = tmp_path / 'extra-managed-source.py'
        watched.write_text('VALUE = 1\n', encoding='utf-8')
        original_sources = wrapper._known_sources
        monkeypatch.setattr(wrapper, '_known_sources', lambda vendor: original_sources(vendor) + (watched,))
    applied = []

    def mutate():
        applied.append(change)
        if change == 'source-file':
            watched.write_text('VALUE = 2\n', encoding='utf-8')
        elif change == 'dependency-file':
            isolated.init.write_text('VERSION = 2\n', encoding='utf-8')
        else:
            other = tmp_path / 'different-origin.py'
            other.write_text('VALUE = 2\n', encoding='utf-8')
            monkeypatch.setattr(isolated.dependency, '__file__', str(other))

    isolated.behavior.after_condition = mutate
    request = _request(isolated, tmp_path)
    with pytest.raises(PreparedEvidenceChanged) as caught:
        _invoke(isolated, request)
    assert caught.value.dimension == 'revision'
    assert applied == [change]
    assert 'condition_encoder' in {item['role'] for item in isolated.behavior.loads}
    _no_markers(isolated, request)


@pytest.mark.parametrize('kind', ('requested', 'future', 'async', 'callback-error'))
def test_capture_cancellation_is_not_converted_to_run_only(isolated, tmp_path, kind):
    request = _request(isolated, tmp_path)
    signal = None
    if kind == 'requested':
        expected = ManagedProfileCancelled
        callback = lambda: True
    else:
        expected = {'future': FutureCancelledError, 'async': AsyncCancelledError,
                    'callback-error': RuntimeError}[kind]
        signal = expected('stop profile capture')

        def callback():
            raise signal

    with pytest.raises(expected) as caught:
        _invoke(isolated, request, cancel_check=callback)
    if signal is not None:
        assert caught.value is signal
    assert not isolated.behavior.loads
    _no_markers(isolated, request)


def test_bookend_callback_signal_propagates_without_marker(isolated, monkeypatch):
    profile, controller, _ = _managed_session(isolated)
    original = ManagedProducerProfile.assert_unchanged
    armed = []
    signal = FutureCancelledError('stop final profile check')

    def bookend(self, cancel_check=None):
        armed.append(self.identity)
        return original(self, cancel_check=cancel_check)

    def cancel():
        if armed:
            raise signal
        return False

    monkeypatch.setattr(ManagedProducerProfile, 'assert_unchanged', bookend)
    with pytest.raises(FutureCancelledError) as caught:
        isolated.scenario.run(controller, cancel_check=cancel)
    assert caught.value is signal and armed == [profile.identity]
    _no_markers(isolated)
