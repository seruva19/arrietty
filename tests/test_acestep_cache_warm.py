'''CPU warm routing through the actual managed fixture, store, and tensor readers.'''
import importlib.util
import json
import struct
import wave
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')

from arrietty.training import acestep_cache_session as session_module
from arrietty.training import acestep_cache_warm as warm
from arrietty.training import acestep_train as wrapper
from arrietty.training.acestep_cache_pipeline import AceStepCacheStore
from arrietty.training.acestep_cache_profile import ManagedProfileCancelled
from arrietty.training.acestep_cache_protocol import create_host_request, open_current_handoff
from arrietty.training.cache_evidence import PreparedEvidenceChanged

try:
    from test_acestep_cache_profile_integration import isolated, _invoke
except ModuleNotFoundError as exc:
    if exc.name != 'test_acestep_cache_profile_integration':
        raise
    spec = importlib.util.spec_from_file_location(
        '_warm_profile_fixture', Path(__file__).with_name('test_acestep_cache_profile_integration.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    isolated, _invoke = module.isolated, module._invoke


def _request(env, tmp_path, name, *, duration=0.002, reuse=True, rebuild=False):
    run = tmp_path / name
    run.mkdir()
    dataset = run / 'dataset.json'
    dataset.write_bytes(env.scenario.dataset.read_bytes())
    return create_host_request(
        run_root=run, cache_root=env.scenario.root, dataset_json=dataset, audio_dir=None,
        checkpoint_dir=env.scenario.checkpoints, variant='base', max_duration=duration,
        device='cpu', precision='fp32', reuse=reuse, rebuild=rebuild,
    )


def _companion(output):
    return output.parent / ('warm-' + output.name + '.json')


def test_second_request_reuses_real_generation_without_producer(isolated, tmp_path, monkeypatch):
    runs, lookups, probes = [], [], []
    run = session_module.AceStepCacheSession.run
    lookup = AceStepCacheStore.lookup
    probe = warm.current_input_probe

    def tracked_run(self, **kwargs):
        runs.append(1)
        return run(self, **kwargs)

    def tracked_lookup(self, evidence):
        result = lookup(self, evidence)
        lookups.append(result)
        return result

    def tracked_probe(**kwargs):
        result = probe(**kwargs)
        probes.append(result.status)
        return result

    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', tracked_run)
    monkeypatch.setattr(AceStepCacheStore, 'lookup', tracked_lookup)
    monkeypatch.setattr(warm, 'current_input_probe', tracked_probe)
    first = _request(isolated, tmp_path, 'run-first')
    state, produced = _invoke(isolated, first)
    assert state == {'started': True, 'success': True}
    first_reader = open_current_handoff(first)
    assert first_reader.status == 'published' and produced['processed'] == 2
    first_sample = first_reader.read_sample(0)
    assert isinstance(first_sample['target_latents'], torch.Tensor)
    companion = _companion(first_reader.output_dir)
    assert companion.is_file()
    recorded = json.loads(companion.read_text(encoding='utf-8'))
    assert recorded['generation'] == first_reader.output_dir.name
    assert recorded['loading_info']['status'] == 'reported-complete'
    loads = list(isolated.behavior.loads)
    assert len(loads) == 3 and runs == [1]

    second = _request(isolated, tmp_path, 'run-second')
    state, produced = _invoke(isolated, second)
    assert state == {'started': True, 'success': True}
    second_reader = open_current_handoff(second)
    assert second_reader.output_dir == first_reader.output_dir
    assert second_reader.status == 'published' and produced['processed'] == produced['total'] == 2
    assert produced['failed'] == 0 and runs == [1] and isolated.behavior.loads == loads
    assert probes == ['complete'] and any(hit.decision == 'hit' and hit.training_usable for hit in lookups)
    assert torch.equal(second_reader.read_sample(0)['target_latents'], first_sample['target_latents'])
    assert second_reader.read_sample(1)['metadata']['caption'] == 'second'
    first_doc = json.loads(first.paths.result_path.read_text(encoding='utf-8'))
    second_doc = json.loads(second.paths.result_path.read_text(encoding='utf-8'))
    assert first.paths.result_path != second.paths.result_path and first.sha256 != second.sha256
    assert first_doc['request']['sha256'] == first.sha256
    assert second_doc['request']['sha256'] == second.sha256
    assert first_doc['binding'] == second_doc['binding']
    assert len(list(isolated.scenario.root.glob('gen-*/manifest.json'))) == 1


@pytest.mark.parametrize('change', ('source', 'dependency', 'asset', 'transform', 'input'))
def test_each_current_identity_change_forces_real_cold_production(isolated, tmp_path, monkeypatch, change):
    source = tmp_path / 'extra-managed-source.py'
    if change == 'source':
        source.write_text('VALUE = 1\n', encoding='utf-8')
        original = wrapper._known_sources
        monkeypatch.setattr(wrapper, '_known_sources', lambda vendor: original(vendor) + (source,))
    first = _request(isolated, tmp_path, 'before')
    _invoke(isolated, first)
    old = open_current_handoff(first)
    assert old.status == 'published' and _companion(old.output_dir).is_file()
    old_length = old.read_sample(0)['target_latents'].shape[0]
    assert len(isolated.behavior.loads) == 3
    duration = 0.002
    if change == 'source':
        source.write_text('VALUE = 2\n', encoding='utf-8')
    elif change == 'dependency':
        isolated.init.write_text('VERSION = 2\n', encoding='utf-8')
    elif change == 'asset':
        path = isolated.paths['vae'] / 'tiny-state.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        state['weight'].fill_(0.625)
        torch.save(state, path)
    elif change == 'transform':
        duration = 0.0015
    else:
        with wave.open(str(isolated.scenario.audio[0]), 'wb') as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(struct.pack('<160h', *(100 + i for i in range(160))))
    second = _request(isolated, tmp_path, 'after', duration=duration)
    state, produced = _invoke(isolated, second)
    current = open_current_handoff(second)
    assert state['success'] and produced['processed'] == 2
    assert len(isolated.behavior.loads) == 6
    assert current.output_dir != old.output_dir and current.status == 'published'
    assert _companion(current.output_dir).is_file()
    if change == 'transform':
        assert current.read_sample(0)['target_latents'].shape[0] < old_length
    if change == 'asset':
        assert isolated.behavior.loads[3]['weight'] == pytest.approx(0.625)


@pytest.mark.parametrize('damage', ('companion', 'manifest', 'payload'))
def test_corruption_never_hits_and_falls_back_to_real_producer(isolated, tmp_path, damage):
    first = _request(isolated, tmp_path, 'original')
    _invoke(isolated, first)
    reader = open_current_handoff(first)
    output = reader.output_dir
    if damage == 'companion':
        path = _companion(output)
        document = json.loads(path.read_text(encoding='utf-8'))
        document['facets_sha256'] = '0' * 64
        path.write_text(json.dumps(document, sort_keys=True, separators=(',', ':')), encoding='utf-8')
    elif damage == 'manifest':
        path = output / 'manifest.json'
        path.write_bytes(path.read_bytes() + b' ')
    else:
        value = reader.read_sample(0)
        value['metadata']['caption'] = 'changed but structurally valid'
        path = output / reader._names[0]
        torch.save(value, path)
    second = _request(isolated, tmp_path, 'replacement')
    state, _ = _invoke(isolated, second)
    replacement = open_current_handoff(second)
    assert state['success'] and len(isolated.behavior.loads) == 6
    assert replacement.status == 'published' and replacement.output_dir != output
    assert replacement.read_sample(0)['metadata']['caption'] == 'first'


def test_unknown_current_profile_ignores_existing_companion_and_stays_run_only(isolated, tmp_path, monkeypatch):
    first = _request(isolated, tmp_path, 'known')
    _invoke(isolated, first)
    old = open_current_handoff(first)
    assert old.status == 'published' and _companion(old.output_dir).is_file()
    foreign = tmp_path / 'foreign.py'
    foreign.write_text('VALUE = 1\n', encoding='utf-8')
    monkeypatch.setattr(isolated.dependency, '__file__', str(foreign))
    second = _request(isolated, tmp_path, 'unknown')
    state, _ = _invoke(isolated, second)
    reader = open_current_handoff(second)
    assert state['success'] and len(isolated.behavior.loads) == 6
    assert reader.status == 'run-only' and reader.output_dir != old.output_dir
    assert reader.read_sample(0)['metadata']['caption'] == 'first'
    assert len(list(isolated.scenario.root.glob('warm-gen-*.json'))) == 1


@pytest.mark.parametrize(('reuse', 'rebuild'), ((False, False), (True, True)))
def test_request_can_force_cold_without_preventing_new_companion(isolated, tmp_path, reuse, rebuild):
    first = _request(isolated, tmp_path, 'first')
    _invoke(isolated, first)
    old = open_current_handoff(first)
    second = _request(isolated, tmp_path, 'forced', reuse=reuse, rebuild=rebuild)
    _invoke(isolated, second)
    current = open_current_handoff(second)
    assert current.output_dir != old.output_dir and len(isolated.behavior.loads) == 6
    assert _companion(current.output_dir).is_file()


@pytest.mark.parametrize('change', ('input', 'asset', 'dependency'))
def test_mutation_during_lookup_aborts_without_current_handoff(isolated, tmp_path, monkeypatch, change):
    first = _request(isolated, tmp_path, 'stable')
    _invoke(isolated, first)
    original = AceStepCacheStore.lookup
    changed = []

    def mutate_after_lookup(self, evidence):
        result = original(self, evidence)
        assert result.decision == 'hit'
        if change == 'input':
            path = isolated.scenario.audio[0]
            path.write_bytes(path.read_bytes() + b'x')
        elif change == 'asset':
            path = isolated.paths['vae'] / 'weights.safetensors'
            path.write_bytes(path.read_bytes() + b'x')
        else:
            isolated.init.write_text('VERSION = 3\n', encoding='utf-8')
        changed.append(change)
        return result

    monkeypatch.setattr(AceStepCacheStore, 'lookup', mutate_after_lookup)
    second = _request(isolated, tmp_path, 'mutated')
    with pytest.raises(PreparedEvidenceChanged):
        _invoke(isolated, second)
    assert changed == [change] and not second.paths.result_path.exists()
    assert len(isolated.behavior.loads) == 3


def test_cancellation_after_lookup_does_not_create_handoff(isolated, tmp_path, monkeypatch):
    first = _request(isolated, tmp_path, 'initial')
    _invoke(isolated, first)
    original = AceStepCacheStore.lookup
    armed = []

    def lookup(self, evidence):
        result = original(self, evidence)
        assert result.decision == 'hit'
        armed.append(True)
        return result

    monkeypatch.setattr(AceStepCacheStore, 'lookup', lookup)
    second = _request(isolated, tmp_path, 'cancelled')
    with pytest.raises(ManagedProfileCancelled):
        _invoke(isolated, second, cancel_check=lambda: bool(armed))
    assert armed and not second.paths.result_path.exists()
    assert len(isolated.behavior.loads) == 3
