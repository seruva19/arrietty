from __future__ import annotations

import json
import random
import sys
import types
import wave
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.prompt_suites import PromptSuite
from arrietty.training import artifact_index, evaluation_grid_runtime, runtime_execute
from arrietty.training.checkpoint_evaluation import evaluate_saved_checkpoints
from arrietty.training.runtime_state import ManagedRun, RunRecord


def _suite():
    return {'version': 1, 'suite_id': 'review', 'cases': [
        {'id': 'a', 'style_prompt': 'warm strings', 'seeds': [7, 8]},
        {'id': 'b', 'style_prompt': 'bright piano', 'seeds': [7, 8]},
    ]}


def _config(root: Path, *, training: bool = False, suite=None) -> RunConfig:
    manifest = root / 'training.csv'
    manifest.write_text('audio_path,caption,lyrics\nsource.wav,wrong training caption,wrong lyrics\n', encoding='utf-8')
    return RunConfig.from_dict({
        'project_name': 'grid', 'output_dir': str(root / 'runs'),
        'run_mode': 'train' if training else 'generate',
        'dataset': {'manifest_csv': str(manifest), 'max_duration': 10},
        'trainer': {'backend': 'musicgen', 'model_variant': 'musicgen-small',
                    'checkpoints_dir': str(root / 'models'), 'device': 'cpu',
                    'asset_offline_mode': True, 'sample_every_n_epochs': 1,
                    'capture_system_stats': False},
        'eval': {'adapter_path': None if training else str(root / 'selected-adapter'),
                 'prompt_suite': suite or _suite(), 'prompt_suite_base_dir': str(root),
                 'compare_base': True, 'compare_base_once': True,
                 'evaluate_saved_checkpoints': training, 'seeds_per_prompt': 9,
                 'output_policy': 'run_relative', 'audio_output': 'inference'},
        'quality': {'audio_fail_run': False, 'adapter_fail_run': False},
    }, base_dir=root)


def _managed(config: RunConfig, run_id: str) -> ManagedRun:
    root = (config.output_dir / run_id).resolve()
    root.mkdir(parents=True)
    return ManagedRun(record=RunRecord(
        run_id=run_id, project_name=config.project_name, model_variant=config.trainer.model_variant,
        config_path=root / 'config.yaml', output_dir=root, sample_dir=root / 'samples',
        dataset_json=root / 'dataset.json', tensor_dir=root / 'tensors',
        backend=config.trainer.backend, run_mode=config.run_mode, status='running',
    ), capture_system_stats=False)


def _wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes((232, 3, 24, 252)) * 2000)


def _scalar(seen, *, outcome=None):
    def render(managed, config, *, run_dir=None):
        import torch

        seen.append((deepcopy(config), run_dir, (random.random(), np.random.random(), float(torch.rand(1)))))
        output = config.eval.audio_output / 'nested' / 'vendor-owned-name.wav'
        if len(seen) == 2 and outcome == 'missing':
            return
        _wav(output)
        _wav(run_dir / 'intermediate.wav')
        if len(seen) == 2 and outcome == 'failed':
            raise RuntimeError('synthetic scalar failure')
        if len(seen) == 2 and outcome == 'cancelled':
            managed.stop_event.set()
    return render


def _manifests(managed):
    return sorted(managed.record.sample_dir.rglob('manifest.json'))


def _numpy_equal(left, right):
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and left[2:] == right[2:]


class _RuntimeGenerator:
    def __init__(self, cuda=None, index=None):
        self.cuda = cuda
        self.index = index
        self.state = 71

    def manual_seed(self, seed):
        if self.cuda is None:
            self.state = seed
        else:
            self.cuda.calls.append(('seed', self.index))
            self.cuda.states[self.index] = f'{seed}-{self.index}'
        return self


class _RuntimeCuda:
    def __init__(self, initialized):
        self.initialized = initialized
        self.current = 1
        self.states = ['gpu0-before', 'gpu1-before']
        self.calls = []
        self.default_generators = tuple(_RuntimeGenerator(self, index) for index in range(2))

    def is_initialized(self):
        return self.initialized

    def current_device(self):
        self.calls.append(('current', self.current))
        if not self.initialized:
            self.calls.append(('init', self.current))
            self.initialized = True
        return self.current

    def get_rng_state(self, index):
        if not self.initialized:
            self.calls.append(('init', index))
            self.initialized = True
        self.calls.append(('get', index))
        return self.states[index]

    def set_rng_state(self, state, index):
        self.calls.append(('set', index))
        self.states[index] = state

    def manual_seed_all(self, seed):
        self.calls.append(('seed-all', seed))
        self.states = [f'{seed}-0', f'{seed}-1']

    def manual_seed(self, seed):
        self.default_generators[self.current_device()].manual_seed(seed)


def _runtime_fake_torch(initialized):
    module = types.ModuleType('torch')
    module.default_generator = _RuntimeGenerator()
    module.cuda = _RuntimeCuda(initialized)
    module.get_rng_state = lambda: module.default_generator.state
    module.set_rng_state = lambda state: setattr(module.default_generator, 'state', state)
    module.device = lambda value: types.SimpleNamespace(
        index=None if value == 'cuda' else int(value.split(':', 1)[1]),
    )

    def manual_seed(seed):
        module.cuda.manual_seed_all(seed)
        module.default_generator.manual_seed(seed)
        return module.default_generator

    module.manual_seed = manual_seed
    return module


def test_native_auto_diagnostic_precedes_grid_outputs(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config.trainer.device = 'auto'
    monkeypatch.setattr(RunConfig, 'validate', lambda self: None)
    monkeypatch.setattr(evaluation_grid_runtime, '_route', lambda config: 'native')
    with pytest.raises(ConfigError, match='explicit cpu or cuda device'):
        evaluation_grid_runtime.preflight_grid(config)
    assert not config.output_dir.exists()


def test_native_rng_preparation_resolves_only_owned_cuda(monkeypatch):
    torch = _runtime_fake_torch(True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    managed = types.SimpleNamespace(resources_reserved=False, gpu_lease=None)
    config = types.SimpleNamespace(trainer=types.SimpleNamespace(device='cpu'))
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    assert evaluation_grid_runtime._prepare_native_rng(managed, config, 'subprocess') == (False, False, ())
    assert evaluation_grid_runtime._prepare_native_rng(managed, config, 'native') == (True, False, ())
    assert torch.cuda.calls == [] and torch.cuda.states == ['gpu0-before', 'gpu1-before']

    config.trainer.device = 'cuda:1'
    with pytest.raises(ConfigError, match='owned GPU lease'):
        evaluation_grid_runtime._prepare_native_rng(managed, config, 'native')
    managed.resources_reserved = True
    with pytest.raises(ConfigError, match='owned GPU lease'):
        evaluation_grid_runtime._prepare_native_rng(managed, config, 'native')
    assert torch.cuda.calls == []
    managed.gpu_lease = object()
    torch.cuda.initialized = False
    assert evaluation_grid_runtime._prepare_native_rng(managed, config, 'native') == (True, True, (1,))
    assert torch.cuda.calls == [('init', 1), ('get', 1)]
    assert torch.cuda.states == ['gpu0-before', 'gpu1-before']

    torch.cuda.calls.clear()
    config.trainer.device = 'cuda'
    assert evaluation_grid_runtime._prepare_native_rng(managed, config, 'native') == (True, True, (1,))
    assert torch.cuda.calls == [('current', 1), ('get', 1)]

    def failing_get(index):
        random.random()
        np.random.random()
        raise RuntimeError('prepare failed')

    monkeypatch.setattr(torch.cuda, 'get_rng_state', failing_get)
    with pytest.raises(RuntimeError, match='prepare failed'):
        evaluation_grid_runtime._prepare_native_rng(managed, config, 'native')
    assert random.getstate() == python_before
    assert _numpy_equal(np.random.get_state(), numpy_before)


@pytest.mark.parametrize('device', ['cpu', 'cuda:1'])
def test_native_grid_scopes_only_the_selected_fake_cuda_device(tmp_path, monkeypatch, device):
    config = _config(tmp_path)
    config.trainer.device = device
    config.eval.compare_base = False
    original = deepcopy(config.to_dict())
    managed = _managed(config, 'selected-rng')
    if device != 'cpu':
        managed.resources_reserved = True
        managed.gpu_lease = object()
    torch = _runtime_fake_torch(device == 'cpu')
    monkeypatch.setitem(sys.modules, 'torch', torch)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    seen = []

    def render(managed, mapped, *, run_dir=None):
        torch.manual_seed(mapped.eval.seed)
        seen.append((mapped.eval.prompt_id, mapped.eval.seed, tuple(torch.cuda.states)))
        random.random()
        np.random.random()
        _wav(mapped.eval.audio_output / 'sample.wav')

    result = evaluation_grid_runtime.execute_standalone_grid(managed, config, render)
    assert result.counts.generated == 4
    assert len(seen) == 4 and {(prompt, seed) for prompt, seed, _ in seen} == {
        ('a', 7), ('a', 8), ('b', 7), ('b', 8),
    }
    assert all(states[0] == 'gpu0-before' for _, _, states in seen)
    if device == 'cpu':
        assert all(states[1] == 'gpu1-before' for _, _, states in seen)
        assert torch.cuda.calls == []
    else:
        assert all(states[1] == f'{seed}-1' for _, seed, states in seen)
        assert all(index == 1 for _, index in torch.cuda.calls)
        assert {name for name, _ in torch.cuda.calls} == {'init', 'get', 'seed', 'set'}
        assert torch.cuda.calls.count(('set', 1)) == 4
    assert torch.cuda.states == ['gpu0-before', 'gpu1-before']
    assert torch.default_generator.state == 71
    assert random.getstate() == python_before and _numpy_equal(np.random.get_state(), numpy_before)
    assert config.to_dict() == original


def test_saved_checkpoint_grid_uses_real_scalar_dispatch_and_reuses_valid_bases(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    if torch.cuda.is_initialized():
        pytest.skip('CPU test requires an uninitialized CUDA runtime')
    config = _config(tmp_path, training=True)
    managed = _managed(config, 'checkpoints')
    checkpoints = []
    for parent in ('left', 'right'):
        checkpoint = managed.record.output_dir / 'checkpoints' / parent / 'step-000010'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'adapter_config.json').write_text('{"peft_type":"LORA"}', encoding='utf-8')
        (checkpoint / 'adapter_model.bin').write_bytes(b'fixture')
        checkpoints.append(checkpoint)
    original = deepcopy(config.to_dict())
    py_before, np_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    seen = []
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', _scalar(seen))

    assert evaluate_saved_checkpoints(managed, config, runtime_execute._execute_generate)
    first = _manifests(managed)[0]
    data = json.loads(first.read_text(encoding='utf-8'))
    assert data['status'] == 'generated'
    assert data['counts']['generated'] == data['counts']['attempted'] == 12
    assert data['counts']['reused'] == 4
    assert sum(item[0].eval.adapter_path is None for item in seen) == 4
    assert sum(item[0].eval.adapter_path is not None for item in seen) == 8
    assert {item[0].eval.adapter_path for item in seen if item[0].eval.adapter_path is not None} == set(checkpoints)
    for checkpoint in checkpoints:
        labeled = [(item[0].eval.prompt_id, item[0].eval.seed) for item in seen
                   if item[0].eval.adapter_path == checkpoint]
        assert sorted(labeled) == [('a', 7), ('a', 8), ('b', 7), ('b', 8)]
    assert {(item[0].eval.prompt_id, item[0].eval.seed) for item in seen} == {
        ('a', 7), ('a', 8), ('b', 7), ('b', 8),
    }
    assert all(item[0].eval.style_prompt in {'warm strings', 'bright piano'} for item in seen)
    assert len({str(item[1]) for item in seen}) == 12
    assert {item['checkpoint_label'] for item in data['cases']} == {'step-0010'}
    for case in data['cases']:
        for output in case['files']:
            if output['selection'] == 'returned':
                assert 'intermediate.wav' not in output['relative_path']
    assert config.to_dict() == original
    assert random.getstate() == py_before and _numpy_equal(np.random.get_state(), np_before)
    assert torch.equal(torch.get_rng_state(), torch_before)
    old = {path.relative_to(first.parent): path.read_bytes() for path in first.parent.rglob('*') if path.is_file()}

    assert evaluate_saved_checkpoints(managed, config, runtime_execute._execute_generate)
    assert len(_manifests(managed)) == 2 and len(seen) == 24
    assert old == {path.relative_to(first.parent): path.read_bytes() for path in first.parent.rglob('*') if path.is_file()}
    journal = json.loads((managed.record.output_dir / 'eval.outputs.json').read_text(encoding='utf-8'))
    assert len(journal['attempts']) == 24 and len(journal['grid_executions']) == 2
    index = artifact_index.write_artifact_index(managed.record.output_dir)
    samples = [item for item in index['artifacts'] if item['kind'] == 'sample']
    assert len(samples) == 24
    assert all(item['name'] == 'vendor-owned-name.wav' for item in samples)
    assert all(item['artifact_ref']['evaluation']['prompt_id'] in {'a', 'b'} for item in samples)
    assert all(item['artifact_ref']['evaluation']['checkpoint_path'] in {str(path) for path in checkpoints} for item in samples)
    from arrietty.training.metrics_lineage_store import MetricsLineageStore
    page = MetricsLineageStore(managed.record.output_dir, managed.record.run_id).read_page()
    assert any(item.get('artifact_ref', {}).get('evaluation', {}).get('prompt_id') == 'a' for item in page['samples'])
    assert any(item['kind'] == 'evaluation_output' and item['seed'] == 7 for item in page['links'])


@pytest.mark.parametrize('outcome', ['failed', 'missing', 'cancelled'])
def test_actual_standalone_dispatch_records_partial_and_missing_outcomes(tmp_path, monkeypatch, outcome):
    torch = pytest.importorskip('torch')
    if torch.cuda.is_initialized():
        pytest.skip('CPU test requires an uninitialized CUDA runtime')
    suite = {'version': 1, 'suite_id': 'failure', 'cases': [
        {'id': 'one', 'style_prompt': 'test', 'seeds': [1, 2, 3]},
    ]}
    config = _config(tmp_path, suite=suite)
    config.eval.compare_base = False
    managed = _managed(config, outcome)
    original = deepcopy(config.to_dict())
    py_before, np_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    seen = []
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', _scalar(seen, outcome=outcome))
    if outcome == 'cancelled':
        runtime_execute.execute_backend_run(managed, config)
    else:
        with pytest.raises((ConfigError, RuntimeError)) as caught:
            runtime_execute.execute_backend_run(managed, config)
        if outcome == 'failed':
            assert str(caught.value) == 'synthetic scalar failure'
        assert Path(caught.value.evaluation_manifest_path).is_file()
    data = json.loads(_manifests(managed)[0].read_text(encoding='utf-8'))
    assert data['status'] == outcome
    assert data['counts']['attempted'] == 2 and data['counts']['generated'] == 1
    assert data['counts'][outcome] == 1 and data['counts']['not_attempted'] == 1
    journal = json.loads((managed.record.output_dir / 'eval.outputs.json').read_text(encoding='utf-8'))
    assert journal['status'] == outcome and journal['attempts'][1]['status'] == outcome
    assert any(event.kind == 'evaluation_grid' and event.payload.get('status') == outcome for event in managed.events)
    assert config.to_dict() == original
    assert random.getstate() == py_before and _numpy_equal(np.random.get_state(), np_before)
    assert torch.equal(torch.get_rng_state(), torch_before)


def _quality_wav(path: Path, *, silent: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        frames = bytes(4) if silent else bytes((232, 3, 24, 252))
        handle.writeframes(frames * 4000)


def _quality_config(root: Path, *, suite: bool = True, fail_run: bool = True) -> RunConfig:
    config = _config(root)
    if not suite:
        config.eval.prompt_suite = None
        config.eval.prompt_suite_base_dir = None
        config.eval.compare_base = False
    config.quality.audio_fail_run = fail_run
    config.quality.audio_minimum_seconds = 0.25
    config.quality.audio_minimum_rms = 1e-5
    config.quality.audio_maximum_peak = 1.0
    return config


def _quality_manager(root: Path, monkeypatch, render):
    from arrietty.training.runtime import TrainerManager

    monkeypatch.setenv('ARRIETTY_BACKEND_WORKER', '1')
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', render)
    monkeypatch.setattr('arrietty.training.runtime.validate_vendor_repo', lambda *_: None)
    monkeypatch.setattr('arrietty.adapter_quality.inspect_adapter_tree', lambda *_a, **_k: {'ok': True})
    monkeypatch.setattr('arrietty.provenance.write_provenance', lambda *_a, **_k: None)
    manager = TrainerManager(root)
    monkeypatch.setattr(manager, '_ensure_checkpoints', lambda *_: None)
    return manager


def test_manager_grid_audio_quality_uses_owned_outputs(tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    unrelated = checkout / 'inference' / 'audiox.wav'
    unrelated.parent.mkdir()
    unrelated.write_bytes(b'WAV')
    monkeypatch.chdir(checkout)
    monkeypatch.setitem(sys.modules, 'torch', _runtime_fake_torch(True))
    config = _quality_config(checkout)
    requested = config.eval.audio_output
    assert requested == Path('inference')
    before = deepcopy(config.to_dict())
    seen = []

    def render(managed, mapped, *, run_dir=None):
        assert run_dir is not None
        output = mapped.eval.audio_output / 'sample.wav'
        seen.append(output)
        _quality_wav(output)

    manager = _quality_manager(checkout, monkeypatch, render)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final['status'] == 'completed', final.get('error')
    assert len(seen) == len(set(seen)) == 8
    report = json.loads((record.output_dir / 'audio.validation.json').read_text(encoding='utf-8'))
    assert report['roots'] == [str(record.output_dir.resolve())]
    assert report['ok'] and all(item['ok'] for item in report['audio'])
    reported = {Path(item['path']) for item in report['audio']}
    assert {path.resolve() for path in seen} <= reported
    assert all(path.is_relative_to(record.output_dir.resolve()) for path in reported)
    assert unrelated.resolve() not in reported
    journal = json.loads((record.output_dir / 'eval.outputs.json').read_text(encoding='utf-8'))
    assert journal['status'] == 'generated' and len(journal['attempts']) == 8
    assert all(item['status'] == 'generated' for item in journal['attempts'])
    manifest = json.loads(next(record.sample_dir.rglob('manifest.json')).read_text(encoding='utf-8'))
    assert manifest['counts']['generated'] == 8
    assert (record.output_dir / 'artifacts.json').is_file()
    assert all(path.read_bytes() != b'WAV' for path in record.output_dir.rglob('*.wav'))
    assert unrelated.read_bytes() == b'WAV'
    assert config.eval.audio_output == requested and not config.eval._output_bound
    assert config.to_dict() == before


@pytest.mark.parametrize(('kind', 'fail_run', 'expected_status'), [
    ('malformed', True, 'failed'),
    ('truncated', True, 'failed'),
    ('truncated', False, 'completed'),
    ('silent', True, 'failed'),
    ('silent', False, 'completed'),
])
def test_manager_checks_bound_run_audio(tmp_path, monkeypatch, kind, fail_run, expected_status):
    config = _quality_config(tmp_path, suite=False, fail_run=fail_run)
    before = deepcopy(config.to_dict())
    outputs = []

    def render(managed, mapped, *, run_dir=None):
        output = mapped.eval.audio_output / 'bad.wav'
        output.parent.mkdir(parents=True, exist_ok=True)
        if kind == 'malformed':
            _quality_wav(output.parent / 'good.wav')
            output.write_bytes(b'WAV')
        else:
            _quality_wav(output, silent=kind == 'silent')
            if kind == 'truncated':
                output.write_bytes(output.read_bytes()[:44])
        outputs.append(output)

    manager = _quality_manager(tmp_path, monkeypatch, render)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final['status'] == expected_status, final.get('error')
    assert outputs == [record.sample_dir / 'inference' / 'bad.wav']
    assert outputs[0].is_file()
    journal = json.loads((record.output_dir / 'eval.outputs.json').read_text(encoding='utf-8'))
    assert journal['status'] == 'generated'
    assert [item['status'] for item in journal['attempts']] == ['generated']
    report_path = record.output_dir / 'audio.validation.json'
    if kind == 'malformed':
        assert (outputs[0].parent / 'good.wav').is_file()
        if report_path.is_file():
            assert not json.loads(report_path.read_text(encoding='utf-8'))['ok']
        else:
            assert any(
                'inspect_audio_paths' in (event.get('payload') or {}).get('traceback', '')
                for event in manager.get_events(record.run_id)
            )
    else:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        assert report['roots'] == [str(record.output_dir.resolve())]
        assert not report['ok']
        item = next(item for item in report['audio'] if item['path'] == str(outputs[0].resolve()))
        assert not item['ok'] and 'audio is silent' in item['issues']
        if fail_run:
            assert final['error'] == 'Sampling completed without a valid, non-silent audio artifact.'
        else:
            assert final['error'] is None
        if kind == 'truncated':
            with wave.open(str(outputs[0]), 'rb') as handle:
                assert handle.getnframes() > 0
                assert handle.readframes(handle.getnframes()) == b''
    assert config.eval.audio_output == Path('inference') and not config.eval._output_bound
    assert config.to_dict() == before


@pytest.mark.parametrize('silent', [False, True])
def test_manager_legacy_external_audio_is_still_validated(tmp_path, monkeypatch, silent):
    config = _quality_config(tmp_path, suite=False)
    external = tmp_path / 'external' / 'result.wav'
    config.eval.output_policy = 'legacy_explicit'
    config.eval.audio_output = external
    before = deepcopy(config.to_dict())

    def render(managed, mapped, *, run_dir=None):
        assert mapped.eval.audio_output == external
        _quality_wav(external, silent=silent)

    manager = _quality_manager(tmp_path, monkeypatch, render)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final['status'] == ('failed' if silent else 'completed'), final.get('error')
    report = json.loads((record.output_dir / 'audio.validation.json').read_text(encoding='utf-8'))
    assert report['roots'] == [str(record.output_dir.resolve()), str(external.resolve())]
    item = next(item for item in report['audio'] if item['path'] == str(external.resolve()))
    assert report['ok'] == item['ok'] == (not silent)
    if silent:
        assert 'audio is silent' in item['issues']
    assert external.is_file()
    assert config.to_dict() == before


def test_manager_runs_standalone_suite_inside_owned_run(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    if torch.cuda.is_initialized():
        pytest.skip('CPU test requires an uninitialized CUDA runtime')
    from arrietty.training.runtime import TrainerManager

    config = _config(tmp_path)
    original = deepcopy(config.to_dict())
    seen = []
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', _scalar(seen))
    monkeypatch.setenv('ARRIETTY_BACKEND_WORKER', '1')
    monkeypatch.setattr('arrietty.training.runtime.validate_vendor_repo', lambda *_: None)
    monkeypatch.setattr('arrietty.adapter_quality.inspect_adapter_tree', lambda *_a, **_k: {'ok': True})
    monkeypatch.setattr('arrietty.provenance.write_provenance', lambda *_a, **_k: None)
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager, '_ensure_checkpoints', lambda *_: None)
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final['status'] == 'completed', final.get('error')
    assert len(seen) == 8
    data = json.loads(next(record.sample_dir.rglob('manifest.json')).read_text(encoding='utf-8'))
    assert data['counts']['generated'] == 8
    assert all(item[1].is_relative_to(record.output_dir) for item in seen)
    assert config.to_dict() == original
    assert (record.output_dir / 'artifacts.json').is_file()


def test_yue2_pair_and_base_keep_cfg_separate_from_adapter_scales(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    if torch.cuda.is_initialized():
        pytest.skip('CPU test requires an uninitialized CUDA runtime')
    suite = {'version': 1, 'suite_id': 'pair', 'cases': [
        {'id': 'song', 'style_prompt': 'bright', 'lyrics': 'words', 'seeds': [31],
         'duration_seconds': 8, 'steps': 12, 'cfg_strength': 3.5},
    ]}
    config = RunConfig.from_dict({
        'project_name': 'pair', 'output_dir': str(tmp_path / 'runs'), 'run_mode': 'generate',
        'trainer': {'backend': 'yue2', 'model_variant': 'YuE2-3B', 'device': 'cpu',
                    'vendor_repo': str(tmp_path / 'vendor'), 'checkpoints_dir': str(tmp_path / 'models')},
        'yue2': {'ar_scale': 0.4, 'nar_scale': 0.6, 'nar_companion': 'mothersuperior-v4'},
        'eval': {'ar_adapter_path': str(tmp_path / 'ar'), 'nar_adapter_path': str(tmp_path / 'nar'),
                 'prompt_suite': suite, 'prompt_suite_base_dir': str(tmp_path), 'compare_base': True},
    }, base_dir=tmp_path)
    before = deepcopy(config.to_dict())
    managed = _managed(config, 'pair')
    seen = []
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', _scalar(seen))
    runtime_execute.execute_backend_run(managed, config)
    base, adapter = [item[0] for item in seen]
    assert base.yue2.generation_mode == 'base' and base.yue2.nar_companion == 'none'
    assert base.eval.adapter_path is base.eval.ar_adapter_path is base.eval.nar_adapter_path is None
    assert adapter.yue2.generation_mode == 'adapter' and adapter.eval.adapter_path is None
    assert adapter.eval.ar_adapter_path == tmp_path / 'ar' and adapter.eval.nar_adapter_path == tmp_path / 'nar'
    assert adapter.yue2.ar_scale == 0.4 and adapter.yue2.nar_scale == 0.6
    assert all(item.yue2.ode_steps == 12 and item.yue2.guidance_scale == 3.5 for item in (base, adapter))
    assert config.to_dict() == before


def test_late_invalid_mapped_case_precedes_manager_outputs_and_preparation(tmp_path, monkeypatch):
    from arrietty.training import runtime
    from arrietty.training.runtime import TrainerManager

    suite = {'version': 1, 'suite_id': 'late', 'cases': [
        {'id': 'a', 'style_prompt': 'valid', 'seeds': [1], 'cfg_strength': 2},
        {'id': 'z', 'style_prompt': 'invalid mapped CFG', 'seeds': [2], 'cfg_strength': 25},
    ]}
    config = RunConfig.from_dict({
        'project_name': 'invalid', 'output_dir': str(tmp_path / 'never-created'), 'run_mode': 'generate',
        'trainer': {'backend': 'yue2', 'model_variant': 'YuE2-3B', 'device': 'cpu',
                    'vendor_repo': str(tmp_path / 'vendor'), 'checkpoints_dir': str(tmp_path / 'models')},
        'eval': {'adapter_path': str(tmp_path / 'adapter'), 'prompt_suite': suite,
                 'prompt_suite_base_dir': str(tmp_path)},
    }, base_dir=tmp_path, validate=False)
    calls = []
    monkeypatch.setattr(runtime, '_installed_release_runtime', lambda: calls.append('prepare'))
    monkeypatch.setattr(runtime, 'execute_backend_run', lambda *_: calls.append('dispatch'))
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager, '_ensure_checkpoints', lambda *_: calls.append('model'))
    with pytest.raises(ConfigError, match='guidance'):
        manager.start_run(config)
    assert calls == [] and not config.output_dir.exists()


def test_final_builtin_sampling_preserves_reference_only_and_lyrics_only_cases(project_root, tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    if torch.cuda.is_initialized():
        pytest.skip('CPU test requires an uninitialized CUDA runtime')
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_templates import _template_graph

    graph = select_graph_sink(_template_graph(project_root, 'diffrhythm2'), 'trainer')
    config = compile_graph_spec(graph, project_root=project_root).config
    config.output_dir = tmp_path / 'runs'
    config.trainer.device = 'cpu'
    config.trainer.sample_every_n_epochs = 1
    manifest = tmp_path / 'training.csv'
    manifest.write_text('audio_path,caption,lyrics\nwrong.wav,wrong caption,wrong lyrics\n', encoding='utf-8')
    config.dataset.manifest_csv = manifest
    base = tmp_path / 'original-suite-base'
    reference = base / 'refs' / 'reference.wav'
    _wav(reference)
    config.eval.prompt_suite = PromptSuite.from_dict({'version': 1, 'suite_id': 'conditioning', 'cases': [
        {'id': 'lyrics-only', 'lyrics': 'actual lyrics', 'seeds': [3]},
        {'id': 'reference-only', 'reference_audio': 'refs/reference.wav', 'seeds': [4]},
    ]})
    config.eval.prompt_suite_base_dir = base
    config.eval.style_prompt = 'stale style'
    config.eval.lyrics = 'stale lyrics'
    config.eval.reference_audio = tmp_path / 'stale.wav'
    config.eval.compare_base = False
    config.eval.evaluate_saved_checkpoints = False
    config.eval.seeds_per_prompt = 8
    managed = _managed(config, 'final')
    (managed.record.output_dir / 'final_adapter').mkdir()
    before = deepcopy(config.to_dict())
    seen = []
    monkeypatch.setattr(runtime_execute, '_execute_single_generate_impl', _scalar(seen))
    runtime_execute._sample_after_training(managed, config)
    assert len(seen) == 2
    by_id = {item[0].eval.prompt_id: item[0].eval for item in seen}
    assert by_id['lyrics-only'].style_prompt == '' and by_id['lyrics-only'].lyrics == 'actual lyrics'
    assert by_id['lyrics-only'].reference_audio is None
    assert by_id['reference-only'].style_prompt == '' and by_id['reference-only'].lyrics == ''
    assert by_id['reference-only'].reference_audio == reference
    assert config.to_dict() == before
    assert json.loads(_manifests(managed)[0].read_text(encoding='utf-8'))['counts']['generated'] == 2
