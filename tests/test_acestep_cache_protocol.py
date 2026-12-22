import copy
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')

from arrietty.acestep_paths import acestep_effective_tensor_cache_root
from arrietty.acestep_runner import build_preprocess_command
from arrietty.cache_integrity import canonical_bytes
from arrietty.config import RunConfig
from arrietty.training import acestep as host, acestep_train as wrapper, acestep_cache_session as session_module
from arrietty.training import acestep_cache_handoff as handoff_module
from arrietty.training import acestep_cache_protocol as protocol_module
from arrietty.training.acestep_cache_pipeline import CacheValidationError, UnsafeCachePath
from arrietty.training.acestep_cache_protocol import create_host_request, load_host_request
from arrietty.training.runtime_state import ManagedRun, RunRecord

try:
    from test_acestep_cache_session import scenario
except ModuleNotFoundError as exc:
    if exc.name != 'test_acestep_cache_session':
        raise
    spec = importlib.util.spec_from_file_location('_session_protocol_fixture', Path(__file__).with_name('test_acestep_cache_session.py'))
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    scenario = fixture_module.scenario

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor' / 'ACE-Step-1.5'


def _configured(tmp_path, scenario, name='one'):
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['id', 'audio_path', 'caption', 'lyrics'])
        writer.writeheader()
        for index, audio in enumerate(scenario.audio):
            writer.writerow({'id': str(index), 'audio_path': str(audio),
                             'caption': ['first', 'second'][index], 'lyrics': '[Instrumental]'})
    run = tmp_path / 'owned-runs' / name
    run.mkdir(parents=True)
    config = RunConfig.from_dict({
        'project_name': 'protocol-test', 'output_dir': str(tmp_path / 'owned-runs'),
        'dataset': {'manifest_csv': str(manifest), 'max_duration': 0.002},
        'trainer': {'backend': 'acestep', 'vendor_repo': str(VENDOR),
                    'checkpoints_dir': str(scenario.checkpoints), 'model_variant': 'base',
                    'device': 'cpu', 'precision': 'fp32', 'num_workers': 0,
                    'quantization_mode': 'none', 'precompute_vae_latents': True,
                    'precompute_conditioning_embeddings': False, 'precompute_reuse': True,
                    'precompute_rebuild': False, 'precompute_cache_dir': str(tmp_path / 'cache')},
    })
    record = RunRecord(run_id=name, project_name='protocol-test', model_variant='base',
                       config_path=run / 'config.toml', output_dir=run, sample_dir=run / 'samples',
                       dataset_json=run / 'dataset.json', tensor_dir=run / 'tensors')
    return config, ManagedRun(record)


def _bridge(monkeypatch, calls, observations, after=None):
    # The bridge replaces process creation only. Preprocessing enters the real
    # wrapper and vendor CLI; training exercises the wrapper's actual setup and
    # the vendor dataset factory without starting a neural training job.
    def invoke(managed, command, *, cwd, env_root):
        calls.append(list(command))
        args, vendor_args = wrapper._wrapper_parser().parse_known_args(command[3:])
        if '--preprocess' in vendor_args:
            with monkeypatch.context() as patch:
                patch.setattr(sys, 'argv', ['ace-train', *command[3:]])
                # The scenario supplies synthetic neural constructors.
                patch.setattr(wrapper, '_install_transformers_meta_compat', lambda: None)
                code = wrapper.main()
            if code != 0:
                raise RuntimeError('preprocessing wrapper exited with code ' + str(code))
            if after is not None:
                after(managed, args)
        elif args.arrietty_cache_request is not None:
            request = wrapper._request_from_args(args)
            reader, restore = wrapper._prepare_handoff_training(request, args, vendor_args)
            try:
                from acestep.training import data_module
                dataset = data_module.PreprocessedTensorDataset(str(managed.record.tensor_dir))
                rows = [dataset[index] for index in range(len(dataset))]
                observations.append((request, reader, dataset, rows))
            finally:
                restore()
    monkeypatch.setattr(host, 'run_subprocess', invoke)


def test_actual_fresh_session_handoff_and_forwarding(scenario, tmp_path, monkeypatch, capsys):
    calls, observations = [], []
    _bridge(monkeypatch, calls, observations)
    config, managed = _configured(tmp_path, scenario)
    host.execute_acestep_training(managed, config)
    first = managed.record.tensor_dir
    root = Path(acestep_effective_tensor_cache_root(config.trainer.precompute_cache_dir, 'base')).absolute()
    assert len(calls) == 2 and len(observations) == 1
    request, reader, dataset, rows = observations[0]
    assert request.paths.run_root == managed.record.output_dir
    assert request.paths.cache_root == root and first.parent == root
    assert reader.status == 'run-only' and first.name.startswith('run-only-')
    assert len(dataset) == 2 and {row['metadata']['caption'] for row in rows} == {'first', 'second'}
    assert all(isinstance(row['target_latents'], torch.Tensor) for row in rows)
    assert 'Output:    ' + str(first) in capsys.readouterr().out
    assert not list(root.glob('gen-*/manifest.json'))
    assert json.loads((first / 'run-only.json').read_text())['reusable'] is False
    assert request.paths.result_path.parent != first

    config2, managed2 = _configured(tmp_path, scenario, 'two')
    host.execute_acestep_training(managed2, config2)
    assert len(calls) == 4 and len(observations) == 2
    assert managed2.record.tensor_dir != first
    assert observations[1][0].nonce != request.nonce
    assert observations[1][1].status == 'run-only'
    assert not list(root.glob('gen-*/manifest.json'))


def test_host_uses_byte_inspection_when_torch_is_blocked(scenario, tmp_path, monkeypatch):
    calls, observations = [], []
    _bridge(monkeypatch, calls, observations)
    config, managed = _configured(tmp_path, scenario)
    host.execute_acestep_training(managed, config)
    assert len(calls) == 2 and len(observations) == 1
    request, _reader, _dataset, rows = observations[0]
    assert isinstance(rows[0]['target_latents'], torch.Tensor)

    # Replay the genuine backend-produced handoff in a fresh host process.
    # The staged modules form an unapplied overlay over the committed A1 module.
    code = '''
import importlib.abc
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

class BlockTorch(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.', 1)[0] in ('torch', 'torchaudio'):
            self.attempts.append(fullname)
            raise AssertionError('host attempted forbidden import: ' + fullname)
        return None

assert not any(name.split('.', 1)[0] in ('torch', 'torchaudio') for name in sys.modules)
blocker = BlockTorch()
sys.meta_path.insert(0, blocker)
host_file, protocol_file, handoff_file, request_path, result_path, run_root, cache_root, output = (
    Path(value).resolve() for value in sys.argv[1:]
)
import arrietty
arrietty.__path__ = [str(host_file.parents[1]), str(protocol_file.parents[1]),
                     str(handoff_file.parents[1]), *arrietty.__path__]
import arrietty.training as training
training.__path__ = [str(handoff_file.parent), *training.__path__]
from arrietty.training import acestep_cache_handoff as handoff
assert Path(handoff.__file__).resolve() == handoff_file
training.__path__.insert(0, str(protocol_file.parent))
from arrietty.training import acestep_cache_protocol as protocol
assert Path(protocol.__file__).resolve() == protocol_file
training.__path__.insert(0, str(host_file.parent))
from arrietty.training import acestep as host
assert Path(host.__file__).resolve() == host_file
from arrietty.cache_integrity import canonical_bytes
from arrietty.training.acestep_cache_pipeline import CacheValidationError

paths = protocol.paths_from_values(request_path=request_path, result_path=result_path,
                                   run_root=run_root, cache_root=cache_root)
request = protocol.load_host_request(paths)
doc = json.loads(result_path.read_text(encoding='utf-8'))
assert doc['status'] == 'run-only'
inspection = host.inspect_current_handoff(request)
assert inspection.output_dir == output and inspection.status == 'run-only'
assert inspection.num_samples == len(doc['samples'])
assert not hasattr(inspection, 'read_sample')

# Exercise real host-request creation too, without replacing the genuine result.
spec = request.preprocess
scratch_run = run_root.parent / 'torch-free-request'
scratch_run.mkdir()
scratch_dataset = scratch_run / 'dataset.json'
scratch_dataset.write_bytes(b'{}')
scratch = protocol.create_host_request(
    run_root=scratch_run, cache_root=cache_root, dataset_json=scratch_dataset,
    audio_dir=spec.audio_dir, checkpoint_dir=spec.checkpoint_dir, variant=spec.variant,
    max_duration=spec.max_duration, device=spec.device, precision=spec.precision,
)
assert protocol.load_host_request(scratch.paths) == scratch

# Replace orchestration around the already-produced result, not inspection.
host.acestep_cache_requested = lambda _config: True
host._data_root = lambda *_args, **_kwargs: run_root
host._vendor_repo = lambda _config: run_root
host.acestep_effective_tensor_cache_root = lambda *_args: cache_root
host.resolve_acestep_variant = lambda variant: variant
host.create_host_request = lambda **_kwargs: request
host.build_dataset_json = lambda *_args: {'samples': [{}, {}]}
host.write_json = lambda *_args, **_kwargs: None
host.build_preprocess_command = lambda *_args, **_kwargs: ['preprocess']

def training_command(_config, *, run_dir, tensor_dir, handoff):
    assert run_dir == run_root and tensor_dir == output and handoff == request
    return ['train']

host.build_train_command = training_command
config = SimpleNamespace(
    trainer=SimpleNamespace(precompute_cache_dir=cache_root, model_variant=spec.variant,
                            checkpoints_dir=spec.checkpoint_dir, device=spec.device,
                            precision=spec.precision, precompute_reuse=spec.reuse,
                            precompute_rebuild=spec.rebuild),
    dataset=SimpleNamespace(audio_dir=spec.audio_dir, max_duration=spec.max_duration),
)

def execute_host(mutate=None, *, should_reject=False):
    record = SimpleNamespace(status='running', stage='created', output_dir=run_root,
                             dataset_json=Path(spec.dataset_json), tensor_dir=None,
                             latest_metrics={})
    managed = SimpleNamespace(record=record, stop_event=threading.Event())
    calls, events = [], []
    host.emit_run_event = lambda _managed, **kwargs: events.append(kwargs)

    def launch(_managed, command, *, cwd, env_root):
        calls.append(command[0])
        if command[0] == 'preprocess' and mutate is not None:
            mutate()

    host.run_subprocess = launch
    try:
        host.execute_acestep_training(managed, config)
    except (CacheValidationError, OSError, ValueError):
        if not should_reject:
            raise
        assert calls == ['preprocess']
        return
    assert not should_reject, 'invalid handoff was accepted'
    assert calls == ['preprocess', 'train'] and record.tensor_dir == output
    cache_events = [event for event in events if event['kind'] == 'cache']
    assert len(cache_events) == 1
    assert cache_events[0]['payload'] == {'path': str(output), 'status': 'run-only'}

execute_host()
payload = output / doc['samples'][0]
marker = output / 'run-only.json'
request_raw = request_path.read_bytes()
request_doc = json.loads(request_raw)
request_doc['preprocess']['variant'] += '-changed'
payload_raw = payload.read_bytes()
marker_raw = marker.read_bytes()
extra = output / 'unexpected.pt'
assert not extra.exists()

def flipped(raw):
    assert raw
    return bytes([raw[0] ^ 1]) + raw[1:]

cases = [
    ('request', request_path, canonical_bytes(request_doc), request_raw),
    ('payload', payload, flipped(payload_raw), payload_raw),
    ('marker', marker, flipped(marker_raw), marker_raw),
    ('extra', extra, b'extra', None),
]
rejected = []
for label, path, bad, original in cases:
    try:
        execute_host(lambda path=path, bad=bad: path.write_bytes(bad), should_reject=True)
    finally:
        if original is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(original)
    assert host.inspect_current_handoff(request).output_dir == output
    rejected.append(label)
assert not blocker.attempts
assert not any(name.split('.', 1)[0] in ('torch', 'torchaudio') for name in sys.modules)
print(json.dumps({'status': inspection.status, 'output_dir': str(output), 'rejected': rejected}))
'''
    env = os.environ.copy()
    pythonpath = [str(Path(module.__file__).resolve().parents[2])
                  for module in (host, protocol_module, handoff_module)]
    if env.get('PYTHONPATH'):
        pythonpath.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    completed = subprocess.run(
        [sys.executable, '-c', code, str(Path(host.__file__).resolve()),
         str(Path(protocol_module.__file__).resolve()), str(Path(handoff_module.__file__).resolve()),
         str(request.paths.request_path), str(request.paths.result_path),
         str(request.paths.run_root), str(request.paths.cache_root), str(managed.record.tensor_dir)],
        capture_output=True, text=True, timeout=90, env=env)
    assert completed.returncode == 0, completed.stdout + '\n' + completed.stderr
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == {
        'status': 'run-only', 'output_dir': str(managed.record.tensor_dir),
        'rejected': ['request', 'payload', 'marker', 'extra'],
    }


def test_checked_factory_rejects_wrong_directory_and_later_mutation(scenario, tmp_path, monkeypatch):
    calls, observations = [], []
    _bridge(monkeypatch, calls, observations)
    config, managed = _configured(tmp_path, scenario)
    host.execute_acestep_training(managed, config)
    args, vendor_args = wrapper._wrapper_parser().parse_known_args(calls[-1][3:])
    request = wrapper._request_from_args(args)
    reader, restore = wrapper._prepare_handoff_training(request, args, vendor_args)
    try:
        from acestep.training import data_module
        with pytest.raises(ValueError):
            data_module.PreprocessedTensorDataset(str(reader.output_dir.parent))
        dataset = data_module.PreprocessedTensorDataset(str(reader.output_dir))
        assert len(dataset) == 2 and dataset[0]['metadata']['caption'] in {'first', 'second'}
        document = json.loads(request.paths.result_path.read_text())
        payload = reader.output_dir / document['samples'][0]
        payload.write_bytes(payload.read_bytes() + b'changed')
        with pytest.raises((CacheValidationError, OSError)):
            dataset[0]
    finally:
        restore()


def test_uncached_mode_uses_neither_session_nor_math_policy(scenario, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('uncached preprocessing used the cache session or its math policy')
    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', forbidden)
    monkeypatch.setattr(session_module, 'deterministic_math_policy', forbidden)
    calls, observations = [], []
    _bridge(monkeypatch, calls, observations)
    config, managed = _configured(tmp_path, scenario)
    config.trainer.precompute_vae_latents = False
    before = torch.are_deterministic_algorithms_enabled()
    host.execute_acestep_training(managed, config)
    assert len(calls) == 2 and not observations
    assert not any(arg.startswith('--arrietty-') for command in calls for arg in command)
    assert list(managed.record.tensor_dir.glob('*.pt'))
    assert not list(managed.record.output_dir.glob('.acestep-handoff-*'))
    assert torch.are_deterministic_algorithms_enabled() == before


def test_explicit_uncached_sampling_hook_still_runs(scenario, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('explicit uncached sampling used a cache session')
    monkeypatch.setattr(session_module.AceStepCacheSession, 'run', forbidden)
    monkeypatch.setattr(session_module, 'deterministic_math_policy', forbidden)
    config, managed = _configured(tmp_path, scenario)
    config.trainer.precompute_vae_latents = False
    dataset = managed.record.output_dir / 'single.json'
    dataset.write_text(json.dumps({'samples': [{'audio_path': str(scenario.audio[0]),
                                                'caption': 'single', 'lyrics': '[Instrumental]'}]}))
    command = build_preprocess_command(config, run_dir=managed.record.output_dir,
                                       dataset_json=dataset, tensor_dir=managed.record.tensor_dir)
    command[7:7] = ['--arrietty-preprocess-seed', '77', '--arrietty-vae-chunk-samples', '64',
                    '--arrietty-vae-overlap-samples', '16']
    before = torch.are_deterministic_algorithms_enabled()
    with monkeypatch.context() as patch:
        patch.setattr(
            scenario.producer, 'preprocess_audio_files',
            scenario.producer.preprocess_audio_files,
        )
        patch.setattr(sys, 'argv', ['ace-train', *command[3:]])
        patch.setattr(wrapper, '_install_transformers_meta_compat', lambda: None)
        assert wrapper.main() == 0
    assert '[ace-preprocess-vae]' in capsys.readouterr().out
    assert (managed.record.tensor_dir / 'song.pt').is_file()
    assert not list(managed.record.output_dir.glob('.acestep-handoff-*'))
    assert torch.are_deterministic_algorithms_enabled() == before


def test_request_is_strict_scoped_and_exclusively_allocated(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    dataset = run / 'dataset.json'
    dataset.write_text('{}')
    kwargs = dict(run_root=run, cache_root=tmp_path / 'cache', dataset_json=dataset,
                  audio_dir=None, checkpoint_dir=tmp_path / 'checkpoints', variant='base',
                  max_duration=1.0, device='cpu', precision='fp32')
    request = create_host_request(**kwargs)
    other = create_host_request(**kwargs)
    assert request.preprocess.reuse is True and request.preprocess.rebuild is False
    assert request.nonce != other.nonce and request.paths.result_path != other.paths.result_path
    assert not request.paths.result_path.exists()
    raw = request.paths.request_path.read_bytes()
    original = json.loads(raw)
    bad_docs = []
    for key, value in (('version', True), ('nonce', 'x' * 32), ('run_root', str(tmp_path)), ('extra', 1)):
        doc = copy.deepcopy(original)
        doc[key] = value
        bad_docs.append(doc)
    for key, value in (('device', None), ('max_duration', True), ('output_dir', str(run)),
                       ('dataset_json', str(run / '..' / 'outside.json')),
                       ('reuse', 1), ('rebuild', 'false')):
        doc = copy.deepcopy(original)
        doc['preprocess'][key] = value
        bad_docs.append(doc)
    for doc in bad_docs:
        request.paths.request_path.write_bytes(canonical_bytes(doc))
        with pytest.raises((CacheValidationError, UnsafeCachePath, ValueError, OSError)):
            load_host_request(request.paths)
    request.paths.request_path.write_bytes(b'{"version":1,"version":1}')
    with pytest.raises(CacheValidationError):
        load_host_request(request.paths)
    request.paths.request_path.write_bytes(raw)
    assert load_host_request(request.paths) == request


@pytest.mark.parametrize(('reuse', 'rebuild'), (
    (True, False), (False, False), (True, True), (False, True),
))
def test_host_binds_current_reuse_controls(scenario, tmp_path, monkeypatch, reuse, rebuild):
    config, managed = _configured(tmp_path, scenario)
    config.trainer.precompute_reuse = reuse
    config.trainer.precompute_rebuild = rebuild
    captured = []
    original = protocol_module.create_host_request

    def capture(**kwargs):
        request = original(**kwargs)
        captured.append((kwargs, request))
        return request

    def stop_before_preprocessing(*args, **kwargs):
        raise RuntimeError('stop before preprocessing')

    # Isolate request forwarding; this does not exercise cache activation or reuse.
    monkeypatch.setattr(host, 'acestep_cache_requested', lambda _config: True)
    monkeypatch.setattr(host, 'create_host_request', capture)
    monkeypatch.setattr(host, 'build_preprocess_command', lambda *args, **kwargs: ['preprocess'])
    monkeypatch.setattr(host, 'run_subprocess', stop_before_preprocessing)
    with pytest.raises(RuntimeError, match='stop before preprocessing'):
        host.execute_acestep_training(managed, config)

    assert len(captured) == 1
    kwargs, request = captured[0]
    assert kwargs['reuse'] is reuse and kwargs['rebuild'] is rebuild
    assert request.preprocess.reuse is reuse and request.preprocess.rebuild is rebuild
    assert load_host_request(request.paths) == request
    document = json.loads(request.paths.request_path.read_text(encoding='utf-8'))
    assert document['version'] == protocol_module.VERSION == 2
    assert document['preprocess']['reuse'] is reuse
    assert document['preprocess']['rebuild'] is rebuild
    assert not request.paths.result_path.exists()


def test_training_and_preprocessing_argv_mismatches_reject(scenario, tmp_path, monkeypatch):
    calls, observations = [], []
    _bridge(monkeypatch, calls, observations)
    config, managed = _configured(tmp_path, scenario)
    host.execute_acestep_training(managed, config)
    other_cache = tmp_path / 'other-cache'
    other_cache.mkdir()
    bad_commands = []
    for flag, value in (('--dataset-dir', str(tmp_path / 'wrong')),
                        ('--model-variant', 'other'), ('--arrietty-cache-root', str(other_cache))):
        command = calls[-1].copy()
        command[command.index(flag) + 1] = value
        bad_commands.append(command)
    command = calls[-1].copy()
    command.extend(['--dataset-dir', str(managed.record.tensor_dir)])
    bad_commands.append(command)
    command = calls[-1].copy()
    index = command.index('--arrietty-cache-result')
    del command[index:index + 2]
    bad_commands.append(command)
    command = calls[0].copy()
    command[command.index('--device') + 1] = 'cuda'
    bad_commands.append(command)
    from acestep.training import data_module
    original = data_module.PreprocessedTensorDataset
    for command in bad_commands:
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'argv', ['ace-train', *command[3:]])
            with pytest.raises((ValueError, CacheValidationError, UnsafeCachePath, OSError)):
                wrapper.main()
        assert data_module.PreprocessedTensorDataset is original


@pytest.mark.parametrize('case', ['cancel-before', 'failed', 'missing'])
def test_no_training_after_cancel_failure_or_missing_handoff(scenario, tmp_path, monkeypatch, case):
    config, managed = _configured(tmp_path, scenario)
    calls = []
    def bridge(_managed, command, *, cwd, env_root):
        calls.append(command)
        if case == 'failed':
            raise RuntimeError('subprocess failed')
    monkeypatch.setattr(host, 'run_subprocess', bridge)
    if case == 'cancel-before':
        managed.stop_event.set()
        host.execute_acestep_training(managed, config)
        assert managed.record.status == managed.record.stage == 'cancelled'
        assert not calls
    else:
        with pytest.raises((RuntimeError, FileNotFoundError)):
            host.execute_acestep_training(managed, config)
        assert len(calls) == 1 and '--preprocess' in calls[0]


@pytest.mark.parametrize('case', ['cancel-after', 'missing', 'partial', 'outside', 'request'])
def test_no_training_after_real_preprocessing_is_cancelled_or_result_is_invalid(scenario, tmp_path, monkeypatch, case):
    config, managed = _configured(tmp_path, scenario)
    calls, observations = [], []
    def after(current, args):
        path = Path(args.arrietty_cache_result)
        if case == 'cancel-after':
            current.stop_event.set()
        elif case == 'missing':
            path.unlink()
        elif case == 'request':
            request = Path(args.arrietty_cache_request)
            request.write_bytes(request.read_bytes() + b' ')
        else:
            doc = json.loads(path.read_text())
            if case == 'partial':
                payload = Path(doc['output_dir']) / doc['samples'][0]
                payload.write_bytes(payload.read_bytes() + b'changed')
            else:
                doc['output_dir'] = str(tmp_path / 'outside' / Path(doc['output_dir']).name)
                path.write_bytes(canonical_bytes(doc))
    _bridge(monkeypatch, calls, observations, after=after)
    if case == 'cancel-after':
        host.execute_acestep_training(managed, config)
        assert managed.record.status == managed.record.stage == 'cancelled'
    else:
        with pytest.raises((CacheValidationError, UnsafeCachePath, OSError, ValueError)):
            host.execute_acestep_training(managed, config)
    assert len(calls) == 1 and '--preprocess' in calls[0]
    assert not observations
