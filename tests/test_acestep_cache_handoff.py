import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')

from arrietty.cache_integrity import canonical_bytes
from arrietty.training import acestep_cache_handoff as handoff_module
from arrietty.training.acestep_cache_handoff import (
    MAX_REQUEST_BYTES, MAX_SIDECAR_BYTES, create_session_handoff,
    inspect_session_handoff, open_session_handoff,
)
from arrietty.training.acestep_cache_pipeline import CacheValidationError, UnsafeCachePath
from arrietty.training.acestep_cache_session import SessionResult


try:
    from test_acestep_cache_session import scenario
except ModuleNotFoundError as exc:
    if exc.name != 'test_acestep_cache_session':
        raise
    spec = importlib.util.spec_from_file_location(
        '_session_handoff_fixture', Path(__file__).with_name('test_acestep_cache_session.py'))
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    scenario = fixture_module.scenario


ROOT = Path(__file__).resolve().parents[1]


def _paths(scenario, tmp_path, result):
    run = tmp_path / 'owned-run'
    run.mkdir(mode=0o700)
    request = run / 'request.json'
    request.write_bytes(json.dumps({'job': 'current', 'seed': 77}, indent=2).encode('utf-8'))
    return SimpleNamespace(result=result, run=run, cache=scenario.root, request=request,
                           path=run / 'result.json', tmp=tmp_path)


@pytest.fixture
def run_only(scenario, tmp_path):
    scenario.controls.missing_attention = 'text_encoder'
    result = scenario.run(scenario.session())
    assert result.status == 'run-only'
    assert result.store_result.decision == 'bypass'
    assert result._run_reader is not None
    assert not (result.generation_dir / 'manifest.json').exists()
    return _paths(scenario, tmp_path, result)


def _create(h, result=None, **overrides):
    kwargs = {'request_path': h.request, 'result_path': h.path,
              'run_root': h.run, 'cache_root': h.cache}
    kwargs.update(overrides)
    return create_session_handoff(h.result if result is None else result, **kwargs)


def _open(h, **overrides):
    path = overrides.pop('result_path', h.path)
    kwargs = {'request_path': h.request, 'run_root': h.run, 'cache_root': h.cache}
    kwargs.update(overrides)
    return open_session_handoff(path, **kwargs)


def _inspect(h, **overrides):
    path = overrides.pop('result_path', h.path)
    kwargs = {'request_path': h.request, 'run_root': h.run, 'cache_root': h.cache}
    kwargs.update(overrides)
    return inspect_session_handoff(path, **kwargs)


def _child(h):
    line = ('print(json.dumps([r.status, [r.read_sample(i)[' + repr('metadata') + ']['
            + repr('caption') + '] for i in range(len(r))]]))')
    code = chr(10).join([
        'import json, sys',
        'from pathlib import Path',
        'from arrietty.training.acestep_cache_handoff import open_session_handoff',
        'path, request, run, cache = map(Path, sys.argv[1:])',
        'r = open_session_handoff(path, request_path=request, run_root=run, cache_root=cache)',
        line,
    ])
    env = os.environ.copy()
    pythonpath = [str(ROOT / 'src')]
    if env.get('PYTHONPATH'):
        pythonpath.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    completed = subprocess.run(
        [sys.executable, '-c', code, str(h.path), str(h.request), str(h.run), str(h.cache)],
        check=True, capture_output=True, text=True, timeout=90, env=env)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _inspect_child(h):
    code = '''
import importlib.abc
import json
import sys
from pathlib import Path

class BlockTorch(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.', 1)[0] in ('torch', 'torchaudio'):
            self.attempts.append(fullname)
            raise AssertionError('forbidden import: ' + fullname)
        return None

assert not any(name.split('.', 1)[0] in ('torch', 'torchaudio') for name in sys.modules)
blocker = BlockTorch()
sys.meta_path.insert(0, blocker)
from arrietty.training.acestep_cache_handoff import inspect_session_handoff
path, request, run, cache = map(Path, sys.argv[1:])
info = inspect_session_handoff(path, request_path=request, run_root=run, cache_root=cache)
assert not hasattr(info, 'read_sample')
assert not blocker.attempts
assert not any(name.split('.', 1)[0] in ('torch', 'torchaudio') for name in sys.modules)
print(json.dumps({'status': info.status, 'output_dir': str(info.output_dir),
                  'num_samples': info.num_samples}))
'''
    env = os.environ.copy()
    pythonpath = [str(ROOT / 'src')]
    if env.get('PYTHONPATH'):
        pythonpath.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    completed = subprocess.run(
        [sys.executable, '-c', code, str(h.path), str(h.request), str(h.run), str(h.cache)],
        capture_output=True, text=True, timeout=90, env=env)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_genuine_run_only_cross_process_and_order(run_only):
    h = run_only
    before = {p.name for p in h.result.output_dir.iterdir()}
    doc = _create(h)
    assert doc['status'] == 'run-only'
    assert doc['output_dir'] == str(h.result.output_dir)
    assert doc['samples'] == [p.name for p in h.result.sample_paths]
    assert [r['sha256'] for r in doc['records']] == [s.sha256 for s in h.result._run_reader.snapshots]
    assert [r['bytes'] for r in doc['records']] == [s.bytes for s in h.result._run_reader.snapshots]
    assert doc['binding']['marker_sha256'] == h.result._run_reader.marker_sha256
    assert {p.name for p in h.result.output_dir.iterdir()} == before
    inspection = _inspect(h)
    assert inspection.status == 'run-only' and inspection.output_dir == h.result.output_dir
    assert inspection.num_samples == 2 and not hasattr(inspection, 'read_sample')
    assert _inspect_child(h) == {'status': 'run-only', 'output_dir': str(h.result.output_dir),
                                 'num_samples': 2}
    reader = _open(h)
    assert reader.status == 'run-only' and len(reader) == 2
    assert not hasattr(reader, 'storage_hit')
    assert [reader.read_sample(i)['metadata']['caption'] for i in range(len(reader))] == ['first', 'second']
    for index in (-1, True, 2):
        with pytest.raises(IndexError):
            reader.read_sample(index)
    assert _child(h) == ['run-only', ['first', 'second']]


def test_published_handoff_uses_manifest_and_cross_process(scenario, tmp_path):
    result = scenario.run(scenario.session())
    if result.status != 'published':
        execution = result.evidence.execution
        if execution.device_fingerprint is None or execution.math_policy is None:
            pytest.skip('CPU fingerprint or deterministic math readback is unavailable')
        pytest.fail('unexpected run-only result: ' + repr(result.diagnostics))
    assert result.store_result.decision == 'published'
    h = _paths(scenario, tmp_path, result)
    before = {p.name for p in result.output_dir.iterdir()}
    doc = _create(h)
    manifest = result.output_dir / 'manifest.json'
    original = manifest.read_bytes()
    assert doc['binding'] == {'manifest_sha256': hashlib.sha256(original).hexdigest()}
    assert {p.name for p in result.output_dir.iterdir()} == before
    inspection = _inspect(h)
    assert inspection.status == 'published' and inspection.output_dir == result.output_dir
    assert inspection.num_samples == 2 and not hasattr(inspection, 'read_sample')
    assert _inspect_child(h) == {'status': 'published', 'output_dir': str(result.output_dir),
                                 'num_samples': 2}
    reader = _open(h)
    assert reader.status == 'published' and len(reader) == 2
    assert [reader.read_sample(i)['metadata']['caption'] for i in range(2)] == ['first', 'second']
    assert _child(h) == ['published', ['first', 'second']]
    manifest.write_bytes(original + b' ')
    with pytest.raises((CacheValidationError, OSError)):
        _inspect(h)
    with pytest.raises((CacheValidationError, OSError)):
        _open(h)
    with pytest.raises((CacheValidationError, OSError)):
        reader.read_sample(0)


def test_run_only_mutations_before_and_after_open_are_rejected(run_only):
    h = run_only
    _create(h)
    reader = _open(h)
    payload = h.result.sample_paths[0]
    original = payload.read_bytes()
    marker = h.result.output_dir / 'run-only.json'
    marker_raw = marker.read_bytes()

    def rejected():
        with pytest.raises((CacheValidationError, OSError)):
            _inspect(h)
        with pytest.raises((CacheValidationError, OSError)):
            _open(h)
        with pytest.raises((CacheValidationError, OSError)):
            reader.read_sample(0)

    payload.write_bytes(original + b'changed')
    rejected()
    payload.write_bytes(original)
    marker.write_bytes(marker_raw + b'changed')
    rejected()
    marker.write_bytes(marker_raw)
    extra = h.result.output_dir / 'extra.pt'
    extra.write_bytes(b'extra')
    rejected()
    extra.unlink()
    temporary = h.run / 'temporarily-missing.pt'
    payload.rename(temporary)
    rejected()
    temporary.rename(payload)
    foreign = h.run / 'foreign.pt'
    foreign.write_bytes(original)
    payload.unlink()
    payload.symlink_to(foreign)
    rejected()
    payload.unlink()
    payload.write_bytes(original)
    sidecar = h.path.read_bytes()
    h.path.write_bytes(sidecar + b' ')
    rejected()
    h.path.write_bytes(sidecar)
    assert reader.read_sample(0)['metadata']['caption'] == 'first'


def test_inspection_never_decodes_but_full_reader_loads_tensors(run_only, monkeypatch):
    h = run_only
    _create(h)

    def forbidden(*_args, **_kwargs):
        pytest.fail('byte inspection attempted to decode a Torch payload')

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'load', forbidden)
        inspection = _inspect(h)
    assert inspection.num_samples == 2 and not hasattr(inspection, 'read_sample')

    calls = []
    original = torch.load

    def tracked(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'load', tracked)
        reader = _open(h)
        value = reader.read_sample(0)
    assert isinstance(value['target_latents'], torch.Tensor)
    assert len(calls) >= inspection.num_samples + 1
    assert all(call.get('weights_only') is True and call.get('map_location') == 'cpu'
               for call in calls)


def test_inspection_streams_payloads_in_bounded_reads(run_only, monkeypatch):
    h = run_only
    _create(h)
    payloads = set(h.result.sample_paths)
    original = handoff_module._open_regular
    reads = []

    class BoundedHandle:
        def __init__(self, handle, path):
            self.handle = handle
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()

        def close(self):
            self.handle.close()

        def fileno(self):
            return self.handle.fileno()

        def seek(self, *args):
            return self.handle.seek(*args)

        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024
            reads.append(self.path)
            return self.handle.read(size)

    def tracked(path):
        handle, before = original(path)
        path = Path(path)
        if path in payloads:
            handle = BoundedHandle(handle, path)
        return handle, before

    monkeypatch.setattr(handoff_module, '_open_regular', tracked)
    assert _inspect(h).num_samples == len(payloads)
    assert set(reads) == payloads


def test_changed_valid_run_only_bytes_are_not_resnapshotted(run_only):
    h = run_only
    payload = h.result.sample_paths[0]
    value = h.result.read_sample(0)
    value['metadata']['caption'] = 'changed but structurally valid'
    torch.save(value, payload)
    assert hashlib.sha256(payload.read_bytes()).hexdigest() != h.result._run_reader.snapshots[0].sha256
    with pytest.raises(CacheValidationError):
        _create(h)
    assert not h.path.exists()


def test_all_actual_result_samples_are_read_before_write(run_only, monkeypatch):
    seen = []
    original = SessionResult.read_sample

    def checked(self, index):
        seen.append(index)
        return original(self, index)

    monkeypatch.setattr(SessionResult, 'read_sample', checked)
    _create(run_only)
    assert seen == [0, 1]


def test_control_signal_propagates_without_cleanup(run_only, monkeypatch):
    signal = KeyboardInterrupt('stop handoff')
    original = SessionResult.read_sample

    def interrupted(self, index):
        if index == 1:
            raise signal
        return original(self, index)

    monkeypatch.setattr(SessionResult, 'read_sample', interrupted)
    with pytest.raises(KeyboardInterrupt) as caught:
        _create(run_only)
    assert caught.value is signal
    assert not run_only.path.exists()
    assert all(path.is_file() for path in run_only.result.sample_paths)
    assert (run_only.result.output_dir / 'run-only.json').is_file()


def test_exclusive_write_and_raw_request_binding(run_only):
    h = run_only
    raw_request = h.request.read_bytes()
    doc = _create(h)
    sidecar = h.path.read_bytes()
    assert doc['request']['sha256'] == hashlib.sha256(raw_request).hexdigest()
    assert doc['request']['canonical_sha256'] == hashlib.sha256(
        canonical_bytes(json.loads(raw_request.decode('utf-8')))).hexdigest()
    with pytest.raises(FileExistsError):
        _create(h)
    assert h.path.read_bytes() == sidecar
    reader = _open(h)
    h.request.write_bytes(raw_request + b' ')
    assert hashlib.sha256(canonical_bytes(json.loads(h.request.read_text()))).hexdigest() == (
        doc['request']['canonical_sha256'])
    with pytest.raises(CacheValidationError):
        _inspect(h)
    with pytest.raises(CacheValidationError):
        _open(h)
    with pytest.raises(CacheValidationError):
        reader.read_sample(0)
    h.request.write_bytes(raw_request)
    other = h.run / 'other-request.json'
    other.write_bytes(raw_request)
    with pytest.raises(CacheValidationError):
        _open(h, request_path=other)


def test_strict_sidecar_json_and_bad_records(run_only):
    h = run_only
    doc = _create(h)
    q = bytes([34])
    duplicate = b'{' + q + b'x' + q + b':1,' + q + b'x' + q + b':2}'
    bad_json = [duplicate, b'NaN', b'1e999', bytes([255]), b'not-json',
                json.dumps(doc, indent=2).encode('utf-8'), b' ' * (MAX_SIDECAR_BYTES + 1)]
    for raw in bad_json:
        h.path.write_bytes(raw)
        with pytest.raises(CacheValidationError):
            _inspect(h)
        with pytest.raises(CacheValidationError):
            _open(h)

    bad_docs = []
    for key, value in (('version', 2), ('version', True), ('status', 'hit'),
                       ('num_samples', True), ('num_samples', 1),
                       ('run_root', str(h.run.parent)), ('unexpected', 0)):
        item = copy.deepcopy(doc)
        item[key] = value
        bad_docs.append(item)
    for key, value in (('bytes', True), ('bytes', 0), ('sha256', '0' * 64),
                       ('target_dtype', 'torch.float64'), ('context_dtype', 'torch.float16')):
        item = copy.deepcopy(doc)
        item['records'][0][key] = value
        bad_docs.append(item)
    item = copy.deepcopy(doc)
    item['records'][0]['extra'] = 1
    bad_docs.append(item)
    item = copy.deepcopy(doc)
    del item['records'][0]['bytes']
    bad_docs.append(item)
    item = copy.deepcopy(doc)
    item['samples'][0] = '../escape.pt'
    item['records'][0]['name'] = '../escape.pt'
    bad_docs.append(item)
    item = copy.deepcopy(doc)
    item['samples'][1] = item['samples'][0]
    item['records'][1]['name'] = item['samples'][0]
    bad_docs.append(item)
    item = copy.deepcopy(doc)
    item['samples'].reverse()
    item['records'].reverse()
    bad_docs.append(item)
    item = copy.deepcopy(doc)
    item['request']['sha256'] = '0' * 64
    bad_docs.append(item)
    item = copy.deepcopy(doc)
    item['binding']['marker_sha256'] = '0' * 64
    bad_docs.append(item)
    for item in bad_docs:
        h.path.write_bytes(canonical_bytes(item))
        with pytest.raises((CacheValidationError, OSError)):
            _open(h)


def test_request_is_bounded_strict_json_before_write(run_only):
    h = run_only
    q = bytes([34])
    duplicate = b'{' + q + b'x' + q + b':1,' + q + b'x' + q + b':2}'
    for raw in (duplicate, b'NaN', b'1e999', bytes([255]), b' ' * (MAX_REQUEST_BYTES + 1)):
        h.request.write_bytes(raw)
        with pytest.raises(CacheValidationError):
            _create(h)
        assert not h.path.exists()


def test_schema_is_checked_even_if_owner_rewrites_payload_hash(run_only):
    h = run_only
    doc = _create(h)
    payload = h.result.sample_paths[0]
    value = h.result.read_sample(0)
    context = value['context_latents']
    value['context_latents'] = torch.zeros(context.shape[0], 127, dtype=context.dtype)
    torch.save(value, payload)
    raw = payload.read_bytes()
    doc['records'][0]['sha256'] = hashlib.sha256(raw).hexdigest()
    doc['records'][0]['bytes'] = len(raw)
    h.path.write_bytes(canonical_bytes(doc))
    # Byte inspection deliberately does not establish tensor/schema validity.
    inspection = _inspect(h)
    assert inspection.output_dir == h.result.output_dir
    assert not hasattr(inspection, 'read_sample')
    with pytest.raises(CacheValidationError, match='context_latents'):
        _open(h)


def test_path_scope_symlinks_and_result_status(run_only):
    h = run_only
    outside = h.tmp / 'outside-request.json'
    outside.write_bytes(h.request.read_bytes())
    with pytest.raises(UnsafeCachePath):
        _create(h, request_path=outside)
    with pytest.raises(UnsafeCachePath):
        _create(h, result_path=h.tmp / 'outside-result.json')
    with pytest.raises(UnsafeCachePath):
        _create(h, result_path=h.run / '..' / 'escape.json')
    link = h.run / 'request-link.json'
    link.symlink_to(h.request)
    with pytest.raises(UnsafeCachePath):
        _create(h, request_path=link)
    redirect = h.run / 'redirect'
    redirect.symlink_to(h.tmp, target_is_directory=True)
    with pytest.raises(UnsafeCachePath):
        _create(h, result_path=redirect / 'result.json')
    alias = h.tmp / 'run-alias'
    alias.symlink_to(h.run, target_is_directory=True)
    with pytest.raises(UnsafeCachePath):
        _create(h, run_root=alias, request_path=alias / 'request.json', result_path=alias / 'result.json')
    other_cache = h.tmp / 'other-cache'
    other_cache.mkdir()
    with pytest.raises(UnsafeCachePath):
        _create(h, cache_root=other_cache)
    generation = h.run / ('gen-' + 'a' * 32)
    generation.mkdir()
    with pytest.raises(UnsafeCachePath):
        _create(h, result_path=generation / 'result.json')
    with pytest.raises(UnsafeCachePath):
        _create(h, run_root=h.tmp, result_path=h.result.output_dir / 'result.json')
    promoted = replace(h.result, status='published', output_dir=h.result.generation_dir,
                       sample_paths=tuple(h.result.generation_dir / p.name for p in h.result.sample_paths))
    with pytest.raises(CacheValidationError):
        _create(h, result=promoted)
    other_output = h.cache / ('run-only-' + '0' * 32)
    other_output.mkdir()
    forged = replace(h.result, output_dir=other_output,
                     sample_paths=tuple(other_output / p.name for p in h.result.sample_paths))
    with pytest.raises(CacheValidationError):
        _create(h, result=forged)
    output = h.result.output_dir
    relocated = h.tmp / 'relocated-payload'
    output.rename(relocated)
    output.symlink_to(relocated, target_is_directory=True)
    with pytest.raises(UnsafeCachePath):
        _create(h)
    assert not h.path.exists()


def test_forged_sidecar_cannot_direct_reads_outside_roots(run_only, monkeypatch):
    h = run_only
    doc = _create(h)
    outside = h.tmp / 'outside' / h.result.output_dir.name
    outside.mkdir(parents=True)
    doc['output_dir'] = str(outside)
    h.path.write_bytes(canonical_bytes(doc))
    opened = []
    original = handoff_module._open_regular

    def tracked(path):
        opened.append(Path(path))
        return original(path)

    monkeypatch.setattr(handoff_module, '_open_regular', tracked)
    with pytest.raises(UnsafeCachePath):
        _inspect(h)
    with pytest.raises(UnsafeCachePath):
        _open(h)
    assert all(path != outside and outside not in path.parents for path in opened)


def test_output_can_be_under_owned_run_instead_of_cache_root(run_only):
    h = run_only
    other_cache = h.tmp / 'independent-cache'
    other_cache.mkdir()
    doc = _create(h, run_root=h.tmp, cache_root=other_cache)
    reader = _open(h, run_root=h.tmp, cache_root=other_cache)
    assert doc['output_dir'] == str(h.result.output_dir)
    assert reader.read_sample(1)['metadata']['caption'] == 'second'
    with pytest.raises(CacheValidationError):
        _open(h, run_root=h.run, cache_root=other_cache)
