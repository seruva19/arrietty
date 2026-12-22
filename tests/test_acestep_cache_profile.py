from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.training import acestep_cache_profile as profiles


def _write_record(path: Path, entries: list[str]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator=chr(10))
        writer.writerows((entry, '', '') for entry in entries)


def _make_dist(root: Path, name: str, version: str, with_script: bool = False) -> SimpleNamespace:
    package = name.replace('-', '_')
    info = root / (package + '-' + version + '.dist-info')
    code = root / package / '__init__.py'
    binary = root / package / 'payload.bin'
    code.parent.mkdir(parents=True, exist_ok=True)
    info.mkdir(parents=True)
    code.write_bytes(b'value = 1' + bytes([10]))
    binary.write_bytes(bytes([0, 255, 10, 128]) + name.encode('ascii'))
    metadata_file = info / 'METADATA'
    newline = chr(10)
    metadata_file.write_text(newline.join([
        'Metadata-Version: 2.1', 'Name: ' + name, 'Version: ' + version, '', '',
    ]), encoding='utf-8')
    record = info / 'RECORD'
    listed = [
        package + '/__init__.py', package + '/payload.bin',
        info.name + '/METADATA', info.name + '/RECORD',
    ]
    script = None
    if with_script:
        script = root.parents[2] / 'bin' / name
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_bytes(b'local script' + bytes([0, 1]))
        listed.append('../../../bin/' + name)
    _write_record(record, listed)
    return SimpleNamespace(name=name, version=version, info=info, code=code,
                           binary=binary, metadata=metadata_file, record=record,
                           listed=listed, script=script)


@pytest.fixture
def managed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    prefix = tmp_path / 'prefix'
    root = prefix / 'lib' / 'python' / 'site-packages'
    root.mkdir(parents=True)
    project = tmp_path / 'project'
    project.mkdir()
    producer = project / 'a_producer.py'
    helper = project / 'z_helper.py'
    producer.write_bytes(b'producer = 1' + bytes([10]))
    helper.write_bytes(b'helper = 2' + bytes([10]))
    first = _make_dist(root, 'managed-demo', '1.2.3', with_script=True)
    second = _make_dist(root, 'aux-demo', '4.5')
    infos = {first.name: first.info, second.name: second.info}

    def find(name: str):
        if name not in infos:
            raise importlib_metadata.PackageNotFoundError(name)
        return importlib_metadata.PathDistribution(infos[name])

    monkeypatch.setattr(sys, 'prefix', str(prefix))
    monkeypatch.setattr(profiles.metadata, 'distribution', find)
    names = ('profile_test_producer', 'profile_test_helper')
    modules = {
        names[0]: SimpleNamespace(__file__=str(producer), __spec__=SimpleNamespace(origin=str(producer))),
        names[1]: SimpleNamespace(__file__=str(helper), __spec__=SimpleNamespace(origin=str(helper))),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    def capture(**overrides):
        arguments = {
            'source_files': (producer, helper),
            'dependency_names': ('managed-demo', 'aux-demo'),
            'module_origins': {names[0]: producer, names[1]: helper},
        }
        arguments.update(overrides)
        return profiles.capture_managed_profile(**arguments)

    return SimpleNamespace(prefix=prefix, root=root, producer=producer, helper=helper,
                           first=first, second=second, names=names, modules=modules,
                           find=find, capture=capture)


def _file_record(records, path: Path):
    return next(record for record in records if record['path'] == str(path.resolve()))


def test_stable_complete_profile_and_detached_document(managed: SimpleNamespace) -> None:
    watched = [managed.producer, managed.helper, managed.first.code, managed.first.binary,
               managed.first.metadata, managed.first.record, managed.first.script,
               managed.second.code, managed.second.binary, managed.second.metadata,
               managed.second.record]
    original = {path: path.read_bytes() for path in watched}
    first = managed.capture()
    assert first.known, first.issues
    assert first.issues == ()
    assert first.identity is not None and len(first.identity) == 64
    int(first.identity, 16)
    again = managed.capture(
        source_files=(managed.helper, managed.producer),
        dependency_names=('AUX.DEMO', 'Managed_Demo'),
        module_origins={managed.names[1]: managed.helper, managed.names[0]: managed.producer},
    )
    assert again.known, again.issues
    assert again.identity == first.identity
    document = first.document
    assert document == json.loads(json.dumps(document))
    canonical = json.dumps(document, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False).encode('utf-8')
    assert hashlib.sha256(canonical).hexdigest() == first.identity
    assert document['kind'] == 'arrietty_acestep_managed_profile_v1'
    assert document['python']['implementation'] == sys.implementation.name
    assert document['python']['version'] == sys.version
    assert document['python']['cache_tag'] == sys.implementation.cache_tag
    assert document['python']['platform'] == sys.platform
    assert [item['name'] for item in document['dependencies']] == ['aux-demo', 'managed-demo']
    for path in (managed.producer, managed.helper):
        record = _file_record(document['sources'], path)
        assert record['sha256'] == hashlib.sha256(original[path]).hexdigest()
        assert record['size'] == len(original[path])
    dep = next(item for item in document['dependencies'] if item['name'] == 'managed-demo')
    for path in (managed.first.binary, managed.first.metadata, managed.first.record, managed.first.script):
        record = _file_record(dep['files'], path)
        assert record['sha256'] == hashlib.sha256(original[path]).hexdigest()
        assert record['size'] == len(original[path])
    assert any(item['listed'] == '../../../bin/managed-demo' for item in dep['files'])
    assert _file_record(document['modules'], managed.producer)['sha256'] == hashlib.sha256(
        original[managed.producer]
    ).hexdigest()
    document['sources'][0]['sha256'] = 'changed outside the result'
    assert first.document['sources'][0]['sha256'] != 'changed outside the result'
    with pytest.raises(FrozenInstanceError):
        first.known = False
    first.assert_unchanged()
    assert {path: path.read_bytes() for path in watched} == original


@pytest.mark.parametrize('which', ['source', 'binary'])
def test_same_size_byte_change_is_detected(managed: SimpleNamespace, which: str) -> None:
    before = managed.capture()
    assert before.known, before.issues
    target = managed.producer if which == 'source' else managed.first.binary
    old_stat = target.stat()
    data = target.read_bytes()
    changed = bytes([data[0] ^ 1]) + data[1:]
    target.write_bytes(changed)
    os.utime(target, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert len(changed) == len(data)
    after = managed.capture()
    assert after.known, after.issues
    assert after.identity != before.identity
    with pytest.raises(profiles.ManagedProfileChanged):
        before.assert_unchanged()


def test_new_mtime_alone_does_not_change_identity(managed: SimpleNamespace) -> None:
    before = managed.capture()
    assert before.known, before.issues
    info = managed.producer.stat()
    os.utime(managed.producer, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))
    after = managed.capture()
    assert after.known, after.issues
    assert after.identity == before.identity
    try:
        before.assert_unchanged()
    except profiles.ManagedProfileChanged:
        pass  # A conservative guard is also permitted.


def test_distribution_version_and_listing_changes(managed: SimpleNamespace) -> None:
    before = managed.capture()
    assert before.known, before.issues
    newline = chr(10)
    managed.first.metadata.write_text(newline.join([
        'Metadata-Version: 2.1', 'Name: managed-demo', 'Version: 2.0', '', '',
    ]), encoding='utf-8')
    version_changed = managed.capture()
    assert version_changed.known, version_changed.issues
    assert version_changed.identity != before.identity
    with pytest.raises(profiles.ManagedProfileChanged):
        before.assert_unchanged()

    extra = managed.root / 'managed_demo' / 'extra.bin'
    extra.write_bytes(bytes([0, 33, 255]))
    _write_record(managed.first.record, managed.first.listed + ['managed_demo/extra.bin'])
    listing_changed = managed.capture()
    assert listing_changed.known, listing_changed.issues
    assert listing_changed.identity != version_changed.identity
    dep = next(item for item in listing_changed.document['dependencies'] if item['name'] == 'managed-demo')
    assert _file_record(dep['files'], extra)['sha256'] == hashlib.sha256(extra.read_bytes()).hexdigest()
    with pytest.raises(profiles.ManagedProfileChanged):
        version_changed.assert_unchanged()


def test_module_file_and_spec_origin_are_revalidated(managed: SimpleNamespace) -> None:
    before = managed.capture()
    assert before.known, before.issues
    module = managed.modules[managed.names[0]]
    module.__file__ = str(managed.helper)
    after = managed.capture()
    assert not after.known and after.identity is None and after.issues
    with pytest.raises(profiles.ManagedProfileChanged):
        before.assert_unchanged()


def test_spec_origin_spelling_is_stable_even_for_same_canonical_file(managed: SimpleNamespace) -> None:
    before = managed.capture()
    assert before.known, before.issues
    via = managed.producer.parent / 'via'
    via.mkdir()
    managed.modules[managed.names[0]].__spec__.origin = str(via / '..' / managed.producer.name)
    after = managed.capture()
    assert after.known, after.issues
    assert after.identity != before.identity
    with pytest.raises(profiles.ManagedProfileChanged):
        before.assert_unchanged()


def test_module_origin_bytes_are_hashed_even_if_not_a_source(managed: SimpleNamespace) -> None:
    before = managed.capture(source_files=(managed.producer,),
                             module_origins={managed.names[1]: managed.helper})
    assert before.known, before.issues
    managed.helper.write_bytes(b'changed helper' + bytes([10]))
    with pytest.raises(profiles.ManagedProfileChanged):
        before.assert_unchanged()


def test_python_identity_is_revalidated(managed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    before = managed.capture()
    assert before.known, before.issues
    monkeypatch.setattr(sys.implementation, 'cache_tag', 'different-cache-tag')
    after = managed.capture()
    assert after.known, after.issues
    assert after.identity != before.identity
    with pytest.raises(profiles.ManagedProfileChanged):
        before.assert_unchanged()


@pytest.mark.parametrize('missing', [
    'source', 'binary', 'record', 'metadata', 'version', 'module', 'distribution', 'listing',
])
def test_incomplete_capture_is_unknown(
    managed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, missing: str,
) -> None:
    if missing == 'source':
        managed.producer.unlink()
    elif missing == 'binary':
        managed.first.binary.unlink()
    elif missing == 'record':
        managed.first.record.unlink()
    elif missing == 'metadata':
        managed.first.metadata.unlink()
    elif missing == 'version':
        newline = chr(10)
        managed.first.metadata.write_text(newline.join([
            'Metadata-Version: 2.1', 'Name: managed-demo', '', '',
        ]), encoding='utf-8')
    elif missing == 'module':
        monkeypatch.delitem(sys.modules, managed.names[0])
    elif missing == 'distribution':
        def find(name):
            if name == 'managed-demo':
                raise importlib_metadata.PackageNotFoundError(name)
            return managed.find(name)
        monkeypatch.setattr(profiles.metadata, 'distribution', find)
    else:
        class NoFiles:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            @property
            def files(self):
                return None

            def __getattr__(self, name):
                return getattr(self.wrapped, name)

        def find(name):
            dist = managed.find(name)
            return NoFiles(dist) if name == 'managed-demo' else dist
        monkeypatch.setattr(profiles.metadata, 'distribution', find)
    result = managed.capture()
    assert result.known is False
    assert result.identity is None
    assert result.issues and all(isinstance(issue, str) for issue in result.issues)
    assert json.loads(json.dumps(result.document)) == result.document
    with pytest.raises(profiles.ManagedProfileChanged, match='unknown'):
        result.assert_unchanged()


def test_empty_and_duplicate_alias_inputs_are_unknown(
    managed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for overrides in ({'source_files': ()}, {'dependency_names': ()}, {'module_origins': {}}):
        assert not managed.capture(**overrides).known
    assert not managed.capture(dependency_names=('managed-demo', 'Managed_Demo')).known
    via = managed.producer.parent / 'via'
    via.mkdir()
    alias = via / '..' / managed.producer.name
    assert not managed.capture(source_files=(managed.producer, alias)).known
    alias_name = 'profile_test_duplicate'
    monkeypatch.setitem(sys.modules, alias_name, SimpleNamespace(
        __file__=str(managed.producer), __spec__=SimpleNamespace(origin=str(managed.producer)),
    ))
    assert not managed.capture(module_origins={
        managed.names[0]: managed.producer, alias_name: managed.producer,
    }).known


def test_duplicate_distribution_listing_is_unknown(managed: SimpleNamespace) -> None:
    _write_record(managed.first.record, managed.first.listed + [managed.first.listed[0]])
    result = managed.capture()
    assert not result.known and result.issues


def _symlink(link: Path, target: Path, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip('symlinks unavailable: ' + str(exc))


def test_source_symlink_is_unknown(managed: SimpleNamespace) -> None:
    link = managed.producer.parent / 'linked.py'
    _symlink(link, managed.producer)
    result = managed.capture(source_files=(link,))
    assert not result.known and result.issues


def test_distribution_root_symlink_is_unknown(
    managed: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = tmp_path / 'linked-site-packages'
    _symlink(link, managed.root, directory=True)

    def find(name):
        if name == 'managed-demo':
            return importlib_metadata.PathDistribution(link / managed.first.info.name)
        return managed.find(name)

    monkeypatch.setattr(profiles.metadata, 'distribution', find)
    assert not managed.capture().known


def test_distribution_file_symlink_is_unknown(managed: SimpleNamespace, tmp_path: Path) -> None:
    target = tmp_path / 'other.bin'
    target.write_bytes(b'other')
    managed.first.binary.unlink()
    _symlink(managed.first.binary, target)
    assert not managed.capture().known


def test_listing_escape_and_parent_symlink_escape_are_unknown(
    managed: SimpleNamespace, tmp_path: Path,
) -> None:
    outside = tmp_path / 'outside.bin'
    outside.write_bytes(b'outside')
    _write_record(managed.first.record, managed.first.listed + ['../../../../outside.bin'])
    escaped = managed.capture()
    assert not escaped.known and any('escape' in issue for issue in escaped.issues)

    outside_dir = tmp_path / 'outside-dir'
    outside_dir.mkdir()
    (outside_dir / 'payload.bin').write_bytes(b'outside through a symlink')
    link = managed.root / 'redirect'
    _symlink(link, outside_dir, directory=True)
    _write_record(managed.first.record, managed.first.listed + ['redirect/payload.bin'])
    escaped = managed.capture()
    assert not escaped.known and any('escape' in issue for issue in escaped.issues)


def test_distribution_root_outside_prefix_is_scoped(
    managed: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    external = tmp_path / 'external' / 'site-packages'
    shutil.copytree(managed.root, external)
    info = external / managed.first.info.name
    listed = [entry for entry in managed.first.listed if entry != '../../../bin/managed-demo']
    _write_record(info / 'RECORD', listed)

    def find(name):
        if name == 'managed-demo':
            return importlib_metadata.PathDistribution(info)
        return managed.find(name)

    monkeypatch.setattr(profiles.metadata, 'distribution', find)
    complete = managed.capture()
    assert complete.known, complete.issues
    (external.parent / 'escape.bin').write_bytes(b'not in either root')
    _write_record(info / 'RECORD', listed + ['../escape.bin'])
    assert not managed.capture().known


def test_cancellation_during_chunk_read_preserves_source(
    managed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = b'x' * (4 * 1024 * 1024 + 1)
    managed.producer.write_bytes(original)
    source_stat = managed.producer.stat()
    real_read = os.read
    seen = 0

    def read(fd, size):
        nonlocal seen
        data = real_read(fd, size)
        try:
            opened = os.fstat(fd)
        except OSError:
            return data
        if (opened.st_dev, opened.st_ino) == (source_stat.st_dev, source_stat.st_ino):
            seen += len(data)
        return data

    monkeypatch.setattr(profiles.os, 'read', read)
    with pytest.raises(profiles.ManagedProfileCancelled):
        managed.capture(cancel_check=lambda: seen > 0)
    assert 0 < seen < len(original)
    assert managed.producer.read_bytes() == original


def test_change_during_streaming_makes_capture_unknown(
    managed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = b'a' * (3 * 1024 * 1024 + 1)
    managed.producer.write_bytes(original)
    source_stat = managed.producer.stat()
    changed = b'b' + original[1:]
    real_read = os.read
    mutated = False

    def read(fd, size):
        nonlocal mutated
        data = real_read(fd, size)
        opened = os.fstat(fd)
        if (data and not mutated
                and (opened.st_dev, opened.st_ino) == (source_stat.st_dev, source_stat.st_ino)):
            mutated = True
            managed.producer.write_bytes(changed)
            os.utime(managed.producer, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 5_000_000_000))
        return data

    monkeypatch.setattr(profiles.os, 'read', read)
    result = managed.capture()
    assert mutated and not result.known and result.issues
    assert managed.producer.read_bytes() == changed


@pytest.mark.parametrize('value', [None, 0, 1, 'false'])
def test_invalid_cancel_result_is_not_a_diagnostic(managed: SimpleNamespace, value: object) -> None:
    with pytest.raises(TypeError):
        managed.capture(cancel_check=lambda: value)


@pytest.mark.parametrize('error', [OSError('callback'), FutureCancelledError(), KeyboardInterrupt(), SystemExit(4)])
def test_callback_exceptions_propagate_unchanged(managed: SimpleNamespace, error: BaseException) -> None:
    def cancel():
        raise error

    with pytest.raises(type(error)) as caught:
        managed.capture(cancel_check=cancel)
    assert caught.value is error


def test_guard_cancellation_and_callback_validation(managed: SimpleNamespace) -> None:
    result = managed.capture()
    assert result.known, result.issues
    with pytest.raises(profiles.ManagedProfileCancelled):
        result.assert_unchanged(cancel_check=lambda: True)
    with pytest.raises(TypeError):
        result.assert_unchanged(cancel_check=lambda: 1)


def test_import_does_not_attempt_torch(tmp_path: Path) -> None:
    script = '''
import importlib.abc
import sys

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('torch import attempted')
        return None

sys.meta_path.insert(0, BlockTorch())
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
import arrietty.training.acestep_cache_profile
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
'''
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1] / 'src')
    env['PYTHONPATH'] = src + os.pathsep + env.get('PYTHONPATH', '')
    completed = subprocess.run([sys.executable, '-c', script], cwd=tmp_path,
                               env=env, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
