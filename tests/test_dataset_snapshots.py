import csv
import hashlib
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest


# Load the self-contained store without importing unrelated package initializers.
_module_path = Path(__file__).resolve().parents[1] / 'src' / 'arrietty' / 'data' / 'dataset_snapshots.py'
_spec = importlib.util.spec_from_file_location('_dataset_snapshots_test_module', _module_path)
assert _spec is not None and _spec.loader is not None
store = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = store
_spec.loader.exec_module(store)


def _sources(tmp_path):
    audio = tmp_path / 'source.wav'
    captions = tmp_path / 'source.txt'
    audio.write_bytes(b'source-audio')
    captions.write_bytes(b'caption-text')
    return {'audio': audio, 'captions': captions}


def _recipe():
    return {
        'policy': {'normalize': True, 'sample_rate': 16000},
        'code': 'code-v1',
        'dependencies': {'decoder': 'decoder-v1'},
    }


def _write_snapshot(generation, audio_bytes=b'generated-audio'):
    audio = generation / 'media' / 'out.wav'
    audio.parent.mkdir()
    audio.write_bytes(audio_bytes)
    manifest = generation / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerow([str(audio), 'caption'])
    return manifest


def _never(_generation):
    pytest.fail('materializer must not run')


def _symlink(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'symlinks unavailable: {exc}')


def _rewrite_control(path, change, *, rechecksum=True):
    data = json.loads(path.read_text(encoding='utf-8'))
    change(data)
    if rechecksum:
        record = {key: value for key, value in data.items() if key != 'record_sha256'}
        encoded = json.dumps(
            record, ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
        data['record_sha256'] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')


def test_hit_reuses_bytes_and_stable_absolute_references(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    calls = []

    def first_materializer(generation):
        calls.append('first')
        return _write_snapshot(generation, b'first-audio')

    def second_materializer(generation):
        calls.append('second')
        return _write_snapshot(generation, b'second-audio')

    first = store.get_or_materialize(root, _recipe(), files, first_materializer)
    second = store.get_or_materialize(root, _recipe(), files, second_materializer)
    assert calls == ['first']
    assert not first.hit and first.reason == 'miss'
    assert second.hit and second.reason == 'hit'
    assert first.snapshot_id == second.snapshot_id
    assert first.generation_dir == second.generation_dir
    assert first.receipt == second.receipt
    assert first.generation_dir.is_absolute()
    assert first.generation_dir.name == first.snapshot_id
    assert first.generation_dir.parent.name == first.receipt.recipe_key
    assert first.generation_dir.parent.parent.name == 'recipes'
    with second.manifest_csv.open(encoding='utf-8', newline='') as stream:
        row = next(csv.reader(stream))
    audio = first.generation_dir / 'media' / 'out.wav'
    assert Path(row[0]) == audio and Path(row[0]).is_absolute()
    assert audio.read_bytes() == b'first-audio'
    assert (first.generation_dir / 'snapshot.json').is_file()
    with pytest.raises(FrozenInstanceError):
        second.hit = False
    with pytest.raises(FrozenInstanceError):
        second.receipt.snapshot_id = 'changed'


@pytest.mark.parametrize('change', [
    'audio', 'captions', 'policy', 'code', 'dependency', 'logical_name', 'canonical_path',
])
def test_source_and_recipe_changes_make_new_ids(tmp_path, change):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    recipe = _recipe()
    first = store.get_or_materialize(root, recipe, files, _write_snapshot)
    old_marker = (first.generation_dir / 'snapshot.json').read_bytes()
    if change in ('audio', 'captions'):
        path = files[change]
        original = path.read_bytes()
        before = path.stat()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif change == 'policy':
        recipe['policy']['normalize'] = False
    elif change == 'code':
        recipe['code'] = 'code-v2'
    elif change == 'dependency':
        recipe['dependencies']['decoder'] = 'decoder-v2'
    elif change == 'logical_name':
        files = {'renamed_audio': files['audio'], 'captions': files['captions']}
    else:
        copy = tmp_path / 'same-content.wav'
        copy.write_bytes(files['audio'].read_bytes())
        files = dict(files, audio=copy)
    second = store.get_or_materialize(root, recipe, files, _write_snapshot)
    assert not second.hit and second.reason == 'miss'
    assert second.snapshot_id != first.snapshot_id
    assert second.receipt.recipe_key != first.receipt.recipe_key
    assert first.generation_dir.is_dir()
    assert (first.generation_dir / 'snapshot.json').read_bytes() == old_marker


def test_canonical_recipe_and_touch_do_not_change_key(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    first = store.get_or_materialize(root, _recipe(), files, _write_snapshot)
    info = files['audio'].stat()
    os.utime(files['audio'], ns=(info.st_atime_ns, info.st_mtime_ns + 1000000000))
    reordered = {
        'dependencies': {'decoder': 'decoder-v1'},
        'code': 'code-v1',
        'policy': {'sample_rate': 16000, 'normalize': True},
    }
    second = store.get_or_materialize(root, reordered, files, _never)
    assert second.hit and second.snapshot_id == first.snapshot_id


def test_source_symlink_alias_uses_canonical_path(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    alias = tmp_path / 'alias.wav'
    _symlink(alias, files['audio'])
    via_alias = dict(files, audio=alias)
    first = store.get_or_materialize(root, _recipe(), via_alias, _write_snapshot)
    second = store.get_or_materialize(root, _recipe(), files, _never)
    assert second.hit and second.snapshot_id == first.snapshot_id
    binding = next(item for item in first.receipt.sources if item.logical_name == 'audio')
    assert binding.canonical_path == str(files['audio'].resolve())


@pytest.mark.parametrize('damage', [
    'audio_corrupt', 'audio_missing', 'manifest_changed', 'extra_file',
    'extra_empty_dir', 'symlink', 'missing_marker', 'unsupported_schema',
    'wrong_key', 'traversal', 'missing_selection', 'checksum',
])
def test_invalid_candidate_is_retained_and_replaced(tmp_path, damage):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    first = store.get_or_materialize(root, _recipe(), files, _write_snapshot)
    generation = first.generation_dir
    marker = generation / 'snapshot.json'
    audio = generation / 'media' / 'out.wav'
    if damage == 'audio_corrupt':
        audio.write_bytes(b'corrupt')
    elif damage == 'audio_missing':
        audio.unlink()
    elif damage == 'manifest_changed':
        first.manifest_csv.write_bytes(b'changed manifest')
    elif damage == 'extra_file':
        (generation / 'extra.bin').write_bytes(b'extra')
    elif damage == 'extra_empty_dir':
        (generation / 'empty').mkdir()
    elif damage == 'symlink':
        outside = tmp_path / 'outside-dir'
        outside.mkdir()
        _symlink(generation / 'escape', outside, directory=True)
    elif damage == 'missing_marker':
        marker.unlink()
    elif damage == 'unsupported_schema':
        _rewrite_control(marker, lambda data: data.__setitem__('version', 999))
    elif damage == 'wrong_key':
        _rewrite_control(marker, lambda data: data.__setitem__('recipe_key', '0' * 64))
    elif damage == 'traversal':
        _rewrite_control(marker, lambda data: data.__setitem__('manifest_relative', '../outside.csv'))
    elif damage == 'missing_selection':
        _rewrite_control(marker, lambda data: data.__setitem__('manifest_relative', 'missing.csv'))
    else:
        _rewrite_control(
            marker, lambda data: data.__setitem__('manifest_relative', 'media/out.wav'),
            rechecksum=False,
        )
    replacement = store.get_or_materialize(root, _recipe(), files, _write_snapshot)
    assert not replacement.hit and replacement.reason == 'corrupt'
    assert replacement.snapshot_id != first.snapshot_id
    assert generation.is_dir()
    assert (replacement.generation_dir / 'snapshot.json').is_file()
    if damage == 'audio_corrupt':
        assert audio.read_bytes() == b'corrupt'
    hit = store.get_or_materialize(root, _recipe(), files, _never)
    assert hit.hit and hit.snapshot_id == replacement.snapshot_id


@pytest.mark.parametrize('bad', [
    'traversal', 'outside', 'symlink', 'fifo', 'reserved', 'pending_reserved', 'missing',
])
def test_invalid_materializer_output_is_unpublished_and_retained(tmp_path, bad):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    outside = tmp_path / 'outside.csv'
    outside.write_text('outside', encoding='utf-8')
    partial = []

    def materialize(generation):
        partial.append(generation)
        manifest = _write_snapshot(generation)
        if bad == 'traversal':
            return '../outside.csv'
        if bad == 'outside':
            return outside
        if bad == 'symlink':
            _symlink(generation / 'linked.csv', outside)
            return Path('linked.csv')
        if bad == 'fifo':
            if not hasattr(os, 'mkfifo'):
                pytest.skip('FIFO unavailable')
            try:
                os.mkfifo(generation / 'pipe')
            except OSError as exc:
                pytest.skip(f'FIFO unavailable: {exc}')
            return manifest
        if bad == 'reserved':
            (generation / 'snapshot.json').write_bytes(b'not-a-control')
            return manifest
        if bad == 'pending_reserved':
            (generation / '.snapshot.json.pending').write_bytes(b'caller-data')
            return manifest
        return Path('missing.csv')

    with pytest.raises(ValueError):
        store.get_or_materialize(root, _recipe(), files, materialize)
    assert len(partial) == 1 and partial[0].is_dir()
    marker = partial[0] / 'snapshot.json'
    if bad == 'reserved':
        assert marker.read_bytes() == b'not-a-control'
        replacement = store.get_or_materialize(root, _recipe(), files, _write_snapshot)
        assert not replacement.hit and replacement.reason == 'corrupt'
        assert marker.read_bytes() == b'not-a-control'
    else:
        assert not marker.exists()
    if bad == 'pending_reserved':
        assert (partial[0] / '.snapshot.json.pending').read_bytes() == b'caller-data'
    assert outside.read_text(encoding='utf-8') == 'outside'


def test_callback_failure_is_propagated_and_partial_retained(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    before = files['audio'].read_bytes()
    partial = []
    failure = RuntimeError('materializer failed')

    def materialize(generation):
        partial.append(generation)
        (generation / 'partial.bin').write_bytes(b'partial')
        raise failure

    with pytest.raises(RuntimeError) as exc:
        store.get_or_materialize(root, _recipe(), files, materialize)
    assert exc.value is failure
    assert (partial[0] / 'partial.bin').read_bytes() == b'partial'
    assert not (partial[0] / 'snapshot.json').exists()
    assert files['audio'].read_bytes() == before


def test_source_mutated_by_callback_is_not_rewritten_or_published(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    partial = []

    def materialize(generation):
        partial.append(generation)
        manifest = _write_snapshot(generation)
        files['audio'].write_bytes(b'callback-mutated-source')
        return manifest

    with pytest.raises(store.SourceChangedError):
        store.get_or_materialize(root, _recipe(), files, materialize)
    assert files['audio'].read_bytes() == b'callback-mutated-source'
    assert partial[0].is_dir()
    assert not (partial[0] / 'snapshot.json').exists()


def test_cancellation_before_and_after_callback(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    with pytest.raises(store.SnapshotCancelled):
        store.get_or_materialize(root, _recipe(), files, _never, cancel_check=lambda: True)
    assert not list(root.rglob('snapshot.json'))
    state = {'cancel': False}
    partial = []

    def materialize(generation):
        partial.append(generation)
        manifest = _write_snapshot(generation)
        state['cancel'] = True
        return manifest

    with pytest.raises(store.SnapshotCancelled):
        store.get_or_materialize(
            root, _recipe(), files, materialize, cancel_check=lambda: state['cancel'],
        )
    assert partial[0].is_dir()
    assert not (partial[0] / 'snapshot.json').exists()


def test_cancellation_during_inventory_and_before_hit(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    state = {'inventory': False, 'checks': 0}
    partial = []

    def progress(stage):
        if stage == 'inventory':
            state['inventory'] = True

    def cancel():
        if state['inventory']:
            state['checks'] += 1
            return state['checks'] >= 5
        return False

    def materialize(generation):
        partial.append(generation)
        return _write_snapshot(generation)

    with pytest.raises(store.SnapshotCancelled):
        store.get_or_materialize(
            root, _recipe(), files, materialize,
            cancel_check=cancel, progress_callback=progress,
        )
    assert partial[0].is_dir() and not (partial[0] / 'snapshot.json').exists()
    valid = store.get_or_materialize(root, _recipe(), files, _write_snapshot)
    hit_state = {'cancel': False}

    def hit_progress(stage):
        if stage == 'validating_hit':
            hit_state['cancel'] = True

    with pytest.raises(store.SnapshotCancelled):
        store.get_or_materialize(
            root, _recipe(), files, _never,
            cancel_check=lambda: hit_state['cancel'], progress_callback=hit_progress,
        )
    assert valid.manifest_csv.is_file()
    assert len(list(root.rglob('snapshot.json'))) == 1


def test_cancel_check_exception_during_lookup_is_not_treated_as_corruption(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    store.get_or_materialize(root, _recipe(), files, _write_snapshot)
    state = {'lookup': False, 'checks': 0}
    failure = ValueError('cancel check failed')

    def progress(stage):
        if stage == 'lookup':
            state['lookup'] = True

    def cancel():
        if state['lookup']:
            state['checks'] += 1
            if state['checks'] >= 4:
                raise failure
        return False

    with pytest.raises(ValueError) as exc:
        store.get_or_materialize(
            root, _recipe(), files, _never, cancel_check=cancel, progress_callback=progress,
        )
    assert exc.value is failure
    assert len(list(root.rglob('snapshot.json'))) == 1


def test_concurrent_writers_never_overwrite_each_other(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    barrier = threading.Barrier(2)

    def worker():
        def materialize(generation):
            manifest = _write_snapshot(generation, generation.name.encode('ascii'))
            barrier.wait(timeout=10)
            return manifest
        return store.get_or_materialize(root, _recipe(), files, materialize)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker) for _ in range(2)]
        results = [future.result(timeout=20) for future in futures]
    assert all(not result.hit for result in results)
    assert results[0].snapshot_id != results[1].snapshot_id
    for result in results:
        assert (result.generation_dir / 'snapshot.json').is_file()
        with result.manifest_csv.open(encoding='utf-8', newline='') as stream:
            audio = Path(next(csv.reader(stream))[0])
        assert audio == result.generation_dir / 'media' / 'out.wav'
        assert audio.read_bytes() == result.snapshot_id.encode('ascii')
    hit = store.get_or_materialize(root, _recipe(), files, _never)
    assert hit.hit and hit.snapshot_id in {result.snapshot_id for result in results}


def test_disabled_and_rebuild_keep_existing_generations(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    first = store.get_or_materialize(root, _recipe(), files, _write_snapshot)
    disabled = store.get_or_materialize(root, _recipe(), files, _write_snapshot, reuse=False)
    rebuilt = store.get_or_materialize(root, _recipe(), files, _write_snapshot, rebuild=True)
    assert disabled.reason == 'disabled' and not disabled.hit
    assert rebuilt.reason == 'rebuild' and not rebuilt.hit
    assert len({first.snapshot_id, disabled.snapshot_id, rebuilt.snapshot_id}) == 3
    assert all(result.manifest_csv.is_file() for result in (first, disabled, rebuilt))


@pytest.mark.parametrize('recipe', [
    {'bad': float('nan')}, {'bad': float('inf')}, {1: 'not-a-string-key'}, {'bad': (1, 2)},
])
def test_nonfinite_or_non_json_recipe_is_rejected(tmp_path, recipe):
    files = _sources(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        store.get_or_materialize(tmp_path / 'snapshots', recipe, files, _write_snapshot)


def test_strict_arguments_and_cyclic_recipe(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)
    with pytest.raises(TypeError):
        store.get_or_materialize(str(root), _recipe(), files, _write_snapshot)
    with pytest.raises(TypeError):
        store.get_or_materialize(root, _recipe(), files, _write_snapshot, reuse=1)
    with pytest.raises(TypeError):
        store.get_or_materialize(root, _recipe(), files, _write_snapshot, rebuild=0)
    with pytest.raises(TypeError):
        store.get_or_materialize(root, _recipe(), {'audio': str(files['audio'])}, _write_snapshot)
    with pytest.raises(TypeError):
        store.get_or_materialize(root, _recipe(), files, _write_snapshot, cancel_check=lambda: 1)
    cyclic = {}
    cyclic['cycle'] = cyclic
    with pytest.raises(ValueError):
        store.get_or_materialize(root, cyclic, files, _write_snapshot)


def test_manifest_and_control_size_bounds(tmp_path, monkeypatch):
    files = _sources(tmp_path)
    partial = []

    def materialize(generation):
        partial.append(generation)
        return _write_snapshot(generation)

    original_manifest_limit = store._MAX_MANIFEST_BYTES
    monkeypatch.setattr(store, '_MAX_MANIFEST_BYTES', 8)
    with pytest.raises(ValueError, match='size limit'):
        store.get_or_materialize(tmp_path / 'manifest-root', _recipe(), files, materialize)
    monkeypatch.setattr(store, '_MAX_MANIFEST_BYTES', original_manifest_limit)
    monkeypatch.setattr(store, '_MAX_CONTROL_BYTES', 128)
    with pytest.raises(ValueError, match='size limit'):
        store.get_or_materialize(tmp_path / 'control-root', _recipe(), files, materialize)
    assert len(partial) == 2
    assert all(path.is_dir() and not (path / 'snapshot.json').exists() for path in partial)


def test_many_payload_files_have_no_artificial_file_count_cap(tmp_path):
    root = tmp_path / 'snapshots'
    files = _sources(tmp_path)

    def materialize(generation):
        directory = generation / 'files'
        directory.mkdir()
        for index in range(1100):
            (directory / f'{index:04d}.bin').write_bytes(b'x')
        manifest = generation / 'manifest.csv'
        manifest.write_text('header', encoding='utf-8')
        return manifest

    first = store.get_or_materialize(root, _recipe(), files, materialize)
    assert len(first.receipt.payloads) == 1102
    second = store.get_or_materialize(root, _recipe(), files, _never)
    assert second.hit and second.snapshot_id == first.snapshot_id
