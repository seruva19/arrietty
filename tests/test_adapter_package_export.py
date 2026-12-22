from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.training import package_export
from arrietty.training.artifact_index import build_artifact_index
from arrietty.training.package_export import create_adapter_package
from arrietty.training.package_metadata import portable_text
from arrietty.training.review_store import ReviewStore


def _artifact(root: Path, relative: str) -> dict:
    return next(item for item in build_artifact_index(root)['artifacts'] if item['relative_path'] == relative)


def _paired(root: Path) -> None:
    for head, rank in (('transformer', 3), ('transformer2', 5)):
        directory = root / head
        directory.mkdir(parents=True)
        (directory / 'adapter_config.json').write_text(
            json.dumps({'peft_type': 'LORA', 'r': rank}), encoding='utf-8')
        (directory / 'adapter_model.safetensors').write_bytes(('weights-' + head).encode())
    (root / 'trainer_state.pt').write_bytes(b'checkpoint-state')
    (root / 'empty').mkdir()


def _export(root: Path, source: dict, refs: list[dict], roots: dict[str, Path],
            *, workflow: str = 'Evaluation', **kwargs):
    return create_adapter_package(root, source_run_id='train', artifact_id=source['artifact_id'],
                                  package_name='release', workflow=workflow, sample_refs=refs,
                                  sample_run_roots=roots, **kwargs)


def test_zip_contains_exact_paired_checkpoint_selected_cross_run_samples_and_metadata(tmp_path: Path) -> None:
    train, evaluation = tmp_path / 'train', tmp_path / 'evaluation'
    checkpoint = train / 'checkpoints' / 'step-000010'
    _paired(checkpoint)
    (train / 'config.resolved.yaml').write_text('''trainer:
  backend: musicgen
  model_variant: https://huggingface.co/facebook/musicgen-small
  model_revision: rev-4
lora:
  rank: 64
  alpha: 16
  target_modules: [q_proj, v_proj]
''', encoding='utf-8')
    (train / 'provenance.json').write_text(json.dumps({
        'component_terms': {
            'code': 'MIT License: https://opensource.org/license/mit',
            'weights': 'CC-BY-NC-4.0', 'samples': 'CC0-1.0',
        },
        'base_model': {'sha256': 'a' * 64, 'digest_algorithm': 'sha256', 'digest_verified': False},
        'private': str(tmp_path),
    }), encoding='utf-8')
    (train / 'events.jsonl').write_text(str(tmp_path), encoding='utf-8')
    (train / 'run.json').write_text(str(tmp_path), encoding='utf-8')
    for root, name, content in ((train, 'chosen.wav', b'train-chosen'), (train, 'ignored.wav', b'train-ignored'),
                                (evaluation, 'chosen.wav', b'eval-chosen'), (evaluation, 'ignored.wav', b'eval-ignored')):
        path = root / 'samples' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (evaluation / 'provenance.json').write_text(json.dumps({'component_terms': {'samples': 'CC0-1.0'}}), encoding='utf-8')
    source = _artifact(train, 'checkpoints/step-000010')
    refs = [
        {'run_id': 'train', 'artifact_id': _artifact(train, 'samples/chosen.wav')['artifact_id']},
        {'run_id': 'eval', 'artifact_id': _artifact(evaluation, 'samples/chosen.wav')['artifact_id']},
    ]
    store = ReviewStore(tmp_path)
    store.rate('train', refs[0]['artifact_id'], 'Evaluation', 4, 0)
    store.mark_best('Evaluation', 'eval', refs[1]['artifact_id'], True, 0)
    original = {path.relative_to(checkpoint).as_posix(): path.read_bytes()
                for path in checkpoint.rglob('*') if path.is_file()}

    result = _export(train, source, refs, {'train': train, 'eval': evaluation},
                     review_store=store, license_note='MIT License: https://opensource.org/license/mit')
    with zipfile.ZipFile(result['package_path']) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['source']['ref'] == {'run_id': 'train', 'artifact_id': source['artifact_id']}
        assert manifest['source']['kind'] == 'adapter'
        assert 'adapter/step-000010/empty/' in names
        prefix = 'adapter/step-000010/'
        expected_source = {
            prefix + relative: content for relative, content in original.items()
            if Path(relative).name != 'trainer_state.pt'
        }
        assert original['trainer_state.pt'] == b'checkpoint-state'
        assert prefix + 'trainer_state.pt' not in names
        assert {
            name for name in names if name.startswith(prefix) and not name.endswith('/')
        } == set(expected_source)
        for name, content in expected_source.items():
            assert archive.read(name) == content
        assert [sample['ref'] for sample in manifest['samples']] == refs
        assert [archive.read(sample['path']) for sample in manifest['samples']] == [b'train-chosen', b'eval-chosen']
        assert b'train-ignored' not in b''.join(archive.read(name) for name in names if not name.endswith('/'))
        assert b'eval-ignored' not in b''.join(archive.read(name) for name in names if not name.endswith('/'))
        files = {item['path']: item for item in manifest['files']}
        assert set(files) == {name for name in names if not name.endswith('/') and name != 'manifest.json'}
        for name, entry in files.items():
            data = archive.read(name)
            assert entry['size_bytes'] == len(data)
            assert entry['sha256'] == hashlib.sha256(data).hexdigest()
        assert manifest['model']['backend']['status'] == 'declared'
        assert manifest['model']['backend']['value'] == 'musicgen'
        assert manifest['model']['variant'] == {
            'status': 'declared',
            'value': 'https://huggingface.co/facebook/musicgen-small',
            'source': 'resolved_config:trainer.model_variant',
            'verification': 'not_performed',
        }
        assert manifest['model']['revision']['value'] == 'rev-4'
        assert manifest['model']['base_model_sha256']['status'] == 'unknown'
        assert manifest['model']['base_model_sha256']['source'] is None
        assert manifest['lora']['rank'] == {
            'status': 'declared', 'value': 64, 'source': 'resolved_config:lora.rank',
            'verification': 'not_performed',
        }
        assert manifest['lora']['alpha']['value'] == 16
        assert manifest['lora']['target_modules']['value'] == ['q_proj', 'v_proj']
        assert manifest['lora']['scope'] == 'recorded_run_configuration'
        scope_reason = manifest['lora']['reason']
        assert 'not attestations of the selected checkpoint' in scope_reason
        assert 'paired heads' in scope_reason
        assert json.loads(archive.read('adapter/step-000010/transformer/adapter_config.json'))['r'] == 3
        assert json.loads(archive.read('adapter/step-000010/transformer2/adapter_config.json'))['r'] == 5
        card = archive.read('model-card.md').decode('utf-8')
        assert scope_reason in card
        assert '"scope": "recorded_run_configuration"' in card
        assert 'https://huggingface.co/facebook/musicgen-small' in card
        assert 'https://opensource.org/license/mit' in card
        code_terms = manifest['component_terms']['code']
        assert code_terms['status'] == 'declared'
        assert code_terms['verification'] == 'not_performed'
        assert code_terms['declarations'] == [{
            'value': 'MIT License: https://opensource.org/license/mit',
            'source': 'recorded_provenance',
        }]
        assert code_terms['reason'] == 'Declarations do not establish or grant permission.'
        assert manifest['component_terms']['adapter']['status'] == 'unknown'
        assert manifest['component_terms']['adapter']['source'] is None
        assert manifest['component_terms']['samples']['status'] == 'declared'
        assert manifest['license_note']['permission_grant'] is False
        assert 'MIT License: https://opensource.org/license/mit' in json.dumps(manifest['license_note'])
        assert manifest['review']['ratings'][0]['value'] == 4
        assert manifest['review']['best']['ref'] == refs[1]
        assert manifest['review']['paired_decisions']['status'] == 'not_included'
        assert str(tmp_path) not in archive.read('manifest.json').decode()
        assert str(tmp_path) not in card
        assert not any(name.startswith('reports/') or name.endswith('events.jsonl') for name in names)
    assert original == {path.relative_to(checkpoint).as_posix(): path.read_bytes()
                        for path in checkpoint.rglob('*') if path.is_file()}
    assert Path(result['package_path']).stat().st_size == result['size_bytes']
    assert hashlib.sha256(Path(result['package_path']).read_bytes()).hexdigest() == result['sha256']


def test_adapter_omits_optimizer_state_and_preserves_manifest(tmp_path: Path) -> None:
    root = tmp_path / 'run'
    source_path = root / 'final_adapter'
    source_path.mkdir(parents=True)
    components = ('ar', 'depth', 'renderer')
    (source_path / 'adapter_bundle.json').write_text(json.dumps({
        'backend': 'minimax_music3', 'format_version': 1, 'components': components,
    }), encoding='utf-8')
    weight_name = 'adapter_model.safetensors'
    for component in components:
        child = source_path / component
        child.mkdir()
        (child / 'adapter_config.json').write_text(json.dumps({
            'backend': 'minimax_music3', 'format_version': 1, 'rank': 64, 'alpha': 64,
            'dropout': 0.0, 'target_modules': [],
        }), encoding='utf-8')
        (child / weight_name).write_bytes(f'{component}-model'.encode('utf-8'))
        (child / 'other_weights.pt').write_bytes(f'{component}-other'.encode('utf-8'))
        (child / 'trainer_state.pt').write_bytes(f'{component}-state'.encode('utf-8'))
        (child / 'trainer_state.pt.backup').write_bytes(f'{component}-backup'.encode('utf-8'))
        nested = child / 'nested'
        nested.mkdir()
        (nested / 'trainer_state.pt').write_bytes(f'{component}-nested-state'.encode('utf-8'))
        (nested / 'arbitrary.bin').write_bytes(f'{component}-arbitrary'.encode('utf-8'))
    (source_path / 'trainer_state.pt').write_bytes(b'root-state')
    state_only = source_path / 'ar' / 'state-only'
    state_only.mkdir()
    (state_only / 'trainer_state.pt').write_bytes(b'state-only')
    case_dir = source_path / 'renderer' / 'case-variant'
    case_dir.mkdir()
    (case_dir / 'TRAINER_STATE.PT').write_bytes(b'distinct-name')

    source = _artifact(root, source_path.relative_to(root).as_posix())
    assert source['kind'] == 'adapter'
    original = {
        path.relative_to(source_path).as_posix(): path.read_bytes()
        for path in source_path.rglob('*') if path.is_file()
    }
    state_files = {'trainer_state.pt', 'ar/state-only/trainer_state.pt'}
    state_files.update(f'{component}/trainer_state.pt' for component in components)
    state_files.update(f'{component}/nested/trainer_state.pt' for component in components)
    assert state_files <= set(original)
    expected = set(original) - state_files
    for component in components:
        assert {
            f'{component}/{weight_name}', f'{component}/other_weights.pt',
            f'{component}/nested/arbitrary.bin', f'{component}/trainer_state.pt.backup',
        } <= expected
    assert 'renderer/case-variant/TRAINER_STATE.PT' in expected

    result = _export(root, source, [], {})
    prefix = f'adapter/{source_path.name}/'
    with zipfile.ZipFile(result['package_path']) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        files = {name for name in names if not name.endswith('/')}
        actual_source = {name[len(prefix):] for name in files if name.startswith(prefix)}
        assert actual_source == expected
        assert state_files.isdisjoint(actual_source)
        for relative in expected:
            assert archive.read(prefix + relative) == original[relative]

        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['source']['kind'] == 'adapter'
        assert manifest['source']['ref'] == {'run_id': 'train', 'artifact_id': source['artifact_id']}
        assert manifest['source']['archive_root'] == prefix.rstrip('/')
        manifest_files = manifest['files']
        manifest_paths = [item['path'] for item in manifest_files]
        assert len(manifest_paths) == len(set(manifest_paths))
        assert set(manifest_paths) == files - {'manifest.json'}
        assert {item['path'] for item in manifest_files if item['role'] == 'checkpoint'} == {
            prefix + relative for relative in expected
        }
        assert all(
            item['ref'] == manifest['source']['ref']
            for item in manifest_files if item['role'] == 'checkpoint'
        )
        for item in manifest_files:
            data = archive.read(item['path'])
            assert item['size_bytes'] == len(data)
            assert item['sha256'] == hashlib.sha256(data).hexdigest()
        expected_directories = {prefix} | {
            prefix + path.relative_to(source_path).as_posix() + '/'
            for path in source_path.rglob('*') if path.is_dir()
        }
        assert len(manifest['directories']) == len(set(manifest['directories']))
        assert set(manifest['directories']) == expected_directories
        assert {name for name in names if name.endswith('/')} == expected_directories
        assert prefix + 'ar/state-only/' in names
    assert original == {path.relative_to(source_path).as_posix(): path.read_bytes()
                        for path in source_path.rglob('*') if path.is_file()}


@pytest.mark.parametrize('layout', ['flat', 'nested_epoch'])
def test_checkpoint_retains_optimizer_state_and_preserves_manifest(
        tmp_path: Path, layout: str) -> None:
    root = tmp_path / 'run'
    # Under checkpoints/, only the deepest directory is indexed.
    # A root-level epoch directory can contain non-candidate children.
    source_path = (
        root / 'checkpoints' / 'epoch-0001'
        if layout == 'flat' else root / 'epoch-0001'
    )
    source_path.mkdir(parents=True)
    original = {
        'model.safetensors': b'checkpoint-model',
        'other_weights.pt': b'checkpoint-other',
        'trainer_state.pt': b'checkpoint-state',
    }
    state_files = {'trainer_state.pt'}
    if layout == 'nested_epoch':
        original.update({
            'optimizer/trainer_state.pt': b'optimizer-state',
            'optimizer/nested/trainer_state.pt': b'nested-state',
            'optimizer/state-only/trainer_state.pt': b'state-only',
            'optimizer/trainer_state.pt.backup': b'backup',
            'optimizer/case-variant/TRAINER_STATE.PT': b'case-variant',
        })
        state_files.update({
            'optimizer/trainer_state.pt',
            'optimizer/nested/trainer_state.pt',
            'optimizer/state-only/trainer_state.pt',
        })
    for relative, content in original.items():
        path = source_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    assert state_files <= set(original)

    source = _artifact(root, source_path.relative_to(root).as_posix())
    assert source['kind'] == 'checkpoint'
    result = _export(root, source, [], {})
    prefix = f'adapter/{source_path.name}/'
    with zipfile.ZipFile(result['package_path']) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        files = {name for name in names if not name.endswith('/')}
        actual_source = {name[len(prefix):] for name in files if name.startswith(prefix)}
        assert actual_source == set(original)
        assert state_files <= actual_source
        for relative, content in original.items():
            assert archive.read(prefix + relative) == content

        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['source']['kind'] == 'checkpoint'
        assert manifest['source']['ref'] == {'run_id': 'train', 'artifact_id': source['artifact_id']}
        assert manifest['source']['archive_root'] == prefix.rstrip('/')
        manifest_files = manifest['files']
        manifest_paths = [item['path'] for item in manifest_files]
        assert len(manifest_paths) == len(set(manifest_paths))
        assert set(manifest_paths) == files - {'manifest.json'}
        checkpoint_files = {
            item['path']: item for item in manifest_files if item['role'] == 'checkpoint'
        }
        assert set(checkpoint_files) == {prefix + relative for relative in original}
        assert all(item['ref'] == manifest['source']['ref'] for item in checkpoint_files.values())
        for relative in state_files:
            entry = checkpoint_files[prefix + relative]
            content = original[relative]
            assert entry['size_bytes'] == len(content)
            assert entry['sha256'] == hashlib.sha256(content).hexdigest()
        for item in manifest_files:
            data = archive.read(item['path'])
            assert item['size_bytes'] == len(data)
            assert item['sha256'] == hashlib.sha256(data).hexdigest()
        expected_directories = {prefix} | {
            prefix + path.relative_to(source_path).as_posix() + '/'
            for path in source_path.rglob('*') if path.is_dir()
        }
        assert len(manifest['directories']) == len(set(manifest['directories']))
        assert set(manifest['directories']) == expected_directories
        assert {name for name in names if name.endswith('/')} == expected_directories
        if layout == 'nested_epoch':
            assert prefix + 'optimizer/state-only/' in names
    assert original == {path.relative_to(source_path).as_posix(): path.read_bytes()
                        for path in source_path.rglob('*') if path.is_file()}


def test_repeated_export_is_exclusive_and_empty_selection_means_none(tmp_path: Path) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'checkpoint')
    sample = root / 'samples' / 'unused.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'unused')
    source = _artifact(root, 'checkpoints/step-1')
    first = _export(root, source, [], {})
    original = Path(first['package_path']).read_bytes()
    second = _export(root, source, [], {}, workflow='Training / eval')
    assert first['package_path'] != second['package_path']
    assert Path(first['package_path']).read_bytes() == original
    assert len([item for item in build_artifact_index(root)['artifacts'] if item['kind'] == 'package']) == 2
    with zipfile.ZipFile(second['package_path']) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['samples'] == []
        assert manifest['review']['scope']['workflow'] == 'Training / eval'
        assert not any(name.startswith('samples/') for name in archive.namelist())


def test_recorded_digest_evidence_is_only_a_producer_declaration(tmp_path: Path) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'weights')
    (root / 'config.resolved.yaml').write_text('trainer: [malformed', encoding='utf-8')
    (root / 'provenance.json').write_text(json.dumps({'base_model': {
        'sha256': 'b' * 64, 'digest_algorithm': 'sha256', 'digest_verified': True,
    }}), encoding='utf-8')
    source = _artifact(root, 'checkpoints/step-1')
    result = _export(root, source, [], {}, component_terms={
        'adapter': 'User-declared MIT: https://opensource.org/license/mit',
    })
    with zipfile.ZipFile(result['package_path']) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        digest = manifest['model']['base_model_sha256']
        assert digest['value'] == 'b' * 64 and digest['status'] == 'declared'
        assert digest['verification'] == 'producer_reported_verified'
        assert manifest['model']['backend']['status'] == 'unknown'
        assert manifest['lora']['rank']['status'] == 'unknown'
        assert manifest['lora']['scope'] == 'recorded_run_configuration'
        adapter_terms = manifest['component_terms']['adapter']
        assert adapter_terms['status'] == 'declared'
        assert adapter_terms['verification'] == 'not_performed'
        assert adapter_terms['declarations'] == [{
            'value': 'User-declared MIT: https://opensource.org/license/mit',
            'source': 'user_declaration',
        }]
        assert manifest['component_terms']['weights']['status'] == 'unknown'


def test_portable_text_preserves_http_references_and_spaced_slashes() -> None:
    for value in (
        'Training / eval',
        'MIT (https://opensource.org/license/mit)',
        'https://huggingface.co/facebook/musicgen-small',
        "Reference https://example.org/author's/model",
        'HTTP://example.org/a%20b?contact=me@example.org',
    ):
        assert portable_text(value, 'field') == value


@pytest.mark.parametrize('value', [
    '/',
    '/private/model',
    'stored at /Users/alice/model',
    'C:/Users/alice/model',
    'C:/',
    r'C:\Users\alice\model',
    r'\\server\share\model',
    '//server/share/model',
    'https://user:secret@huggingface.co/facebook/musicgen-small',
    'https://@huggingface.co/model',
    'https://example.org/model and /private/model',
    'https://example.org:bad/model',
    'https://example.org/model%ZZ',
])
def test_unportable_paths_userinfo_and_malformed_http_are_rejected(value: str) -> None:
    with pytest.raises(ConfigError):
        portable_text(value, 'field')


@pytest.mark.parametrize('bad_value', [
    '/private/model',
    'https://user:secret@huggingface.co/facebook/musicgen-small',
])
def test_unportable_recorded_values_are_unknown_and_user_fields_reject(
        tmp_path: Path, bad_value: str) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'weights')
    (root / 'config.resolved.yaml').write_text(json.dumps({
        'trainer': {'backend': 'musicgen', 'model_variant': bad_value},
    }), encoding='utf-8')
    (root / 'provenance.json').write_text(json.dumps({
        'component_terms': {'code': bad_value},
    }), encoding='utf-8')
    source = _artifact(root, 'checkpoints/step-1')
    for kwargs in (
        {'license_note': bad_value},
        {'component_terms': {'adapter': bad_value}},
        {'workflow': bad_value},
    ):
        with pytest.raises(ConfigError):
            _export(root, source, [], {}, **kwargs)
    result = _export(root, source, [], {})
    with zipfile.ZipFile(result['package_path']) as archive:
        text = archive.read('manifest.json').decode('utf-8')
        manifest = json.loads(text)
        assert manifest['model']['backend']['status'] == 'declared'
        assert manifest['model']['variant']['status'] == 'unknown'
        assert manifest['model']['variant']['source'] is None
        assert manifest['component_terms']['code']['status'] == 'unknown'
        assert manifest['component_terms']['code']['source'] is None
        assert bad_value not in text
        assert bad_value not in archive.read('model-card.md').decode('utf-8')


def test_invalid_duplicate_missing_and_wrong_kind_refs_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'weights')
    sample = root / 'samples' / 'one.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'one')
    source = _artifact(root, 'checkpoints/step-1')
    ref = {'run_id': 'train', 'artifact_id': _artifact(root, 'samples/one.wav')['artifact_id']}
    cases = [
        [ref, ref],
        [{'run_id': 'train', 'artifact_id': 'missing'}],
        [{'run_id': 'train', 'artifact_id': source['artifact_id']}],
        [{'run_id': 'missing', 'artifact_id': ref['artifact_id']}],
        [{**ref, 'path': '/private/source.wav'}],
        [{'run_id': '../escape', 'artifact_id': 'x'}],
    ]
    for refs in cases:
        with pytest.raises(ConfigError):
            _export(root, source, refs, {'train': root})
    with pytest.raises(ConfigError):
        _export(root, _artifact(root, 'samples/one.wav'), [], {})
    assert not list((root / 'packages').glob('*.zip')) if (root / 'packages').exists() else True


@pytest.mark.parametrize('location', ['checkpoint', 'sample', 'packages'])
def test_symlink_escape_is_rejected(tmp_path: Path, location: str) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'weights')
    sample = root / 'samples' / 'one.wav'
    sample.parent.mkdir()
    sample.write_bytes(b'one')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret.wav').write_bytes(b'secret')
    try:
        if location == 'checkpoint':
            (checkpoint / 'link').symlink_to(outside / 'secret.wav')
        elif location == 'sample':
            sample.unlink()
            sample.symlink_to(outside / 'secret.wav')
        else:
            (root / 'packages').symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip('Symlinks unavailable')
    source = _artifact(root, 'checkpoints/step-1')
    refs = [{'run_id': 'train', 'artifact_id': _artifact(root, 'samples/one.wav')['artifact_id']}] if location == 'sample' else []
    with pytest.raises(ConfigError, match='symlink'):
        _export(root, source, refs, {'train': root})
    assert (outside / 'secret.wav').read_bytes() == b'secret'
    assert not list(outside.glob('*.zip'))


def test_unsafe_and_case_colliding_members_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'weights')
    try:
        bad = checkpoint / 'bad:name.txt'
        bad.write_bytes(b'bad')
    except OSError:
        pytest.skip('Filesystem rejects colon names')
    if not any(':' in item.name for item in checkpoint.iterdir()):
        pytest.skip('Filesystem treats colon names as NTFS alternate data streams')
    source = _artifact(root, 'checkpoints/step-1')
    with pytest.raises(ConfigError, match='unsafe ZIP'):
        _export(root, source, [], {})
    bad.unlink()
    (checkpoint / 'A.txt').write_bytes(b'A')
    (checkpoint / 'a.txt').write_bytes(b'a')
    if (checkpoint / 'A.txt').samefile(checkpoint / 'a.txt'):
        pytest.skip('Case-insensitive filesystem')
    with pytest.raises(ConfigError, match='duplicate ZIP'):
        _export(root, source, [], {})


def test_partial_failure_retains_pending_but_never_indexes_it(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'weights.pt').write_bytes(b'weights')
    source = _artifact(root, 'checkpoints/step-1')
    original_open = zipfile.ZipFile.open

    def fail_write(self, name, mode='r', *args, **kwargs):
        if mode == 'w':
            raise OSError('injected failure')
        return original_open(self, name, mode, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, 'open', fail_write)
    with pytest.raises(ConfigError):
        _export(root, source, [], {})
    assert list((root / 'packages').glob('*.pending'))
    assert not list((root / 'packages').glob('*.zip'))
    assert not any(item['kind'] == 'package' for item in build_artifact_index(root)['artifacts'])
    assert (checkpoint / 'weights.pt').read_bytes() == b'weights'


@pytest.mark.parametrize('mutation', ['add', 'remove', 'modify'])
def test_adapter_inventory_detects_excluded_state_changes(tmp_path: Path, monkeypatch, mutation: str) -> None:
    root = tmp_path / 'run'
    source_path = root / 'checkpoints' / 'step-000010'
    _paired(source_path)
    source = _artifact(root, 'checkpoints/step-000010')
    assert source['kind'] == 'adapter'
    weight = (source_path / 'transformer' / 'adapter_model.safetensors').resolve()
    state = (source_path / 'empty' / 'trainer_state.pt'
             if mutation == 'add' else source_path / 'trainer_state.pt')
    original = package_export._stream_file
    streamed: list[Path] = []
    changed: list[bool] = []

    def mutate_after_copy(run_root, path, sink=None):
        streamed.append(path)
        result = original(run_root, path, sink)
        if sink is not None and path == weight and not changed:
            if mutation == 'add':
                state.write_bytes(b'new optimizer state')
            elif mutation == 'remove':
                state.unlink()
            else:
                state.write_bytes(b'changed optimizer state with a different size')
            changed.append(True)
        return result

    monkeypatch.setattr(package_export, '_stream_file', mutate_after_copy)
    with pytest.raises(ConfigError, match='Checkpoint tree changed'):
        _export(root, source, [], {})
    assert changed == [True]
    if mutation == 'remove':
        assert not state.exists()
    elif mutation == 'add':
        assert state.read_bytes() == b'new optimizer state'
    else:
        assert state.read_bytes() == b'changed optimizer state with a different size'
    assert not any(path.name == 'trainer_state.pt' for path in streamed)
    assert list((root / 'packages').glob('*.pending'))
    assert not list((root / 'packages').glob('*.zip'))


def test_source_hash_bookends_detect_a_change(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / 'run'
    checkpoint = root / 'checkpoints' / 'step-1'
    checkpoint.mkdir(parents=True)
    weight = checkpoint / 'weights.pt'
    weight.write_bytes(b'first')
    source = _artifact(root, 'checkpoints/step-1')
    original = package_export._stream_file
    changed = []

    def mutate_after_copy(run_root, path, sink=None):
        result = original(run_root, path, sink)
        if sink is not None and path == weight and not changed:
            changed.append(True)
            weight.write_bytes(b'second')
        return result

    monkeypatch.setattr(package_export, '_stream_file', mutate_after_copy)
    with pytest.raises(ConfigError, match='changed'):
        _export(root, source, [], {})
    assert changed and list((root / 'packages').glob('*.pending'))
    assert not list((root / 'packages').glob('*.zip'))
