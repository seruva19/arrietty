from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from arrietty.backend_capabilities import CAPABILITY_SCHEMA_VERSION, SUPPORTED, UNKNOWN, capability_record
from arrietty.config_base import ConfigError
from arrietty.data.dataset_validation import (
    BACKEND_LABELS,
    REQUIREMENTS,
    validate_canonical_dataset,
    write_dataset_validation_report,
)
from arrietty.graph_catalog_data import data_node_definitions


def _target_field():
    node = data_node_definitions({'dataset_manifest': ''})['dataset_validator']
    return next(field for field in node['fields'] if field['key'] == 'target_backend')


def _assert_schema_record(backend, record):
    expected_status = SUPPORTED if backend in REQUIREMENTS else UNKNOWN
    assert record == capability_record(backend, 'train', 'canonical_dataset_schema')
    assert record['schema_version'] == CAPABILITY_SCHEMA_VERSION
    assert record['backend'] == backend
    assert record['operation'] == 'train'
    assert record['feature'] == 'canonical_dataset_schema'
    assert record['status'] == expected_status
    assert record['provenance'] == ('source-declared' if expected_status == SUPPORTED else 'unknown')
    assert record['verification'] == 'not-verified'
    assert record['verified'] is False
    assert any(
        item['source'] == 'src/arrietty/data/dataset_validation.py'
        and item['symbol'] == 'REQUIREMENTS'
        for item in record['evidence']
    )


def test_selector_covers_registry_and_exposes_f01_evidence() -> None:
    from arrietty.model_backends.registry import all_backend_ids

    field = _target_field()
    registered = set(all_backend_ids())
    assert 'musicgen' in registered
    assert field['default'] == 'connected'
    assert field['label'] == 'Target Models'
    assert field['options'] == ['connected', 'all', *sorted(registered)]
    assert len(field['options']) == len(set(field['options']))
    assert set(field['schema_capabilities']) == registered
    assert set(field['backend_labels']) == registered
    assert 'cannot pass' in field['help'].lower()
    assert 'not runtime' in field['help'].lower()
    for backend in registered:
        record = field['schema_capabilities'][backend]
        _assert_schema_record(backend, record)
        assert field['backend_labels'][backend] == BACKEND_LABELS.get(backend, backend)
        if record['status'] == UNKNOWN:
            assert backend in field['help']


def test_canonical_valid_and_invalid_reports_keep_existing_fields(tmp_path: Path) -> None:
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('id,audio_path,caption,duration_sec\none,clip.wav,hello,29\n', encoding='utf-8')
    valid = validate_canonical_dataset(manifest, target_backend='musicgen', check_files=False)
    item = valid['backends'][0]
    assert valid['schema_version'] == 1
    assert valid['manifest'] == str(manifest.resolve())
    assert valid['examples'] == 1
    assert valid['columns'] == ['audio_path', 'caption', 'duration_sec', 'id']
    assert valid['unknown_columns'] == []
    assert valid['global_issues'] == []
    assert valid['target_backend'] == 'musicgen'
    assert valid['compatible'] is True
    assert valid['compatibility_status'] == 'compatible'
    assert valid['compatibility_scope'].startswith('Canonical preflight')
    assert item['backend'] == 'musicgen'
    assert item['label'] == 'MusicGen'
    assert item['compatible'] is True
    assert item['error_count'] == 0
    assert item['issues'] == []
    assert item['compatibility_status'] == 'compatible'
    assert item['schema_status'] == SUPPORTED
    _assert_schema_record('musicgen', item['schema_capability'])

    manifest.write_text('id,audio_path,caption,duration_sec\none,clip.wav,,42\n', encoding='utf-8')
    invalid = validate_canonical_dataset(manifest, target_backend='musicgen', check_files=False)
    failed = invalid['backends'][0]
    assert invalid['compatible'] is False
    assert invalid['compatibility_status'] == 'incompatible'
    assert failed['compatible'] is False
    assert failed['compatibility_status'] == 'incompatible'
    assert failed['label'] == 'MusicGen'
    assert failed['error_count'] == 2
    assert {issue['code'] for issue in failed['issues']} == {'missing_conditioning', 'duration_too_long'}
    assert all(issue['message'] and issue['suggestion'] for issue in failed['issues'])
    assert failed['schema_capability'] == item['schema_capability']


def test_existing_specialized_schema_and_label_are_preserved(tmp_path: Path) -> None:
    manifest = tmp_path / 'pitched.csv'
    config = SimpleNamespace(gansynth=SimpleNamespace(audio_column='sound', pitch_column='note'))
    manifest.write_text('sound,note\nmissing.wav,60\n', encoding='utf-8')
    valid = validate_canonical_dataset(manifest, target_backend='gansynth', check_files=False, config=config)
    assert valid['compatible'] is True
    assert valid['backends'][0]['label'] == 'GANSynth'
    assert valid['backends'][0]['schema_status'] == SUPPORTED

    manifest.write_text('sound,note\nmissing.wav,999\n', encoding='utf-8')
    invalid = validate_canonical_dataset(manifest, target_backend='gansynth', check_files=False, config=config)
    item = invalid['backends'][0]
    assert invalid['compatible'] is False
    assert item['compatibility_status'] == 'incompatible'
    assert item['label'] == 'GANSynth'
    assert [issue['code'] for issue in item['issues']] == ['invalid_pitch']
    assert 'GANSynth' in item['issues'][0]['message']
    assert item['issues'][0]['suggestion']


def test_new_registry_entry_is_visible_and_never_silently_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.model_backends import registry

    modules = registry.iter_backend_modules()
    registered = {str(module.BACKEND) for module in modules}
    fake = 'e05_registered_without_schema'
    assert 'musicgen' in registered
    assert fake not in registered and fake not in REQUIREMENTS and fake not in BACKEND_LABELS
    module = ModuleType(f'arrietty.model_backends.{fake}')
    module.BACKEND = fake
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('id,audio_path,caption,duration_sec\none,clip.wav,ok,10\n', encoding='utf-8')

    try:
        with monkeypatch.context() as patch:
            patch.setattr(registry, 'iter_backend_modules', lambda: (*modules, module))
            field = _target_field()
            expected = registered | {fake}
            assert field['options'] == ['connected', 'all', *sorted(expected)]
            assert field['backend_labels'][fake] == fake
            assert fake in field['help']
            capability = field['schema_capabilities'][fake]
            _assert_schema_record(fake, capability)
            assert capability['status'] == UNKNOWN

            report = validate_canonical_dataset(manifest, target_backend=fake, check_files=False)
            unknown = report['backends'][0]
            assert report['target_backend'] == fake
            assert report['compatible'] is False
            assert report['compatibility_status'] == 'unknown'
            assert unknown['backend'] == fake and unknown['label'] == fake
            assert unknown['compatible'] is None
            assert unknown['compatibility_status'] == 'unknown'
            assert unknown['schema_status'] == UNKNOWN
            assert unknown['schema_capability'] == capability
            assert unknown['error_count'] == 0
            issue = unknown['issues'][0]
            assert issue['severity'] == 'warning' and issue['code'] == 'unknown_schema'
            assert fake in issue['message'] and 'unknown' in issue['message'].lower()
            assert issue['suggestion']

            output = tmp_path / 'reports' / 'validation.json'
            saved = write_dataset_validation_report(manifest, output, target_backend=fake, check_files=False)
            assert saved == report
            assert json.loads(output.read_text(encoding='utf-8')) == report
            assert json.loads(json.dumps(field))['schema_capabilities'][fake] == capability

            config = SimpleNamespace(trainer=SimpleNamespace(backend=fake))
            connected = validate_canonical_dataset(
                manifest, target_backend='connected', check_files=False, config=config,
            )
            assert connected['target_backend'] == 'connected'
            assert connected['compatible'] is False
            assert connected['backends'][0] == unknown

            manifest.write_text('id,audio_path,caption,duration_sec\none,clip.wav,,42\n', encoding='utf-8')
            matrix = validate_canonical_dataset(manifest, target_backend='all', check_files=False)
            assert matrix['compatible'] is False
            assert matrix['compatibility_status'] == 'incompatible'
            assert [item['backend'] for item in matrix['backends']] == sorted(expected)
            by_backend = {item['backend']: item for item in matrix['backends']}
            for backend, item in by_backend.items():
                assert item['schema_capability'] == field['schema_capabilities'][backend]
                if backend in REQUIREMENTS:
                    assert item['schema_status'] == SUPPORTED
                    assert item['compatible'] is True or item['compatible'] is False
                    assert item['compatibility_status'] == (
                        'compatible' if item['compatible'] else 'incompatible'
                    )
                else:
                    assert item['schema_status'] == UNKNOWN
                    assert item['compatible'] is None
                    assert item['compatibility_status'] == 'unknown'
                    assert item['issues'][0]['code'] == 'unknown_schema'
            assert by_backend['musicgen']['compatible'] is False
            assert by_backend['musicgen']['error_count'] == 2
            assert by_backend[fake]['compatible'] is None

            known_module = next(item for item in modules if str(item.BACKEND) == 'musicgen')
            patch.setattr(registry, 'iter_backend_modules', lambda: (known_module, module))
            manifest.write_text('id,audio_path,caption,duration_sec\none,clip.wav,ok,10\n', encoding='utf-8')
            limited = validate_canonical_dataset(manifest, target_backend='all', check_files=False)
            limited_items = {item['backend']: item for item in limited['backends']}
            assert set(limited_items) == {'musicgen', fake}
            assert limited_items['musicgen']['compatible'] is True
            assert limited_items[fake]['compatible'] is None
            assert limited['compatible'] is False
            assert limited['compatibility_status'] == 'unknown'
            assert fake not in REQUIREMENTS and fake not in BACKEND_LABELS
            assert BACKEND_LABELS['music_transformer'] == 'Piano Transformer'
    finally:
        registry.all_backend_ids.cache_clear()


def test_unregistered_targets_remain_actionable_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('id,audio_path,caption\none,clip.wav,hello\n', encoding='utf-8')
    ghost = 'e05_unregistered_with_requirement'
    monkeypatch.setitem(REQUIREMENTS, ghost, {'any': []})
    assert capability_record(ghost, 'train', 'canonical_dataset_schema')['status'] == SUPPORTED
    assert ghost not in _target_field()['options']
    for backend in ('e05_nonexistent_typo', ghost):
        with pytest.raises(ConfigError) as caught:
            validate_canonical_dataset(manifest, target_backend=backend, check_files=False)
        message = str(caught.value)
        assert backend in message
        assert 'registered' in message and 'Target Models' in message
    with pytest.raises(ConfigError) as caught:
        validate_canonical_dataset(manifest, target_backend='connected', check_files=False)
    assert 'connected' in str(caught.value) and 'trainer' in str(caught.value)


def test_new_explicit_special_schema_uses_safe_label_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.model_backends import registry

    modules = registry.iter_backend_modules()
    fake = 'e05_registered_explicit_midi'
    assert fake not in {str(module.BACKEND) for module in modules}
    assert fake not in REQUIREMENTS and fake not in BACKEND_LABELS
    module = ModuleType(f'arrietty.model_backends.{fake}')
    module.BACKEND = fake
    config = SimpleNamespace(**{fake: SimpleNamespace(midi_column='score')})
    manifest = tmp_path / 'midi.csv'
    try:
        with monkeypatch.context() as patch:
            patch.setattr(registry, 'iter_backend_modules', lambda: (*modules, module))
            patch.setitem(REQUIREMENTS, fake, {'special': 'configured_symbolic_midi'})
            manifest.write_text('score,comment\ntrack.mid,ok\n', encoding='utf-8')
            valid = validate_canonical_dataset(manifest, target_backend=fake, check_files=False, config=config)
            assert valid['compatible'] is True
            assert valid['backends'][0]['label'] == fake
            assert valid['backends'][0]['schema_status'] == SUPPORTED
            _assert_schema_record(fake, valid['backends'][0]['schema_capability'])

            manifest.write_text('score,comment\n,ok\n', encoding='utf-8')
            invalid = validate_canonical_dataset(manifest, target_backend=fake, check_files=False, config=config)
            item = invalid['backends'][0]
            assert invalid['compatible'] is False
            assert item['compatibility_status'] == 'incompatible'
            assert item['label'] == fake
            assert item['error_count'] == 1
            assert item['issues'][0]['code'] == 'missing_value'
            assert fake in item['issues'][0]['message']
            assert fake not in BACKEND_LABELS
    finally:
        registry.all_backend_ids.cache_clear()
    assert fake not in REQUIREMENTS and fake not in BACKEND_LABELS


def _objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


def test_catalog_api_serializes_schema_metadata(project_root: Path) -> None:
    from starlette.testclient import TestClient
    from arrietty.api import create_app
    from arrietty.model_backends.registry import all_backend_ids

    with TestClient(create_app(project_root=project_root, trusted_test_client=True)) as client:
        response = client.get('/api/graphs/catalog')
    assert response.status_code == 200
    payload = response.json()
    assert json.loads(json.dumps(payload)) == payload
    node = next(
        item for item in _objects(payload)
        if item.get('type') == 'dataset_validator' and 'fields' in item
    )
    field = next(item for item in node['fields'] if item['key'] == 'target_backend')
    registered = set(all_backend_ids())
    assert field['options'] == ['connected', 'all', *sorted(registered)]
    assert set(field['schema_capabilities']) == registered
    assert set(field['backend_labels']) == registered
    for backend, record in field['schema_capabilities'].items():
        _assert_schema_record(backend, record)
        if record['status'] == UNKNOWN:
            assert backend in field['help']
    assert field['schema_capabilities']['acestep']['status'] == SUPPORTED
    assert field['schema_capabilities']['acestep']['evidence']


def test_imports_are_lazy_and_f01_reads_requirements_without_a_cycle(project_root: Path) -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(project_root / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    scripts = (
        '''
import sys
import arrietty.data.dataset_validation as validation
assert 'arrietty.model_backends.registry' not in sys.modules
from arrietty.backend_capabilities import capability_record
record = capability_record('acestep', 'train', 'canonical_dataset_schema')
assert record['status'] == 'supported'
assert 'arrietty.model_backends.registry' not in sys.modules
import arrietty.graph_catalog_data as graph_data
# The existing graph_shared catalog enumerates backends during graph imports.
# Validator/F01 imports above remain lazy; graph imports must complete safely.
assert 'arrietty.graph_shared' in sys.modules
import arrietty.config
node = graph_data.data_node_definitions({'dataset_manifest': ''})['dataset_validator']
field = next(item for item in node['fields'] if item['key'] == 'target_backend')
assert field['schema_capabilities']['acestep'] == record
assert 'arrietty.model_backends.registry' in sys.modules
''',
        '''
import arrietty.config
from arrietty.backend_capabilities import capability_record
record = capability_record('musicgen', 'train', 'canonical_dataset_schema')
assert record['status'] == 'supported'
from arrietty.data.dataset_validation import dataset_schema_capabilities
assert dataset_schema_capabilities()['musicgen'] == record
''',
        '''
import sys
from arrietty.backend_capabilities import capability_record
record = capability_record('acestep', 'train', 'canonical_dataset_schema')
assert record['status'] == 'supported'
assert 'arrietty.model_backends.registry' not in sys.modules
import arrietty.config
from arrietty.data.dataset_validation import dataset_schema_capabilities
assert dataset_schema_capabilities()['acestep'] == record
''',
    )
    for code in scripts:
        result = subprocess.run(
            [sys.executable, '-c', code], cwd=project_root, env=env,
            capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
