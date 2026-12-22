from __future__ import annotations

import copy
import wave
from pathlib import Path

import pytest

from arrietty.data.song_regions import RegionManifest, SongRegionsError, probe_source


def wav(path: Path, frames: int = 320000, rate: int = 8000) -> None:
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames * 2))


def payload() -> dict:
    return {
        'kind': 'region_manifest', 'version': 1, 'producer': 'song_regions_editor',
        'coordinate_system': 'source_relative',
        'audio_ref': {'kind': 'audio', 'version': 1, 'path': 'source.wav'},
        'source_id': 'recorded-source', 'parent_id': 'recorded-parent',
        'parent_bounds': {'start_sec': '10', 'end_sec': '26'},
        'region_ancestor_id': 'ancestor',
        'regions': [
            {'id': 'first', 'source_id': 'recorded-source', 'parent_id': 'recorded-parent', 'start_sec': '10.000000001', 'end_sec': '12.50', 'source_parent_id': 'old-parent'},
            {'region_id': 'second', 'source_id': 'recorded-source', 'parent_id': 'another-parent', 'start_sec': '18', 'end_sec': '24'},
        ],
    }


def test_manual_manifest_preserves_rows_and_exact_coordinates(tmp_path: Path) -> None:
    wav(tmp_path / 'source.wav')
    first = RegionManifest.from_dict(payload(), tmp_path, create_missing=True).to_dict()
    assert [row['region_id'] for row in first['regions']] == ['first', 'second']
    assert first['regions'][0]['start_ns'] == 10_000_000_001
    assert first['regions'][0]['start_sec'] == '10.000000001'
    assert first['regions'][0]['end_sec'] == '12.5'
    assert first['regions'][0]['source_parent_id'] == 'old-parent'
    assert first['regions'][0]['region_ancestor_id'] == 'ancestor'
    assert first['regions'][1]['parent_id'] == 'another-parent'
    assert first['audio_ref']['sample_rate_hz'] == 8000
    assert RegionManifest.from_dict(first, tmp_path).to_dict() == first


def test_missing_identities_are_created_once_not_from_path(tmp_path: Path) -> None:
    wav(tmp_path / 'source.wav')
    raw = payload()
    raw.pop('source_id')
    raw.pop('parent_id')
    for row in raw['regions']:
        for key in ('id', 'region_id', 'source_id', 'parent_id'):
            row.pop(key, None)
    first = RegionManifest.from_dict(raw, tmp_path, create_missing=True).to_dict()
    second = RegionManifest.from_dict(raw, tmp_path, create_missing=True).to_dict()
    assert first['source_id'] != second['source_id']
    assert 'source.wav' not in first['source_id']
    assert len({row['region_id'] for row in first['regions']}) == 2
    assert RegionManifest.from_dict(first, tmp_path).to_dict() == first
    with pytest.raises(SongRegionsError, match='source_id'):
        RegionManifest.from_dict(raw, tmp_path)


def test_parent_relative_import_offsets_once_and_checks_parent(tmp_path: Path) -> None:
    wav(tmp_path / 'source.wav')
    raw = payload()
    raw['coordinate_system'] = 'parent_relative'
    raw['regions'] = [{'id': 'child', 'start_sec': '1.000000001', 'end_sec': '2'}]
    saved = RegionManifest.from_dict(raw, tmp_path, create_missing=True).to_dict()
    assert saved['coordinate_system'] == 'source_relative'
    assert saved['regions'][0]['start_ns'] == 11_000_000_001
    assert saved['regions'][0]['end_ns'] == 12_000_000_000
    assert RegionManifest.from_dict(saved, tmp_path).to_dict() == saved
    raw['regions'][0]['end_sec'] = '17'
    with pytest.raises(SongRegionsError, match='parent duration'):
        RegionManifest.from_dict(raw, tmp_path, create_missing=True)


def test_strict_bounds_metadata_and_unknown_fields(tmp_path: Path) -> None:
    wav(tmp_path / 'source.wav')
    base = RegionManifest.from_dict(payload(), tmp_path, create_missing=True).to_dict()
    variants = []
    for key, value in [('start_sec', 'NaN'), ('start_sec', '10.0000000001'), ('end_sec', '10'), ('end_ns', 50_000_000_000), ('extra', True)]:
        candidate = copy.deepcopy(base)
        candidate['regions'][0][key] = value
        variants.append(candidate)
    candidate = copy.deepcopy(base)
    candidate['regions'][0].pop('end_ns')
    candidate['regions'][0].pop('end_sec')
    variants.append(candidate)
    candidate = copy.deepcopy(base)
    candidate['audio_ref']['channels'] = 2
    variants.append(candidate)
    candidate = copy.deepcopy(base)
    candidate['unknown'] = True
    variants.append(candidate)
    for candidate in variants:
        with pytest.raises(SongRegionsError):
            RegionManifest.from_dict(candidate, tmp_path)


def test_fractional_nanosecond_source_end_is_not_rounded_up(tmp_path: Path) -> None:
    wav(tmp_path / 'source.wav', frames=1, rate=44100)
    ref = {'kind': 'audio', 'version': 1, 'path': 'source.wav'}
    info = probe_source(ref, tmp_path).to_dict()
    assert info['duration_ns'] == 22675 and info['duration_is_exact'] is False
    raw = {'audio_ref': ref, 'regions': [{'start_ns': 0, 'end_ns': 22675}]}
    assert RegionManifest.from_dict(raw, tmp_path, create_missing=True).regions[0].bounds.end_ns == 22675
    raw['regions'][0]['end_ns'] = 22676
    with pytest.raises(SongRegionsError, match='actual source duration'):
        RegionManifest.from_dict(raw, tmp_path, create_missing=True)
