'''Manual, non-destructive source-relative region manifests.'''
from __future__ import annotations

import json
import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from arrietty.artifact_contracts import AudioRef, ContractError
from arrietty.server_security import project_scoped_path

NANO = 1_000_000_000
MAX_EXACT_INTEGER = 9_007_199_254_740_991
MAX_HEADER_BYTES = 8 * 1024 * 1024
MAX_REGIONS = 100_000
LINEAGE_KEYS = ('source_parent_id', 'source_parent', 'region_ancestor_id')
AUDIO_KEYS = {'kind', 'version', 'path', 'artifact_id', 'provenance', 'sample_rate_hz', 'channels'}
PROVENANCE_KEYS = {'source', 'transform', 'model', 'model_revision', 'encoder', 'encoder_revision'}
BOUNDS_KEYS = {'start_ns', 'end_ns', 'start_sec', 'end_sec'}
ROW_KEYS = BOUNDS_KEYS | {'id', 'region_id', 'source_id', 'parent_id', 'audio_path', *LINEAGE_KEYS}
MANIFEST_KEYS = {'kind', 'version', 'producer', 'coordinate_system', 'audio_ref', 'source_id', 'parent_id', 'parent_bounds', 'regions', *LINEAGE_KEYS}


class SongRegionsError(ValueError):
    pass


def _object(value: Any, label: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise SongRegionsError(f'{label} must be an object with string keys.')
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise SongRegionsError(f'{label} has unsupported fields: {unknown}.')
    return value


def _text(value: Any, label: str, *, empty: bool = False, limit: int = 4096) -> str:
    if not isinstance(value, str) or len(value) > limit or chr(0) in value or (not empty and not value.strip()):
        raise SongRegionsError(f'{label} must be valid nonempty text.' if not empty else f'{label} must be valid text.')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise SongRegionsError(f'{label} must be valid UTF-8 text.') from exc
    return value


def _identity(value: Any, label: str) -> str:
    return _text(value, label, limit=512)


def _new_identity(prefix: str) -> str:
    return f'{prefix}-{uuid.uuid4()}'


def _lineage(value: dict[str, Any], label: str) -> dict[str, str]:
    return {key: _text(value[key], f'{label}.{key}', empty=True, limit=512) for key in LINEAGE_KEYS if key in value}


def parse_audio_ref(value: Any) -> AudioRef:
    raw = _object(value, 'AudioRef', AUDIO_KEYS)
    if raw.get('kind') != 'audio' or type(raw.get('version')) is not int or raw['version'] != 1:
        raise SongRegionsError('AudioRef requires kind audio and integer version 1.')
    _text(raw.get('path'), 'AudioRef.path')
    if raw.get('artifact_id') is not None:
        _text(raw['artifact_id'], 'AudioRef.artifact_id', empty=True)
    provenance = raw.get('provenance')
    if provenance is not None:
        provenance = _object(provenance, 'AudioRef.provenance', PROVENANCE_KEYS)
        for key, item in provenance.items():
            if item is not None:
                _text(item, f'AudioRef.provenance.{key}', empty=True)
    try:
        ref = AudioRef.from_dict(raw)
        report = ref.validate()
    except (ContractError, TypeError, ValueError) as exc:
        raise SongRegionsError(f'Invalid AudioRef: {exc}') from exc
    if report.status == 'invalid':
        raise SongRegionsError('Invalid AudioRef: ' + '; '.join(report.issues))
    return ref


def resolve_source_path(raw: Any, project_root: Path) -> tuple[Path, os.stat_result]:
    text = _text(raw, 'AudioRef.path')
    windows_absolute = os.name == 'nt' and PureWindowsPath(text).is_absolute()
    if '://' in text or (re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:', text) and not windows_absolute):
        raise SongRegionsError('Source audio must be a local file, not a URL.')
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = Path(project_root) / candidate
    try:
        resolved = project_scoped_path(candidate, Path(project_root), label='Source audio')
        result = resolved.stat()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SongRegionsError(f'Cannot read project source audio: {exc}') from exc
    if not stat.S_ISREG(result.st_mode):
        raise SongRegionsError('Source audio must be an existing local regular file.')
    return resolved, result


class _BoundedHeader:
    '''Limit bytes actually read, while allowing libsndfile to seek over audio data.'''
    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.read_bytes = 0
        self.exceeded = False

    def tell(self) -> int:
        return self.handle.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.handle.seek(offset, whence)

    def read(self, size: int = -1) -> bytes:
        remaining = MAX_HEADER_BYTES - self.read_bytes
        if size is None or size < 0 or size > remaining:
            self.exceeded = True
            size = remaining
        data = self.handle.read(size)
        self.read_bytes += len(data)
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


@dataclass(frozen=True, slots=True)
class SourceInfo:
    audio_ref: AudioRef
    path: Path
    file_stat: os.stat_result
    frames: int
    sample_rate_hz: int
    channels: int
    format: str

    @property
    def duration_ns(self) -> int:
        return self.frames * NANO // self.sample_rate_hz

    def to_dict(self) -> dict[str, Any]:
        return {
            'audio_ref': self.audio_ref.to_dict(), 'frames': self.frames,
            'sample_rate_hz': self.sample_rate_hz, 'channels': self.channels,
            'duration_ns': self.duration_ns, 'duration_sec': seconds_text(self.duration_ns),
            'duration_is_exact': self.frames * NANO % self.sample_rate_hz == 0,
            'size_bytes': self.file_stat.st_size, 'format': self.format,
        }


def probe_source(value: Any, project_root: Path) -> SourceInfo:
    ref = parse_audio_ref(value)
    path, before = resolve_source_path(ref.path, project_root)
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, 'rb') as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened):
                raise SongRegionsError('Source audio changed while opening it.')
            reader = _BoundedHeader(handle)
            try:
                import soundfile
                info = soundfile.info(reader)
            except Exception as exc:
                if reader.exceeded:
                    raise SongRegionsError('Audio header exceeds the bounded probe limit.') from exc
                raise SongRegionsError(f'Cannot read an audio header: {exc}') from exc
            if reader.exceeded:
                raise SongRegionsError('Audio header exceeds the bounded probe limit.')
    except SongRegionsError:
        raise
    except OSError as exc:
        raise SongRegionsError(f'Cannot open source audio: {exc}') from exc
    frames, rate, channels = int(info.frames), int(info.samplerate), int(info.channels)
    if any(item <= 0 or item > MAX_EXACT_INTEGER for item in (frames, rate, channels)):
        raise SongRegionsError('Audio header has invalid frames, sample rate, or channels.')
    duration_ns = frames * NANO // rate
    if duration_ns <= 0 or duration_ns > MAX_EXACT_INTEGER or opened.st_size > MAX_EXACT_INTEGER:
        raise SongRegionsError('Audio duration or size exceeds the exact supported range.')
    if ref.sample_rate_hz is not None and ref.sample_rate_hz != rate:
        raise SongRegionsError('Declared sample rate conflicts with the audio header.')
    if ref.channels is not None and ref.channels != channels:
        raise SongRegionsError('Declared channel count conflicts with the audio header.')
    ref.sample_rate_hz = rate
    ref.channels = channels
    return SourceInfo(ref, path, opened, frames, rate, channels, str(info.format or ''))


def seconds_text(ns: int) -> str:
    whole, fraction = divmod(ns, NANO)
    return str(whole) if not fraction else f'{whole}.{fraction:09d}'.rstrip('0')


def _seconds_ns(value: Any, label: str) -> int:
    if not isinstance(value, str) or len(value) > 128 or not re.fullmatch(r'[0-9]+(?:[.][0-9]{1,9})?', value):
        raise SongRegionsError(f'{label} must be decimal seconds with at most nanosecond precision.')
    whole, _, fraction = value.partition('.')
    ns = int(whole) * NANO + int((fraction + '000000000')[:9])
    if ns > MAX_EXACT_INTEGER:
        raise SongRegionsError(f'{label} exceeds the exact integer range.')
    return ns


def _coordinate(value: dict[str, Any], prefix: str, label: str) -> int:
    ns_key, sec_key = f'{prefix}_ns', f'{prefix}_sec'
    if ns_key not in value and sec_key not in value:
        raise SongRegionsError(f'{label} requires both start and end.')
    ns = None
    if ns_key in value:
        ns = value[ns_key]
        if type(ns) is not int or ns < 0 or ns > MAX_EXACT_INTEGER:
            raise SongRegionsError(f'{label}.{ns_key} must be a nonnegative exact integer.')
    if sec_key in value:
        seconds = _seconds_ns(value[sec_key], f'{label}.{sec_key}')
        if ns is not None and ns != seconds:
            raise SongRegionsError(f'{label}.{prefix} seconds and nanoseconds disagree.')
        ns = seconds
    assert ns is not None
    return ns


@dataclass(frozen=True, slots=True)
class RegionBounds:
    start_ns: int
    end_ns: int

    def to_dict(self) -> dict[str, Any]:
        return {'start_ns': self.start_ns, 'end_ns': self.end_ns,
                'start_sec': seconds_text(self.start_ns), 'end_sec': seconds_text(self.end_ns)}


def _bounds(value: dict[str, Any], label: str) -> RegionBounds:
    start = _coordinate(value, 'start', label)
    end = _coordinate(value, 'end', label)
    if end <= start:
        raise SongRegionsError(f'{label} must satisfy 0 <= start < end.')
    return RegionBounds(start, end)


def _within_source(bounds: RegionBounds, source: SourceInfo, label: str) -> None:
    # Compare against the exact rational frame duration, not a rounded float.
    if bounds.end_ns * source.sample_rate_hz > source.frames * NANO:
        raise SongRegionsError(f'{label} exceeds the actual source duration.')


@dataclass(frozen=True, slots=True)
class SongRegion:
    region_id: str
    source_id: str
    parent_id: str
    audio_path: str
    bounds: RegionBounds
    lineage: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {'id': self.region_id, 'region_id': self.region_id, 'source_id': self.source_id,
                'parent_id': self.parent_id, 'audio_path': self.audio_path,
                **self.bounds.to_dict(), **self.lineage}


@dataclass(frozen=True, slots=True)
class RegionManifest:
    audio_ref: AudioRef
    source_id: str
    parent_id: str
    parent_bounds: RegionBounds | None
    regions: tuple[SongRegion, ...]
    lineage: dict[str, str]

    @classmethod
    def from_dict(cls, value: Any, project_root: Path, *, create_missing: bool = False) -> RegionManifest:
        raw = _object(value, 'RegionManifest', MANIFEST_KEYS)
        kind = raw.get('kind', 'region_manifest' if create_missing else None)
        version = raw.get('version', 1 if create_missing else None)
        producer = raw.get('producer', 'song_regions_editor' if create_missing else None)
        coordinates = raw.get('coordinate_system', 'source_relative' if create_missing else None)
        if kind != 'region_manifest' or type(version) is not int or version != 1 or producer != 'song_regions_editor':
            raise SongRegionsError('Unsupported manual region manifest kind, version, or producer.')
        if coordinates not in {'source_relative', 'parent_relative'} or (coordinates == 'parent_relative' and not create_missing):
            raise SongRegionsError('Saved coordinates must be source_relative; import parent_relative explicitly.')
        source = probe_source(raw.get('audio_ref'), project_root)
        rows = raw.get('regions', [] if create_missing else None)
        if not isinstance(rows, list) or len(rows) > MAX_REGIONS:
            raise SongRegionsError(f'Regions must be a list of at most {MAX_REGIONS} entries.')
        rows = [_object(row, f'Region {index + 1}', ROW_KEYS) for index, row in enumerate(rows)]

        def root_identity(name: str, prefix: str) -> str:
            if name in raw:
                return _identity(raw[name], name)
            if not create_missing:
                raise SongRegionsError(f'{name} is required.')
            declared = {_identity(row[name], f'Region {name}') for row in rows if name in row}
            if name == 'source_id' and len(declared) > 1:
                raise SongRegionsError('Existing regions declare conflicting source IDs.')
            return next(iter(declared)) if len(declared) == 1 else _new_identity(prefix)

        source_id = root_identity('source_id', 'source')
        parent_id = root_identity('parent_id', 'parent')
        lineage = _lineage(raw, 'RegionManifest')
        parent = None
        if raw.get('parent_bounds') is not None:
            parent = _bounds(_object(raw['parent_bounds'], 'Parent bounds', BOUNDS_KEYS), 'Parent bounds')
            _within_source(parent, source, 'Parent bounds')
        if coordinates == 'parent_relative' and parent is None:
            raise SongRegionsError('Parent-relative imports require absolute parent bounds.')
        result: list[SongRegion] = []
        seen: set[str] = set()
        for index, row in enumerate(rows):
            label = f'Region {index + 1}'
            declared_ids = [_identity(row[key], f'{label}.{key}') for key in ('id', 'region_id') if key in row]
            if len(set(declared_ids)) > 1:
                raise SongRegionsError(f'{label} id and region_id disagree.')
            if not declared_ids and not create_missing:
                raise SongRegionsError(f'{label} requires an ID.')
            region_id = declared_ids[0] if declared_ids else _new_identity('region')
            if region_id in seen:
                raise SongRegionsError(f'Duplicate region ID: {region_id}.')
            seen.add(region_id)
            row_source = _identity(row['source_id'], f'{label}.source_id') if 'source_id' in row else (source_id if create_missing else None)
            row_parent = _identity(row['parent_id'], f'{label}.parent_id') if 'parent_id' in row else (parent_id if create_missing else None)
            if row_source != source_id:
                raise SongRegionsError(f'{label} source ID must match the source ID.')
            if row_parent is None:
                raise SongRegionsError(f'{label} parent ID is required.')
            audio_path = row.get('audio_path', source.audio_ref.path if create_missing else None)
            audio_path = _text(audio_path, f'{label}.audio_path')
            if audio_path != source.audio_ref.path:
                other, _ = resolve_source_path(audio_path, project_root)
                if other != source.path:
                    raise SongRegionsError(f'{label} audio path names a different source.')
            bounds = _bounds(row, label)
            if coordinates == 'parent_relative':
                assert parent is not None
                if bounds.end_ns > parent.end_ns - parent.start_ns:
                    raise SongRegionsError(f'{label} exceeds the parent duration.')
                bounds = RegionBounds(parent.start_ns + bounds.start_ns, parent.start_ns + bounds.end_ns)
            if parent is not None and (bounds.start_ns < parent.start_ns or bounds.end_ns > parent.end_ns):
                raise SongRegionsError(f'{label} is outside the parent bounds.')
            _within_source(bounds, source, label)
            row_lineage = {**(lineage if create_missing else {}), **_lineage(row, label)}
            result.append(SongRegion(region_id, row_source, row_parent, audio_path, bounds, row_lineage))
        return cls(source.audio_ref, source_id, parent_id, parent, tuple(result), lineage)

    def to_dict(self) -> dict[str, Any]:
        return {
            'kind': 'region_manifest', 'version': 1, 'producer': 'song_regions_editor',
            'coordinate_system': 'source_relative', 'audio_ref': self.audio_ref.to_dict(),
            'source_id': self.source_id, 'parent_id': self.parent_id,
            'parent_bounds': self.parent_bounds.to_dict() if self.parent_bounds else None,
            'regions': [row.to_dict() for row in self.regions], **self.lineage,
        }


def strict_json(raw: str) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise SongRegionsError(f'Duplicate JSON key: {key}.')
            result[key] = value
        return result

    def constant(value: str) -> Any:
        raise SongRegionsError(f'Non-finite JSON value: {value}.')

    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise SongRegionsError('Invalid JSON.') from exc


def import_manifest(text: Any, base: Any, project_root: Path) -> RegionManifest:
    if not isinstance(text, str):
        raise SongRegionsError('Import text must be JSON text.')
    value = strict_json(text)
    if isinstance(value, list):
        if not isinstance(base, dict):
            raise SongRegionsError('Select source audio before importing boundary rows.')
        value = {**base, 'regions': value}
    return RegionManifest.from_dict(value, project_root, create_missing=True)
