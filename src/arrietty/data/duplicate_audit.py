'''Non-destructive, bounded duplicate and recorded-lineage inspection.'''
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import stat
from collections import Counter
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.artifact_contracts import DatasetRef, Provenance
from arrietty.config import ConfigError
from arrietty.data import pipeline

VERSION = 1
NANO = 1_000_000_000
PARTITIONS = ('train', 'validation', 'test')
SOURCE_DIGEST_SCOPE = 'SHA256 of all bytes of the referenced source file, including its container/header; not a digest of a bounded interval or of backend-consumed audio.'
CSV_DIGEST_SCOPE = 'Manifest CSV bytes only; referenced audio and other external content are not included.'
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_METADATA_CHARS = 8 * 1024 * 1024
PCM_RMS_FLOOR = 1e-6
MAX_EXHAUSTIVE_PCM_ROWS = 512
MAX_INDEXED_CANDIDATE_PAIRS = 50000
MAX_REPORTED_UNVERIFIED_PAIRS = 2000
MAX_LSH_CANDIDATE_PAIRS = 50000


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _identity(prefix: str, value: Any) -> str:
    return prefix + '-' + _hash(value)


def _seconds_ns(value: Any, name: str, *, numeric: bool = False, allow_zero: bool = False, maximum: int = 1_000_000) -> int:
    if value is None or isinstance(value, bool) or (numeric and type(value) not in (int, float)):
        raise ConfigError(f'Duplicate Audit {name} must be finite numeric seconds.')
    text = str(value).strip()
    if not text or len(text) > 128:
        raise ConfigError(f'Duplicate Audit {name} must be finite numeric seconds.')
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ConfigError(f'Duplicate Audit {name} must be finite numeric seconds.') from exc
    if not number.is_finite() or number < 0 or (number == 0 and not allow_zero) or number > maximum:
        raise ConfigError(f'Duplicate Audit {name} is outside its permitted seconds range.')
    with localcontext() as context:
        context.prec = 160
        scaled = number * NANO
        if scaled != scaled.to_integral_value():
            raise ConfigError(f'Duplicate Audit {name} supports at most nanosecond precision.')
        return int(scaled)


def validate_duplicate_audit_params(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict) or any(not isinstance(key, str) for key in params):
        raise ConfigError('Duplicate Audit parameters must be an object with string keys.')
    allowed = {
        'scope', 'method', 'threshold', 'window_sec', 'hop_sec', 'error_policy',
        'id_column', 'split_column', 'group_column', 'parent_column', 'source_parent_column',
        'rejected_candidate_ids', 'max_rows', 'max_audio_seconds', 'max_file_bytes',
        'max_total_file_bytes', 'max_total_decode_samples', 'max_total_pcm_points',
        'max_windows_per_row', 'max_window_comparisons', 'max_correlation_work',
        'max_candidate_pairs',
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ConfigError(f'Unsupported Duplicate Audit parameters: {unknown}.')

    def choice(name: str, default: str, options: set[str]) -> str:
        value = params.get(name, default)
        if not isinstance(value, str) or value not in options:
            raise ConfigError(f'Duplicate Audit {name} must be one of {sorted(options)}.')
        return value

    scope = choice('scope', 'current_rows', {'current_rows', 'last_split_all'})
    method = choice('method', 'exact_source_and_pcm', {'exact_source', 'exact_source_and_pcm', 'perceptual_chroma_fp'})
    error_policy = choice('error_policy', 'skip', {'error', 'skip'})
    raw_threshold = params.get('threshold', 0.99)
    if type(raw_threshold) not in (int, float):
        raise ConfigError('Duplicate Audit threshold must be a finite number in (0, 1].')
    try:
        threshold = float(raw_threshold)
    except (ValueError, OverflowError) as exc:
        raise ConfigError('Duplicate Audit threshold must be a finite number in (0, 1].') from exc
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ConfigError('Duplicate Audit threshold must be a finite number in (0, 1].')
    window = _seconds_ns(params.get('window_sec', 1), 'window_sec', numeric=True, maximum=30)
    hop = _seconds_ns(params.get('hop_sec', 0.5), 'hop_sec', numeric=True, maximum=30)
    if hop > window:
        raise ConfigError('Duplicate Audit hop_sec must not exceed window_sec.')
    max_audio = _seconds_ns(params.get('max_audio_seconds', 600), 'max_audio_seconds', numeric=True, maximum=3600)

    columns: dict[str, str] = {}
    for name, default in (
        ('id_column', 'id'), ('split_column', 'split'), ('group_column', 'group_id'),
        ('parent_column', 'parent_id'), ('source_parent_column', ''),
    ):
        value = params.get(name, default)
        if not isinstance(value, str) or chr(0) in value:
            raise ConfigError(f'Duplicate Audit {name} must be a column name string without a null.')
        value = value.strip()
        if not value and name != 'source_parent_column':
            raise ConfigError(f'Duplicate Audit {name} must not be empty.')
        columns[name] = value
    if scope == 'last_split_all' and columns['split_column'] != 'split':
        raise ConfigError('Duplicate Audit last_split_all requires split_column=split.')
    ids = {columns['id_column'], 'id'}
    if any(columns[name] in ids for name in ('group_column', 'parent_column', 'source_parent_column') if columns[name]):
        raise ConfigError('Duplicate Audit group and parent columns must differ from ID columns.')
    if columns['split_column'] in {columns['id_column'], columns['group_column'], columns['parent_column'], columns['source_parent_column']}:
        raise ConfigError('Duplicate Audit split_column must differ from identity columns.')

    raw_rejected = params.get('rejected_candidate_ids', '')
    if isinstance(raw_rejected, str):
        rejected = [part.strip() for part in re.split(r'[;\n]+', raw_rejected) if part.strip()]
    elif isinstance(raw_rejected, list) and all(isinstance(item, str) for item in raw_rejected):
        rejected = [item.strip() for item in raw_rejected]
    else:
        raise ConfigError('Duplicate Audit rejected_candidate_ids must be multiline text or a list of IDs.')
    if len(rejected) > 5000 or any(not re.fullmatch(r'candidate-[0-9a-f]{64}', item) for item in rejected):
        raise ConfigError('Duplicate Audit rejected_candidate_ids must contain at most 5000 complete candidate IDs.')
    if len(set(rejected)) != len(rejected):
        raise ConfigError('Duplicate Audit rejected_candidate_ids contains a repeated ID.')

    limits: dict[str, int] = {}
    max_rows_cap = MAX_EXHAUSTIVE_PCM_ROWS if method == 'exact_source_and_pcm' else 20000
    for name, default, maximum in (
        ('max_rows', 128, max_rows_cap), ('max_file_bytes', 268435456, 1073741824),
        ('max_total_file_bytes', 1073741824, 4294967296),
        ('max_total_decode_samples', 80000000, 200000000),
        ('max_total_pcm_points', 8000000, 16000000),
        ('max_windows_per_row', 4000, 10000),
        ('max_window_comparisons', 200000, 1000000),
        ('max_correlation_work', 200000000, 1000000000),
        ('max_candidate_pairs', MAX_INDEXED_CANDIDATE_PAIRS, 200000),
    ):
        value = params.get(name, default)
        if type(value) is not int or not 1 <= value <= maximum:
            if name == 'max_rows' and method == 'exact_source_and_pcm':
                raise ConfigError(
                    f'Duplicate Audit exact_source_and_pcm max_rows must be between 1 and {MAX_EXHAUSTIVE_PCM_ROWS}; '
                    'use exact_source or perceptual_chroma_fp for larger datasets.'
                )
            raise ConfigError(f'Duplicate Audit {name} must be an integer between 1 and {maximum}.')
        limits[name] = value
    return {
        'scope': scope, 'method': method, 'error_policy': error_policy, 'threshold': threshold,
        'window_sec': window / NANO, 'window_ns': window, 'hop_sec': hop / NANO, 'hop_ns': hop,
        'max_audio_seconds': max_audio / NANO, 'max_audio_ns': max_audio,
        **columns, **limits, 'rejected_candidate_ids': sorted(rejected),
    }


def _read_generated(path: Path, directory: Path) -> bytes:
    try:
        if path.parent != directory or directory.is_symlink() or path.is_symlink():
            raise ConfigError('Duplicate Audit snapshot path is not an original generated file.')
        if path.resolve(strict=True).parent != directory.resolve(strict=True):
            raise ConfigError('Duplicate Audit snapshot path escapes its generated directory.')
        with path.open('rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SNAPSHOT_BYTES:
                raise ConfigError('Duplicate Audit generated snapshot exceeds the size limit or is not a regular file.')
            data = handle.read(MAX_SNAPSHOT_BYTES + 1)
        if len(data) > MAX_SNAPSHOT_BYTES:
            raise ConfigError('Duplicate Audit generated snapshot exceeds the size limit.')
        return data
    except OSError as exc:
        raise ConfigError(f'Duplicate Audit cannot read generated snapshot: {exc}') from exc


def _verified_last_split(
    manifest: dict[str, Any] | None, index: int | None, operation_id: str | None,
    run_dir: Path, max_rows: int,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    if not isinstance(manifest, dict) or type(index) is not int or not isinstance(operation_id, str):
        raise ConfigError('Duplicate Audit requires the last preceding executor-generated SplitManifest.')
    if manifest.get('kind') != 'split_manifest' or manifest.get('version') != 1:
        raise ConfigError('Duplicate Audit requires a version 1 SplitManifest.')
    source_info, counts, partitions = manifest.get('source'), manifest.get('counts'), manifest.get('partitions')
    if not all(isinstance(value, dict) for value in (source_info, counts, partitions)) or source_info.get('operation_id') != operation_id:
        raise ConfigError('Duplicate Audit split provenance does not match the preceding operation.')
    raw_path = manifest.get('path')
    if not isinstance(raw_path, str) or not Path(raw_path).is_absolute():
        raise ConfigError('Duplicate Audit split manifest path is not a generated snapshot path.')
    path = Path(raw_path)
    directory = path.parent
    root = Path(run_dir).resolve()
    pattern = re.escape(f'group-split-{index:03d}') + r'(?:-[1-9][0-9]*)?'
    if directory.parent != root or not re.fullmatch(pattern, directory.name) or path.name != 'split.manifest.json':
        raise ConfigError('Duplicate Audit split manifest path is outside the generated split directory.')
    manifest_bytes = _read_generated(path, directory)
    try:
        persisted = json.loads(manifest_bytes.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ConfigError(f'Duplicate Audit split manifest is invalid: {exc}') from exc
    if persisted != manifest:
        raise ConfigError('Duplicate Audit persisted SplitManifest differs from the executor-generated manifest.')
    if set(partitions) != set(PARTITIONS) or not isinstance(counts.get('partitions'), dict):
        raise ConfigError('Duplicate Audit SplitManifest must contain exactly the three generated partitions.')
    all_rows: list[dict[str, str]] = []
    fields: list[str] | None = None
    total_bytes = 0
    for name in PARTITIONS:
        ref = partitions[name]
        expected = directory / f'{name}.csv'
        count_record = counts['partitions'].get(name)
        if not isinstance(ref, dict) or not isinstance(count_record, dict):
            raise ConfigError('Duplicate Audit partition reference or count is invalid.')
        ref_path = ref.get('path')
        provenance = ref.get('provenance')
        expected_count = count_record.get('examples')
        if (
            not isinstance(ref_path, str) or Path(ref_path) != expected
            or ref.get('kind') != 'dataset' or ref.get('version') != 1
            or ref.get('manifest_format') != 'csv' or ref.get('digest_algorithm') != 'sha256'
            or ref.get('digest_verified') is not True or type(expected_count) is not int
            or expected_count < 0 or ref.get('example_count') != expected_count
            or not isinstance(provenance, dict) or provenance.get('partition') != name
            or provenance.get('operation_id') != operation_id
        ):
            raise ConfigError('Duplicate Audit partition snapshot path, reference, provenance or count is invalid.')
        data = _read_generated(expected, directory)
        total_bytes += len(data)
        if total_bytes > MAX_SNAPSHOT_BYTES:
            raise ConfigError('Duplicate Audit combined split snapshots exceed the size limit.')
        if hashlib.sha256(data).hexdigest() != ref.get('digest'):
            raise ConfigError(f'Duplicate Audit {name} snapshot SHA256 mismatch.')
        try:
            reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
            names = list(reader.fieldnames or [])
            if not names or any(not isinstance(item, str) or not item for item in names) or len(set(names)) != len(names) or 'split' not in names:
                raise ConfigError('Duplicate Audit split snapshot has invalid CSV headers.')
            if fields is None:
                fields = names
            elif fields != names:
                raise ConfigError('Duplicate Audit split snapshot headers differ.')
            part: list[dict[str, str]] = []
            for row in reader:
                if any(not isinstance(key, str) or not isinstance(value, str) for key, value in row.items()) or row.get('split') != name:
                    raise ConfigError(f'Duplicate Audit {name} snapshot has malformed rows or incorrect split labels.')
                part.append(dict(row))
                if len(all_rows) + len(part) > max_rows:
                    raise ConfigError('Duplicate Audit row limit exceeded; required analysis was not performed.')
        except (UnicodeDecodeError, csv.Error) as exc:
            raise ConfigError(f'Duplicate Audit cannot parse {name} snapshot: {exc}') from exc
        if len(part) != expected_count:
            raise ConfigError(f'Duplicate Audit {name} snapshot row count mismatch.')
        all_rows.extend(part)
    if type(counts.get('input_examples')) is not int or len(all_rows) != counts['input_examples']:
        raise ConfigError('Duplicate Audit split input count does not match the verified partition counts.')
    return all_rows, fields or [], {
        'kind': 'last_split_all', 'split_manifest_path': str(path),
        'split_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'split_operation_id': operation_id, 'split_operation_index': index,
        'partition_refs': partitions,
        'note': 'These verified snapshots represent rows at the split operation, not subsequent changes to selected rows. They do not configure backend validation.',
    }


def _sig(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (int(info.st_dev), int(info.st_ino), int(info.st_size), int(info.st_mtime_ns), int(info.st_ctime_ns))


def _inspect_file(path: Path, policy: dict[str, Any], sf: Any, usage: dict[str, int]) -> dict[str, Any]:
    result: dict[str, Any] = {'path': str(path), 'size': None, 'sha256': None, 'header': None, 'sig': None, 'changed': False, 'issues': []}
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise OSError('not a regular file')
        signature = _sig(info)
        size = int(info.st_size)
        result.update({'size': size, 'sig': signature})
        if size > policy['max_file_bytes']:
            result['issues'].append(('hash_file_limit', 'The complete source file exceeds max_file_bytes; SHA256 was not computed.'))
        elif usage['hash_bytes'] + size > policy['max_total_file_bytes']:
            result['issues'].append(('hash_total_limit', 'The complete source file exceeds the remaining total hash budget; SHA256 was not computed.'))
        else:
            usage['hash_bytes'] += size
            digest = hashlib.sha256()
            count = 0
            with path.open('rb') as handle:
                if _sig(os.fstat(handle.fileno())) != signature:
                    raise OSError('source changed before hashing')
                while True:
                    block = handle.read(1024 * 1024)
                    if not block:
                        break
                    count += len(block)
                    if count > size:
                        raise OSError('source grew during hashing')
                    digest.update(block)
                if count != size or _sig(os.fstat(handle.fileno())) != signature:
                    raise OSError('source changed during hashing')
            if _sig(path.stat()) != signature:
                raise OSError('source changed after hashing')
            result['sha256'] = digest.hexdigest()
            try:
                header = sf.info(str(path))
                frames, rate, channels = int(header.frames), int(header.samplerate), int(header.channels)
                if frames <= 0 or rate <= 0 or channels <= 0:
                    raise ValueError('empty audio or invalid frame count, rate or channels')
                result['header'] = {
                    'frames': frames, 'sample_rate_hz': rate, 'channels': channels,
                    'format': str(header.format), 'subtype': str(header.subtype),
                    'endian': str(getattr(header, 'endian', 'unknown')),
                }
            except Exception as exc:
                result['issues'].append(('unsupported_or_invalid_audio', f'Soundfile header inspection failed: {exc}'))
            if _sig(path.stat()) != signature:
                result['changed'] = True
                result['sha256'] = None
                result['header'] = None
                result['issues'].append(('source_changed', 'Source changed during header inspection; digest and header are unverified.'))
    except (OSError, ValueError) as exc:
        result['sha256'] = None
        result['header'] = None
        result['issues'].append(('source_read_error', f'Complete source hashing or inspection failed: {exc}'))
    return result


def _cell(row: dict[str, str], name: str) -> str:
    return str(row.get(name) or '').strip()


def _problem(record: dict[str, Any], policy: dict[str, Any], code: str, message: str, phase: str) -> None:
    if policy['error_policy'] == 'error':
        identity = record.get('input_id') or record.get('raw_audio') or 'unknown row'
        raise ConfigError(f'Duplicate Audit {identity!r}: {code}: {message}')
    record['_problems'].append({'code': code, 'severity': 'warning', 'phase': phase, 'message': message})


def _bounds(record: dict[str, Any], policy: dict[str, Any]) -> None:
    row = record['row']
    start_text, end_text = _cell(row, 'start_sec'), _cell(row, 'end_sec')
    bounds: dict[str, Any] = {
        'mode': 'explicit' if start_text or end_text else 'full_file',
        'declared_start_sec': start_text or None, 'declared_end_sec': end_text or None,
        'declared_duration_sec': _cell(row, 'duration_sec') or None,
        'declared_source_duration_sec': _cell(row, 'source_duration_sec') or None,
        'start_ns': None, 'end_ns': None, 'start_frame': None, 'end_frame': None,
        'verified': False,
        'quantization': 'Half-open sample indices use ceil(seconds * sample_rate); unbounded rows use all header frames.',
    }
    record['bounds'] = bounds
    if bool(start_text) != bool(end_text):
        _problem(record, policy, 'incomplete_bounds', 'start_sec and end_sec must both be present or both absent.', 'bounds')
        return
    try:
        start = _seconds_ns(start_text, 'start_sec', allow_zero=True) if start_text else 0
        end = _seconds_ns(end_text, 'end_sec') if end_text else None
        if end is not None and end <= start:
            raise ConfigError('start_sec must be less than end_sec.')
    except ConfigError as exc:
        _problem(record, policy, 'invalid_bounds', str(exc), 'bounds')
        return
    bounds['start_ns'], bounds['end_ns'] = start, end
    file_data = record.get('_file') or {}
    header = file_data.get('header')
    if not header:
        return
    rate, frames = header['sample_rate_hz'], header['frames']
    if end is not None and end * rate > frames * NANO:
        _problem(record, policy, 'bounds_out_of_source', 'end_sec exceeds the probed source duration.', 'bounds')
        return
    first = (start * rate + NANO - 1) // NANO
    last = (end * rate + NANO - 1) // NANO if end is not None else frames
    if first >= last or last > frames:
        _problem(record, policy, 'empty_sample_bounds', 'The declared interval contains no valid audit sample frames.', 'bounds')
        return
    bounds.update({'start_frame': first, 'end_frame': last, 'verified': True})


class _RowProblem(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _prepare_chroma_fp(record: dict[str, Any], policy: dict[str, Any], sf: Any, np: Any, usage: dict[str, int]) -> None:
    record['_chroma_fp'] = None
    record['chroma_fp'] = {'status': 'unverified', 'reason': 'source_or_bounds_unverified'}
    file_data = record.get('_file') or {}
    header, bounds = file_data.get('header'), record['bounds']
    if not file_data.get('sha256') or not header or not bounds.get('verified'):
        return

    def reject(code: str, message: str) -> None:
        record['chroma_fp'] = {'status': 'unverified', 'reason': code}
        _problem(record, policy, code, message, 'audio')

    rate, channels = int(header['sample_rate_hz']), int(header['channels'])
    first, last = int(bounds['start_frame']), int(bounds['end_frame'])
    length = last - first
    if rate < 1000 or rate > 192000 or channels > 8:
        reject('chroma_unsupported_format', 'Perceptual chroma comparison supports sample rates 1000..192000 Hz and at most 8 channels.')
        return
    if length <= 0:
        reject('chroma_empty_bounds', 'The bounded row contains no frames to fingerprint.')
        return
    if length * NANO > policy['max_audio_ns'] * rate:
        reject('chroma_duration_limit', 'The complete bounded row exceeds max_audio_seconds; no shortened row was analyzed.')
        return
    decoded_values = length * channels
    if usage['decoded_samples'] + decoded_values > policy['max_total_decode_samples']:
        reject('chroma_decode_limit', 'The complete row exceeds the remaining decoded-sample budget.')
        return
    usage['decoded_samples'] += decoded_values
    try:
        with sf.SoundFile(record['_path'], mode='r') as handle:
            if (int(handle.frames), int(handle.samplerate), int(handle.channels)) != (header['frames'], rate, channels):
                raise _RowProblem('source_changed', 'Source header changed between hashing and decoding.')
            handle.seek(first)
            audio_data = handle.read(length, dtype='float32', always_2d=True)
            if len(audio_data) != length:
                raise _RowProblem('chroma_read_error', 'Decoder returned fewer frames than the complete requested interval.')
            if not bool(np.isfinite(audio_data).all()):
                raise _RowProblem('chroma_non_finite', 'At least one source channel contains a non-finite decoded sample.')
        record['_chroma_fp'] = compute_chroma_fingerprint(audio_data, rate)
        record['chroma_fp'] = {'status': 'computed', 'sample_rate_hz': rate}
    except _RowProblem as exc:
        reject(exc.code, exc.message)
    except (OSError, ValueError, RuntimeError, ConfigError) as exc:
        reject('chroma_fp_unverified', f'Perceptual chroma fingerprint failed: {exc}')


def _prepare_pcm(record: dict[str, Any], policy: dict[str, Any], sf: Any, np: Any, usage: dict[str, int]) -> None:
    record['_pcm'] = None
    record['pcm'] = {'status': 'unverified', 'reason': 'source_or_bounds_unverified'}
    file_data = record.get('_file') or {}
    header, bounds = file_data.get('header'), record['bounds']
    if not file_data.get('sha256') or not header or not bounds['verified']:
        return

    def reject(code: str, message: str) -> None:
        record['pcm'] = {'status': 'unverified', 'reason': code}
        _problem(record, policy, code, message, 'pcm')

    rate, channels = header['sample_rate_hz'], header['channels']
    first, last = bounds['start_frame'], bounds['end_frame']
    length = last - first
    if rate < 1000 or rate > 192000 or channels > 8:
        reject('pcm_unsupported_format', 'PCM comparison supports sample rates 1000..192000 Hz and at most 8 channels; source-byte evidence remains separate.')
        return
    if length * NANO > policy['max_audio_ns'] * rate:
        reject('pcm_duration_limit', 'The complete bounded row exceeds max_audio_seconds; no shortened row was analyzed.')
        return
    stride = max(1, rate // 2000)
    points = (length + stride - 1) // stride
    denominator = NANO * stride
    window = (policy['window_ns'] * rate + denominator - 1) // denominator
    hop = (policy['hop_ns'] * rate + denominator - 1) // denominator
    if window < 16:
        reject('pcm_window_too_small', 'The configured window has fewer than 16 decimated points at this rate.')
        return
    if points < window:
        reject('pcm_too_short', 'The row cannot contain a full PCM window; no score was assigned.')
        return
    count = 1 + (points - window) // hop
    if count > policy['max_windows_per_row']:
        reject('pcm_window_limit', 'The complete window grid exceeds max_windows_per_row; no partial grid was analyzed.')
        return
    decoded_values = length * channels
    if usage['decoded_samples'] + decoded_values > policy['max_total_decode_samples']:
        reject('pcm_decode_limit', 'The complete row exceeds the remaining decoded-sample budget.')
        return
    if usage['pcm_points'] + points > policy['max_total_pcm_points']:
        reject('pcm_points_limit', 'The complete row exceeds the remaining stored-PCM budget.')
        return
    usage['decoded_samples'] += decoded_values
    usage['pcm_points'] += points
    try:
        signal = np.empty(points, dtype=np.float64)
        written = 0
        with sf.SoundFile(record['_path'], mode='r') as handle:
            if (int(handle.frames), int(handle.samplerate), int(handle.channels)) != (header['frames'], rate, channels):
                raise _RowProblem('source_changed', 'Source header changed between hashing and decoding.')
            handle.seek(first)
            for offset in range(0, length, 65536):
                wanted = min(65536, length - offset)
                block = handle.read(wanted, dtype='float32', always_2d=True)
                if len(block) != wanted:
                    raise _RowProblem('pcm_read_error', 'Decoder returned fewer frames than the complete requested interval.')
                if not bool(np.isfinite(block).all()):
                    raise _RowProblem('pcm_non_finite', 'At least one source channel contains a non-finite decoded sample.')
                selected = block[(-offset) % stride::stride].mean(axis=1, dtype=np.float64)
                signal[written:written + len(selected)] = selected
                written += len(selected)
        if written != points:
            raise _RowProblem('pcm_read_error', 'Decimation did not cover the requested interval as expected.')
        if _sig(Path(record['_path']).stat()) != file_data['sig']:
            raise _RowProblem('source_changed', 'Source changed during PCM decoding.')
    except _RowProblem as exc:
        if exc.code == 'source_changed':
            file_data['changed'] = True
        reject(exc.code, exc.message)
        return
    except Exception as exc:
        reject('pcm_read_error', f'Local PCM decoding failed: {exc}')
        return
    windows: list[tuple[int, float, float]] = []
    invalid = 0
    for number in range(count):
        start = number * hop
        values = signal[start:start + window]
        mean = float(values.mean())
        centered = values - mean
        norm = math.sqrt(float(np.dot(centered, centered)))
        if norm / math.sqrt(window) <= PCM_RMS_FLOOR:
            invalid += 1
        else:
            windows.append((start, mean, norm))
    last_end = min(length, ((count - 1) * hop + window - 1) * stride + 1)
    record['_pcm'] = {'signal': signal, 'windows': windows, 'window_points': window, 'stride_frames': stride}
    record['pcm'] = {
        'status': 'partial' if invalid else 'complete_grid', 'stride_frames': stride,
        'window_points': window, 'hop_points': hop, 'grid_windows': count,
        'valid_windows': len(windows), 'silent_or_constant_windows': invalid,
        'tail_after_last_window_frames': length - last_end,
    }
    if invalid:
        _problem(record, policy, 'pcm_silent_or_constant_windows', 'Silent, constant or channel-cancelled windows were excluded and are unverified; they never receive a score.', 'pcm')


def _same_physical(left: dict[str, Any], right: dict[str, Any]) -> bool | None:
    first, second = (left.get('_file') or {}).get('sig'), (right.get('_file') or {}).get('sig')
    if first is None or second is None:
        return None
    if left.get('_path') == right.get('_path'):
        return True
    return bool(first[1] and second[1] and first[:2] == second[:2])


def _same_interval(left: dict[str, Any], right: dict[str, Any]) -> bool | None:
    first, second = left['bounds'], right['bounds']
    if not first['verified'] or not second['verified'] or first['mode'] != second['mode']:
        return None
    if first['mode'] == 'full_file':
        return True
    return (first['start_ns'], first['end_ns']) == (second['start_ns'], second['end_ns'])


def _relations(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    groups = sorted(set(left['_groups']) & set(right['_groups']))
    parents = sorted(set(left['_parents']) & set(right['_parents']))
    links = [
        {'parent_row_id': left['row_id'], 'child_row_id': right['row_id'], 'value': value}
        for value in sorted(set(left['_ids']) & set(right['_parents']))
    ]
    links.extend(
        {'parent_row_id': right['row_id'], 'child_row_id': left['row_id'], 'value': value}
        for value in sorted(set(right['_ids']) & set(left['_parents']))
    )
    links.sort(key=lambda item: (item['parent_row_id'], item['child_row_id'], item['value']))
    group_status = 'shared_recorded' if groups else ('no_shared_recorded_value' if left['_groups'] and right['_groups'] else 'unknown')
    parent_status = 'shared_recorded' if parents or links else ('no_shared_recorded_value' if left['_parents'] and right['_parents'] else 'unknown')
    return {'group_status': group_status, 'shared_groups': groups, 'parent_status': parent_status, 'shared_parents': parents, 'direct_parent_links': links}


def _cross_split(left: dict[str, Any], right: dict[str, Any]) -> str:
    first, second = left['_split_label'], right['_split_label']
    if first is None or second is None:
        return 'unknown'
    return 'same_split' if first == second else 'cross_split'


def _best_pcm(left: dict[str, Any], right: dict[str, Any], np: Any) -> tuple[float, int, int]:
    first, second = left['_pcm'], right['_pcm']
    width = first['window_points']
    best: float | None = None
    best_left = best_right = 0
    for left_start, left_mean, left_norm in first['windows']:
        left_values = first['signal'][left_start:left_start + width] - left_mean
        for right_start, right_mean, right_norm in second['windows']:
            right_values = second['signal'][right_start:right_start + width] - right_mean
            score = float(np.dot(left_values, right_values)) / (left_norm * right_norm)
            score = round(max(-1.0, min(1.0, score)), 12)
            if best is None or score > best:
                best, best_left, best_right = score, left_start, right_start
    if best is None:
        raise ConfigError('Duplicate Audit internal error: no valid PCM window comparison.')
    return best, best_left, best_right


def _window_evidence(record: dict[str, Any], start: int) -> dict[str, Any]:
    pcm = record['_pcm']
    header = record['_file']['header']
    rate = header['sample_rate_hz']
    first = record['bounds']['start_frame'] + start * pcm['stride_frames']
    last = first + (pcm['window_points'] - 1) * pcm['stride_frames'] + 1
    return {
        'row_id': record['row_id'], 'audio_path': record['_path'],
        'source_file_sha256': record['_file']['sha256'], 'sample_rate_hz': rate,
        'channels': header['channels'], 'bounds': record['bounds'],
        'window_start_frame': first, 'window_end_frame_exclusive': last,
        'window_start_sec': first / rate, 'window_end_sec': last / rate,
        'window_start_in_row_frames': start * pcm['stride_frames'],
    }


def _groups(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for candidate in candidates:
        first, second = candidate['row_ids']
        parent.setdefault(first, first)
        parent.setdefault(second, second)
        a, b = find(first), find(second)
        if a != b:
            small, large = sorted((a, b))
            parent[large] = small
    components: dict[str, list[str]] = {}
    for value in sorted(parent):
        components.setdefault(find(value), []).append(value)
    result = []
    for members in components.values():
        member_set = set(members)
        edges = [item for item in candidates if item['row_ids'][0] in member_set and item['row_ids'][1] in member_set]
        ids = sorted(item['candidate_id'] for item in edges)
        result.append({
            'group_id': _identity('candidate-group', {'row_ids': members, 'candidate_ids': ids}),
            'row_ids': members, 'candidate_ids': ids, 'pair_ids': sorted({item['pair_id'] for item in edges}),
            'note': 'Connected active candidate evidence, not an equivalence class or a dataset rewrite.',
        })
    return sorted(result, key=lambda item: item['group_id'])


def _reserve_directory(run_dir: Path, index: int) -> Path:
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f'duplicate-audit-{index:03d}'
    number = 0
    while True:
        directory = root / (stem if number == 0 else f'{stem}-{number}')
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            number += 1


def _write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def materialize_duplicate_audit(
    rows: list[dict[str, str]], fieldnames: list[str], params: dict[str, Any], *,
    source: Path, source_digest: str, source_count: int, input_lineage_id: str,
    operation_id: str, operation_index: int, run_dir: Path,
    normalize_rows: Callable[[list[dict[str, str]]], list[dict[str, str]]],
    split_manifest: dict[str, Any] | None, split_operation_index: int | None,
    split_operation_id: str | None,
) -> dict[str, Any]:
    policy = validate_duplicate_audit_params(params)
    if policy['scope'] == 'last_split_all':
        selected, fields, origin = _verified_last_split(split_manifest, split_operation_index, split_operation_id, run_dir, policy['max_rows'])
    else:
        selected = [dict(row) for row in rows]
        fields = list(fieldnames)
        origin = {'kind': 'current_rows', 'note': 'In-memory rows at this ordered operation; existing literal split labels are not backend validation bindings.'}
    if len(selected) > policy['max_rows']:
        raise ConfigError('Duplicate Audit row limit exceeded; required analysis was not performed.')
    if not fields or any(not isinstance(name, str) or not name for name in fields) or len(set(fields)) != len(fields):
        raise ConfigError('Duplicate Audit requires nonempty, unique CSV headers.')
    if len(fields) > 256:
        raise ConfigError('Duplicate Audit CSV column limit exceeded.')
    chars = sum(len(name) for name in fields)
    for row in selected:
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in row.items()):
            raise ConfigError('Duplicate Audit encountered a malformed CSV row or non-string cell.')
        if any(len(value) > 65536 for value in row.values()):
            raise ConfigError('Duplicate Audit CSV cell limit exceeded.')
        chars += sum(len(key) + len(value) for key, value in row.items())
    if chars > MAX_METADATA_CHARS:
        raise ConfigError('Duplicate Audit CSV metadata limit exceeded; required analysis was not performed.')
    for name in sorted({key for row in selected for key in row}):
        if name not in fields:
            fields.append(name)
    if len(fields) > 256:
        raise ConfigError('Duplicate Audit CSV column limit exceeded.')
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ConfigError('Duplicate Audit requires the existing soundfile package for audio inspection.') from exc
    np = None
    if policy['method'] in ('exact_source_and_pcm', 'perceptual_chroma_fp'):
        try:
            import numpy as np
        except ImportError as exc:
            raise ConfigError('Duplicate Audit audio comparison requires the existing numpy package.') from exc

    records: list[dict[str, Any]] = []
    for row in selected:
        raw_audio = _cell(row, 'audio_path')
        safe = dict(row)
        unsafe = {
            key: value for key, value in row.items()
            if (key == 'audio_path' or key.casefold().endswith('_path'))
            and (chr(0) in value or '://' in value)
        }
        for key in unsafe:
            safe[key] = ''
        normalization_error = None
        try:
            normalized = normalize_rows([safe])[0]
            normalized.update(unsafe)
        except (OSError, ValueError, RuntimeError) as exc:
            normalized = dict(row)
            normalization_error = str(exc)
        input_id = _cell(row, policy['id_column']) or None
        record: dict[str, Any] = {
            'row': normalized, 'raw_audio': raw_audio, 'input_id': input_id,
            '_path': None, '_file': None, '_pcm': None, '_chroma_fp': None, '_problems': [],
            'pcm': {'status': 'not_requested' if policy['method'] != 'exact_source_and_pcm' else 'unverified'},
            'chroma_fp': {'status': 'not_requested' if policy['method'] != 'perceptual_chroma_fp' else 'unverified'},
        }
        if normalization_error:
            _problem(record, policy, 'path_normalization_failed', normalization_error, 'input')
        if not raw_audio:
            _problem(record, policy, 'missing_audio_path', 'audio_path is required.', 'input')
        elif chr(0) in raw_audio or '://' in raw_audio:
            _problem(record, policy, 'invalid_audio_path', 'audio_path must be a local path without a null.', 'input')
        else:
            try:
                audio = Path(raw_audio)
                if not audio.is_absolute():
                    audio = source.parent / audio
                audio = audio.resolve(strict=True)
                if not audio.is_file():
                    raise OSError('not a regular file')
                record['_path'] = str(audio)
            except (OSError, ValueError, RuntimeError) as exc:
                _problem(record, policy, 'missing_or_invalid_audio_file', f'Cannot resolve the local audio file: {exc}', 'input')
        records.append(record)
    records.sort(key=lambda item: (_canonical(item['row']), item['raw_audio']))
    usage = {'hash_bytes': 0, 'decoded_samples': 0, 'pcm_points': 0, 'window_comparisons': 0, 'correlation_work': 0}
    files = {
        path: _inspect_file(Path(path), policy, sf, usage)
        for path in sorted({item['_path'] for item in records if item['_path'] is not None})
    }
    id_columns = list(dict.fromkeys([policy['id_column'], 'id']))
    group_columns = list(dict.fromkeys([policy['group_column'], 'group_id']))
    parent_columns = [name for name in dict.fromkeys([
        policy['parent_column'], policy['source_parent_column'], 'parent_id', 'source_parent_id',
        'source_parent', 'source_id', 'region_ancestor_id',
    ]) if name and name not in id_columns]
    for record in records:
        record['_file'] = files.get(record['_path'])
        for code, message in (record['_file'] or {}).get('issues', []):
            _problem(record, policy, code, message, 'source')
        identity_columns = list(dict.fromkeys([*id_columns, *group_columns, *parent_columns, policy['split_column']]))
        if any(chr(0) in _cell(record['row'], name) for name in identity_columns):
            _problem(record, policy, 'invalid_identity', 'A recorded identity or split label contains a null and is not used.', 'identity')
        def values(names: list[str]) -> list[str]:
            return sorted({value for name in names if (value := _cell(record['row'], name)) and chr(0) not in value})
        record['_ids'] = values(id_columns)
        record['_groups'] = values(group_columns)
        record['_parents'] = values(parent_columns)
        if record['input_id'] and chr(0) in record['input_id']:
            record['input_id'] = None
        split_raw = _cell(record['row'], policy['split_column'])
        record['_split_raw'] = split_raw
        record['_split_label'] = split_raw if split_raw in PARTITIONS else None
        _bounds(record, policy)
        if policy['method'] == 'exact_source_and_pcm':
            _prepare_pcm(record, policy, sf, np, usage)
        elif policy['method'] == 'perceptual_chroma_fp':
            _prepare_chroma_fp(record, policy, sf, np, usage)
    for path, file_data in files.items():
        try:
            changed = file_data['sig'] is not None and _sig(Path(path).stat()) != file_data['sig']
        except OSError:
            changed = True
        if changed or file_data['changed']:
            file_data.update({'sha256': None, 'header': None, 'sig': None})
            for record in records:
                if record['_path'] == path:
                    record['bounds']['verified'] = False
                    record['_pcm'] = None
                    record['pcm'] = {'status': 'unverified', 'reason': 'source_changed'}
                    if policy['method'] == 'perceptual_chroma_fp':
                        record['_chroma_fp'] = None
                        record['chroma_fp'] = {'status': 'unverified', 'reason': 'source_changed'}
                    _problem(record, policy, 'source_changed', 'Source changed during the audit; source digest, bounds and PCM are unverified.', 'source')

    occurrences: Counter[str] = Counter()
    for record in records:
        identity_data = {
            'normalized_row': record['row'], 'input_audio_path': record['raw_audio'],
            'resolved_audio_path': record['_path'],
            'source_file_sha256': (record['_file'] or {}).get('sha256'), 'bounds': record['bounds'],
        }
        key = _canonical(identity_data)
        occurrences[key] += 1
        record['row_id'] = _identity('audit-row', {'record': identity_data, 'occurrence': occurrences[key]})
    records.sort(key=lambda item: item['row_id'])
    issues: list[dict[str, Any]] = []
    for record in records:
        for problem in record['_problems']:
            issues.append({**problem, 'row_id': record['row_id'], 'input_id': record['input_id']})
    missing_ids = [item['row_id'] for item in records if not item['input_id']]
    duplicate_ids = Counter(item['input_id'] for item in records if item['input_id'])
    if missing_ids:
        issues.append({'code': 'missing_id', 'severity': 'warning', 'row_ids': missing_ids, 'message': 'Configured example IDs are missing; row identities use recorded content, paths and verified source digests instead.'})
    for value, count in sorted(duplicate_ids.items()):
        if count > 1:
            issues.append({'code': 'duplicate_id', 'severity': 'warning', 'input_id': value, 'count': count, 'row_ids': [item['row_id'] for item in records if item['input_id'] == value], 'message': 'The recorded ID is not unique; parent links are literal evidence, not proof.'})
    for code, predicate, message in (
        ('unknown_split', lambda item: item['_split_label'] is None, 'Missing or unrecognized split labels make cross-split status unknown.'),
        ('missing_group', lambda item: not item['_groups'], 'Missing recorded groups make group status unknown.'),
        ('missing_parent', lambda item: not item['_parents'], 'Missing recorded parents make parent status unknown unless a direct recorded link exists.'),
    ):
        affected = [item['row_id'] for item in records if predicate(item)]
        if affected:
            issues.append({'code': code, 'severity': 'warning', 'row_ids': affected, 'message': message})
    if len(records) < 2:
        issues.append({'code': 'insufficient_rows', 'severity': 'warning', 'message': 'Fewer than two rows cannot establish pairwise duplicate or leakage coverage.'})

    candidates: list[dict[str, Any]] = []
    same_source_pairs: list[dict[str, Any]] = []
    recorded_cross_split: list[dict[str, Any]] = []
    unverified_pcm_pairs: list[dict[str, Any]] = []
    evaluated_pcm_pairs = 0
    omitted_indexed_pairs = 0
    omitted_unverified_pcm_pairs = 0
    max_candidate_pairs = int(policy.get('max_candidate_pairs', MAX_INDEXED_CANDIDATE_PAIRS))

    if policy['method'] == 'exact_source_and_pcm':
        if len(records) > MAX_EXHAUSTIVE_PCM_ROWS:
            raise ConfigError(
                f'Duplicate Audit exact_source_and_pcm supports at most {MAX_EXHAUSTIVE_PCM_ROWS} rows '
                f'(received {len(records)}); use exact_source or perceptual_chroma_fp for larger datasets.'
            )
        pair_iter = ((i, j) for i in range(len(records)) for j in range(i + 1, len(records)))
    else:
        # Indexed O(N + K) candidate pair discovery for exact_source / perceptual_chroma_fp with bounded pair budget.
        buckets: dict[tuple[str, Any], list[int]] = {}
        id_index: dict[str, list[int]] = {}
        parent_index: dict[str, list[int]] = {}
        for idx, rec in enumerate(records):
            finfo = rec.get('_file') or {}
            sig = finfo.get('sig')
            if sig is not None:
                if rec.get('_path'):
                    buckets.setdefault(('path', rec['_path']), []).append(idx)
                if sig[1]:
                    buckets.setdefault(('inode', sig[:2]), []).append(idx)
            if finfo.get('sha256'):
                buckets.setdefault(('sha', finfo['sha256']), []).append(idx)
            for val in rec['_groups']:
                buckets.setdefault(('grp', val), []).append(idx)
            for val in rec['_parents']:
                buckets.setdefault(('par', val), []).append(idx)
                parent_index.setdefault(val, []).append(idx)
            for val in rec['_ids']:
                id_index.setdefault(val, []).append(idx)
        indexed_pairs: set[tuple[int, int]] = set()
        for members in buckets.values():
            n_m = len(members)
            if n_m > 1:
                if len(indexed_pairs) >= max_candidate_pairs:
                    omitted_indexed_pairs += (n_m * (n_m - 1)) // 2
                    continue
                for p_i in range(n_m):
                    u = members[p_i]
                    for p_j in range(p_i + 1, n_m):
                        pair = (u, members[p_j]) if u < members[p_j] else (members[p_j], u)
                        if pair not in indexed_pairs:
                            if len(indexed_pairs) >= max_candidate_pairs:
                                omitted_indexed_pairs += 1
                            else:
                                indexed_pairs.add(pair)
        for val, id_rows in id_index.items():
            for p_row in parent_index.get(val, ()):
                for i_row in id_rows:
                    if i_row != p_row:
                        pair = (i_row, p_row) if i_row < p_row else (p_row, i_row)
                        if pair not in indexed_pairs:
                            if len(indexed_pairs) >= max_candidate_pairs:
                                omitted_indexed_pairs += 1
                            else:
                                indexed_pairs.add(pair)
        if omitted_indexed_pairs > 0:
            issues.append({
                'code': 'indexed_pair_budget_exceeded',
                'severity': 'warning',
                'omitted_pairs': omitted_indexed_pairs,
                'max_candidate_pairs': max_candidate_pairs,
                'message': f'Indexed candidate discovery hit the pair budget ({max_candidate_pairs}); {omitted_indexed_pairs} additional pair(s) were omitted and the audit is incomplete.',
            })
        pair_iter = iter(sorted(indexed_pairs))

    for pos_left, pos_right in pair_iter:
        left, right = records[pos_left], records[pos_right]
        row_ids = [left['row_id'], right['row_id']]
        pair_id = _identity('pair', {'row_ids': row_ids})
        cross = _cross_split(left, right)
        relation = _relations(left, right)
        physical = _same_physical(left, right)
        if physical is True:
            first, second = left['bounds'], right['bounds']
            overlap = None
            rate = ((left.get('_file') or {}).get('header') or {}).get('sample_rate_hz')
            if first['verified'] and second['verified'] and rate:
                overlap_frames = max(0, min(first['end_frame'], second['end_frame']) - max(first['start_frame'], second['start_frame']))
                overlap = {'frames': overlap_frames, 'seconds': overlap_frames / rate, 'sample_rate_hz': rate}
            same_source_pairs.append({'pair_id': pair_id, 'row_ids': row_ids, 'cross_split': cross, 'same_physical_file': True, 'overlap': overlap, 'bounds': [first, second], 'note': 'Overlap is calculated from audit frame bounds on the same physical source, not asserted backend consumption.'})
        if cross == 'cross_split' and (relation['group_status'] == 'shared_recorded' or relation['parent_status'] == 'shared_recorded'):
            recorded_cross_split.append({'pair_id': pair_id, 'row_ids': row_ids, 'recorded_identity': relation})
        left_file, right_file = left.get('_file') or {}, right.get('_file') or {}
        digest = left_file.get('sha256')
        if digest and digest == right_file.get('sha256'):
            candidates.append({
                'candidate_id': _identity('candidate', {'pair_id': pair_id, 'method': 'source_sha256', 'version': 1}),
                'pair_id': pair_id, 'row_ids': row_ids, 'method': 'source_sha256', 'method_version': 1,
                'score': None, 'threshold': None, 'cross_split': cross, 'recorded_identity': relation,
                'evidence': {'source_file_sha256': digest, 'source_byte_counts': [left_file.get('size'), right_file.get('size')],
                    'digest_scope': SOURCE_DIGEST_SCOPE, 'same_physical_file': physical,
                    'same_reference_interval': _same_interval(left, right), 'bounds': [left['bounds'], right['bounds']],
                    'consumed_audio_equality': 'not_asserted'},
            })
        if policy['method'] != 'exact_source_and_pcm':
            continue
        first_pcm, second_pcm = left['_pcm'], right['_pcm']
        reason = None
        required_comparisons = required_work = 0
        if not first_pcm or not second_pcm or not first_pcm['windows'] or not second_pcm['windows']:
            reason = 'pcm_row_unverified'
        elif left_file['header']['sample_rate_hz'] != right_file['header']['sample_rate_hz']:
            reason = 'pcm_sample_rate_mismatch'
        else:
            required_comparisons = len(first_pcm['windows']) * len(second_pcm['windows'])
            required_work = required_comparisons * first_pcm['window_points']
            if (usage['window_comparisons'] + required_comparisons > policy['max_window_comparisons']
                    or usage['correlation_work'] + required_work > policy['max_correlation_work']):
                reason = 'pcm_pair_budget'
        if reason:
            if len(unverified_pcm_pairs) < MAX_REPORTED_UNVERIFIED_PAIRS:
                unverified_pcm_pairs.append({'pair_id': pair_id, 'row_ids': row_ids, 'reason': reason, 'required_window_comparisons': required_comparisons, 'required_correlation_points': required_work})
                issues.append({'code': reason, 'severity': 'warning', 'pair_id': pair_id, 'message': 'The pair was not fully evaluated by the requested PCM method.'})
            else:
                omitted_unverified_pcm_pairs += 1
            continue
        usage['window_comparisons'] += required_comparisons
        usage['correlation_work'] += required_work
        score, left_start, right_start = _best_pcm(left, right, np)
        evaluated_pcm_pairs += 1
        partial = left['pcm']['status'] == 'partial' or right['pcm']['status'] == 'partial'
        if partial:
            unverified_pcm_pairs.append({'pair_id': pair_id, 'row_ids': row_ids, 'reason': 'pcm_invalid_windows', 'required_window_comparisons': required_comparisons, 'required_correlation_points': required_work})
        if score >= policy['threshold']:
            candidates.append({
                'candidate_id': _identity('candidate', {'pair_id': pair_id, 'method': 'pcm_window_pearson', 'version': 1, 'window_ns': policy['window_ns'], 'hop_ns': policy['hop_ns']}),
                'pair_id': pair_id, 'row_ids': row_ids, 'method': 'pcm_window_pearson', 'method_version': 1,
                'score': score, 'threshold': policy['threshold'], 'cross_split': cross, 'recorded_identity': relation,
                'evidence': {'metric': 'maximum rounded Pearson correlation of valid centered mono grid windows',
                    'windows': [_window_evidence(left, left_start), _window_evidence(right, right_start)],
                    'window_comparisons': required_comparisons, 'partial_due_to_invalid_windows': partial,
                    'interpretation': 'Candidate for human review, not an exact match or a calibrated probability.'},
            })
    if omitted_unverified_pcm_pairs > 0:
        issues.append({
            'code': 'pcm_unverified_pairs_truncated',
            'severity': 'warning',
            'omitted_pairs': omitted_unverified_pcm_pairs,
            'message': f'Omitted {omitted_unverified_pcm_pairs} additional unverified PCM pair diagnostic(s) after hitting the report cap ({MAX_REPORTED_UNVERIFIED_PAIRS}).',
        })
    chroma_computed = 0
    chroma_matched_pairs = 0
    chroma_budget_exceeded = False
    if policy['method'] == 'perceptual_chroma_fp':
        indexed_fps = [(idx, item['_chroma_fp']) for idx, item in enumerate(records) if item.get('_chroma_fp') is not None]
        chroma_computed = len(indexed_fps)
        if chroma_computed >= 2:
            fp_matches = chunked_cosine_duplicate_search(
                [fp for _idx, fp in indexed_fps],
                threshold=policy['threshold'],
                max_matches=max_candidate_pairs,
            )
            if len(fp_matches) >= max_candidate_pairs:
                chroma_budget_exceeded = True
                issues.append({
                    'code': 'chroma_pair_budget_exceeded',
                    'severity': 'warning',
                    'max_candidate_pairs': max_candidate_pairs,
                    'message': f'Perceptual chroma duplicate search reached the candidate pair cap ({max_candidate_pairs}); audit marked incomplete.',
                })
            for pos_a, pos_b, sim in fp_matches:
                idx_a, idx_b = indexed_fps[pos_a][0], indexed_fps[pos_b][0]
                if idx_a > idx_b:
                    idx_a, idx_b = idx_b, idx_a
                left, right = records[idx_a], records[idx_b]
                row_ids = [left['row_id'], right['row_id']]
                pair_id = _identity('pair', {'row_ids': row_ids})
                chroma_matched_pairs += 1
                candidates.append({
                    'candidate_id': _identity('candidate', {'pair_id': pair_id, 'method': 'perceptual_chroma_fp', 'version': 1}),
                    'pair_id': pair_id, 'row_ids': row_ids, 'method': 'perceptual_chroma_fp', 'method_version': 1,
                    'score': round(float(sim), 12), 'threshold': policy['threshold'],
                    'cross_split': _cross_split(left, right), 'recorded_identity': _relations(left, right),
                    'evidence': {'metric': 'cosine similarity of L2-normalized 16x12 perceptual chroma fingerprint via exact tiled search',
                        'same_physical_file': _same_physical(left, right), 'bounds': [left['bounds'], right['bounds']],
                        'interpretation': 'Perceptual near-duplicate candidate for human review, not an exact match.'},
                })
    candidates.sort(key=lambda item: item['candidate_id'])
    known = {item['candidate_id'] for item in candidates}
    unknown_rejections = sorted(set(policy['rejected_candidate_ids']) - known)
    if unknown_rejections:
        raise ConfigError(f'Duplicate Audit rejected candidate IDs are unknown in this scope, method, threshold or source content: {unknown_rejections[:10]}; no decisions were applied.')
    rejected = set(policy['rejected_candidate_ids'])
    for candidate in candidates:
        is_rejected = candidate['candidate_id'] in rejected
        candidate['decision'] = {'status': 'rejected' if is_rejected else 'active_unreviewed', 'source': 'rejected_candidate_ids parameter' if is_rejected else 'no human decision supplied'}
    active = [item for item in candidates if item['candidate_id'] not in rejected]
    groups = _groups(active)
    issues.sort(key=lambda item: (item['code'], str(item.get('row_id', '')), str(item.get('pair_id', '')), str(item.get('input_id', ''))))
    same_source_pairs.sort(key=lambda item: item['pair_id'])
    recorded_cross_split.sort(key=lambda item: item['pair_id'])
    unverified_pcm_pairs.sort(key=lambda item: item['pair_id'])
    exact_verified = sum(bool((item.get('_file') or {}).get('sha256')) for item in records)
    pcm_incomplete = any(item['pcm']['status'] != 'complete_grid' for item in records) or bool(unverified_pcm_pairs) or len(records) < 2
    status = 'incomplete' if issues or unverified_pcm_pairs or exact_verified != len(records) else 'review'
    fingerprint = _identity('duplicate-audit', {
        'version': VERSION, 'policy': policy, 'row_ids': [item['row_id'] for item in records],
        'candidates': candidates, 'same_source_pairs': same_source_pairs,
        'recorded_cross_split_pairs': recorded_cross_split, 'unverified_pcm_pairs': unverified_pcm_pairs,
    })
    public_rows = []
    for record in records:
        file_data = record.get('_file') or {}
        header = file_data.get('header') or {}
        signature = file_data.get('sig')
        public_rows.append({
            'row_id': record['row_id'], 'input_id': record['input_id'], 'recorded_ids': record['_ids'],
            'recorded_groups': record['_groups'], 'recorded_parents': record['_parents'],
            'split': {'raw': record['_split_raw'], 'label': record['_split_label'], 'status': 'known' if record['_split_label'] else 'unknown'},
            'audio': {'input_audio_path': record['raw_audio'], 'resolved_audio_path': record['_path'],
                'source_file_size': file_data.get('size'), 'source_file_sha256': file_data.get('sha256'),
                'sha256_verified': bool(file_data.get('sha256')), 'digest_scope': SOURCE_DIGEST_SCOPE,
                'physical_identity': {'device': signature[0], 'inode': signature[1]} if signature else None,
                'sample_rate_hz': header.get('sample_rate_hz'), 'channels': header.get('channels'),
                'source_frames': header.get('frames'), 'format': header.get('format'), 'subtype': header.get('subtype'),
                'endian': header.get('endian'), 'bounds': record['bounds']},
            'pcm': record['pcm'],
            'chroma_fp': record['chroma_fp'],
        })
    cross_counts = {
        decision: {label: sum(item['cross_split'] == label for item in subset) for label in ('cross_split', 'same_split', 'unknown')}
        for decision, subset in (('active', active), ('rejected', [item for item in candidates if item['candidate_id'] in rejected]))
    }
    directory = _reserve_directory(run_dir, operation_index)
    snapshot_path = directory / 'input.csv'
    pipeline._write_manifest(snapshot_path, [item['row'] for item in records], fieldnames=fields)
    snapshot_digest = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    source_ref = DatasetRef(path=str(source), manifest_format='csv', example_count=source_count, digest=source_digest,
        digest_algorithm='sha256', digest_verified=True, provenance=Provenance(source=str(source), extra={'digest_scope': CSV_DIGEST_SCOPE})).to_dict()
    snapshot_ref = DatasetRef(path=str(snapshot_path), manifest_format='csv', example_count=len(records), digest=snapshot_digest,
        digest_algorithm='sha256', digest_verified=True, provenance=Provenance(source=str(source), transform='duplicate_audit_input_snapshot',
            extra={'digest_scope': CSV_DIGEST_SCOPE, 'input_lineage_id': input_lineage_id, 'operation_id': operation_id})).to_dict()
    decision_path = directory / 'decisions.json'
    decisions = {
        'kind': 'duplicate_audit_decisions', 'version': VERSION, 'schema_version': VERSION,
        'audit_id': fingerprint, 'operation_id': operation_id, 'input_lineage_id': input_lineage_id,
        'requested_rejected_candidate_ids': policy['rejected_candidate_ids'],
        'decisions': [{'candidate_id': item['candidate_id'], 'method': item['method'], 'decision': 'rejected',
            'source': 'rejected_candidate_ids parameter', 'score': item['score'], 'evidence_sha256': _hash(item['evidence'])}
            for item in candidates if item['candidate_id'] in rejected],
        'note': 'Rejections apply to the specified method-specific candidates; no dataset row is removed.',
    }
    _write_json(decision_path, decisions)
    decision_digest = hashlib.sha256(decision_path.read_bytes()).hexdigest()
    report_path = directory / 'audit.report.json'
    report = {
        'kind': 'duplicate_audit_report', 'version': VERSION, 'schema_version': VERSION, 'path': str(report_path),
        'audit_id': fingerprint, 'status': status, 'policy': policy,
        'fingerprint_scope': 'Normalized rows, resolved source paths, verified complete source digests when available, declared bounds, policy, candidate evidence and diagnostics relevant to pair coverage; independent of row order and output destination. It does not hash the execution environment.',
        'input': {'original_manifest_ref': source_ref, 'audited_rows_ref': snapshot_ref, 'scope_origin': origin,
            'input_lineage_id': input_lineage_id, 'operation_id': operation_id, 'operation_index': operation_index},
        'methods': {
            'source_sha256': {'version': 1, 'digest_scope': SOURCE_DIGEST_SCOPE, 'verified_rows': exact_verified,
                'unverified_rows': len(records) - exact_verified, 'status': 'complete' if exact_verified == len(records) and len(records) >= 2 and omitted_indexed_pairs == 0 else 'incomplete',
                'threshold': None, 'interpretation': 'Equal full-file SHA256 values are source-byte evidence, not proof that bounded intervals or backend consumption are identical.'},
            'pcm_window_pearson': {'version': 1, 'status': ('not_requested' if policy['method'] != 'exact_source_and_pcm' else ('incomplete' if pcm_incomplete else 'complete_grid')),
                'threshold': policy['threshold'] if policy['method'] == 'exact_source_and_pcm' else None,
                'window_ns': policy['window_ns'], 'hop_ns': policy['hop_ns'], 'evaluated_pairs': evaluated_pcm_pairs,
                'unverified_pairs': len(unverified_pcm_pairs), 'minimum_centered_window_rms': PCM_RMS_FLOOR,
                'preprocessing': 'Decode the complete declared interval in blocks as float32; check every channel sample for finiteness; average channels to mono and retain every max(1, sample_rate_hz // 2000)th frame without an antialias filter. Only equal original sample rates are compared. Subtract each window mean, reject low-RMS windows, compute Pearson correlation and round to 12 decimal places.',
                'grid': 'Window and hop points are ceilings of requested seconds at the decimated rate. Grid starts at each row bound; only full grid windows are compared. Per-row tail frames are recorded.',
                'calibration': 'The threshold is user-selected and uncalibrated. This narrow grid-aligned method can miss fragments or produce false positives; it is not perceptually robust and has no stated false-positive rate.'},
            'perceptual_chroma_fp': {'version': 1,
                'status': ('not_requested' if policy['method'] != 'perceptual_chroma_fp' else ('complete' if chroma_computed == len(records) and len(records) >= 2 and not chroma_budget_exceeded else 'incomplete')),
                'threshold': policy['threshold'] if policy['method'] == 'perceptual_chroma_fp' else None,
                'computed_rows': chroma_computed, 'unverified_rows': len(records) - chroma_computed,
                'matched_pairs': chroma_matched_pairs,
                'interpretation': 'Exact tiled cosine search over L2-normalized 16x12 chroma fingerprints; candidates require human review.'},
        },
        'rows': public_rows, 'candidates': candidates, 'active_candidate_ids': [item['candidate_id'] for item in active],
        'rejected_candidate_ids': sorted(rejected), 'candidate_groups': groups,
        'same_source_pairs': same_source_pairs,
        'recorded_lineage_leakage': {'cross_split_pairs': recorded_cross_split,
            'matching': 'Literal, case-sensitive shared group/parent values and direct recorded ID-parent links only; no basename inference or proof of unrecorded ancestry.'},
        'cross_split_candidate_counts': cross_counts, 'unverified_pcm_pairs': unverified_pcm_pairs,
        'diagnostics': {'status': status, 'issues': issues}, 'resource_usage': usage,
        'decisions': {'path': str(decision_path), 'sha256': decision_digest, 'rejected_count': len(rejected)},
        'limitations': [
            'All candidates require human review; rejection does not modify source data or downstream rows.',
            'Same-source overlap and recorded group/parent leakage are separate evidence, not automatic dataset grouping.',
            'Missing identities or labels remain unknown. Split labels do not configure or verify backend validation or test consumption.',
            'Bounds are audit coordinates only; no claim is made that a backend honors them. File mutation is checked but the filesystem is not an atomic immutable snapshot.',
        ],
    }
    _write_json(report_path, report)
    report_digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    return {
        'kind': 'duplicate_audit', 'version': VERSION, 'audit_id': fingerprint, 'status': status,
        'scope': policy['scope'], 'method': policy['method'], 'audited_examples': len(records),
        'active_candidates': len(active), 'rejected_candidates': len(rejected),
        'cross_split_candidate_counts': cross_counts, 'recorded_cross_split_pairs': len(recorded_cross_split),
        'report_path': str(report_path), 'report_sha256': report_digest,
        'decision_path': str(decision_path), 'decision_sha256': decision_digest,
        'input_rows_ref': snapshot_ref, 'rows_changed': False,
    }


def compute_chroma_fingerprint(samples: Any, sample_rate: int, *, n_frames: int = 16, n_fft: int = 2048) -> 'list[float]':
    """Compact L2-normalized perceptual chroma fingerprint for fast 10k+ deduplication."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        mono = arr.mean(axis=0 if arr.shape[0] <= 2 else 1)
    else:
        mono = arr
    if mono.size == 0 or sample_rate <= 0:
        raise ConfigError('Invalid waveform for perceptual_chroma_fp.')
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    # Subsample deterministically to n_frames evenly spaced analysis windows.
    max_start = mono.size - n_fft
    starts = np.linspace(0, max_start, num=max(1, n_frames), dtype=int)
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mask = (freqs >= 55.0) & (freqs <= 4000.0)
    if not np.any(mask):
        return [0.0] * (12 * n_frames)
    bins = (np.rint(69.0 + 12.0 * np.log2(freqs[mask] / 440.0)).astype(int)) % 12
    fp = np.zeros((n_frames, 12), dtype=np.float32)
    for idx, start in enumerate(starts):
        spec = np.abs(np.fft.rfft(mono[start : start + n_fft] * window))[mask]
        chroma = np.bincount(bins, weights=spec, minlength=12).astype(np.float32)
        norm = float(np.linalg.norm(chroma))
        if norm > 1e-8:
            fp[idx] = chroma / norm
    flat = fp.reshape(-1)
    total_norm = float(np.linalg.norm(flat))
    if total_norm > 1e-8:
        flat /= total_norm
    return flat.tolist()


def deduplicate_chroma_fingerprints(
    fingerprints: Any,
    *,
    threshold: float = 0.92,
    n_bands: int = 8,
    band_bits: int = 10,
    seed: int = 0,
) -> list[tuple[int, int, float]]:
    """Find near-duplicate pairs among 10k+ chroma fingerprints via banded LSH SimHash."""
    import numpy as np

    mat = np.asarray(fingerprints, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2:
        return []
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    normed = mat / np.maximum(norms, 1e-8)
    n_items, dim = normed.shape

    rng = np.random.default_rng(seed)
    total_bits = n_bands * band_bits
    proj = rng.standard_normal((dim, total_bits), dtype=np.float32)
    signs = (normed @ proj) >= 0  # (N, total_bits)
    powers = (1 << np.arange(band_bits, dtype=np.uint32))

    candidate_pairs: set[tuple[int, int]] = set()
    budget_hit = False
    for b in range(n_bands):
        if budget_hit:
            break
        slice_bits = signs[:, b * band_bits : (b + 1) * band_bits]
        keys = (slice_bits.astype(np.uint32) * powers).sum(axis=1)
        order = np.argsort(keys, kind='mergesort')
        sorted_keys = keys[order]
        # Scan contiguous runs of equal bucket hashes.
        start = 0
        while start < n_items and not budget_hit:
            end = start + 1
            while end < n_items and sorted_keys[end] == sorted_keys[start]:
                end += 1
            if end - start > 1:
                bucket = order[start:end]
                # Process oversized buckets in bounded chunks instead of silently dropping them.
                chunk_size = 128
                if len(bucket) <= chunk_size:
                    for i_pos in range(len(bucket)):
                        u = int(bucket[i_pos])
                        for j_pos in range(i_pos + 1, len(bucket)):
                            v = int(bucket[j_pos])
                            candidate_pairs.add((u, v) if u < v else (v, u))
                            if len(candidate_pairs) >= MAX_LSH_CANDIDATE_PAIRS:
                                budget_hit = True
                                break
                        if budget_hit:
                            break
                else:
                    # Exact tiled cosine search inside oversized buckets with bounded match cap.
                    remaining = max(1, MAX_LSH_CANDIDATE_PAIRS - len(candidate_pairs))
                    for local_i, local_j, _sim in chunked_cosine_duplicate_search(
                        normed[bucket], threshold=threshold, chunk_size=512, max_matches=remaining
                    ):
                        u = int(bucket[local_i])
                        v = int(bucket[local_j])
                        candidate_pairs.add((u, v) if u < v else (v, u))
                        if len(candidate_pairs) >= MAX_LSH_CANDIDATE_PAIRS:
                            budget_hit = True
                            break
            start = end

    if not candidate_pairs:
        return []
    matches: list[tuple[int, int, float]] = []
    pair_arr = np.array(sorted(candidate_pairs), dtype=np.int64)
    scores = np.sum(normed[pair_arr[:, 0]] * normed[pair_arr[:, 1]], axis=1)
    for idx in np.flatnonzero(scores >= float(threshold)):
        matches.append((int(pair_arr[idx, 0]), int(pair_arr[idx, 1]), float(scores[idx])))
    matches.sort(key=lambda item: (-item[2], item[0], item[1]))
    return matches


def chunked_cosine_duplicate_search(
    vectors: Any,
    *,
    threshold: float = 0.92,
    chunk_size: int = 512,
    max_matches: int | None = MAX_INDEXED_CANDIDATE_PAIRS,
) -> list[tuple[int, int, float]]:
    """Exact vectorized duplicate search over 10k+ vectors using <=1 MB (512x512 fp32) tiles."""
    import numpy as np

    if type(chunk_size) is not int or chunk_size < 1:
        raise ConfigError('chunk_size must be a positive integer.')
    mat = np.asarray(vectors, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2:
        return []
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    normed = np.ascontiguousarray(mat / np.maximum(norms, 1e-8), dtype=np.float32)
    n_items = normed.shape[0]
    thresh = float(threshold)
    matches: list[tuple[int, int, float]] = []

    for i0 in range(0, n_items, chunk_size):
        i1 = min(n_items, i0 + chunk_size)
        block_a = normed[i0:i1]
        for j0 in range(i0, n_items, chunk_size):
            j1 = min(n_items, j0 + chunk_size)
            block_b = normed[j0:j1]
            # Strictly bounded tile: at most chunk_size x chunk_size float32 (1.0 MB for 512x512).
            tile = block_a @ block_b.T
            if i0 == j0:
                rows, cols = np.nonzero(np.triu(tile >= thresh, k=1))
            else:
                rows, cols = np.nonzero(tile >= thresh)
            for r, c in zip(rows.tolist(), cols.tolist()):
                matches.append((i0 + r, j0 + c, float(tile[r, c])))
                if max_matches is not None and len(matches) >= max_matches:
                    break
            if max_matches is not None and len(matches) >= max_matches:
                break
        if max_matches is not None and len(matches) >= max_matches:
            break

    matches.sort(key=lambda item: (-item[2], item[0], item[1]))
    return matches
