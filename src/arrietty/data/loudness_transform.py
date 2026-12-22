'''Bounded, non-destructive whole-file loudness normalization.'''
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import stat
import warnings
from pathlib import Path
from typing import Any, Callable

from arrietty.artifact_contracts import AudioRef, DatasetRef, Provenance
from arrietty.config import ConfigError

VERSION = 1
BLOCK_SECONDS = 0.4
TARGET_TOLERANCE_LU = 0.1
MAX_TRIALS = 4
DIGEST_SCOPE = 'SHA256 of complete file bytes, including the audio container and header.'


def validate_loudness_params(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict) or any(not isinstance(key, str) for key in params):
        raise ConfigError('Loudness Transform parameters must be an object with string keys.')
    allowed = {
        'target_lufs', 'peak_limit_dbfs', 'max_gain_db', 'max_rows',
        'max_audio_seconds', 'max_file_bytes', 'max_total_file_bytes',
        'max_samples_per_row', 'max_total_decode_samples',
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ConfigError(f'Unsupported Loudness Transform parameters: {unknown}.')

    def number(name: str, default: float, low: float, high: float, *, positive: bool = False) -> float:
        raw = params.get(name, default)
        if type(raw) not in (int, float):
            raise ConfigError(f'Loudness Transform {name} must be a finite number in range.')
        try:
            value = float(raw)
        except (ValueError, OverflowError) as exc:
            raise ConfigError(f'Loudness Transform {name} must be a finite number in range.') from exc
        if not math.isfinite(value) or value < low or value > high or (positive and value <= 0):
            raise ConfigError(f'Loudness Transform {name} must be a finite number in range.')
        return value

    def integer(name: str, default: int, maximum: int) -> int:
        value = params.get(name, default)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ConfigError(f'Loudness Transform {name} must be an integer between 1 and {maximum}.')
        return value

    return {
        'target_lufs': number('target_lufs', -16, -60, 0),
        'peak_limit_dbfs': number('peak_limit_dbfs', -1, -60, 0),
        'max_gain_db': number('max_gain_db', 24, 0, 60),
        'max_rows': integer('max_rows', 1024, 10000),
        'max_audio_seconds': number('max_audio_seconds', 600, 0, 3600, positive=True),
        'max_file_bytes': integer('max_file_bytes', 536870912, 2147483648),
        'max_total_file_bytes': integer('max_total_file_bytes', 8589934592, 68719476736),
        'max_samples_per_row': integer('max_samples_per_row', 24000000, 40000000),
        'max_total_decode_samples': integer('max_total_decode_samples', 1000000000, 20000000000),
    }


def _libraries() -> tuple[Any, Any, Any]:
    try:
        import numpy as np
        import soundfile as sf
        importlib.import_module('scipy.signal')
        import pyloudnorm as pyln
    except (ImportError, OSError) as exc:
        raise ConfigError(
            'Loudness Transform requires numpy, soundfile and libsndfile, scipy, and pyloudnorm '
            f'in the execution environment. Provision the existing dependencies before retrying: {exc}'
        ) from exc
    return np, sf, pyln


def _signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (int(info.st_dev), int(info.st_ino), int(info.st_size), int(info.st_mtime_ns), int(info.st_ctime_ns))


def _sha256(path: Path, expected: tuple[int, int, int, int, int]) -> str:
    try:
        digest = hashlib.sha256()
        count = 0
        with path.open('rb') as handle:
            if _signature(os.fstat(handle.fileno())) != expected:
                raise ConfigError('source_changed: file changed before hashing.')
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                count += len(block)
                if count > expected[2]:
                    raise ConfigError('source_changed: file grew during hashing.')
                digest.update(block)
            if count != expected[2] or _signature(os.fstat(handle.fileno())) != expected:
                raise ConfigError('source_changed: file changed during hashing.')
        if _signature(path.stat()) != expected:
            raise ConfigError('source_changed: file changed after hashing.')
        return digest.hexdigest()
    except ConfigError:
        raise
    except OSError as exc:
        raise ConfigError(f'file_read_error: cannot hash {path}: {exc}') from exc


def _preflight(
    rows: list[dict[str, str]], fieldnames: list[str], policy: dict[str, Any], source: Path, sf: Any,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if len(rows) > policy['max_rows']:
        raise ConfigError('Loudness Transform row_limit: the complete input exceeds max_rows.')
    if (not fieldnames or any(not isinstance(name, str) or not name for name in fieldnames)
            or len(set(fieldnames)) != len(fieldnames) or 'audio_path' not in fieldnames):
        raise ConfigError('Loudness Transform requires unique CSV headers including audio_path.')
    records: list[dict[str, Any]] = []
    total_bytes = total_decodes = 0
    for index, row in enumerate(rows, start=2):
        if not isinstance(row, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in row.items()):
            raise ConfigError(f'Loudness Transform row {index}: malformed CSV row or non-string cell.')
        if any(row.get(name, '').strip() for name in ('start_sec', 'end_sec')):
            raise ConfigError(f'Loudness Transform row {index}: bounded_rows_unsupported; remove bounds or materialize the intended interval first.')
        raw = row.get('audio_path', '').strip()
        if not raw or chr(0) in raw or '://' in raw:
            raise ConfigError(f'Loudness Transform row {index}: audio_path must name a local file.')
        try:
            path = Path(raw)
            if not path.is_absolute():
                path = source.parent / path
            path = path.resolve(strict=True)
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise OSError('not a regular file')
            signature = _signature(info)
            size = int(info.st_size)
            if size > policy['max_file_bytes']:
                raise ConfigError(f'Loudness Transform row {index}: file_limit exceeds max_file_bytes.')
            total_bytes += size
            if total_bytes > policy['max_total_file_bytes']:
                raise ConfigError(f'Loudness Transform row {index}: total_file_limit exceeds max_total_file_bytes.')
            header = sf.info(str(path))
            frames, rate, channels = int(header.frames), int(header.samplerate), int(header.channels)
            if _signature(path.stat()) != signature:
                raise ConfigError(f'Loudness Transform row {index}: source_changed during header inspection.')
        except ConfigError:
            raise
        except Exception as exc:
            raise ConfigError(f'Loudness Transform row {index}: unsupported_or_invalid_audio: {exc}') from exc
        if frames <= 0:
            raise ConfigError(f'Loudness Transform row {index}: empty_audio is not supported.')
        if channels not in (1, 2):
            raise ConfigError(f'Loudness Transform row {index}: unsupported_channels; only mono and stereo are supported.')
        if not 8000 <= rate <= 192000:
            raise ConfigError(f'Loudness Transform row {index}: unsupported_sample_rate; use 8000..192000 Hz.')
        if frames > policy['max_audio_seconds'] * rate:
            raise ConfigError(f'Loudness Transform row {index}: duration_limit exceeds max_audio_seconds.')
        samples = frames * channels
        if samples > policy['max_samples_per_row']:
            raise ConfigError(f'Loudness Transform row {index}: sample_limit exceeds max_samples_per_row.')
        total_decodes += 2 * samples
        if total_decodes > policy['max_total_decode_samples']:
            raise ConfigError(f'Loudness Transform row {index}: decode_limit exceeds max_total_decode_samples.')
        records.append({
            'path': path, 'signature': signature, 'frames': frames,
            'sample_rate_hz': rate, 'channels': channels, 'bytes': size,
        })
    return records, {'input_file_bytes': total_bytes, 'decoded_sample_values': total_decodes}


def _read_audio(path: Path, meta: dict[str, Any], sf: Any, np: Any) -> Any:
    try:
        with sf.SoundFile(str(path), mode='r') as handle:
            actual = (int(handle.frames), int(handle.samplerate), int(handle.channels))
            expected = (meta['frames'], meta['sample_rate_hz'], meta['channels'])
            if actual != expected:
                raise ConfigError('source_changed: audio header changed before decoding.')
            signal = handle.read(meta['frames'], dtype='float64', always_2d=True)
        if signal.shape != (meta['frames'], meta['channels']):
            raise ConfigError('decode_error: decoder returned an incomplete file.')
        if not bool(np.isfinite(signal).all()):
            raise ConfigError('non_finite_samples: decoded audio contains NaN or infinity.')
        if _signature(path.stat()) != meta['signature']:
            raise ConfigError('source_changed: file changed during decoding.')
        return signal
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f'decode_error: cannot read {path}: {exc}') from exc


def _peak(signal: Any, np: Any) -> float:
    if not signal.size:
        return 0.0
    return max(abs(float(np.min(signal))), abs(float(np.max(signal))))


def _measure(signal: Any, rate: int, meter: Any, np: Any) -> dict[str, Any]:
    peak = _peak(signal, np)
    peak_db = 20.0 * math.log10(peak) if peak else None
    value: float | None = None
    if len(signal) < math.ceil(rate * BLOCK_SECONDS):
        status = 'too_short'
    elif peak == 0:
        status = 'silence'
    else:
        try:
            with warnings.catch_warnings(), np.errstate(all='ignore'):
                warnings.simplefilter('ignore', RuntimeWarning)
                measured = float(meter.integrated_loudness(signal))
        except Exception as exc:
            raise ConfigError(f'loudness_measurement_failed: pyloudnorm could not measure audio: {exc}') from exc
        if math.isfinite(measured):
            value, status = measured, 'measured'
        else:
            status = 'unavailable'
    return {
        'integrated_lufs': value, 'loudness_status': status,
        'sample_peak_linear': peak, 'sample_peak_dbfs': peak_db,
    }


def _render(
    meta: dict[str, Any], destination: Path, policy: dict[str, Any], *,
    row_number: int, original_source: str, operation_id: str, input_lineage_id: str,
    np: Any, sf: Any, pyln: Any,
) -> dict[str, Any]:
    path = meta['path']
    source_digest = _sha256(path, meta['signature'])
    signal = _read_audio(path, meta, sf, np)
    peak = _peak(signal, np)
    if peak > 1000000:
        raise ConfigError('extreme_input_overload: input exceeds the numerical safety bound of 1000000 sample units.')
    rate = meta['sample_rate_hz']
    try:
        meter = pyln.Meter(rate, filter_class='K-weighting', block_size=BLOCK_SECONDS)
    except Exception as exc:
        raise ConfigError(f'loudness_measurement_failed: cannot initialize pyloudnorm: {exc}') from exc
    before = _measure(signal, rate, meter, np)
    requested = None if before['integrated_lufs'] is None else policy['target_lufs'] - before['integrated_lufs']
    limit = 10.0 ** (policy['peak_limit_dbfs'] / 20.0)
    safe_limit = float(np.nextafter(np.float32(limit), np.float32(0)))
    peak_gain = 20.0 * math.log10(safe_limit) - 20.0 * math.log10(peak) if peak else None
    ceiling = min(policy['max_gain_db'], peak_gain) if peak_gain is not None else policy['max_gain_db']
    gain = min(requested, ceiling) if requested is not None else min(0.0, ceiling)
    trials = 0
    for trial in range(MAX_TRIALS if requested is not None else 1):
        trials = trial + 1
        scaled = signal * (10.0 ** (gain / 20.0))
        if not bool(np.isfinite(scaled).all()):
            raise ConfigError('non_finite_output: gain calculation produced non-finite samples.')
        if requested is None:
            break
        trial_measurement = _measure(scaled, rate, meter, np)
        trial_lufs = trial_measurement['integrated_lufs']
        if trial_lufs is None:
            break
        error = policy['target_lufs'] - trial_lufs
        if abs(error) <= TARGET_TOLERANCE_LU / 2 or trial == MAX_TRIALS - 1:
            break
        proposed = min(gain + error, ceiling)
        if abs(proposed - gain) < 1e-7:
            break
        gain = proposed
    try:
        with destination.open('x+b') as handle:
            sf.write(handle, scaled, rate, format='WAV', subtype='FLOAT')
    except Exception as exc:
        raise ConfigError(f'write_error: cannot write new WAV {destination}: {exc}') from exc
    del signal, scaled
    try:
        output_info = destination.stat()
    except OSError as exc:
        raise ConfigError(f'write_error: cannot inspect new WAV: {exc}') from exc
    if int(output_info.st_size) > meta['frames'] * meta['channels'] * 4 + 4096:
        raise ConfigError('output_size_limit: generated WAV exceeds the bounded float-WAV size.')
    output_meta = {**meta, 'signature': _signature(output_info)}
    output_signal = _read_audio(destination, output_meta, sf, np)
    after = _measure(output_signal, rate, meter, np)
    if after['sample_peak_linear'] > limit:
        raise ConfigError('sample_peak_limit_failed: written samples exceed the requested ceiling.')
    output_digest = _sha256(destination, output_meta['signature'])
    after_lufs = after['integrated_lufs']
    if requested is None or after_lufs is None:
        target_status = 'unmeasurable'
    elif abs(after_lufs - policy['target_lufs']) <= TARGET_TOLERANCE_LU:
        target_status = 'achieved'
    else:
        target_status = 'unachieved'

    issues: list[dict[str, str]] = []
    def issue(code: str, message: str) -> None:
        issues.append({'code': code, 'severity': 'warning', 'message': message})

    if meta['frames'] < math.ceil(rate * BLOCK_SECONDS):
        issue('too_short', 'The file is shorter than one 0.4-second integrated-loudness block; no LUFS was invented.')
    if peak == 0:
        issue('silence', 'The input is silent; no normalization gain or LUFS was inferred.')
    if before['loudness_status'] == 'unavailable':
        issue('loudness_unavailable', 'pyloudnorm returned no finite integrated loudness; gating or numerical limits may be responsible.')
    if peak > 1:
        issue('input_overload', 'Decoded input samples exceed full scale; the output sample-peak ceiling is enforced by attenuation.')
    if requested is None and gain < 0:
        issue('sample_peak_reduced_without_loudness', 'Only peak-reducing attenuation was applied because integrated loudness was unavailable.')
    if requested is not None and after_lufs is None:
        issue('after_loudness_unavailable', 'The written output has no finite integrated loudness measurement.')
    below_target = after_lufs is None or after_lufs < policy['target_lufs'] - TARGET_TOLERANCE_LU
    if requested is not None and below_target and gain >= ceiling - 1e-6:
        if peak_gain is not None and math.isclose(ceiling, peak_gain, abs_tol=1e-6):
            issue('sample_peak_limited', 'The sample-peak ceiling limits the shared gain; the requested target was not reached.')
        if math.isclose(ceiling, policy['max_gain_db'], abs_tol=1e-6):
            issue('gain_ceiling_limited', 'The configured maximum gain limits amplification; the requested target was not reached.')
    if target_status == 'unachieved':
        issue('target_unachieved', 'The measured written output is outside the target tolerance; gating or a gain limit can prevent the requested level.')

    input_ref = AudioRef(
        path=str(path), sample_rate_hz=rate, channels=meta['channels'],
        provenance=Provenance(source=str(path), extra={'sha256': source_digest, 'digest_scope': DIGEST_SCOPE}),
    ).to_dict()
    output_ref = AudioRef(
        path=str(destination), sample_rate_hz=rate, channels=meta['channels'],
        provenance=Provenance(source=str(path), transform='loudness_transform', extra={
            'operation_id': operation_id, 'input_lineage_id': input_lineage_id,
            'source_sha256': source_digest, 'output_sha256': output_digest,
            'digest_scope': DIGEST_SCOPE, 'policy': policy,
        }),
    ).to_dict()
    return {
        'row': row_number, 'original_source': original_source, 'frames': meta['frames'],
        'sample_rate_hz': rate, 'channels': meta['channels'],
        'input_audio_ref': input_ref, 'output_audio_ref': output_ref,
        'source_sha256': source_digest, 'output_sha256': output_digest,
        'before': before, 'after': after, 'requested_gain_db': requested,
        'gain_db': gain, 'gain_ceiling_db': ceiling, 'sample_peak_gain_ceiling_db': peak_gain,
        'target_status': target_status,
        'target_error_lu': None if after_lufs is None else after_lufs - policy['target_lufs'],
        'trial_passes': trials, 'diagnostics': issues, 'output_file_bytes': int(output_info.st_size),
    }


def _reserve_directory(run_dir: Path, audio_subdir: str, index: int) -> Path:
    root = (Path(run_dir) / audio_subdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f'loudness-transform-{index:03d}'
    number = 0
    while True:
        directory = root / (stem if number == 0 else f'{stem}-{number}')
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            number += 1


def materialize_loudness_transform(
    rows: list[dict[str, str]], fieldnames: list[str], params: dict[str, Any], *,
    source: Path, source_digest: str, source_count: int, input_lineage_id: str,
    operation_id: str, operation_index: int, run_dir: Path, audio_subdir: str,
    original_sources: dict[int, str], progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    policy = validate_loudness_params(params)
    np, sf, pyln = _libraries()
    inputs, usage = _preflight(rows, fieldnames, policy, source, sf)
    directory = _reserve_directory(run_dir, audio_subdir, operation_index)
    rendered: list[dict[str, Any]] = []
    for index, (row, meta) in enumerate(zip(rows, inputs)):
        destination = directory / f'{index:06d}.wav'
        try:
            item = _render(
                meta, destination, policy, row_number=index + 2,
                original_source=original_sources.get(id(row), str(meta['path'])),
                operation_id=operation_id, input_lineage_id=input_lineage_id,
                np=np, sf=sf, pyln=pyln,
            )
        except ConfigError as exc:
            raise ConfigError(f'Loudness Transform row {index + 2}: {exc}') from exc
        rendered.append(item)
        if progress is not None:
            progress(index + 1, str(destination))
    usage['output_file_bytes'] = sum(item['output_file_bytes'] for item in rendered)
    counts = {name: sum(item['target_status'] == name for item in rendered) for name in ('achieved', 'unachieved', 'unmeasurable')}
    status = 'warning' if not rendered or any(item['diagnostics'] for item in rendered) else 'complete'
    source_ref = DatasetRef(
        path=str(source), manifest_format='csv', example_count=source_count,
        digest=source_digest, digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), extra={'digest_scope': 'Manifest CSV bytes only.'}),
    ).to_dict()
    report_path = directory / 'loudness.report.json'
    report = {
        'kind': 'loudness_transform_report', 'version': VERSION, 'schema_version': VERSION,
        'path': str(report_path), 'status': status, 'policy': policy,
        'input': {'manifest_ref': source_ref, 'input_lineage_id': input_lineage_id,
                  'operation_id': operation_id, 'operation_index': operation_index},
        'method': {
            'integrated_loudness': 'pyloudnorm Meter, BS.1770 K-weighting, 0.4-second blocks and its integrated gating',
            'channels': 'Mono or two channels in their existing order; one constant gain is shared by all channels.',
            'peak_ceiling': 'Maximum absolute discrete sample across channels; intersample peaks are not measured.',
            'output': 'IEEE 32-bit floating-point WAV, same sample rate, frames and channel count.',
            'maximum_trial_passes': MAX_TRIALS, 'target_tolerance_lu': TARGET_TOLERANCE_LU,
        },
        'counts': counts, 'rows': rendered, 'resource_usage': usage,
        'limitations': [
            'Silent, short or gated audio has no invented LUFS; only necessary peak attenuation is applied when loudness is unavailable.',
            'The sample-peak ceiling is not an intersample peak measurement. Constant gain is not a limiter.',
            'Float-WAV quantization can change very small samples. Container metadata and channel labels are not copied.',
            'Source mutation checks are not an atomic immutable filesystem snapshot.',
        ],
    }
    with report_path.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    report_digest = _sha256(report_path, _signature(report_path.stat()))
    summary = {
        'kind': 'loudness_transform', 'version': VERSION, 'status': status,
        'operation_id': operation_id, 'input_examples': len(rows), 'output_examples': len(rendered),
        'counts': counts, 'report_path': str(report_path), 'report_sha256': report_digest,
        'rows_changed': bool(rendered),
    }
    return summary, rendered
