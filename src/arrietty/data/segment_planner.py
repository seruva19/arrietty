'''Deterministic, non-destructive batch segment planning.

Coordinates are half-open, source-relative nanoseconds. CSV seconds are exact
base-10 strings; JSON also contains integer nanoseconds. Source audio bytes are
never hashed, decoded, modified, padded, or represented as cut audio.
'''
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.artifact_contracts import DatasetRef, Provenance
from arrietty.config import ConfigError
from arrietty.data import pipeline


VERSION = 1
NANO = 1_000_000_000
MAX_SECONDS = 1_000_000
MAX_REGIONS = 100_000
MAX_PROBES = 10_000
MAX_PROBE_BYTES = 1 << 30
DIGEST_SCOPE = 'Manifest CSV bytes only; referenced audio and other external content are not hashed.'
REGION_FIELDS = (
    'id', 'audio_path', 'parent_id', 'source_id', 'source_parent_id', 'source_parent',
    'region_ancestor_id', 'start_sec', 'end_sec', 'duration_sec', 'source_duration_sec',
    'region_id', 'region_duration_sec', 'region_window_sec', 'region_pad_right_sec',
    'region_planning_only',
)


def _hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _identity(prefix: str, value: Any) -> str:
    return prefix + '-' + _hash(value)


def _seconds_ns(value: Any, name: str, *, allow_zero: bool = False, numeric: bool = False) -> int:
    if (numeric and type(value) not in (int, float)) or isinstance(value, bool) or value is None:
        raise ConfigError(f'{name} must be a finite numeric number of seconds.')
    text = str(value).strip()
    if not text or len(text) > 128:
        raise ConfigError(f'{name} must be a finite number of seconds.')
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ConfigError(f'{name} must be a finite number of seconds.') from exc
    if not number.is_finite() or number < 0 or (number == 0 and not allow_zero):
        qualifier = 'nonnegative' if allow_zero else 'positive'
        raise ConfigError(f'{name} must be finite and {qualifier}.')
    if number > MAX_SECONDS:
        raise ConfigError(f'{name} must not exceed {MAX_SECONDS} seconds.')
    with localcontext() as context:
        context.prec = 160
        scaled = number * NANO
        if scaled != scaled.to_integral_value() or (number != 0 and scaled == 0):
            raise ConfigError(f'{name} must have at most nanosecond precision.')
        return int(scaled)


def _sec(ns: int) -> float:
    return ns / NANO


def _text(ns: int) -> str:
    whole, fraction = divmod(ns, NANO)
    return str(whole) if not fraction else f'{whole}.{fraction:09d}'.rstrip('0')


def validate_segment_policy(params: dict[str, Any]) -> dict[str, Any]:
    '''Validate all policy fields before the executor reads or writes anything.'''
    if not isinstance(params, dict) or any(not isinstance(key, str) for key in params):
        raise ConfigError('Batch Segment Planner parameters must be an object with string keys.')
    if 'overlap_sec' in params:
        raise ConfigError('Batch Segment Planner uses explicit window_sec and hop_sec; overlap_sec must not be supplied.')
    allowed = {
        'window_sec', 'hop_sec', 'min_region_sec', 'boundary', 'duration_mode',
        'duration_scope', 'invalid_row_policy', 'short_policy', 'output_mode',
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ConfigError(f'Unsupported Batch Segment Planner parameters: {unknown}.')
    if 'window_sec' not in params or 'hop_sec' not in params:
        raise ConfigError('Batch Segment Planner requires explicit window_sec and hop_sec.')
    window = _seconds_ns(params['window_sec'], 'window_sec', numeric=True)
    hop = _seconds_ns(params['hop_sec'], 'hop_sec', numeric=True)
    minimum = _seconds_ns(params.get('min_region_sec', params['window_sec']), 'min_region_sec', numeric=True)
    if minimum > window:
        raise ConfigError('min_region_sec must not exceed window_sec.')
    choices = {
        'boundary': ('drop', {'drop', 'cover_tail', 'pad'}),
        'duration_mode': ('metadata_only', {'metadata_only', 'metadata_or_probe'}),
        'duration_scope': ('source', {'source', 'row'}),
        'invalid_row_policy': ('error', {'error', 'skip'}),
        'short_policy': ('error', {'error', 'skip'}),
        'output_mode': ('observer', {'observer', 'planning_rows'}),
    }
    selected: dict[str, str] = {}
    for name, (default, options) in choices.items():
        value = params.get(name, default)
        if not isinstance(value, str) or value not in options:
            raise ConfigError(f'Batch Segment Planner {name} must be one of {sorted(options)}.')
        selected[name] = value
    return {
        'window_sec': _sec(window), 'hop_sec': _sec(hop), 'min_region_sec': _sec(minimum),
        'window_ns': window, 'hop_ns': hop, 'min_region_ns': minimum,
        **selected,
    }


class _RowProblem(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _cell(row: dict[str, str], name: str) -> str:
    value = row.get(name)
    return '' if value is None else value.strip()


def _probe_duration(path: Path) -> int:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise _RowProblem('probe_failed', f'Cannot stat audio for header probe: {exc}') from exc
    if size > MAX_PROBE_BYTES:
        raise _RowProblem('probe_limit', 'Audio exceeds the 1 GiB header-probe limit; supply trusted metadata.')
    try:
        import soundfile

        info = soundfile.info(str(path))
        frames, rate, channels = int(info.frames), int(info.samplerate), int(info.channels)
    except Exception as exc:
        raise _RowProblem('probe_failed', f'Local soundfile header probe failed for {path}: {exc}') from exc
    if frames <= 0 or rate <= 0 or channels <= 0:
        raise _RowProblem('probe_failed', 'Soundfile reported empty audio or invalid sample rate/channels.')
    duration = frames * NANO // rate
    if duration <= 0 or duration > MAX_SECONDS * NANO:
        raise _RowProblem('probe_failed', 'Probed duration is empty or exceeds the supported duration limit.')
    return duration


def _parse_row(
    row: dict[str, str], position: int, source_dir: Path, policy: dict[str, Any],
    original_sources: dict[int, str], probe: Callable[[Path], int],
) -> dict[str, Any]:
    for name in ('id', 'group_id', 'parent_id', 'source_parent_id', 'source_parent', 'source_id', 'region_ancestor_id'):
        if chr(0) in _cell(row, name):
            raise _RowProblem('invalid_identity', f'{name} contains a null character.')
    audio_value = _cell(row, 'audio_path')
    if not audio_value:
        raise _RowProblem('missing_audio_path', 'audio_path is required.')
    if chr(0) in audio_value or '://' in audio_value:
        raise _RowProblem('invalid_audio_path', 'audio_path must name a local file, not a URL or null-containing path.')
    try:
        audio = Path(audio_value)
        if not audio.is_absolute():
            audio = source_dir / audio
        audio = audio.resolve()
        if not audio.is_file():
            raise _RowProblem('missing_audio_file', f'audio_path does not name an existing local file: {audio_value!r}.')
        identity_path = str(Path(original_sources.get(id(row)) or audio).resolve())
    except (OSError, ValueError, RuntimeError) as exc:
        raise _RowProblem('invalid_audio_path', f'Cannot resolve audio_path {audio_value!r}: {exc}') from exc

    def read_seconds(text: str, name: str, code: str, *, allow_zero: bool = False) -> int:
        try:
            return _seconds_ns(text, name, allow_zero=allow_zero)
        except ConfigError as exc:
            raise _RowProblem(code, str(exc)) from exc

    start_text, end_text = _cell(row, 'start_sec'), _cell(row, 'end_sec')
    if bool(start_text) != bool(end_text):
        raise _RowProblem('incomplete_bounds', 'start_sec and end_sec must both be present or both absent.')
    bounded = bool(start_text)
    start = read_seconds(start_text, 'start_sec', 'invalid_bounds', allow_zero=True) if bounded else 0
    end = read_seconds(end_text, 'end_sec', 'invalid_bounds') if bounded else 0
    if bounded and end <= start:
        raise _RowProblem('empty_or_reversed_bounds', 'Bounds must satisfy 0 <= start_sec < end_sec.')
    duration_text = _cell(row, 'duration_sec')
    source_text = _cell(row, 'source_duration_sec')
    duration = read_seconds(duration_text, 'duration_sec', 'invalid_duration') if duration_text else None
    source_duration = read_seconds(source_text, 'source_duration_sec', 'invalid_duration') if source_text else None
    evidence = 'source_duration_sec' if source_duration is not None else 'bounds_only'
    if bounded:
        if duration is not None and policy['duration_scope'] == 'source':
            if source_duration is not None and source_duration != duration:
                raise _RowProblem('duration_conflict', 'duration_sec and source_duration_sec disagree.')
            source_duration = duration
            evidence = 'duration_sec'
        elif duration is not None and duration != end - start:
            raise _RowProblem('duration_conflict', 'With row scope, duration_sec must equal end_sec minus start_sec exactly.')
        if source_duration is None and policy['duration_mode'] == 'metadata_or_probe':
            source_duration = probe(audio)
            evidence = 'soundfile_info'
        if source_duration is not None and end > source_duration:
            raise _RowProblem('bounds_out_of_source', 'end_sec exceeds the declared or probed source duration.')
    else:
        if duration is not None and source_duration is not None and duration != source_duration:
            raise _RowProblem('duration_conflict', 'Unbounded duration_sec and source_duration_sec disagree.')
        if duration is not None:
            source_duration = duration
            evidence = 'duration_sec'
        if source_duration is None:
            if policy['duration_mode'] == 'metadata_only':
                raise _RowProblem('duration_unknown', 'No duration metadata is available and probing is disabled.')
            source_duration = probe(audio)
            evidence = 'soundfile_info'
        end = source_duration
    return {
        'row': row, 'position': position, 'path': audio, 'input_audio_path': audio_value,
        'identity_path': identity_path, 'start': start, 'end': end,
        'source_duration': source_duration, 'duration_evidence': evidence,
        'declared_source_id': _cell(row, 'source_id'), 'declared_id': _cell(row, 'id'),
    }


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if start >= end:
            raise ConfigError('Internal segment coverage contains an empty interval.')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _subtract(domains: list[tuple[int, int]], covered: list[tuple[int, int]]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    index = 0
    for start, end in domains:
        while index < len(covered) and covered[index][1] <= start:
            index += 1
        cursor = start
        current = index
        while current < len(covered) and covered[current][0] < end:
            first, last = covered[current]
            if first > cursor:
                result.append((cursor, min(first, end)))
            cursor = max(cursor, last)
            if cursor >= end:
                break
            current += 1
        if cursor < end:
            result.append((cursor, end))
    return result


def _view(domains: list[tuple[int, int]], intervals: list[tuple[int, int]]) -> dict[str, Any]:
    domain = _merge(domains)
    covered = _merge(intervals)
    if _subtract(covered, domain):
        raise ConfigError('Internal segment coverage extends outside its input domain.')
    uncovered = _subtract(domain, covered)
    domain_ns = sum(end - start for start, end in domain)
    uncovered_ns = sum(end - start for start, end in uncovered)
    covered_ns = domain_ns - uncovered_ns

    def pairs(items: list[tuple[int, int]]) -> list[list[float]]:
        return [[_sec(start), _sec(end)] for start, end in items]

    return {
        'domain_intervals': pairs(domain), 'covered_intervals': pairs(covered),
        'uncovered_ranges': pairs(uncovered),
        'domain_ns': domain_ns, 'covered_ns': covered_ns, 'uncovered_ns': uncovered_ns,
        'domain_sec': _sec(domain_ns), 'covered_sec': _sec(covered_ns),
        'uncovered_sec': _sec(uncovered_ns),
        'coverage_fraction': covered_ns / domain_ns if domain_ns else None,
    }


def _region_row(record: dict[str, Any], region_id: str, start: int, end: int, padding: int, policy: dict[str, Any]) -> dict[str, str]:
    output = dict(record['row'])
    old_parent = _cell(output, 'parent_id')
    source_duration = record['source_duration']
    output.update({
        'id': region_id, 'region_id': region_id, 'parent_id': record['parent_id'],
        'source_id': record['source_id'], 'audio_path': str(record['path']),
        'start_sec': _text(start), 'end_sec': _text(end),
        'region_duration_sec': _text(end - start), 'region_window_sec': _text(policy['window_ns']),
        'region_pad_right_sec': _text(padding), 'region_planning_only': 'true',
        'source_duration_sec': _text(source_duration) if source_duration is not None else '',
        'duration_sec': _text(end - start) if policy['duration_scope'] == 'row' else (
            _text(source_duration) if source_duration is not None else ''
        ),
    })
    for name in ('source_parent_id', 'source_parent', 'region_ancestor_id'):
        output.setdefault(name, '')
    carried = {
        _cell(output, name) for name in (
            'parent_id', 'source_id', 'group_id', 'source_parent_id', 'source_parent', 'region_ancestor_id',
        )
    }
    if old_parent and old_parent not in carried:
        for name in ('source_parent_id', 'source_parent', 'region_ancestor_id'):
            if not _cell(output, name):
                output[name] = old_parent
                break
        else:
            raise ConfigError('Batch Segment Planner cannot preserve all parent identities: source_parent_id, source_parent, and region_ancestor_id are occupied.')
    return output


def _prepare(
    rows: list[dict[str, str]], fieldnames: list[str], policy: dict[str, Any],
    source: Path, original_sources: dict[int, str],
) -> dict[str, Any]:
    if not fieldnames or any(not isinstance(name, str) or not name.strip() for name in fieldnames) or len(set(fieldnames)) != len(fieldnames):
        raise ConfigError('Batch Segment Planner requires nonempty, unique CSV header names.')
    if not rows:
        raise ConfigError('Batch Segment Planner rejects empty input; there are no windows to plan.')
    for row in rows:
        if any(not isinstance(key, str) or (value is not None and not isinstance(value, str)) for key, value in row.items()):
            raise ConfigError('Batch Segment Planner encountered a malformed CSV row or non-string cell.')
    id_counts: dict[str, int] = {}
    for row in rows:
        value = _cell(row, 'id')
        if value:
            id_counts[value] = id_counts.get(value, 0) + 1
    duplicates = sorted(value for value, count in id_counts.items() if count > 1)
    if duplicates:
        raise ConfigError(f'Batch Segment Planner duplicate input identities: {duplicates[:10]}.')

    cache: dict[Path, int | _RowProblem] = {}

    def probe(path: Path) -> int:
        if path not in cache:
            if len(cache) >= MAX_PROBES:
                raise _RowProblem('probe_limit', 'Too many distinct audio header probes; supply metadata.')
            try:
                cache[path] = _probe_duration(path)
            except _RowProblem as exc:
                cache[path] = exc
        result = cache[path]
        if isinstance(result, _RowProblem):
            raise _RowProblem(result.code, result.message)
        return result

    records: list[dict[str, Any]] = []
    skipped: list[str] = []
    issues: list[dict[str, Any]] = []
    for position, row in enumerate(rows, start=2):
        try:
            record = _parse_row(row, position, source.parent, policy, original_sources, probe)
        except _RowProblem as exc:
            if policy['invalid_row_policy'] == 'error':
                raise ConfigError(f'Batch Segment Planner row {position}: {exc.code}: {exc.message}') from None
            skipped.append(_hash(row))
            issues.append({'code': exc.code, 'severity': 'warning', 'row': position, 'input_id': _cell(row, 'id'), 'message': exc.message})
            continue
        if record['source_duration'] is None:
            issues.append({
                'code': 'source_duration_unknown', 'severity': 'warning', 'row': position,
                'input_id': record['declared_id'],
                'message': 'The bounded input domain is known, but full source duration and source bytes are unverified.',
            })
        records.append(record)

    declared: dict[str, set[str]] = {}
    for record in records:
        declared.setdefault(record['identity_path'], set())
        if record['declared_source_id']:
            declared[record['identity_path']].add(record['declared_source_id'])
    conflicts = sorted(path for path, values in declared.items() if len(values) > 1)
    if conflicts:
        raise ConfigError(f'Batch Segment Planner conflicting source_id values for the same source: {conflicts[:10]}.')
    parent_counts: dict[str, int] = {}
    for record in records:
        values = declared[record['identity_path']]
        record['source_id'] = next(iter(values)) if values else _identity('source', {'path': record['identity_path']})
        record['parent_id'] = record['declared_id'] or _identity('parent', {
            'source_path': record['identity_path'], 'start_ns': record['start'], 'end_ns': record['end'],
        })
        parent_counts[record['parent_id']] = parent_counts.get(record['parent_id'], 0) + 1
    duplicates = sorted(value for value, count in parent_counts.items() if count > 1)
    if duplicates:
        raise ConfigError(f'Batch Segment Planner duplicate input identities: {duplicates[:10]}.')
    records.sort(key=lambda record: (record['source_id'], record['parent_id'], record['start'], record['end']))

    window, hop, minimum = policy['window_ns'], policy['hop_ns'], policy['min_region_ns']
    if hop > window:
        issues.append({'code': 'gaps_possible', 'severity': 'info', 'message': 'hop_sec exceeds window_sec; grid gaps are intentional and reported as uncovered.'})
    regions: list[dict[str, Any]] = []
    planned_rows: list[dict[str, str]] = []
    no_region = 0

    def short(record: dict[str, Any], code: str, message: str) -> None:
        if policy['short_policy'] == 'error':
            raise ConfigError('Batch Segment Planner row {}: {}: {}'.format(record['position'], code, message))
        issues.append({'code': code, 'severity': 'warning', 'parent_id': record['parent_id'], 'message': message})

    for record in records:
        start, end = record['start'], record['end']
        length = end - start
        count = 1 + (length - window) // hop if length >= window else 0
        if count > MAX_REGIONS - len(regions):
            raise ConfigError(f'Batch Segment Planner exceeds the {MAX_REGIONS} region limit.')
        entries = [(start + number * hop, start + number * hop + window, 0, 'grid') for number in range(count)]
        if not entries and policy['boundary'] in {'drop', 'cover_tail'}:
            short(record, 'input_shorter_than_window', 'The input cannot contain a full window under the chosen boundary policy.')
        elif policy['boundary'] == 'pad':
            candidate = start if not entries else start + count * hop
            needs_tail = not entries or entries[-1][1] < end
            if needs_tail and candidate < end:
                available = end - candidate
                if available < minimum:
                    short(record, 'tail_too_short', 'The available tail is shorter than min_region_sec; no partial window was emitted.')
                else:
                    entries.append((candidate, end, window - available, 'pad_tail'))
            elif needs_tail:
                issues.append({
                    'code': 'tail_grid_unreachable', 'severity': 'warning', 'parent_id': record['parent_id'],
                    'message': 'The next grid start is beyond the input end; the remaining tail is uncovered.',
                })
        elif policy['boundary'] == 'cover_tail' and entries and entries[-1][1] < end:
            entries.append((end - window, end, 0, 'cover_tail'))
        if len(regions) + len(entries) > MAX_REGIONS:
            raise ConfigError(f'Batch Segment Planner exceeds the {MAX_REGIONS} region limit.')
        if not entries:
            no_region += 1
        record['intervals'] = []
        for first, last, padding, action in entries:
            if first < start or last > end or first >= last or last - first < minimum or padding < 0:
                raise ConfigError('Internal segment bounds are empty, too short, or outside the input domain.')
            region_id = _identity('region', {
                'source_id': record['source_id'], 'parent_id': record['parent_id'],
                'start_ns': first, 'end_ns': last, 'window_ns': window, 'pad_right_ns': padding,
            })
            regions.append({
                'region_id': region_id, 'parent_id': record['parent_id'], 'source_id': record['source_id'],
                'input_parent_id': _cell(record['row'], 'parent_id'),
                'audio_path': str(record['path']), 'input_audio_path': record['input_audio_path'],
                'start_ns': first, 'end_ns': last, 'pad_right_ns': padding,
                'start_sec': _sec(first), 'end_sec': _sec(last),
                'available_duration_sec': _sec(last - first), 'requested_window_sec': _sec(window),
                'pad_right_sec': _sec(padding), 'boundary_action': action,
            })
            planned_rows.append(_region_row(record, region_id, first, last, padding, policy))
            record['intervals'].append((first, last))

    grouped: dict[str, dict[str, Any]] = {}
    parents: list[dict[str, Any]] = []
    for record in records:
        path = str(record['path'])
        group = grouped.setdefault(path, {'domains': [], 'intervals': [], 'source_ids': set(), 'durations': set()})
        group['domains'].append((record['start'], record['end']))
        group['intervals'].extend(record['intervals'])
        group['source_ids'].add(record['source_id'])
        if record['source_duration'] is not None:
            group['durations'].add(record['source_duration'])
        parents.append({
            'parent_id': record['parent_id'], 'source_id': record['source_id'], 'audio_path': path,
            'source_duration_sec': _sec(record['source_duration']) if record['source_duration'] is not None else None,
            'duration_evidence': record['duration_evidence'], 'region_count': len(record['intervals']),
            'coverage': _view([(record['start'], record['end'])], record['intervals']),
        })
    sources: list[dict[str, Any]] = []
    for path in sorted(grouped):
        group = grouped[path]
        if len(group['durations']) > 1:
            raise ConfigError(f'Batch Segment Planner conflicting source durations for {path}.')
        duration = next(iter(group['durations'])) if group['durations'] else None
        if duration is not None and any(end > duration for _, end in group['domains']):
            raise ConfigError(f'Batch Segment Planner input bounds exceed another row\'s source duration for {path}.')
        sources.append({
            'audio_path': path, 'source_ids': sorted(group['source_ids']),
            'source_duration_sec': _sec(duration) if duration is not None else None,
            'input_coverage': _view(group['domains'], group['intervals']),
            'source_coverage': _view([(0, duration)], group['intervals']) if duration is not None else None,
        })
    domain_ns = sum(item['input_coverage']['domain_ns'] for item in sources)
    covered_ns = sum(item['input_coverage']['covered_ns'] for item in sources)
    known_fraction = covered_ns / domain_ns if domain_ns else None
    status = 'incomplete' if skipped or no_region else (
        'warning' if any(issue['severity'] == 'warning' for issue in issues) else 'planned'
    )
    fingerprint = _identity('segment-plan', {
        'version': VERSION, 'policy': policy,
        'parents': [{
            'parent_id': record['parent_id'], 'source_id': record['source_id'],
            'source_identity_path': record['identity_path'], 'start_ns': record['start'],
            'end_ns': record['end'], 'source_duration_ns': record['source_duration'],
        } for record in records],
        'regions': [{name: region[name] for name in (
            'region_id', 'parent_id', 'source_id', 'start_ns', 'end_ns', 'pad_right_ns',
        )} for region in regions],
        'skipped_row_hashes': sorted(skipped),
    })
    return {
        'rows': planned_rows, 'regions': regions, 'parents': parents, 'sources': sources,
        'issues': issues, 'invalid_skipped_rows': len(skipped), 'unplanned_known_parent_rows': no_region,
        'status': status, 'fingerprint': fingerprint,
        'input_domain_coverage': {
            'domain_ns': domain_ns, 'covered_ns': covered_ns, 'uncovered_ns': domain_ns - covered_ns,
            'domain_sec': _sec(domain_ns), 'covered_sec': _sec(covered_ns),
            'uncovered_sec': _sec(domain_ns - covered_ns), 'known_domain_fraction': known_fraction,
            'complete_input_fraction': None if skipped else known_fraction,
        },
    }


def _reserve_directory(run_dir: Path, operation_index: int) -> Path:
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f'batch-segment-{operation_index:03d}'
    number = 0
    while True:
        path = root / (stem if number == 0 else f'{stem}-{number}')
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def materialize_batch_segment_plan(
    rows: list[dict[str, str]], fieldnames: list[str], params: dict[str, Any], *,
    source: Path, source_digest: str, source_count: int, input_lineage_id: str,
    operation_id: str, operation_index: int, run_dir: Path,
    normalize_rows: Callable[[list[dict[str, str]]], list[dict[str, str]]],
    original_sources: dict[int, str],
) -> tuple[list[dict[str, str]], dict[str, Any], list[str]]:
    '''Persist planning artifacts; return region rows only for explicit planning use.'''
    policy = validate_segment_policy(params)
    prepared = _prepare(rows, fieldnames, policy, source, original_sources)
    input_fields = list(fieldnames)
    for name in sorted({key for row in rows for key in row}):
        if name not in input_fields:
            input_fields.append(name)
    region_fields = list(input_fields)
    for name in REGION_FIELDS:
        if name not in region_fields:
            region_fields.append(name)

    directory = _reserve_directory(run_dir, operation_index)
    snapshot_path = directory / 'input.csv'
    region_rows_path = directory / 'regions.csv'
    manifest_path = directory / 'region.manifest.json'
    coverage_path = directory / 'coverage.report.json'
    pipeline._write_manifest(snapshot_path, normalize_rows(rows), fieldnames=input_fields)
    pipeline._write_manifest(region_rows_path, normalize_rows(prepared['rows']), fieldnames=region_fields)
    snapshot_digest = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    region_digest = hashlib.sha256(region_rows_path.read_bytes()).hexdigest()
    source_ref = DatasetRef(
        path=str(source), manifest_format='csv', example_count=source_count,
        digest=source_digest, digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), extra={'digest_scope': DIGEST_SCOPE}),
    ).to_dict()
    snapshot_ref = DatasetRef(
        path=str(snapshot_path), manifest_format='csv', example_count=len(rows),
        digest=snapshot_digest, digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), transform='batch_segment_input_snapshot', extra={
            'source_manifest_sha256': source_digest, 'input_lineage_id': input_lineage_id,
            'digest_scope': DIGEST_SCOPE,
        }),
    ).to_dict()
    region_ref = DatasetRef(
        path=str(region_rows_path), manifest_format='csv', example_count=len(prepared['rows']),
        digest=region_digest, digest_algorithm='sha256', digest_verified=True,
        provenance=Provenance(source=str(source), transform='batch_segment_planning', extra={
            'source_manifest_sha256': source_digest, 'input_lineage_id': input_lineage_id,
            'digest_scope': DIGEST_SCOPE, 'planning_only': True, 'training_prohibited': True,
            'bounds_applied_to_audio': False, 'group_split_source_parent_column': 'region_ancestor_id',
        }),
    ).to_dict()
    coverage = {
        'kind': 'segment_coverage_report', 'version': VERSION, 'schema_version': VERSION,
        'path': str(coverage_path), 'region_manifest_path': str(manifest_path),
        'fingerprint': prepared['fingerprint'], 'status': prepared['status'],
        'coordinate_system': 'Half-open seconds from the start of each referenced audio_path; integer nanoseconds are authoritative.',
        'scope': 'Input coverage is the union of asserted input row domains per audio file. Source coverage, when duration is known, uses the full source domain. Neither verifies audio bytes.',
        'source_manifest_csv_sha256': source_digest, 'current_input_csv_sha256': snapshot_digest,
        'region_rows_csv_sha256': region_digest, 'digest_scope': DIGEST_SCOPE, 'source_bytes_verified': False,
        'input_rows': len(rows), 'invalid_skipped_rows': prepared['invalid_skipped_rows'],
        'unplanned_known_parent_rows': prepared['unplanned_known_parent_rows'],
        'region_count': len(prepared['regions']), 'input_domain_coverage': prepared['input_domain_coverage'],
        'sources': prepared['sources'], 'parents': prepared['parents'], 'diagnostics': prepared['issues'],
    }
    manifest = {
        'kind': 'region_manifest', 'version': VERSION, 'schema_version': VERSION, 'path': str(manifest_path),
        'policy': policy, 'policy_fingerprint': _identity('segment-policy', policy),
        'fingerprint': prepared['fingerprint'],
        'fingerprint_scope': 'Normalized policy, source/path identities, input domains, planned coordinates and skipped-row hashes; independent of row order and artifact destination. Source bytes, captions and execution environment are not hashed.',
        'input': {
            'manifest_ref': source_ref, 'current_rows_ref': snapshot_ref,
            'input_lineage_id': input_lineage_id, 'operation_id': operation_id,
            'note': 'The original CSV digest covers bytes read; the snapshot records current rows after earlier operations.',
        },
        'region_rows_ref': region_ref, 'coverage_report_path': str(coverage_path),
        'region_count': len(prepared['regions']), 'regions': prepared['regions'],
        'semantics': {
            'planning_only': True, 'training_prohibited': True, 'audio_cut': False,
            'padding_materialized': False, 'bounds_applied_to_audio': False, 'source_bytes_verified': False,
            'audio_path_resolution': 'Absolute paths resolve relative input paths against the original manifest directory.',
            'group_split_source_parent_column': 'region_ancestor_id',
        },
    }
    for path, payload in ((manifest_path, manifest), (coverage_path, coverage)):
        with path.open('x', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
    summary = {
        'kind': 'batch_segment_plan', 'version': VERSION,
        'region_manifest_path': str(manifest_path), 'coverage_report_path': str(coverage_path),
        'input_rows_ref': snapshot_ref, 'region_rows_ref': region_ref,
        'region_count': len(prepared['regions']), 'fingerprint': prepared['fingerprint'],
        'status': prepared['status'], 'output_mode': policy['output_mode'],
        'audio_cut': False, 'padding_materialized': False,
    }
    return prepared['rows'], summary, region_fields
