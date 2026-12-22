'''Bounded, read-only analysis of managed E16 grid evidence and review ratings.

A score unit is one generated grid case with exactly one currently verified
media file. Reused baselines, multi-file cases and unavailable files are not
scored. The latest rating event for the run-relative artifact ID is used;
absent, cleared and invalid values are different states. User and legacy
ratings are summarized separately. No prompt text, paths, binding, exception
messages, or review comments are copied into the report.

The percentile bootstrap treats rated cases as independent and exchangeable,
not raters. The store does not identify raters; correlations and selection
bias can make the interval misleading. Scores do not replace listening.
'''
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from arrietty.training import metrics_lineage_store as ml
from arrietty.training.artifact_index import _identity
from arrietty.training.review_store import SCHEMA_VERSION, _TABLES
from arrietty.training.run_comparison import ComparisonError, _read_file, _resolve

MAX_CASES = 2000
MAX_FILES = 4000
MAX_EVENTS = 50000
MAX_EVALUATIONS = 32
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_EVENT_BYTES = 16 * 1024 * 1024
MAX_REVIEW_BYTES = 32 * 1024 * 1024
MAX_MEDIA_FILE_BYTES = 64 * 1024 * 1024
MAX_MEDIA_BYTES = 256 * 1024 * 1024
MAX_REPORT_BYTES = 8 * 1024 * 1024
_MEDIA = {'.wav', '.flac', '.mp3', '.ogg', '.m4a', '.mid', '.midi'}
_STATUSES = ('generated', 'reused', 'missing', 'failed', 'cancelled', 'not_attempted', 'running')
_AVAILABILITY = ('available', 'missing_now', 'changed_now', 'invalidated', 'unverified', 'not_available')
_RATINGS = ('rated_user', 'rated_legacy', 'absent', 'cleared', 'invalid', 'excluded_not_generated', 'excluded_reused', 'excluded_unavailable', 'excluded_multiple_files')
_DIMENSIONS = ('prompt', 'seed', 'checkpoint')


class CoverageError(Exception):
    def __init__(self, detail: str, status: int = 400, code: str = 'invalid_coverage') -> None:
        super().__init__(detail)
        self.status = status
        self.code = code


def _fail(detail: str, status: int = 400, code: str = 'invalid_coverage') -> None:
    raise CoverageError(detail, status, code)


def _bad_manifest() -> None:
    _fail('The evaluation manifest is incomplete, inconsistent, or unsupported.', 422, 'corrupt_manifest')


def _dump(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stable(namespace: str, value: Any) -> str:
    return _sha(_dump({'namespace': namespace, 'value': value}))


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate key')
        result[key] = value
    return result


def _constant(_: str) -> None:
    raise ValueError('non-finite number')


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('non-finite number')
    return value


def _load(raw: bytes) -> Any:
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_float)
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
        _fail('Recorded JSON is corrupt or unsupported.', 422, 'corrupt_evidence')


def _id(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,127}', value) is None or '..' in value:
        _fail('Invalid managed run ID.', 400, 'invalid_run_id')
    return value


def _execution(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{32}', value) is None:
        _fail('Invalid evaluation ID.', 400, 'invalid_evaluation_id')
    return value


def _digest(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        _fail('A valid manifest digest is required.', 400, 'invalid_digest')
    return value


def _text(value: Any) -> str:
    if type(value) is not str or not value or len(value) > 8192 or chr(0) in value:
        _bad_manifest()
    try:
        value.encode('utf-8')
    except UnicodeError:
        _bad_manifest()
    return value


def _number(value: Any) -> int | float:
    if type(value) not in (int, float):
        _bad_manifest()
    try:
        if not math.isfinite(value):
            _bad_manifest()
    except (OverflowError, ValueError):
        _bad_manifest()
    return value


def _seed(value: Any) -> int:
    if type(value) is not int or value.bit_length() > 128:
        _bad_manifest()
    return value


def _step(value: Any) -> int | None:
    if value is not None and (type(value) is not int or value < 0 or value.bit_length() > 64):
        _bad_manifest()
    return value


def _rel(value: Any) -> PurePosixPath:
    if (type(value) is not str or not value or len(value) > 4096 or chr(0) in value
            or chr(92) in value or ':' in value or any(ord(c) < 32 for c in value)):
        _fail('Evidence contains an unsafe relative path.', 403, 'unsafe_file')
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or '..' in path.parts or path.as_posix() != value:
        _fail('Evidence contains an unsafe relative path.', 403, 'unsafe_file')
    return path


def validate_params(value: Any) -> dict[str, Any]:
    keys = {'group_by', 'confidence_percent', 'resamples', 'seed', 'min_samples'}
    if not isinstance(value, dict) or set(value) != keys:
        _fail('All aggregation parameters are required.', 400, 'invalid_parameters')
    groups = value['group_by']
    if (not isinstance(groups, list) or not groups or len(groups) > 3
            or any(type(item) is not str or item not in _DIMENSIONS for item in groups)
            or len(set(groups)) != len(groups)):
        _fail('Select distinct prompt, seed, or checkpoint grouping dimensions.', 400, 'invalid_parameters')
    limits = {'confidence_percent': (80, 99), 'resamples': (200, 2000),
              'seed': (0, 4294967295), 'min_samples': (5, 100)}
    for key, (low, high) in limits.items():
        number = value[key]
        if type(number) is not int or not low <= number <= high:
            _fail(f'{key} must be an integer from {low} to {high}.', 400, 'invalid_parameters')
    return {'group_by': [name for name in _DIMENSIONS if name in groups],
            'confidence_percent': value['confidence_percent'], 'resamples': value['resamples'],
            'seed': value['seed'], 'min_samples': value['min_samples']}


def _read(path: Path | str, limit: int, *, dir_fd: int | None = None) -> tuple[dict[str, Any], bytes | None]:
    try:
        return _read_file(path, limit, dir_fd=dir_fd)
    except ComparisonError as exc:
        if exc.code == 'source_too_large':
            _fail('Evidence exceeds the coverage size limit.', 413, 'source_too_large')
        _fail(str(exc), exc.status, exc.code)


def _read_relative(root: Path, relative: str, limit: int) -> tuple[dict[str, Any], bytes | None]:
    rel = _rel(relative)
    parent = root.joinpath(*rel.parts[:-1])
    try:
        if ml.checked_run_dir(parent) != parent:
            _fail('Evidence directory is unsafe.', 403, 'unsafe_file')
    except FileNotFoundError:
        return {'state': 'missing'}, None
    except (ml.UnsafeMetricsStore, OSError, ValueError, RuntimeError):
        _fail('Evidence directory is unsafe.', 403, 'unsafe_file')
    return _read(parent / rel.name, limit)


def _run_sources(project: Path, manager: Any, checked_output: Callable[[object], Path], run_id: str) -> tuple[Path, dict[str, Any], dict[str, Any], bytes | None]:
    root = _resolve(project, manager, checked_output, _id(run_id))
    reports = project / 'output' / 'evaluation-coverage'
    if reports.is_relative_to(root) or root.is_relative_to(reports):
        _fail('Managed run output overlaps the report directory.', 403, 'unsafe_run')
    run_mark, run_raw = _read(root / 'run.json', 2 * 1024 * 1024)
    if run_raw is None:
        _fail('Managed run record not found.', 404, 'run_not_found')
    record = _load(run_raw)
    if not isinstance(record, dict) or record.get('run_id') != run_id or record.get('output_dir') != str(root):
        _fail('Managed run record has an invalid identity.', 422, 'corrupt_run')
    event_mark, events = _read(root / 'events.jsonl', MAX_EVENT_BYTES)
    return root, run_mark, event_mark, events


def _discover(root: Path, raw: bytes | None) -> dict[str, str]:
    if raw is None or not raw:
        return {}
    if not raw.endswith(b'\n'):
        _fail('Run events are incomplete; retry.', 409, 'evidence_changed')
    found: dict[str, str] = {}
    for index, line in enumerate(raw.splitlines()):
        if index >= MAX_EVENTS:
            _fail('Run events exceed the coverage limit.', 413, 'source_too_large')
        if not line:
            continue
        event = _load(line)
        if not isinstance(event, dict):
            _fail('Run events are corrupt.', 422, 'corrupt_evidence')
        if event.get('kind') != 'evaluation_grid':
            continue
        payload = event.get('payload')
        if not isinstance(payload, dict):
            _fail('Evaluation events are corrupt.', 422, 'corrupt_evidence')
        if payload.get('kind') != 'execution':
            continue
        if payload.get('version') != 1:
            _fail('Unsupported evaluation event.', 422, 'corrupt_evidence')
        try:
            execution_id = _execution(payload.get('execution_id'))
        except CoverageError:
            _fail('Evaluation events have an invalid identity.', 422, 'corrupt_evidence')
        text = payload.get('manifest_path')
        if not isinstance(text, str) or chr(92) in text or chr(0) in text:
            _fail('Evaluation event path is unsafe.', 403, 'unsafe_file')
        path = Path(text)
        if (not path.is_absolute() or '..' in path.parts or path.name != 'manifest.json'
                or path.parent.name != 'generation-' + execution_id
                or payload.get('execution_dir') != str(path.parent)):
            _fail('Evaluation event path is unsafe.', 403, 'unsafe_file')
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            _fail('Evaluation evidence is outside the managed run.', 403, 'unsafe_file')
        _rel(relative)
        if str(root / relative) != text:
            _fail('Evaluation event path is unsafe.', 403, 'unsafe_file')
        if execution_id in found and found[execution_id] != relative:
            _fail('Evaluation events disagree about an identity.', 422, 'corrupt_evidence')
        found[execution_id] = relative
        if len(found) > MAX_EVALUATIONS:
            _fail('Run contains too many evaluations to inspect.', 413, 'source_too_large')
    return found


def _manifest(root: Path, execution_id: str, relative: str) -> tuple[dict[str, Any], bytes | None, dict[str, Any] | None]:
    mark, raw = _read_relative(root, relative, MAX_MANIFEST_BYTES)
    if raw is None:
        return mark, None, None
    value = _load(raw)
    generation = root.joinpath(*_rel(relative).parent.parts)
    if (not isinstance(value, dict) or value.get('kind') != 'eval_manifest' or value.get('version') != 1
            or value.get('execution_id') != execution_id or value.get('generation_dir') != str(generation)
            or value.get('status') not in {'running', 'generated', 'missing', 'failed', 'cancelled'}):
        _bad_manifest()
    return mark, raw, value


def _same_sources(root: Path, run_mark: dict[str, Any], event_mark: dict[str, Any]) -> None:
    current_run, _ = _read(root / 'run.json', 2 * 1024 * 1024)
    current_events, _ = _read(root / 'events.jsonl', MAX_EVENT_BYTES)
    if current_run != run_mark or current_events != event_mark:
        _fail('Run evidence changed; refresh and retry.', 409, 'evidence_changed')


def list_evidence(project_root: Path, manager: Any, checked_output: Callable[[object], Path], run_id: str) -> dict[str, Any]:
    project = Path(project_root).resolve()
    root, run_mark, event_mark, raw = _run_sources(project, manager, checked_output, run_id)
    entries = _discover(root, raw)
    evaluations: list[dict[str, Any]] = []
    total = 0
    for execution_id, relative in sorted(entries.items()):
        _, data, manifest = _manifest(root, execution_id, relative)
        if data is None or manifest is None:
            evaluations.append({'execution_id': execution_id, 'status': 'manifest_missing', 'manifest_sha256': None, 'planned_cases': None})
            continue
        total += len(data)
        if total > 32 * 1024 * 1024:
            _fail('Evaluation manifests exceed the listing limit.', 413, 'source_too_large')
        requested = manifest.get('requested')
        planned = requested.get('logical_cases') if isinstance(requested, dict) else None
        if type(planned) is not int or planned < 0:
            planned = None
        evaluations.append({'execution_id': execution_id, 'status': manifest['status'],
                            'manifest_sha256': _sha(data), 'planned_cases': planned})
    _same_sources(root, run_mark, event_mark)
    return {'schema': 'arrietty-evaluation-evidence/1', 'run_id': run_id, 'evaluations': evaluations}


def _prepare(manifest: Any, generation_relative: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    generation = _rel(generation_relative)
    if not isinstance(manifest, dict) or manifest.get('kind') != 'eval_manifest' or manifest.get('version') != 1:
        _bad_manifest()
    try:
        _execution(manifest.get('execution_id'))
    except CoverageError:
        _bad_manifest()
    requested = manifest.get('requested')
    if not isinstance(requested, dict):
        _bad_manifest()
    suite_id = _text(requested.get('suite_id'))
    suite_revision = _text(requested.get('suite_revision'))
    base = requested.get('base_identity')
    if base is not None:
        base = _text(base)
    compare_base = requested.get('compare_base')
    if type(compare_base) is not bool or (compare_base and base is None):
        _bad_manifest()
    checkpoints = requested.get('checkpoints')
    prompts = requested.get('prompts')
    strengths = requested.get('adapter_strengths')
    if (not isinstance(checkpoints, list) or not checkpoints or len(checkpoints) > MAX_CASES
            or not isinstance(prompts, list) or not prompts or len(prompts) > MAX_CASES
            or not isinstance(strengths, list) or not strengths or len(strengths) > MAX_CASES):
        _bad_manifest()
    points: dict[str, int | None] = {}
    for point in checkpoints:
        if not isinstance(point, dict):
            _bad_manifest()
        identity = _text(point.get('identity'))
        if identity in points:
            _bad_manifest()
        points[identity] = _step(point.get('step'))
    prompt_axes: list[tuple[str, str, list[int]]] = []
    prompt_ids: set[str] = set()
    for prompt in prompts:
        if not isinstance(prompt, dict):
            _bad_manifest()
        identifier = _text(prompt.get('source_case_id'))
        revision = _text(prompt.get('source_case_revision'))
        seeds = prompt.get('seeds')
        if identifier in prompt_ids or not isinstance(seeds, list) or not seeds or len(seeds) > MAX_CASES:
            _bad_manifest()
        clean_seeds = [_seed(seed) for seed in seeds]
        if len(set(clean_seeds)) != len(clean_seeds):
            _bad_manifest()
        prompt_ids.add(identifier)
        prompt_axes.append((identifier, revision, clean_seeds))
    clean_strengths = [_number(item) for item in strengths]
    if len(set(clean_strengths)) != len(clean_strengths):
        _bad_manifest()
    variants = ('base', 'adapter') if compare_base else ('adapter',)
    planned = len(points) * sum(len(item[2]) for item in prompt_axes) * len(clean_strengths) * len(variants)
    if planned > MAX_CASES:
        _fail('Evaluation exceeds the logical-case limit.', 413, 'source_too_large')
    cases_raw = manifest.get('cases')
    if (type(requested.get('logical_cases')) is not int or requested['logical_cases'] != planned
            or not isinstance(cases_raw, list) or len(cases_raw) != planned):
        _bad_manifest()
    expected = {(prompt, revision, checkpoint, seed, strength, variant)
                for checkpoint in points for prompt, revision, seeds in prompt_axes for seed in seeds
                for strength in clean_strengths for variant in variants}
    seen_axes: set[tuple[Any, ...]] = set()
    seen_ids: set[str] = set()
    seen_renders: set[str] = set()
    cases: list[dict[str, Any]] = []
    files: dict[str, dict[str, Any]] = {}
    for raw in cases_raw:
        if not isinstance(raw, dict):
            _bad_manifest()
        prompt = _text(raw.get('source_case_id'))
        revision = _text(raw.get('source_case_revision'))
        checkpoint = _text(raw.get('checkpoint_identity'))
        seed = _seed(raw.get('seed'))
        strength = _number(raw.get('adapter_strength'))
        variant = raw.get('variant')
        axes = (prompt, revision, checkpoint, seed, strength, variant)
        if (axes not in expected or axes in seen_axes or raw.get('suite_id') != suite_id
                or raw.get('suite_revision') != suite_revision or raw.get('base_identity') != base
                or _step(raw.get('checkpoint_step')) != points[checkpoint]):
            _bad_manifest()
        identity = {'suite_id': suite_id, 'suite_revision': suite_revision, 'source_case_id': prompt,
                    'source_case_revision': revision, 'checkpoint_identity': checkpoint, 'seed': seed,
                    'adapter_strength': strength, 'variant': variant, 'base_identity': base}
        case_id, render_id = raw.get('case_id'), raw.get('render_id')
        if (case_id != _stable('grid-case/1', identity) or render_id != _stable('grid-render/1', identity)
                or case_id in seen_ids or render_id in seen_renders):
            _bad_manifest()
        status = raw.get('status')
        attempted = raw.get('attempted')
        if (status not in _STATUSES or type(attempted) is not bool
                or (status == 'generated' and not attempted) or (status == 'reused' and attempted)):
            _bad_manifest()
        raw_files = raw.get('files')
        if not isinstance(raw_files, list) or len(raw_files) > 32:
            _bad_manifest()
        selected: list[dict[str, Any]] = []
        if status == 'generated':
            if not raw_files:
                _bad_manifest()
            for item in raw_files:
                if not isinstance(item, dict) or item.get('status') != 'recorded' or item.get('selection') not in ('returned', 'discovered'):
                    _bad_manifest()
                case_relative = _rel(item.get('case_relative_path'))
                relative = _rel(item.get('relative_path'))
                if relative != PurePosixPath('cases') / render_id / case_relative or case_relative.suffix.lower() not in _MEDIA:
                    _bad_manifest()
                file_id = _stable('grid-file/1', {'render_id': render_id, 'case_relative_path': case_relative.as_posix()})
                size, digest = item.get('size_bytes'), item.get('sha256')
                if (item.get('file_id') != file_id or type(size) is not int or size <= 0
                        or not isinstance(digest, str) or re.fullmatch('sha256:[0-9a-f]{64}', digest) is None):
                    _bad_manifest()
                run_relative = (generation / relative).as_posix()
                if run_relative in files:
                    _bad_manifest()
                normalized = {'file_id': file_id, 'relative': relative.as_posix(), 'run_relative': run_relative,
                              'size': size, 'sha256': digest[7:]}
                files[run_relative] = normalized
                selected.append(normalized)
                if len(files) > MAX_FILES:
                    _fail('Evaluation exceeds the media-file limit.', 413, 'source_too_large')
        evidence = raw.get('evidence_status')
        attestation = ('valid' if evidence in ('validated_at_recording', 'validated_at_finish') else
                       'invalidated' if evidence == 'invalidated' else 'unverified')
        cases.append({'case_id': case_id, 'render_id': render_id, 'prompt': 'prompt-' + _stable('coverage-prompt/1', [prompt, revision]),
                      'seed_int': seed, 'seed': str(seed), 'checkpoint': 'checkpoint-' + _stable('coverage-checkpoint/1', checkpoint),
                      'checkpoint_step': points[checkpoint], 'variant': variant, 'adapter_strength': strength,
                      'status': status, 'attestation': attestation, 'files': selected,
                      '_axes': (prompt, revision, seed, strength, base), '_checkpoint_identity': checkpoint,
                      '_baseline': raw.get('baseline'), '_evidence': evidence})
        seen_axes.add(axes)
        seen_ids.add(case_id)
        seen_renders.add(render_id)
    if seen_axes != expected:
        _bad_manifest()
    by_render = {case['render_id']: case for case in cases}
    for case in cases:
        if case['status'] != 'reused':
            continue
        baseline = case['_baseline']
        if not isinstance(baseline, dict) or case['variant'] != 'base':
            _bad_manifest()
        source = by_render.get(baseline.get('source_render_id'))
        if (source is None or source['status'] != 'generated' or source['variant'] != 'base'
                or source['_axes'] != case['_axes'] or baseline.get('comparison_render_id') != case['render_id']
                or baseline.get('source_grid_case_id') != source['case_id']
                or baseline.get('source_checkpoint_identity') != source['_checkpoint_identity']):
            _bad_manifest()
        refs = baseline.get('files')
        if not isinstance(refs, list) or not all(isinstance(item, dict) for item in refs):
            _bad_manifest()
        recorded = [(item.get('file_id'), item.get('relative_path'), item.get('size_bytes'), item.get('sha256')) for item in refs]
        expected_refs = [(item['file_id'], item['relative'], item['size'], 'sha256:' + item['sha256']) for item in source['files']]
        if recorded != expected_refs:
            _bad_manifest()
        case['files'] = source['files']
        if source['attestation'] == 'invalidated' or baseline.get('evidence_status') == 'invalidated' or case['_evidence'] == 'invalidated':
            case['attestation'] = 'invalidated'
        elif (source['attestation'] == 'valid' and baseline.get('evidence_status') == 'validated_at_reference'
              and case['_evidence'] == 'validated_at_reuse'):
            case['attestation'] = 'valid'
        else:
            case['attestation'] = 'unverified'
    cases.sort(key=lambda item: item['case_id'])
    return cases, files


def _observe(root: Path, files: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    consumed = 0
    for relative, item in sorted(files.items()):
        if item['size'] > MAX_MEDIA_FILE_BYTES:
            _fail('A sample exceeds the coverage media limit.', 413, 'source_too_large')
        limit = min(MAX_MEDIA_FILE_BYTES, MAX_MEDIA_BYTES - consumed)
        mark, data = _read_relative(root, relative, limit)
        if data is None:
            result[relative] = {'state': 'missing', 'mark': mark}
            continue
        consumed += len(data)
        state = 'available' if len(data) == item['size'] and _sha(data) == item['sha256'] else 'changed'
        result[relative] = {'state': state, 'mark': mark}
    return result


def _availability(case: dict[str, Any], media_states: dict[str, str]) -> str:
    if case['status'] not in ('generated', 'reused'):
        return 'not_available'
    if case['attestation'] != 'valid':
        return case['attestation']
    states = [media_states.get(item['run_relative'], 'unverified') for item in case['files']]
    if not states or any(state not in ('available', 'missing', 'changed') for state in states):
        return 'unverified'
    if 'missing' in states:
        return 'missing_now'
    if 'changed' in states:
        return 'changed_now'
    return 'available'


def _eligible(case: dict[str, Any]) -> bool:
    return case['status'] == 'generated' and case['availability'] == 'available' and len(case['files']) == 1


def _rating(row: Any) -> tuple[str, int | None]:
    if row is None:
        return 'absent', None
    if not isinstance(row, dict):
        return 'invalid', None
    version, value, source = row.get('version'), row.get('value'), row.get('source')
    if type(version) is int and version == 0 and value is None and source is None:
        return 'absent', None
    if type(version) is not int or not 1 <= version < 2147483647 or source not in ('user', 'legacy'):
        return 'invalid', None
    if value is None:
        return 'cleared', None
    if type(value) is not int or not 1 <= value <= 5:
        return 'invalid', None
    return 'rated_' + source, value


def _counts() -> dict[str, int]:
    return {'planned': 0, **{key: 0 for key in _STATUSES}, **{key: 0 for key in _AVAILABILITY}}


def _add_count(counts: dict[str, int], case: dict[str, Any]) -> None:
    counts['planned'] += 1
    counts[case['status']] += 1
    counts[case['availability']] += 1


def _interval(values: list[int], key: dict[str, Any], source: str, params: dict[str, Any]) -> list[float]:
    # SplitMix64 and integer percentile indices are specified here, not delegated
    # to a platform RNG or an unspecified quantile implementation.
    mask = (1 << 64) - 1
    state = int.from_bytes(hashlib.sha256(_dump({'seed': params['seed'], 'group': key, 'source': source})).digest()[:8], 'big')
    n = len(values)
    sums: list[int] = []
    for _ in range(params['resamples']):
        total = 0
        for _ in range(n):
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            z ^= z >> 31
            total += values[z % n]
        sums.append(total)
    sums.sort()
    tail = 100 - params['confidence_percent']
    last = len(sums) - 1
    low = tail * last // 200
    high = ((200 - tail) * last + 199) // 200
    return [sums[low] / n, sums[high] / n]


def _analyse(cases: list[dict[str, Any]], ratings: dict[str, Any], media_states: dict[str, str],
             params: dict[str, Any], run_id: str, execution_id: str) -> dict[str, Any]:
    if not isinstance(ratings, dict) or not isinstance(media_states, dict):
        _fail('Ratings and media observations must be mappings.', 400, 'invalid_input')
    overall = _counts()
    rating_counts = {key: 0 for key in _RATINGS}
    axes: dict[str, dict[Any, dict[str, Any]]] = {'prompts': {}, 'seeds': {}, 'checkpoints': {}}
    groups: dict[bytes, dict[str, Any]] = {}
    unavailable: list[dict[str, Any]] = []
    selected_ratings: list[list[Any]] = []
    seen_artifacts: set[str] = set()
    for case in cases:
        case['availability'] = _availability(case, media_states)
        _add_count(overall, case)
        axis_keys = {'prompts': case['prompt'], 'seeds': case['seed_int'], 'checkpoints': case['checkpoint']}
        for axis, axis_key in axis_keys.items():
            if axis_key not in axes[axis]:
                entry = {'key': str(axis_key), 'counts': _counts()}
                if axis == 'checkpoints':
                    entry['step'] = case['checkpoint_step']
                axes[axis][axis_key] = entry
            _add_count(axes[axis][axis_key]['counts'], case)
        key: dict[str, Any] = {'variant': case['variant'], 'adapter_strength': case['adapter_strength']}
        for dimension in params['group_by']:
            key[dimension] = case[dimension]
            if dimension == 'checkpoint':
                key['checkpoint_step'] = case['checkpoint_step']
        encoded = _dump(key)
        if encoded not in groups:
            groups[encoded] = {'key': key, 'coverage': _counts(), 'ratings': {name: 0 for name in _RATINGS},
                               '_values': {'user': [], 'legacy': []}}
        group = groups[encoded]
        _add_count(group['coverage'], case)
        value: int | None = None
        if case['status'] == 'reused':
            state = 'excluded_reused'
        elif case['status'] != 'generated':
            state = 'excluded_not_generated'
        elif case['availability'] != 'available':
            state = 'excluded_unavailable'
        elif len(case['files']) != 1:
            state = 'excluded_multiple_files'
        else:
            artifact_id = _identity(case['files'][0]['run_relative'])
            if artifact_id in seen_artifacts:
                _bad_manifest()
            seen_artifacts.add(artifact_id)
            row = ratings.get(artifact_id)
            state, value = _rating(row)
            version = row.get('version') if isinstance(row, dict) else None
            if type(version) is not int or not 0 <= version < 2147483647:
                version = None
            selected_ratings.append([artifact_id, state, value, version])
        rating_counts[state] += 1
        group['ratings'][state] += 1
        if value is not None:
            group['_values'][state.removeprefix('rated_')].append(value)
        if case['availability'] != 'available':
            unavailable.append({name: case[name] for name in ('case_id', 'prompt', 'seed', 'checkpoint', 'checkpoint_step', 'variant', 'adapter_strength', 'status', 'availability')})
    output_groups: list[dict[str, Any]] = []
    for encoded in sorted(groups):
        group = groups[encoded]
        scores = []
        for source in ('user', 'legacy'):
            values = group['_values'][source]
            n = len(values)
            enough = n >= params['min_samples']
            scores.append({'source': source, 'n': n, 'mean': sum(values) / n if n else None,
                           'status': 'available' if enough else 'insufficient_data',
                           'interval': _interval(values, group['key'], source, params) if enough else None})
        output_groups.append({'key': group['key'], 'coverage': group['coverage'], 'ratings': group['ratings'], 'scores': scores})
    return {
        'schema': 'arrietty-evaluation-coverage/1',
        'source': {'run_id': run_id, 'execution_id': execution_id},
        'parameters': params,
        'coverage': {'overall': overall, **{name: [entries[key] for key in sorted(entries)] for name, entries in axes.items()}},
        'ratings': {'scheme': 'review_store_stars_1_to_5', 'counts': rating_counts,
                    'selected_summary_sha256': _sha(_dump(sorted(selected_ratings)))},
        'groups': output_groups, 'unavailable': unavailable,
        'method': {'name': 'percentile bootstrap of the descriptive mean',
                   'unit': 'one generated grid case with exactly one verified file and one latest rating',
                   'prng': 'SplitMix64 seeded by SHA-256 of the explicit seed, group and rating source; indices use modulo n',
                   'percentiles': 'floor((B-1)*(100-confidence)/200) and ceil((B-1)*(100+confidence)/200)',
                   'confidence_percent': params['confidence_percent'], 'resamples': params['resamples'],
                   'seed': params['seed'], 'min_samples': params['min_samples']},
        'notes': [
            'Generated and reused are recorded manifest statuses. Available counts logical cases whose current files match recorded sizes and hashes; reused cases can share a file.',
            'Only generated, available, single-file cases can contribute ratings. Reused baselines and multi-file cases are excluded to avoid duplicate or ambiguous units.',
            'The latest project-local 1–5 review event is used for each artifact. Absent, cleared and invalid ratings are not scores. User and legacy sources are not pooled; best and blind decisions are not ratings.',
            'Intervals assume rated cases are independent and exchangeable. Rater identities are unknown; shared raters, prompts, seeds and selection bias can invalidate that assumption.',
            'The mean is a descriptive summary of ordinal stars, not calibrated quality. Scores never replace listening. Missing samples and ratings are not synthesized.',
            'Prompt and checkpoint identities are hashed. Prompt text, paths, credentials, binding and error messages are not included.',
        ],
    }


def analyze_coverage(manifest: dict[str, Any], ratings: dict[str, Any], params: dict[str, Any], *,
                     run_id: str, generation_relative: str, media_states: dict[str, str]) -> dict[str, Any]:
    '''Analyze an E16 manifest and latest review rows without mutating either.

    media_states maps run-relative media paths to available, missing or changed.
    Callers must obtain those observations themselves; omitted observations are
    unverified. The managed API verifies size and SHA-256 before calling this.
    '''
    _id(run_id)
    clean = validate_params(params)
    cases, _ = _prepare(manifest, generation_relative)
    return _analyse(cases, ratings, media_states, clean, run_id, _execution(manifest.get('execution_id')))


def _review_bytes(project: Path) -> tuple[dict[str, Any], bytes | None]:
    directory = project / '.arrietty'
    try:
        if ml.checked_run_dir(directory) != directory:
            _fail('Review storage is unsafe.', 403, 'unsafe_store')
    except FileNotFoundError:
        return {'state': 'missing'}, None
    except (ml.UnsafeMetricsStore, OSError, ValueError, RuntimeError):
        _fail('Review storage is unsafe.', 403, 'unsafe_store')
    path = directory / 'reviews.sqlite3'
    def no_sidecars() -> None:
        for suffix in ('-journal', '-wal', '-shm'):
            try:
                os.lstat(str(path) + suffix)
            except FileNotFoundError:
                continue
            _fail('Review storage is busy or has unsupported sidecars; retry.', 409, 'store_busy')
    no_sidecars()
    mark, data = _read(path, MAX_REVIEW_BYTES)
    no_sidecars()
    return mark, data


def _same_review(project: Path, mark: dict[str, Any], data: bytes | None) -> None:
    current_mark, current_data = _review_bytes(project)
    if current_mark != mark or current_data != data:
        _fail('Ratings changed; refresh and retry.', 409, 'evidence_changed')


def _review_rows(project: Path, run_id: str, artifact_ids: list[str], mark: dict[str, Any], data: bytes | None) -> dict[str, Any]:
    if data is None:
        return {}
    db: sqlite3.Connection | None = None
    fallback = False
    try:
        db = sqlite3.connect(':memory:')
        deserialize = getattr(db, 'deserialize', None)
        if callable(deserialize):
            deserialize(data)
        else:
            db.close()
            db = None
            if sqlite3.sqlite_version_info < (3, 31, 0):
                _fail('SQLite lacks required read-only protections.', 503, 'unsupported_sqlite')
            _same_review(project, mark, data)
            db = sqlite3.connect((project / '.arrietty' / 'reviews.sqlite3').as_uri() + '?mode=ro&immutable=1', uri=True)
            fallback = True
            _same_review(project, mark, data)
        db.execute('PRAGMA temp_store = MEMORY')
        db.execute('PRAGMA query_only = ON')
        db.execute('PRAGMA trusted_schema = OFF')
        if (db.execute('PRAGMA temp_store').fetchone() != (2,)
                or db.execute('PRAGMA query_only').fetchone() != (1,)
                or db.execute('PRAGMA trusted_schema').fetchone() != (0,)):
            _fail('SQLite lacks required read-only protections.', 503, 'unsupported_sqlite')
        if db.execute('PRAGMA user_version').fetchone() != (SCHEMA_VERSION,):
            _fail('Unsupported review database schema.', 503, 'unsupported_review_schema')
        table = db.execute('SELECT type, sql FROM sqlite_master WHERE name = ?', ('rating_events',)).fetchone()
        if table != ('table', _TABLES['rating_events']):
            _fail('Review rating schema is invalid.', 503, 'corrupt_ratings')
        result: dict[str, Any] = {}
        for artifact_id in artifact_ids:
            row = db.execute('SELECT version, value, source FROM rating_events WHERE run_id = ? AND artifact_id = ? ORDER BY version DESC LIMIT 1', (run_id, artifact_id)).fetchone()
            if row is not None:
                result[artifact_id] = {'version': row[0], 'value': row[1], 'source': row[2]}
        if fallback:
            _same_review(project, mark, data)
        return result
    except sqlite3.Error:
        _fail('Review storage is unavailable or corrupt.', 503, 'corrupt_ratings')
    finally:
        if db is not None:
            db.close()


def _report_dir(project: Path, create: bool) -> Path:
    output = project / 'output'
    if create:
        try:
            os.mkdir(output, 0o700)
        except FileExistsError:
            pass
    try:
        if ml.checked_run_dir(output) != output:
            _fail('Report output directory is unsafe.', 403, 'unsafe_report_directory')
    except FileNotFoundError:
        _fail('Coverage report not found.', 404, 'report_not_found')
    except (ml.UnsafeMetricsStore, OSError, ValueError, RuntimeError):
        _fail('Report output directory is unsafe.', 403, 'unsafe_report_directory')
    directory = output / 'evaluation-coverage'
    if create:
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass
    try:
        info = os.lstat(directory)
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or stat.S_IMODE(info.st_mode) & 0o077
                or (hasattr(os, 'geteuid') and info.st_uid != os.geteuid())
                or ml.checked_run_dir(directory) != directory):
            _fail('Report directory is unsafe.', 403, 'unsafe_report_directory')
    except FileNotFoundError:
        _fail('Coverage report not found.', 404, 'report_not_found')
    except (ml.UnsafeMetricsStore, OSError, ValueError, RuntimeError):
        _fail('Report directory is unsafe.', 403, 'unsafe_report_directory')
    return directory


def _report_read(directory_fd: int, digest: str) -> bytes:
    _, data = _read(digest + '.json', MAX_REPORT_BYTES, dir_fd=directory_fd)
    if data is None:
        _fail('Coverage report not found.', 404, 'report_not_found')
    info = os.stat(digest + '.json', dir_fd=directory_fd, follow_symlinks=False)
    if stat.S_IMODE(info.st_mode) & 0o222 or _sha(data) != digest:
        _fail('Coverage report failed its integrity check.', 409, 'report_changed')
    return data


def _publish(project: Path, report: dict[str, Any]) -> tuple[str, bytes]:
    data = _dump(report)
    if len(data) > MAX_REPORT_BYTES:
        _fail('Coverage report exceeds the output limit.', 413, 'report_too_large')
    digest = _sha(data)
    directory = _report_dir(project, True)
    directory_fd = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    temporary = '.pending-' + uuid.uuid4().hex
    created = False
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600, dir_fd=directory_fd)
        created = True
        try:
            remaining = memoryview(data)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError('Short report write.')
                remaining = remaining[written:]
            os.fsync(descriptor)
            os.fchmod(descriptor, 0o400)
        finally:
            os.close(descriptor)
        try:
            os.link(temporary, digest + '.json', src_dir_fd=directory_fd, dst_dir_fd=directory_fd, follow_symlinks=False)
        except FileExistsError:
            if _report_read(directory_fd, digest) != data:
                _fail('An existing report failed its integrity check.', 409, 'report_changed')
        os.unlink(temporary, dir_fd=directory_fd)
        created = False
        if _report_read(directory_fd, digest) != data:
            _fail('Published report failed its integrity check.', 409, 'report_changed')
        return digest, data
    finally:
        if created:
            try:
                os.unlink(temporary, dir_fd=directory_fd)
            except OSError:
                pass
        os.close(directory_fd)


def download_report(project_root: Path, report_id: str) -> bytes:
    if not isinstance(report_id, str) or re.fullmatch('[0-9a-f]{64}', report_id) is None:
        _fail('Coverage report not found.', 404, 'report_not_found')
    directory = _report_dir(Path(project_root).resolve(), False)
    fd = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    try:
        return _report_read(fd, report_id)
    finally:
        os.close(fd)


def create_report(project_root: Path, manager: Any, checked_output: Callable[[object], Path],
                  run_id: Any, execution_id: Any, manifest_sha256: Any, params: Any) -> dict[str, Any]:
    run_id, execution_id, expected = _id(run_id), _execution(execution_id), _digest(manifest_sha256)
    clean = validate_params(params)
    project = Path(project_root).resolve()
    root, run_mark, event_mark, events = _run_sources(project, manager, checked_output, run_id)
    entries = _discover(root, events)
    relative = entries.get(execution_id)
    if relative is None:
        _fail('Managed evaluation evidence not found.', 404, 'evaluation_not_found')
    manifest_mark, raw, manifest = _manifest(root, execution_id, relative)
    if raw is None or manifest is None:
        _fail('Evaluation manifest not found.', 404, 'evaluation_not_found')
    if _sha(raw) != expected:
        _fail('Evaluation manifest changed; refresh and retry.', 409, 'evidence_changed')
    generation_relative = _rel(relative).parent.as_posix()
    cases, files = _prepare(manifest, generation_relative)
    observations = _observe(root, files)
    states = {name: item['state'] for name, item in observations.items()}
    for case in cases:
        case['availability'] = _availability(case, states)
    artifact_ids = [_identity(case['files'][0]['run_relative']) for case in cases if _eligible(case)]
    if len(set(artifact_ids)) != len(artifact_ids):
        _bad_manifest()
    review_mark, review_data = _review_bytes(project)
    ratings = _review_rows(project, run_id, sorted(artifact_ids), review_mark, review_data)
    report = _analyse(cases, ratings, states, clean, run_id, execution_id)
    report['source']['manifest_sha256'] = expected
    report['ratings']['store_state'] = 'present' if review_data is not None else 'absent'
    if _resolve(project, manager, checked_output, run_id) != root:
        _fail('Managed run changed; retry.', 409, 'evidence_changed')
    _same_sources(root, run_mark, event_mark)
    current_manifest, _, _ = _manifest(root, execution_id, relative)
    if current_manifest != manifest_mark or _observe(root, files) != observations:
        _fail('Evaluation evidence changed; refresh and retry.', 409, 'evidence_changed')
    _same_review(project, review_mark, review_data)
    digest, _ = _publish(project, report)
    return {'schema': 'arrietty-evaluation-coverage-publication/1', 'report_id': digest, 'sha256': digest,
            'report_url': '/api/evaluation-coverage/' + digest + '/download', 'report': report}
