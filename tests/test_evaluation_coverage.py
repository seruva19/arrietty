from __future__ import annotations

import json
import math
import wave
from copy import deepcopy
from pathlib import Path

import pytest

from arrietty.training.artifact_index import _identity
from arrietty.training.evaluation_coverage import CoverageError, analyze_coverage
from arrietty.training.evaluation_grid import GridCheckpoint, GridOutputError, execute_grid

PARAMS = {'group_by': ['checkpoint'], 'confidence_percent': 95, 'resamples': 200, 'seed': 17, 'min_samples': 5}


def wav(path: Path, value: int = 1) -> None:
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes((value % 256, 0)) * 8)


def grid(tmp_path: Path, *, seeds: list[int] | None = None, compare_base: bool = False, multi: bool = False):
    root = tmp_path / 'run'
    root.mkdir(parents=True)
    suite = {'version': 1, 'suite_id': 'suite', 'cases': [{'id': 'private-prompt', 'style_prompt': 'private lyrics', 'seeds': seeds or [1, 2, 3, 4, 5, 6]}]}
    points = [GridCheckpoint('private-checkpoint-a', tmp_path / 'weights-a', 7, 'a')]
    if compare_base:
        points.append(GridCheckpoint('private-checkpoint-b', tmp_path / 'weights-b', 9, 'b'))
    def render(request):
        first = request.output_dir / 'sample.wav'
        wav(first, request.seed)
        if not multi:
            return [first]
        second = request.output_dir / 'other.wav'
        wav(second, request.seed + 1)
        return [first, second]
    result = execute_grid(suite, points, root / 'samples' / 'grid', render,
                          compare_base=compare_base, base_identity='private-base' if compare_base else None)
    manifest = json.loads(result.manifest_path.read_bytes())
    generation = result.generation_dir.relative_to(root).as_posix()
    states = {}
    ratings = {}
    for case in manifest['cases']:
        if case['status'] != 'generated':
            continue
        for item in case['files']:
            relative = (Path(generation) / item['relative_path']).as_posix()
            states[relative] = 'available'
            ratings[_identity(relative)] = {'version': 1, 'source': 'user', 'value': (case['seed'] - 1) % 5 + 1}
    return root, result, manifest, generation, states, ratings


def analyze(manifest, generation, states, ratings, params=PARAMS):
    return analyze_coverage(manifest, ratings, params, run_id='run-a', generation_relative=generation, media_states=states)


def user_score(group):
    return next(score for score in group['scores'] if score['source'] == 'user')


def test_deterministic_grouping_bootstrap_and_source_preservation(tmp_path: Path) -> None:
    root, result, manifest, generation, states, ratings = grid(tmp_path)
    original_manifest = result.manifest_path.read_bytes()
    original_suite = result.suite_snapshot_path.read_bytes()
    original_ratings = deepcopy(ratings)
    first = analyze(manifest, generation, states, ratings)
    reversed_manifest = deepcopy(manifest)
    reversed_manifest['cases'].reverse()
    second = analyze(reversed_manifest, generation, states, dict(reversed(list(ratings.items()))))
    assert first == second
    assert first['coverage']['overall']['planned'] == first['coverage']['overall']['available'] == 6
    score = user_score(first['groups'][0])
    assert score['n'] == 6 and score['status'] == 'available' and score['interval'] is not None
    assert first['method']['seed'] == 17 and 'SplitMix64' in first['method']['prng']
    assert first['method']['confidence_percent'] == 95
    assert result.manifest_path.read_bytes() == original_manifest
    assert result.suite_snapshot_path.read_bytes() == original_suite and ratings == original_ratings
    wire = json.dumps(first)
    assert 'private-prompt' not in wire and 'private-checkpoint-a' not in wire and str(root) not in wire


def test_absent_cleared_invalid_and_nonfinite_are_not_invented(tmp_path: Path) -> None:
    _, _, manifest, generation, states, ratings = grid(tmp_path)
    keys = sorted(ratings)
    ratings.pop(keys[0])
    ratings[keys[1]] = {'version': 2, 'source': 'user', 'value': None}
    ratings[keys[2]] = {'version': 1, 'source': 'user', 'value': True}
    ratings[keys[3]] = {'version': 1, 'source': 'user', 'value': float('nan')}
    ratings[keys[4]] = {'version': 1, 'source': 'user', 'value': float('inf')}
    result = analyze(manifest, generation, states, ratings)
    counts = result['ratings']['counts']
    assert (counts['absent'], counts['cleared'], counts['invalid'], counts['rated_user']) == (1, 1, 3, 1)
    score = user_score(result['groups'][0])
    assert score['n'] == 1 and score['status'] == 'insufficient_data' and score['interval'] is None
    assert math.isnan(ratings[keys[3]]['value'])
    empty = analyze(manifest, generation, states, {})
    assert empty['ratings']['counts']['absent'] == 6
    assert user_score(empty['groups'][0])['mean'] is None


def test_missing_failed_and_not_attempted_are_not_success(tmp_path: Path) -> None:
    root = tmp_path / 'run'
    root.mkdir()
    suite = {'version': 1, 'suite_id': 'suite', 'cases': [{'id': 'p', 'style_prompt': 'test', 'seeds': [1, 2, 3]}]}
    point = GridCheckpoint('checkpoint', tmp_path / 'weights')
    calls = []
    def render(request):
        calls.append(request)
        if len(calls) == 2:
            return []
        path = request.output_dir / 'sample.wav'
        wav(path)
        return [path]
    with pytest.raises(GridOutputError) as caught:
        execute_grid(suite, [point], root / 'grid', render)
    path = caught.value.evaluation_manifest_path
    manifest = json.loads(path.read_bytes())
    generation = path.parent.relative_to(root).as_posix()
    first = manifest['cases'][0]['files'][0]
    relative = (Path(generation) / first['relative_path']).as_posix()
    ratings = {_identity(relative): {'version': 1, 'source': 'user', 'value': 4}}
    result = analyze(manifest, generation, {relative: 'available'}, ratings)
    counts = result['coverage']['overall']
    assert (counts['generated'], counts['missing'], counts['not_attempted'], counts['available']) == (1, 1, 1, 1)
    assert {item['status'] for item in result['unavailable']} == {'missing', 'not_attempted'}
    assert user_score(result['groups'][0])['status'] == 'insufficient_data'
    missing_now = analyze(manifest, generation, {relative: 'missing'}, ratings)
    assert missing_now['coverage']['overall']['missing_now'] == 1
    assert missing_now['ratings']['counts']['excluded_unavailable'] == 1


def test_reused_and_multiple_files_are_not_independent_rating_units(tmp_path: Path) -> None:
    _, _, manifest, generation, states, ratings = grid(tmp_path / 'reuse', seeds=[1, 2, 3, 4, 5], compare_base=True)
    result = analyze(manifest, generation, states, ratings)
    assert result['coverage']['overall']['reused'] == 5
    assert result['ratings']['counts']['excluded_reused'] == 5
    base_groups = [group for group in result['groups'] if group['key']['variant'] == 'base']
    assert sorted(user_score(group)['n'] for group in base_groups) == [0, 5]
    _, _, multi_manifest, multi_generation, multi_states, multi_ratings = grid(tmp_path / 'multi', multi=True)
    multi_result = analyze(multi_manifest, multi_generation, multi_states, multi_ratings)
    assert multi_result['ratings']['counts']['excluded_multiple_files'] == 6
    assert user_score(multi_result['groups'][0])['n'] == 0


def test_inconsistent_manifest_and_invalid_params_fail_closed(tmp_path: Path) -> None:
    _, _, manifest, generation, states, ratings = grid(tmp_path)
    damaged = deepcopy(manifest)
    damaged['cases'].pop()
    with pytest.raises(CoverageError) as caught:
        analyze(damaged, generation, states, ratings)
    assert caught.value.status == 422
    for params in ({**PARAMS, 'seed': True}, {**PARAMS, 'min_samples': 2}, {**PARAMS, 'group_by': []}, {**PARAMS, 'resamples': 100000}):
        with pytest.raises(CoverageError):
            analyze(manifest, generation, states, ratings, params)
