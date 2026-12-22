from __future__ import annotations

import hashlib
import json
import wave
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from arrietty.artifact_contracts import AudioRef
from arrietty.config_base import ConfigError
from arrietty.training.evaluation_grid import (
    GridBudgetLimits, GridCheckpoint, GridOutputError, execute_grid,
)
from arrietty.prompt_suites import PromptSuite


def suite_payload() -> dict:
    return {
        'version': 1, 'suite_id': 'review', 'adapter_strengths': [1.0],
        'cases': [
            {'id': 'a', 'style_prompt': 'warm strings', 'lyrics': 'first',
             'reference_audio': 'reference-a.wav', 'seeds': [12, 11],
             'duration_seconds': 1.5, 'steps': 8, 'cfg_strength': 1.25},
            {'id': 'b', 'style_prompt': 'bright piano', 'lyrics': 'second',
             'seeds': [12, 11], 'duration_seconds': 2.5, 'steps': 5, 'cfg_strength': 0.75},
        ],
    }


def checkpoints(tmp_path: Path) -> list[GridCheckpoint]:
    return [
        GridCheckpoint('checkpoint-a', tmp_path / 'weights-a', 7, 'same-label'),
        GridCheckpoint('checkpoint-b', tmp_path / 'weights-b', 9, 'same-label'),
    ]


def write_wav(path: Path, value: int = 1) -> None:
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(bytes((value % 256, 0)) * 8)


def manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def test_actual_grid_baselines_requests_evidence_and_events(tmp_path: Path) -> None:
    source = suite_payload()
    original_source = deepcopy(source)
    suite = PromptSuite.from_dict(source)
    original_suite = suite.to_dict()
    points = checkpoints(tmp_path)
    original_points = list(points)
    requests = []
    events = []

    def render(request):
        requests.append(request)
        path = request.output_dir / 'sample.wav'
        write_wav(path, request.seed)
        return None if request.variant == 'base' else [path]

    result = execute_grid(
        suite, points, tmp_path / 'grid', render,
        compare_base=True, compare_base_once=True, base_identity='base-model-revision',
        binding={'backend': 'synthetic', 'route': 'callback-test'},
        budget_limits=GridBudgetLimits(max_renders=12, max_audio_seconds=24),
        on_event=events.append,
    )
    data = manifest(result.manifest_path)
    assert result.status == data['status'] == 'generated'
    assert data['version'] == 1 and data['kind'] == 'eval_manifest'
    assert data['checkpoint_attestation'] == 'not_performed_declarations_only'
    assert data['model_provenance'] == data['quality'] == 'unknown'
    assert data['budget']['planned']['adapter_renders'] == 8
    assert data['budget']['planned']['base_renders'] == 4
    assert data['budget']['planned']['planned_renders'] == 12
    assert data['budget']['planned']['planned_requested_audio_seconds'] == 24
    assert data['requested']['logical_cases'] == 16
    assert data['counts']['attempted'] == data['counts']['generated'] == 12
    assert data['counts']['reused'] == 4 and data['counts']['not_attempted'] == 0
    assert result.counts.recorded_files == 12
    assert len(requests) == 12 and len(list(result.generation_dir.rglob('*.wav'))) == 12
    assert sum(item.variant == 'adapter' for item in requests) == 8
    assert sum(item.variant == 'base' for item in requests) == 4
    assert len({item.render_id for item in requests}) == 12
    assert len({item['render_id'] for item in data['cases']}) == 16
    assert len({item['case_id'] for item in data['cases']}) == 16

    expected = {item.id: item for item in suite.cases}
    for request in requests:
        prompt = expected[request.source_case_id]
        assert request.suite_id == suite.suite_id and request.suite_revision == suite.revision
        assert request.source_case_revision == prompt.revision
        assert request.seed in prompt.seeds and request.adapter_strength == 1.0
        assert (request.style_prompt, request.lyrics, request.reference_audio) == (
            prompt.style_prompt, prompt.lyrics, prompt.reference_audio,
        )
        assert (request.duration_seconds, request.steps, request.cfg_strength) == (
            prompt.duration_seconds, prompt.steps, prompt.cfg_strength,
        )
        point = next(item for item in points if item.identity == request.checkpoint_identity)
        assert (request.checkpoint_path, request.checkpoint_step, request.checkpoint_label) == (
            point.path, point.step, point.label,
        )
        assert request.output_dir == result.generation_dir / 'cases' / request.render_id
        assert len(request.output_dir.name) == 64
    with pytest.raises(FrozenInstanceError):
        requests[0].seed = 999

    cases = data['cases']
    reused = [item for item in cases if item['status'] == 'reused']
    assert len(reused) == 4
    assert {(item['source_case_id'], item['seed']) for item in reused} == {
        ('a', 11), ('a', 12), ('b', 11), ('b', 12),
    }
    for item in reused:
        reference = item['baseline']
        origin = next(case for case in cases if case['render_id'] == reference['source_render_id'])
        assert item['checkpoint_identity'] == 'checkpoint-b'
        assert origin['checkpoint_identity'] == 'checkpoint-a' and origin['status'] == 'generated'
        assert (origin['source_case_id'], origin['seed'], origin['adapter_strength']) == (
            item['source_case_id'], item['seed'], item['adapter_strength'],
        )
        assert reference['comparison_render_id'] == item['render_id']
        assert reference['files'][0]['relative_path'] == origin['files'][0]['relative_path']
        assert (result.generation_dir / reference['files'][0]['relative_path']).is_file()
        assert not (result.generation_dir / item['relative_output_dir']).exists()
    for item in cases:
        if item['variant'] == 'adapter':
            base = next(case for case in cases if case['variant'] == 'base'
                        and case['checkpoint_identity'] == item['checkpoint_identity']
                        and case['source_case_id'] == item['source_case_id']
                        and case['seed'] == item['seed']
                        and case['adapter_strength'] == item['adapter_strength'])
            assert item['baseline']['comparison_render_id'] == base['render_id']
            assert item['baseline']['source_render_id'] == base['baseline']['source_render_id']
        for file in item['files']:
            path = result.generation_dir / file['relative_path']
            assert file['status'] == 'recorded' and file['size_bytes'] == path.stat().st_size
            assert file['sha256'] == 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()
            assert file['validation']['decoder_status'] == 'readable'
            assert file['validation']['quality'] == 'unknown'
            ref = AudioRef.from_dict(file['artifact_ref'])
            assert ref.validate().status == 'valid'
            assert ref.sample_rate_hz == 8000 and ref.channels == 1
            assert ref.provenance.model is None
    assert result.suite_snapshot_path.read_bytes() == suite.to_json().encode('ascii')
    assert data['suite_snapshot']['sha256'] == suite.revision
    assert any(event.kind == 'case' and event.status == 'reused' for event in events)
    assert any(event.kind == 'file' and event.file_id and event.relative_path for event in events)
    assert [event.to_dict() for event in events] == data['events']
    assert source == original_source and suite.to_dict() == original_suite and points == original_points


def test_new_generations_preserve_old_bytes_and_suite_revision_changes_ids(tmp_path: Path) -> None:
    source = suite_payload()
    suite = PromptSuite.from_dict(source)
    points = checkpoints(tmp_path)

    def render(request):
        path = request.output_dir / 'sample.wav'
        write_wav(path, request.seed)
        return [path]

    root = tmp_path / 'grid'
    first = execute_grid(suite, points, root, render)
    old_bytes = {
        path.relative_to(first.generation_dir).as_posix(): path.read_bytes()
        for path in first.generation_dir.rglob('*') if path.is_file()
    }
    second = execute_grid(suite, points, root, render)
    assert first.generation_dir != second.generation_dir
    assert old_bytes == {
        path.relative_to(first.generation_dir).as_posix(): path.read_bytes()
        for path in first.generation_dir.rglob('*') if path.is_file()
    }
    first_ids = {item['render_id'] for item in manifest(first.manifest_path)['cases']}
    second_ids = {item['render_id'] for item in manifest(second.manifest_path)['cases']}
    assert first_ids == second_ids
    edited = deepcopy(source)
    edited['cases'][1]['lyrics'] = 'changed sibling'
    third = execute_grid(PromptSuite.from_dict(edited), points, root, render)
    third_ids = {item['render_id'] for item in manifest(third.manifest_path)['cases']}
    assert first_ids.isdisjoint(third_ids)
    assert old_bytes == {
        path.relative_to(first.generation_dir).as_posix(): path.read_bytes()
        for path in first.generation_dir.rglob('*') if path.is_file()
    }


@pytest.mark.parametrize('problem', [
    'future', 'bool_seed', 'duplicate_case', 'mutated_suite', 'duplicate_checkpoint',
    'settings', 'binding', 'budget',
])
def test_invalid_requests_fail_before_directory_or_callback(tmp_path: Path, problem: str) -> None:
    source = suite_payload()
    points = checkpoints(tmp_path)
    options = {}
    suite = source
    if problem == 'future':
        source['version'] = 2
    elif problem == 'bool_seed':
        source['cases'][0]['seeds'] = [True]
    elif problem == 'duplicate_case':
        source['cases'][1]['id'] = source['cases'][0]['id']
    elif problem == 'mutated_suite':
        suite = PromptSuite.from_dict(source)
        object.__setattr__(suite.cases[0], 'seeds', (True,))
    elif problem == 'duplicate_checkpoint':
        points[1] = GridCheckpoint(points[0].identity, tmp_path / 'another-path', 10, 'same-label')
    elif problem == 'settings':
        options['compare_base'] = 1
    elif problem == 'binding':
        options['binding'] = {'bad': float('nan')}
    else:
        options.update(compare_base=True, base_identity='base',
                       budget_limits=GridBudgetLimits(max_renders=11))
    calls = []
    root = tmp_path / 'not-created'
    with pytest.raises(ConfigError):
        execute_grid(suite, points, root, lambda request: calls.append(request), **options)
    assert not root.exists() and calls == []


def test_unknown_duration_and_explicit_seconds_limit(tmp_path: Path) -> None:
    source = suite_payload()
    source['cases'][0].pop('duration_seconds')
    root = tmp_path / 'grid'
    calls = []
    with pytest.raises(ConfigError, match='unknown'):
        execute_grid(source, checkpoints(tmp_path), root, lambda request: calls.append(request),
                     budget_limits=GridBudgetLimits(max_audio_seconds=1000))
    assert not root.exists() and not calls

    def render(request):
        path = request.output_dir / 'sample.wav'
        write_wav(path)
        return [path]

    result = execute_grid(source, checkpoints(tmp_path), root, render)
    budget = manifest(result.manifest_path)['budget']['planned']
    assert budget['duration_known'] is False
    assert budget['planned_requested_audio_seconds'] is None


def test_symlink_output_root_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / 'target'
    target.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(target, target_is_directory=True)
    calls = []
    with pytest.raises(ConfigError, match='symlink'):
        execute_grid(suite_payload(), checkpoints(tmp_path), link / 'grid',
                     lambda request: calls.append(request))
    assert not list(target.iterdir()) and calls == []


def test_cancellation_preserves_partial_evidence_and_stops_rendering(tmp_path: Path) -> None:
    calls = []
    cancelled = False

    def render(request):
        nonlocal cancelled
        calls.append(request)
        path = request.output_dir / 'sample.wav'
        write_wav(path, len(calls))
        if len(calls) == 3:
            cancelled = True
        return [path]

    result = execute_grid(
        suite_payload(), checkpoints(tmp_path), tmp_path / 'grid', render,
        should_cancel=lambda: cancelled, compare_base=True, base_identity='base',
    )
    data = manifest(result.manifest_path)
    assert result.status == data['status'] == 'cancelled'
    assert len(calls) == data['counts']['attempted'] == 3
    assert data['counts']['generated'] == 2 and data['counts']['cancelled'] == 1
    assert data['counts']['not_attempted'] == 13 and data['counts']['reused'] == 0
    stopped = next(item for item in data['cases'] if item['status'] == 'cancelled')
    assert stopped['variant'] == 'base' and stopped['evidence_status'] == 'partial_not_reusable'
    assert stopped['files'][0]['status'] == 'recorded'
    assert all(item['not_attempted_reason'] == 'cancelled' for item in data['cases']
               if item['status'] == 'not_attempted')
    assert len(list(result.generation_dir.rglob('*.wav'))) == 3


def test_renderer_exception_propagates_and_partial_files_are_recorded(tmp_path: Path) -> None:
    calls = []
    events = []
    original = RuntimeError('renderer failed after writing')

    def render(request):
        calls.append(request)
        path = request.output_dir / 'sample.wav'
        write_wav(path, len(calls))
        if len(calls) == 2:
            raise original
        return [path]

    with pytest.raises(RuntimeError) as caught:
        execute_grid(suite_payload(), checkpoints(tmp_path)[:1], tmp_path / 'grid', render,
                     on_event=events.append)
    assert caught.value is original
    data = manifest(caught.value.evaluation_manifest_path)
    assert data['status'] == 'failed' and data['counts']['attempted'] == 2
    assert data['counts']['generated'] == 1 and data['counts']['failed'] == 1
    assert data['counts']['not_attempted'] == 2 and len(calls) == 2
    first, failed = data['cases'][:2]
    assert first['status'] == 'generated' and failed['status'] == 'failed'
    assert failed['error']['stage'] == 'render'
    assert failed['files'][0]['status'] == 'recorded'
    assert failed['files'][0]['selection'] == 'unreported'
    assert (calls[0].output_dir / 'sample.wav').is_file()
    assert (calls[1].output_dir / 'sample.wav').is_file()
    assert any(event.kind == 'case' and event.status == 'failed' for event in events)


@pytest.mark.parametrize('mode,expected', [
    ('none', 'missing'), ('empty_list', 'missing'), ('nonexistent', 'missing'),
    ('empty', 'failed'), ('malformed', 'failed'), ('truncated', 'failed'),
    ('escape', 'failed'), ('symlink', 'failed'), ('symlink_dir', 'failed'),
])
def test_invalid_outputs_do_not_become_generated(tmp_path: Path, mode: str, expected: str) -> None:
    source = {
        'version': 1, 'suite_id': 'one',
        'cases': [{'id': 'p', 'style_prompt': 'test', 'seeds': [1, 2, 3]}],
    }
    outside = tmp_path / 'outside.wav'
    write_wav(outside, 77)
    outside_bytes = outside.read_bytes()
    calls = []
    first_bytes = []

    def render(request):
        calls.append(request)
        path = request.output_dir / 'sample.wav'
        if len(calls) == 1:
            write_wav(path, 1)
            first_bytes.append(path.read_bytes())
            return [path]
        if mode == 'none':
            return None
        if mode == 'empty_list':
            write_wav(path, 2)
            return []
        if mode == 'nonexistent':
            return [path]
        if mode == 'empty':
            path.write_bytes(b'')
            return [path]
        if mode == 'malformed':
            path.write_bytes(b'not a wave')
            return [path]
        if mode == 'truncated':
            write_wav(path, 2)
            path.write_bytes(path.read_bytes()[:-1])
            return [path]
        if mode == 'escape':
            return [outside]
        if mode == 'symlink':
            path.symlink_to(outside)
            return [path]
        link = request.output_dir / 'linked-dir'
        link.symlink_to(outside.parent, target_is_directory=True)
        return [link / outside.name]

    with pytest.raises(GridOutputError) as caught:
        execute_grid(source, checkpoints(tmp_path)[:1], tmp_path / 'grid', render)
    data = manifest(caught.value.evaluation_manifest_path)
    assert data['status'] == expected and len(calls) == 2
    assert data['cases'][0]['status'] == 'generated'
    assert data['cases'][1]['status'] == expected
    assert data['cases'][2]['status'] == 'not_attempted'
    assert data['counts']['generated'] == 1 and data['counts']['attempted'] == 2
    assert (calls[0].output_dir / 'sample.wav').read_bytes() == first_bytes[0]
    assert outside.read_bytes() == outside_bytes
    if mode == 'empty_list':
        assert data['cases'][1]['files'][0]['selection'] == 'unreported'
    if mode in ('malformed', 'truncated'):
        assert data['cases'][1]['files'][0]['validation']['decoder_status'] == 'invalid'


def test_event_exception_is_not_hidden_and_evidence_remains(tmp_path: Path) -> None:
    source = {
        'version': 1, 'suite_id': 'event',
        'cases': [{'id': 'p', 'style_prompt': 'test', 'seeds': [1, 2]}],
    }
    calls = []
    original = RuntimeError('event consumer failed')

    def render(request):
        calls.append(request)
        path = request.output_dir / 'sample.wav'
        write_wav(path)
        return [path]

    def on_event(event):
        if event.kind == 'file' and event.status == 'recorded':
            raise original

    with pytest.raises(RuntimeError) as caught:
        execute_grid(source, checkpoints(tmp_path)[:1], tmp_path / 'grid', render, on_event=on_event)
    assert caught.value is original and len(calls) == 1
    data = manifest(caught.value.evaluation_manifest_path)
    assert data['status'] == 'failed' and data['cases'][0]['status'] == 'generated'
    assert data['cases'][1]['status'] == 'not_attempted'
    assert (calls[0].output_dir / 'sample.wav').is_file()
    assert any(event['kind'] == 'file' and event['status'] == 'recorded' for event in data['events'])


def test_baseline_is_revalidated_before_reuse(tmp_path: Path) -> None:
    source = {
        'version': 1, 'suite_id': 'reuse',
        'cases': [{'id': 'p', 'style_prompt': 'test', 'seeds': [3]}],
    }
    calls = []
    baseline = []

    def render(request):
        calls.append(request)
        path = request.output_dir / 'sample.wav'
        write_wav(path, len(calls))
        if request.variant == 'base':
            baseline.append(path)
        else:
            write_wav(baseline[0], 99)
        return [path]

    with pytest.raises(GridOutputError, match='baseline cannot be reused') as caught:
        execute_grid(source, checkpoints(tmp_path), tmp_path / 'grid', render,
                     compare_base=True, base_identity='base')
    data = manifest(caught.value.evaluation_manifest_path)
    assert len(calls) == 2 and data['status'] == 'failed'
    origin = data['cases'][0]
    later_base = data['cases'][2]
    assert origin['evidence_status'] == 'invalidated'
    assert origin['baseline']['evidence_status'] == 'invalidated'
    assert later_base['status'] == 'failed' and later_base['attempted'] is False
    assert data['counts']['reused'] == 0


def test_strength_axis_and_non_wav_decoder_scope(tmp_path: Path) -> None:
    source = {
        'version': 1, 'suite_id': 'strength', 'adapter_strengths': [0.5, 1.0],
        'cases': [{'id': 'p', 'style_prompt': 'test', 'seeds': [4]}],
    }
    calls = []

    def render(request):
        calls.append(request)
        path = request.output_dir / 'sample.flac'
        path.write_bytes(b'nonempty but not decoded')
        return [path]

    result = execute_grid(source, checkpoints(tmp_path), tmp_path / 'grid', render,
                          compare_base=True, base_identity='base')
    data = manifest(result.manifest_path)
    assert len(calls) == 6 and data['counts']['reused'] == 2
    assert {(item.variant, item.adapter_strength) for item in calls} == {
        ('base', 0.5), ('base', 1.0), ('adapter', 0.5), ('adapter', 1.0),
    }
    for item in data['cases']:
        for file in item['files']:
            assert file['validation']['scope'] == 'nonempty_bytes_and_sha256'
            assert file['validation']['decoder_status'] == file['validation']['quality'] == 'unknown'
            assert AudioRef.from_dict(file['artifact_ref']).validate().status == 'unknown'
    calls.clear()
    repeated = execute_grid(source, checkpoints(tmp_path), tmp_path / 'grid', render,
                            compare_base=True, compare_base_once=False, base_identity='base')
    assert len(calls) == repeated.counts.generated == 8
    assert sum(item.variant == 'base' for item in calls) == 4
    assert repeated.counts.reused == 0
