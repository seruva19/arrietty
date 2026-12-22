from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from arrietty.artifact_contracts import EvalRef, eval_ref_from_config
from arrietty.config_base import ConfigError
from arrietty.config_eval import EvalConfig
from arrietty.prompt_suites import PromptSuite, compile_prompt_suite


def suite_payload() -> dict:
    return {
        'version': 1, 'suite_id': 'review.v1', 'adapter_strengths': [1.0],
        'cases': [
            {'id': 'p-a', 'style_prompt': 'warm strings', 'lyrics': 'first',
             'seeds': [12, 11], 'duration_seconds': 6, 'steps': 8, 'cfg_strength': 1.5},
            {'id': 'p-b', 'style_prompt': 'bright piano', 'lyrics': 'second',
             'seeds': [14, 13], 'duration_seconds': 8, 'steps': 8, 'cfg_strength': 1.5},
        ],
    }


def test_revisions_and_case_identities_are_stable_and_independent() -> None:
    source = suite_payload()
    reordered = deepcopy(source)
    reordered['cases'].reverse()
    for case in reordered['cases']:
        case['seeds'].reverse()
    first = PromptSuite.from_dict(source)
    second = PromptSuite.from_dict(reordered)
    assert first.to_dict() == second.to_dict()
    assert first.revision == second.revision
    assert first.case_id('p-b', 'checkpoint-1', 13) == second.case_id('p-b', 'checkpoint-1', 13)
    assert first.case_id('p-b', 'checkpoint-1', 13) != first.case_id('p-b', 'checkpoint-2', 13)
    changed = deepcopy(source)
    changed['cases'][0]['lyrics'] = 'independently edited'
    edited = PromptSuite.from_dict(changed)
    assert edited.revision != first.revision
    assert next(case for case in edited.cases if case.id == 'p-b').revision == next(case for case in first.cases if case.id == 'p-b').revision
    assert edited.case_id('p-b', 'checkpoint-1', 13) == first.case_id('p-b', 'checkpoint-1', 13)
    assert edited.case_id('p-a', 'checkpoint-1', 11) != first.case_id('p-a', 'checkpoint-1', 11)
    assert PromptSuite.from_json(first.to_json()) == first
    with pytest.raises(FrozenInstanceError):
        first.cases[0].id = 'changed'


@pytest.mark.parametrize('mutate', [
    lambda value: value.update(version=2),
    lambda value: value.update(version=True),
    lambda value: value.update(future_field=True),
    lambda value: value['cases'][0].update(future_field=True),
    lambda value: value['cases'][1].update(id='p-a'),
    lambda value: value['cases'][0].update(id='../escape'),
    lambda value: value['cases'][0].update(seeds=[]),
    lambda value: value['cases'][0].update(seeds=[True]),
    lambda value: value['cases'][0].update(seeds=[1, 1]),
    lambda value: value['cases'][0].update(seeds=[-1]),
    lambda value: value['cases'][0].update(duration_seconds=float('nan')),
    lambda value: value['cases'][0].update(steps=True),
    lambda value: value.update(adapter_strengths=[1, 1.0]),
    lambda value: value['cases'][0].update(style_prompt='', lyrics='', reference_audio=None),
])
def test_strict_schema_rejects_invalid_values(mutate) -> None:
    payload = suite_payload()
    mutate(payload)
    with pytest.raises(ConfigError):
        PromptSuite.from_dict(payload)


def test_json_duplicate_object_keys_are_rejected() -> None:
    with pytest.raises(ConfigError, match='duplicate JSON key'):
        PromptSuite.from_json('{"version":1,"version":1}')


def test_compile_expands_every_explicit_case_and_capability_gates() -> None:
    compiled = compile_prompt_suite(suite_payload(), backend='diffrhythm2')
    assert len(compiled.cases) == 4
    assert {(case.case_id, case.seed) for case in compiled.cases} == {
        ('p-a', 11), ('p-a', 12), ('p-b', 13), ('p-b', 14),
    }
    assert len({case.combination_id for case in compiled.cases}) == 4
    assert all(case.adapter_strength == 1.0 for case in compiled.cases)
    yue2 = compile_prompt_suite(suite_payload(), backend='yue2')
    assert len(yue2.cases) == 4
    unsupported = suite_payload()
    unsupported['cases'][0]['reference_audio'] = 'reference.wav'
    with pytest.raises(ConfigError, match='reference_audio'):
        compile_prompt_suite(unsupported, backend='yue2')
    strength = suite_payload()
    strength['adapter_strengths'] = [0.5, 1.0]
    with pytest.raises(ConfigError, match='adapter strength'):
        compile_prompt_suite(strength, backend='diffrhythm2')


@pytest.mark.parametrize('field,value', [
    ('lyrics', 'words'), ('reference_audio', 'reference.wav'),
    ('duration_seconds', 4), ('steps', 8), ('cfg_strength', 1.5),
])
def test_unsupported_nonempty_fields_are_rejected(field, value) -> None:
    payload = {
        'version': 1, 'suite_id': 'musicgen-suite',
        'cases': [{'id': 'one', 'style_prompt': 'strings', 'seeds': [1]}],
    }
    payload['cases'][0][field] = value
    with pytest.raises(ConfigError, match=field):
        compile_prompt_suite(payload, backend='musicgen')


def test_budget_counts_all_axes_and_reports_unknowns() -> None:
    payload = suite_payload()
    payload['adapter_strengths'] = [0.5, 1.0]
    suite = PromptSuite.from_dict(payload)
    once = suite.budget_preview(checkpoint_count=3, compare_base=True, compare_base_once=True)
    assert once['cases_per_checkpoint'] == 8
    assert once['adapter_renders'] == 24 and once['base_renders'] == 8
    assert once['planned_renders'] == 32
    assert once['requested_audio_seconds_per_checkpoint'] == 56
    assert once['planned_requested_audio_seconds'] == 224
    repeated = suite.budget_preview(checkpoint_count=3, compare_base=True, compare_base_once=False)
    assert repeated['base_renders'] == 24 and repeated['planned_renders'] == 48
    assert repeated['planned_requested_audio_seconds'] == 336
    large = suite.budget_preview(checkpoint_count=1000, compare_base=False, compare_base_once=True)
    assert large['adapter_renders'] == 8000 and large['base_renders'] == 0
    unknown = suite.budget_preview(checkpoint_count=None, compare_base=True, compare_base_once=True)
    assert unknown['checkpoint_count_known'] is False and unknown['planned_renders'] is None
    assert unknown['planned_requested_audio_seconds'] is None
    payload['cases'][0].pop('duration_seconds')
    no_duration = PromptSuite.from_dict(payload).budget_preview(
        checkpoint_count=3, compare_base=True, compare_base_once=True,
    )
    assert no_duration['duration_known'] is False
    assert no_duration['requested_audio_seconds_per_checkpoint'] is None
    assert no_duration['planned_requested_audio_seconds'] is None
    zero = PromptSuite.from_dict(payload).budget_preview(
        checkpoint_count=0, compare_base=True, compare_base_once=True,
    )
    assert zero['planned_renders'] == 0 and zero['planned_requested_audio_seconds'] == 0


def test_eval_ref_carries_suite_without_changing_legacy_wire(tmp_path: Path) -> None:
    config = EvalConfig.from_dict({'prompt_suite': suite_payload()}, base_dir=tmp_path)
    ref = eval_ref_from_config(config, eval_id='eval-1', model='base', model_revision='r1')
    assert ref.validate().status == 'valid'
    parsed = EvalRef.from_json(ref.to_json())
    assert parsed.to_eval_config() == config
    assert parsed.compatible_with(ref).status == 'compatible'
    changed = deepcopy(ref.to_dict())
    changed['prompt_suite']['cases'][0]['lyrics'] = 'changed'
    assert EvalRef.from_dict(changed).compatible_with(ref).status == 'incompatible'
    future = deepcopy(ref.to_dict())
    future['prompt_suite']['version'] = 2
    assert EvalRef.from_dict(future).validate().status == 'invalid'
    old = eval_ref_from_config(EvalConfig(), eval_id='old', model='base', model_revision='r1').to_dict()
    assert 'prompt_suite' not in old and 'prompt_suite_base_dir' not in old
