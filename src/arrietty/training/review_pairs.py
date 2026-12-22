'''Recorded E17 paired-review provenance, not weight or quality attestation.'''
from __future__ import annotations

import json
import math
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from arrietty.training.artifact_index import _grid_output_lineages


@dataclass(frozen=True, slots=True)
class RecordedCandidate:
    ref: tuple[str, str]
    workflow: str
    lineage: dict[str, Any]


class CommonAxes(TypedDict):
    prompt_id: str
    seed: str
    suite_id: str | None
    suite_revision: str | None
    source_case_id: str | None
    source_case_revision: str | None
    prompt_revision: str | None


class CheckpointSnapshot(TypedDict):
    kind: Literal['adapter', 'base']
    identity: str | None
    path: str | None
    step: str | None
    label: str | None


class DecisionCandidate(TypedDict):
    label: str
    sample_ref: dict[str, str]
    workflow: str
    checkpoint: CheckpointSnapshot
    recorded_conditions: dict[str, Any]
    generation_status: str


class DecisionRecord(TypedDict):
    kind: Literal['paired_review_decision']
    version: Literal[1]
    decision_id: str
    assignment_id: str
    mapping_version: int
    assignment_version: int
    choice_label: str | None
    common_axes: CommonAxes
    candidates: list[DecisionCandidate]
    chosen_ref: dict[str, str] | None
    chosen_checkpoint: CheckpointSnapshot | None
    scope: dict[str, Any]
    status: Literal['selected', 'cleared']
    created_at: str


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate journal key.')
        result[key] = value
    return result


def _bad_constant(_: str) -> None:
    raise ValueError('Non-finite journal number.')


def recorded_grid(root: Path, run_id: str, indexed: dict[str, Any]) -> dict[str, Any]:
    '''Recheck the index lineage against the generation journal, not cached claims.'''
    try:
        relative = indexed.get('relative_path')
        artifact_id = indexed.get('artifact_id')
        if not isinstance(relative, str) or not relative or not isinstance(artifact_id, str) or not artifact_id:
            raise ValueError('Missing indexed identity.')
        expected = _grid_output_lineages(root).get(relative)
        if not isinstance(expected, dict):
            raise ValueError('No indexed grid lineage.')
        journal = root / 'eval.outputs.json'
        if journal.is_symlink() or not journal.is_file():
            raise ValueError('No generation journal.')
        data = json.loads(journal.read_text(encoding='utf-8'), object_pairs_hook=_unique_object, parse_constant=_bad_constant)
        if not isinstance(data, dict) or type(data.get('version')) is not int or data['version'] != 1 or data.get('kind') != 'standalone_evaluation_outputs':
            raise ValueError('Invalid generation journal.')
        run_ref = data.get('run_ref')
        attempts, outputs = data.get('attempts'), data.get('outputs')
        if not isinstance(run_ref, dict) or run_ref.get('run_id') != run_id or run_ref.get('path') != str(root):
            raise ValueError('Journal run does not match.')
        if not isinstance(attempts, list) or not isinstance(outputs, list):
            raise ValueError('Invalid journal rows.')
        matches = [item for item in outputs if isinstance(item, dict) and item.get('relative_path') == relative]
        if len(matches) != 1:
            raise ValueError('Ambiguous journal output.')
        output = matches[0]
        lineage = output.get('lineage')
        if output.get('artifact_id') != artifact_id or output.get('status') != 'generated' or not isinstance(lineage, dict):
            raise ValueError('Output was not generated.')
        index = lineage.get('index')
        if type(index) is not int or index < 0:
            raise ValueError('Invalid attempt index.')
        matches = [item for item in attempts if isinstance(item, dict) and item.get('index') == index]
        if len(matches) != 1 or type(matches[0].get('index')) is not int:
            raise ValueError('Ambiguous attempt.')
        attempt = matches[0]
        grid = lineage.get('grid')
        attempt_grid = attempt.get('grid')
        if attempt.get('status') != 'generated' or not isinstance(grid, dict) or not isinstance(attempt_grid, dict):
            raise ValueError('Invalid recorded grid.')
        if canonical_json(grid) != canonical_json(attempt_grid):
            raise ValueError('Grid lineage differs.')
        recorded_outputs = attempt.get('outputs')
        if not isinstance(recorded_outputs, list) or recorded_outputs.count(artifact_id) != 1:
            raise ValueError('Attempt does not identify the output.')
        for key in ('index', 'variant', 'candidate', 'seed'):
            if key not in lineage or key not in attempt or canonical_json(lineage[key]) != canonical_json(attempt[key]):
                raise ValueError('Output and attempt lineage differ.')
        if type(attempt.get('seed')) is not int or type(grid.get('seed')) is not int or attempt['seed'] != grid['seed']:
            raise ValueError('Recorded seed differs.')
        variant = attempt.get('variant')
        if variant not in ('base', 'adapter') or ('variant' in grid and grid['variant'] != variant):
            raise ValueError('Recorded variant differs or is unknown.')
        if canonical_json(expected) != canonical_json({**grid, 'status': 'generated'}):
            raise ValueError('Index and journal lineage differ.')
        if canonical_json(indexed.get('evaluation')) != canonical_json(expected):
            raise ValueError('Indexed annotation differs.')
        result = dict(expected)
        result['variant'] = variant
        return result
    except (OSError, ValueError, TypeError, UnicodeError, OverflowError, RecursionError, AttributeError, KeyError, RuntimeError):
        raise ValueError('Missing, invalid or inconsistent recorded grid provenance.') from None


def _declared(value: Any, name: str) -> str:
    if type(value) is not str or not value or value != value.strip() or '\x00' in value:
        raise ValueError(f'Invalid recorded {name}.')
    try:
        value.encode('utf-8')
    except UnicodeError:
        raise ValueError(f'Invalid recorded {name}.') from None
    return value


def _optional_text(value: Any, name: str) -> str | None:
    return None if value is None else _declared(value, name)


def _checkpoint_path(value: Any) -> str:
    if type(value) is not str or not value or '\x00' in value:
        raise ValueError('Invalid recorded checkpoint path.')
    try:
        value.encode('utf-8')
        path = Path(value)
        if not path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid path.')
    except (UnicodeError, ValueError, OSError):
        raise ValueError('Invalid recorded checkpoint path.') from None
    return value


def _wire_json(value: Any) -> Any:
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        return value if -(2**53 - 1) <= value <= 2**53 - 1 else str(value)
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('Invalid recorded condition.')
        return value
    if type(value) is str:
        try:
            value.encode('utf-8')
        except UnicodeError:
            raise ValueError('Invalid recorded condition.') from None
        return value
    if type(value) is list:
        return [_wire_json(item) for item in value]
    if type(value) is dict:
        result: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError('Invalid recorded condition.')
            _wire_json(key)
            result[key] = _wire_json(item)
        return result
    raise ValueError('Invalid recorded condition.')


def _checkpoint(grid: dict[str, Any]) -> CheckpointSnapshot:
    variant = grid.get('variant')
    if variant not in ('base', 'adapter'):
        raise ValueError('Missing or invalid recorded variant.')
    identity = _declared(grid.get('checkpoint_identity'), 'checkpoint identity')
    raw_path = grid.get('checkpoint_path')
    path = None if raw_path is None else _checkpoint_path(raw_path)
    step = grid.get('checkpoint_step')
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError('Invalid recorded checkpoint step.')
    label = _optional_text(grid.get('checkpoint_label'), 'checkpoint label')
    base_identity = _optional_text(grid.get('base_identity'), 'base identity')
    if variant == 'base':
        return {'kind': 'base', 'identity': base_identity, 'path': None, 'step': None, 'label': None}
    if path is None:
        raise ValueError('Missing recorded adapter checkpoint path.')
    return {'kind': 'adapter', 'identity': identity, 'path': path, 'step': str(step) if step is not None else None, 'label': label}


def make_pair(candidates: list[RecordedCandidate]) -> dict[str, Any]:
    if len(candidates) != 2 or candidates[0].ref == candidates[1].ref:
        raise ValueError('Paired assignments require two distinct sample references.')
    grids = [candidate.lineage for candidate in candidates]
    if any(not isinstance(grid, dict) or grid.get('status') != 'generated' for grid in grids):
        raise ValueError('Missing or invalid generated provenance.')
    prompts = [_declared(grid.get('prompt_id'), 'prompt identity') for grid in grids]
    seeds = [grid.get('seed') for grid in grids]
    if any(type(seed) is not int for seed in seeds):
        raise ValueError('Recorded seed must be an exact integer.')
    if prompts[0] != prompts[1] or seeds[0] != seeds[1]:
        raise ValueError('Paired samples must have the same recorded prompt identity and seed.')
    common: CommonAxes = {
        'prompt_id': prompts[0], 'seed': str(seeds[0]),
        'suite_id': None, 'suite_revision': None, 'source_case_id': None,
        'source_case_revision': None, 'prompt_revision': None,
    }
    revision_fields = ('suite_id', 'suite_revision', 'source_case_id', 'source_case_revision', 'prompt_revision')
    for key in revision_fields:
        values = [_optional_text(grid.get(key), key) for grid in grids]
        if values[0] != values[1]:
            raise ValueError(f'Recorded {key} is missing or differs.')
        common[key] = values[0]
    if common['source_case_id'] is not None and common['source_case_id'] != common['prompt_id']:
        raise ValueError('Recorded source case and prompt identity differ.')
    if common['suite_revision'] is None and common['source_case_revision'] is None and common['prompt_revision'] is None:
        raise ValueError('Missing recorded conditioning revision.')
    core = set(revision_fields) | {'prompt_id', 'seed', 'status', 'checkpoint_identity', 'checkpoint_path', 'checkpoint_step', 'checkpoint_label'}
    snapshots = []
    for candidate, grid in zip(candidates, grids):
        strength = grid.get('adapter_strength')
        if strength is not None:
            try:
                if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
                    raise ValueError('Invalid strength.')
            except (OverflowError, ValueError):
                raise ValueError('Invalid recorded adapter strength.') from None
        conditions = {key: _wire_json(value) for key, value in grid.items() if key not in core}
        snapshots.append({
            'sample_ref': {'run_id': candidate.ref[0], 'artifact_id': candidate.ref[1]},
            'workflow': candidate.workflow,
            'checkpoint': _checkpoint(grid),
            'recorded_conditions': conditions,
            'generation_status': 'generated',
        })
    snapshots.sort(key=lambda item: (item['sample_ref']['run_id'], item['sample_ref']['artifact_id']))
    scope = {
        'kind': 'project-local',
        'workflows': sorted({candidate.workflow for candidate in candidates}),
        'pairing_check': 'recorded_prompt_seed_and_available_revision_axes',
        'checkpoint_attestation': 'not_performed',
        'other_conditions': 'recorded_declarations_only',
        'source_provenance': 'unknown',
        'model_provenance': 'unknown',
        'quality': 'unknown',
    }
    result = {'common_axes': common, 'scope': scope, 'candidates': snapshots}
    try:
        canonical_json(result)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError('Invalid recorded paired provenance.') from None
    return result


def make_decision(assignment_id: str, mapping_version: int, assignment_version: int,
                  choice: str | None, snapshot: dict[str, Any], created_at: str) -> DecisionRecord:
    selected = None
    if choice is not None:
        selected = next((item for item in snapshot['candidates'] if item['label'] == choice), None)
        if selected is None:
            raise ValueError('Unknown blind label.')
    return {
        'kind': 'paired_review_decision', 'version': 1, 'decision_id': 'd-' + secrets.token_hex(16),
        'assignment_id': assignment_id, 'mapping_version': mapping_version, 'assignment_version': assignment_version,
        'choice_label': choice, 'common_axes': snapshot['common_axes'], 'candidates': snapshot['candidates'],
        'chosen_ref': selected['sample_ref'] if selected else None,
        'chosen_checkpoint': selected['checkpoint'] if selected else None,
        'scope': snapshot['scope'], 'status': 'selected' if selected else 'cleared', 'created_at': created_at,
    }


def public_decision(record: dict[str, Any] | None, revealed: bool) -> dict[str, Any] | None:
    if record is None:
        return None
    if revealed:
        return {**record, 'visibility': 'revealed'}
    return {
        'kind': record['kind'], 'version': record['version'], 'decision_id': record['decision_id'],
        'assignment_id': record['assignment_id'], 'mapping_version': record['mapping_version'],
        'assignment_version': record['assignment_version'], 'choice_label': record['choice_label'],
        'common_axes': record['common_axes'], 'candidates': None, 'chosen_ref': None, 'chosen_checkpoint': None,
        'scope': {key: value for key, value in record['scope'].items() if key != 'workflows'},
        'status': record['status'], 'created_at': record['created_at'], 'visibility': 'blind',
    }
