'''Strict PromptSuite contracts and pure, complete compile previews.

Authored case IDs are stable identities. Revisions describe content; changing a
sibling case does not change another case's revision or combination identity.
No function in this module reads or writes a reference file or generates audio.
'''
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, ClassVar

from arrietty.config_base import ConfigError


SUITE_VERSION = 1
_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
_SUITE_KEYS = frozenset({'version', 'suite_id', 'cases', 'adapter_strengths'})
_CASE_KEYS = frozenset({
    'id', 'style_prompt', 'lyrics', 'reference_audio', 'seeds',
    'duration_seconds', 'steps', 'cfg_strength',
})


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ConfigError(f'{name} must be a nonempty ASCII identifier of at most 64 characters')
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f'{name} must be a string')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise ConfigError(f'{name} must be valid UTF-8 text') from exc
    if '\x00' in value:
        raise ConfigError(f'{name} must not contain NUL')
    return value


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ConfigError(f'{name} must be a finite number')
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ConfigError(f'{name} must be a finite number') from exc
    if not math.isfinite(result) or (positive and result <= 0) or (not positive and result < 0):
        raise ConfigError(f'{name} must be a finite number in range')
    return 0.0 if result == 0 else result


def _keys(value: dict[str, Any], allowed: frozenset[str], name: str) -> None:
    if any(not isinstance(key, str) for key in value):
        raise ConfigError(f'{name} keys must be strings')
    extra = sorted(set(value) - allowed)
    if extra:
        raise ConfigError(f'{name} has unsupported field(s): {", ".join(extra)}')


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _revision(value: Any) -> str:
    return 'sha256:' + hashlib.sha256(_canonical(value)).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise ConfigError(f'non-finite JSON number: {value}')


@dataclass(frozen=True, slots=True)
class PromptCase:
    id: str
    style_prompt: str
    lyrics: str
    reference_audio: str | None
    seeds: tuple[int, ...]
    duration_seconds: float | None
    steps: int | None = None
    cfg_strength: float | None = None

    def __post_init__(self) -> None:
        _identifier(self.id, 'case id')
        _text(self.style_prompt, 'style_prompt')
        _text(self.lyrics, 'lyrics')
        reference = self.reference_audio
        if reference is not None:
            reference = _text(reference, 'reference_audio').strip() or None
            object.__setattr__(self, 'reference_audio', reference)
        if not self.style_prompt.strip() and not self.lyrics.strip() and reference is None:
            raise ConfigError('each prompt case must supply style_prompt, lyrics, or reference_audio')
        if type(self.seeds) is not tuple or not self.seeds:
            raise ConfigError('seeds must be a nonempty tuple of explicit integers')
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ConfigError('seeds must contain nonnegative integers, not booleans')
        if len(set(self.seeds)) != len(self.seeds):
            raise ConfigError('seeds must not contain duplicates')
        object.__setattr__(self, 'seeds', tuple(sorted(self.seeds)))
        if self.duration_seconds is not None:
            object.__setattr__(self, 'duration_seconds', _number(self.duration_seconds, 'duration_seconds', positive=True))
        if self.steps is not None and (type(self.steps) is not int or self.steps <= 0):
            raise ConfigError('steps must be a positive integer')
        if self.cfg_strength is not None:
            object.__setattr__(self, 'cfg_strength', _number(self.cfg_strength, 'cfg_strength'))

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id, 'style_prompt': self.style_prompt, 'lyrics': self.lyrics,
            'reference_audio': self.reference_audio, 'seeds': list(self.seeds),
            'duration_seconds': self.duration_seconds, 'steps': self.steps,
            'cfg_strength': self.cfg_strength,
        }

    @property
    def revision(self) -> str:
        return _revision(self.to_dict())


@dataclass(frozen=True, slots=True)
class PromptSuite:
    version: ClassVar[int] = SUITE_VERSION
    suite_id: str
    cases: tuple[PromptCase, ...]
    adapter_strengths: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        _identifier(self.suite_id, 'suite_id')
        if type(self.cases) is not tuple or not self.cases or any(type(case) is not PromptCase for case in self.cases):
            raise ConfigError('cases must be a nonempty tuple of PromptCase values')
        identifiers = [case.id for case in self.cases]
        if len(set(identifiers)) != len(identifiers):
            raise ConfigError('duplicate prompt case id')
        object.__setattr__(self, 'cases', tuple(sorted(self.cases, key=lambda case: case.id)))
        if type(self.adapter_strengths) is not tuple or not self.adapter_strengths:
            raise ConfigError('adapter_strengths must be a nonempty tuple')
        strengths = tuple(_number(value, 'adapter_strengths') for value in self.adapter_strengths)
        if len(set(strengths)) != len(strengths):
            raise ConfigError('adapter_strengths must not contain duplicates')
        object.__setattr__(self, 'adapter_strengths', tuple(sorted(strengths)))

    @classmethod
    def from_dict(cls, data: Any) -> 'PromptSuite':
        if not isinstance(data, dict):
            raise ConfigError('prompt suite must be an object')
        _keys(data, _SUITE_KEYS, 'prompt suite')
        version = data.get('version')
        if type(version) is not int or version != SUITE_VERSION:
            raise ConfigError(f'unsupported prompt suite version: {version!r}')
        raw_cases = data.get('cases')
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ConfigError('cases must be a nonempty list')
        cases: list[PromptCase] = []
        for index, raw in enumerate(raw_cases):
            if not isinstance(raw, dict):
                raise ConfigError(f'cases[{index}] must be an object')
            _keys(raw, _CASE_KEYS, f'cases[{index}]')
            seeds = raw.get('seeds')
            if not isinstance(seeds, list):
                raise ConfigError(f'cases[{index}].seeds must be a nonempty list')
            try:
                cases.append(PromptCase(
                    id=raw.get('id'), style_prompt=raw.get('style_prompt', ''),
                    lyrics=raw.get('lyrics', ''), reference_audio=raw.get('reference_audio'),
                    seeds=tuple(seeds), duration_seconds=raw.get('duration_seconds'),
                    steps=raw.get('steps'), cfg_strength=raw.get('cfg_strength'),
                ))
            except ConfigError as exc:
                raise ConfigError(f'cases[{index}]: {exc}') from exc
        strengths = data.get('adapter_strengths', [1.0])
        if not isinstance(strengths, list):
            raise ConfigError('adapter_strengths must be a nonempty list')
        return cls(data.get('suite_id'), tuple(cases), tuple(strengths))

    @classmethod
    def from_json(cls, raw: str) -> 'PromptSuite':
        if not isinstance(raw, str):
            raise ConfigError('prompt suite JSON must be text')
        try:
            data = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_bad_constant)
        except ConfigError:
            raise
        except (ValueError, TypeError, UnicodeError) as exc:
            raise ConfigError('invalid prompt suite JSON') from exc
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            'version': SUITE_VERSION, 'suite_id': self.suite_id,
            'cases': [case.to_dict() for case in self.cases],
            'adapter_strengths': list(self.adapter_strengths),
        }

    def to_json(self) -> str:
        return _canonical(self.to_dict()).decode('ascii')

    @property
    def revision(self) -> str:
        return _revision(self.to_dict())

    def _axes(self, case: PromptCase, seed: int, strength: float) -> dict[str, Any]:
        return {
            'suite_id': self.suite_id, 'case_id': case.id, 'case_revision': case.revision,
            'seed': seed, 'adapter_strength': strength,
        }

    def case_id(self, case_id: str, checkpoint_identity: str, seed: int, strength: float = 1.0) -> str:
        case = next((item for item in self.cases if item.id == case_id), None)
        if case is None or type(seed) is not int or seed not in case.seeds:
            raise ConfigError('case_id and seed must select an explicit suite case')
        checkpoint = _text(checkpoint_identity, 'checkpoint identity')
        if not checkpoint.strip():
            raise ConfigError('checkpoint identity must be nonempty')
        normalized_strength = _number(strength, 'strength')
        if normalized_strength not in self.adapter_strengths:
            raise ConfigError('strength must select an explicit suite strength')
        axes = {**self._axes(case, seed, normalized_strength), 'checkpoint_identity': checkpoint}
        return hashlib.sha256(_canonical(axes)).hexdigest()

    def validate_backend(self, backend: str) -> None:
        from arrietty.backend_capabilities import SUPPORTED, capability_record, prompt_field_capability

        if not isinstance(backend, str) or not backend.strip():
            raise ConfigError('a backend is required to compile a prompt suite')
        if any(strength != 1.0 for strength in self.adapter_strengths):
            record = capability_record(backend, 'generate', 'adapter_strength')
            if record['status'] != SUPPORTED:
                raise ConfigError(f"Backend '{backend}' nondefault adapter strength is {record['status']}")
        for case in self.cases:
            if backend == 'songbloom' and case.style_prompt.strip():
                raise ConfigError(
                    f"Prompt case '{case.id}': SongBloom does not consume ordinary style text; "
                    "use reference_audio instead"
                )
            requested = ['seed']
            if case.style_prompt.strip():
                requested.append('style_prompt')
            if case.lyrics.strip():
                requested.append('lyrics')
            if case.reference_audio is not None:
                requested.append('reference_audio')
            if case.duration_seconds is not None:
                requested.append('duration_seconds')
            if case.steps is not None:
                requested.append('steps')
            if case.cfg_strength is not None:
                requested.append('cfg_strength')
            for name in requested:
                record = prompt_field_capability(backend, name)
                if record['status'] != SUPPORTED:
                    raise ConfigError(
                        f"Prompt case '{case.id}': backend '{backend}' field '{name}' "
                        f"is {record['status']} according to source declarations"
                    )

    def budget_preview(
        self, *, checkpoint_count: int | None, compare_base: bool, compare_base_once: bool,
    ) -> dict[str, Any]:
        if checkpoint_count is not None and (type(checkpoint_count) is not int or checkpoint_count < 0):
            raise ConfigError('checkpoint_count must be a nonnegative integer or unknown')
        if type(compare_base) is not bool or type(compare_base_once) is not bool:
            raise ConfigError('comparison settings must be booleans')
        per_checkpoint = sum(len(case.seeds) for case in self.cases) * len(self.adapter_strengths)
        duration_known = all(case.duration_seconds is not None for case in self.cases)
        seconds_per_checkpoint = None
        if duration_known:
            try:
                seconds_per_checkpoint = sum(
                    case.duration_seconds * len(case.seeds) * len(self.adapter_strengths)
                    for case in self.cases
                )
            except OverflowError as exc:
                raise ConfigError('PromptSuite requested duration exceeds the finite numeric range') from exc
            if not math.isfinite(seconds_per_checkpoint):
                raise ConfigError('PromptSuite requested duration exceeds the finite numeric range')
        base_multiplier = (
            0 if not compare_base else None if checkpoint_count is None
            else (1 if checkpoint_count > 0 else 0) if compare_base_once else checkpoint_count
        )
        adapter_renders = None if checkpoint_count is None else per_checkpoint * checkpoint_count
        base_renders = None if base_multiplier is None else per_checkpoint * base_multiplier

        def seconds_for(multiplier: int | None) -> float | None:
            if multiplier == 0:
                return 0.0
            if multiplier is None or seconds_per_checkpoint is None:
                return None
            try:
                value = seconds_per_checkpoint * multiplier
            except OverflowError as exc:
                raise ConfigError('PromptSuite requested duration exceeds the finite numeric range') from exc
            if not math.isfinite(value):
                raise ConfigError('PromptSuite requested duration exceeds the finite numeric range')
            return value

        adapter_seconds = seconds_for(checkpoint_count)
        base_seconds = seconds_for(base_multiplier)
        total_seconds = None if adapter_seconds is None or base_seconds is None else adapter_seconds + base_seconds
        if total_seconds is not None and not math.isfinite(total_seconds):
            raise ConfigError('PromptSuite requested duration exceeds the finite numeric range')
        return {
            'prompt_count': len(self.cases), 'strength_count': len(self.adapter_strengths),
            'checkpoint_count': checkpoint_count, 'checkpoint_count_known': checkpoint_count is not None,
            'duration_known': duration_known, 'cases_per_checkpoint': per_checkpoint,
            'requested_audio_seconds_per_checkpoint': seconds_per_checkpoint,
            'adapter_renders': adapter_renders, 'base_renders': base_renders,
            'planned_renders': None if adapter_renders is None or base_renders is None else adapter_renders + base_renders,
            'adapter_requested_audio_seconds': adapter_seconds,
            'base_requested_audio_seconds': base_seconds,
            'planned_requested_audio_seconds': total_seconds,
        }


@dataclass(frozen=True, slots=True)
class CompiledPromptCase:
    case_id: str
    case_revision: str
    combination_id: str
    seed: int
    adapter_strength: float
    style_prompt: str
    lyrics: str
    reference_audio: str | None
    duration_seconds: float | None
    steps: int | None
    cfg_strength: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            'case_id': self.case_id, 'case_revision': self.case_revision,
            'combination_id': self.combination_id, 'seed': self.seed,
            'adapter_strength': self.adapter_strength, 'style_prompt': self.style_prompt,
            'lyrics': self.lyrics, 'reference_audio': self.reference_audio,
            'duration_seconds': self.duration_seconds, 'steps': self.steps,
            'cfg_strength': self.cfg_strength,
        }


@dataclass(frozen=True, slots=True)
class CompiledPromptSuite:
    suite: PromptSuite
    cases: tuple[CompiledPromptCase, ...]


def compile_prompt_suite(value: Any, *, backend: str) -> CompiledPromptSuite:
    suite = value if type(value) is PromptSuite else PromptSuite.from_dict(value)
    suite.validate_backend(backend)
    cases = tuple(
        CompiledPromptCase(
            case_id=case.id, case_revision=case.revision,
            combination_id=hashlib.sha256(_canonical(suite._axes(case, seed, strength))).hexdigest(),
            seed=seed, adapter_strength=strength, style_prompt=case.style_prompt,
            lyrics=case.lyrics, reference_audio=case.reference_audio,
            duration_seconds=case.duration_seconds, steps=case.steps, cfg_strength=case.cfg_strength,
        )
        for case in suite.cases for seed in case.seeds for strength in suite.adapter_strengths
    )
    return CompiledPromptSuite(suite, cases)


def suite_preview_diagnostic(
    compiled: CompiledPromptSuite, *, backend: str, node_id: str,
    checkpoint_count: int | None, compare_base: bool, compare_base_once: bool,
    legacy_seeds_per_prompt: int, binding: dict[str, Any],
) -> dict[str, Any]:
    from arrietty.training.evaluation_grid_runtime import preview_grid_available

    available = preview_grid_available(compiled, backend=backend, binding=binding, checkpoint_count=checkpoint_count)
    message = ('Prompt Suite generation is available for compatible runtime settings.' if available is True
               else 'Prompt Suite generation requires further runtime validation.' if available is None
               else 'Prompt Suite generation is unavailable for this selection.')
    if backend == 'musecontrollite':
        message += (" All cases share the first manifest row's control audio "
                    "(configured column, or audio_path if empty); case text is separate. "
                    "Preflight checks the file.")
    elif backend == 'versband':
        message += (' Each case uses reference_audio if supplied, otherwise '
                    'versband.reference_audio_path; preflight checks the selected file.')
    return {
        'code': 'prompt_suite_preview', 'severity': 'info' if available is True else 'warning',
        'message': message,
        'backend': backend, 'operation': 'generate', 'node_id': node_id,
        'node_type': 'prompt_suite', 'field': 'prompt_suite', 'config_path': 'eval.prompt_suite',
        'status': 'available' if available is True else 'conditional' if available is None else 'unavailable',
        'preview': {
            'version': 1, 'suite_id': compiled.suite.suite_id,
            'suite_revision': compiled.suite.revision, 'execution_available': available,
            'binding': dict(binding), 'cases': [case.to_dict() for case in compiled.cases],
            'seed_policy': 'suite_explicit_seeds_replace_legacy_seeds_per_prompt',
            'legacy_seeds_per_prompt': legacy_seeds_per_prompt,
            'budget': compiled.suite.budget_preview(
                checkpoint_count=checkpoint_count, compare_base=compare_base,
                compare_base_once=compare_base_once,
            ),
        },
    }
