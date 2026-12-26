'''Pure PromptSuite scalar mapping and scoped process-global RNG state.

Integration contract:

* Call validate_grid_mapping for the whole suite before execute_grid, journal
  preparation, model loading, or other execution side effects. suite_base is
  the absolute directory captured when the suite was loaded; reference paths
  are resolved lexically against it, without inspecting the filesystem.
* For each GridRenderRequest, the existing comparison controller prepares the
  appropriate branch config and resolves its actual adapter path. Pass both to
  map_grid_render_config. None is accepted as a caller-selected path, not as a
  claim that any particular backend has a None/base branch. Stable Audio 3's
  base branch must already have lora_strength=0. YuE2 branch settings and
  explicit AR/NAR paths remain the controller's responsibility.
* Prepare one managed output journal only after preflight. Route each mapped
  config through journal.route_config and journal.attempt. Invoke the existing
  scalar generator with run_dir=request.output_dir: several generators write
  intermediate files under run_dir, independently of eval.audio_output. Return
  only intended generated media to the grid when intermediate media exists.
* Wrap the scalar call in isolated_global_rng. Load Torch before entering when
  it is relevant, and require it explicitly. If the call can use CUDA, CUDA
  must already be initialized and require_cuda=True must be passed. This module
  neither imports Torch nor initializes CUDA. Global RNG scopes are serialized
  with each other, but cannot isolate unrelated threads or external processes.

Mapped configs are ephemeral runtime configs, not serialized suite snapshots.
Their suite and recursive comparison/candidate controls are cleared because a
GridRenderRequest represents one scalar attempt. This does not remove or wire
around the existing runtime's PromptSuite execution guards.

F01 declarations are gates, not proof of runtime readiness. MuseControlLite
sends each case's text with no_text=False; the included vendor inference script
passes it as prompt unless no_text is true. Cases share the control selected
from the first manifest row, using musecontrol.reference_audio_column or
falling back to audio_path when that field is empty. Row captions are not
inference text; suite preflight checks the selected file. Generic duration and
single-CFG mappings are absent. SongBloom uses prompt audio, not ordinary style
text. Llambada maps case duration to llambada.seconds. VersBand prefers
 eval.reference_audio over its section reference and requires an existing
selected vocal. This mapper prepares no model, adapter, file, device, or output.
'''
from __future__ import annotations

import math
import os
import random
import re
import sys
import threading
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal

from arrietty.config_base import ConfigError
from arrietty.prompt_suites import PromptCase, PromptSuite
from arrietty.training.evaluation_grid import GridCheckpoint, GridRenderRequest

if TYPE_CHECKING:
    from arrietty.config_run import RunConfig


_MAX_SEED = (1 << 64) - 1
_OPTIONAL_SCALARS = frozenset({'duration_seconds', 'steps', 'cfg_strength'})
_RNG_LOCK = threading.RLock()


def _fields(extra: str = '') -> frozenset[str]:
    return frozenset({'style_prompt', 'seed'}) | frozenset(extra.split())


# Source-readable scalar fields, independently intersected with F01 below.
# A declared route is not proof of runtime readiness.
_ROUTE_FIELDS = {
    'acestep': _fields('lyrics duration_seconds steps cfg_strength'),
    'acemusic_flash': _fields('lyrics duration_seconds steps cfg_strength'),
    'audiogen': _fields('duration_seconds cfg_strength'),
    'audioldm': _fields('duration_seconds steps cfg_strength'),
    'audioldm2': _fields('duration_seconds steps cfg_strength'),
    'audiox': _fields('steps cfg_strength'),
    'chatmusician': _fields(),
    'diffrhythm': _fields('lyrics reference_audio duration_seconds steps cfg_strength'),
    'diffrhythm2': _fields('lyrics reference_audio duration_seconds steps cfg_strength'),
    'fluxmusic': _fields('duration_seconds cfg_strength'),
    'heartlib': _fields('lyrics duration_seconds steps cfg_strength'),
    'jasco': _fields('duration_seconds cfg_strength'),
    'llambada': _fields('duration_seconds'),
    'lumina_t2music': _fields('steps cfg_strength'),
    'magnet': _fields('duration_seconds cfg_strength'),
    'midi_llm': _fields(),
    'minimax_music3': _fields('lyrics'),
    'mupt': _fields(),
    'musecontrollite': _fields('steps'),
    'musicgen': _fields(),
    'musicgen_style': _fields('reference_audio duration_seconds cfg_strength'),
    'musicldm': _fields('duration_seconds steps cfg_strength'),
    'mustango': _fields('duration_seconds cfg_strength'),
    'notagen': _fields(),
    'openmusic': _fields('duration_seconds cfg_strength'),
    'shao': _fields('duration_seconds'),
    'songbloom': _fields('lyrics reference_audio duration_seconds steps cfg_strength') - {'style_prompt'},
    'songcomposer': _fields(),
    'songecho': _fields(),
    'songgen': _fields('lyrics duration_seconds'),
    'songgeneration': _fields('lyrics duration_seconds cfg_strength'),
    'stable_audio3': _fields('duration_seconds steps cfg_strength'),
    'stable_audio_open': _fields('duration_seconds steps cfg_strength'),
    'tango': _fields('duration_seconds steps cfg_strength'),
    'tango2': _fields('duration_seconds steps cfg_strength'),
    'tangoflux': _fields(),
    'versband': _fields('reference_audio duration_seconds steps cfg_strength'),
    'yue': _fields('lyrics duration_seconds'),
    'yue2': _fields('lyrics duration_seconds steps cfg_strength'),
}

# This identifies known mapper routes, not currently eligible suites.
SCALAR_ROUTES = frozenset(_ROUTE_FIELDS)

_SECTION_FIELDS = {
    **{name: {
        'duration_seconds': ('audio_diffusion', 'duration_seconds'),
        'steps': ('audio_diffusion', 'inference_steps'),
        'cfg_strength': ('audio_diffusion', 'guidance_scale'),
    } for name in ('audioldm', 'audioldm2', 'tango', 'tango2')},
    **{name: {
        'duration_seconds': ('audiocraft', 'duration_seconds'),
        'cfg_strength': ('audiocraft', 'guidance_scale'),
    } for name in ('audiogen', 'jasco', 'magnet')},
    'musicgen_style': {
        'duration_seconds': ('audiocraft', 'duration_seconds'),
        'cfg_strength': ('audiocraft', 'guidance_scale'),
        'reference_audio': ('audiocraft', 'reference_audio'),
    },
    'acemusic_flash': {
        'steps': ('acemusic_flash', 'dit_steps'),
        'cfg_strength': ('acemusic_flash', 'cfg_scale'),
    },
    'audiox': {
        'style_prompt': ('audiox', 'prompt'), 'seed': ('audiox', 'seed'),
        'steps': ('audiox', 'steps'), 'cfg_strength': ('audiox', 'cfg_scale'),
    },
    'diffrhythm': {
        'duration_seconds': ('diffrhythm', 'duration_seconds'),
        'steps': ('diffrhythm', 'sample_steps'),
        'cfg_strength': ('diffrhythm', 'guidance_scale'),
    },
    'fluxmusic': {
        'duration_seconds': ('fluxmusic', 'duration_seconds'),
        'cfg_strength': ('fluxmusic', 'guidance_scale'),
    },
    'llambada': {
        'style_prompt': ('llambada', 'caption'),
        'duration_seconds': ('llambada', 'seconds'),
    },
    'lumina_t2music': {
        'style_prompt': ('lumina_t2music', 'prompt'),
        'seed': ('lumina_t2music', 'seed'),
        'steps': ('lumina_t2music', 'num_inference_steps'),
        'cfg_strength': ('lumina_t2music', 'cfg_scale'),
    },
    'musecontrollite': {'steps': ('musecontrol', 'denoise_steps')},
    'musicldm': {
        'duration_seconds': ('musicldm', 'duration_seconds'),
        'steps': ('musicldm', 'inference_steps'),
        'cfg_strength': ('musicldm', 'guidance_scale'),
    },
    'mustango': {
        'duration_seconds': ('mustango', 'duration_seconds'),
        'cfg_strength': ('mustango', 'guidance_scale'),
    },
    'openmusic': {
        'duration_seconds': ('openmusic', 'duration_seconds'),
        'cfg_strength': ('openmusic', 'guidance_scale'),
    },
    'songcomposer': {'style_prompt': ('songcomposer', 'question')},
    'songgen': {'duration_seconds': ('songgen', 'duration_seconds')},
    'stable_audio_open': {
        'duration_seconds': ('stable_audio_open', 'duration_seconds'),
        'steps': ('stable_audio_open', 'inference_steps'),
        'cfg_strength': ('stable_audio_open', 'guidance_scale'),
    },
    'versband': {
        'reference_audio': ('versband', 'reference_audio_path'),
        'duration_seconds': ('versband', 'duration_seconds'),
        'steps': ('versband', 'inference_steps'),
        'cfg_strength': ('versband', 'guidance_scale'),
    },
    'yue2': {
        'steps': ('yue2', 'ode_steps'),
        'cfg_strength': ('yue2', 'guidance_scale'),
    },
}


@dataclass(frozen=True, slots=True)
class ChatMusicianPromptPolicy:
    '''Explicitly choose where an instruction-tuned model receives style text.

    other_text supplies the other instruction field; it is never taken from a
    training row or silently inherited from the source configuration.
    '''

    style_field: Literal['instruction', 'instruction_input']
    other_text: str = ''

    def __post_init__(self) -> None:
        if self.style_field not in {'instruction', 'instruction_input'}:
            raise ConfigError('ChatMusician style_field must be instruction or instruction_input')
        _text(self.other_text, 'ChatMusician other_text')


@dataclass(frozen=True, slots=True)
class ValidatedGridMapping:
    '''Canonical suite and captured mapping context; not a readiness certificate.'''

    suite: PromptSuite
    suite_base: Path
    backend: str
    model_variant: str
    chatmusician_policy: ChatMusicianPromptPolicy | None


def _text(value: Any, name: str, *, nonempty: bool = False) -> str:
    if type(value) is not str or '\x00' in value:
        raise ConfigError(f'{name} must be UTF-8 text without NUL')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise ConfigError(f'{name} must be UTF-8 text without NUL') from exc
    if nonempty and (not value.strip() or value != value.strip()):
        raise ConfigError(f'{name} must be nonempty without surrounding whitespace')
    return value


def _absolute(value: Any, name: str) -> Path:
    if not isinstance(value, Path) or not value.is_absolute() or '..' in value.parts:
        raise ConfigError(f'{name} must be an absolute Path without parent traversal')
    _text(str(value), name)
    return value


def _reference(value: str | None, base: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    # No cwd lookup, symlink resolution, existence check, or filesystem write.
    return Path(os.path.normpath(str(path)))


def _source(config: Any) -> Any:
    # RunConfig is already loaded when a real source config has been constructed.
    # Importing this mapper by itself does not load neural libraries.
    from arrietty.config_run import RunConfig

    if not isinstance(config, RunConfig):
        raise ConfigError('source config must be a RunConfig')
    return config


def _canonical_suite(value: Any) -> PromptSuite:
    try:
        if type(value) is PromptSuite:
            clean = PromptSuite.from_dict(value.to_dict())
            if clean != value:
                raise ConfigError('PromptSuite is not in validated canonical form')
            return clean
        if type(value) is dict:
            return PromptSuite.from_dict(value)
        raise ConfigError('suite must be a PromptSuite or a strict suite object')
    except ConfigError:
        raise
    except (TypeError, ValueError, AttributeError, OverflowError, UnicodeError, RecursionError) as exc:
        raise ConfigError('invalid PromptSuite') from exc


def _output_fields(backend: str) -> dict[str, str]:
    from arrietty.configs.eval import BACKEND_OUTPUT_FIELDS

    fields = BACKEND_OUTPUT_FIELDS.get(backend, {})
    if not isinstance(fields, dict):
        raise ConfigError(f'Invalid backend output declaration for {backend}')
    for key, suffix in fields.items():
        if not isinstance(key, str) or not isinstance(suffix, str) or not suffix.startswith('.'):
            raise ConfigError(f'Invalid backend output declaration for {backend}')
    return fields


def _section_field(config: Any, section: str, field: str) -> Any:
    value = getattr(config, section, None)
    if value is None or not hasattr(value, field):
        raise ConfigError(f'Missing source mapping field {section}.{field}')
    return value


def _check_shape(config: Any, backend: str) -> None:
    for field in (
        'style_prompt', 'lyrics', 'reference_audio', 'seed', 'duration_seconds',
        'steps', 'cfg_strength', 'audio_output', 'adapter_path', 'checkpoint_step',
        'prompt_id', 'prompt_suite', 'compare_base', 'candidate_count',
        'evaluate_saved_checkpoints', '_requested_audio_output', '_output_bound',
    ):
        _section_field(config, 'eval', field)
    for section, field in _SECTION_FIELDS.get(backend, {}).values():
        _section_field(config, section, field)
    if backend == 'stable_audio3':
        _section_field(config, 'stable_audio3', 'lora_strength')
    for field in _output_fields(backend):
        _section_field(config, backend, field)


def _requested(case: PromptCase) -> set[str]:
    result = {'seed'}
    if case.style_prompt.strip():
        result.add('style_prompt')
    if case.lyrics.strip():
        result.add('lyrics')
    if case.reference_audio is not None:
        result.add('reference_audio')
    for field in _OPTIONAL_SCALARS:
        if getattr(case, field) is not None:
            result.add(field)
    return result


def _chat_instruction_tuned(config: Any) -> bool:
    from arrietty.configs.chatmusician import INSTRUCTION_TUNED

    variant = config.trainer.model_variant
    if variant not in INSTRUCTION_TUNED or type(INSTRUCTION_TUNED[variant]) is not bool:
        raise ConfigError(f'Unknown ChatMusician prompt variant: {variant!r}')
    return INSTRUCTION_TUNED[variant]


def validate_grid_mapping(
    suite: PromptSuite | dict[str, Any],
    source_config: RunConfig,
    *,
    suite_base: Path,
    chatmusician_policy: ChatMusicianPromptPolicy | None = None,
) -> ValidatedGridMapping:
    '''Validate every suite case and return a captured, reusable mapping token.

    This performs no filesystem creation, model preparation, downloads, or
    generation. Call it before the executor or a journal has side effects.
    The token is tied to the backend and model variant, not to adapter policy.
    '''
    config = _source(source_config)
    base = _absolute(suite_base, 'suite_base')
    clean = _canonical_suite(suite)
    backend = config.trainer.backend
    if not isinstance(backend, str) or backend not in _ROUTE_FIELDS:
        raise ConfigError(f'Unknown or unmapped grid backend: {backend!r}')
    if chatmusician_policy is not None and type(chatmusician_policy) is not ChatMusicianPromptPolicy:
        raise ConfigError('chatmusician_policy must be a ChatMusicianPromptPolicy or None')
    if backend != 'chatmusician' and chatmusician_policy is not None:
        raise ConfigError('chatmusician_policy applies only to ChatMusician')

    # Keep all F01 gates, including adapter strength and unknown field records.
    clean.validate_backend(backend)
    if any(strength != 1.0 for strength in clean.adapter_strengths) and backend != 'stable_audio3':
        raise ConfigError(f'Backend {backend!r} has no mapped generic adapter-strength control')
    _check_shape(config, backend)

    tuned = False
    if backend == 'chatmusician':
        tuned = _chat_instruction_tuned(config)
        _section_field(config, 'chatmusician', 'instruction')
        _section_field(config, 'chatmusician', 'instruction_input')
        if tuned and chatmusician_policy is None:
            raise ConfigError('Instruction-tuned ChatMusician requires an explicit prompt policy')
        if not tuned and chatmusician_policy is not None:
            raise ConfigError('Plain-ABC ChatMusician does not use an instruction prompt policy')

    for case in clean.cases:
        for seed in case.seeds:
            if seed > _MAX_SEED:
                raise ConfigError(f'Prompt case {case.id!r} seed exceeds the Torch seed range')
        unavailable = sorted(_requested(case) - _ROUTE_FIELDS[backend])
        if unavailable:
            raise ConfigError(
                f'Prompt case {case.id!r}: backend {backend!r} has no source-backed scalar mapping for '
                + ', '.join(unavailable)
            )
        _reference(case.reference_audio, base)
        if (backend in {'diffrhythm', 'diffrhythm2'} and case.reference_audio is not None
                and case.style_prompt.strip()):
            raise ConfigError(f'{backend} reference_audio overrides style_prompt; request only one')
        if backend == 'yue' and not re.search(
            r'(?m)^\[(verse|chorus|intro|outro|bridge|inst)\]\s*$', case.lyrics, re.IGNORECASE,
        ):
            raise ConfigError('YuE requires nonempty lyrics with a supported section header')
        if backend == 'midi_llm' and not case.style_prompt.strip():
            raise ConfigError('MIDI-LLM requires a nonempty style_prompt')
        if backend == 'chatmusician' and not tuned:
            from arrietty.configs.chatmusician import base_abc_primer

            try:
                base_abc_primer(case.style_prompt)
            except ConfigError as exc:
                raise ConfigError('Plain-ABC ChatMusician requires a valid case ABC primer') from exc

    return ValidatedGridMapping(clean, base, backend, config.trainer.model_variant, chatmusician_policy)


def _request_case(plan: ValidatedGridMapping, request: GridRenderRequest) -> PromptCase:
    if type(request) is not GridRenderRequest:
        raise ConfigError('request must be a GridRenderRequest')
    if request.suite_id != plan.suite.suite_id or request.suite_revision != plan.suite.revision:
        raise ConfigError('request does not belong to the validated suite revision')
    _text(request.case_id, 'grid case_id', nonempty=True)
    _text(request.render_id, 'grid render_id', nonempty=True)
    GridCheckpoint(request.checkpoint_identity, request.checkpoint_path,
                   request.checkpoint_step, request.checkpoint_label)
    output = _absolute(request.output_dir, 'request.output_dir')
    if output == Path(output.anchor):
        raise ConfigError('request.output_dir must not be a filesystem root')
    if request.variant not in {'base', 'adapter'}:
        raise ConfigError('request variant must be base or adapter')
    if request.base_identity is not None:
        _text(request.base_identity, 'base identity', nonempty=True)
    if request.variant == 'base' and request.base_identity is None:
        raise ConfigError('base request requires a base identity')
    if type(request.adapter_strength) not in (int, float):
        raise ConfigError('request adapter_strength must be a finite number')
    try:
        strength = float(request.adapter_strength)
    except (ValueError, OverflowError) as exc:
        raise ConfigError('request adapter_strength must be a finite number') from exc
    if not math.isfinite(strength) or strength not in plan.suite.adapter_strengths:
        raise ConfigError('request adapter_strength is not in the validated suite')

    candidate = PromptCase(
        id=request.source_case_id, style_prompt=request.style_prompt, lyrics=request.lyrics,
        reference_audio=request.reference_audio, seeds=(request.seed,),
        duration_seconds=request.duration_seconds, steps=request.steps,
        cfg_strength=request.cfg_strength,
    )
    case = next((item for item in plan.suite.cases if item.id == candidate.id), None)
    if case is None or request.source_case_revision != case.revision or request.seed not in case.seeds:
        raise ConfigError('request does not select a validated prompt case and seed')
    for name in ('style_prompt', 'lyrics', 'reference_audio', 'duration_seconds', 'steps', 'cfg_strength'):
        if getattr(candidate, name) != getattr(case, name):
            raise ConfigError(f'request field {name} differs from the validated suite')
    return candidate


def map_grid_render_config(
    source_config: RunConfig,
    request: GridRenderRequest,
    *,
    validated: ValidatedGridMapping,
    resolved_adapter_path: Path | None,
) -> RunConfig:
    '''Return an independent scalar RunConfig for one validated grid request.

    resolved_adapter_path is mandatory even when its value is None. It is not
    inferred from checkpoint_path. The checkpoint step is supplied to an
    adapter attempt, but cleared for a base attempt to avoid descending into a
    zero-adapter directory. Request metadata remains available for lineage.
    '''
    if type(validated) is not ValidatedGridMapping:
        raise ConfigError('validated must be returned by validate_grid_mapping')
    config = _source(source_config)
    if (config.trainer.backend != validated.backend
            or config.trainer.model_variant != validated.model_variant):
        raise ConfigError('source backend or model variant differs from preflight')
    # Recheck the complete suite and source shape before touching a copy. This
    # also fails closed if declarations or branch config changed since preflight.
    validate_grid_mapping(validated.suite, config, suite_base=validated.suite_base,
                          chatmusician_policy=validated.chatmusician_policy)
    case = _request_case(validated, request)
    if resolved_adapter_path is not None:
        _absolute(resolved_adapter_path, 'resolved_adapter_path')

    reference = _reference(case.reference_audio, validated.suite_base)
    values = {
        'style_prompt': case.style_prompt, 'lyrics': case.lyrics,
        'reference_audio': reference, 'seed': request.seed,
        'duration_seconds': case.duration_seconds, 'steps': case.steps,
        'cfg_strength': case.cfg_strength,
    }
    mapped = deepcopy(config)
    mapped.run_mode = 'generate'
    evaluation = mapped.eval
    evaluation.style_prompt = case.style_prompt
    evaluation.lyrics = case.lyrics
    evaluation.reference_audio = reference
    evaluation.seed = request.seed
    for field in _OPTIONAL_SCALARS:
        if values[field] is not None:
            setattr(evaluation, field, values[field])
    evaluation.adapter_path = resolved_adapter_path
    evaluation.checkpoint_step = request.checkpoint_step if request.variant == 'adapter' else None
    evaluation.prompt_id = case.id
    evaluation.prompt_suite = None
    evaluation.compare_base = False
    if evaluation.search_mode != 'none' and evaluation.search_total_nfe_budget <= 0:
        evaluation.search_total_nfe_budget = int(evaluation.steps) * int(config.eval.candidate_count)
    evaluation.candidate_count = 1
    evaluation.evaluate_saved_checkpoints = False

    # Most generators interpret a suffixless audio_output as a directory. If a
    # caller supplies a dotted directory name, add a suffixless child rather
    # than accidentally routing output to a sibling of the assigned directory.
    target = request.output_dir / 'output' if request.output_dir.suffix else request.output_dir
    evaluation.audio_output = target
    evaluation._requested_audio_output = None
    evaluation._output_bound = True

    for logical, (section, field) in _SECTION_FIELDS.get(validated.backend, {}).items():
        value = values[logical]
        if logical in _OPTIONAL_SCALARS and value is None:
            continue
        # VersBand's native reference remains the shared fallback for cases
        # without an explicit reference; other routes retain their semantics.
        if validated.backend == 'versband' and logical == 'reference_audio' and value is None:
            continue
        setattr(getattr(mapped, section), field, value)

    if validated.backend == 'chatmusician' and _chat_instruction_tuned(config):
        policy = validated.chatmusician_policy
        assert policy is not None
        other = 'instruction_input' if policy.style_field == 'instruction' else 'instruction'
        setattr(mapped.chatmusician, policy.style_field, case.style_prompt)
        setattr(mapped.chatmusician, other, policy.other_text)
    if validated.backend == 'stable_audio3' and request.variant == 'adapter':
        # This is adapter strength, never CFG. The controller owns base zeroing.
        mapped.stable_audio3.lora_strength = float(request.adapter_strength)

    # Mirror GenerationOutputs.route_config's pure target calculation so stale
    # section output aliases cannot escape even before journal routing. The
    # journal still performs its own managed-run and destination checks.
    fields = _output_fields(validated.backend)
    if fields:
        section = getattr(mapped, validated.backend)
        for field, suffix in fields.items():
            destination = target.with_suffix(suffix) if target.suffix else target / f'generated{suffix}'
            setattr(section, field, destination)
    return mapped


def _late_rng_change(torch: Any, cuda: Any, cuda_initialized: bool) -> str | None:
    current = sys.modules.get('torch')
    if torch is None and current is not None:
        return 'Torch was loaded inside the RNG scope; its prior state could not be captured'
    if torch is not None and current is not torch:
        return 'The loaded Torch module changed inside the RNG scope'
    if torch is not None and cuda is not None and not cuda_initialized and cuda.is_initialized():
        return 'CUDA was initialized inside the RNG scope; its prior state could not be captured'
    return None


@contextmanager
def isolated_global_rng(
    seed: int, *, require_torch: bool = False, require_cuda: bool = False,
    cuda_devices: tuple[int, ...] | list[int] | None = None,
) -> Iterator[None]:
    '''Seed and restore Python, NumPy, and already-loaded Torch global RNGs.

    None retains the historical all-initialized-CUDA behavior. An explicit
    sequence selects unique logical CUDA indices; an empty sequence touches no
    CUDA RNG. Nonempty selections require Torch and CUDA to be initialized
    before entry. NumPy is imported lazily; Torch is never imported here.

    Explicit selections also confine live CUDA manual_seed_all and manual_seed
    calls, including the CUDA broadcast made by torch.manual_seed. This does
    not sandbox direct CUDA access, previously captured function aliases,
    unrelated threads, or external processes. A renderer must not load Torch
    or initialize CUDA inside this scope.
    '''
    if type(seed) is not int or seed < 0 or seed > _MAX_SEED:
        raise ConfigError('seed must be an integer in the unsigned 64-bit range')
    if type(require_torch) is not bool or type(require_cuda) is not bool:
        raise ConfigError('require_torch and require_cuda must be booleans')
    if cuda_devices is None:
        selected = None
    else:
        if type(cuda_devices) not in (tuple, list):
            raise ConfigError('cuda_devices must be a sequence of unique nonnegative indices or None')
        selected = tuple(cuda_devices)
        if (any(type(index) is not int or index < 0 for index in selected)
                or len(set(selected)) != len(selected)):
            raise ConfigError('cuda_devices must be a sequence of unique nonnegative indices or None')
        if require_cuda and not selected:
            raise ConfigError('require_cuda requires at least one selected CUDA device')

    with _RNG_LOCK, ExitStack() as stack:
        torch = sys.modules.get('torch')
        if torch is None and (require_torch or require_cuda or selected):
            raise ConfigError('Torch must already be loaded before entering this RNG scope')
        cuda = None
        cuda_initialized = False
        cuda_generators: tuple[Any, ...] = ()
        if torch is not None:
            generator = getattr(torch, 'default_generator', None)
            if (not callable(getattr(torch, 'get_rng_state', None))
                    or not callable(getattr(torch, 'set_rng_state', None))
                    or not callable(getattr(generator, 'manual_seed', None))):
                raise ConfigError('Loaded Torch does not expose the CPU RNG state API')
            cuda = getattr(torch, 'cuda', None)
            if cuda is not None:
                if not callable(getattr(cuda, 'is_initialized', None)):
                    raise ConfigError('Loaded Torch does not expose CUDA initialization state')
                cuda_initialized = bool(cuda.is_initialized())
            if (require_cuda or selected) and not cuda_initialized:
                raise ConfigError('CUDA must already be initialized before entering this RNG scope')
            if cuda_initialized and selected is None:
                if any(not callable(getattr(cuda, name, None)) for name in (
                    'get_rng_state_all', 'set_rng_state_all', 'manual_seed_all',
                )):
                    raise ConfigError('Loaded Torch does not expose the CUDA RNG state API')
            elif selected:
                if any(not callable(getattr(cuda, name, None)) for name in (
                    'get_rng_state', 'set_rng_state',
                )):
                    raise ConfigError('Loaded Torch does not expose the selected CUDA RNG state API')
                try:
                    cuda_generators = tuple(cuda.default_generators[index] for index in selected)
                except (AttributeError, IndexError, KeyError, TypeError) as exc:
                    raise ConfigError('Loaded Torch does not expose the selected CUDA generators') from exc
                if any(not callable(getattr(item, 'manual_seed', None)) for item in cuda_generators):
                    raise ConfigError('Loaded Torch does not expose the selected CUDA generators')

        python_state = random.getstate()
        stack.callback(random.setstate, python_state)
        try:
            import numpy as np
        except ImportError as exc:
            raise ConfigError('NumPy is required for isolated global RNG state') from exc
        numpy_state = np.random.get_state()
        stack.callback(np.random.set_state, numpy_state)
        if torch is not None:
            cpu_state = torch.get_rng_state()
            stack.callback(torch.set_rng_state, cpu_state)
            if cuda_initialized and selected is None:
                cuda_states = cuda.get_rng_state_all()
                stack.callback(cuda.set_rng_state_all, cuda_states)
            elif selected:
                for index in selected:
                    cuda_state = cuda.get_rng_state(index)
                    stack.callback(cuda.set_rng_state, cuda_state, index)

        if cuda is not None and selected is not None:
            selected_by_index = dict(zip(selected, cuda_generators))

            def seed_selected(value: Any) -> None:
                value = int(value)
                for item in cuda_generators:
                    item.manual_seed(value)

            def seed_current_selected(value: Any) -> None:
                value = int(value)
                if not selected_by_index:
                    return
                current_device = getattr(cuda, 'current_device', None)
                if not callable(current_device):
                    raise ConfigError('Loaded Torch does not expose the current CUDA device')
                index = current_device()
                if index not in selected_by_index:
                    raise ConfigError('Current CUDA device is outside the selected RNG scope')
                selected_by_index[index].manual_seed(value)

            for name, replacement in (
                ('manual_seed_all', seed_selected),
                ('manual_seed', seed_current_selected),
            ):
                original = getattr(cuda, name, None)
                if callable(original):
                    stack.callback(setattr, cuda, name, original)
                    setattr(cuda, name, replacement)

        random.seed(seed)
        np.random.seed(seed % (2**32))
        if torch is not None:
            torch.default_generator.manual_seed(seed)
            if cuda_initialized and selected is None:
                cuda.manual_seed_all(seed)
            elif selected:
                for item in cuda_generators:
                    item.manual_seed(seed)
        try:
            yield
        except BaseException as exc:
            problem = _late_rng_change(torch, cuda, cuda_initialized)
            if problem and callable(getattr(exc, 'add_note', None)):
                exc.add_note(problem)
            raise
        else:
            problem = _late_rng_change(torch, cuda, cuda_initialized)
            if problem:
                raise ConfigError(problem)
