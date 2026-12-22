'''Managed PromptSuite execution using the existing scalar generation route.'''
from __future__ import annotations

import hashlib
import json
import random
import re
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.eval import run_relative_output
from arrietty.configs.music_policies import VENDOR_BRIDGES
from arrietty.generation_capabilities import GENERATION_ADAPTER_POLICIES
from arrietty.training.artifact_index import _AUDIO_SUFFIXES, _SAMPLE_SUFFIXES, _identity
from arrietty.training.eval_outputs import prepare_grid_outputs
from arrietty.training.evaluation_grid import GridCheckpoint, GridRenderRequest, execute_grid
from arrietty.training.evaluation_grid_config import (
    SCALAR_ROUTES, ChatMusicianPromptPolicy, _ROUTE_FIELDS, _requested,
    isolated_global_rng, map_grid_render_config, validate_grid_mapping,
)
from arrietty.training.music_vendor_lora import adapter_payload_path
from arrietty.training.runtime_io import emit_run_event


def _route(config: RunConfig) -> str:
    from arrietty.training.runtime_execute import _runtime_contract

    contract = _runtime_contract(config.trainer.backend, 'generate')
    if len(contract) != 3 or contract[0] not in {'native', 'subprocess'}:
        raise ConfigError('Prompt Suite requires a native or subprocess scalar generation route')
    return contract[0]


def _absolute(path: Path) -> Path:
    return Path(path).expanduser().resolve()


def _selected_adapter(config: RunConfig) -> Path | None:
    from arrietty.training.runtime_execute import _generic_selected_adapter

    selected = _generic_selected_adapter(config)
    return _absolute(selected) if selected is not None else None


def _checkpoint(config: RunConfig, path: Path, step: int | None, label: str | None) -> GridCheckpoint:
    path = _absolute(path)
    identity: dict[str, Any] = {'path': str(path)}
    if config.trainer.backend == 'yue2':
        identity.update(
            ar_override=str(config.eval.ar_adapter_path) if config.eval.ar_adapter_path else None,
            nar_override=str(config.eval.nar_adapter_path) if config.eval.nar_adapter_path else None,
        )
    return GridCheckpoint(json.dumps(identity, sort_keys=True, separators=(',', ':')), path, step, label)


def _suite_base(config: RunConfig) -> Path:
    base = config.eval.prompt_suite_base_dir
    if base is not None:
        if not isinstance(base, Path) or not base.is_absolute() or '..' in base.parts:
            raise ConfigError('Prompt Suite base must be a captured absolute directory')
        return base
    for case in config.eval.prompt_suite.cases:
        if case.reference_audio and not Path(case.reference_audio).is_absolute():
            raise ConfigError('Relative PromptSuite reference_audio requires prompt_suite_base_dir')
    if config.source_path is not None:
        return _absolute(config.source_path).parent
    return Path(_absolute(config.output_dir).anchor)


def _chat_policy(config: RunConfig) -> ChatMusicianPromptPolicy | None:
    if config.trainer.backend != 'chatmusician':
        return None
    from arrietty.configs.chatmusician import INSTRUCTION_TUNED

    if INSTRUCTION_TUNED.get(config.trainer.model_variant) is True:
        # This is the explicit integration policy, not a training-row fallback.
        return ChatMusicianPromptPolicy('instruction', '')
    return None


def _stack_primary(config, points=()):
    stack = config.multilora_stack
    if not stack or not stack.multilora_slots:
        return False
    first, *fixed = stack.multilora_slots

    def payload(path):
        return adapter_payload_path(path, vendor=config.trainer.backend in VENDOR_BRIDGES)

    paths = {payload(point.path) for point in points}
    selected = _selected_adapter(config)
    first_path = payload(first.adapter_path)
    # Training can have an independent, fixed stack alongside newly saved checkpoints.
    substitute = (config.eval.adapter_path is None
                  and selected is not None and payload(selected) == first_path
                  and (config.run_mode == 'generate' or first_path in paths))
    if not substitute:
        fixed.append(first)
    if any(payload(slot.adapter_path) in paths for slot in fixed):
        raise ConfigError('Grid checkpoint overlaps a fixed Multi-LoRA slot')
    return substitute


def _branch(config: RunConfig, request: GridRenderRequest, *, preflight=False, stack_primary=False) -> RunConfig:
    branch = deepcopy(config)
    if request.variant == "base":
        branch.multilora_stack = None
        if config.trainer.backend == "rule_guided_music":
            branch.rule_guided_music.adapter_path = None
        if config.trainer.backend == "minimax_music3":
            branch.minimax_music3.ar_adapter_path = None
    elif stack_primary:
        first, *fixed = branch.multilora_stack.multilora_slots
        branch.multilora_stack = replace(
            branch.multilora_stack, multilora_slots=(replace(first, adapter_path=request.checkpoint_path), *fixed),
        )
    if config.trainer.backend == 'acemusic_flash' and request.variant == 'base':
        from arrietty.training.acemusic_flash import baseline_section

        # Training preflight uses a placeholder before any checkpoint exists.
        if config.run_mode == 'train' or config.eval.adapter_path is not None:
            branch.eval.adapter_path = None if preflight and config.run_mode == 'train' else request.checkpoint_path
        if request.cfg_strength is not None:
            branch.acemusic_flash.cfg_scale = request.cfg_strength
        branch.acemusic_flash = baseline_section(branch)
        branch.eval.adapter_path = None
    if config.trainer.backend == 'yue2':
        if request.variant == 'base':
            branch.eval.adapter_path = None
            branch.eval.ar_adapter_path = None
            branch.eval.nar_adapter_path = None
            branch.yue2.generation_mode = 'base'
            branch.yue2.nar_companion = 'none'
        else:
            branch.yue2.generation_mode = 'adapter'
    if config.trainer.backend == 'stable_audio3' and request.variant == 'base':
        branch.stable_audio3.lora_strength = 0.0
    return branch


def _adapter_for(config: RunConfig, request: GridRenderRequest, placeholder: Path, *, stack_primary=False) -> Path | None:
    backend = config.trainer.backend
    if request.variant == 'base':
        # Match the single comparison's zero-strength DoRA baseline.
        if backend == 'stable_audio3':
            return request.checkpoint_path
        if backend == 'yue2' or GENERATION_ADAPTER_POLICIES[backend] == 'optional-base':
            return None
        return placeholder
    # A branch adapter or MultiLoRA slot identifies the checkpoint but must
    # not also be installed as the primary adapter.
    if stack_primary or (config.run_mode == "generate" and config.eval.adapter_path is None
                         and backend in {"yue2", "acemusic_flash"}):
        return None
    return request.checkpoint_path


def _base_identity(config: RunConfig, plan: Any) -> str:
    payload = config.to_dict()
    for key in ('project_name', 'output_dir', 'source_path', 'run_mode'):
        payload.pop(key, None)
    evaluation = payload.get('eval', {})
    for key in ('adapter_path', 'ar_adapter_path', 'nar_adapter_path', 'checkpoint_step',
                'prompt_id', 'style_prompt', 'lyrics', 'reference_audio', 'seed',
                'candidate_count', 'compare_base', 'compare_base_once', 'seeds_per_prompt',
                'evaluate_saved_checkpoints', 'prompt_suite', 'prompt_suite_base_dir', 'audio_output'):
        evaluation.pop(key, None)
    if config.trainer.backend == 'stable_audio3':
        payload['stable_audio3']['lora_strength'] = 0.0
    if config.trainer.backend == 'yue2':
        payload['yue2']['generation_mode'] = 'base'
        payload['yue2']['nar_companion'] = 'none'
    try:
        raw = json.dumps({'config': payload, 'suite_base': str(plan.suite_base)},
                         sort_keys=True, separators=(',', ':'), allow_nan=False, default=str).encode('utf-8')
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ConfigError('Base rendering settings are not serializable') from exc
    return 'base-config-sha256:' + hashlib.sha256(raw).hexdigest()


def preflight_grid(config: RunConfig):
    '''Validate the complete suite and mapped scalar configurations without execution side effects.'''
    if config.eval.prompt_suite is None:
        return None
    config.validate()
    if config.run_mode not in {'train', 'generate'}:
        raise ConfigError('Prompt Suite requires train or generate mode')
    if type(config.eval.compare_base) is not bool or type(config.eval.compare_base_once) is not bool:
        raise ConfigError('Prompt Suite comparison settings must be booleans')
    if run_relative_output(config.trainer.sample_subdir) is None:
        raise ConfigError('Prompt Suite requires a run-relative sample directory')
    if config.eval.output_policy not in {'legacy_explicit', 'run_relative'}:
        raise ConfigError('Unsupported evaluation output policy')
    if config.eval.output_policy == 'run_relative':
        requested = config.eval._requested_audio_output if config.eval._output_bound else config.eval.audio_output
        run_relative_output(requested)
    backend = config.trainer.backend
    if backend == 'musecontrollite':
        from arrietty.training.musecontrollite import _first_reference

        # Use exactly the scalar wrapper's first-row selection, without writes.
        _first_reference(config)
    if backend == 'songecho' and config.songecho.melody_path is None:
        raise ConfigError('SongEcho Prompt Suite requires an explicitly configured melody_path')
    if backend == 'yue2' and config.yue2.generation_mode != 'adapter':
        raise ConfigError('A YuE2 Prompt Suite requires adapter generation rather than base-only mode')
    kind = _route(config)
    device = str(config.trainer.device).strip().lower()
    # This grid has no shared native auto resolver. YuE2 forwards trainer.device
    # unchanged to torch.device and its pipeline, so resolving auto here would
    # invent route and lease semantics.
    if kind == 'native' and device != 'cpu' and re.fullmatch('cuda(?::[0-9]+)?', device) is None:
        raise ConfigError('Native Prompt Suite execution requires an explicit cpu or cuda device')
    selected = _selected_adapter(config)
    if config.run_mode == 'generate' and selected is None:
        raise ConfigError('Prompt Suite generation requires a selected adapter or checkpoint')
    plan = validate_grid_mapping(config.eval.prompt_suite, config, suite_base=_suite_base(config),
                                 chatmusician_policy=_chat_policy(config))
    root = _absolute(config.output_dir)
    point = _checkpoint(config, selected or root / '.grid-validation-checkpoint',
                        config.eval.checkpoint_step, 'preflight')
    stack_primary = _stack_primary(config, [point])
    for case in plan.suite.cases:
        for seed in case.seeds:
            for strength in plan.suite.adapter_strengths:
                variants = ('base', 'adapter') if config.eval.compare_base else ('adapter',)
                for variant in variants:
                    request = GridRenderRequest(
                        suite_id=plan.suite.suite_id, suite_revision=plan.suite.revision,
                        source_case_id=case.id, source_case_revision=case.revision,
                        case_id='preflight-case', render_id='preflight-render',
                        checkpoint_identity=point.identity, checkpoint_path=point.path,
                        checkpoint_step=point.step, checkpoint_label=point.label,
                        seed=seed, adapter_strength=strength, variant=variant,
                        base_identity='preflight-base' if variant == 'base' else None,
                        style_prompt=case.style_prompt, lyrics=case.lyrics,
                        reference_audio=case.reference_audio, duration_seconds=case.duration_seconds,
                        steps=case.steps, cfg_strength=case.cfg_strength,
                        output_dir=root / '.grid-validation-case',
                    )
                    branch = _branch(config, request, preflight=True, stack_primary=stack_primary)
                    mapped = map_grid_render_config(
                        branch, request, validated=plan,
                        resolved_adapter_path=_adapter_for(config, request, root / '.grid-validation-base',
                                                           stack_primary=stack_primary),
                    )
                    mapped.eval.seeds_per_prompt = 1
                    mapped.validate()
                    if backend == 'musecontrollite':
                        # The scalar backend has no declared generate validator.
                        # Apply its existing constraints to each effective suite config.
                        from arrietty.configs.musecontrol import validate_musecontrol_config

                        validate_musecontrol_config(mapped)
    if config.eval.compare_base:
        _base_identity(config, plan)
    return plan


def preview_grid_available(compiled: Any, *, backend: str, binding: dict[str, Any],
                           checkpoint_count: int | None) -> bool | None:
    if backend not in SCALAR_ROUTES:
        return False
    if binding.get('mode') == 'standalone' and checkpoint_count is None:
        return False
    if backend in {'chatmusician', 'songecho'}:
        return None
    headers = {'[verse]', '[chorus]', '[intro]', '[outro]', '[bridge]', '[inst]'}
    for case in compiled.suite.cases:
        if _requested(case) - _ROUTE_FIELDS[backend] or any(seed > (1 << 64) - 1 for seed in case.seeds):
            return False
        if backend == 'llambada' and case.duration_seconds is not None:
            from arrietty.configs.llambada import WINDOW_SECONDS

            if not 1.0 <= case.duration_seconds <= WINDOW_SECONDS:
                return False
        if backend == 'versband':
            from arrietty.configs.versband import MAX_DURATION_SECONDS

            if ((case.duration_seconds is not None
                 and not 0 < case.duration_seconds <= MAX_DURATION_SECONDS)
                    or (case.steps is not None and case.steps <= 1)
                    or (case.cfg_strength is not None and case.cfg_strength <= 0)):
                return False
        if backend in {'diffrhythm', 'diffrhythm2'} and case.reference_audio and case.style_prompt.strip():
            return False
        if backend == 'yue' and not any(line.strip().lower() in headers for line in case.lyrics.splitlines()):
            return False
        if backend == 'midi_llm' and not case.style_prompt.strip():
            return False
        if backend == 'yue2' and case.cfg_strength is not None and case.cfg_strength > 20:
            return False
    return True


def _prepare_native_rng(
    managed: Any, config: RunConfig, kind: str,
) -> tuple[bool, bool, tuple[int, ...]]:
    if kind != 'native':
        return False, False, ()
    python_state = random.getstate()
    numpy_state = None
    try:
        import numpy as np
        numpy_state = np.random.get_state()
        import torch

        device = str(config.trainer.device).strip().lower()
        if not device.startswith('cuda'):
            return True, False, ()
        if not getattr(managed, 'resources_reserved', False) or getattr(managed, 'gpu_lease', None) is None:
            raise ConfigError('Native CUDA Prompt Suite execution requires the owned GPU lease')
        selected = torch.device(device)
        index = selected.index
        if index is None:
            index = torch.cuda.current_device()
        if type(index) is not int or index < 0:
            raise ConfigError('Could not resolve the owned CUDA device index')
        # Initialize and read only the selected logical device. Do not switch to
        # a device context and then restore a potentially unowned current device.
        torch.cuda.get_rng_state(index)
        return True, True, (index,)
    finally:
        random.setstate(python_state)
        if numpy_state is not None:
            np.random.set_state(numpy_state)


def _axes(request: GridRenderRequest) -> dict[str, Any]:
    return {
        'suite_id': request.suite_id, 'suite_revision': request.suite_revision,
        'prompt_id': request.source_case_id, 'prompt_revision': request.source_case_revision,
        'case_id': request.case_id, 'render_id': request.render_id,
        'checkpoint_identity': request.checkpoint_identity, 'checkpoint_path': str(request.checkpoint_path),
        'checkpoint_step': request.checkpoint_step, 'checkpoint_label': request.checkpoint_label,
        'seed': request.seed, 'adapter_strength': request.adapter_strength, 'variant': request.variant,
    }


def _grid_metadata(config, cases):
    from arrietty.training.checkpoint_evaluation import _evaluation_metadata

    if not cases or config.reward_scorer is None:
        return {None: _evaluation_metadata(config)}
    from arrietty.training.rewards import eval_independence

    reports = {case.id: {'eval_independence': eval_independence(config.reward_scorer, lyrics=case.lyrics)}
               for case in cases}
    severity = ('circular_proxy_warning', 'not_evaluated', 'blind_ab_planned', 'independent', 'not_applicable')
    reports[None] = min(reports.values(), key=lambda item: severity.index(item['eval_independence']['status']))
    return reports


def _relay_events(managed: Any, journal: Any, points: list[GridCheckpoint], metadata=None):
    root = Path(managed.record.output_dir).resolve()
    by_identity = {point.identity: point for point in points}

    def sample(event, relative: str, status: str, source_render_id: str | None = None) -> None:
        path = event.execution_dir / relative
        try:
            run_relative = path.relative_to(root).as_posix()
        except ValueError:
            raise ConfigError('Grid sample event escapes the managed run') from None
        origin = source_render_id or event.render_id
        declared = any(
            item.get('relative_path') == run_relative
            and item.get('lineage', {}).get('grid', {}).get('render_id') == origin
            for item in journal.payload['outputs']
        )
        if not declared or path.suffix.lower() not in _SAMPLE_SUFFIXES:
            return
        point = by_identity.get(event.checkpoint_identity)
        payload = {
            'path': str(path), 'artifact_id': _identity(run_relative),
            'prompt_id': event.source_case_id, 'seed': event.seed,
            'checkpoint_identity': event.checkpoint_identity,
            'checkpoint_path': str(point.path) if point is not None else None,
            'checkpoint_step': event.checkpoint_step, 'suite_id': event.suite_id,
            'suite_revision': event.suite_revision, 'render_id': event.render_id,
            'variant': event.variant, 'adapter_strength': event.adapter_strength,
            'generation_status': status, 'source_render_id': source_render_id, 'stage': 'generate',
        }
        if point is not None and point.label and point.label.startswith('step-') and point.step is not None:
            payload['step'] = point.step
        emit_run_event(managed, level='info', kind='sample',
                       message='Recorded evaluation sample.' if status != 'reused' else 'Reused evaluation sample.',
                       payload=payload)

    def relay(event) -> None:
        if event.kind == 'case' and event.render_id is not None:
            journal.reconcile_grid_attempt(event.render_id, event.status)
        data = None
        if (event.kind == 'execution' and event.status != 'running') or (event.kind == 'case' and event.status == 'reused'):
            data = json.loads(event.manifest_path.read_text(encoding='utf-8'))
        if event.kind == 'execution' and event.status != 'running':
            journal.record_grid_execution(event, data)
        payload = event.to_dict()
        if metadata:
            payload.update(metadata.get(event.source_case_id, metadata[None]))
        point = by_identity.get(event.checkpoint_identity)
        if point is not None:
            payload['checkpoint_path'] = str(point.path)
        if data is not None and event.kind == 'execution':
            payload['counts'] = data['counts']
        level = 'error' if event.status in {'failed', 'missing'} else 'info'
        emit_run_event(managed, level=level, kind='evaluation_grid',
                       message=f'Evaluation {event.kind}: {event.status}.', payload=payload)
        if event.kind == 'file' and event.status == 'recorded' and event.relative_path:
            sample(event, event.relative_path, event.case_status or 'recorded')
        if event.kind == 'case' and event.status == 'reused':
            case = next(item for item in data['cases'] if item['render_id'] == event.render_id)
            baseline = case['baseline']
            for item in baseline['files']:
                sample(event, item['relative_path'], 'reused', baseline['source_render_id'])
    return relay


def execute_prompt_grid(managed: Any, config: RunConfig, points: list[GridCheckpoint],
                        generate: Callable[..., None]):
    plan = preflight_grid(config)
    if plan is None or not points or any(type(point) is not GridCheckpoint for point in points):
        raise ConfigError('Prompt Suite execution requires validated checkpoints')
    if len({point.identity for point in points}) != len(points) or not callable(generate):
        raise ConfigError('Prompt Suite checkpoint identities must be unique and generation must be callable')
    kind = _route(config)
    backend = config.trainer.backend
    policy = GENERATION_ADAPTER_POLICIES[backend]
    base_identity = _base_identity(config, plan) if config.eval.compare_base else None
    reuse_base = config.eval.compare_base_once
    if backend == 'acemusic_flash' and base_identity and reuse_base and len(points) > 1:
        from arrietty.training.acemusic_flash import baseline_section

        # A plain LM and a loop-aware LM can require different baseline
        # renderers. Only reuse a recording across compatible checkpoints.
        probe = deepcopy(config)
        probe.acemusic_flash.cfg_scale = 1.0  # cases can override the default CFG
        routes = set()
        for point in points:
            probe.eval.adapter_path = point.path
            section = baseline_section(probe)
            routes.add((section._native_render, section._lm_backend_explicit))
        reuse_base = len(routes) == 1
    stack_primary = _stack_primary(config, points)
    journal, output_root = prepare_grid_outputs(managed, config)
    export_requested = False
    reward_groups = {}

    def render(request: GridRenderRequest):
        nonlocal export_requested
        needs_zero = (request.variant == 'base' and policy == 'required'
                      and backend != 'stable_audio3')
        context = (TemporaryDirectory(prefix='base-adapter-', dir=managed.record.output_dir)
                   if needs_zero else nullcontext(None))
        with context as temporary:
            placeholder = (Path(temporary) / request.checkpoint_path.name
                           if temporary is not None else request.checkpoint_path)
            mapped = map_grid_render_config(
                _branch(config, request, stack_primary=stack_primary), request, validated=plan,
                resolved_adapter_path=_adapter_for(config, request, placeholder, stack_primary=stack_primary),
            )
            mapped.eval.seeds_per_prompt = 1
            if backend == 'acemusic_flash' and mapped.acemusic_flash.multilora_export_path:
                from arrietty.training.acemusic_flash import without_multilora_export

                if export_requested:
                    mapped.acemusic_flash = without_multilora_export(mapped.acemusic_flash)
                export_requested = True
            elif mapped.multilora_stack and mapped.multilora_stack.multilora_export_path:
                if export_requested:
                    mapped.multilora_stack = replace(mapped.multilora_stack, multilora_export_path=None)
                export_requested = True
            # Intermediate files use run_dir; only this fresh subtree is an output destination.
            mapped.eval.audio_output = request.output_dir / 'output'
            routed = journal.route_config(mapped)
            with journal.attempt(routed, variant=request.variant, candidate=None,
                                 scope=mapped.eval.audio_output, grid=_axes(request),
                                 allow_missing=True, require_sample=True):
                require_torch, require_cuda, cuda_devices = _prepare_native_rng(managed, routed, kind)
                if temporary is not None:
                    from arrietty.training.adapter_baseline import materialize_zero_adapter
                    routed.eval.adapter_path = materialize_zero_adapter(request.checkpoint_path, Path(temporary))
                if require_torch:
                    with isolated_global_rng(
                        request.seed, require_torch=True, require_cuda=require_cuda,
                        cuda_devices=cuda_devices,
                    ):
                        generate(managed, routed, run_dir=request.output_dir)
                else:
                    generate(managed, routed, run_dir=request.output_dir)
            attempt = journal.payload['attempts'][-1]
            identifiers = set(attempt['outputs'])
            artifacts = [item for item in journal.payload['outputs'] if item['artifact_id'] in identifiers]
            audio = [item for item in artifacts if Path(item['path']).suffix.lower() in _AUDIO_SUFFIXES]
            if audio and routed.reward_scorer and attempt['status'] == 'generated':
                # Normalize across seeds and checkpoints for the same prompt.
                reward_groups.setdefault(routed.eval.prompt_id, (routed, []))[1].extend(audio)
            outputs = [Path(item['path']) for item in artifacts if Path(item['path']).suffix.lower() in _SAMPLE_SUFFIXES]
            if backend in {'acestep', 'yue'} and len(outputs) > 1:
                raise ConfigError('Vendor output contains multiple media files without a declared final selection')
            return outputs

    try:
        metadata = _grid_metadata(config, plan.suite.cases)
        result = execute_grid(
            plan.suite, points, output_root, render,
            should_cancel=lambda: bool(managed.stop_event.is_set()
                                       or managed.record.status in {'cancelled', 'stopped'}),
            compare_base=config.eval.compare_base, compare_base_once=reuse_base,
            base_identity=base_identity,
            binding={'backend': backend, 'model_variant': config.trainer.model_variant,
                     'base_policy': policy, 'checkpoint_attestation': 'not_performed'},
            on_event=_relay_events(managed, journal, points, metadata),
        )
        if reward_groups and not managed.stop_event.is_set():
            from arrietty.training.rewards import score_generated_audio

            for mapped, artifacts in reward_groups.values():
                score_generated_audio(mapped, artifacts)
    except BaseException as exc:
        try:
            journal.finish(error=exc)
        except BaseException as secondary:
            if callable(getattr(exc, 'add_note', None)):
                exc.add_note('Could not finish evaluation output journal: ' + str(secondary))
        raise
    journal.finish()
    return result


def execute_standalone_grid(managed: Any, config: RunConfig, generate: Callable[..., None]):
    preflight_grid(config)
    selected = _selected_adapter(config)
    if selected is None:
        raise ConfigError('Prompt Suite generation requires a selected checkpoint')
    point = _checkpoint(config, selected, config.eval.checkpoint_step, selected.name or 'selected')
    return execute_prompt_grid(managed, config, [point], generate)


def execute_checkpoint_grid(managed: Any, config: RunConfig, checkpoints: list[Path],
                            generate: Callable[..., None]):
    from arrietty.training.checkpoint_evaluation import _checkpoint_label, _checkpoint_number

    points = [_checkpoint(config, path, _checkpoint_number(path), _checkpoint_label(path, index))
              for index, path in enumerate(checkpoints, start=1)]
    return execute_prompt_grid(managed, config, points, generate)
