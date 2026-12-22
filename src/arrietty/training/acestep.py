from __future__ import annotations

import math
import os
from pathlib import Path, PureWindowsPath

from arrietty.acestep_paths import (
    acestep_effective_tensor_cache_root,
    validate_acestep_path_roots,
)
from arrietty.acestep_runner import build_preprocess_command, build_train_command, resolve_acestep_variant
from arrietty.config import RunConfig
from arrietty.training.acestep_cache import acestep_cache_requested
from arrietty.training.acestep_cache_protocol import create_host_request, inspect_current_handoff
from arrietty.training.runtime_io import emit_run_event, run_subprocess, write_json
from arrietty.training.runtime_prepare import build_dataset_json
from arrietty.training.runtime_state import ManagedRun


def _cancelled(managed: ManagedRun) -> bool:
    record = managed.record
    already = getattr(record, 'status', None) == 'cancelled'
    if not already and not managed.stop_event.is_set():
        return False
    record.status = 'cancelled'
    record.stage = 'cancelled'
    if not already:
        emit_run_event(managed, level='warning', kind='lifecycle', message='Run cancelled.')
    return True


def execute_acestep_training(managed: ManagedRun, config: RunConfig) -> None:
    if _cancelled(managed):
        return
    record = managed.record
    from arrietty.training.music_host import prepare_dataset

    config = prepare_dataset(config, record.output_dir)
    cache_requested = acestep_cache_requested(config)
    work_root = _data_root(managed, config, include_tensor_dir=not cache_requested)
    vendor_repo = _vendor_repo(config)

    record.stage = 'dataset'
    dataset_payload = build_dataset_json(config, record.dataset_json)
    sample_count = len(dataset_payload.get('samples', [])) if isinstance(dataset_payload, dict) else 0
    if sample_count and hasattr(record, 'latest_metrics'):
        record.latest_metrics['samples'] = sample_count
    write_json(record.output_dir / 'dataset.metadata.json', dataset_payload)
    emit_run_event(managed, level='info', kind='dataset', message='Built ACE-Step dataset JSON.', payload={'path': str(record.dataset_json)})
    if _cancelled(managed):
        return

    request = None
    if cache_requested:
        request = create_host_request(
            run_root=record.output_dir,
            cache_root=acestep_effective_tensor_cache_root(config.trainer.precompute_cache_dir, config.trainer.model_variant),
            dataset_json=record.dataset_json,
            audio_dir=config.dataset.audio_dir,
            checkpoint_dir=config.trainer.checkpoints_dir,
            variant=resolve_acestep_variant(config.trainer.model_variant),
            max_duration=config.dataset.max_duration,
            device=config.trainer.device,
            precision=config.trainer.precision,
            reuse=config.trainer.precompute_reuse,
            rebuild=config.trainer.precompute_rebuild,
        )
        record.tensor_dir = request.paths.cache_root
    work_root = _data_root(managed, config)
    if _cancelled(managed):
        return

    record.stage = 'preprocess'
    command = build_preprocess_command(
        config,
        run_dir=request.paths.run_root if request else record.output_dir,
        dataset_json=Path(request.preprocess.dataset_json) if request else record.dataset_json,
        tensor_dir=record.tensor_dir,
        handoff=request,
    )
    emit_run_event(managed, level='info', kind='launch', message='Launching preprocessing.', payload={'command': command})
    if _cancelled(managed):
        return
    run_subprocess(managed, command, cwd=work_root, env_root=vendor_repo)
    if _cancelled(managed):
        return

    if request is not None:
        inspection = inspect_current_handoff(request)
        if _cancelled(managed):
            return
        record.tensor_dir = inspection.output_dir
        emit_run_event(
            managed, level='info', kind='cache',
            message='Inspected current-run ACE-Step handoff bytes; tensor checks occur in training. This is not a cache hit.',
            payload={'path': str(inspection.output_dir), 'status': inspection.status},
        )
    if _cancelled(managed):
        return
    record.stage = 'train'
    if hasattr(record, 'latest_metrics') and hasattr(config.trainer, 'epochs'):
        epochs = max(1, int(config.trainer.epochs))
        record.latest_metrics['max_epochs'] = epochs
        if sample_count > 0:
            batch_size = max(1, int(config.trainer.batch_size))
            grad_accum = max(1, int(config.trainer.gradient_accumulation))
            batches_per_epoch = math.ceil(sample_count / batch_size)
            steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
            record.latest_metrics['steps_per_epoch'] = steps_per_epoch
            record.total_steps = steps_per_epoch * epochs
    command = build_train_command(
        config, run_dir=request.paths.run_root if request else record.output_dir,
        tensor_dir=record.tensor_dir, handoff=request,
    )
    emit_run_event(managed, level='info', kind='launch', message='Launching ACE-Step training.', payload={'command': command})
    if _cancelled(managed):
        return
    run_subprocess(managed, command, cwd=work_root, env_root=vendor_repo)
    if _cancelled(managed):
        return


def _data_root(
    managed: ManagedRun, config: RunConfig, *, include_tensor_dir: bool = True
) -> Path | PureWindowsPath:
    # Validate before dataset construction, then resolve the actual managed paths
    # to retain ACE-Step's common-ancestor cwd requirement at launch time.
    record = managed.record
    cache_requested = acestep_cache_requested(config)
    candidates: dict[str, str | os.PathLike[str] | None] = {
        "managed output directory": record.output_dir,
        "managed dataset JSON": record.dataset_json,
        "checkpoint directory": config.trainer.checkpoints_dir,
        "dataset manifest": getattr(config.dataset, "manifest_csv", None),
        "consumed audio directory": getattr(config.dataset, "audio_dir", None),
    }
    if cache_requested:
        candidates["effective tensor cache root"] = acestep_effective_tensor_cache_root(
            config.trainer.precompute_cache_dir, config.trainer.model_variant
        )
        if include_tensor_dir and record.tensor_dir is not None:
            candidates["managed tensor directory"] = record.tensor_dir
    elif include_tensor_dir and record.tensor_dir is not None:
        candidates["managed tensor directory"] = record.tensor_dir

    common_root = validate_acestep_path_roots(candidates)
    if isinstance(common_root, PureWindowsPath) and os.name != "nt":
        return common_root

    resolved = {
        name: Path(candidate).resolve()
        for name, candidate in candidates.items()
        if candidate is not None
    }
    return Path(validate_acestep_path_roots(resolved))


def _vendor_repo(config: RunConfig):
    if config.trainer.vendor_repo is None:
        raise ValueError("ACE-Step vendor_repo is required")
    return config.trainer.vendor_repo
