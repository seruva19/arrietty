from __future__ import annotations

import csv
import math
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

from arrietty.block_swap_config import block_swap_requested
from arrietty.config import ConfigError, RunConfig
from arrietty.training.block_swap import find_sequential_blocks
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.stable_audio_open_cache import build_stable_audio_open_cache
from arrietty.training.stable_audio_open_runtime import load_base_model, source_context, training_config

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_stable_audio_open_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    from arrietty.training.music_host import prepare_dataset

    config = prepare_dataset(config, run_dir)
    data_dir = _materialize_dataset(config, run_dir)
    model, base_config = load_base_model(config)
    assert config.trainer.vendor_repo is not None
    with source_context(config.trainer.vendor_repo):
        from stable_audio_tools.data.dataset import LocalDatasetConfig, SampleDataset, collation_fn
        from stable_audio_tools.training import create_training_wrapper_from_config
        dataset = SampleDataset(
            [LocalDatasetConfig(id="train", path=str(data_dir), custom_metadata_fn=_caption_metadata)],
            sample_rate=base_config["sample_rate"], sample_size=base_config["sample_size"],
            random_crop=True, force_channels="stereo", pad=True,
        )
        wrapper = create_training_wrapper_from_config(training_config(config, base_config), model)
    device = torch.device(config.trainer.device)
    with ExitStack() as stack:
        def start_optimization():
            session = stack.enter_context(optimize_loaded_model(
                wrapper.diffusion, config, device=device, log_event=log_event,
                blocks=find_sequential_blocks(wrapper.diffusion.model),
            ))
            if session.block_swap is not None or getattr(wrapper.diffusion, "_arrietty_gc_installed", False):
                transformer = wrapper.diffusion.model.model.transformer

                def skip_native_checkpoint(_module, args, kwargs):
                    return args, {**kwargs, "use_checkpointing": False}

                stack.callback(transformer.register_forward_pre_hook(skip_native_checkpoint, with_kwargs=True).remove)
            return session

        swap = block_swap_requested(config)
        if not swap:
            start_optimization()
        _fit_wrapper(
            config, run_dir, log_event, update_metrics, device, dataset, wrapper, collation_fn,
            start_optimization if swap else None,
        )
    final = run_dir / "final_adapter"; final.mkdir(parents=True, exist_ok=True)
    wrapper.export_lora_safetensors(str(final / "adapter_model.safetensors"))
    log_event("info", "complete", "Stable Audio Open LoRA training completed.", {"adapter": str(final)})


def _fit_wrapper(config, run_dir, log_event, update_metrics, device, dataset, wrapper, collation_fn, start_optimization):
    import pytorch_lightning as pl
    import torch

    cached = build_stable_audio_open_cache(config, dataset, wrapper, device)
    training_dataset, cache_hits = cached if cached is not None else (dataset, 0)
    workers = 0 if cached is not None else max(1, config.trainer.num_workers)
    loader = torch.utils.data.DataLoader(
        training_dataset, batch_size=config.trainer.batch_size, shuffle=True,
        num_workers=workers, persistent_workers=workers > 0,
        pin_memory=True, drop_last=False, collate_fn=collation_fn,
    )
    if cached is not None:
        log_event("info", "precompute", f"Prepared {len(training_dataset)} Stable Audio Open cache entries.", {"hits": cache_hits})
    total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size))
    callback = _AdapterExportCallback(config, run_dir, total, update_metrics, start_optimization)
    precision = "32-true" if config.trainer.precision == "fp32" else ("bf16-mixed" if config.trainer.precision == "bf16" else "16-mixed")
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else 1
    trainer = pl.Trainer(
        accelerator="gpu" if device.type == "cuda" else "cpu", devices=devices, max_epochs=config.trainer.epochs,
        precision=precision, accumulate_grad_batches=config.trainer.gradient_accumulation,
        gradient_clip_val=config.trainer.max_grad_norm, logger=False, enable_progress_bar=False,
        callbacks=[callback], enable_checkpointing=False, log_every_n_steps=config.trainer.log_every,
    )
    trainer.fit(wrapper, loader)


def generate_stable_audio_open(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    model, model_config = load_base_model(config)
    adapter = config.eval.adapter_path
    if adapter is not None and adapter.is_dir():
        adapter = next(iter(sorted(adapter.glob("*.safetensors"))), adapter / "adapter.safetensors")
    assert config.trainer.vendor_repo is not None
    with source_context(config.trainer.vendor_repo):
        from stable_audio_tools.inference.generation import generate_diffusion_cond
        if adapter is not None:
            from stable_audio_tools.models.lora.loader import load_and_apply_loras
            load_and_apply_loras(model, [str(adapter)], model_config["model_type"])
        device = torch.device(config.trainer.device); model.to(device).eval()
        duration = config.stable_audio_open.duration_seconds
        conditioning = [{"prompt": config.eval.style_prompt or "instrumental music", "seconds_start": 0, "seconds_total": duration}]
        model.model.requires_grad_(False)
        with optimize_loaded_model(model.model, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
            audio = generate_diffusion_cond(
                model, steps=config.stable_audio_open.inference_steps, cfg_scale=config.stable_audio_open.guidance_scale,
                conditioning=conditioning, sample_size=min(model_config["sample_size"], int(duration * model_config["sample_rate"])),
                seed=config.eval.seed, device=str(device), sampler_type=config.stable_audio_open.sampler_type,
                sigma_min=config.stable_audio_open.sigma_min, sigma_max=config.stable_audio_open.sigma_max,
            )
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / "stable-audio-open.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    from arrietty.training.runtime_io import save_audio_tensor

    waveform = audio[0].detach().float().cpu().clamp(-1, 1)
    save_audio_tensor(output, waveform, int(model_config["sample_rate"]))
    log_event("info", "sample", "Stable Audio Open audio generated.", {"path": str(output)})
    update_metrics(1, 1, {"output": str(output)})


class _AdapterExportCallback:
    def __new__(
        cls, config: RunConfig, run_dir: Path, total: int, update_metrics: MetricFn,
        start_optimization: Callable[[], Any] | None = None,
    ):
        import pytorch_lightning as pl

        class Callback(pl.Callback):
            def __init__(self) -> None:
                self._last_loss: float | None = None

            def on_fit_start(self, trainer: Any, module: Any) -> None:
                # Lightning has already moved the wrapper to its accelerator.
                if start_optimization is not None:
                    start_optimization()

            def on_train_batch_end(
                self, trainer: Any, module: Any, outputs: Any, batch: Any, batch_idx: int,
            ) -> None:
                value = outputs.get("loss") if isinstance(outputs, dict) else outputs
                if value is None:
                    return
                if hasattr(value, "detach"):
                    value = value.detach().float().cpu().item()
                loss = float(value)
                if not math.isfinite(loss):
                    raise RuntimeError(f"Stable Audio Open produced a non-finite training loss: {loss}")
                self._last_loss = loss

            def on_train_epoch_end(self, trainer: Any, module: Any) -> None:
                epoch = trainer.current_epoch + 1
                if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                    target = run_dir / "checkpoints" / f"epoch-{epoch:04d}"
                    target.mkdir(parents=True, exist_ok=True)
                    module.export_lora_safetensors(str(target / "adapter_model.safetensors"))
                if self._last_loss is None:
                    raise RuntimeError("Stable Audio Open completed an epoch without a reported training loss")
                loss = self._last_loss
                update_metrics(min(total, trainer.global_step), total, {"loss": loss, "epoch": float(epoch)})
                self._last_loss = None
        return Callback()


def _caption_metadata(info: dict[str, Any], _audio: Any) -> dict[str, Any]:
    caption = Path(info["path"]).with_suffix(".txt")
    return {"prompt": caption.read_text(encoding="utf-8"), "seconds_start": 0, "seconds_total": float(info.get("seconds_total", 47))}


def _materialize_dataset(config: RunConfig, run_dir: Path) -> Path:
    manifest = config.dataset.manifest_csv; assert manifest is not None
    from arrietty.training.music_host import training_directory

    target = training_directory(run_dir, "stable_audio_open")
    count = 0
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), 1):
            if (row.get("split") or "").strip() not in ("", "train"):
                continue
            raw = str(row.get("audio_path") or "").strip(); caption = str(row.get(config.stable_audio_open.caption_column) or "").strip()
            source = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not source.is_file() or not caption:
                raise ConfigError(f"Stable Audio Open row {index} needs audio and caption")
            destination = target / f"{index:08d}{source.suffix.lower()}"
            shutil.copy2(source, destination)
            destination.with_suffix(".txt").write_text(caption, encoding="utf-8"); count += 1
    if not count: raise ConfigError("Stable Audio Open manifest is empty")
    return target
