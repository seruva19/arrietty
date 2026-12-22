from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from arrietty.training import music_ar
from arrietty.transformers_compat import Adafactor, get_scheduler

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.songbloom_pos import with_songbloom_pos
from arrietty.data.manifest import validate_manifest
from arrietty.training.songbloom_generate import generate_songbloom  # noqa: F401 – re-exported for runtime_execute
from arrietty.training.block_swap import find_sequential_blocks
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.songbloom_cache import load_cached_songbloom_batch, materialize_songbloom_cache
from arrietty.training.songbloom_support import (
    SongBloomAudioDataset,
    bootstrap_songbloom_model,
    build_condition_tensors,
    build_latent_hash_sketch,
    collate_songbloom,
    pad_latents,
    pad_sketch,
    pad_waveforms,
    precision_dtype,
    save_adapter_checkpoint,
    ResumeState,
)


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


def _build_optimizer(config: RunConfig, trainable_params: list[torch.nn.Parameter]):
    optimizer_type = config.trainer.optimizer_type
    if optimizer_type == "adamw":
        return torch.optim.AdamW(
            trainable_params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
        )
    if optimizer_type == "adafactor":
        return Adafactor(
            trainable_params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    if optimizer_type == "adamw8bit":
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ConfigError("SongBloom optimizer adamw8bit requires bitsandbytes to be installed.") from exc
        return bnb.optim.AdamW8bit(
            trainable_params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
        )
    if optimizer_type == "prodigy":
        try:
            from prodigyopt import Prodigy as _Prodigy
        except ImportError:
            from arrietty.training.peft_native import ProdigyOptimizer as _Prodigy
        return _Prodigy(
            trainable_params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
        )
    raise ConfigError(f"Unsupported SongBloom optimizer_type: {optimizer_type}")


def _scheduler_name(name: str) -> str:
    if name == "cosine_restarts":
        return "cosine_with_restarts"
    return name

def train_songbloom_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for the songbloom backend.")

    return _train_songbloom_with_pos(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)


@with_songbloom_pos
def _train_songbloom_with_pos(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn,
) -> None:

    bootstrap = bootstrap_songbloom_model(config)
    device = torch.device(config.trainer.device)
    autocast_dtype = precision_dtype(config.trainer.precision)
    model = bootstrap.model
    diffusion = model.model.to(device)
    if config.trainer.gradient_checkpointing:
        # The bootstrap enables checkpointing on the two native stacks.
        diffusion._arrietty_gc_installed = True
    blocks = (*find_sequential_blocks(diffusion.ar_transformer), *find_sequential_blocks(diffusion.nar_dit))
    model.train()
    model.vae.eval()
    for param in model.vae.parameters():
        param.requires_grad = False

    with optimize_loaded_model(diffusion, config, device=device, log_event=log_event, blocks=blocks):
        manifest = validate_manifest(config.dataset.manifest_csv)
        train_examples = [example for example in manifest.examples if example.split == "train"]
        if not train_examples:
            raise ConfigError("Manifest has no train split examples for SongBloom.")
        from functools import partial

        reviews = music_ar.records(config)
        if reviews:
            train_examples = music_ar.from_manifest(reviews, train_examples, lambda row: row.audio_path)
        dataset = SongBloomAudioDataset(train_examples, config, bootstrap.sample_rate)
        loader = DataLoader(
            music_ar.ReviewDataset(dataset, reviews) if reviews else dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=partial(music_ar.collate, collator=collate_songbloom) if reviews else collate_songbloom,
        )
        if len(loader) == 0:
            raise ConfigError("SongBloom dataloader is empty.")

        cache_paths: dict[str, Path] | None = None
        if config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings:
            model.vae.to(device)
            cache_paths = materialize_songbloom_cache(
                dataset,
                model=model,
                config=config,
                sample_rate=bootstrap.sample_rate,
                device=device,
                block_size=int(bootstrap.cfg.model.block_size),
                num_pitch=int(bootstrap.cfg.model.num_pitch),
                lyric_processor_key=bootstrap.lyric_processor_key,
                log_event=log_event,
            )
            if config.trainer.offload_after_precompute:
                model.vae.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                log_event("info", "precompute", "Offloaded SongBloom VAE after cache materialization.", None)
        else:
            model.vae.to(device)

        trainable_params = [param for param in model.parameters() if param.requires_grad]
        optimizer = (music_ar.optimizer(diffusion, config) if music_ar.enabled(config)
                     else _build_optimizer(config, trainable_params))
        preferences = music_ar.Preferences(config, diffusion)
        average = music_ar.Average(diffusion, config, optimizer, config.trainer.resume_from, preferences=preferences)
        updates_per_epoch = math.ceil(len(loader) / max(config.trainer.gradient_accumulation, 1))
        total_steps = max(config.trainer.epochs * updates_per_epoch, 1)
        scheduler = get_scheduler(
            _scheduler_name(config.trainer.scheduler_type),
            optimizer=optimizer,
            num_warmup_steps=config.trainer.warmup_steps,
            num_training_steps=total_steps,
        )

        # Restore optimizer and scheduler state AFTER they are constructed so that
        # momentum buffers and LR schedule position are correct from the first step.
        resume_state: ResumeState | None = bootstrap.resume_state
        start_epoch = 0
        global_step = 0
        if resume_state is not None:
            optimizer.load_state_dict(resume_state.optimizer_state)
            scheduler.load_state_dict(resume_state.scheduler_state)
            start_epoch = resume_state.start_epoch
            global_step = resume_state.global_step

        total_trainable = sum(parameter.numel() for parameter in trainable_params)
        log_event(
            "info",
            "model",
            "Initialized SongBloom LoRA training.",
            {
                "backend": config.trainer.backend,
                "variant": config.trainer.model_variant,
                "train_examples": len(train_examples),
                "trainable_parameters": total_trainable,
                "resume_from": config.trainer.resume_from or None,
                "start_epoch": start_epoch,
                "start_global_step": global_step,
            },
        )

        optimizer.zero_grad(set_to_none=True)
        metrics: dict[str, Any] = {"samples": len(train_examples)}
        save_every = max(config.trainer.save_every, 1)
        grad_accum = max(config.trainer.gradient_accumulation, 1)
        scaler = torch.cuda.amp.GradScaler(enabled=autocast_dtype == torch.float16 and device.type == "cuda")

        for epoch in range(start_epoch, config.trainer.epochs):
            epoch_loss_total = 0.0
            epoch_batches = 0
            for batch_index, batch in enumerate(loader):
                if reviews:
                    records, batch = batch
                if cache_paths is not None:
                    x_latent, x_len, x_sketch, condition_tensors = load_cached_songbloom_batch(
                        batch["example_ids"], cache_paths, device=device, eos_token_id=model.model.eos_token_id
                    )
                    valid_indices = list(range(len(batch["example_ids"])))
                    if condition_tensors is None:
                        condition_tensors = build_condition_tensors(
                            model,
                            prompts=[batch["prompts"][index].to(device=device) for index in valid_indices],
                            lyrics=[batch["lyrics"][index] for index in valid_indices],
                            lyric_processor_key=bootstrap.lyric_processor_key,
                            sample_rate=bootstrap.sample_rate,
                            device=device,
                        )
                else:
                    wave_batch, wave_lengths = pad_waveforms(batch["waveforms"])
                    prompt_batch, _ = pad_waveforms(batch["prompts"])
                    wave_batch = wave_batch.to(device=device)
                    prompt_batch = prompt_batch.to(device=device)
                    wave_lengths = wave_lengths.to(device=device)
                    with torch.no_grad():
                        latents = model.vae.encode(wave_batch.float())
                    latent_lengths = torch.floor(wave_lengths.float() * float(model.vae.frame_rate) / float(bootstrap.sample_rate)).long()
                    latent_lengths = torch.clamp(latent_lengths, max=latents.shape[-1])
                    latent_lengths = (latent_lengths // int(bootstrap.cfg.model.block_size)) * int(bootstrap.cfg.model.block_size)
                    valid_indices = [index for index, value in enumerate(latent_lengths.tolist()) if value > 0]
                    if reviews and len(valid_indices) != len(batch["example_ids"]):
                        raise ConfigError("Reviewed clip is shorter than one SongBloom block")
                    if not valid_indices:
                        log_event("warning", "dataset", "Skipped batch because all clips were shorter than one SongBloom block.", None)
                        continue
                    latent_slices = [latents[index, :, : int(latent_lengths[index])].contiguous() for index in valid_indices]
                    latent_lengths = latent_lengths[valid_indices]
                    prompts = [prompt_batch[index, :, : batch["prompts"][index].shape[-1]].detach() for index in valid_indices]
                    lyrics = [batch["lyrics"][index] for index in valid_indices]
                    x_latent, x_len = pad_latents(latent_slices, latent_lengths)
                    sketches = build_latent_hash_sketch(
                        x_latent,
                        vocab_size=int(bootstrap.cfg.model.num_pitch),
                        seed=config.songbloom.sketch_seed,
                        lengths=x_len,
                    )
                    x_sketch = pad_sketch(sketches, eos_token_id=model.model.eos_token_id)
                    condition_tensors = build_condition_tensors(
                        model,
                        prompts=prompts,
                        lyrics=lyrics,
                        lyric_processor_key=bootstrap.lyric_processor_key,
                        sample_rate=bootstrap.sample_rate,
                        device=device,
                    )

                with torch.cuda.amp.autocast(enabled=autocast_dtype is not None and device.type == "cuda", dtype=autocast_dtype):
                    if reviews:
                        def predict():
                            output = diffusion(x_sketch, x_latent, x_len, condition_tensors)
                            targets = output.ar_target.reshape(len(x_len), -1)
                            logits = output.ar_logit.reshape(*targets.shape, -1)
                            return [music_ar.token_logps(x, y, y != diffusion.special_token_id)
                                    for x, y in zip(logits, targets)]

                        loss = preferences.batch(records, predict)
                    else:
                        output = model.model(x_sketch, x_latent, x_len, condition_tensors)
                        ar_loss = F.cross_entropy(
                            output.ar_logit.reshape(-1, output.ar_logit.shape[-1]),
                            output.ar_target.reshape(-1),
                            ignore_index=model.model.special_token_id,
                        )
                        nar_loss = F.mse_loss(output.nar_pred.float(), output.nar_target.float())
                        loss = config.songbloom.ar_loss_weight * ar_loss + config.songbloom.nar_loss_weight * nar_loss
                    scaled_loss = loss / grad_accum

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                epoch_loss_total += float(loss.detach().cpu())
                epoch_batches += 1

                should_step = (batch_index + 1) % grad_accum == 0 or batch_index == len(loader) - 1
                if not should_step:
                    continue

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable_params, config.trainer.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                metrics = {
                    "loss": round(float(loss.detach().cpu()), 6),
                    **({"preference_loss": float(loss.detach())} if reviews else {
                        "ar_loss": round(float(ar_loss.detach().cpu()), 6),
                        "nar_loss": round(float(nar_loss.detach().cpu()), 6),
                    }),
                    "lr": float(scheduler.get_last_lr()[0]),
                    "epoch": epoch + 1,
                    "samples": len(train_examples),
                    "backend": "songbloom",
                }
                update_metrics(global_step, total_steps, metrics)
                if global_step % max(config.trainer.log_every, 1) == 0 or global_step == 1:
                    log_event(
                        "info",
                        "step",
                        f"Step {global_step}, preference loss: {metrics['loss']:.6f}" if reviews else
                        f"Step {global_step}, Loss: {metrics['loss']:.6f}, AR: {metrics['ar_loss']:.6f}, NAR: {metrics['nar_loss']:.6f}",
                        metrics,
                    )

            mean_epoch_loss = epoch_loss_total / max(epoch_batches, 1)
            log_event(
                "info",
                "epoch",
                f"Epoch {epoch + 1}/{config.trainer.epochs} complete. mean_loss={mean_epoch_loss:.6f}",
                {"epoch": epoch + 1, "mean_loss": mean_epoch_loss},
            )
            if (epoch + 1) % save_every == 0 or epoch + 1 == config.trainer.epochs:
                checkpoint_dir = save_adapter_checkpoint(
                    run_dir,
                    model=model,
                    epoch=epoch + 1,
                    global_step=global_step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    metrics=metrics,
                )
                average.checkpoint(checkpoint_dir)
                log_event("info", "checkpoint", f"Checkpoint saved at epoch {epoch + 1}: {checkpoint_dir}", {"path": str(checkpoint_dir)})

        final_dir = run_dir / "final_adapter"
        final_dir.mkdir(parents=True, exist_ok=True)
        average.checkpoint(final_dir, final=True)
        music_ar.save(diffusion, final_dir)
        (run_dir / "songbloom.training.json").write_text(
            json.dumps(
                {
                    "backend": "songbloom",
                    "variant": config.trainer.model_variant,
                    "global_step": global_step,
                    "metrics": metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log_event("info", "complete", "SongBloom training complete.", {"final_adapter": str(final_dir)})
