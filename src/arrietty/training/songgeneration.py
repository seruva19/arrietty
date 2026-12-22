from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
from torch.utils.data import DataLoader
from arrietty.training import music_ar
from arrietty.transformers_compat import (
    get_scheduler,
    install_sequence_summary_compat,
    install_songgeneration_llama_compat,
)

from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training.songgeneration_generate import generate_songgeneration  # noqa: F401
from arrietty.training.block_swap import find_sequential_blocks
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.precompute_store import PrecomputeStore, source_signature


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


from arrietty.training.songgeneration_support import (
    SongGenerationDataset, SongGenerationPromptEncoder, _build_demucs_separator, _collate, _encode_3stream,
    _load_audio, _optimizer, _precision_dtype,
    _read_rows, _register_omega_resolvers, _save_adapters,
    _scheduler_name,
)
from arrietty.training.songgeneration_source import songgeneration_source_workspace
from arrietty.runtime_capabilities import enable_gradient_checkpointing


def train_songgeneration_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Run training inside an owned, verified source-and-assets workspace."""
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for SongGeneration.")
    with songgeneration_source_workspace(vendor_repo, config.trainer.checkpoints_dir) as workspace:
        _train_songgeneration_lora_impl(
            config, vendor_repo=workspace, run_dir=run_dir,
            log_event=log_event, update_metrics=update_metrics,
        )


def _train_songgeneration_lora_impl(
    config: RunConfig,
    *,
    vendor_repo: Path | None = None,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    vendor_repo = vendor_repo or config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for SongGeneration.")
    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="songgeneration")
    config_path = variant_dir / "config.yaml"
    model_path = variant_dir / "model.pt"
    if not config_path.is_file() or not model_path.is_file():
        raise ConfigError(f"SongGeneration checkpoint is incomplete: {variant_dir}")

    from functools import partial
    from arrietty.training.songgeneration_support import SongGenerationRow

    reviews = music_ar.records(config)
    rows = music_ar.candidates(reviews, lambda path, rec, key: SongGenerationRow(
        key, path, rec.lyrics or rec.prompt, rec.prompt, None, "",
    )) if reviews else _read_rows(config)
    dataset = SongGenerationDataset(rows, max_duration_sec=config.dataset.max_duration)
    loader = DataLoader(
        music_ar.ReviewDataset(dataset, reviews) if reviews else dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        num_workers=config.trainer.num_workers,
        collate_fn=partial(music_ar.collate, collator=_collate) if reviews else _collate,
    )
    if len(loader) == 0:
        raise ConfigError("SongGeneration dataloader is empty.")

    _register_omega_resolvers()
    install_sequence_summary_compat()
    from omegaconf import OmegaConf
    from codeclm.models import builders
    install_songgeneration_llama_compat()

    cfg = OmegaConf.load(config_path)
    cfg.mode = "inference"
    # Select the eager attention path.
    cfg.lm.use_flash_attn_2 = False
    version = "v2" if "v2" in config.trainer.model_variant else "v1"
    device = config.trainer.device
    audio_tokenizer = builders.get_audio_tokenizer_model(cfg.audio_tokenizer_checkpoint, cfg)
    if audio_tokenizer is None:
        raise ConfigError("SongGeneration audio tokenizer could not be created from checkpoint config.")
    audio_tokenizer = audio_tokenizer.eval().to(device)

    # The LM jointly models 3 audio streams (mixed, vocal, bgm => code_depth=3). Training
    # targets therefore require all three token streams. The vocal/bgm streams come from a
    # separate tokenizer fed Demucs-separated audio. The model objective requires all three
    # target token streams to match code_depth=3.
    if "audio_tokenizer_checkpoint_sep" not in cfg:
        raise ConfigError(
            "SongGeneration config has no audio_tokenizer_checkpoint_sep; the 3-stream "
            "training target cannot be built."
        )
    seperate_tokenizer = builders.get_audio_tokenizer_model(cfg.audio_tokenizer_checkpoint_sep, cfg)
    if seperate_tokenizer is None:
        raise ConfigError("SongGeneration separate tokenizer could not be created from checkpoint config.")
    seperate_tokenizer = seperate_tokenizer.eval().to(device)
    demucs = _build_demucs_separator(vendor_repo, device)
    # Cache each clip's [3, T] target tokens for reuse across epochs.
    code_cache: dict[str, torch.Tensor] = {}
    precompute_store = PrecomputeStore(config, "songgeneration")
    sample_rate = int(getattr(cfg, "sample_rate", 48000))
    prompt_encoder = SongGenerationPromptEncoder(
        config,
        vendor_repo=vendor_repo,
        audio_tokenizer=audio_tokenizer,
        seperate_tokenizer=seperate_tokenizer,
        demucs=demucs,
        device=device,
        sample_rate=sample_rate,
    )
    if config.trainer.precompute_vae_latents:
        log_event(
            "info",
            "precompute",
            "Encoding SongGeneration codec targets before loading the language model.",
            {"examples": len(rows)},
        )
        for index, row in enumerate(rows, start=1):
            key = str(row.audio_path)
            reused = key in code_cache
            if key not in code_cache:
                payload, reused = precompute_store.get(
                    {"audio": source_signature(row.audio_path), "sample_rate": sample_rate, "max_duration": config.dataset.max_duration},
                    lambda: {"codes": _encode_3stream(
                        mixed_48k=_load_audio(row.audio_path, sample_rate=sample_rate, max_duration_sec=config.dataset.max_duration),
                        audio_tokenizer=audio_tokenizer, seperate_tokenizer=seperate_tokenizer, demucs=demucs, device=device,
                    ).cpu()},
                )
                code_cache[key] = payload["codes"]
            log_event(
                "info",
                "precompute",
                f"Encoded SongGeneration target {index}/{len(rows)}.",
                {"completed": index, "total": len(rows), "reused": reused},
            )
        prompt_encoder.warm(rows)
        if config.trainer.offload_after_precompute:
            audio_tokenizer.to("cpu")
            seperate_tokenizer.to("cpu")
            demucs.to("cpu")
            prompt_encoder.audio_tokenizer = None
            prompt_encoder.seperate_tokenizer = None
            prompt_encoder.demucs = None
            del audio_tokenizer, seperate_tokenizer, demucs
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            log_event(
                "info",
                "precompute",
                "Offloaded SongGeneration codec and separation models before LM loading.",
                {"cached_examples": len(code_cache)},
            )

    dtype = _precision_dtype(config.trainer.precision)
    target_dtype = dtype or torch.float32
    prev_default_dtype = torch.get_default_dtype()
    try:
        if target_dtype in (torch.float16, torch.bfloat16, torch.float32):
            torch.set_default_dtype(target_dtype)
        lm = builders.get_lm_model(cfg, version=version).to(dtype=target_dtype)
    finally:
        torch.set_default_dtype(prev_default_dtype)
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    lm_state_dict = {key.replace("audiolm.", ""): value for key, value in checkpoint.items() if key.startswith("audiolm.")}
    del checkpoint
    lm.load_state_dict(lm_state_dict, strict=False)
    del lm_state_dict
    gc.collect()

    target_modules = config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
    if music_ar.enabled(config):
        targets = [name for name, layer in lm.named_modules()
                   if name.startswith(("transformer.", "transformer2.")) and isinstance(layer, torch.nn.Linear)
                   and any(name.endswith(target) for target in target_modules)]
        if not targets:
            raise ConfigError("No matching SongGeneration transformer projections")
        music_ar.inject(lm, config, targets)
    else:
        lora_cfg = LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            bias=config.lora.bias,
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        lm.transformer = get_peft_model(lm.transformer, lora_cfg)
        lm.transformer2 = get_peft_model(lm.transformer2, lora_cfg)

        # Freeze every parameter except LoRA so the saved adapters contain the complete trainable
        # update applied by this run.
        for name, parameter in lm.named_parameters():
            parameter.requires_grad = "lora_" in name
    lm = lm.to(config.trainer.device)

    # Load adapter weights and saved progress metadata; optimizer and scheduler start fresh.
    start_epoch = 0
    global_step = 0
    if config.trainer.resume_from is not None:
        resume_path = config.trainer.resume_from
        if not resume_path.is_dir():
            raise ConfigError(f"SongGeneration resume_from must be a checkpoint directory: {resume_path}")
        if music_ar.enabled(config):
            music_ar.resume(lm, resume_path)
        else:
            transformer_adapter_dir = resume_path / "transformer"
            transformer2_adapter_dir = resume_path / "transformer2"
            if not transformer_adapter_dir.is_dir() or not transformer2_adapter_dir.is_dir():
                raise ConfigError(
                    f"SongGeneration resume_from checkpoint is missing adapter sub-directories "
                    f"(expected transformer/ and transformer2/ inside {resume_path})"
                )
            t1_weights = load_peft_weights(str(transformer_adapter_dir), device="cpu")
            set_peft_model_state_dict(lm.transformer, t1_weights)
            t2_weights = load_peft_weights(str(transformer2_adapter_dir), device="cpu")
            set_peft_model_state_dict(lm.transformer2, t2_weights)
        metrics_path = resume_path / "metrics.json"
        if metrics_path.is_file():
            _resume_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            start_epoch = int(_resume_metrics.get("epoch", 0))
            # global_step stored in checkpoint name (step-NNNNNN); fall back to deriving
            # from epoch if the metrics file has it.
            global_step = int(_resume_metrics.get("global_step", 0))
        log_event(
            "info",
            "resume",
            f"Resumed SongGeneration LoRA from {resume_path}.",
            {"start_epoch": start_epoch, "global_step": global_step},
        )

    if config.trainer.gradient_checkpointing:
        lm._arrietty_gc_installed = all([
            enable_gradient_checkpointing(transformer) for transformer in (lm.transformer, lm.transformer2)
        ])
    blocks = (*find_sequential_blocks(lm.transformer), *find_sequential_blocks(lm.transformer2))
    lm.train()

    with optimize_loaded_model(lm, config, device=config.trainer.device, log_event=log_event, blocks=blocks):
        trainable_params = [parameter for parameter in lm.parameters() if parameter.requires_grad]
        optimizer = music_ar.optimizer(lm, config) if music_ar.enabled(config) else _optimizer(config, trainable_params)
        preferences = music_ar.Preferences(config, lm)
        average = music_ar.Average(lm, config, optimizer, config.trainer.resume_from, preferences=preferences)
        grad_accum = max(config.trainer.gradient_accumulation, 1)
        # total_steps counts optimizer steps (not raw batches) so the LR schedule is correct.
        updates_per_epoch = math.ceil(max(len(loader), 1) / grad_accum)
        total_steps = max(config.trainer.epochs * updates_per_epoch, 1)
        scheduler = get_scheduler(
            _scheduler_name(config.trainer.scheduler_type),
            optimizer=optimizer,
            num_warmup_steps=config.trainer.warmup_steps,
            num_training_steps=total_steps,
        )
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16 and str(config.trainer.device).startswith("cuda"))

        log_event(
            "info",
            "model",
            "Initialized SongGeneration LoRA training.",
            {
                "variant": config.trainer.model_variant,
                "examples": len(rows),
                "trainable_parameters": sum(parameter.numel() for parameter in trainable_params),
            },
        )
        optimizer.zero_grad(set_to_none=True)
        metrics: dict[str, Any] = {"samples": len(rows)}

        for epoch in range(start_epoch, config.trainer.epochs):
            epoch_loss = 0.0
            for batch_index, batch in enumerate(loader):
                if reviews:
                    records, batch = batch
                # Build [B, 3, T] target tokens (mixed, vocal, bgm), caching each clip by path.
                per_clip: list[torch.Tensor] = []
                for path in batch["audio_paths"]:
                    key = str(path)
                    cached = code_cache.get(key)
                    if cached is None:
                        if config.trainer.precompute_vae_latents and config.trainer.offload_after_precompute:
                            raise ConfigError(f"SongGeneration precompute cache missed training clip: {path}")
                        mixed = _load_audio(path, sample_rate=sample_rate, max_duration_sec=config.dataset.max_duration)
                        cached = _encode_3stream(
                            mixed_48k=mixed,
                            audio_tokenizer=audio_tokenizer,
                            seperate_tokenizer=seperate_tokenizer,
                            demucs=demucs,
                            device=device,
                        )  # [3, Ti] on CPU
                        code_cache[key] = cached
                    per_clip.append(cached)

                lengths = [c.shape[-1] for c in per_clip]
                max_t = max(lengths)
                # Pad shorter clips with the pad sentinel (16385); a length mask excludes those
                # frames from the loss so padding never contributes gradients.
                codes = torch.stack(
                    [F.pad(c, (0, max_t - c.shape[-1]), value=16385) for c in per_clip], dim=0
                ).to(device)  # [B, 3, T]
                length_mask = torch.zeros((codes.shape[0], codes.shape[1], max_t), dtype=torch.bool, device=device)
                for b, n in enumerate(lengths):
                    length_mask[b, :, :n] = True

                prompt_tokens = prompt_encoder.batch(batch).to(device)
                condition_tensors = lm.prepare_condition_tensors(
                    batch_size=codes.shape[0],
                    text=batch["lyrics"],
                    descriptions=batch["descriptions"],
                    audio_qt_emb=prompt_tokens,
                )

                with torch.cuda.amp.autocast(enabled=dtype is not None and str(config.trainer.device).startswith("cuda"), dtype=dtype):
                    if reviews:
                        def predict():
                            output = lm.compute_predictions(codes.long(), condition_tensors)
                            mask = output.mask.bool() & length_mask
                            return [music_ar.token_logps(x, y, m) for x, y, m in zip(output.logits, codes, mask)]

                        loss = preferences.batch(records, predict)
                    else:
                        output = lm.compute_predictions(codes.long(), condition_tensors)
                        # Combine the pattern-validity mask with the per-clip length mask so loss is
                        # computed only over real, non-padded frames across all 3 codebooks.
                        valid_mask = output.mask.bool() & length_mask
                        masked_logits = output.logits[valid_mask]
                        masked_targets = codes.long()[valid_mask]
                        loss = F.cross_entropy(masked_logits, masked_targets)
                    # Divide by grad_accum so accumulated gradients equal the mean over the window.
                    # At grad_accum=1 this is a no-op.
                    scaled_loss = loss / grad_accum

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                epoch_loss += float(loss.detach().cpu())

                # Step the optimizer every grad_accum batches, or at the end of the epoch.
                # With grad_accum=1, step after each batch.
                should_step = (batch_index + 1) % grad_accum == 0 or batch_index == len(loader) - 1
                if not should_step:
                    continue

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, config.trainer.max_grad_norm)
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
                    "lr": float(scheduler.get_last_lr()[0]),
                    "epoch": epoch + 1,
                    "backend": "songgeneration",
                    "samples": len(rows),
                }
                update_metrics(global_step, total_steps, metrics)
                if global_step % max(config.trainer.log_every, 1) == 0 or global_step == 1:
                    log_event("info", "step", f"Step {global_step}, Loss: {metrics['loss']:.6f}", metrics)

            mean_loss = epoch_loss / max(len(loader), 1)
            log_event("info", "epoch", f"Epoch {epoch + 1}/{config.trainer.epochs} complete. mean_loss={mean_loss:.6f}", {"epoch": epoch + 1, "mean_loss": mean_loss})
            if (epoch + 1) % max(config.trainer.save_every, 1) == 0 or epoch + 1 == config.trainer.epochs:
                checkpoint_dir = _save_adapters(run_dir, lm=lm, step=global_step, metrics={"epoch": epoch + 1, "mean_loss": mean_loss, "global_step": global_step})
                average.checkpoint(checkpoint_dir)
                log_event("info", "checkpoint", f"Checkpoint saved at epoch {epoch + 1}: {checkpoint_dir}", {"path": str(checkpoint_dir)})

        final_dir = run_dir / "final_adapter"
        final_dir.mkdir(parents=True, exist_ok=True)
        average.checkpoint(final_dir, final=True)
        if music_ar.enabled(config):
            music_ar.save(lm, final_dir)
        else:
            lm.transformer.save_pretrained(str(final_dir / "transformer"))
            lm.transformer2.save_pretrained(str(final_dir / "transformer2"))
        (run_dir / "songgeneration.training.json").write_text(
            json.dumps(
                {
                    "backend": "songgeneration",
                    "variant": config.trainer.model_variant,
                    "examples": len(rows),
                    "epochs": config.trainer.epochs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
