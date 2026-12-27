"""Training primitives for the pinned Jukebox 1b_lyrics level-2 prior."""

from __future__ import annotations

import wave
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch import nn

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config_base import ConfigError
from arrietty.training.jukebox_lora import ARCHITECTURE


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


def jukebox_prior_loss(
    model: nn.Module,
    codes: torch.Tensor,
    conditioning: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the native top-prior objective from exact cached VQ codes."""
    if codes.dtype != torch.long or codes.ndim != 2:
        raise ConfigError("Jukebox prior loss expects int64 codes [batch, time]")
    if conditioning.dtype != torch.long or conditioning.ndim != 2:
        raise ConfigError("Jukebox prior loss expects int64 conditioning [batch, labels]")
    if codes.shape[0] != conditioning.shape[0]:
        raise ConfigError("Jukebox codes and conditioning batch sizes differ")
    if int(codes.min()) < 0 or int(codes.max()) >= ARCHITECTURE.music_vocabulary:
        raise ConfigError("Jukebox level-2 codes are outside the 2048-entry vocabulary")
    loss, metrics = model.z_forward(z=codes, z_conds=[], y=conditioning, fp16=False)
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise RuntimeError("Jukebox prior returned a non-scalar loss")
    return loss, metrics


def train_cached_batches(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device | str,
    gradient_accumulation: int = 1,
    max_grad_norm: float = 1.0,
) -> list[float]:
    """Run one deterministic pass over cached top-level tokens.

    Model construction and release-checkpoint loading stay outside this helper so
    callers cannot accidentally bypass ``verify_jukebox_assets``.
    """
    if gradient_accumulation <= 0:
        raise ValueError("gradient_accumulation must be positive")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError("Jukebox model has no trainable LoRA parameters")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    pending = 0
    for batch in batches:
        codes = batch["codes"].to(device=device, dtype=torch.long)
        conditioning = batch["conditioning"].to(device=device, dtype=torch.long)
        loss, _metrics = jukebox_prior_loss(model, codes, conditioning)
        (loss / gradient_accumulation).backward()
        losses.append(float(loss.detach()))
        pending += 1
        if pending == gradient_accumulation:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
    if pending:
        torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return losses


@torch.no_grad()
def sample_level2_codes(
    model: nn.Module,
    conditioning: torch.Tensor,
    *,
    sample_tokens: int,
    temperature: float = 0.98,
    top_k: int = 0,
    top_p: float = 0.0,
) -> torch.Tensor:
    """Sample top-level codes only; no lower-prior upsampling is implied."""
    if sample_tokens <= 0 or sample_tokens > ARCHITECTURE.context_tokens:
        raise ConfigError(f"sample_tokens must be in [1, {ARCHITECTURE.context_tokens}]")
    if conditioning.dtype != torch.long or conditioning.ndim != 2:
        raise ConfigError("Jukebox conditioning must be int64 [batch, labels]")
    return model.sample(
        n_samples=conditioning.shape[0],
        z=None,
        z_conds=None,
        y=conditioning,
        fp16=False,
        temp=temperature,
        top_k=top_k,
        top_p=top_p,
        sample_tokens=sample_tokens,
    )


@torch.no_grad()
def decode_coarse_preview(vqvae: nn.Module, level2_codes: torch.Tensor) -> torch.Tensor:
    """Decode level-2 codes directly through VQ decoder 2.

    This is a coarse VQ reconstruction, not Jukebox's released hierarchy. Full
    generation additionally requires the 5B level-1 and level-0 upsamplers.
    """
    if level2_codes.dtype != torch.long or level2_codes.ndim != 2:
        raise ConfigError("Jukebox coarse preview expects int64 level-2 codes [batch, time]")
    waveform = vqvae.decode([level2_codes], start_level=2, end_level=3, bs_chunks=1)
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
        raise RuntimeError("Jukebox VQ-VAE returned an invalid coarse preview")
    return waveform.float().clamp(-1, 1)


def write_preview_wav(path: Path, waveform: torch.Tensor, *, sample_rate: int = ARCHITECTURE.sample_rate) -> Path:
    """Write the first stereo preview using the standard-library WAV writer."""
    audio = waveform.detach().cpu()
    if audio.ndim != 3 or audio.shape[0] < 1 or audio.shape[2] not in (1, 2):
        raise ConfigError("Jukebox preview waveform must have shape [batch, time, 1|2]")
    pcm = (audio[0].clamp(-1, 1) * 32767).round().to(torch.int16).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(pcm.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return path


def _fixed_loss(model: nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> float:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        loss, _metrics = jukebox_prior_loss(
            model,
            batch["codes"].to(device=device, dtype=torch.long),
            batch["conditioning"].to(device=device, dtype=torch.long),
        )
    model.train(was_training)
    return float(loss)


def train_jukebox_lora(
    config: Any,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    from torch.utils.data import DataLoader

    from arrietty.training.jukebox_data import JukeboxCodeDataset, collate_level2_caches
    from arrietty.training.jukebox_lora import apply_jukebox_lora, save_jukebox_adapter, validate_jukebox_model
    from arrietty.training.jukebox_runtime import load_released_jukebox

    if config.dataset.manifest_csv is None:
        raise ConfigError("Jukebox training requires dataset.manifest_csv")
    torch.manual_seed(config.eval.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.eval.seed)
    device = torch.device(config.trainer.device)
    loaded = load_released_jukebox(config, for_training=True)
    model = loaded.prior
    validate_jukebox_model(model)
    targets = apply_jukebox_lora(model, rank=config.lora.rank, alpha=config.lora.alpha)
    dataset = JukeboxCodeDataset(config.dataset.manifest_csv, cache_column=config.jukebox.cache_column)
    from arrietty.training.encoder_cache import EncoderCache, identity

    cache = None
    if config.trainer.precompute_vae_latents:
        cache = EncoderCache(
            config, dataset.verified_rows(), lambda row: row[1], lambda: None, log_event,
            device=device, section=config.jukebox, rate=ARCHITECTURE.sample_rate,
            key=lambda row: identity(row[0]),
        )
        dataset = cache.cpu_rows()
    generator = torch.Generator().manual_seed(config.eval.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=collate_level2_caches,
    )
    fixed = collate_level2_caches([dataset[0]])
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_count = sum(parameter.numel() for parameter in trainable)
    with optimize_loaded_model(model.prior, config, device=device, log_event=log_event, blocks=model.prior.transformer._attn_mods):
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        accumulation = config.trainer.gradient_accumulation
        steps_per_epoch = math.ceil(len(loader) / accumulation)
        total_steps = steps_per_epoch * config.trainer.epochs
        before = _fixed_loss(model, fixed, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        log_event(
            "info",
            "launch",
            "Launching verified OpenAI Jukebox 1b_lyrics level-2 LoRA training.",
            {
                "examples": len(dataset),
                "steps": total_steps,
                "targets": len(targets),
                "trainable_parameters": trainable_count,
                "base_sha256": loaded.prior_sha256,
                "fixed_loss_before": before,
            },
        )
        started = time.time()
        step = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, config.trainer.epochs + 1):
            epoch_losses: list[float] = []
            pending = 0
            for batch_index, batch in enumerate(loader):
                codes = batch["codes"].to(device=device, dtype=torch.long)
                conditioning = batch["conditioning"].to(device=device, dtype=torch.long)
                loss, metrics = jukebox_prior_loss(model, codes, conditioning)
                if not torch.isfinite(loss):
                    raise ConfigError(f"Jukebox loss is not finite at epoch {epoch}, batch {batch_index + 1}")
                (loss / accumulation).backward()
                value = float(loss.detach())
                epoch_losses.append(value)
                pending += 1
                flush = pending == accumulation or batch_index + 1 == len(loader)
                if flush:
                    if config.trainer.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    step += 1
                    update_metrics(
                        step,
                        total_steps,
                        {
                            "loss": value,
                            "bpd": float(metrics["bpd"]),
                            "prime_loss": float(metrics["prime_loss"]),
                            "epoch": float(epoch),
                        },
                    )
            mean_loss = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"Jukebox epoch {epoch}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                save_jukebox_adapter(
                    model,
                    run_dir / "checkpoints" / f"epoch-{epoch:04d}",
                    rank=config.lora.rank,
                    alpha=config.lora.alpha,
                    base_sha256=loaded.prior_sha256,
                )
        after = _fixed_loss(model, fixed, device)
        if cache:
            cache.finish()
        final = save_jukebox_adapter(
            model,
            run_dir / "final_adapter",
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            base_sha256=loaded.prior_sha256,
        )
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        log_event(
            "info",
            "complete",
            "Jukebox top-prior LoRA training completed; hierarchical generation remains unavailable.",
            {
                "adapter": str(final),
                "steps": step,
                "fixed_loss_before": before,
                "fixed_loss_after": after,
                "train_seconds": round(time.time() - started, 1),
                "peak_vram_gb": round(peak, 3),
            },
        )


def generate_jukebox(
    config: Any,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    from arrietty.training.jukebox_data import JukeboxCodeDataset
    from arrietty.training.jukebox_lora import apply_jukebox_lora, load_jukebox_adapter, validate_jukebox_model
    from arrietty.training.jukebox_runtime import (
        adapter_hyperparameters,
        load_released_jukebox,
        release_gpu_memory,
    )

    if config.jukebox.generation_mode != "coarse_preview":
        raise ConfigError(
            "Jukebox hierarchical generation is unavailable because the two 5B upsamplers are not provisioned"
        )
    if config.dataset.manifest_csv is None:
        raise ConfigError("Jukebox generation requires a manifest row with cached conditioning")
    device = torch.device(config.trainer.device)
    # Load the selected cache before loading the multi-gigabyte released models.
    dataset = JukeboxCodeDataset(config.dataset.manifest_csv, cache_column=config.jukebox.cache_column)
    cache = dataset[0]

    loaded = load_released_jukebox(config, for_training=False)
    model = loaded.prior.eval()
    validate_jukebox_model(model)
    adapter = Path(config.eval.adapter_path) if config.eval.adapter_path else None
    if adapter is not None:
        rank, alpha = adapter_hyperparameters(adapter, expected_base_sha256=loaded.prior_sha256)
        apply_jukebox_lora(model, rank=rank, alpha=alpha)
        load_jukebox_adapter(model, adapter, expected_base_sha256=loaded.prior_sha256)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.prior.requires_grad_(False)
    conditioning = cache["conditioning"].unsqueeze(0).to(device=device, dtype=torch.long)
    sample_tokens = min(
        ARCHITECTURE.context_tokens,
        max(1, int(config.jukebox.preview_seconds * ARCHITECTURE.sample_rate / ARCHITECTURE.raw_to_tokens)),
    )
    torch.manual_seed(config.eval.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.eval.seed)
    with optimize_loaded_model(model.prior, config, device=device, log_event=log_event, blocks=model.prior.transformer._attn_mods, mode="infer"):
        codes = sample_level2_codes(
            model,
            conditioning,
            sample_tokens=sample_tokens,
            temperature=config.jukebox.temperature,
            top_k=config.jukebox.top_k,
            top_p=config.jukebox.top_p,
        ).cpu()
    release_gpu_memory(model)
    vqvae = loaded.vqvae.to(device).eval()
    waveform = decode_coarse_preview(vqvae, codes.to(device)).cpu()
    output = config.eval.audio_output or (run_dir / "jukebox-coarse-preview.wav")
    if output.suffix.lower() != ".wav":
        output = output / "jukebox-coarse-preview.wav"
    write_preview_wav(output, waveform)
    seconds = waveform.shape[1] / ARCHITECTURE.sample_rate
    payload = {
        "path": str(output),
        "seconds": seconds,
        "level": 2,
        "mode": "coarse_preview",
        "adapter": str(adapter) if adapter else None,
        "base_sha256": loaded.prior_sha256,
        "hierarchical": False,
    }
    update_metrics(1, 1, {"output": str(output), "duration_seconds": seconds})
    log_event("info", "sample", "Jukebox generated a direct level-2 coarse VQ preview.", payload)
