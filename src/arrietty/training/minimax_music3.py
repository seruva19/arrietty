"""Native MiniMax Music 3 DiT LoRA training and inference."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import torch
import torchaudio
from safetensors.torch import load_file, save_file

from arrietty.config import ConfigError, RunConfig
from arrietty.training.music3_core.adapters import adapter_parameters, inject_lora, load_adapter, load_dit, save_adapter
from arrietty.training.music3_core.codec import load_dav_decoder, load_official_dav_autoencoder
from arrietty.training.music3_core.conditioning_generate import generate_conditioning
from arrietty.training.music3_core.conditioning_model import FRAMES_PER_SECOND, load_conditioner
from arrietty.training.music3_core.sampling import decode_latent_chunks, sample_latent_chunks
from arrietty.training.music3_ar_training import train_music3_autoregressive
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.precompute_store import source_signature


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _rows(config: RunConfig) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("MiniMax Music 3 requires an existing dataset.manifest_csv")
    records: list[dict[str, str]] = []
    requires_tokens = config.minimax_music3.training_components in {"autoregressive", "joint"}
    requires_audio = config.minimax_music3.training_components in {"renderer", "joint"}
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        token_column = config.minimax_music3.rvq_tokens_column
        if requires_tokens and token_column not in (reader.fieldnames or []):
            raise ConfigError(f"MiniMax Music 3 AR training requires manifest column {token_column!r}")
        for row_number, row in enumerate(reader, start=2):
            raw_path = str(row.get("audio_path", "")).strip()
            caption = str(row.get(config.minimax_music3.caption_column, "")).strip()
            if not caption or (requires_audio and not raw_path):
                continue
            audio_path = Path(raw_path) if raw_path else None
            if audio_path is not None and not audio_path.is_absolute():
                audio_path = (manifest.parent / audio_path).resolve()
            if requires_audio and (audio_path is None or not audio_path.is_file()):
                raise ConfigError(f"MiniMax Music 3 audio is missing at row {row_number}: {audio_path}")
            record = {
                "audio_path": str(audio_path) if audio_path else "", "caption": caption,
                "lyrics": str(row.get(config.minimax_music3.lyrics_column, "[instrumental]")) or "[instrumental]",
            }
            if requires_tokens:
                record["rvq_tokens"] = str(row.get(token_column, "")).strip()
                if not record["rvq_tokens"]:
                    raise ConfigError(f"MiniMax Music 3 RVQ tokens are missing at row {row_number}")
            records.append(record)
    if not records:
        raise ConfigError("MiniMax Music 3 manifest has no rows with audio_path and caption")
    return records


def _dtype(config: RunConfig, device: torch.device) -> torch.dtype:
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return torch.float32
    return torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16


def _autocast(dtype: torch.dtype, device: torch.device):
    return torch.autocast(device_type="cuda", dtype=dtype) if device.type == "cuda" and dtype != torch.float32 else nullcontext()


def _lr_multiplier(step: int, *, total_steps: int, warmup_steps: int, scheduler_type: str) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if scheduler_type == "constant":
        return 1.0
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max(step - warmup_steps, 0) / decay_steps, 1.0)
    if scheduler_type == "linear":
        return 1.0 - progress
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _load_audio(path: Path, seconds: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(path)
    if sample_rate != 44100:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 44100)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    waveform = waveform[:2, : int(seconds * 44100)]
    return waveform.unsqueeze(0).to(device=device, dtype=dtype)


def _component_signature(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    root = path if path.is_dir() else path.parent
    candidates = (
        [path, root / "adapter_config.json"]
        if path.is_file()
        else [root / "adapter_model.safetensors", root / "adapter_config.json"]
    )
    return [source_signature(candidate) for candidate in candidates if candidate.is_file()]


def _bundle_depth_path(ar_adapter: Path | None) -> Path | None:
    if ar_adapter is None:
        return None
    ar_dir = ar_adapter if ar_adapter.is_dir() else ar_adapter.parent
    bundle_path = ar_dir.parent / "adapter_bundle.json"
    if ar_dir.name != "ar" or not bundle_path.is_file():
        return None
    metadata = json.loads(bundle_path.read_text(encoding="utf-8"))
    depth = ar_dir.parent / "depth"
    return depth if "depth" in metadata.get("components", []) and depth.is_dir() else None


def _conditioning_adapter_signatures(ar_adapter: Path | None) -> dict[str, list[dict[str, Any]]]:
    depth = _bundle_depth_path(ar_adapter)
    return {"ar": _component_signature(ar_adapter), "depth": _component_signature(depth)}


def _ar_model_signature(model: str) -> dict[str, Any]:
    root = Path(model)
    if not root.is_dir():
        return {"repo_or_path": model}
    files = [
        path for subtree in ("language_model", "tokenizer", "rvq_depth_decoder")
        for path in (root / subtree).rglob("*") if path.is_file()
    ]
    return {"files": [source_signature(path) for path in sorted(files)]}


def _load_cache_conditioner(music3, *, device: torch.device, dtype: torch.dtype):
    language_model, depth_decoder, tokenizer = load_conditioner(
        music3.ar_model, device=device, dtype=dtype, ar_adapter=music3.ar_adapter_path,
    )
    depth_path = _bundle_depth_path(music3.ar_adapter_path)
    if depth_path is not None and (depth_path / "adapter_model.safetensors").is_file():
        load_adapter(depth_decoder, depth_path)
    return language_model, depth_decoder, tokenizer


def _build_caches(config: RunConfig, rows: list[dict[str, str]], run_dir: Path, log_event: LogFn) -> list[Path]:
    music3 = config.minimax_music3
    assert music3.dav_encoder_path is not None
    device = torch.device(config.trainer.device)
    dtype = _dtype(config, device)
    persistent = config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings
    cache_dir = (config.trainer.precompute_cache_dir / "minimax_music3") if persistent else (run_dir / "minimax_music3" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    encoder = load_official_dav_autoencoder(str(music3.dav_encoder_path), device=device, dtype=dtype).to(device)
    language_model, depth_decoder, tokenizer = _load_cache_conditioner(music3, device=device, dtype=dtype)
    adapter_signatures = _conditioning_adapter_signatures(music3.ar_adapter_path)
    dav_encoder_signature = source_signature(music3.dav_encoder_path)
    ar_model_signature = _ar_model_signature(music3.ar_model)
    cache_paths: list[Path] = []
    for index, row in enumerate(rows):
        identity = json.dumps({
            "cache_format_version": 2, "dtype": str(dtype),
            "audio": source_signature(Path(row["audio_path"])), "caption": row["caption"], "lyrics": row["lyrics"],
            "max_duration": config.dataset.max_duration, "seed": config.eval.seed + index,
            "ar_model": ar_model_signature, "dav_encoder": dav_encoder_signature,
            "conditioning_adapters": adapter_signatures,
        }, sort_keys=True).encode("utf-8")
        cache_path = cache_dir / f"{hashlib.sha256(identity).hexdigest()[:24]}.safetensors"
        cache_paths.append(cache_path)
        if cache_path.is_file() and config.trainer.precompute_reuse and not config.trainer.precompute_rebuild:
            continue
        audio = _load_audio(Path(row["audio_path"]), config.dataset.max_duration, device, dtype)
        seconds = audio.shape[-1] / 44100
        with torch.inference_mode(), _autocast(dtype, device):
            latents = encoder.encode(audio, sample=False)[0]
            conditioning = generate_conditioning(
                language_model, depth_decoder, tokenizer, row["caption"], row["lyrics"],
                max(1, round(seconds * FRAMES_PER_SECOND)), seed=config.eval.seed + index,
            )
        save_file({"latents": latents.float().cpu(), "conditioning": conditioning.float().cpu()}, cache_path)
        log_event("info", "cache", f"Cached Music 3 target {index + 1}/{len(rows)}.", {"path": str(cache_path)})
    del encoder, language_model, depth_decoder, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache_paths


def _batch(cache_paths: list[Path], indices: list[int], device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    items = [load_file(cache_paths[index]) for index in indices]
    latent_length = max(item["latents"].shape[-1] for item in items)
    context_length = max(item["conditioning"].shape[0] for item in items)
    latents = torch.stack([torch.nn.functional.pad(item["latents"], (0, latent_length - item["latents"].shape[-1])) for item in items])
    contexts = torch.stack([torch.nn.functional.pad(item["conditioning"], (0, 0, 0, context_length - item["conditioning"].shape[0])) for item in items])
    return latents.to(device=device, dtype=dtype), contexts.to(device=device, dtype=dtype)


def _train_renderer(config: RunConfig, *, rows: list[dict[str, str]], run_dir: Path, log_event: LogFn, update_metrics: MetricFn, bundled: bool = False) -> Path:
    music3 = config.minimax_music3
    assert music3.dit_path is not None
    cache_paths = _build_caches(config, rows, run_dir, log_event)
    device = torch.device(config.trainer.device)
    dtype = _dtype(config, device)
    model = load_dit(music3.dit_path, device=device, dtype=dtype)
    targets = inject_lora(
        model,
        rank=config.lora.rank,
        alpha=config.lora.alpha,
        dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
    )
    model.train()
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        parameters = adapter_parameters(model)
        from arrietty.training.music3_core.adapters import adapter_optimizer

        optimizer = adapter_optimizer(config, parameters, model, lr=config.trainer.learning_rate)
        batches = math.ceil(len(rows) / config.trainer.batch_size)
        total_steps = config.trainer.epochs * math.ceil(batches / config.trainer.gradient_accumulation)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: _lr_multiplier(
                step,
                total_steps=total_steps,
                warmup_steps=config.trainer.warmup_steps,
                scheduler_type=config.trainer.scheduler_type,
            ),
        )
        global_step = 0
        log_event("info", "model", f"Attached LoRA to {len(targets)} Music 3 DiT linear layers.", {"trainable": sum(p.numel() for p in parameters)})
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            losses: list[float] = []
            for batch_index, start in enumerate(range(0, len(rows), config.trainer.batch_size)):
                indices = list(range(start, min(start + config.trainer.batch_size, len(rows))))
                latents, context = _batch(cache_paths, indices, device, dtype)
                noise = torch.randn_like(latents)
                noise_time = torch.sigmoid(torch.randn(latents.shape[0], device=device))
                noisy = (1 - noise_time[:, None, None]) * latents + noise_time[:, None, None] * noise
                with _autocast(dtype, device):
                    prediction = model(noisy, 1 - noise_time, context)
                    loss = torch.nn.functional.mse_loss(prediction.float(), (latents - noise).float())
                    scaled_loss = loss / config.trainer.gradient_accumulation
                scaled_loss.backward()
                losses.append(float(loss.detach()))
                flush = (batch_index + 1) % config.trainer.gradient_accumulation == 0 or batch_index + 1 == batches
                if flush:
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    update_metrics(global_step, total_steps, {
                        "loss": losses[-1],
                        "epoch": float(epoch + 1),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    })
            mean_loss = sum(losses) / len(losses)
            log_event("info", "epoch", f"Music 3 epoch {epoch + 1}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
                save_adapter(
                    model,
                    run_dir / "checkpoints" / f"epoch-{epoch + 1:04d}" / ("renderer" if bundled else ""),
                    rank=config.lora.rank,
                    alpha=config.lora.alpha,
                    dropout=config.lora.dropout,
                    target_modules=config.lora.target_modules,
                )
        final_dir = run_dir / "final_adapter" / ("renderer" if bundled else "")
        final = save_adapter(
            model,
            final_dir,
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            dropout=config.lora.dropout,
            target_modules=config.lora.target_modules,
        )
        log_event("info", "complete", "MiniMax Music 3 LoRA training complete.", {"final_adapter": str(final)})
        return final


def train_minimax_music3_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    components = config.minimax_music3.training_components
    if components not in {"renderer", "autoregressive", "joint"}:
        raise ConfigError("MiniMax Music 3 training_components must be renderer, autoregressive, or joint")
    rows = _rows(config)
    if components == "renderer":
        _train_renderer(config, rows=rows, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)
        return
    bundle = train_music3_autoregressive(config, rows=rows, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)
    if components == "autoregressive":
        return
    config.minimax_music3.ar_adapter_path = bundle / "ar"
    _train_renderer(config, rows=rows, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics, bundled=True)
    manifest_path = bundle / "adapter_bundle.json"
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata["components"] = [*metadata["components"], "renderer"]
    manifest_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def generate_minimax_music3(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    music3 = config.minimax_music3
    assert music3.dit_path is not None and music3.dav_decoder_path is not None
    device = torch.device(config.trainer.device)
    dtype = _dtype(config, device)
    adapter_root = config.eval.adapter_path
    bundle_root = None
    if adapter_root is not None:
        parent = adapter_root if adapter_root.is_dir() else adapter_root.parent
        if (parent / "adapter_bundle.json").is_file():
            bundle_root = parent
    ar_adapter = bundle_root / "ar" if bundle_root and (bundle_root / "ar").is_dir() else music3.ar_adapter_path
    language_model, depth_decoder, tokenizer = load_conditioner(music3.ar_model, device=device, dtype=dtype, ar_adapter=ar_adapter)
    if bundle_root and (bundle_root / "depth").is_dir():
        load_adapter(depth_decoder, bundle_root / "depth")
    context = generate_conditioning(
        language_model, depth_decoder, tokenizer, config.eval.style_prompt or "instrumental music",
        config.eval.lyrics or "[instrumental]", max(1, round(music3.duration_seconds * FRAMES_PER_SECOND)), seed=config.eval.seed,
    )
    del language_model, depth_decoder, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = load_dit(music3.dit_path, device=device, dtype=dtype)
    renderer_adapter = bundle_root / "renderer" if bundle_root else adapter_root
    if renderer_adapter and (renderer_adapter.is_file() or (renderer_adapter / "adapter_model.safetensors").is_file()):
        load_adapter(model, renderer_adapter)
    model.eval()
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        chunks = sample_latent_chunks(
            model, context, num_steps=music3.inference_steps, generator=generator,
            dtype=dtype, guidance_scale=music3.guidance_scale,
        )
    del model
    decoder = load_dav_decoder(str(music3.dav_decoder_path), device=device, dtype=torch.float32).to(device)
    audio = decode_latent_chunks(decoder, chunks)
    output = config.eval.audio_output or (run_dir / "generated.wav")
    if output.suffix.lower() != ".wav":
        output = output / "minimax-music3.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(output, audio[0].float().cpu(), decoder.sampling_rate, encoding="PCM_S", bits_per_sample=16)
    duration = audio.shape[-1] / decoder.sampling_rate
    update_metrics(1, 1, {"duration_seconds": duration, "output": str(output)})
    log_event("info", "sample", "MiniMax Music 3 audio generated.", {"path": str(output), "duration_seconds": duration})
