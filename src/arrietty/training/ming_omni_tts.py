"""Trainer and generation for Ming-omni-tts (text-to-music and text-to-audio).

Training restates the released pieces as one objective (upstream publishes no trainer): every clip's latents are
teacher-forced through the LLM - the prompt ending in `<audio>`, then the aggregator's embedding of each 4-latent patch -
and the hidden state that emits patch i in `sample` conditions `fm/CFM.py`'s flow-matching loss on patch i with its 32
latents of history (uniform t, linear path, velocity MSE, the DiT's 10% condition dropout and 0.1 block dropout in train
mode); the stop head gets cross-entropy firing on the final patch's hidden state, weighted by `stop_loss_weight`. A fresh
latent is drawn from the VAE posterior every step, as `encode_latent` samples. PEFT LoRA adapts the named linears of the
Qwen2.5 LLM, the DiT flow head and the patch aggregator; the audio VAE, the stop head and every base weight stay frozen.

Generation is `sample` + `decode`: the description (upstream's structured BGM text, or a caption), KV-cached LLM steps, a
10-step stochastic Euler solve with classifier-free guidance per patch, the stop head ending the piece, the VAE decoding
44.1 kHz mono audio in one pass.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.ming_omni_tts import SAMPLE_RATE
from arrietty.assets.ming_omni_tts import CODE, REPO, TERMS, variant_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _paths(config: RunConfig) -> tuple[Path, Path]:
    checkpoint = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (checkpoint / "model.safetensors").is_file():
        raise ConfigError(f"Ming-omni-tts checkpoint missing under {checkpoint}; run download-checkpoints")
    vendor = Path(config.trainer.vendor_repo) if config.trainer.vendor_repo else Path(__file__).resolve().parents[3] / "vendor" / "MingOmniTTS"
    return checkpoint, vendor


def load_ming(config: RunConfig, device: Any, adapter: Path | None = None) -> tuple[Any, Any, list[Any]]:
    """(model, tokenizer, trainable parameters). With `adapter`, its LoRA configuration is injected and its tensors loaded."""
    from safetensors.torch import load_file

    from arrietty.training.ming_omni_tts_runtime import build_model, inject_lora, load_adapter_state, load_tokenizer

    checkpoint, vendor = _paths(config)
    model = build_model(checkpoint, vendor, device)
    tokenizer = load_tokenizer(checkpoint)
    if adapter is not None:
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The Ming-omni-tts adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
        inject_lora(model, settings["r"], settings["lora_alpha"], 0.0, settings["target_modules"])
        load_adapter_state(model, load_file(str(adapter / ADAPTER_FILE), device=str(device)))
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model.eval(), tokenizer, []
    lora = config.lora
    trainable = inject_lora(model, lora.rank, lora.alpha, lora.dropout, lora.target_modules)
    return model, tokenizer, trainable


def fixed_loss(model: Any, clips: list[dict[str, Any]], stop_weight: float, repeats: int = 4) -> dict[str, float]:
    """The objective in eval mode on fixed latents (posterior draws seeded per clip) and fixed flow noise and times."""
    import torch

    from arrietty.training.ming_omni_tts_runtime import sample_latent, sequence_loss

    was = model.training
    model.eval()
    sums = {"loss": 0.0, "flow": 0.0, "stop": 0.0}
    count = 0
    with torch.no_grad():
        for index, clip in enumerate(clips):
            generator = torch.Generator(device=clip["moments"].device).manual_seed(10_000 + index)
            latent = sample_latent(clip["moments"], generator)
            for repeat in range(repeats):
                torch.manual_seed(20_000 + 97 * index + repeat)
                terms = sequence_loss(model, clip["ids"], latent, stop_weight=stop_weight)
                for key in sums:
                    sums[key] += float(terms[key])
                count += 1
    model.train(was)
    return {key: value / max(1, count) for key, value in sums.items()}


def train_ming_omni_tts(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.encoder_cache import EncoderCache
    from arrietty.training.ming_omni_tts_data import SAMPLE_RATE, clip_key, prepare_clip, prepare_clips, read_rows
    from arrietty.training.ming_omni_tts_runtime import adapter_state, sample_latent, sequence_loss

    section = config.ming_omni_tts
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    model, tokenizer, trainable = load_ming(config, device)
    cache = None
    if config.trainer.precompute_vae_latents:
        cache = EncoderCache(
            config, read_rows(config), lambda row: prepare_clip(model, tokenizer, config, device, row),
            lambda: setattr(model, "audio", None), log_event, device=device, section=section,
            rate=SAMPLE_RATE, duration=section.max_seconds, stochastic=False, key=lambda row: clip_key(row, section),
        )
        clips = [cache.get(i, 0) for i in range(len(cache.items))]
    else:
        clips = prepare_clips(model, tokenizer, config, device)
    with optimize_loaded_model(model.model, config, device=device, log_event=log_event):
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        per_step = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total = max(1, math.ceil(len(clips) / (per_step * accumulation)) * config.trainer.epochs)
        warmup = max(0, config.trainer.warmup_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        before = fixed_loss(model, clips, section.stop_loss_weight)
        log_event("info", "launch", "Launching arrietty-native Ming-omni-tts.", {
            "variant": config.trainer.model_variant, "clips": len(clips), "seconds": round(sum(c["seconds"] for c in clips), 1),
            "tasks": sorted({c["task"] for c in clips}), "trainable_parameters": sum(p.numel() for p in trainable),
            "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad), "optimizer_steps": total,
            "fixed_loss_before": before["loss"], "fixed_flow_before": before["flow"], "fixed_stop_before": before["stop"],
        })

        started, step = time.time(), 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(clips)))
            rng.shuffle(order)
            losses: list[float] = []
            chunk = per_step * accumulation
            for start in range(0, len(order), chunk):
                chosen = order[start:start + chunk]
                optimizer.zero_grad(set_to_none=True)
                sums = {"loss": 0.0, "flow": 0.0, "stop": 0.0}
                for index in chosen:
                    clip = clips[index]
                    terms = sequence_loss(model, clip["ids"], sample_latent(clip["moments"]), stop_weight=section.stop_loss_weight)
                    if not torch.isfinite(terms["loss"]):
                        raise ConfigError(f"Ming-omni-tts loss is not finite at epoch {epoch}")
                    (terms["loss"] / len(chosen)).backward()
                    for key in sums:
                        sums[key] += float(terms[key].detach()) / len(chosen)
                if config.trainer.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                optimizer.step()
                scheduler.step()
                step += 1
                losses.append(sums["loss"])
                update_metrics(step, total, {"epoch": float(epoch), **sums, "lr": scheduler.get_last_lr()[0]})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"Ming-omni-tts epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

        train_seconds = round(time.time() - started, 1)
        after = fixed_loss(model, clips, section.stop_loss_weight)
        if cache:
            cache.finish()
        final = run_dir / "final_adapter"
        final.mkdir(parents=True, exist_ok=True)
        state = adapter_state(model)
        save_file(state, str(final / ADAPTER_FILE), metadata={"format": "ming-omni-tts-lora"})
        (final / ADAPTER_CONFIG).write_text(json.dumps({
            "backend": "ming_omni_tts", "variant": config.trainer.model_variant, "peft_type": "LORA", "r": int(config.lora.rank),
            "lora_alpha": float(config.lora.alpha), "target_modules": config.lora.target_modules,
            "base": f"{REPO[0]}@{REPO[1]}", "code": f"{CODE[0]}@{CODE[1]}",
            "kind": "LoRA over the Qwen2.5 LLM, the DiT flow head and the patch aggregator", "terms": TERMS,
        }, indent=2), encoding="utf-8")
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        log_event("info", "complete", "Ming-omni-tts LoRA trained.", {
            "adapter": str(final), "tensors": len(state), "steps": step, "train_seconds": train_seconds, "peak_vram_gib": round(peak, 2),
            "trainable_parameters": sum(p.numel() for p in trainable),
            "fixed_loss_before": before["loss"], "fixed_loss_after": after["loss"], "fixed_flow_before": before["flow"],
            "fixed_flow_after": after["flow"], "fixed_stop_before": before["stop"], "fixed_stop_after": after["stop"],
        })


def adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Ming-omni-tts adapter ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def generation_text(section: Any) -> str:
    from arrietty.training.ming_omni_tts_runtime import caption_text

    if section.task == "music" and any((section.genre, section.mood, section.instrument, section.theme)):
        return caption_text(section.genre, section.mood, section.instrument, section.theme, seconds=section.seconds)
    return section.caption


def generate_ming_omni_tts(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    from arrietty.training.ming_omni_tts_runtime import PROMPTS, decode, prompt_ids, sample_latents

    section = config.ming_omni_tts
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    adapter = adapter_dir(Path(config.eval.adapter_path)) if config.eval.adapter_path is not None else None
    model, tokenizer, _ = load_ming(config, device, adapter)
    model.eval()
    text = generation_text(section)
    sampling = section.sampling()
    started = time.time()
    with optimize_loaded_model(model.model, config, device=device, log_event=log_event, mode="infer"):
        latents, stopped = sample_latents(model, prompt_ids(tokenizer, PROMPTS[section.task], text), max_steps=section.max_steps, **sampling)
    wave = decode(model, latents)
    configured = config.eval.audio_output or (run_dir / "ming_omni_tts.wav")
    output = configured if configured.suffix else configured / "ming_omni_tts.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "task": section.task, "text": text, "seconds": round(len(wave) / SAMPLE_RATE, 2),
               "requested_seconds": section.seconds, "llm_steps": int(latents.shape[1] // 4), "stop_head_fired": bool(stopped),
               **sampling, "rms": float(np.sqrt(np.mean(wave ** 2))), "adapter": str(adapter) if adapter else None,
               "generation_seconds": round(time.time() - started, 1)}
    if device.type == "cuda":
        payload["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "Ming-omni-tts generated audio.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
