"""Trainer and generation for YingMusic-Singer (V1).

Training restates the pre-training objective, since no training code is released: F5-TTS's conditional flow matching on
VAE latents with a 70-100 % target span and velocity MSE on the span, and the tech report's independent 20 % dropouts of
lyrics, audio prompt and melody. The report's distillation and CKA terms belong to its online melody extractor, which V1
does not ship: V1 feeds SOME's decoded notes through a note embedding, so both terms have nothing to act on. The DiT
is adapted with PEFT LoRA on its self-attention projections;
the VAE, SOME and the g2p front end are frozen, as upstream's pipeline keeps them. Latents, phone tokens and notes are
computed once per clip; every epoch visits every clip, one clip per forward (every attention call is unpadded), gradients
accumulated over `batch_size` clips.

Generation is upstream's `YingSinger.inference`: the reference recording is the prompt, the melody recording (or MIDI
file) supplies the notes and the length, the lyrics follow the reference's; Euler steps on a cosine schedule with
classifier-free guidance on the lyrics, decoded by the VAE to 48 kHz stereo.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training import encoder_cache, music_ar, music_vocal as vocal
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.yingmusic_singer_v1 import SAMPLE_RATE
from arrietty.assets.yingmusic_singer_v1 import REPO
from arrietty.training.yingmusic_singer_v1_data import prepare_clip, read_items
from arrietty.training.yingmusic_singer_v1_runtime import (
    adapter_dir, build_runtime, flow_matching_terms, inject_lora, load_adapter, save_adapter, sing,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
TERMS = "CC BY-NC 4.0 weights (GiantAILab); the VAE is SongBloom's, academic use only"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _autocast(precision: str) -> Any:
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)


def train_yingmusic_singer_v1(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    section = config.yingmusic_singer_v1
    runtime = build_runtime(config, device)
    config = vocal.prepare(config, run_dir)
    flow = vocal.VocalFlow(config)
    if vocal.flow_enabled(config):
        runtime.vocal_flow = flow
        if flow.options.audio_loss_weight:
            flow.decoder = runtime.singer.vae.requires_grad_(False).eval().decode
    items = read_items(config)
    cache = None
    if encoder_cache.enabled(config):
        def _yms1_key(item: dict[str, Any]) -> Any:
            return encoder_cache.identity((item["path"], item["lyrics"]))

        def _yms1_encode(item: dict[str, Any], *, crop_index: int, seed: int) -> dict[str, Any]:
            if crop_index:
                torch.manual_seed(seed)
            return prepare_clip(runtime, item)

        def _yms1_release() -> None:
            if config.trainer.offload_after_precompute:
                keep_vae = vocal.flow_enabled(config) and bool(flow.options.audio_loss_weight)
                if not keep_vae and hasattr(runtime, "singer") and hasattr(runtime.singer, "vae"):
                    runtime.singer.vae.to("cpu")
                if hasattr(runtime, "some") and hasattr(runtime.some, "to"):
                    runtime.some.to("cpu")

        with torch.random.fork_rng(devices=encoder_cache.rng_devices(device)):
            cache = encoder_cache.EncoderCache(
                config, items, _yms1_encode, _yms1_release, log_event,
                device=device, section=SAMPLE_RATE, rate=SAMPLE_RATE, key=_yms1_key,
            )
        prepared = [cache.get(i, 0) for i in range(len(items))]
    else:
        prepared = [prepare_clip(runtime, item) for item in items]
    peft = music_ar.inject(runtime.decoder, config) if vocal.enabled(config) else inject_lora(runtime, config.lora)
    decoder = runtime.decoder
    decoder.to(device).train()
    parameters = [p for p in decoder.parameters() if p.requires_grad]
    if not parameters:
        raise ConfigError(f"lora.target_modules {config.lora.target_modules!r} matched nothing in the DiT")
    optimizer = vocal.optimizer(runtime.decoder, config, parameters)
    average = music_ar.Average(runtime.decoder, config, optimizer)
    batch_size = max(1, config.trainer.batch_size) * max(1, config.trainer.gradient_accumulation)
    steps = max(1, math.ceil(len(prepared) / batch_size) * config.trainer.epochs)
    autocast_dtype = _autocast(config.trainer.precision)
    log_event("info", "launch", "Launching arrietty-native YingMusic-Singer.", {
        "clips": len(prepared), "seconds": round(sum(p["seconds"] for p in prepared), 1),
        "trainable_parameters": sum(p.numel() for p in parameters), "optimizer_steps": steps,
    })

    with optimize_loaded_model(decoder, config, device=device, log_event=log_event, blocks=lambda: tuple(decoder.transformer_blocks)):
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(prepared)))
            rng.shuffle(order)
            epoch_losses: list[float] = []
            for start in range(0, len(order), batch_size):
                chunk = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for index in chunk:
                    clip_item = cache.get(index, epoch - 1, step) if cache is not None else prepared[index]
                    terms = flow_matching_terms(runtime, clip_item, dropout=section.condition_dropout, rng=rng, autocast_dtype=autocast_dtype)
                    if not torch.isfinite(terms["loss"]):
                        raise ConfigError(f"YingMusic-Singer loss is not finite on {clip_item['where']} at epoch {epoch}")
                    (terms["loss"] / len(chunk)).backward()
                    total += float(terms["loss"].detach()) / len(chunk)
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step()
                step += 1
                epoch_losses.append(total)
                update_metrics(step, steps, {**flow.values(), "epoch": float(epoch), "loss": total})
            mean = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"YingMusic-Singer epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
        if cache is not None:
            cache.finish()

    final = run_dir / "final_adapter"
    tensors = vocal.save(runtime.decoder, config, final, average, lambda: save_adapter(runtime, peft, final, {
        "backend": "yingmusic_singer_v1", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
        "kind": "PEFT LoRA over the DiT", "terms": TERMS,
    }))
    log_event("info", "complete", "YingMusic-Singer LoRA trained.", {"adapter": str(final), "tensors": tensors,
                                                                      "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0})


def generate_yingmusic_singer_v1(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.yingmusic_singer_v1
    if section.melody_path is None or not section.target_text.strip():
        raise ConfigError("YingMusic-Singer generation needs yingmusic_singer_v1.melody_path and target_text")
    if section.reference_path is None or not section.reference_text.strip():
        raise ConfigError("YingMusic-Singer generation needs yingmusic_singer_v1.reference_path and reference_text")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)

    def legacy(path):
        adapter = adapter_dir(path)
        load_adapter(runtime, adapter)
        return adapter

    adapter = vocal.load(runtime.decoder, config, legacy)
    freeze_loaded_model(runtime.decoder)
    with vocal.stack(runtime.decoder, config), optimize_loaded_model(runtime.decoder, config, device=device, log_event=log_event, blocks=lambda: tuple(runtime.decoder.transformer_blocks), mode="generate"):
        audio = sing(runtime, reference=Path(section.reference_path), reference_text=section.reference_text.strip(), melody=Path(section.melody_path),
                     target_text=section.target_text.strip(), section=section, seed=config.eval.seed)
    wave = audio.float().numpy().T.astype(np.float32)
    configured = config.eval.audio_output or (run_dir / "yingmusic_singer_v1.wav")
    output = configured if configured.suffix else configured / "yingmusic_singer_v1.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": wave.shape[0] / SAMPLE_RATE, "channels": int(wave.shape[1]), "pitch_shift": section.pitch_shift,
               "adapter": str(adapter) if adapter else None, "rms": float(np.sqrt(np.mean(wave ** 2)))}
    log_event("info", "sample", "YingMusic-Singer sang the lyrics to the melody.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
