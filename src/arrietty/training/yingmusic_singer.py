"""Trainer and generation for YingMusic-Singer-Plus.

Training is the SFT objective restated: conditional flow matching on VAE latents with a 70-100 % target span, velocity MSE
on the span, the audio-prompt and all-condition dropouts `Singer` is built with, and the paper's CKA term between the
predicted velocity and the melody latent at its post-decay weight. The DiT is adapted with PEFT LoRA on its
attention projections; the VAE, the SOME melody extractor and the
g2p front end are frozen, as they are in upstream's pipeline. Latents, lyric tokens and melody latents are computed once per
clip; every epoch visits every clip, one clip per forward (the DiT does not mask padding), gradients accumulated over
`batch_size` clips.

Generation is upstream's `YingMusicSinger.forward`: the reference recording is the prompt, the melody recording supplies
the melody and the length, the target lyrics start where the prompt ends; 32 Euler steps with CFG 3 and time shift 0.5,
decoded by the VAE to 44.1 kHz stereo.
"""

from __future__ import annotations

import math
import random
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from arrietty.training import encoder_cache, music_ar, music_vocal as vocal
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.yingmusic_singer import SAMPLE_RATE, validate_yingmusic_singer_optimization
from arrietty.assets.yingmusic_singer import REPO
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.yingmusic_singer_data import prepare_clip, read_items
from arrietty.training.yingmusic_singer_runtime import (
    adapter_dir, build_runtime, flow_matching_terms, inject_lora, load_adapter, save_adapter, sing,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
TERMS = "CC BY 4.0 (ASLP-lab); the Stable Audio 2 VAE is under the Stability AI Community License"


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


def train_yingmusic_singer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    config = vocal.prepare(config, run_dir)
    if config.yingmusic_singer.engine == "cpu":
        validate_yingmusic_singer_optimization(config)
        from arrietty.training.open_generation import _audio_pair
        from arrietty.training.vocal import save_vocal_projection

        def pairs():
            for item in read_items(config):
                wave = _cpu_wave(item["path"])
                yield _audio_pair((0.7 * wave, SAMPLE_RATE), (wave, SAMPLE_RATE))

        config = replace(config, audio_midi=replace(config.audio_midi, engine="cpu"))
        return save_vocal_projection(config, pairs(), run_dir, log_event, update_metrics)

    import torch

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    section = config.yingmusic_singer
    runtime = build_runtime(config, device)
    flow = vocal.VocalFlow(config)
    if vocal.flow_enabled(config):
        runtime.vocal_flow = flow
        if flow.options.audio_loss_weight:
            flow.decoder = runtime.wrapper.vae.model.requires_grad_(False).eval().decode
    items = read_items(config)
    cache = None
    if encoder_cache.enabled(config):
        def _yms_key(item: dict[str, Any]) -> Any:
            return encoder_cache.identity((item["path"], item["lines"], item["starts"]))

        def _yms_encode(item: dict[str, Any], *, crop_index: int, seed: int) -> dict[str, Any]:
            if crop_index:
                torch.manual_seed(seed)
            return prepare_clip(runtime, item)

        def _yms_release() -> None:
            if config.trainer.offload_after_precompute:
                keep_vae = vocal.flow_enabled(config) and bool(flow.options.audio_loss_weight)
                if not keep_vae and hasattr(runtime, "wrapper") and hasattr(runtime.wrapper, "vae"):
                    runtime.wrapper.vae.to("cpu")
                if hasattr(runtime, "some") and hasattr(runtime.some, "to"):
                    runtime.some.to("cpu")

        with torch.random.fork_rng(devices=encoder_cache.rng_devices(device)):
            cache = encoder_cache.EncoderCache(
                config, items, _yms_encode, _yms_release, log_event,
                device=device, section=(section.lrc_align_mode, SAMPLE_RATE),
                rate=SAMPLE_RATE, key=_yms_key,
            )
        prepared = [cache.get(i, 0) for i in range(len(items))]
    else:
        prepared = [prepare_clip(runtime, item) for item in items]
    peft = music_ar.inject(runtime.singer.transformer, config) if vocal.enabled(config) else inject_lora(runtime, config.lora)
    transformer = runtime.singer.transformer
    transformer.to(device).train()
    parameters = [p for p in transformer.parameters() if p.requires_grad]
    if not parameters:
        raise ConfigError(f"lora.target_modules {config.lora.target_modules!r} matched nothing in the DiT")
    with optimize_loaded_model(transformer, config, device=device, log_event=log_event,
                               blocks=transformer.transformer_blocks):
        optimizer = vocal.optimizer(runtime.singer.transformer, config, parameters)
        average = music_ar.Average(runtime.singer.transformer, config, optimizer)
        batch_size = max(1, config.trainer.batch_size) * max(1, config.trainer.gradient_accumulation)
        steps = max(1, math.ceil(len(prepared) / batch_size) * config.trainer.epochs)
        autocast_dtype = _autocast(config.trainer.precision)
        log_event("info", "launch", "Launching arrietty-native YingMusic-Singer-Plus.", {
            "clips": len(prepared), "seconds": round(sum(p["seconds"] for p in prepared), 1),
            "trainable_parameters": sum(p.numel() for p in parameters), "optimizer_steps": steps, "cka_weight": section.cka_weight,
        })

        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(prepared)))
            rng.shuffle(order)
            epoch_losses: list[float] = []
            for start in range(0, len(order), batch_size):
                chunk = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                sums = {"loss": 0.0, "mse": 0.0}
                for index in chunk:
                    clip_item = cache.get(index, epoch - 1, step) if cache is not None else prepared[index]
                    terms = flow_matching_terms(runtime, clip_item, dropout=section.condition_dropout, cka_weight=section.cka_weight,
                                                rng=rng, autocast_dtype=autocast_dtype)
                    if not torch.isfinite(terms["loss"]):
                        raise ConfigError(f"YingMusic-Singer loss is not finite on {clip_item['where']} at epoch {epoch}")
                    (terms["loss"] / len(chunk)).backward()
                    sums["loss"] += float(terms["loss"].detach()) / len(chunk)
                    sums["mse"] += float(terms["mse"].detach()) / len(chunk)
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step()
                step += 1
                epoch_losses.append(sums["loss"])
                update_metrics(step, steps, {**flow.values(), "epoch": float(epoch), **sums})
            mean = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"YingMusic-Singer epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

        if cache is not None:
            cache.finish()

        final = run_dir / "final_adapter"
        tensors = vocal.save(runtime.singer.transformer, config, final, average, lambda: save_adapter(runtime, peft, final, {
            "backend": "yingmusic_singer", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
            "kind": "PEFT LoRA over the DiT", "terms": TERMS,
        }))
        log_event("info", "complete", "YingMusic-Singer LoRA trained.", {"adapter": str(final), "tensors": tensors})


def _transposed(path: Path, semitones: int, directory: Path) -> Path:
    """The melody recording pitch-shifted before it reaches SOME; Arrietty's addition, the model only reads the result."""
    import librosa
    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    shifted = [librosa.effects.pitch_shift(channel, sr=rate, n_steps=semitones) for channel in data.T]
    output = directory / f"melody_{semitones:+d}.wav"
    sf.write(str(output), __import__("numpy").stack(shifted, axis=1), rate)
    return output


def _cpu_wave(path: Path) -> Any:
    import numpy as np

    from arrietty.training.audio_midi import _read_audio

    wave, rate = _read_audio(path)
    if rate != SAMPLE_RATE:
        target = np.arange(max(1, round(len(wave) * SAMPLE_RATE / rate))) * rate / SAMPLE_RATE
        wave = np.stack([np.interp(target, np.arange(len(wave)), channel) for channel in wave.T], axis=1)
    return np.repeat(wave, 2, axis=1) if wave.shape[1] == 1 else wave[:, :2]


def generate_yingmusic_singer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    section = config.yingmusic_singer
    if section.melody_path is None or not section.target_text.strip():
        raise ConfigError("YingMusic-Singer generation needs yingmusic_singer.melody_path and target_text")
    if section.engine == "cpu":
        validate_yingmusic_singer_optimization(config)
        from arrietty.training.vocal import render_vocal_projection

        config = replace(config, eval=replace(config.eval, audio_output=config.eval.audio_output or run_dir))
        config = replace(config, audio_midi=replace(config.audio_midi, engine="cpu"))
        render_vocal_projection(config, lambda _: (0.7 * _cpu_wave(section.melody_path), SAMPLE_RATE),
                                run_dir, log_event, update_metrics)
        return

    import numpy as np
    import soundfile as sf
    import torch

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)

    def legacy(path):
        adapter = adapter_dir(path)
        load_adapter(runtime, adapter, variant=config.trainer.model_variant)
        return adapter

    adapter = vocal.load(runtime.singer.transformer, config, legacy)
    reference = Path(section.reference_path or section.melody_path)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        runtime.singer.transformer.requires_grad_(False)
    with vocal.stack(runtime.singer.transformer, config), tempfile.TemporaryDirectory() as scratch, optimize_loaded_model(
        runtime.singer.transformer, config, device=device, log_event=log_event, mode="infer",
        blocks=runtime.singer.transformer.transformer_blocks,
    ):
        melody = Path(section.melody_path)
        if section.melody_pitch_shift:
            melody = _transposed(melody, section.melody_pitch_shift, Path(scratch))
        audio = sing(runtime, reference=reference, melody=melody, reference_text=section.reference_text.strip(),
                     target_text=section.target_text.strip(), section=section, seed=config.eval.seed)
    wave = audio.numpy().T.astype(np.float32)
    configured = config.eval.audio_output or (run_dir / "yingmusic_singer.wav")
    output = configured if configured.suffix else configured / "yingmusic_singer.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": wave.shape[0] / SAMPLE_RATE, "channels": int(wave.shape[1]),
               "melody_pitch_shift": section.melody_pitch_shift, "adapter": str(adapter) if adapter else None,
               "rms": float(np.sqrt(np.mean(wave ** 2)))}
    log_event("info", "sample", "YingMusic-Singer sang the lyrics to the melody.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
