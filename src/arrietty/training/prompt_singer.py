"""Trainer and generation for Prompt-Singer.

Training is upstream's objective restated (`acoustic_language_modeling_cross_entropy`): next-token cross-entropy over the
sequence from the average-pitch opening tag to the end - the average-pitch token, the control tags, three codec codes per
frame and the closing tags - summed and divided by the batch's token count, as fairseq normalises it. Each step prepares
the clips as upstream's dataset does: a volume label (the row's, or random) rescales the recording's RMS before the codec
encodes it, and the prompt is written from upstream's templates with the row's gender, volume and range words. The
FLAN-T5 encoder, the codec and the vocoder stay frozen, as upstream never trains them with the transformer. The 20-layer,
1152-wide global transformer and the 6-layer local transformer are adapted with PEFT LoRA on their attention
projections (`c_attn`, `attn.c_proj`), in train mode with upstream's dropout 0.1.

Generation is upstream's inference: the prompt, the pitch contour and the phones form the prefix; the model samples the
average-pitch token (or it is written from the score with `pitch_from: score`), then codes frame by frame at temperature
0.8 until it samples the end tag; the BigVGAN vocoder renders them at 24 kHz. The transformer runs in float16 on CUDA, as
upstream's `--fp16` generation does.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training import music_ar, music_vocal as vocal
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.prompt_singer import FRAME_RATE, MAX_FRAMES, VOCODER_RATE
from arrietty.assets.prompt_singer import REPO
from arrietty.training.prompt_singer_data import (
    choose_prompt, harvest_f0, load_wav, parse_score, prepare_item, read_items, rescale_f0, score_f0, training_example,
)
from arrietty.training.prompt_singer_runtime import (
    adapter_dir, build_runtime, build_sequence, encode_prompt, inject_lora, load_adapter, sample_units, save_adapter, sequence_nll, vocode,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
TERMS = "MIT (Cyanbox/Prompt-Singer); fine-tuned FLAN-T5-large on an Apache-2.0 base; the authors forbid synthesising anyone's singing without consent"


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


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    try:
        return (*tuple(model.global_model.transformer.h), *tuple(model.local_model.transformer.h))
    except (AttributeError, TypeError) as exc:
        raise ConfigError("Prompt-Singer transformer block layout changed") from exc


def train_prompt_singer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import time

    import torch

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    section = config.prompt_singer
    runtime = build_runtime(config, device, vocoder=False)
    config = vocal.prepare(config, run_dir)
    prepared = [prepare_item(runtime, item) for item in read_items(config, runtime.dictionary.phone_values())]
    peft = music_ar.inject(runtime.lm, config) if vocal.enabled(config) else inject_lora(runtime, config.lora)
    parameters = [p for p in runtime.lm.parameters() if p.requires_grad]
    if not parameters:
        raise ConfigError(f"lora.target_modules {config.lora.target_modules!r} matched nothing in Prompt-Singer's transformers")
    optimizer = vocal.optimizer(runtime.lm, config, parameters, betas=(0.9, 0.95))
    average = music_ar.Average(runtime.lm, config, optimizer)
    per_step = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    steps = max(1, math.ceil(len(prepared) / (per_step * accumulation)) * config.trainer.epochs)
    warmup = max(0, config.trainer.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
    autocast_dtype = _autocast(config.trainer.precision)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native Prompt-Singer.", {
        "clips": len(prepared), "seconds": round(sum(p["seconds"] for p in prepared), 1),
        "genders": sorted({p["gender"] for p in prepared}), "trainable_parameters": sum(p.numel() for p in parameters),
        "frozen_transformer_parameters": sum(p.numel() for p in runtime.lm.parameters() if not p.requires_grad),
        "optimizer_steps": steps, "attribute_drop": section.attribute_drop,
    })

    with optimize_loaded_model(runtime.lm, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(runtime.lm)):
        step, started = 0, time.time()
        for epoch in range(1, config.trainer.epochs + 1):
            runtime.lm.train()
            order = list(range(len(prepared)))
            rng.shuffle(order)
            epoch_losses: list[float] = []
            chunk = per_step * accumulation
            for start in range(0, len(order), chunk):
                chosen = order[start:start + chunk]
                optimizer.zero_grad(set_to_none=True)
                sums = {"loss": 0.0, "nll": 0.0, "acoustic_nll": 0.0, "f0_nll": 0.0}
                groups = [chosen[i:i + per_step] for i in range(0, len(chosen), per_step)]
                for group in groups:
                    examples = [training_example(runtime, prepared[i], rng, section.attribute_drop) for i in group]
                    terms = sequence_nll(runtime, [e["sequence"] for e in examples], [e["mask"] for e in examples],
                                         [e["prompt"] for e in examples], autocast_dtype=autocast_dtype)
                    if not torch.isfinite(terms["loss"]):
                        raise ConfigError(f"Prompt-Singer loss is not finite at epoch {epoch}")
                    (terms["loss"] / len(groups)).backward()
                    for key in sums:
                        sums[key] += float(terms[key].detach()) / len(groups)
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step()
                scheduler.step()
                step += 1
                epoch_losses.append(sums["loss"])
                update_metrics(step, steps, {"epoch": float(epoch), **sums, "lr": scheduler.get_last_lr()[0]})
            mean = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"Prompt-Singer epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    final = run_dir / "final_adapter"
    tensors = vocal.save(runtime.lm, config, final, average, lambda: save_adapter(runtime, peft, final, {
        "backend": "prompt_singer", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
        "kind": "PEFT LoRA over the global and local transformers' attention", "terms": TERMS,
    }))
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Prompt-Singer LoRA trained.", {"adapter": str(final), "tensors": tensors,
                                                                  "train_seconds": round(time.time() - started, 1), "peak_vram_gib": round(peak, 2)})


def score_conditioning(runtime: Any, section: Any) -> dict[str, Any]:
    """The phones and the relative pitch contour at 50 frames a second, and the score's average pitch (Hz)."""
    import numpy as np
    import torch

    d = runtime.dictionary
    score = parse_score(section.phones, section.phone_durations, d.phone_values(), "prompt_singer score",
                        notes=section.notes if section.notes else None)
    frames = int(sum(score["durations"]) * FRAME_RATE + 0.5)
    if not 0 < frames <= MAX_FRAMES:
        raise ConfigError(f"Prompt-Singer sings up to {MAX_FRAMES / FRAME_RATE:.0f} s; the score lasts {frames / FRAME_RATE:.2f} s")
    if section.notes:
        hz = score_f0(score, frames)
    else:
        hz = harvest_f0(load_wav(Path(section.melody_path)))[:frames]
        hz = np.pad(hz, (0, max(0, frames - len(hz))))
    contour, average = rescale_f0(hz)
    from arrietty.training.prompt_singer_data import phone_frames

    phones = torch.tensor([d.index(score["phones"][i]) for i in phone_frames(score["durations"], frames)], dtype=torch.long)
    f0 = torch.tensor([d.f0_token(v) for v in contour], dtype=torch.long)
    voiced = hz[hz > 0]
    return {"phones": phones, "f0": f0, "frames": frames, "average_hz": float(np.mean(voiced)), "rounded_average": average}


def generate_prompt_singer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.prompt_singer
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device, codec=False)

    def legacy(path):
        adapter = adapter_dir(path)
        load_adapter(runtime, adapter)
        return adapter

    adapter = vocal.load(runtime.lm, config, legacy)
    runtime.lm.eval()
    if device.type == "cuda":
        runtime.lm.half()
    freeze_loaded_model(runtime.lm)
    conditioning = score_conditioning(runtime, section)
    prompt = section.prompt or choose_prompt(runtime.words, runtime.sentences, section.gender or None, section.volume or None,
                                             section.pitch or None, 0.0, 0.0, rng)
    forced = None
    if section.pitch_from == "score":
        forced = runtime.dictionary.nearest_f0_token(conditioning["average_hz"] * 2 ** (section.pitch_shift / 12))
    sequence, _, prefix = build_sequence(runtime.dictionary, conditioning["phones"], conditioning["f0"], 0, None)
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    with vocal.stack(runtime.lm, config), optimize_loaded_model(runtime.lm, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(runtime.lm), mode="generate"), torch.no_grad():
        codes, f0_token = sample_units(runtime, sequence[:prefix], encode_prompt(runtime, prompt), max_frames=conditioning["frames"] + 68,
                                       temperature=section.temperature, top_k=section.top_k, forced_f0=forced, generator=generator)
    if codes.shape[0] == 0:
        raise ConfigError("Prompt-Singer ended the song before its first frame")
    wave = vocode(runtime, codes)
    configured = config.eval.audio_output or (run_dir / "prompt_singer.wav")
    output = configured if configured.suffix else configured / "prompt_singer.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), VOCODER_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / VOCODER_RATE, "score_seconds": conditioning["frames"] / FRAME_RATE,
               "frames": int(codes.shape[0]), "prompt": prompt, "average_pitch_token": runtime.dictionary.symbols[f0_token],
               "pitch_from": section.pitch_from, "pitch_shift": section.pitch_shift, "adapter": str(adapter) if adapter else None,
               "rms": float(np.sqrt(np.mean(wave ** 2)))}
    log_event("info", "sample", "Prompt-Singer sang the score.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
