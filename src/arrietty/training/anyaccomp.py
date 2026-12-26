"""Trainer and generation for AnyAccomp.

Training is the flow-matching objective of `FlowMatchingTransformerConcat.forward`, which the vendored upstream code
computes itself: a cosine-scheduled time, the path x_t = (1 - (1 - sigma) t) x_0 + t x_1, an in-context prompt of the
target on 30 % of batches, and the condition dropped with the configuration's probability for classifier-free guidance.
The velocity x_1 - (1 - sigma) x_0 is regressed with the paper's mean squared error on the frames that are neither
padding nor prompt (`loss: l1` gives Amphion's flow-matching trainer's L1 instead). The paper adds a REPA term against
MERT-330M features; see `config_anyaccomp.py` for why it is not restated. The transformer is fine-tuned whole,
as upstream trains it; the VQ encoder and the vocoder stay frozen. Clips are prepared once; each epoch visits every
clip.

Generation follows `infer_from_folder.py`: the condition stem's melodic codes, `reverse_diffusion` (Euler, classifier-free
guidance with rescaling) under bf16, the vocoder, and the waveform cut to the input's length; the mixture is written beside
the accompaniment.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training import encoder_cache
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.anyaccomp import MAX_SECONDS, MIN_SECONDS, SAMPLE_RATE
from arrietty.assets.anyaccomp import REPO, TERMS
from arrietty.training.anyaccomp_data import collate, prepare_pairs, read_pairs
from arrietty.training.anyaccomp_runtime import build_runtime, flow_loss, load_audio, melodic_codes, render

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No fine-tuned AnyAccomp transformer ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def _autocast(config: RunConfig, device: Any):
    import torch

    enabled = device.type == "cuda" and config.trainer.precision in ("bf16", "bfloat16")
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def train_anyaccomp(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device, vocoder=False)
    section = config.anyaccomp
    pairs = read_pairs(config)
    cache = None
    if encoder_cache.enabled(config):
        def _anyaccomp_key(pair: dict[str, Any]) -> Any:
            return encoder_cache.identity((pair["condition"], pair["accompaniment"], float(section.clip_seconds)))

        def _anyaccomp_encode(pair: dict[str, Any]) -> list[dict[str, Any]]:
            return prepare_pairs(runtime, [pair], section.clip_seconds)

        def _anyaccomp_release() -> None:
            if config.trainer.offload_after_precompute and hasattr(runtime, "vq") and hasattr(runtime.vq, "to"):
                runtime.vq.to("cpu")

        cache = encoder_cache.EncoderCache(
            config, pairs, _anyaccomp_encode, _anyaccomp_release, log_event,
            device=device, section=float(section.clip_seconds), rate=SAMPLE_RATE,
            duration=float(section.clip_seconds), key=_anyaccomp_key,
        )
        clips = [clip for i in range(len(pairs)) for clip in cache.get(i, 0)]
    else:
        clips = prepare_pairs(runtime, pairs, section.clip_seconds)
    flow = runtime.flow
    flow.train()
    # repa_proj only serves the REPA term, which is not restated; it keeps its released weights
    flow.repa_proj.requires_grad_(False) if hasattr(flow, "repa_proj") else None
    with optimize_loaded_model(flow, config, device=device, log_event=log_event, blocks=lambda: tuple(flow.diff_estimator.layers)):
        parameters = [p for p in flow.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        batches = math.ceil(len(clips) / batch_size)
        steps = max(1, math.ceil(batches / accumulation) * config.trainer.epochs)
        warmup = max(0, int(config.trainer.warmup_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
        log_event("info", "launch", "Launching arrietty-native AnyAccomp.", {
            "clips": len(clips), "seconds": round(sum(c["seconds"] for c in clips), 1), "loss": section.loss,
            "trainable_parameters": sum(p.numel() for p in parameters), "cfg_drop": flow.cfg_scale,
        })

        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            epoch_clips = (
                [clip for i in range(len(pairs)) for clip in cache.get(i, epoch - 1)]
                if cache is not None
                else clips
            )
            order = list(range(len(epoch_clips)))
            rng.shuffle(order)
            epoch_losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for index, start in enumerate(range(0, len(order), batch_size), start=1):
                batch = collate([epoch_clips[i] for i in order[start:start + batch_size]], device)
                with _autocast(config, device):
                    loss = flow_loss(runtime, batch["mel"], batch["mask"], batch["codes"], section.loss)
                if not torch.isfinite(loss):
                    raise ConfigError(f"AnyAccomp loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                epoch_losses.append(float(loss.detach()))
                if index % accumulation == 0 or index == batches:
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, steps, {"loss": epoch_losses[-1], "epoch": float(epoch), "lr": scheduler.get_last_lr()[0]})
            mean = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"AnyAccomp epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
        if cache is not None:
            cache.finish()

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().float().cpu().contiguous() for key, value in flow.state_dict().items()}
    save_file(state, str(final / ADAPTER_FILE), metadata={"format": "anyaccomp-flow-matching"})
    (final / "adapter_config.json").write_text(json.dumps({
        "backend": "anyaccomp", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
        "kind": "full fine-tune of the flow-matching transformer", "loss": section.loss, "terms": TERMS,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "AnyAccomp flow-matching transformer fine-tuned.", {"adapter": str(final)})


def generate_anyaccomp(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import librosa
    import soundfile as sf
    import torch

    section = config.anyaccomp
    if section.condition_path is None:
        raise ConfigError("anyaccomp.condition_path is required: AnyAccomp accompanies a vocal or solo-instrument recording")
    device = torch.device(config.trainer.device)
    adapter = adapter_dir(config.eval.adapter_path) if config.eval.adapter_path is not None else None
    runtime = build_runtime(config, device, flow_state=(adapter / ADAPTER_FILE) if adapter else None)
    freeze_loaded_model(runtime.flow.eval())
    condition = load_audio(Path(section.condition_path))
    seconds = len(condition) / SAMPLE_RATE
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ConfigError(f"AnyAccomp accompanies {MIN_SECONDS:g}-{MAX_SECONDS:g} s of audio; {section.condition_path} is {seconds:.1f} s")
    _seed(config.eval.seed)
    codes = melodic_codes(runtime, condition)
    with optimize_loaded_model(runtime.flow, config, device=device, log_event=log_event, blocks=lambda: tuple(runtime.flow.diff_estimator.layers), mode="generate"):
        wave, _ = render(runtime, codes, steps=section.steps, cfg_scale=section.cfg_scale, rescale_cfg=section.rescale_cfg)
    wave = librosa.util.fix_length(data=wave, size=len(condition))
    configured = config.eval.audio_output or (run_dir / "anyaccomp.wav")
    output = configured if configured.suffix else configured / "anyaccomp.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "frames": int(codes.shape[1]), "steps": section.steps,
               "cfg_scale": section.cfg_scale, "adapter": str(adapter) if adapter else None, "rms": float((wave**2).mean() ** 0.5)}
    if section.write_mixture:
        mixture = wave + condition
        peak = float(abs(mixture).max())
        mixture_path = output.with_name(output.stem + "_mixture" + output.suffix)
        sf.write(str(mixture_path), mixture / peak if peak > 1.0 else mixture, SAMPLE_RATE, subtype="PCM_16")
        payload["mixture"] = str(mixture_path)
    log_event("info", "sample", "AnyAccomp accompanied the input.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
