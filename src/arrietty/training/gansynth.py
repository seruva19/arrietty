"""Native training and generation for Magenta GANSynth."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.gansynth import SOURCE_REPO, TERMS, variant_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
GENERATOR_FILE = "generator.safetensors"
DISCRIMINATOR_FILE = "discriminator.safetensors"
OPTIMIZER_FILE = "optimizer.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _load(path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file
    return load_file(str(path))


def release_root(config: RunConfig) -> Path:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / GENERATOR_FILE).is_file():
        raise ConfigError(f"GANSynth checkpoint is missing under {root}; run download-checkpoints")
    return root


def _load_networks(root: Path, device: Any, adapter: Path | None = None) -> tuple[Any, Any]:
    from arrietty.training.gansynth_runtime import build_discriminator, build_generator, load_state

    generator, discriminator = build_generator(), build_discriminator()
    load_state(generator, _load((adapter / ADAPTER_FILE) if adapter else (root / GENERATOR_FILE)))
    load_state(discriminator, _load((adapter / DISCRIMINATOR_FILE) if adapter else (root / DISCRIMINATOR_FILE)))
    return generator.to(device), discriminator.to(device)


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    found = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not found:
        raise ConfigError(f"No GANSynth fine-tune found under {path}")
    return found[-1].parent


def train_gansynth(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file
    from arrietty.training.gansynth_data import batch_examples, read_examples
    from arrietty.training.gansynth_runtime import (
        HPARAMS, GeneratorEMA, TFAdam, discriminator_loss, generator_loss, pitch_one_hot,
        sample_generator_pitches, waves_to_melspecgrams,
    )

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    root = release_root(config)
    rows = read_examples(config)
    generator, discriminator = _load_networks(root, device)
    generator.train(); discriminator.train()
    release = _load(root / OPTIMIZER_FILE)
    state = release if config.gansynth.restore_optimizer else None
    opt_g = TFAdam(generator.named_parameters(), config.trainer.learning_rate, HPARAMS.adam_beta1, HPARAMS.adam_beta2,
                   HPARAMS.adam_epsilon, state=state, prefix="generator")
    opt_d = TFAdam(discriminator.named_parameters(), config.trainer.learning_rate, HPARAMS.adam_beta1, HPARAMS.adam_beta2,
                   HPARAMS.adam_epsilon, state=state, prefix="discriminator")
    ema_state = _load(root / "generator_ema.safetensors")
    ema = GeneratorEMA(generator, config.gansynth.ema_decay, ema_state)
    batch = max(1, config.trainer.batch_size)
    steps_per_epoch = max(1, math.ceil(len(rows) / batch))
    total = steps_per_epoch * max(1, config.trainer.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native GANSynth.", {
        "examples": len(rows), "steps": total, "batch_size": batch,
        "generator_parameters": sum(p.numel() for p in generator.parameters()),
        "discriminator_parameters": sum(p.numel() for p in discriminator.parameters()),
        "global_step": int(release["global_step"][0]), "restore_optimizer": config.gansynth.restore_optimizer,
    })
    started = time.time(); step = 0
    torch_gen = torch.Generator().manual_seed(config.eval.seed)
    for epoch in range(1, max(1, config.trainer.epochs) + 1):
        order = list(range(len(rows))); rng.shuffle(order)
        sums: dict[str, float] = {}
        for start in range(0, max(len(order), 1), batch):
            ids = order[start:start + batch]
            if len(ids) < batch:
                ids += [order[rng.randrange(len(order))] for _ in range(batch - len(ids))]
            waves, real_pitches = batch_examples(rows, ids, device)
            real = waves_to_melspecgrams(waves)
            fake_pitches = sample_generator_pitches(batch, torch_gen)
            z = torch.randn(batch, 256, generator=torch_gen).to(device)
            fake_labels = pitch_one_hot(fake_pitches, device)
            real_labels = pitch_one_hot(real_pitches, device)
            opt_g.zero_grad()
            fake = generator(z, fake_labels)
            loss_g, g_terms = generator_loss(discriminator, fake, fake_labels)
            loss_g.backward(); opt_g.step(); ema.update(generator)
            opt_d.zero_grad()
            alpha = torch.rand(batch, 1, 1, 1, generator=torch_gen).to(device)
            loss_d, d_terms = discriminator_loss(discriminator, real, real_labels, fake.detach(), alpha)
            loss_d.backward(); opt_d.step()
            values = {key: float(value) for key, value in {**g_terms, **d_terms}.items()}
            values.update(loss_g=float(loss_g.detach()), loss_d=float(loss_d.detach()), loss=float((loss_g + loss_d).detach()))
            if not all(math.isfinite(value) for value in values.values()):
                raise ConfigError(f"GANSynth loss is not finite at step {step + 1}: {values}")
            step += 1
            for key, value in values.items(): sums[key] = sums.get(key, 0.0) + value / steps_per_epoch
            update_metrics(step, total, {**values, "epoch": float(epoch)})
        log_event("info", "epoch", f"GANSynth epoch {epoch}/{config.trainer.epochs}: loss={sums['loss']:.6f}", sums)

    final = run_dir / "final_adapter"; final.mkdir(parents=True, exist_ok=True)
    meta = {"variant": config.trainer.model_variant, "format": "gansynth-full-finetune"}
    save_file({k: v.detach().float().cpu().contiguous() for k, v in ema.shadow.items()}, str(final / ADAPTER_FILE), metadata=meta)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in generator.state_dict().items()}, str(final / GENERATOR_FILE), metadata=meta)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in discriminator.state_dict().items()}, str(final / DISCRIMINATOR_FILE), metadata=meta)
    optimizer = {**opt_g.state("generator"), **opt_d.state("discriminator"),
                 "global_step": torch.tensor([int(release["global_step"][0]) + step]),
                 "train_time": torch.tensor([float(release["train_time"][0]) + time.time() - started])}
    save_file(optimizer, str(final / OPTIMIZER_FILE), metadata=meta)
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "gansynth", "variant": config.trainer.model_variant, "steps": step,
        "base": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}", "kind": "full generator/discriminator fine-tune",
        "generates_with": ADAPTER_FILE, "terms": TERMS,
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "GANSynth fine-tuned.", {"adapter": str(final), "steps": step,
              "train_seconds": round(time.time() - started, 1), "peak_vram_gb": round(peak, 2)})


def generate_gansynth(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from arrietty.training.gansynth_runtime import LATENT_SIZE, SAMPLE_RATE, build_generator, load_state, melspecgrams_to_waves, pitch_one_hot

    device = torch.device(config.trainer.device)
    root = release_root(config)
    adapter = _adapter_dir(Path(config.eval.adapter_path)) if config.eval.adapter_path else None
    generator = build_generator().to(device)
    load_state(generator, _load((adapter / ADAPTER_FILE) if adapter else (root / "generator_ema.safetensors")))
    freeze_loaded_model(generator.eval())
    pitches = config.gansynth.parsed_pitches()
    count = config.gansynth.num_outputs
    pitches = [pitches[index % len(pitches)] for index in range(count)]
    torch_gen = torch.Generator().manual_seed(config.eval.seed)
    z = torch.randn(count, LATENT_SIZE, generator=torch_gen).to(device)
    with optimize_loaded_model(generator, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
        waves = melspecgrams_to_waves(generator(z, pitch_one_hot(pitches, device))).cpu().numpy()
    configured = config.eval.audio_output or (run_dir / "gansynth.wav")
    base = configured if configured.suffix else configured / "gansynth.wav"
    outputs = []
    for index, (pitch, wave) in enumerate(zip(pitches, waves)):
        # Keep the requested path as the primary artifact so the shared runtime
        # validator can find it; additional notes are deterministic siblings.
        output = base if index == 0 else base.with_name(f"{base.stem}_{index:02d}_p{pitch}{base.suffix}")
        output.parent.mkdir(parents=True, exist_ok=True); sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
        outputs.append({"path": str(output), "pitch": pitch, "seed": config.eval.seed, "seconds": len(wave) / SAMPLE_RATE,
                        "rms": float(np.sqrt(np.mean(np.square(wave)))), "peak": float(np.abs(wave).max())})
    log_event("info", "sample", "GANSynth generated instrument notes.", {"outputs": outputs, "adapter": str(adapter) if adapter else None})
    update_metrics(1, 1, {"output": outputs[0]["path"], "rms": outputs[0]["rms"]})
