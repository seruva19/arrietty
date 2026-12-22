"""Trainer and generation for ESPnet-Muskits SVS (VISinger 2).

Fine-tuning continues the recipe's own training, as `egs2/*/svs1` fine-tunes a pretrained model (`init_param` and the same
configuration): ESPnet's `GANTrainer` with `generator_first`, one step per batch being

* a generator turn - `ESPnetGANSVSModel.forward(forward_generator=True)`: mel and DDSP mel L1 on a random 20-frame
  waveform segment (x45 each), the flow KL, the pitch MSE (x10), phone and syllable duration MSE (x0.1), the acoustic
  mel MSE, the adversarial loss and feature matching (x2) - stepping the generator's AdamW;
* a discriminator turn on the same generator outputs (ESPnet caches them between the two turns) - the discriminators'
  real/fake MSE - stepping the discriminator's AdamW;

with both optimisers' gradients cleared after every update, AdamW betas (0.8, 0.99), eps 1e-9 and the per-epoch
exponential decay (0.998) from the release's configuration; the learning rate is the run's. No gradient clipping unless
`max_grad_norm` is positive (the recipe's `grad_clip` is -1).

Generation is `SingingGenerate` for a GAN SVS model: the score (and, when given, phone durations) through
`ESPnetGANSVSModel.inference`, whose VISinger 2 decoder renders 44.1 kHz audio directly.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.espnet_svs import SAMPLE_RATE
from arrietty.assets.espnet_svs import REPO, TERMS
from arrietty.training.espnet_svs_data import collate, parse_score, prepare_item, read_items, score_arrays
from arrietty.training.espnet_svs_runtime import RECONSTRUCTION_TERMS, build_runtime, model_losses, sing

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
DISCRIMINATOR_FILE = "discriminator.safetensors"


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No fine-tuned ESPnet SVS generator ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_generator(runtime: Any, adapter: Path) -> None:
    from safetensors.torch import load_file

    runtime.model.svs.generator.load_state_dict(load_file(str(adapter / ADAPTER_FILE)), strict=True)
    if (adapter / DISCRIMINATOR_FILE).is_file():
        runtime.model.svs.discriminator.load_state_dict(load_file(str(adapter / DISCRIMINATOR_FILE)), strict=True)


def _optimizer(parameters: Any, cfg: dict[str, Any], key: str, lr: float, weight_decay: float) -> Any:
    import torch

    conf = cfg.get(key, {})
    return torch.optim.AdamW(parameters, lr=lr, betas=tuple(conf.get("betas", (0.8, 0.99))), eps=float(conf.get("eps", 1e-9)),
                             weight_decay=weight_decay)


def train_espnet_svs(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    items = read_items(config, runtime.token_list, runtime.singers)
    prepared = [prepare_item(item, runtime.token_list) for item in items]
    model, cfg = runtime.model, runtime.cfg
    generator, discriminator = model.svs.generator, model.svs.discriminator
    optim_g = _optimizer(generator.parameters(), cfg, "optim_conf", config.trainer.learning_rate, config.trainer.weight_decay)
    optim_d = _optimizer(discriminator.parameters(), cfg, "optim2_conf", config.trainer.learning_rate, config.trainer.weight_decay)
    gamma_g = float(cfg.get("scheduler_conf", {}).get("gamma", 1.0))
    gamma_d = float(cfg.get("scheduler2_conf", {}).get("gamma", 1.0))
    schedulers = [torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma_g), torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma_d)]
    batch_size = max(1, config.trainer.batch_size)
    steps = max(1, math.ceil(len(prepared) / batch_size) * config.trainer.epochs)
    log_event("info", "launch", "Launching arrietty-native ESPnet SVS (VISinger 2).", {
        "clips": len(prepared), "seconds": round(sum(p["seconds"] for p in prepared), 1), "singers": sorted({i["singer"] for i in items}),
        "generator_parameters": sum(p.numel() for p in generator.parameters()),
        "discriminator_parameters": sum(p.numel() for p in discriminator.parameters()),
    })

    step = 0
    for epoch in range(1, config.trainer.epochs + 1):
        order = list(range(len(prepared)))
        rng.shuffle(order)
        epoch_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            batch = collate([prepared[i] for i in order[start:start + batch_size]], device)
            model.train()
            stats: dict[str, float] = {}
            for turn, optimizer, parameters in (("generator", optim_g, generator.parameters()),
                                                ("discriminator", optim_d, discriminator.parameters())):
                out = model_losses(runtime, batch, forward_generator=turn == "generator")
                loss = out["loss"]
                if not torch.isfinite(loss):
                    raise ConfigError(f"ESPnet SVS {turn} loss is not finite at epoch {epoch}")
                loss.backward()
                if config.trainer.max_grad_norm and config.trainer.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(list(parameters), config.trainer.max_grad_norm)
                optimizer.step()
                optim_g.zero_grad(set_to_none=True)  # GANTrainer clears both optimisers after every update
                optim_d.zero_grad(set_to_none=True)
                stats.update({k: float(v) for k, v in out["stats"].items() if v is not None})
            step += 1
            stats["reconstruction"] = sum(stats[k] for k in RECONSTRUCTION_TERMS if k in stats)
            epoch_losses.append(stats["generator_loss"])
            update_metrics(step, steps, {"loss": stats["generator_loss"], "epoch": float(epoch), **stats})
        for scheduler in schedulers:
            scheduler.step()
        mean = sum(epoch_losses) / len(epoch_losses)
        log_event("info", "epoch", f"ESPnet SVS epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in generator.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "espnet-svs-visinger2-generator"})
    save_file({k: v.detach().float().cpu().contiguous() for k, v in discriminator.state_dict().items()}, str(final / DISCRIMINATOR_FILE),
              metadata={"format": "espnet-svs-visinger2-discriminator"})
    (final / "adapter_config.json").write_text(json.dumps({
        "backend": "espnet_svs", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
        "kind": "full fine-tune of the VISinger 2 generator (adapter_model) and its discriminator (to continue training)",
        "singers": sorted({i["singer"] for i in items}), "terms": TERMS,
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "ESPnet SVS fine-tuned.", {"adapter": str(final), "steps": step, "peak_vram_gib": round(peak, 2)})


def generate_espnet_svs(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch

    section = config.espnet_svs
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    parsed = parse_score(section.notes, section.note_durations, section.note_phones, section.note_slurs, section.phones,
                         section.phone_durations, runtime.token_list, "espnet_svs score", pitch_shift=section.pitch_shift)
    arrays = score_arrays(parsed, runtime.token_list)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        load_generator(runtime, adapter)
    freeze_loaded_model(runtime.model.eval())
    with optimize_loaded_model(runtime.model, config, device=device, log_event=log_event, mode="generate"):
        wave = sing(runtime, arrays, runtime.singers[section.singer], section.noise_scale, section.noise_scale_dur)
    configured = config.eval.audio_output or (run_dir / "espnet_svs.wav")
    output = configured if configured.suffix else configured / "espnet_svs.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "score_seconds": parsed["seconds"], "notes": len(parsed["score"][1]),
               "phones": len(parsed["phones"]), "timed_by": "phone durations" if parsed["label"] is not None else "predicted durations",
               "singer": section.singer, "pitch_shift": section.pitch_shift, "adapter": str(adapter) if adapter else None,
               "rms": float((wave**2).mean() ** 0.5)}
    log_event("info", "sample", "ESPnet SVS sang the score.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
