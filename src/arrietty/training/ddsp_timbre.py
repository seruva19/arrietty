"""Trainer and timbre transfer for DDSP (magenta/ddsp's solo-instrument autoencoder, restated in PyTorch).

Training is `ddsp_run --mode=train --restore_dir=<release>` with the release's operative config:

* the whole model trains (`Trainer` optimises `model.trainable_variables`: the decoder and the reverb impulse response);
* loss `SpectralLoss(fft_sizes=(2048, ..., 64), mag_weight=1, logmag_weight=1, loss_type='L1')` between each 4 s window
  and the synthesiser's output, the noise synthesiser drawing fresh uniform noise every call;
* `tf.keras.optimizers.Adam` on `ExponentialDecay(learning_rate, 10000, 0.98)` of the optimiser's iteration count,
  gradients clipped by global norm (`Trainer.grad_clip_norm` 3), float32. Restoring the release restores the Adam slots
  and iteration count it carries (`resume_optimizer`, the default).

Timbre transfer follows the colab's inference script: 16 kHz mono audio; `compute_audio_features` (CREPE with Viterbi
and loudness, both centre-padded); `time_steps = int(len / 64)` and the audio cut to `64 * time_steps`; f0 multiplied by
2^(key_shift / 12) and clipped at MIDI 110; the model re-bound to that length. The colab also binds
`oscillator_bank.use_angular_cumsum = True`, but `Harmonic` passes its own `use_angular_cumsum=False` to that call and
gin never overrides an argument given at the call site, so the plain float32 cumulative
sum runs here too. The
colab's optional auto-adjust (register and loudness quantile matching from `dataset_statistics.pkl`) is not restated.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.ddsp_timbre import FRAME_RATE, HOP, LR_DECAY_RATE, LR_DECAY_STEPS, MAX_F0_HZ, SAMPLE_RATE
from arrietty.assets.ddsp_timbre import CODE, MODEL_SAFETENSORS, OPTIMIZER_SAFETENSORS, RELEASES, variant_dir
from arrietty.training.ddsp_timbre_data import batch_order, load_audio, prepare_examples, read_clips
from arrietty.training.ddsp_timbre_runtime import Crepe, KerasAdam, build_autoencoder, clip_by_global_norm, spectral_loss

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FIXED_EXAMPLES = 8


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
        raise ConfigError(f"No DDSP timbre fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_release(root: Path, variant: str) -> tuple[dict, dict, int]:
    """(model state, Adam slots, iteration count) of a provisioned release."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    target = variant_dir(root, variant)
    with safe_open(str(target / OPTIMIZER_SAFETENSORS), framework="pt") as handle:
        iterations = int(handle.metadata()["iterations"])
    return load_file(str(target / MODEL_SAFETENSORS)), load_file(str(target / OPTIMIZER_SAFETENSORS)), iterations


def uniform_noise(shape: tuple[int, int], device: Any, generator: Any = None) -> Any:
    """`tf.random.uniform(shape, -1, 1)`, the draw inside `FilteredNoise.get_signal`."""
    import torch

    return torch.rand(shape, device=device, generator=generator) * 2.0 - 1.0


def fixed_loss(model: Any, batch: dict[str, Any], device: Any, seeds: range = range(4)) -> float:
    """The spectral loss on the first examples with fixed noise draws, averaged (for before/after comparisons)."""
    import torch

    audio = torch.from_numpy(batch["audio"][:FIXED_EXAMPLES]).to(device)
    f0 = torch.from_numpy(batch["f0_hz"][:FIXED_EXAMPLES]).to(device)
    was = model.training
    model.eval()
    total = 0.0
    with torch.no_grad():
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(1000 + seed)
            total += float(spectral_loss(audio, model(audio, f0, uniform_noise(tuple(audio.shape), device, generator))["audio_synth"]))
    model.train(was)
    return total / len(seeds)


def train_ddsp_timbre(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    section = config.ddsp_timbre
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    state, slots, iterations = load_release(config.trainer.checkpoints_dir, config.trainer.model_variant)
    model = build_autoencoder(state, device=device).train()
    crepe = Crepe(device)
    started = time.time()
    batch, stats = prepare_examples(crepe, read_clips(config), section.example_seconds, section.hop_seconds)
    del crepe
    prep_seconds = time.time() - started
    batch_size = max(1, config.trainer.batch_size)
    steps = max(1, config.trainer.epochs * max(1, stats["examples"] // batch_size))
    optimizer = KerasAdam(dict(model.named_parameters()), config.trainer.learning_rate, LR_DECAY_STEPS, LR_DECAY_RATE)
    if section.resume_optimizer:
        optimizer.load_slots(slots, iterations)
    before = fixed_loss(model, batch, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native DDSP timbre transfer.", {
        **stats, "prep_seconds": round(prep_seconds, 1), "steps": steps, "batch_size": batch_size,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "resumed_iterations": optimizer.iterations, "fixed_spectral_loss_before": round(before, 5),
    })

    started = time.time()
    audio_all, f0_all = torch.from_numpy(batch["audio"]), torch.from_numpy(batch["f0_hz"])
    losses: list[float] = []
    for step, ids in enumerate(batch_order(stats["examples"], batch_size, steps, rng), start=1):
        audio, f0 = audio_all[ids].to(device), f0_all[ids].to(device)
        out = model(audio, f0, uniform_noise(tuple(audio.shape), device))
        loss = spectral_loss(audio, out["audio_synth"])
        if not torch.isfinite(loss):
            raise ConfigError(f"DDSP timbre loss is not finite at step {step}")
        model.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = clip_by_global_norm(list(model.parameters()), config.trainer.max_grad_norm) if config.trainer.max_grad_norm > 0 else math.nan
        lr = optimizer.step()
        losses.append(float(loss.detach()))
        update_metrics(step, steps, {"loss": losses[-1], "grad_norm": grad_norm, "learning_rate": lr})
        if step % max(1, config.trainer.log_every) == 0 or step == steps:
            window = losses[-max(1, config.trainer.log_every):]
            log_event("info", "step", f"DDSP timbre step {step}/{steps}: loss={sum(window) / len(window):.5f}", {"loss": sum(window) / len(window)})
    train_seconds = time.time() - started
    after = fixed_loss(model, batch, device)

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "ddsp-timbre-autoencoder"})
    save_file(optimizer.slots(), str(final / OPTIMIZER_SAFETENSORS), metadata={"iterations": str(optimizer.iterations)})
    folder, release_step, _ = RELEASES[config.trainer.model_variant]
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "ddsp_timbre", "variant": config.trainer.model_variant, "base": f"{folder} ckpt-{release_step}",
        "code": f"{CODE[0]}@{CODE[1]}", "iterations": optimizer.iterations, "steps": steps,
        "fixed_spectral_loss_before": before, "fixed_spectral_loss_after": after,
        "kind": "full fine-tune of the DDSP decoder and reverb (PyTorch restatement of the TensorFlow model)",
        "terms": "Apache-2.0 (magenta/ddsp); release checkpoints carry no separate licence file",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "DDSP timbre model fine-tuned.", {
        "adapter": str(final), "steps": steps, "train_seconds": round(train_seconds, 1), "peak_vram_gb": round(peak, 2),
        "fixed_spectral_loss_before": round(before, 5), "fixed_spectral_loss_after": round(after, 5)})


def load_model_for_generation(config: RunConfig, device: Any) -> tuple[Any, Path | None]:
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        state, _, _ = load_release(config.trainer.checkpoints_dir, config.trainer.model_variant)
        return build_autoencoder(state, device=device).eval(), None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The DDSP timbre adapter was trained from {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    return build_autoencoder(load_file(str(adapter / ADAPTER_FILE)), device=device).eval(), adapter


def transfer(model: Any, crepe: Any, audio: Any, key_shift: float, device: Any, generator: Any = None) -> tuple[Any, dict[str, Any]]:
    """The colab's inference on one 16 kHz recording: (float32 samples, facts)."""
    import numpy as np
    import torch

    time_steps = int(len(audio) / HOP)
    if time_steps < 2:
        raise ConfigError("The DDSP timbre source is shorter than 8 ms")
    n_samples = time_steps * HOP
    f0, confidence = crepe.f0(audio, "center")
    f0 = np.clip(f0[:time_steps] * 2.0 ** (key_shift / 12.0), 0.0, MAX_F0_HZ).astype(np.float32)
    with torch.no_grad():
        wave = model(torch.from_numpy(audio[None, :n_samples]).to(device), torch.from_numpy(f0[None]).to(device),
                     uniform_noise((1, n_samples), device, generator), time_steps=time_steps)["audio_synth"]
    return wave[0].float().cpu().numpy(), {"time_steps": time_steps, "voiced_fraction": float(np.mean(confidence[:time_steps] > 0.5))}


def generate_ddsp_timbre(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.ddsp_timbre
    if section.source_path is None:
        raise ConfigError("ddsp_timbre.source_path is required: timbre transfer re-synthesises a recording's pitch and loudness")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, adapter = load_model_for_generation(config, device)
    freeze_loaded_model(model)
    audio = load_audio(Path(section.source_path))
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        wave, facts = transfer(model, Crepe(device), audio, section.key_shift, device)
    configured = config.eval.audio_output or (run_dir / "ddsp_timbre.wav")
    output = configured if configured.suffix else configured / "ddsp_timbre.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "source_seconds": len(audio) / SAMPLE_RATE,
               "adapter": str(adapter) if adapter else None, "key_shift": section.key_shift, "frame_rate": FRAME_RATE,
               "rms": float(np.sqrt(np.mean(np.square(wave)))), "peak": float(np.abs(wave).max()), **facts}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "DDSP re-synthesised the source in the model's timbre.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
