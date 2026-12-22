"""Trainer and MIDI rendering for DDSP-Piano (lrenault/ddsp-piano v2, restated in PyTorch).

Training is `train_single_phase.py --restore <release> --phase 1` with `configs/maestro-v2.gin`:

* phase 1 trains the context network, the per-voice network and the reverb embeddings (`alternate_training(first_phase=
  True)`: exactly the 96 variables whose Adam slots the release carries); the tuning model and note release stay frozen;
* loss `SpectralLoss(L1, mag_weight=1, logmag_weight=1)` on 3 s segments (the v2 config adds no regulariser), each voice's
  noise synthesiser drawing fresh uniform noise;
* ddsp's `Trainer`: Adam on `ExponentialDecay(learning_rate, 10000, 0.98)` of the iteration count, gradients clipped by
  global norm 3, float32. Restoring the release restores the legacy Adam slots and iteration 225000 (`resume_optimizer`).

Rendering follows `synthesize_midi_file.py`: note_seq's MIDI with sustain applied, the sequence padded to whole seconds,
0.5 s of silent warm-up prepended (so the recurrent layers settle) and cut from the output, `%inference = True` (angular
phase accumulation), 24 kHz.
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
from arrietty.configs.ddsp_piano import LR_DECAY_RATE, LR_DECAY_STEPS, MAESTRO_YEARS, SAMPLE_RATE
from arrietty.assets.ddsp_piano import CODE, MODEL_SAFETENSORS, OPTIMIZER_SAFETENSORS, RELEASES, variant_dir
from arrietty.training.ddsp_piano_data import batch_order, load_midi_for_synthesis, prepare_segments, read_pairs
from arrietty.training.ddsp_piano_runtime import N_SYNTHS, build_piano_model
from arrietty.training.ddsp_timbre_runtime import KerasAdam, clip_by_global_norm, spectral_loss

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FIXED_EXAMPLES = 6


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
        raise ConfigError(f"No DDSP-Piano fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_release(root: Path, variant: str) -> tuple[dict, dict, int]:
    """(model state, Adam slots, iteration count) of a provisioned release."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    target = variant_dir(root, variant)
    with safe_open(str(target / OPTIMIZER_SAFETENSORS), framework="pt") as handle:
        iterations = int(handle.metadata()["iterations"])
    return load_file(str(target / MODEL_SAFETENSORS)), load_file(str(target / OPTIMIZER_SAFETENSORS)), iterations


def piano_ids(piano_model: int, rows: int, device: Any) -> Any:
    import torch

    return torch.full((rows, 1), int(piano_model), dtype=torch.long, device=device)


def fixed_loss(model: Any, batch: dict[str, Any], piano_model: int, device: Any, seeds: range = range(2)) -> float:
    """The spectral loss on the first segments with fixed noise draws, averaged (for before/after comparisons)."""
    import torch

    audio = torch.from_numpy(batch["audio"][:FIXED_EXAMPLES]).to(device)
    conditioning = torch.from_numpy(batch["conditioning"][:FIXED_EXAMPLES]).to(device)
    pedal = torch.from_numpy(batch["pedal"][:FIXED_EXAMPLES]).to(device)
    was = model.training
    model.eval()
    total = 0.0
    with torch.no_grad():
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(1000 + seed)
            out = model(conditioning, pedal, piano_ids(piano_model, audio.shape[0], device), generator=generator)
            total += float(spectral_loss(audio, out["audio_synth"]))
    model.train(was)
    return total / len(seeds)


def train_ddsp_piano(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    section = config.ddsp_piano
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    state, slots, iterations = load_release(config.trainer.checkpoints_dir, config.trainer.model_variant)
    model = build_piano_model(state, device=device).train()
    started = time.time()
    batch, stats = prepare_segments(read_pairs(config), section.segment_seconds, section.segment_overlap)
    prep_seconds = time.time() - started
    batch_size = max(1, config.trainer.batch_size)
    steps = max(1, config.trainer.epochs * max(1, stats["segments"] // batch_size))
    params = model.trainable_named_parameters()
    optimizer = KerasAdam(params, config.trainer.learning_rate, LR_DECAY_STEPS, LR_DECAY_RATE)
    if section.resume_optimizer:
        optimizer.load_slots(slots, iterations)
    before = fixed_loss(model, batch, section.piano_model, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native DDSP-Piano fine-tuning.", {
        **stats, "prep_seconds": round(prep_seconds, 1), "steps": steps, "batch_size": batch_size,
        "piano_model": section.piano_model, "piano_year": MAESTRO_YEARS[section.piano_model],
        "trainable_parameters": sum(p.numel() for p in params.values()), "resumed_iterations": optimizer.iterations,
        "learning_rate_now": optimizer.learning_rate(), "fixed_spectral_loss_before": round(before, 5),
    })

    started = time.time()
    audio_all, conditioning_all, pedal_all = (torch.from_numpy(batch[k]) for k in ("audio", "conditioning", "pedal"))
    ids = piano_ids(section.piano_model, batch_size, device)
    losses: list[float] = []
    for step, rows in enumerate(batch_order(stats["segments"], batch_size, steps, rng), start=1):
        audio, conditioning, pedal = audio_all[rows].to(device), conditioning_all[rows].to(device), pedal_all[rows].to(device)
        out = model(conditioning, pedal, ids)
        loss = spectral_loss(audio, out["audio_synth"])
        if not torch.isfinite(loss):
            raise ConfigError(f"DDSP-Piano loss is not finite at step {step}")
        model.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = clip_by_global_norm(list(params.values()), config.trainer.max_grad_norm) if config.trainer.max_grad_norm > 0 else math.nan
        lr = optimizer.step()
        losses.append(float(loss.detach()))
        update_metrics(step, steps, {"loss": losses[-1], "grad_norm": grad_norm, "learning_rate": lr})
        if step % max(1, config.trainer.log_every) == 0 or step == steps:
            window = losses[-max(1, config.trainer.log_every):]
            log_event("info", "step", f"DDSP-Piano step {step}/{steps}: loss={sum(window) / len(window):.5f}", {"loss": sum(window) / len(window)})
    train_seconds = time.time() - started
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    after = fixed_loss(model, batch, section.piano_model, device)

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "ddsp-piano-v2"})
    save_file(optimizer.slots(), str(final / OPTIMIZER_SAFETENSORS), metadata={"iterations": str(optimizer.iterations)})
    prefix, release_step, _ = RELEASES[config.trainer.model_variant]
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "ddsp_piano", "variant": config.trainer.model_variant, "base": f"{prefix} (step {release_step})",
        "code": f"{CODE[0]}@{CODE[1]}", "piano_model": section.piano_model, "iterations": optimizer.iterations, "steps": steps,
        "fixed_spectral_loss_before": before, "fixed_spectral_loss_after": after,
        "kind": "full fine-tune of DDSP-Piano's phase-1 variables (PyTorch restatement of the TensorFlow model)",
        "terms": "Apache-2.0 by inclusion (lrenault/ddsp-piano); release trained on MAESTRO v3 (CC BY-NC-SA 4.0)",
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "DDSP-Piano fine-tuned.", {
        "adapter": str(final), "steps": steps, "train_seconds": round(train_seconds, 1), "peak_vram_gb": round(peak, 2),
        "fixed_spectral_loss_before": round(before, 5), "fixed_spectral_loss_after": round(after, 5)})


def load_model_for_generation(config: RunConfig, device: Any) -> tuple[Any, Path | None, dict[str, Any]]:
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        state, _, _ = load_release(config.trainer.checkpoints_dir, config.trainer.model_variant)
        return build_piano_model(state, device=device).eval(), None, {}
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"The DDSP-Piano adapter was trained from {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    return build_piano_model(load_file(str(adapter / ADAPTER_FILE)), device=device).eval(), adapter, settings


def render(model: Any, midi_path: Path, piano_model: int, device: Any, warm_up_seconds: float, max_seconds: float | None = None,
           generator: Any = None) -> tuple[Any, dict[str, Any]]:
    """`synthesize_midi_file.py` on one MIDI file: (float32 samples after the warm-up, facts)."""
    import torch

    inputs = load_midi_for_synthesis(midi_path, duration=max_seconds, warm_up_seconds=warm_up_seconds, n_synths=N_SYNTHS)
    if inputs["target_frames"] < 1:
        raise ConfigError(f"The MIDI file has no notes to render: {midi_path}")
    with torch.no_grad():
        out = model(torch.from_numpy(inputs["conditioning"]).to(device), torch.from_numpy(inputs["pedal"]).to(device),
                    piano_ids(piano_model, 1, device), generator=generator, angular=True)
    wave = out["audio_synth"][0, int(warm_up_seconds * SAMPLE_RATE):].float().cpu().numpy()
    facts = {"frames": int(inputs["conditioning"].shape[1]), "notes": len(inputs["sequence"].notes),
             "midi_seconds": round(inputs["sequence"].total_time, 3), "rendered_seconds": inputs["target_frames"] / 250}
    return wave, facts


def generate_ddsp_piano(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.ddsp_piano
    if section.midi_path is None:
        raise ConfigError("ddsp_piano.midi_path is required: DDSP-Piano renders a MIDI performance")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, adapter, settings = load_model_for_generation(config, device)
    freeze_loaded_model(model.eval())
    if adapter is not None and settings.get("piano_model") not in (None, section.piano_model):
        log_event("warning", "piano_model", f"The adapter was fine-tuned as piano model {settings['piano_model']}; rendering as {section.piano_model}.", None)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        wave, facts = render(model, Path(section.midi_path), section.piano_model, device, section.warm_up_seconds, section.max_seconds)
    configured = config.eval.audio_output or (run_dir / "ddsp_piano.wav")
    output = configured if configured.suffix else configured / "ddsp_piano.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(wave, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "sample_rate": SAMPLE_RATE, "adapter": str(adapter) if adapter else None,
               "piano_model": section.piano_model, "rms": float(np.sqrt(np.mean(np.square(wave)))), "peak": float(np.abs(wave).max()), **facts}
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log_event("info", "sample", "DDSP-Piano rendered the MIDI performance.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
