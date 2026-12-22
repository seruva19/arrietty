"""Full-model training and reference-audio reconstruction for the NSynth spectral baseline."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.nsynth import SOURCE_REPO, TERMS, variant_dir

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


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    found = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not found:
        raise ConfigError(f"No NSynth fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return found[-1].parent


def load_nsynth(config: RunConfig, device: Any, adapter: Path | None = None) -> Any:
    from safetensors.torch import load_file
    from arrietty.training.nsynth_runtime import build_model, load_state

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    source = adapter / ADAPTER_FILE if adapter else root / "model.safetensors"
    if not source.is_file():
        raise ConfigError(f"NSynth checkpoint missing under {root}; run download-checkpoints")
    model = build_model()
    load_state(model, load_file(str(source)))
    return model.to(device)


def _fixed_loss(model: Any, fixed: list[Any], device: Any) -> float:
    import torch
    from arrietty.training.nsynth_data import batch_examples
    from arrietty.training.nsynth_runtime import reconstruction_loss

    was = model.training
    model.eval()
    with torch.no_grad():
        inputs, pitches = batch_examples(fixed, list(range(len(fixed))), device)
        value = float(reconstruction_loss(model, inputs, pitches))
    model.train(was)
    return value


def train_nsynth(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file
    from arrietty.training.nsynth_data import batch_examples, read_examples
    from arrietty.training.nsynth_runtime import TFAdam, reconstruction_loss

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    rows = read_examples(config)
    model = load_nsynth(config, device)
    optimizer_state = None
    if config.nsynth.restore_optimizer:
        from safetensors.torch import load_file
        optimizer_state = load_file(str(variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant) /
                                             "optimizer.safetensors"))
    optimizer = TFAdam(model.named_parameters(), config.trainer.learning_rate, state=optimizer_state)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    steps_per_epoch = max(1, math.ceil(len(rows) / (batch_size * accumulation)))
    total = steps_per_epoch * max(1, config.trainer.epochs)
    fixed = rows[:min(8, len(rows))]
    before = _fixed_loss(model, fixed, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native NSynth baseline full fine-tune.", {
        "examples": len(rows), "steps": total, "batch_size": batch_size, "fixed_loss_before": before,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
    })
    started = time.time()
    model.train()
    step = 0
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: (*tuple(model.encoder), *tuple(model.decoder))):
        stream: list[int] = []
        for epoch in range(1, max(1, config.trainer.epochs) + 1):
            epoch_losses = []
            for _ in range(steps_per_epoch):
                optimizer.zero_grad()
                loss = None
                for _ in range(accumulation):
                    while len(stream) < batch_size:
                        order = list(range(len(rows)))
                        rng.shuffle(order)
                        stream.extend(order)
                    ids, stream = stream[:batch_size], stream[batch_size:]
                    inputs, pitches = batch_examples(rows, ids, device)
                    loss = reconstruction_loss(model, inputs, pitches)
                    if not torch.isfinite(loss):
                        raise ConfigError(f"NSynth loss is not finite at step {step + 1}")
                    (loss / accumulation).backward()
                if config.trainer.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.trainer.max_grad_norm)
                optimizer.step()
                step += 1
                value = float(loss.detach())
                epoch_losses.append(value)
                update_metrics(step, total, {"loss": value, "epoch": float(epoch)})
            mean = sum(epoch_losses) / len(epoch_losses)
            log_event("info", "epoch", f"NSynth epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
    after = _fixed_loss(model, fixed, device)
    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({key: value.detach().float().cpu().contiguous() for key, value in model.state_dict().items()},
              str(final / ADAPTER_FILE), metadata={"format": "nsynth-baseline-full-finetune"})
    save_file(optimizer.state(), str(final / "optimizer.safetensors"),
              metadata={"format": "nsynth-tf-adam"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "nsynth", "variant": config.trainer.model_variant, "steps": step,
        "base": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}", "kind": "full spectral-autoencoder fine-tune", "terms": TERMS,
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "NSynth baseline fine-tuned.", {
        "adapter": str(final), "steps": step, "fixed_loss_before": before, "fixed_loss_after": after,
        "train_seconds": round(time.time() - started, 1), "peak_vram_gb": round(peak, 3),
    })


def generate_nsynth(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from arrietty.training.nsynth_data import AUDIO_LENGTH, FREQ_BINS, HOP_LENGTH, N_FFT, SAMPLE_RATE, load_wave, spectrogram

    device = torch.device(config.trainer.device)
    # Decode user conditioning before loading a large checkpoint. Existence at
    # config time does not establish that the media is readable audio.
    source_spec = spectrogram(load_wave(Path(config.nsynth.source_audio)))
    other_spec = (
        spectrogram(load_wave(Path(config.nsynth.source_audio_end)))
        if config.nsynth.source_audio_end is not None else None
    )
    adapter = _adapter_dir(Path(config.eval.adapter_path)) if config.eval.adapter_path else None
    if adapter:
        metadata = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if metadata.get("variant") != config.trainer.model_variant:
            raise ConfigError("NSynth adapter variant does not match trainer.model_variant")
    model = freeze_loaded_model(load_nsynth(config, device, adapter).eval())
    source = torch.from_numpy(source_spec).unsqueeze(0).to(device)
    pitch = torch.tensor([config.nsynth.target_pitch], dtype=torch.long, device=device)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: (*tuple(model.encoder), *tuple(model.decoder)), mode="generate"), torch.no_grad():
        latent = model.encode(source)
        if other_spec is not None:
            other = torch.from_numpy(other_spec).unsqueeze(0).to(device)
            alpha = config.nsynth.interpolation_alpha
            latent = latent * (1.0 - alpha) + model.encode(other) * alpha
        decoded = model.decode(latent, pitch)[0, 0].cpu().numpy()
    magnitude = 10 ** (((decoded - 1.0) * 120.0) / 20.0)
    magnitude = np.pad(magnitude, ((0, 1), (0, 0)))
    wave = librosa.griffinlim(magnitude, n_iter=config.nsynth.griffin_lim_iters, hop_length=HOP_LENGTH,
                              win_length=N_FFT, n_fft=N_FFT, center=True,
                              random_state=config.eval.seed)
    # The released decoder emits the power-of-two-padded 256-frame grid while
    # the original four-second input has 251 STFT frames.  Asking librosa to
    # force ``length=64000`` inside Griffin-Lim makes its reconstructed STFT and
    # phase buffer disagree (513x251 versus 513x256).  Upstream reconstructs the
    # padded grid first; Arrietty then normalizes the public artifact to the
    # exact 64,000-sample dataset contract.
    wave = np.pad(wave[:AUDIO_LENGTH], (0, max(0, AUDIO_LENGTH - wave.size)))
    peak = float(np.abs(wave).max())
    if peak > 0:
        wave = wave / peak
    output = config.eval.audio_output or (run_dir / "nsynth.wav")
    output = output if output.suffix else output / "nsynth.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.asarray(wave, np.float32), SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "source": str(config.nsynth.source_audio), "target_pitch": config.nsynth.target_pitch,
               "seconds": AUDIO_LENGTH / SAMPLE_RATE, "griffin_lim_iters": config.nsynth.griffin_lim_iters,
               "rms": float(np.sqrt(np.mean(np.square(wave)))), "adapter": str(adapter) if adapter else None,
               "frequency_bins": FREQ_BINS}
    log_event("info", "sample", "NSynth reconstructed a pitch-conditioned instrument note.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
