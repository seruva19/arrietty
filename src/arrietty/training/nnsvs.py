"""Trainer and synthesis for NNSVS.

Training fine-tunes the release's acoustic model as ENUNU Training Kit fine-tunes a base: every parameter of
`NPSSMDNMultistreamParametricModel` starts from the base weights and trains, with a fresh optimizer. The time-lag and
duration models stay the release's (the kit trains them too, but they need score-aligned labels besides the
phone-aligned ones; synthesis keeps using the released ones).

The objective is upstream's `nnsvs.bin.train_acoustic.train_step`, branch `MULTISTREAM_HYBRID`, restated term for term:

* teacher-forced forward `model(x, lengths, y)` returning, per stream, (mgc, lf0, vuv, bap);
* a denoising stream (MGC and BAP, DDPM with a random step per utterance) contributes |noise - predicted noise|, the
  others (the residual log-F0 decoder, V/UV) |prediction - target|, on non-padded frames only;
* the element-wise L1 values of all streams are summed and divided by their total count (`stream_wise_loss: false`);
  `pitch_reg_weight` is 0 in the release's config, so the residual-F0 regulariser is absent.

Optimisation follows the release's `train.optim`: schedule-free RAdam (betas (0.92, 0.98), weight decay 1e-4),
gradient norm clipped at 3 (a non-finite norm skips the step, as upstream does), no decay. The learning rate comes from
`trainer.learning_rate`; the release used 1e-3, while the example config uses 3e-4. Schedule-free keeps a training
sequence and an averaged sequence of weights: upstream switches the optimizer to `.eval()` before evaluating, and so
does this trainer before measuring or saving - the saved weights are the averaged ones synthesis uses.

Synthesis is upstream's `SPSVS.svs` (time-lag, duration, acoustic with 100-step DDPM sampling, GV post-filter, WORLD).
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
from arrietty.configs.nnsvs import BETAS, SAMPLE_RATE, STREAM_SIZES
from arrietty.assets.nnsvs import BASE_DIR, CODE, QUESTION_FILE, WEIGHTS_REPO
from arrietty.training.nnsvs_data import BATCH_MAX_FRAMES, batch_by_frames, collate, prepare_corpus, read_rows
from arrietty.training.nnsvs_runtime import build_engine, build_model, checkpoint_root, load_vendor, scalers, score_labels, synthesize, vendor_root

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
STREAMS = ("mgc", "lf0", "vuv", "bap")


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def objective(model: Any, x: Any, y: Any, lengths: Any) -> tuple[Any, dict[str, Any]]:
    """`train_step`'s multistream loss: (mean element-wise L1 over all streams, per-stream means)."""
    import torch

    mask = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]).unsqueeze(-1)
    predictions, _ = model(x, lengths, y)
    targets = torch.split(y, list(STREAM_SIZES), dim=-1)
    total, count, parts = 0.0, 0, {}
    for name, prediction, target in zip(STREAMS, predictions, targets):
        if isinstance(prediction, tuple) and len(prediction) == 2:  # DDPM: (noise, predicted noise)
            noise, estimate = prediction
            error = (noise.masked_select(mask) - estimate.masked_select(mask)).abs()
        elif isinstance(prediction, tuple):
            raise ConfigError(f"NNSVS stream {name} is a mixture density output; the release's acoustic model has none")
        else:
            error = (prediction.masked_select(mask) - target.masked_select(mask)).abs()
        total = total + error.sum()
        count += error.numel()
        parts[name] = error.mean()
    return total / count, parts


def seeded_loss(model: Any, corpus: list[dict[str, Any]], device: Any, seeds: tuple[int, ...] = (0, 1, 2, 3)) -> dict[str, float]:
    """The objective on fixed utterances in eval mode, averaged over fixed diffusion seeds (steps and noise)."""
    import torch

    was_training = model.training
    model.eval()
    x, y, lengths = collate(corpus, device)
    totals: dict[str, float] = {}
    with torch.no_grad():
        for seed in seeds:
            torch.manual_seed(seed)
            loss, parts = objective(model, x, y, lengths)
            for key, value in {"loss": loss, **parts}.items():
                totals[key] = totals.get(key, 0.0) + float(value) / len(seeds)
    model.train(was_training)
    return totals


def train_nnsvs(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import schedulefree
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    upstream = load_vendor(vendor_root(config))
    root = checkpoint_root(config)
    scale = scalers(upstream, root)
    started = time.time()
    corpus = prepare_corpus(upstream, root / QUESTION_FILE, read_rows(config), scale["in_acoustic"], scale["out_acoustic"])
    prepare_seconds = time.time() - started
    model = build_model(root, "acoustic").to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = schedulefree.RAdamScheduleFree(trainable, lr=config.trainer.learning_rate, betas=BETAS,
                                               weight_decay=config.trainer.weight_decay)
    lengths = [item["frames"] for item in corpus]
    per_epoch = len(batch_by_frames(lengths, BATCH_MAX_FRAMES, random.Random(0)))
    total = max(1, per_epoch * config.trainer.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log_event("info", "launch", "Launching arrietty-native NNSVS.", {
        "utterances": len(corpus), "frames": lengths, "feature_seconds": round(prepare_seconds, 1), "steps": total,
        "trainable_parameters": sum(p.numel() for p in trainable),
    })

    step, skipped, started = 0, 0, time.time()
    model.train()
    optimizer.train()
    for epoch in range(1, config.trainer.epochs + 1):
        batches = batch_by_frames(lengths, BATCH_MAX_FRAMES, rng)
        rng.shuffle(batches)
        sums: dict[str, float] = {}
        for batch in batches:
            x, y, batch_lengths = collate([corpus[i] for i in batch], device)
            loss, parts = objective(model, x, y, batch_lengths)
            if not torch.isfinite(loss):
                raise ConfigError(f"NNSVS loss is not finite at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
            if torch.isfinite(norm):
                optimizer.step()
            else:
                skipped += 1
            step += 1
            values = {"loss": float(loss.detach()), **{k: float(v.detach()) for k, v in parts.items()}, "grad_norm": float(norm)}
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value / len(batches)
            update_metrics(step, total, {**values, "epoch": float(epoch)})
        text = " ".join(f"{k}={v:.4f}" for k, v in sums.items() if k != "loss")
        log_event("info", "epoch", f"NNSVS epoch {epoch}/{config.trainer.epochs}: loss={sums.get('loss', math.nan):.6f} {text}", sums)
    optimizer.eval()  # the averaged weights, which upstream evaluates and saves
    model.eval()
    train_seconds = time.time() - started

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "nnsvs-acoustic-model"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "nnsvs", "variant": config.trainer.model_variant, "utterances": [item["name"] for item in corpus],
        "base": f"{WEIGHTS_REPO[0]}@{WEIGHTS_REPO[1]} {BASE_DIR}", "code": f"{CODE[0]}@{CODE[1]}", "sample_rate": SAMPLE_RATE,
        "kind": "full fine-tune of the acoustic model (NPSSMDNMultistreamParametricModel); time-lag and duration models are the release's",
        "terms": "base models: public distribution, commercial use and redistribution permitted (Canon/nnsvs-wavehax-base THIRD_PARTY_LICENSES.md); code MIT",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "NNSVS acoustic model fine-tuned.", {
        "adapter": str(final), "steps": step, "skipped_steps": skipped, "train_seconds": round(train_seconds, 1), "peak_vram_gb": round(peak, 2)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No NNSVS fine-tuned acoustic model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def load_adapter_state(config: RunConfig) -> tuple[dict | None, Path | None]:
    from safetensors.torch import load_file

    if config.eval.adapter_path is None:
        return None, None
    adapter = _adapter_dir(Path(config.eval.adapter_path))
    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if settings.get("backend") != "nnsvs" or settings.get("variant") != config.trainer.model_variant:
        raise ConfigError(f"{adapter} is not an NNSVS {config.trainer.model_variant} acoustic model")
    return load_file(str(adapter / ADAPTER_FILE)), adapter


def generate_nnsvs(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    section = config.nnsvs
    if section.score_path is None:
        raise ConfigError("nnsvs.score_path is required: NNSVS sings a given MusicXML score or full-context labels")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    upstream = load_vendor(vendor_root(config))
    root = checkpoint_root(config)
    state, adapter = load_adapter_state(config)
    engine = build_engine(upstream, root, device, acoustic_state=state)
    freeze_loaded_model(engine.acoustic_model)
    labels = score_labels(Path(section.score_path), section.key_shift, run_dir / "scores")
    started = time.time()
    with optimize_loaded_model(engine.acoustic_model, config, device=device, log_event=log_event, mode="generate"):
        wav, rate = synthesize(engine, labels, section.vuv_threshold)
    seconds = time.time() - started
    configured = config.eval.audio_output or (run_dir / "nnsvs.wav")
    output = configured if configured.suffix else configured / "nnsvs.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav).reshape(-1)
    sf.write(str(output), wav, rate, subtype="PCM_16")
    audio = wav.astype(np.float64) / 32768.0
    payload = {"path": str(output), "seconds": len(wav) / rate, "score_seconds": labels.end_times[-1] / 1e7,
               "synthesis_seconds": round(seconds, 1), "key_shift": section.key_shift, "adapter": str(adapter) if adapter else None,
               "rms": float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0}
    log_event("info", "sample", "NNSVS sang.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
