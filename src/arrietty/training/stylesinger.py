"""Trainer and generation for StyleSinger.

Training is `StyleSingerTask`'s objective past the checkpoint's step, where every scheduled term is on: mel L1 and SSIM,
phone and sentence durations, the DiffSinger shallow diffusion, the style quantiser's commitment and attention guide, and
both pitch diffusions. The acoustic model is fine-tuned whole, as upstream continues training from a checkpoint
(`load_ckpt`). The encoders and the vocoder stay
frozen. Clips are prepared once and each epoch visits every clip.

Generation follows `inference/StyleSinger.py`: the reference recording gives the mel, pitch and embeddings; the score gives
phones and notes; durations, pitch and mel are predicted; NSF-HiFiGAN renders 48 kHz audio with the predicted pitch.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.stylesinger import GLOBAL_STEP, SAMPLE_RATE
from arrietty.assets.stylesinger import REPO
from arrietty.training.stylesinger_data import collate, parse_score, prepare_item, prepare_reference, read_items
from arrietty.training.stylesinger_runtime import acoustic_losses, build_runtime, encode_phones, phone_set, synthesize, total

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


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No fine-tuned StyleSinger acoustic model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def train_stylesinger(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    runtime = build_runtime(config, device, vocoder=False)
    items = read_items(config, phone_set(runtime.upstream))
    prepared = [prepare_item(runtime, item) for item in items]
    model = runtime.model
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, betas=(0.9, 0.98), weight_decay=config.trainer.weight_decay)
    batch_size = max(1, config.trainer.batch_size)
    batches = math.ceil(len(prepared) / batch_size)
    steps = max(1, batches * config.trainer.epochs)
    log_event("info", "launch", "Launching arrietty-native StyleSinger.", {
        "clips": len(prepared), "seconds": round(sum(p["seconds"] for p in prepared), 1),
        "trainable_parameters": sum(p.numel() for p in parameters), "f0_extractor": config.stylesinger.f0_extractor,
    })

    step = 0
    for epoch in range(1, config.trainer.epochs + 1):
        order = list(range(len(prepared)))
        rng.shuffle(order)
        epoch_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            batch = collate([prepared[i] for i in order[start:start + batch_size]], device)
            terms = acoustic_losses(runtime, batch, GLOBAL_STEP + step + 1)
            loss = total(terms)
            if not torch.isfinite(loss):
                raise ConfigError(f"StyleSinger loss is not finite at epoch {epoch}: { {k: float(v) for k, v in terms.items()} }")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
            optimizer.step()
            step += 1
            epoch_losses.append(float(loss.detach()))
            update_metrics(step, steps, {"loss": epoch_losses[-1], "epoch": float(epoch),
                                         **{name: float(value) for name, value in terms.items()}})
        mean = sum(epoch_losses) / len(epoch_losses)
        log_event("info", "epoch", f"StyleSinger epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().float().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(final / ADAPTER_FILE), metadata={"format": "stylesinger-acoustic"})
    (final / "adapter_config.json").write_text(json.dumps({
        "backend": "stylesinger", "variant": config.trainer.model_variant, "base": f"{REPO[0]}@{REPO[1]}",
        "kind": "full fine-tune of the acoustic model", "f0_extractor": config.stylesinger.f0_extractor,
        "terms": "Upstream code: MIT; checkpoint-weight terms unconfirmed. The released checkpoint sings Chinese only.",
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "StyleSinger acoustic model fine-tuned.", {"adapter": str(final)})


def generate_stylesinger(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    section = config.stylesinger
    if section.reference_path is None:
        raise ConfigError("stylesinger.reference_path is required: StyleSinger sings in the timbre and style of a reference recording")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    runtime = build_runtime(config, device)
    score = parse_score(section.phones, section.notes, section.note_durations, section.note_types,
                        phone_set(runtime.upstream), "stylesinger score", pitch_shift=section.pitch_shift)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        runtime.model.load_state_dict(load_file(str(adapter / ADAPTER_FILE)), strict=True)
    freeze_loaded_model(runtime.model.eval())
    score["tokens"] = encode_phones(runtime, score["phones"])
    with optimize_loaded_model(runtime.model, config, device=device, log_event=log_event, mode="generate"):
        reference = prepare_reference(runtime, Path(section.reference_path))
        wave, info = synthesize(runtime, score, reference)
    configured = config.eval.audio_output or (run_dir / "stylesinger.wav")
    output = configured if configured.suffix else configured / "stylesinger.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), wave, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(wave) / SAMPLE_RATE, "phones": len(score["phones"]), "pitch_shift": section.pitch_shift, "adapter": str(adapter) if adapter else None,
               "rms": float((wave**2).mean() ** 0.5), **info}
    log_event("info", "sample", "StyleSinger sang the score.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
