"""Trainer and generation for MLP Singer.

Each manifest row is upstream's triplet - a MIDI melody, its Korean lyrics, and the sung recording - and goes through
upstream's own `Preprocessor`: notes and syllables aligned to 256-sample frames, and the recording's log-mel. Training
is upstream's objective, L1 between predicted and real mel, over every 192-frame window of every song (upstream's
dataset slides the window one frame at a time). What trains is LoRA on the Mixer's feed-forward layers.

Generation is upstream's `prepare_inference` and chunked prediction, vocoded in-process by HiFi-GAN's universal
generator rather than by shelling out to its script.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.mlp_singer import CHUNK, SAMPLE_RATE
from arrietty.assets.mlp_singer import ACOUSTIC_REPO
from arrietty.training.mlp_singer_data import prepare_song, read_triplets, windows
from arrietty.training.mlp_singer_runtime import (
    build_acoustic,
    chunked_mel,
    load_acoustic,
    load_vendor,
    load_vocoder,
    preprocessor,
    vendor_root,
    vocode,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No MLP Singer adapter found under {path}")
    return candidates[-1].parent


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        return tuple(base.decoder.model)
    except (AttributeError, TypeError) as exc:
        raise ConfigError("MLP Singer Mixer block layout changed") from exc


def train_mlp_singer_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    upstream = load_vendor(vendor_root(config))
    frontend = preprocessor(upstream)
    corpus = [prepare_song(frontend, triplet) for triplet in read_triplets(config)]
    samples = windows(corpus)

    model = build_acoustic(upstream)
    loaded = load_acoustic(model, config)
    model = get_peft_model(model, LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
        target_modules=list(config.lora.target_modules),
    )).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ConfigError("MLP Singer LoRA matched nothing; the Mixer's linear layers are fc1 and fc2")

    optimizer = torch.optim.AdamW(trainable, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    batches = math.ceil(len(samples) / batch_size)
    total = max(1, math.ceil(batches / accumulation) * config.trainer.epochs)
    log_event("info", "launch", "Launching arrietty-native MLP Singer.", {
        "songs": len(corpus), "windows": len(samples), "frames": [len(item["notes"]) for item in corpus],
        "acoustic_tensors": loaded, "trainable_parameters": sum(p.numel() for p in trainable),
    })

    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model)):
        step = 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            rng.shuffle(samples)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for position in range(batches):
                chosen = samples[position * batch_size:(position + 1) * batch_size]
                pitch = torch.stack([corpus[s]["notes"][o:o + CHUNK] for s, o in chosen]).to(device)
                text = torch.stack([corpus[s]["phonemes"][o:o + CHUNK] for s, o in chosen]).to(device)
                mel = torch.stack([corpus[s]["mel"][o:o + CHUNK] for s, o in chosen]).to(device)
                loss = F.l1_loss(model(pitch, text), mel)
                if not torch.isfinite(loss):
                    raise ConfigError(f"MLP Singer loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == batches:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total, {"loss": losses[-1], "epoch": float(epoch)})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"MLP Singer epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    final = run_dir / "final_adapter"
    model.save_pretrained(str(final))
    metadata = json.loads((final / "adapter_config.json").read_text(encoding="utf-8"))
    metadata["arrietty"] = {"backend": "mlp_singer", "variant": config.trainer.model_variant,
                            "base": f"{ACOUSTIC_REPO[0]}@{ACOUSTIC_REPO[1]}", "terms": "MLP Singer and HiFi-GAN source: MIT; acoustic and vocoder checkpoint terms unconfirmed."}
    (final / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log_event("info", "complete", "MLP Singer LoRA training completed.", {"adapter": str(final)})


def generate_mlp_singer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from peft import PeftModel

    section = config.mlp_singer
    if section.midi_path is None or section.lyrics_path is None:
        raise ConfigError("mlp_singer.midi_path and mlp_singer.lyrics_path are required: MLP Singer sings a given melody and lyrics")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    upstream = load_vendor(vendor_root(config))
    model = build_acoustic(upstream)
    load_acoustic(model, config)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        model = PeftModel.from_pretrained(model, str(adapter))
    model = freeze_loaded_model(model.to(device).eval())
    generator = load_vocoder(upstream, config, device)
    try:
        notes, phonemes = preprocessor(upstream).prepare_inference(str(section.midi_path), str(section.lyrics_path))
    except AssertionError as error:
        raise ConfigError(f"MLP Singer could not align {Path(section.midi_path).name} with its lyrics ({error})") from error
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model), mode="generate"), torch.no_grad():
        mel = chunked_mel(model, notes, phonemes, device)
    audio = vocode(generator, mel).numpy()
    configured = config.eval.audio_output or (run_dir / "mlp_singer.wav")
    output = configured if configured.suffix else configured / "mlp_singer.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), audio, SAMPLE_RATE, subtype="PCM_16")
    payload = {"path": str(output), "seconds": len(audio) / SAMPLE_RATE, "frames": int(len(notes)),
               "adapter": str(adapter) if adapter else None, "rms": float((audio**2).mean() ** 0.5)}
    log_event("info", "sample", "MLP Singer sang.", payload)
    update_metrics(1, 1, {"output": str(output), "rms": payload["rms"]})
