"""Native Notochord fine-tuning and autoregressive MIDI generation."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.training import lora_utils as native_lora
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.notochord import CHECKPOINT_SHA256, SOURCE_REPO, TERMS, variant_dir
from arrietty.training.lora_utils import apply_lora_adapters, freeze_module, lora_state_dict

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def _notochord_class(config: RunConfig):
    vendor = config.trainer.vendor_repo
    if vendor is not None and (Path(vendor) / "src" / "notochord" / "model.py").is_file():
        source = str(Path(vendor) / "src")
        if source not in sys.path:
            sys.path.insert(0, source)
    try:
        from notochord.model import Notochord
    except ImportError as exc:
        raise ConfigError('Notochord runtime is missing; install the "notochord" backend extra') from exc
    return Notochord


def _base_paths(config: RunConfig) -> tuple[Path, Path]:
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    weights, model_config = root / "model.safetensors", root / "model_config.json"
    if not weights.is_file() or not model_config.is_file():
        raise ConfigError(f"Notochord checkpoint missing under {root}; run download-checkpoints")
    return weights, model_config


def _lora_targets(model: Any) -> list[str]:
    """Linear submodules in the event embeddings and prediction stack.

    Notochord's GRU matrices are raw parameters rather than ``nn.Linear``
    modules. The recurrent backbone stays frozen; low-rank adapters target the
    linear transforms around it.
    """
    prefixes = ("time_emb.proj", "vel_emb.proj", "h_proj.", "projections.", "end_proj")
    return [
        name
        for name, module in model.named_modules()
        if module.__class__.__name__ == "Linear" and (name in prefixes or name.startswith(prefixes))
    ]


def _inject_lora(model: Any, config: RunConfig, settings: dict[str, Any] | None = None) -> list[str]:
    freeze_module(model)
    targets = list((settings or {}).get("target_modules") or _lora_targets(model))
    options = dict(native_lora.adapter_options(config, settings))
    # This recurrent model has input projections and output heads instead of numbered blocks.
    scope = options.pop("block_scope", "all")
    if scope != "all":
        inputs = ("time_emb.", "vel_emb.", "h_proj.")
        targets = [name for name in targets if name.startswith(inputs) == (scope == "style")]
        if not targets:
            raise ConfigError(f"No Notochord projections match block scope {scope}")
    replaced = apply_lora_adapters(
        model,
        target_modules=targets,
        rank=int((settings or {}).get("rank", config.lora.rank)),
        alpha=int((settings or {}).get("alpha", config.lora.alpha)),
        dropout=float((settings or {}).get("dropout", config.lora.dropout)),
        bias_mode="none",
        **options,
    )
    if sorted(replaced) != sorted(targets):
        raise ConfigError(f"Notochord LoRA target mismatch: expected {targets}, replaced {replaced}")
    return replaced


def load_notochord(config: RunConfig, device: Any, adapter: Path | None = None):
    from safetensors.torch import load_file

    weights, model_config = _base_paths(config)
    model = _notochord_class(config)(**json.loads(model_config.read_text(encoding="utf-8")))
    missing, unexpected = model.load_state_dict(load_file(str(weights)), strict=False)
    if unexpected or any(not name.startswith("cell_state_") for name in missing):
        raise ConfigError(f"Notochord base weights mismatch: missing {missing}, unexpected {unexpected}")
    if adapter is not None:
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        required = {"backend": "notochord", "variant": config.trainer.model_variant,
                    "base_sha256": CHECKPOINT_SHA256}
        for key, expected in required.items():
            if settings.get(key) != expected:
                raise ConfigError(f"Notochord adapter {key}={settings.get(key)!r}; expected {expected!r}")
        _inject_lora(model, config, settings)
        overlay = load_file(str(adapter / ADAPTER_FILE))
        expected_names = set(settings.get("tensor_names", []))
        if set(overlay) != expected_names:
            raise ConfigError("Notochord adapter tensor inventory does not match adapter_config.json")
        missing, unexpected = model.load_state_dict(overlay, strict=False)
        if unexpected or not expected_names.issubset(set(model.state_dict())):
            raise ConfigError(f"Notochord adapter weights mismatch: unexpected {unexpected}")
    model.to(device)
    return model


def five_nll(result: dict[str, Any], mask: Any) -> dict[str, Any]:
    """The exact five equally weighted likelihood terms used upstream."""
    return {
        "instrument_nll": -result["instrument_log_probs"].masked_select(mask).mean(),
        "pitch_nll": -result["pitch_log_probs"].masked_select(mask).mean(),
        "time_nll": -result["time_log_probs"].masked_select(mask).mean(),
        "velocity_nll": -result["velocity_log_probs"].masked_select(mask).mean(),
        "end_nll": -result["end_log_probs"].masked_select(mask).mean(),
    }


def objective(model: Any, batch: dict[str, Any], *, ar_mask: Any = None) -> tuple[Any, dict[str, Any]]:
    result = model(batch["instrument"], batch["pitch"], batch["time"], batch["velocity"], batch["end"], ar_mask=ar_mask)
    losses = five_nll(result, batch["mask"][..., 1:])
    return sum(losses.values()), losses


def train_notochord(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.notochord_data import collate, read_sequences

    section = config.notochord
    device = torch.device(config.trainer.device)
    rng = random.Random(config.eval.seed)
    torch.manual_seed(config.eval.seed)
    sequences, skipped = read_sequences(config)
    for message in skipped:
        log_event("warning", "skip", f"Notochord skipped {message}", None)
    if not sequences:
        raise ConfigError("Notochord found no usable MIDI sequences")
    model = load_notochord(config, device)
    targets = _inject_lora(model, config)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not parameters or not set(names) <= lora_state_dict(model).keys():
        raise ConfigError(f"Notochord LoRA injection produced invalid trainable tensors: {names[:8]}")
    model.to(device)
    optimizer = native_lora.configured_optimizer(model, config)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    steps_per_epoch = max(1, math.ceil(len(sequences) / (batch_size * accumulation)))
    total = steps_per_epoch * max(1, config.trainer.epochs)
    order: list[int] = []

    def next_batch() -> list[Any]:
        while len(order) < batch_size:
            shuffled = list(range(len(sequences)))
            rng.shuffle(shuffled)
            order.extend(shuffled)
        chosen = [sequences[index] for index in order[:batch_size]]
        del order[:batch_size]
        return chosen

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started, step, length = time.time(), 0, section.sequence_length
    eval_batch = collate(
        [sequences[0]], length, device, augment=False, rng=random.Random(config.eval.seed),
        transpose=0, tempo_augmentation=0.0, remap_instruments=False,
    )
    eval_ar_mask = torch.zeros(
        (*eval_batch["instrument"].shape[:-1], eval_batch["instrument"].shape[-1] - 1, 4, 4),
        dtype=torch.bool,
        device=device,
    )
    model.eval()
    with torch.no_grad():
        eval_before = float(objective(model, eval_batch, ar_mask=eval_ar_mask)[0])
    log_event("info", "launch", "Launching native Notochord five-NLL fine-tuning.", {
        "sequences": len(sequences), "skipped": len(skipped), "steps": total,
        "freeze_rnn": True, "trainable_parameters": sum(p.numel() for p in parameters),
        "adapter_strategy": "LoRA on event embeddings and prediction heads; recurrent backbone frozen",
        "target_modules": targets,
    })
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        model.train()
        for epoch in range(1, max(1, config.trainer.epochs) + 1):
            epoch_losses = []
            for _ in range(steps_per_epoch):
                optimizer.zero_grad(set_to_none=True)
                components: dict[str, float] = {}
                for _ in range(accumulation):
                    batch = collate(next_batch(), length, device, augment=True, rng=rng,
                                    transpose=section.transpose, tempo_augmentation=section.tempo_augmentation,
                                    remap_instruments=section.remap_instruments)
                    loss, losses = objective(model, batch)
                    if not torch.isfinite(loss):
                        raise ConfigError(f"Notochord loss is non-finite at step {step}")
                    (loss / accumulation).backward()
                    for name, value in losses.items():
                        components[name] = components.get(name, 0.0) + float(value.detach()) / accumulation
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                total_loss = sum(components.values())
                epoch_losses.append(total_loss)
                update_metrics(step, total, {"loss": total_loss, "grad_norm": float(grad_norm),
                                             "learning_rate": config.trainer.learning_rate, **components})
            log_event("info", "epoch", f"Notochord epoch {epoch}: loss={sum(epoch_losses) / len(epoch_losses):.6f}", None)
            length = min(section.sequence_length_max, length + section.sequence_length_schedule)

    model.eval()
    with torch.no_grad():
        eval_after = float(objective(model, eval_batch, ar_mask=eval_ar_mask)[0])

    state = lora_state_dict(model)
    tensor_names = sorted(state)
    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({name: state[name].detach().cpu().contiguous() for name in tensor_names}, str(final / ADAPTER_FILE),
              metadata={"format": "notochord-lora", "base_sha256": CHECKPOINT_SHA256})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "notochord", "variant": config.trainer.model_variant, "base_sha256": CHECKPOINT_SHA256,
        "source": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}", "freeze_rnn": True,
        "strategy": "LoRA on time/velocity embeddings, shared projection, four modality heads and end head; recurrent backbone frozen",
        **native_lora.adapter_metadata(config),
        "rank": config.lora.rank, "alpha": config.lora.alpha, "dropout": config.lora.dropout,
        "target_modules": targets,
        "tensor_names": tensor_names, "steps": step, "terms": TERMS,
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Notochord fine-tuning complete.", {
        "adapter": str(final), "steps": step, "seconds": round(time.time() - started, 1),
        "peak_vram_gb": round(peak, 3), "fixed_eval_before": eval_before, "fixed_eval_after": eval_after})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file() and (path / ADAPTER_CONFIG).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Notochord adapter found under {path}")
    return candidates[-1].parent


def parse_instruments(spec: str) -> set[int]:
    values: set[int] = set()
    for part in spec.split(","):
        bounds = [int(value.strip()) for value in part.split("-")]
        if len(bounds) == 1:
            values.add(bounds[0])
        elif len(bounds) == 2:
            values.update(range(bounds[0], bounds[1] + 1))
        else:
            raise ConfigError(f"Invalid Notochord instrument range: {part}")
    if not values or min(values) < 1 or max(values) > 320:
        raise ConfigError("Notochord instruments must be within 1..320")
    return values


def _events_to_midi(events: list[dict[str, Any]], path: Path) -> None:
    import mido

    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    elapsed = 0.0
    channels: dict[int, int] = {}
    next_channel = 0
    for event in events:
        instrument = int(event["inst"])
        if instrument not in channels:
            if 129 <= instrument <= 256 or 289 <= instrument <= 320:
                channels[instrument] = 9
            else:
                while next_channel == 9:
                    next_channel += 1
                channels[instrument] = min(next_channel, 15)
                next_channel += 1
                track.append(mido.Message("program_change", channel=channels[instrument],
                                          program=max(0, min(127, (instrument - 1) % 128)), time=0))
        elapsed += float(event["time"])
        ticks = max(0, round(mido.second2tick(elapsed, midi.ticks_per_beat, 500_000)))
        elapsed = 0.0
        velocity = int(event["vel"])
        kind = "note_on" if velocity > 0 else "note_off"
        track.append(mido.Message(kind, channel=channels[instrument], note=int(event["pitch"]),
                                  velocity=max(0, min(127, velocity)), time=ticks))
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(path)


def generate_notochord(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    from arrietty.training.magenta_rnn import render_wav

    section = config.notochord
    device = torch.device(config.trainer.device)
    random.seed(config.eval.seed)
    torch.manual_seed(config.eval.seed)
    adapter = _adapter_dir(Path(config.eval.adapter_path)) if config.eval.adapter_path else None
    model = freeze_loaded_model(load_notochord(config, device, adapter).eval())
    from notochord.event import EventConstraints

    instruments = parse_instruments(section.allowed_instruments)
    note_map = {instrument: set(range(section.min_pitch, section.max_pitch + 1)) for instrument in instruments}
    outputs: list[dict[str, Any]] = []
    configured = config.eval.audio_output or (run_dir / "notochord.wav")
    base_wav = (configured if configured.suffix else configured / "notochord.wav").with_suffix(".wav")
    with (optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"),
          native_lora.inference_stack(model, config, "lm", base_hash=CHECKPOINT_SHA256)):
        for output_index in range(section.num_outputs):
            model.reset()
            if section.primer_midi:
                model.prompt(section.primer_midi)
            events, seconds = [], 0.0
            for _ in range(section.max_events):
                constraints = EventConstraints(
                    note_on_map=note_map, min_time=section.min_time, max_time=section.max_time,
                    min_vel=section.min_velocity, max_vel=section.max_velocity,
                    min_polyphony=section.min_polyphony, max_polyphony=section.max_polyphony,
                    pitch_temp=min(section.top_p, section.pitch_temperature), rhythm_temp=section.rhythm_temperature,
                    timing_temp=section.timing_temperature * section.temperature,
                )
                event = model.sample(constraints, order=section.factorization_order).as_dict()
                model.feed(event["inst"], event["pitch"], event["time"], event["vel"])
                events.append(event)
                seconds += float(event["time"])
                if seconds >= section.max_seconds or float(event.get("end", 0.0)) >= section.end_threshold:
                    break
            midi = base_wav.with_suffix(".mid") if output_index == 0 else base_wav.with_name(f"{base_wav.stem}_{output_index}.mid")
            wav = base_wav if output_index == 0 else base_wav.with_name(f"{base_wav.stem}_{output_index}.wav")
            _events_to_midi(events, midi)
            render_wav(section.soundfont_path, midi, wav)
            outputs.append({"midi": str(midi), "wav": str(wav), "events": len(events), "seconds": seconds})
    payload = {"outputs": outputs, "adapter": str(adapter) if adapter else None,
               "factorization_order": section.factorization_order, "seed": config.eval.seed}
    base_wav.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_event("info", "sample", f"Notochord wrote {len(outputs)} MIDI continuation(s).", payload)
    update_metrics(1, 1, {"output": outputs[0]["midi"], "events": float(sum(x["events"] for x in outputs))})
