"""Trainer and generation for Arranger.

Training is `arranger/lstm/train.py` restated on the PyTorch model (its parity with TensorFlow is in the notice): every
parameter upstream trains is trained (the beat table and frequency table stay frozen, `trainable=False` upstream), with
sparse categorical cross-entropy from logits over every position of each padded 500-note crop - the padding class
included, as Keras computes it without a mask - averaged over batch and positions; Adam with Keras' defaults
(betas 0.9/0.999, epsilon 1e-7) at the configured learning rate (upstream 1e-3); dropout 0.2 after each layer; random
-5..+6 semitone transposition per crop. Upstream never clips gradients; `max_grad_norm > 0` adds clipping.

Generation reads any MIDI file as one mixture (every pitched note; drums set aside and passed through), labels each note
with `infer.py`'s argmax over the instrument columns, and writes one track per instrument with the configured program,
the notes' times, pitches, durations and velocities unchanged. A WAV is rendered for playback.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.assets.arranger import CODE, VARIANT_FILES, variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.arranger import DATASETS
from arrietty.training.arranger_data import collate, crop, epoch_batches, read_midis, read_songs
from arrietty.training.arranger_runtime import TRACKS, build_model, mixture_from_midi, song_from_midi, write_arrangement

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
KERAS_EPSILON = 1e-7


def _finite_gradient_norm(parameters: list[Any], max_norm: float) -> float:
    """Return the pre-clip global norm and reject non-finite gradients before Adam.

    ``max_norm <= 0`` preserves upstream's no-clipping algorithm: an infinite
    bound asks PyTorch to measure the same global norm without scaling it.
    """
    import torch

    bound = float(max_norm) if max_norm > 0 else math.inf
    norm = torch.nn.utils.clip_grad_norm_(parameters, bound, error_if_nonfinite=True)
    value = float(norm)
    if not math.isfinite(value):  # defensive for Torch versions without the error flag
        raise ConfigError("Arranger gradient norm is not finite")
    return value


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def load_arranger(config: RunConfig, device: Any, adapter: Path | None = None) -> Any:
    from safetensors.torch import load_file

    variant = config.trainer.model_variant
    root = variant_dir(config.trainer.checkpoints_dir, variant)
    if not (root / "model.safetensors").is_file():
        raise ConfigError(f"Arranger checkpoint missing under {root}; run download-checkpoints")
    model = build_model(VARIANT_FILES[variant][3])
    state = load_file(str((adapter / ADAPTER_FILE) if adapter is not None else (root / "model.safetensors")))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(f"Arranger weights do not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return model.to(device)


def keras_loss(model: Any, batch: dict[str, Any]) -> Any:
    """`SparseCategoricalCrossentropy(from_logits=True)` with Keras' default reduction: mean over batch x positions."""
    import torch.nn.functional as F

    logits = model(batch["time"], batch["pitch"])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["label"].reshape(-1))


def fixed_loss(model: Any, songs: list[Any], seq_len: int, device: Any) -> float:
    """The objective on each song's first `seq_len` notes, unshifted, eval mode - a fixed yardstick before/after training."""
    import torch

    was = model.training
    model.eval()
    values = []
    with torch.no_grad():
        for song in songs:
            values.append(float(keras_loss(model, collate([crop(song, seq_len, None, False)], seq_len, device))))
    model.train(was)
    return sum(values) / max(1, len(values))


def train_arranger(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    section = config.arranger
    dataset = DATASETS[config.trainer.model_variant]
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    songs, skipped = read_songs(read_midis(config), dataset)
    for message in skipped:
        log_event("warning", "skip", f"Arranger skipped {message}", None)
    if not songs:
        raise ConfigError(f"No MIDI file in the manifest has notes on a {dataset} instrument ({', '.join(n for n, _ in TRACKS[dataset])})")

    model = load_arranger(config, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config.trainer.learning_rate, betas=(0.9, 0.999), eps=KERAS_EPSILON,
                                 weight_decay=config.trainer.weight_decay)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    per_epoch = math.ceil(len(songs) / batch_size)
    total = max(1, math.ceil(per_epoch / accumulation) * config.trainer.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before = fixed_loss(model, songs, section.seq_len, device)
    log_event("info", "launch", "Launching arrietty-native Arranger.", {
        "variant": config.trainer.model_variant, "songs": len(songs), "skipped": len(skipped), "notes": sum(len(s.time) for s in songs),
        "trainable_parameters": sum(p.numel() for p in trainable), "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "steps": total, "fixed_loss": before,
    })

    started = time.time()
    step = 0
    model.train()
    for epoch in range(1, config.trainer.epochs + 1):
        losses = []
        optimizer.zero_grad(set_to_none=True)
        batches = epoch_batches(songs, batch_size, section.seq_len, rng, section.pitch_augmentation)
        for position, items in enumerate(batches):
            loss = keras_loss(model, collate(items, section.seq_len, device))
            if not torch.isfinite(loss):
                raise ConfigError(f"Arranger loss is not finite at epoch {epoch}")
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
            if (position + 1) % accumulation == 0 or position + 1 == len(batches):
                grad_norm = _finite_gradient_norm(trainable, config.trainer.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                update_metrics(step, total, {
                    "loss": losses[-1], "grad_norm": grad_norm,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]), "epoch": float(epoch),
                })
        mean = sum(losses) / len(losses)
        log_event("info", "epoch", f"Arranger epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    after = fixed_loss(model, songs, section.seq_len, device)
    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "arranger-bilstm"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "arranger", "variant": config.trainer.model_variant, "dataset": dataset, "tracks": [n for n, _ in TRACKS[dataset]],
        "base": f"{CODE[0]}@{CODE[1]} {VARIANT_FILES[config.trainer.model_variant][0]}",
        "kind": "full fine-tune of the BiLSTM (beat and frequency tables frozen, as upstream)", "terms": "MIT",
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Arranger fine-tuned.", {"adapter": str(final), "steps": step, "fixed_loss_before": before,
                                                          "fixed_loss_after": after, "train_seconds": round(time.time() - started, 1),
                                                          "peak_vram_gb": round(peak, 3)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Arranger fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def label_notes(model: Any, song: Any, window: int, device: Any) -> list[int]:
    """`infer.py`'s argmax over the instrument columns, over consecutive windows of `window` notes."""
    import torch

    labels: list[int] = []
    with torch.no_grad():
        for start in range(0, len(song.time), window):
            end = min(len(song.time), start + window)
            time_ = torch.tensor([song.time[start:end]], dtype=torch.long, device=device)
            pitch = torch.tensor([[p + 1 for p in song.pitch[start:end]]], dtype=torch.long, device=device)
            labels += model(time_, pitch)[0, :, 1:].argmax(dim=-1).tolist()
    return labels


def generate_arranger(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    section = config.arranger
    if section.midi_path is None:
        raise ConfigError("arranger.midi_path is required: Arranger assigns the notes of a MIDI file to instruments")
    dataset = DATASETS[config.trainer.model_variant]
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(Path(config.eval.adapter_path))
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The Arranger adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    model = freeze_loaded_model(load_arranger(config, device, adapter).eval())
    song = mixture_from_midi(Path(section.midi_path))
    if not song.time:
        raise ConfigError(f"{Path(section.midi_path).name} has no pitched notes to arrange")
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        labels = label_notes(model, song, section.max_notes, device)
    configured = config.eval.audio_output or (run_dir / "arranger.wav")
    wav = configured if configured.suffix else configured / "arranger.wav"
    wav = wav.with_suffix(".wav")
    midi = wav.with_suffix(".mid")
    counts = write_arrangement(song, labels, dataset, midi)
    payload: dict[str, Any] = {"path": str(wav), "midi": str(midi), "notes": len(labels), "tracks": counts,
                               "drum_notes": len(song.drums or []), "adapter": str(adapter) if adapter else None}
    # When the input already carries this variant's instruments, report how many notes kept theirs.
    try:
        source = song_from_midi(Path(section.midi_path), dataset)
    except Exception:
        source = None
    if source is not None and len(source.time) == len(song.time) and source.pitch == song.pitch and source.time == song.time:
        payload["source_label_accuracy"] = sum(int(a == b) for a, b in zip(labels, source.label)) / len(labels)
    payload["rendered_notes"] = _render(section.soundfont_path, midi, wav)
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    log_event("info", "sample", "Arranger assigned the notes to instruments.", payload)
    update_metrics(1, 1, {"output": str(midi), "notes": float(len(labels))})


def _render(soundfont: Path | None, midi_path: Path, wav_path: Path) -> int:
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if soundfont is not None and Path(soundfont).is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
