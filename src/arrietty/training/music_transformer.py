"""Trainer and generation for the Piano Transformer (Magenta score2perf Music Transformer checkpoints).

Training restates tensor2tensor's training step on the PyTorch model (parity with tensor2tensor in the notice). Every
upstream variable trains. Examples follow score2perf's datagen (`music_transformer_data.ExampleSource`). Per step:

    logits = transformer(targets[, melody inputs])   (dropout 0.1 with t2t's broadcast masks)
    loss = sum over non-pad targets of label-smoothed cross-entropy / max(1, non-pad targets)
    lr = trainer.learning_rate x rsqrt(max(s, trainer.warmup_steps))   (transformer_tpu: constant 1.0, warmup 10000)
    Adafactor (decay 1 - (s + 1)^-0.8, update clipping 1.0, scaled by max(rms(param), 1e-3))

with s = start + optimizer steps taken; start = `music_transformer.schedule_start_step`, or the released checkpoint's own
global step when that is -1, in which case the checkpoint's Adafactor slots are restored too (what resuming t2t_trainer
from the checkpoint does). Gradient clipping is off upstream (`clip_grad_norm` 0) and applies only when
`trainer.max_grad_norm` > 0; weight decay is not part of upstream and is not applied.

Generation (`Transformer._fast_decode`, the colab's cells): unconditional - from scratch or continuing `primer_midi`
(sustain applied, drums removed, cut to `primer_seconds`, encoded without its EOS); melody - the melody of `melody_midi`
(inferred as the colab does, or taken as-is) encoded at 10 steps per second. Tokens are sampled at `temperature`
until `decode_length` new events or EOS. Score2perf removes the inferred melody from its training targets, so the
melody checkpoint generates accompaniment only; product exports copy the conditioning melody into a separate MIDI
track to produce a complete audible arrangement. Outputs are written as one MIDI file and a WAV preview.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.assets.music_transformer import SOURCE_REPO, TERMS, variant_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FIXED_EXAMPLES = 4
SAMPLE_RATE = 22_050


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def load_music_transformer(config: RunConfig, device: Any, adapter: Path | None = None) -> Any:
    from safetensors.torch import load_file

    from arrietty.training.music_transformer_runtime import SPECS, build_model

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / "model.safetensors").is_file():
        raise ConfigError(f"Piano Transformer checkpoint missing under {root}; run download-checkpoints")
    model = build_model(SPECS[config.trainer.model_variant])
    state = load_file(str((adapter / ADAPTER_FILE) if adapter is not None else (root / "model.safetensors")))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(f"Piano Transformer weights do not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return model.to(device)


def _batch(rows: list[tuple[list[int], list[int] | None]], device: Any):
    from arrietty.training.music_transformer_data import pad_batch

    targets = pad_batch([r[0] for r in rows]).to(device)
    inputs = pad_batch([r[1] for r in rows]).to(device) if rows[0][1] is not None else None
    return targets, inputs


def fixed_loss(model: Any, examples: list[tuple[list[int], list[int] | None]], device: Any, label_smoothing: float = 0.0) -> dict[str, float]:
    """Eval mode, no dropout: the training loss on fixed, unaugmented examples (and token accuracy)."""
    import torch

    from arrietty.training.music_transformer_runtime import padded_cross_entropy

    was = model.training
    model.eval()
    with torch.no_grad():
        numerator = denominator = correct = 0.0
        for row in examples:
            targets, inputs = _batch([row], device)
            logits = model(targets, inputs)
            num, den = padded_cross_entropy(logits, targets, label_smoothing)
            numerator, denominator = numerator + float(num), denominator + float(den)
            mask = targets != 0
            correct += float((logits.argmax(-1) == targets)[mask].sum())
    model.train(was)
    return {"loss": numerator / max(1.0, denominator), "tokens": denominator, "accuracy": correct / max(1.0, denominator)}


def train_music_transformer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    from arrietty.training.music_transformer_data import ExampleSource, read_midis
    from arrietty.training.music_transformer_runtime import Adafactor, SPECS, learning_rate, model_loss, padded_cross_entropy, tf_names

    section = config.music_transformer
    spec = SPECS[config.trainer.model_variant]
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    source = ExampleSource(read_midis(config), spec.has_inputs, max_target_length=section.max_target_length,
                           max_input_length=section.max_input_length, augmentation=section.augmentation,
                           replications=section.melody_replications, seed=config.eval.seed, grid_fps=section.onset_grid_fps)
    for message in source.skipped[:20]:
        log_event("warning", "skip", f"Piano Transformer skipped {message}", None)
    if not len(source):
        raise ConfigError("No piano performance could be read from the manifest's MIDI files")
    if config.trainer.weight_decay:
        log_event("warning", "config", "Piano Transformer ignores trainer.weight_decay: upstream's Adafactor has none.", None)

    model = load_music_transformer(config, device)
    blocks = (*getattr(model, "encoder", ()), *model.decoder)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=blocks):
        names = tf_names(spec)
        trainable = [(name, param, names[name][1]) for name, param in model.named_parameters() if param.requires_grad]
        optimizer = Adafactor(trainable)
        root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
        start_step, slots_loaded = section.schedule_start_step, 0
        if start_step < 0:
            start_step = int(json.loads((root / "PROVENANCE.json").read_text(encoding="utf-8"))["global_step"])
            slots_loaded = optimizer.load_slots({k: v.to(device) for k, v in load_file(str(root / "adafactor_slots.safetensors")).items()})
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        per_epoch = max(1, math.ceil(len(source) / (batch_size * accumulation)))
        total = per_epoch * max(1, config.trainer.epochs)
        warmup = config.trainer.warmup_steps if config.trainer.warmup_steps > 0 else spec.warmup_steps
        constant = config.trainer.learning_rate
        fixed = source.fixed(FIXED_EXAMPLES)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        before = fixed_loss(model, fixed, device, section.label_smoothing)
        trainable_count = sum(p.numel() for _, p, _ in trainable)
        log_event("info", "launch", "Launching arrietty-native Piano Transformer.", {
            "variant": config.trainer.model_variant, "examples": len(source), "skipped": len(source.skipped),
            "trainable_parameters": trainable_count, "steps": total, "schedule_start_step": start_step,
            "adafactor_slots_loaded": slots_loaded, "fixed_before": before,
        })

        generator = torch.Generator(device=device)
        generator.manual_seed(config.eval.seed)
        started = time.time()
        model.train()
        step = 0
        params = [p for _, p, _ in trainable]
        for epoch in range(1, max(1, config.trainer.epochs) + 1):
            losses = []
            for _ in range(per_epoch):
                schedule_step = start_step + step
                optimizer.zero_grad()
                loss_value = 0.0
                for _ in range(accumulation):
                    targets, inputs = _batch([source.draw() for _ in range(batch_size)], device)
                    logits = model(targets, inputs, training=True, generator=generator)
                    numerator, denominator = padded_cross_entropy(logits, targets, section.label_smoothing)
                    loss = model_loss(numerator, denominator)
                    if not torch.isfinite(loss):
                        raise ConfigError(f"Piano Transformer loss is not finite at step {step}")
                    (loss / accumulation).backward()
                    loss_value += float(loss.detach()) / accumulation
                norm = float(torch.sqrt(sum((p.grad.float() ** 2).sum().to(device) for p in params if p.grad is not None)))
                if config.trainer.max_grad_norm and config.trainer.max_grad_norm > 0 and norm > config.trainer.max_grad_norm:
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(config.trainer.max_grad_norm / norm)
                lr = learning_rate(schedule_step, warmup, constant)
                optimizer.step(lr, schedule_step)
                step += 1
                losses.append(loss_value)
                update_metrics(step, total, {"loss": loss_value, "grad_norm": norm, "learning_rate": lr, "epoch": float(epoch)})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"Piano Transformer epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

        after = fixed_loss(model, fixed, device, section.label_smoothing)
        final = run_dir / "final_adapter"
        final.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
                  metadata={"format": "music_transformer"})
        (final / ADAPTER_CONFIG).write_text(json.dumps({
            "backend": "music_transformer", "variant": config.trainer.model_variant, "base": f"{spec.checkpoint} ({SOURCE_REPO[0]})",
            "steps": step, "schedule_start_step": start_step, "schedule_end_step": start_step + step,
            "kind": "full fine-tune of every upstream variable", "terms": TERMS,
        }, indent=2), encoding="utf-8")
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        log_event("info", "complete", "Piano Transformer fine-tuned.", {
            "adapter": str(final), "steps": step, "fixed_before": before, "fixed_after": after,
            "fixed_loss_before": before["loss"], "fixed_loss_after": after["loss"], "trainable_parameters": trainable_count,
            "train_seconds": round(time.time() - started, 1), "peak_vram_gb": round(peak, 3)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Piano Transformer fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def primer_sequence(path: Path, seconds: float, grid_fps: float = 0.0):
    """The colab's primer cell: sustain applied, cut to `seconds`, drums removed, instrument 1 / program 0 (and timing
    snapped when `onset_grid_fps` is set)."""
    import note_seq

    from arrietty.training.music_transformer_data import MAX_PITCH, MIN_PITCH, midi_to_sequence, snap_to_grid

    sequence = note_seq.apply_sustain_control_changes(midi_to_sequence(path))
    if sequence.total_time > seconds:
        sequence = note_seq.extract_subsequence(sequence, 0, seconds)
    notes = [n for n in sequence.notes if not n.is_drum and MIN_PITCH <= n.pitch <= MAX_PITCH]
    del sequence.notes[:]
    sequence.notes.extend(notes)
    for note in sequence.notes:
        note.instrument, note.program = 1, 0
    return snap_to_grid(sequence, grid_fps)


def melody_following_rate(performance: Any, melody: Any, tolerance_seconds: float = 0.5) -> float:
    """Return the exact-pitch melody-onset hit rate within the configured time tolerance."""
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    onsets: dict[int, list[float]] = {}
    for note in performance.notes:
        onsets.setdefault(int(note.pitch), []).append(float(note.start_time))
    notes = list(melody.notes)
    if not notes:
        return 0.0
    return sum(
        any(abs(onset - float(note.start_time)) <= tolerance_seconds for onset in onsets.get(int(note.pitch), ()))
        for note in notes
    ) / len(notes)


def generate_music_transformer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import note_seq
    import torch

    from arrietty.training.music_transformer_data import (decode_performance, encode_melody, encode_performance, melody_from_midi,
                                                          melody_from_monophonic_midi, sequence_to_midi)
    from arrietty.training.music_transformer_runtime import SPECS

    section = config.music_transformer
    spec = SPECS[config.trainer.model_variant]
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(Path(config.eval.adapter_path))
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The Piano Transformer adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    model = load_music_transformer(config, device, adapter).eval().requires_grad_(False)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.eval.seed)
    batch = section.num_outputs
    primer_ids: list[int] = []
    primer_ns = None
    melody_ns = None
    inputs = None
    melody_ids: list[int] = []
    if spec.has_inputs:
        melody_ns = (melody_from_monophonic_midi if section.melody_is_monophonic else melody_from_midi)(Path(section.melody_midi))
        melody_ids = encode_melody(melody_ns)
        if not melody_ids:
            raise ConfigError(f"No melody could be read from {Path(section.melody_midi).name}")
        inputs = torch.tensor([melody_ids] * batch, dtype=torch.long, device=device)
    elif section.primer_midi is not None:
        primer_ns = primer_sequence(Path(section.primer_midi), section.primer_seconds, section.onset_grid_fps)
        primer_ids = encode_performance(primer_ns)[:-1]  # the colab removes the end token
    primer = torch.tensor([primer_ids] * batch, dtype=torch.long, device=device) if primer_ids else None
    started = time.time()
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
        tokens = model.generate(primer, section.decode_length, inputs=inputs, temperature=section.temperature,
                                top_k=section.top_k, generator=generator)
    elapsed = time.time() - started
    rows = tokens.cpu().tolist()
    combined = note_seq.NoteSequence()
    combined.tempos.add(qpm=120)
    combined.ticks_per_quarter = note_seq.STANDARD_PPQ
    offset, per_output = 0.0, []
    for row in rows:
        ended = 1 in row
        sequence = decode_performance(row)
        if primer_ns is not None:
            sequence = note_seq.concatenate_sequences([primer_ns, sequence])
        accompaniment_notes = len(sequence.notes)
        for note in sequence.notes:
            item = combined.notes.add()
            item.CopyFrom(note)
            item.start_time += offset
            item.end_time += offset
            item.instrument, item.program = 0, 0
        copied_melody = 0
        if melody_ns is not None:
            for note in melody_ns.notes:
                item = combined.notes.add()
                item.CopyFrom(note)
                item.start_time += offset
                item.end_time += offset
                item.instrument, item.program, item.is_drum = 1, 0, False
                copied_melody += 1
            sequence.total_time = max(float(sequence.total_time), float(melody_ns.total_time))
        per_output.append({"events": len(row[:row.index(1)] if ended else row), "ended_with_eos": ended,
                           "notes": accompaniment_notes + copied_melody, "accompaniment_notes": accompaniment_notes,
                           "melody_notes": copied_melody, "seconds": round(float(sequence.total_time), 3),
                           "pitch_range": [min((n.pitch for n in sequence.notes), default=0), max((n.pitch for n in sequence.notes), default=0)]})
        offset += float(sequence.total_time) + 1.0
    combined.total_time = offset
    configured = config.eval.audio_output or (run_dir / "music_transformer.wav")
    wav = (configured if configured.suffix else configured / "music_transformer.wav").with_suffix(".wav")
    midi = wav.with_suffix(".mid")
    sequence_to_midi(combined, midi)
    payload: dict[str, Any] = {"path": str(wav), "midi": str(midi), "variant": config.trainer.model_variant,
                               "outputs": per_output, "primer_events": len(primer_ids), "melody_events": len(melody_ids),
                               "decode_length": section.decode_length, "temperature": section.temperature,
                               "generation_seconds": round(elapsed, 2), "adapter": str(adapter) if adapter else None}
    if melody_ids:
        payload["melody_notes"] = [[round(n.start_time, 3), n.pitch] for n in melody_ns.notes][:4000]
    payload["rendered_notes"] = render_wav(section.soundfont_path, midi, wav)
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    midi.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_event("info", "sample", f"Piano Transformer wrote {len(rows)} performance(s).",
              {k: v for k, v in payload.items() if k != "melody_notes"})
    update_metrics(1, 1, {"output": str(midi), "outputs": float(len(rows))})


def render_wav(soundfont: Path | None, midi_path: Path, wav_path: Path) -> int:
    import numpy as np
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if soundfont is not None and Path(soundfont).is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
        return notes
    total = int((midi.get_end_time() + 1.0) * SAMPLE_RATE)
    audio = np.zeros(total)
    for instrument in midi.instruments:
        tone = instrument.synthesize(fs=SAMPLE_RATE)
        audio[:min(total, tone.size)] += tone[:total]
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 0.95:
        audio *= 0.95 / peak
    sf.write(str(wav_path), audio.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    return notes
