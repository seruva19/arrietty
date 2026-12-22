"""Trainer and generation for the Magenta RNN bundles.

Training restates `events_rnn_train.run_training` with `--warm_start_bundle_file` on the PyTorch model (parity with
TensorFlow in the notice). Every variable the bundle holds trains. The manifest's MIDI files are converted once by
upstream's dataset pipeline (augmented copies included, as upstream writes them to its TFRecords); batches are drawn from
a reshuffled, repeated stream, so every batch is full, and padded to the longest sequence (`get_padded_batch`). Per step:

    logits = model(inputs)  (dropout after every layer at the config's output_keep_prob)
    loss = mean over unpadded positions of softmax_cross_entropy(logits, labels)
    TF1 Adam (eps 1e-8) at trainer.learning_rate; gradients clipped to the global norm clip_norm
    (Performance RNN 3, Melody RNN 5; trainer.max_grad_norm > 0 replaces it)

Upstream has no weight decay and no learning-rate schedule; neither is applied.

Generation follows the sequence generators: the primer is the first `primer_seconds` of `primer_midi` (performance:
quantised at 100 steps/s, one performance; melody: 4 steps per quarter at the file's first tempo, the highest-onset
monophonic line), then events are sampled one at a time from softmax(logits / temperature) until the requested span is
filled (upstream's `fill_generate_section` loop for Performance RNN; the melody generator asks for exactly the steps
needed). The primer is kept as it was read. Melodies are squashed into the model's range for generation and transposed
back. Outputs are written back to back, one second apart, as one MIDI file, with a JSON summary and a WAV preview (a
SoundFont when given, otherwise sine tones).
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.magenta_rnn import SOURCE_REPO, TERMS, VARIANT_FILES, variant_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FIXED_EXAMPLES = 8
SAMPLE_RATE = 22_050
GAP_SECONDS = 1.0


def _seed(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed), np.random.RandomState(seed % (2**32))


def spec_for(config: RunConfig):
    from arrietty.training.magenta_rnn_runtime import SPECS

    return SPECS[config.trainer.model_variant]


def load_magenta_rnn(config: RunConfig, device: Any, adapter: Path | None = None) -> Any:
    from safetensors.torch import load_file

    from arrietty.training.magenta_rnn_runtime import build_model

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / "model.safetensors").is_file():
        raise ConfigError(f"Magenta RNN checkpoint missing under {root}; run download-checkpoints")
    model = build_model(spec_for(config))
    state = load_file(str((adapter / ADAPTER_FILE) if adapter is not None else (root / "model.safetensors")))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(f"Magenta RNN weights do not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return model.to(device)


def fixed_objective(model: Any, examples: list[Any], device: Any) -> dict[str, float]:
    """Upstream's loss and accuracy on fixed sequences in eval mode (no dropout)."""
    import torch

    from arrietty.training.magenta_rnn_data import collate
    from arrietty.training.magenta_rnn_runtime import masked_cross_entropy

    spec = model.spec
    was = model.training
    model.eval()
    with torch.no_grad():
        inputs, labels, lengths = collate(examples, spec, device)
        logits, _ = model(inputs)
        loss, mask = masked_cross_entropy(logits, labels, lengths)
        accuracy = float(((logits.argmax(-1) == labels) & mask).sum() / mask.sum())
    model.train(was)
    return {"loss": float(loss), "accuracy": accuracy, "positions": int(mask.sum())}


def train_magenta_rnn(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.magenta_rnn_data import collate, read_examples, read_midis
    from arrietty.training.magenta_rnn_runtime import TFAdam, clip_by_global_norm, masked_cross_entropy

    section = config.magenta_rnn
    spec = spec_for(config)
    device = torch.device(config.trainer.device)
    rng, _ = _seed(config.eval.seed)
    examples, skipped = read_examples(read_midis(config), spec, augment=section.augmentation)
    for message in skipped:
        log_event("warning", "skip", f"Magenta RNN skipped {message}", None)
    if not examples:
        raise ConfigError(f"No {spec.family} sequence could be read from the manifest's MIDI files")
    if config.trainer.weight_decay:
        log_event("warning", "config", "Magenta RNN ignores trainer.weight_decay: upstream's Adam has none.", None)

    model = load_magenta_rnn(config, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = TFAdam(trainable)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    per_epoch = max(1, math.ceil(len(examples) / (batch_size * accumulation)))
    total = per_epoch * max(1, config.trainer.epochs)
    clip_norm = config.trainer.max_grad_norm if config.trainer.max_grad_norm > 0 else spec.clip_norm
    fixed = examples[:FIXED_EXAMPLES]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before = fixed_objective(model, fixed, device)
    log_event("info", "launch", "Launching arrietty-native Magenta RNN.", {
        "variant": config.trainer.model_variant, "sequences": len(examples), "skipped": len(skipped),
        "events": int(sum(len(e) for e in examples)), "trainable_parameters": sum(p.numel() for p in trainable),
        "steps": total, "clip_norm": clip_norm, "dropout_keep_prob": spec.dropout_keep_prob, "fixed_before": before,
    })

    stream: list[int] = []

    def next_batch() -> list[Any]:
        while len(stream) < batch_size:
            order = list(range(len(examples)))
            rng.shuffle(order)
            stream.extend(order)
        chosen = [examples[i] for i in stream[:batch_size]]
        del stream[:batch_size]
        return chosen

    started = time.time()
    model.train()
    step = 0
    for epoch in range(1, max(1, config.trainer.epochs) + 1):
        losses = []
        for _ in range(per_epoch):
            optimizer.zero_grad()
            for _ in range(accumulation):
                inputs, labels, lengths = collate(next_batch(), spec, device)
                logits, _ = model(inputs)
                loss, _ = masked_cross_entropy(logits, labels, lengths)
                if not torch.isfinite(loss):
                    raise ConfigError(f"Magenta RNN loss is not finite at step {step}")
                (loss / accumulation).backward()
            norm = clip_by_global_norm(trainable, clip_norm)
            optimizer.step(config.trainer.learning_rate)
            step += 1
            losses.append(float(loss.detach()))
            update_metrics(step, total, {"loss": losses[-1], "perplexity": math.exp(min(losses[-1], 50.0)),
                                         "grad_norm": norm, "learning_rate": config.trainer.learning_rate, "epoch": float(epoch)})
        mean = sum(losses) / len(losses)
        log_event("info", "epoch", f"Magenta RNN epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

    after = fixed_objective(model, fixed, device)
    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "magenta_rnn"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "magenta_rnn", "variant": config.trainer.model_variant, "generator_id": spec.bundle_id,
        "base": f"{VARIANT_FILES[config.trainer.model_variant][0]} ({SOURCE_REPO[0]})", "steps": step,
        "kind": "full fine-tune of every bundle variable", "terms": TERMS,
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Magenta RNN fine-tuned.", {
        "adapter": str(final), "steps": step, "fixed_before": before, "fixed_after": after,
        "fixed_loss_before": before["loss"], "fixed_loss_after": after["loss"],
        "train_seconds": round(time.time() - started, 1), "peak_vram_gb": round(peak, 3)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Magenta RNN fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


# ---------------------------------------------------------------------------------------------------------------------
# generation


def sample_events(model: Any, codec: Any, events: Any, num_steps: int, temperature: float, np_rng: Any, device: Any) -> Any:
    """`EventSequenceRnnModel._generate_events` with beam size 1: feed the whole primer, then one event at a time."""
    import numpy as np
    import torch

    if len(events) == 0:
        raise ConfigError("Magenta RNN needs a non-empty primer to generate from")
    with torch.no_grad():
        x = torch.tensor(np.asarray(codec.get_inputs_batch([events], full_length=True), np.float32), device=device)
        logits, state = model(x)
        while len(events) < num_steps:
            probs = torch.softmax(logits[0, -1].double() / temperature, -1).cpu().numpy()
            chosen = int(np_rng.choice(len(probs), p=probs / probs.sum()))
            events.append(codec.class_index_to_event(chosen, events))
            if len(events) >= num_steps:
                break
            x = torch.tensor(np.asarray(codec.get_inputs_batch([events]), np.float32), device=device)
            logits, state = model(x, state)
    return events


def generate_performance(model: Any, primer_sequence: Any, primer_seconds: float, generate_seconds: float,
                         temperature: float, np_rng: Any, device: Any) -> tuple[Any, Any]:
    """`PerformanceRnnSequenceGenerator._generate` (no control signals, fill_generate_section=True)."""
    import note_seq
    from note_seq import performance_controls

    from arrietty.training.magenta_rnn_data import MAX_NOTE_DURATION_SECONDS, STEPS_PER_SECOND, encoder_decoder, extract_performances

    spec = model.spec
    quantized = note_seq.quantize_note_sequence_absolute(primer_sequence, STEPS_PER_SECOND)
    found = extract_performances(quantized, start_step=0, num_velocity_bins=spec.num_velocity_bins)
    start_step = note_seq.quantize_to_step(primer_seconds, STEPS_PER_SECOND, quantize_cutoff=0.0)
    end_step = note_seq.quantize_to_step(primer_seconds + generate_seconds, STEPS_PER_SECOND, quantize_cutoff=1.0)
    if found and found[0]:
        performance = found[0]
    else:
        performance = note_seq.Performance(steps_per_second=STEPS_PER_SECOND, start_step=start_step,
                                           num_velocity_bins=spec.num_velocity_bins)
    performance.set_length(start_step - performance.start_step)
    primer = performance.to_sequence(max_note_duration=MAX_NOTE_DURATION_SECONDS)
    total_steps = performance.num_steps + (end_step - start_step)
    if not performance:
        performance.set_length(min(performance.max_shift_steps, total_steps))
    codec = encoder_decoder(spec)
    density = max(1.0, performance_controls.DEFAULT_NOTE_DENSITY)
    while performance.num_steps < total_steps:
        rnn_steps = int(math.ceil(4.0 * density * (total_steps - performance.num_steps) / STEPS_PER_SECOND))
        sample_events(model, codec, performance, len(performance) + rnn_steps, temperature, np_rng, device)
    performance.set_length(total_steps)
    sequence = performance.to_sequence(max_note_duration=MAX_NOTE_DURATION_SECONDS)
    # to_sequence ends at the last note-off; the performance itself spans the requested steps (trailing time shifts)
    sequence.total_time = (performance.start_step + performance.num_steps) / STEPS_PER_SECOND
    return sequence, primer


def generate_melody(model: Any, primer_sequence: Any | None, primer_seconds: float, generate_seconds: float,
                    temperature: float, np_rng: Any, device: Any) -> tuple[Any, Any]:
    """`MelodyRnnSequenceGenerator._generate` + `MelodyRnnModel.generate_melody`. Without a primer MIDI, upstream's
    command-line default primer (one middle C) is used."""
    import note_seq

    from arrietty.training.magenta_rnn_data import MAX_NOTE, MIN_NOTE, STEPS_PER_QUARTER, TRANSPOSE_TO_KEY, encoder_decoder, extract_melodies

    spec = model.spec
    if primer_sequence is None:
        primer_sequence = note_seq.Melody([60]).to_sequence(qpm=note_seq.DEFAULT_QUARTERS_PER_MINUTE)
        primer_seconds = primer_sequence.total_time
    qpm = primer_sequence.tempos[0].qpm if primer_sequence.tempos else note_seq.DEFAULT_QUARTERS_PER_MINUTE
    steps_per_second = note_seq.steps_per_quarter_to_steps_per_second(STEPS_PER_QUARTER, qpm)
    try:
        quantized = note_seq.quantize_note_sequence(primer_sequence, STEPS_PER_QUARTER)
    except Exception as error:  # MultipleTempoError / MultipleTimeSignatureError / BadTimeSignatureError
        raise ConfigError(f"The melody primer cannot be quantised ({type(error).__name__}): one tempo and time signature are needed") from error
    melodies = extract_melodies(quantized, search_start_step=0, min_bars=0, min_unique_pitches=1, gap_bars=float("inf"),
                                ignore_polyphonic_notes=True)
    start_step = note_seq.quantize_to_step(primer_seconds, steps_per_second, quantize_cutoff=0)
    end_step = note_seq.quantize_to_step(primer_seconds + generate_seconds, steps_per_second, quantize_cutoff=1.0)
    if melodies and melodies[0]:
        melody = melodies[0]
    else:
        steps_per_bar = int(note_seq.steps_per_bar_in_quantized_sequence(quantized))
        melody = note_seq.Melody([], start_step=max(0, start_step - 1), steps_per_bar=steps_per_bar,
                                 steps_per_quarter=STEPS_PER_QUARTER)
    melody.set_length(start_step - melody.start_step)
    primer = melody.to_sequence(qpm=qpm)
    amount = melody.squash(MIN_NOTE, MAX_NOTE, TRANSPOSE_TO_KEY)
    sample_events(model, encoder_decoder(spec), melody, end_step - melody.start_step, temperature, np_rng, device)
    melody.transpose(-amount)
    sequence = melody.to_sequence(qpm=qpm)
    sequence.total_time = melody.end_step / steps_per_second  # the melody's span, trailing no-event steps included
    return sequence, primer


def summarise(sequence: Any, primer: Any, start_seconds: float, end_seconds: float) -> dict[str, Any]:
    """The primer is kept when every primer onset (time, pitch) is in the output and the output has no onset before the
    generated span that the primer lacks (a primer may hold onsets exactly at its end, trim_note_sequence keeps them)."""
    from collections import Counter

    onsets = lambda notes: Counter((round(n.start_time, 4), n.pitch) for n in notes)  # noqa: E731
    primer_onsets = onsets(primer.notes)
    kept = (not primer_onsets - onsets(n for n in sequence.notes if n.start_time <= start_seconds + 1e-6)
            and not onsets(n for n in sequence.notes if n.start_time < start_seconds - 1e-6) - primer_onsets)
    generated = [n for n in sequence.notes if n.start_time >= start_seconds - 1e-6]
    pitches = [n.pitch for n in sequence.notes]
    return {
        "notes": len(sequence.notes), "primer_notes": len(primer.notes), "generated_notes": len(sequence.notes) - len(primer.notes),
        "primer_kept": kept,
        "seconds": round(sequence.total_time, 3), "requested_seconds": round(end_seconds, 3),
        "last_onset": round(max((n.start_time for n in generated), default=0.0), 3),
        "pitch_range": [min(pitches), max(pitches)] if pitches else None,
        "velocities": len({n.velocity for n in generated}),
    }


def generate_magenta_rnn(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import note_seq
    import torch

    from arrietty.training.magenta_rnn_data import midi_to_note_sequence

    section = config.magenta_rnn
    spec = spec_for(config)
    device = torch.device(config.trainer.device)
    _, np_rng = _seed(config.eval.seed)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(Path(config.eval.adapter_path))
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The Magenta RNN adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    model = freeze_loaded_model(load_magenta_rnn(config, device, adapter).eval())
    primer_source = None
    if section.primer_midi is not None:
        primer_source = note_seq.trim_note_sequence(midi_to_note_sequence(Path(section.primer_midi)), 0.0, section.primer_seconds)
    outputs, summaries = [], []
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"):
        for _ in range(section.num_outputs):
            if spec.family == "performance":
                source = primer_source if primer_source is not None else note_seq.NoteSequence()
                sequence, primer = generate_performance(model, copy.deepcopy(source), section.primer_seconds if primer_source is not None else 0.0,
                                                        section.generate_seconds, section.temperature, np_rng, device)
                start = section.primer_seconds if primer_source is not None else 0.0
            else:
                source = copy.deepcopy(primer_source) if primer_source is not None else None
                sequence, primer = generate_melody(model, source, section.primer_seconds, section.generate_seconds,
                                                   section.temperature, np_rng, device)
                start = primer.total_time if primer_source is None else section.primer_seconds
            outputs.append(sequence)
            summaries.append(summarise(sequence, primer, start, start + section.generate_seconds))

    configured = config.eval.audio_output or (run_dir / "magenta_rnn.wav")
    wav = (configured if configured.suffix else configured / "magenta_rnn.wav").with_suffix(".wav")
    midi = wav.with_suffix(".mid")
    combined = note_seq.NoteSequence()
    combined.tempos.add(qpm=outputs[0].tempos[0].qpm if outputs[0].tempos else 120.0)
    combined.ticks_per_quarter = note_seq.STANDARD_PPQ
    offset = 0.0
    for sequence in outputs:
        for note in sequence.notes:
            item = combined.notes.add()
            item.CopyFrom(note)
            item.start_time += offset
            item.end_time += offset
        offset += sequence.total_time + GAP_SECONDS
    combined.total_time = offset - GAP_SECONDS
    midi.parent.mkdir(parents=True, exist_ok=True)
    note_seq.sequence_proto_to_midi_file(combined, str(midi))
    payload: dict[str, Any] = {"path": str(wav), "midi": str(midi), "variant": config.trainer.model_variant,
                               "outputs": summaries, "temperature": section.temperature,
                               "primer_midi": str(section.primer_midi) if section.primer_midi else None,
                               "adapter": str(adapter) if adapter else None}
    payload["rendered_notes"] = render_wav(section.soundfont_path, midi, wav)
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    midi.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_event("info", "sample", f"Magenta RNN wrote {len(outputs)} {spec.family}(s).", payload)
    update_metrics(1, 1, {"output": str(midi), "sequences": float(len(outputs))})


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
