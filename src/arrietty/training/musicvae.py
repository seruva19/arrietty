"""Trainer and generation for MusicVAE / GrooVAE.

Training restates `music_vae_train.py` on the PyTorch model (parity with TensorFlow in the notice). Every upstream
variable trains. Each MIDI file of the manifest is converted once, as upstream's cached `tf.data` pipeline converts it
once: melodies are transposed by one random -5..+5 semitones per file first (`NoteSequenceAugmenter`), and up to 5 random
2-bar windows are kept per file; grooves give every 2-bar window. Batches are drawn from a reshuffled, repeated stream,
so every batch is full (`padded_batch(drop_remainder=True)` after `repeat()`). Per step:

    z ~ q(z|x) (reparameterised); logits from the decoder (scheduled sampling with the configured schedule)
    loss = mean(sum_t r_loss) + beta * mean(max(KL - free_bits * ln 2, 0)),  beta = (1 - beta_rate^s) * max_beta
    lr = (lr0 - 1e-5) * 0.9999^s + 1e-5;  TF1 Adam (eps 1e-8);  global-norm clip (trainer.max_grad_norm, upstream 1.0),
    every gradient zeroed when the norm reaches 10,000

with s = start + optimizer steps taken, start = musicvae.schedule_start_step, or the released checkpoint's own
global_step when that is -1 (resuming upstream's run; see config_musicvae). Weight decay is not part of upstream and is not applied.

Generation (`BaseLstmDecoder.sample` / `TrainedModel`): `sample` decodes z ~ N(0, I); `reconstruct` encodes the 2-bar
windows of `input_midi` and decodes their posterior means; `interpolate` decodes a spherical interpolation between the
posterior means of the first windows of two files (`TrainedModel.interpolate`). Outputs are written back to back as one
MIDI file, and a WAV is rendered for playback (a SoundFont when given; otherwise sine tones for melodies and a small
synthesised kit for drums).
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.musicvae import SOURCE_REPO, TERMS, VARIANT_FILES, variant_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FIXED_EXAMPLES = 8
SAMPLE_RATE = 22_050


def _seed(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed), np.random.RandomState(seed % (2**32))


def _spec(config: RunConfig):
    from arrietty.training.musicvae_runtime import SPECS

    spec = SPECS[config.trainer.model_variant]
    if config.musicvae.dropout_placement == "code":
        spec = dataclasses.replace(spec, dropout_placement="cell_inputs")
    return spec


@contextmanager
def _runtime_context(device: Any):
    """Use the stable native CPU LSTM without changing later runs' backend state."""
    if getattr(device, "type", None) != "cpu" or sys.platform != "win32":
        yield
        return
    import torch

    # Current Windows CPU wheels can terminate the interpreter in oneDNN during
    # the released GrooVAE forward pass. The scoped flag selects PyTorch's stable
    # native LSTM and restores the process-wide setting even when a run fails.
    with torch.backends.mkldnn.flags(enabled=False):
        yield


def load_musicvae(config: RunConfig, device: Any, adapter: Path | None = None) -> Any:
    from safetensors.torch import load_file

    from arrietty.training.musicvae_runtime import build_model

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (root / "model.safetensors").is_file():
        raise ConfigError(f"MusicVAE checkpoint missing under {root}; run download-checkpoints")
    model = build_model(_spec(config))
    state = load_file(str((adapter / ADAPTER_FILE) if adapter is not None else (root / "model.safetensors")))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(f"MusicVAE weights do not match the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return model.to(device)


def stack(examples: list[Any], device: Any):
    import numpy as np
    import torch

    inputs = torch.from_numpy(np.stack([np.asarray(e[0], np.float32) for e in examples])).to(device)
    targets = torch.from_numpy(np.stack([np.asarray(e[1], np.float32) for e in examples])).to(device)
    return inputs, targets


def fixed_objective(model: Any, examples: list[Any], device: Any) -> dict[str, float]:
    """A deterministic yardstick in eval mode: z = posterior mean, teacher forcing, beta = max_beta, free bits applied.

    (Upstream's own evaluation samples z and, for the melody model, feeds back its own samples; both are random.)"""
    import torch

    from arrietty.training.musicvae_runtime import elbo_terms

    spec = model.spec
    was = model.training
    model.eval()
    with torch.no_grad():
        inputs, targets = stack(examples, device)
        r_loss, kl, logits, _, _ = elbo_terms(model, inputs, targets, sample_z=False)
        kl_cost = torch.clamp(kl - spec.free_bits * math.log(2.0), min=0.0)
        if spec.kind == "melody":
            accuracy = float((logits.argmax(-1) == targets.argmax(-1)).float().mean())
        else:
            accuracy = float(((logits[..., :9] > 0) == (targets[..., :9] > 0.5)).float().mean())
    model.train(was)
    return {"loss": float(r_loss.mean() + spec.max_beta * kl_cost.mean()), "r_loss": float(r_loss.mean()),
            "kl_bits": float(kl.mean() / math.log(2.0)), "teacher_forced_accuracy": accuracy}


def train_musicvae(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    with _runtime_context(torch.device(config.trainer.device)):
        _train_musicvae(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)


def _train_musicvae(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.musicvae_data import read_examples, read_midis
    from arrietty.training.musicvae_runtime import TFAdam, clip_gradients, learning_rate, model_loss

    section = config.musicvae
    spec = _spec(config)
    device = torch.device(config.trainer.device)
    rng, np_rng = _seed(config.eval.seed)
    examples, skipped = read_examples(read_midis(config), spec.kind, rng=rng, np_rng=np_rng,
                                      augment=section.transpose_augmentation)
    for message in skipped:
        log_event("warning", "skip", f"MusicVAE skipped {message}", None)
    if not examples:
        raise ConfigError(f"No 2-bar {spec.kind} window could be read from the manifest's MIDI files (4/4, one tempo)")
    if config.trainer.weight_decay:
        log_event("warning", "config", "MusicVAE ignores trainer.weight_decay: upstream's Adam has none.", None)

    model = load_musicvae(config, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = TFAdam(trainable)
    batch_size = max(1, config.trainer.batch_size)
    accumulation = max(1, config.trainer.gradient_accumulation)
    per_epoch = max(1, math.ceil(len(examples) / (batch_size * accumulation)))
    total = per_epoch * max(1, config.trainer.epochs)
    grad_clip = config.trainer.max_grad_norm if config.trainer.max_grad_norm > 0 else float("inf")
    spec_for_clip = dataclasses.replace(spec, grad_clip=grad_clip)
    start_step = section.schedule_start_step
    if start_step < 0:
        provenance = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant) / "PROVENANCE.json"
        start_step = int(json.loads(provenance.read_text(encoding="utf-8"))["global_step"])
    fixed = examples[:FIXED_EXAMPLES]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before = fixed_objective(model, fixed, device)
    log_event("info", "launch", "Launching arrietty-native MusicVAE.", {
        "variant": config.trainer.model_variant, "config": spec.config_name, "examples": len(examples), "skipped": len(skipped),
        "trainable_parameters": sum(p.numel() for p in trainable), "steps": total,
        "schedule_start_step": start_step, "dropout_placement": spec.dropout_placement, "fixed_before": before,
    })

    generator = torch.Generator(device=device)
    generator.manual_seed(config.eval.seed)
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
            schedule_step = start_step + step
            optimizer.zero_grad()
            parts: dict[str, float] = {}
            for _ in range(accumulation):
                inputs, targets = stack(next_batch(), device)
                loss, parts = model_loss(model, inputs, targets, None, schedule_step, generator=generator)
                if not torch.isfinite(loss):
                    raise ConfigError(f"MusicVAE loss is not finite at step {step}")
                (loss / accumulation).backward()
            norm = clip_gradients(trainable, spec_for_clip)
            lr = learning_rate(spec, config.trainer.learning_rate, schedule_step)
            optimizer.step(lr)
            step += 1
            losses.append(float(loss.detach()))
            update_metrics(step, total, {"loss": losses[-1], "r_loss": parts["r_loss"], "kl_bits": parts["kl_bits"],
                                         "grad_norm": norm, "learning_rate": lr, "epoch": float(epoch)})
        mean = sum(losses) / len(losses)
        log_event("info", "epoch", f"MusicVAE epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}",
                  {"loss": mean, "kl_beta": parts.get("kl_beta"), "sampling_probability": parts.get("sampling_probability")})

    after = fixed_objective(model, fixed, device)
    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(final / ADAPTER_FILE),
              metadata={"format": "musicvae"})
    (final / ADAPTER_CONFIG).write_text(json.dumps({
        "backend": "musicvae", "variant": config.trainer.model_variant, "config": spec.config_name,
        "base": f"{VARIANT_FILES[config.trainer.model_variant][0]} ({SOURCE_REPO[0]})", "steps": step,
        "schedule_start_step": start_step, "schedule_end_step": start_step + step,
        "kind": "full fine-tune of every upstream variable", "terms": TERMS,
    }, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "MusicVAE fine-tuned.", {
        "adapter": str(final), "steps": step, "fixed_before": before, "fixed_after": after,
        "fixed_loss_before": before["loss"], "fixed_loss_after": after["loss"],
        "train_seconds": round(time.time() - started, 1), "peak_vram_gb": round(peak, 3)})


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No MusicVAE fine-tuned model ({ADAPTER_FILE}) found under {path}")
    return candidates[-1].parent


def slerp(p0, p1, t: float):
    """Spherical interpolation with a finite linear fallback at degenerate angles."""
    import numpy as np

    p0, p1 = np.asarray(p0), np.asarray(p1)
    if t == 0.0:
        return p0.copy()
    if t == 1.0:
        return p1.copy()
    norm0, norm1 = np.linalg.norm(p0), np.linalg.norm(p1)
    if norm0 == 0 or norm1 == 0:
        return (1.0 - t) * p0 + t * p1
    unit0, unit1 = p0 / norm0, p1 / norm1
    dot = np.clip(np.dot(np.squeeze(unit0), np.squeeze(unit1)), -1.0, 1.0)
    omega = np.arccos(dot)
    so = np.sin(omega)
    # A 1e-7 sine floor keeps float32 latent vectors stable near parallel angles.
    if abs(so) <= 1e-7:
        return (1.0 - t) * p0 + t * p1
    return np.sin((1.0 - t) * omega) / so * p0 + np.sin(t * omega) / so * p1


def window_agreement(kind: str, decoded, reference) -> float:
    """Melody: fraction of steps with the same event. Groove: fraction of (step, drum) hit decisions that agree."""
    import numpy as np

    decoded, reference = np.asarray(decoded), np.asarray(reference)
    if kind == "melody":
        return float((decoded.argmax(-1) == reference.argmax(-1)).mean())
    return float(((decoded[..., :9] > 0.5) == (reference[..., :9] > 0.5)).mean())


def generate_musicvae(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    with _runtime_context(torch.device(config.trainer.device)):
        _generate_musicvae(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)


def _generate_musicvae(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import torch

    from arrietty.training.musicvae_data import (groove_from_tensors, groove_tensors, melody_from_tensors, melody_tensors,
                                                 midi_to_note_sequence, sequences_to_midi)

    section = config.musicvae
    spec = _spec(config)
    device = torch.device(config.trainer.device)
    _, np_rng = _seed(config.eval.seed)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(Path(config.eval.adapter_path))
        settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if settings.get("variant") != config.trainer.model_variant:
            raise ConfigError(f"The MusicVAE adapter was trained on {settings.get('variant')}; trainer.model_variant is {config.trainer.model_variant}")
    model = freeze_loaded_model(load_musicvae(config, device, adapter).eval())
    generator = torch.Generator(device=device)
    generator.manual_seed(config.eval.seed)

    def windows(path: Path) -> list[Any]:
        sequence = midi_to_note_sequence(path)
        if spec.kind == "melody":
            found = melody_tensors(sequence, training=False)
            return [(w, w) for w in found]
        inputs, targets, _ = groove_tensors(sequence, inferring=True)
        return list(zip(inputs, targets))

    references: list[Any] = []
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate"), torch.no_grad():
        if section.mode == "sample":
            z = torch.from_numpy(np_rng.randn(section.num_outputs, spec.z_size).astype(np.float32)).to(device)
        else:
            first = windows(Path(section.input_midi))
            if not first:
                raise ConfigError(f"No 2-bar {spec.kind} window in {Path(section.input_midi).name} (4/4 with one tempo is required)")
            if section.mode == "reconstruct":
                chosen = first[:section.num_outputs]
            else:
                last = windows(Path(section.input_midi_end))
                if not last:
                    raise ConfigError(f"No 2-bar {spec.kind} window in {Path(section.input_midi_end).name}")
                chosen = [first[0], last[0]]
            inputs = torch.from_numpy(np.stack([np.asarray(c[0], np.float32) for c in chosen])).to(device)
            mu, _ = model.encode(inputs)
            references = [c[1] for c in chosen]
            if section.mode == "reconstruct":
                z = mu
            else:
                mu_np = mu.cpu().numpy()
                z = torch.from_numpy(np.array([slerp(mu_np[0], mu_np[1], t) for t in np.linspace(0, 1, section.interpolation_steps)],
                                              dtype=np.float32)).to(device)
        samples, _ = model.decode(z, spec.max_seq_len, section.temperature, generator)
    samples_np = samples.float().cpu().numpy()
    sequences = melody_from_tensors(samples_np) if spec.kind == "melody" else groove_from_tensors(samples_np, inferring=True)
    configured = config.eval.audio_output or (run_dir / "musicvae.wav")
    wav = (configured if configured.suffix else configured / "musicvae.wav").with_suffix(".wav")
    midi = wav.with_suffix(".mid")
    seconds = sequences_to_midi(sequences, midi)
    payload: dict[str, Any] = {"path": str(wav), "midi": str(midi), "mode": section.mode, "outputs": len(sequences),
                               "notes_per_output": [len(s.notes) for s in sequences], "seconds": round(seconds, 3),
                               "temperature": section.temperature, "adapter": str(adapter) if adapter else None}
    if section.mode == "reconstruct":
        payload["agreement_with_input"] = [window_agreement(spec.kind, s, r) for s, r in zip(samples_np, references)]
    elif section.mode == "interpolate":
        payload["endpoint_agreement"] = [window_agreement(spec.kind, samples_np[0], references[0]),
                                         window_agreement(spec.kind, samples_np[-1], references[1])]
    payload["rendered_notes"] = render_wav(section.soundfont_path, midi, wav)
    if device.type == "cuda":
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    midi.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_event("info", "sample", f"MusicVAE wrote {len(sequences)} {spec.kind} phrase(s).", payload)
    update_metrics(1, 1, {"output": str(midi), "phrases": float(len(sequences))})


def _drum_voice(pitch: int, velocity: int, rng) -> Any:
    """A short synthetic hit per General MIDI drum family (playback preview only)."""
    import numpy as np

    families = {36: "kick", 35: "kick", 38: "snare", 40: "snare", 37: "snare", 42: "closed", 44: "closed", 22: "closed",
                46: "open", 26: "open", 45: "tom_low", 43: "tom_low", 48: "tom_mid", 47: "tom_mid", 50: "tom_high",
                49: "crash", 57: "crash", 55: "crash", 52: "crash", 51: "ride", 59: "ride", 53: "ride"}
    family = families.get(pitch, "closed")
    length = {"kick": 0.35, "snare": 0.25, "closed": 0.06, "open": 0.35, "crash": 1.0, "ride": 0.5}.get(family, 0.3)
    t = np.arange(int(length * SAMPLE_RATE)) / SAMPLE_RATE
    noise = rng.uniform(-1, 1, t.size)
    if family == "kick":
        wave = np.sin(2 * np.pi * (50 * t + 60 * (1 - np.exp(-t * 30)) / 30)) * np.exp(-t * 12)
    elif family == "snare":
        wave = 0.6 * noise * np.exp(-t * 18) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    elif family.startswith("tom"):
        base = {"tom_low": 110, "tom_mid": 150, "tom_high": 200}[family]
        wave = np.sin(2 * np.pi * base * t) * np.exp(-t * 10)
    else:
        bright = np.diff(noise, prepend=0.0)
        wave = bright * np.exp(-t * {"closed": 60, "open": 8, "crash": 3, "ride": 6}[family])
    return wave * (velocity / 127.0) * 0.6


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
    rng = np.random.default_rng(0)
    for instrument in midi.instruments:
        if instrument.is_drum:
            for note in instrument.notes:
                voice = _drum_voice(note.pitch, note.velocity, rng)
                start = int(note.start * SAMPLE_RATE)
                end = min(total, start + voice.size)
                audio[start:end] += voice[:end - start]
        else:
            tone = instrument.synthesize(fs=SAMPLE_RATE)
            audio[:min(total, tone.size)] += tone[:total]
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 0.95:
        audio *= 0.95 / peak
    sf.write(str(wav_path), audio.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    return notes
