"""Frozen music features and small supervised or residual PyTorch projections."""
from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from arrietty.config import ConfigError
from arrietty.configs.audio_midi import TRANSCRIPTION
from arrietty.training.audio_midi import PRESET_FILE, _input, _midi, _notes, _read_audio
from arrietty.training.runtime_io import write_json_atomic as _write_json

PITCHES = 128
CHROMA = 12


def _pitch_profile(midi):
    counts = np.zeros(PITCHES, dtype=np.float32)
    for track in midi.tracks:
        for msg in track:
            if msg.type == "note_on" and msg.velocity:
                counts[msg.note] += 1
    return counts / max(float(counts.max()), 1)


def _audio_pitches(path):
    audio, rate = _read_audio(path)
    size = max(128, round(rate * 0.1))
    mono = audio.mean(axis=1)
    window = np.hanning(size)
    frequencies = np.fft.rfftfreq(size, 1 / rate)
    mask = frequencies >= 27.5
    bins = np.clip(np.rint(69 + 12 * np.log2(frequencies[mask] / 440)), 0, 127).astype(int)
    for index in range(0, len(mono), size):
        frame = mono[index:index + size]
        amplitudes = np.abs(np.fft.rfft(frame * window[:len(frame)], n=size))[mask]
        peaks = (amplitudes >= np.r_[0, amplitudes[:-1]]) & (amplitudes > np.r_[amplitudes[1:], 0])
        salience = np.zeros(PITCHES, dtype=np.float32)
        np.maximum.at(salience, bins[peaks], amplitudes[peaks])
        salience /= max(float(salience.max()), 0.05)
        yield salience, round(index * 960 / rate), round((index + len(frame)) * 960 / rate)


def _cpu_transcription(audio, output):
    notes = []
    for salience, start, end in _audio_pitches(audio):
        if end > start:
            notes.extend((int(pitch), start, end) for pitch in np.flatnonzero(salience >= 0.22))
    if not notes:
        raise ConfigError("No pitched notes were detected.")
    _notes(output, notes)


def _chroma(pitches):
    return np.bincount(np.arange(PITCHES) % CHROMA, weights=pitches, minlength=CHROMA).astype(np.float32)


def _text_features(text):
    import hashlib
    import re

    chroma = np.zeros(CHROMA, dtype=np.float32)
    for word in re.findall(r"\w+", text.casefold()):
        digest = hashlib.sha256(word.encode()).digest()
        chroma[digest[0] % CHROMA] += 1 if digest[1] % 2 else -1
    return chroma


def _unit(values):
    norm = float(np.linalg.norm(values))
    return values / max(norm, 1e-8)


def _features(config, run_dir):
    settings = config.audio_midi
    backend, variant = config.trainer.backend, config.trainer.model_variant
    vectors = {}
    if settings.source_audio:
        path = _input(settings.source_audio, "source audio")
        vectors["audio"] = lambda: _chroma(np.mean([frame for frame, _, _ in _audio_pitches(path)], axis=0))
    if settings.midi_path and backend == "clamp3":
        midi = _midi(_input(settings.midi_path, "source MIDI"))
        vectors["midi"] = lambda: _chroma(_pitch_profile(midi))
    if settings.prompt.strip() and (backend == "clamp3" or variant == "muq_mulan_large"):
        vectors["text"] = lambda: _text_features(settings.prompt)
    if not vectors or (backend != "clamp3" and "audio" not in vectors):
        raise ConfigError("Provide source audio, or MIDI or text for CLaMP 3.")
    if settings.engine == "native":
        from arrietty.training.music_analysis_native import embeddings

        return embeddings(config, tuple(vectors), run_dir)
    from arrietty.training.audio_midi import require_synthetic_cpu_engine_allowed

    require_synthetic_cpu_engine_allowed(backend)
    return {key: _unit(get()) for key, get in vectors.items()}


def _transcription(config, output):
    source = _input(config.audio_midi.source_audio, "source audio")
    metadata = {}
    if config.audio_midi.engine == "native":
        from arrietty.training.music_analysis_native import transcribe

        metadata = transcribe(config, source, output)
    else:
        from arrietty.training.audio_midi import require_synthetic_cpu_engine_allowed

        require_synthetic_cpu_engine_allowed(config.trainer.backend)
        _cpu_transcription(source, output)
    return _midi(output), metadata


def _project(x, left, right, scale):
    return x + (x @ left.T) @ right.T * scale


def _identity(config):
    return {"backend": config.trainer.backend, "variant": config.trainer.model_variant,
            "engine": config.audio_midi.engine, "version": 1}


def validate_music_preset(data):
    from arrietty.configs.audio_midi import MUSIC_VARIANTS

    if (data["variant"] not in MUSIC_VARIANTS[data["backend"]] or data["version"] != 1
            or data["engine"] not in {"cpu", "native"}):
        raise ValueError("adapter identity")
    left, right = (np.asarray(data[key], dtype=np.float32) for key in ("left", "right"))
    if (left.ndim != 2 or not left.size or right.shape != left.T.shape
            or not np.isfinite(left).all() or not np.isfinite(right).all()
            or not np.isfinite(data["scale"]) or data["scale"] <= 0):
        raise ValueError("adapter projection")
    return left, right


def _training_pairs(config, rows, manifest, run_dir):
    transcription = config.trainer.backend in TRANSCRIPTION
    for row in rows:
        paths = {key: manifest.parent / row[key] if row.get(key) else None for key in ("audio_path", "midi_path")}
        settings = replace(config.audio_midi, source_audio=paths["audio_path"],
                           midi_path=paths["midi_path"], prompt=row.get("caption") or "")
        sample = replace(config, audio_midi=settings)
        if transcription:
            expected = _midi(_input(paths["midi_path"], "reference MIDI"))
            generated, _ = _transcription(sample, run_dir / "prediction.mid")
            yield _pitch_profile(generated), _pitch_profile(expected)
        else:
            features = list(_features(sample, run_dir).values())
            target = _unit(np.mean(features, axis=0))
            # With one view, train a denoising projection over deterministic held-out bins.
            for vector in features:
                if len(features) > 1:
                    yield vector, target
                else:
                    for offset in range(2):
                        masked = vector.copy()
                        masked[offset::2] = 0
                        yield masked, vector


def train_music(config, *, run_dir, log_event, update_metrics):
    import tempfile

    import torch

    manifest = _input(config.dataset.manifest_csv, "training CSV")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ConfigError("The fitting manifest has no rows.")
    with tempfile.TemporaryDirectory(dir=run_dir) as scratch:
        inputs, labels = zip(*_training_pairs(config, rows, manifest, Path(scratch)), strict=True)
    x, y = (torch.as_tensor(np.stack(v), dtype=torch.float32) for v in (inputs, labels))
    width = x.shape[1]
    rank = min(width, max(1, config.lora.rank))
    scale = config.lora.alpha / rank
    generator = torch.Generator(device="cpu").manual_seed(config.eval.seed)
    left = torch.nn.Parameter(torch.randn(rank, width, generator=generator) / width**0.5)
    right = torch.nn.Parameter(torch.zeros(width, rank))
    optimizer = torch.optim.Adam([left, right], lr=config.trainer.learning_rate)
    epochs = config.trainer.epochs
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(_project(x, left, right, scale), y)
        loss.backward()
        optimizer.step()
        update_metrics(epoch, epochs, {"global_step": epoch, "epoch": epoch, "loss": float(loss.detach())})
    preset = {**_identity(config), "left": left.detach().tolist(), "right": right.detach().tolist(), "scale": scale}
    validate_music_preset(preset)
    target = run_dir / "final_adapter" / PRESET_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_json(target, preset)
    log_event("info", "Saved music projection adapter.", {"path": str(target)})


def _output_path(config, run_dir, suffix):
    configured = config.eval.audio_output or run_dir / "samples"
    output = (configured.with_name(configured.stem + suffix) if configured.suffix
              else configured / (config.trainer.backend + suffix))
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def generate_music(config, *, run_dir, log_event, update_metrics):
    from arrietty.training.audio_midi import read_preset

    backend = config.trainer.backend
    adapter = config.eval.adapter_path
    projection = None
    if adapter:
        preset = read_preset(adapter, backend=backend, variant=config.trainer.model_variant)
        if preset["engine"] != config.audio_midi.engine:
            raise ConfigError("Music projection adapter requires the same feature engine used during fitting.")
        projection = (*validate_music_preset(preset), preset["scale"])

    def apply(vector):
        if projection is None:
            return vector
        if vector.shape != (projection[0].shape[1],):
            raise ConfigError("Music projection width differs from the current feature width.")
        return _project(vector, *projection)

    if backend in TRANSCRIPTION:
        output = _output_path(config, run_dir, ".mid")
        midi, metadata = _transcription(config, output)
        if projection:
            profile = _pitch_profile(midi)
            correction = apply(profile) - profile
            for track in midi.tracks:
                for msg in track:
                    if msg.type == "note_on" and msg.velocity:
                        msg.velocity = int(np.clip(round(msg.velocity + correction[msg.note] * 127), 1, 127))
            midi.save(output)
        if backend == "sheetsage2":
            profile = _chroma(_pitch_profile(midi))
            if not metadata:
                candidates = [(float(sum(profile[(root + interval) % 12] for interval in triad)), root, quality)
                              for root in range(12) for quality, triad in (("major", (0, 4, 7)), ("minor", (0, 3, 7)))]
                _, root, quality = max(candidates)
                metadata = {"estimated_chord": {"root_pitch_class": root, "quality": quality}}
            _write_json(output.with_suffix(".lead-sheet.json"), {**_identity(config), **metadata})
    else:
        output = _output_path(config, run_dir, ".embedding.json")
        vectors = {key: _unit(apply(vector)) for key, vector in _features(config, run_dir).items()}
        primary = next(iter(vectors))
        embedding = vectors[primary]
        _write_json(output, {**_identity(config), "modality": primary, "embedding": embedding.tolist(),
                             "similarity": {key: float(np.clip(embedding @ vec, -1, 1))
                                            for key, vec in vectors.items()}})
    update_metrics(1, 1, {"global_step": 1})
    log_event("info", "Generated music artifact.", {"path": str(output)})

