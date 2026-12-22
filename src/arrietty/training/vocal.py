"""Offline vocal reference rendering and reusable PyTorch output adapters."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np
import soundfile as sf

from arrietty.config import ConfigError
from arrietty.configs.audio_midi import SOULX_SVC
from arrietty.training.audio_midi import PRESET_FILE, _input, _midi, _read_audio, read_preset
from arrietty.training.foley_svc import _features, fit_projection, validate_adapter
from arrietty.training.music_analysis import _output_path, _write_json
from arrietty.training.open_generation import _audio_pair

RATE = 16000
NOTE_VALUES = {
    "<NOTE_1>": 4, "<NOTE_2>": 2, "<NOTE_4>": 1, "<NOTE_8>": 0.5,
    "<NOTE_16>": 0.25, "<NOTE_32>": 0.125,
    "<NOTE_DOT_1>": 6, "<NOTE_DOT_2>": 3, "<NOTE_DOT_4>": 1.5,
    "<NOTE_DOT_8>": 0.75, "<NOTE_DOT_16>": 0.375, "<NOTE_DOT_32>": 0.1875,
}


def midi_score(path):
    """Return timed notes in seconds and the initial tempo, across all tracks."""
    midi = _midi(_input(path, "source MIDI"))
    tempo = initial_tempo = 500000
    time = 0.0
    active = {}
    notes = []
    for msg in mido.merge_tracks(midi.tracks):
        time += mido.tick2second(msg.time, midi.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
            if time == 0:
                initial_tempo = tempo
        elif msg.type in {"note_on", "note_off"} and msg.channel != 9:
            key = msg.channel, msg.note
            if msg.type == "note_on" and msg.velocity:
                active.setdefault(key, []).append(time)
            elif active.get(key):
                start = active[key].pop(0)
                if start < time:
                    notes.append((start, time, msg.note))
    if not notes:
        raise ConfigError("The MIDI score must contain at least one complete pitched note.")
    return sorted(notes), round(mido.tempo2bpm(initial_tempo))


def _reference_audio(config):
    settings = config.audio_midi
    backend = config.trainer.backend
    if config.trainer.model_variant == SOULX_SVC:
        audio, rate = _read_audio(_input(settings.source_audio, "source vocals"))
        mix = 0.25
        if settings.reference_audio is not None:
            reference, _ = _read_audio(_input(settings.reference_audio, "timbre reference"))
            mix = float(np.clip(np.abs(np.diff(reference, axis=0)).mean(), 0.05, 0.7)) if len(reference) > 1 else mix
        previous = np.concatenate((audio[:1], audio[:-1]))
        return (1 - mix) * audio + mix * previous, rate

    from arrietty.training.vocal_native import vocalrender_score

    identity = hashlib.sha256(
        f"{config.trainer.model_variant}\0{config.eval.seed}\0{settings.lyrics}\0{settings.prompt}".encode()
    ).digest()
    if settings.midi_path is not None:
        notes, _ = midi_score(settings.midi_path)
    elif backend == "vocalrender":
        score = vocalrender_score(settings)
        time = 0.0
        notes = []
        for pitch, value in zip(score["pitch"], score["note"], strict=True):
            end = time + NOTE_VALUES[value] * 60 / score["bpm"]
            if pitch:
                notes.append((time, end, pitch))
            time = end
    else:
        notes = [(0.0, 0.6, 55 + identity[0] % 19)]
    if not notes or max(end for _, end, _ in notes) > 120:
        raise ConfigError("The CPU vocal renderer requires voiced notes within 120 seconds.")
    audio = np.zeros(round(max(end for _, end, _ in notes) * RATE), dtype=np.float32)
    for start, end, pitch in notes:
        i, j = round(start * RATE), round(end * RATE)
        ticks = np.arange(j - i) / RATE
        phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * ticks
        envelope = np.minimum(1, np.minimum(ticks, (j - i) / RATE - ticks) * 55)
        audio[i:j] += envelope * (0.25 * np.sin(phase) + (0.03 + identity[1] / 4000) * np.sin(phase * 2))
    return np.clip(audio, -1, 1)[:, None], RATE


def _render(config, scratch):
    if config.audio_midi.engine == "native":
        from arrietty.training.vocal_native import native_render

        with TemporaryDirectory(dir=scratch) as directory:
            return _read_audio(native_render(config, Path(directory).resolve()))
    from arrietty.training.audio_midi import require_synthetic_cpu_engine_allowed

    require_synthetic_cpu_engine_allowed(config.trainer.backend)
    return _reference_audio(config)


def _training_pairs(config, manifest, scratch):
    paths = {
        "midi_path": "midi_path", "source_audio": "source_audio_path", "reference_audio": "reference_audio",
        "score_path": "score_path", "reference_score": "reference_score",
    }
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if "audio_path" not in (rows.fieldnames or ()):
            raise ConfigError("Vocal training CSV requires audio_path.")
        for row in rows:
            settings = replace(
                config.audio_midi,
                prompt=(row.get("caption") or "").strip() or config.audio_midi.prompt,
                lyrics=(row.get("lyrics") or "").strip() or config.audio_midi.lyrics,
                **{key: manifest.parent / value for key, column in paths.items()
                   if (value := (row.get(column) or "").strip())},
            )
            target = _read_audio(_input(manifest.parent / (row.get("audio_path") or "").strip(), "target WAV"))
            yield _audio_pair(_render(replace(config, audio_midi=settings), scratch), target)


def train_vocal(config, *, run_dir, log_event, update_metrics):
    settings = config.audio_midi
    if settings.engine == "native" and (settings.native_training_input or settings.native_runner):
        from arrietty.training.vocal_training import train_native_vocal

        return train_native_vocal(config, run_dir, log_event, update_metrics)
    manifest = _input(config.dataset.manifest_csv, "vocal training CSV")
    save_vocal_projection(config, _training_pairs(config, manifest, run_dir), run_dir, log_event, update_metrics)


def save_vocal_projection(config, pairs, run_dir, log_event, update_metrics):
    adapter = fit_projection(config, list(pairs), update_metrics)
    path = run_dir / "final_adapter" / PRESET_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, adapter)
    log_event("info", "complete", "Saved vocal projection adapter.", {"path": str(path)})


def generate_vocal(config, *, run_dir, log_event, update_metrics):
    render_vocal_projection(config, lambda effective: _render(effective, run_dir), run_dir, log_event, update_metrics)


def render_vocal_projection(config, render, run_dir, log_event, update_metrics):
    path = config.eval.adapter_path
    adapter = read_preset(path, backend=config.trainer.backend, variant=config.trainer.model_variant) if path else None
    if adapter and adapter.get("kind") == "native_vocal_checkpoint":
        from arrietty.training.vocal_training import load_export

        if config.audio_midi.engine != "native":
            raise ConfigError("A native vocal checkpoint requires the native engine.")
        checkpoint = load_export(path, adapter)
        settings = config.audio_midi
        source = settings.upstream_source or (settings.native_checkpoint if config.trainer.backend == "humaneness_sv" else None)
        config = replace(config, audio_midi=replace(settings, native_checkpoint=checkpoint, upstream_source=source))
        adapter = None
    if adapter and adapter["engine"] != config.audio_midi.engine:
        raise ConfigError("The vocal projection adapter requires the same engine used during fitting.")
    audio, rate = render(config)
    if adapter:
        left, right, scale = validate_adapter(adapter)
        audio = audio + (_features(audio) @ (right @ left)).T * scale
    output = _output_path(config, run_dir, ".wav")
    sf.write(output, np.clip(audio, -1, 1), rate, subtype="PCM_16")
    update_metrics(1, 1, {"global_step": 1})
    log_event("info", "sample", "Rendered vocals.", {"path": str(output)})
