"""Fit and reload a text conditioning preset, or generate with local MRT assets."""
from __future__ import annotations

import csv
import json
import math
import os
import struct
import sys
import subprocess
import wave
from collections import Counter
from pathlib import Path
from dataclasses import asdict

from arrietty.api_magenta_rt import CHANNELS, FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE, MockAccompaniment
from arrietty.config import ConfigError, RunConfig
from arrietty.assets.magenta_rt import PRESET_FILE, PRESET_KIND, read_conditioning_preset, resolve_engine
from arrietty.training.magenta_rt_worker import _midi_frames

def train_magenta_rt(config: RunConfig, *, run_dir: Path, log_event, update_metrics) -> None:
    source = config.dataset.manifest_csv
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        column = "caption"
        if column not in (rows.fieldnames or ()):
            raise ConfigError(f"Magenta RealTime requires a {column!r} column.")
        counts = Counter(caption for row in rows if (caption := (row[column] or "").strip()))
    if not counts:
        raise ConfigError("Magenta RealTime requires at least one nonempty caption.")
    prompt = min(counts, key=lambda caption: (-counts[caption], caption))
    final = run_dir / "final_adapter"
    final.mkdir(parents=True, exist_ok=True)
    (final / PRESET_FILE).write_text(json.dumps({
        "kind": PRESET_KIND, "variant": config.trainer.model_variant, "prompt": prompt,
    }, indent=2) + "\n", encoding="utf-8")
    log_event("info", "complete", "Magenta RealTime caption conditioning preset fitted.", {"adapter": str(final)})
    update_metrics(1, 1, {"caption_count": sum(counts.values()), "selected_caption_count": counts[prompt]})


def _prompt(config: RunConfig) -> str:
    adapter = config.eval.adapter_path
    if adapter is None:
        return config.magenta_rt.prompt or "instrumental music"
    try:
        variant, prompt = read_conditioning_preset(adapter / PRESET_FILE if adapter.is_dir() else adapter)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Unable to load Magenta RealTime conditioning preset: {exc}") from exc
    if variant != config.trainer.model_variant:
        raise ConfigError("Magenta RealTime conditioning preset has an incompatible format or variant.")
    return config.magenta_rt.prompt or prompt


def _mock_frames(config: RunConfig, prompt: str):
    settings = config.magenta_rt
    if settings.input_audio:
        session = MockAccompaniment()
        with wave.open(str(settings.input_audio), "rb") as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, CHANNELS, 2):
                raise ConfigError("Mock input requires 48 kHz stereo PCM16 WAV.")
            while frame := source.readframes(FRAME_SAMPLES):
                yield session.exchange(frame.ljust(FRAME_BYTES, b"\0"))[:len(frame)]
        return
    phase = 0.0
    notes_by_frame = _midi_frames(settings.midi_path, settings.frames) if settings.midi_path else [None] * settings.frames
    for notes in notes_by_frame:
        pitch = next((index for index, value in enumerate(notes or []) if value), 48 + sum(prompt.encode()) % 24)
        step = 2 * math.pi * 440 * 2 ** ((pitch - 69) / 12) / SAMPLE_RATE
        samples = [round(2048 * math.sin(phase + step * index)) for index in range(FRAME_SAMPLES)]
        phase = (phase + step * FRAME_SAMPLES) % (2 * math.pi)
        yield struct.pack(f"<{FRAME_SAMPLES * CHANNELS}h", *(sample for sample in samples for _ in range(CHANNELS)))


def generate_magenta_rt(config: RunConfig, *, run_dir: Path, log_event, update_metrics) -> None:
    prompt = _prompt(config)
    engine = resolve_engine(config.magenta_rt.engine)
    configured = config.eval.audio_output or (run_dir / "magenta_rt.wav")
    output = configured if configured.suffix else configured / "magenta_rt.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    if engine == "mock":
        with wave.open(str(output), "wb") as target:
            target.setparams((CHANNELS, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            for pcm in _mock_frames(config, prompt):
                target.writeframesraw(pcm)
    else:
        python = os.environ.get("ARRIETTY_MAGENTA_RT_PYTHON")
        if not python and sys.version_info < (3, 12):
            raise ConfigError("Set ARRIETTY_MAGENTA_RT_PYTHON to the Magenta RealTime Python 3.12 interpreter.")
        request = {
            "settings": asdict(config.magenta_rt), "variant": config.trainer.model_variant,
            "checkpoints_dir": config.trainer.checkpoints_dir, "prompt": prompt, "engine": engine,
            "output": output,
        }
        try:
            subprocess.run(
                [python or sys.executable, str(Path(__file__).with_name("magenta_rt_worker.py"))],
                input=json.dumps(request, default=str), text=True, encoding="utf-8", check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                lines = [
                    ln for ln in exc.stderr.strip().splitlines()
                    if not ln.startswith(("For simplicity, JAX has removed", "Set JAX_TRACEBACK_FILTERING"))
                ]
                detail = "\n".join(lines[-12:])[-800:] if lines else exc.stderr.strip()[-800:]
            else:
                detail = str(exc)
            raise ConfigError(f"Magenta RealTime worker failed: {detail}") from exc
    log_event("info", "sample", "Magenta RealTime audio stream written.", {"path": str(output), "engine": engine})
    update_metrics(1, 1, {"output": str(output), "engine": engine})
