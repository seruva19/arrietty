"""Paired waveform projection for Foley and singing voice conversion.

The CPU engine is a reference renderer for local workflows. The native engine
delegates base rendering to a caller-provided runner and fits the same output
projection against paired WAV targets, keeping the base renderer frozen.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from arrietty.artifact_contracts import VideoRef
from arrietty.config import ConfigError
from arrietty.configs.audio_midi import VARIANTS, VIDEO_INPUT
from arrietty.configs.yingmusic_singer import VARIANTS as YINGMUSIC_VARIANTS
from arrietty.training.audio_midi import PRESET_FILE, _input, _read_audio, read_preset
from arrietty.training.music_analysis import _output_path, _write_json

FEATURES = 6
FOLEY_RATE = 44_100
VIDEO_FEATURE_FPS = 12


def _video_frames(ref: VideoRef):
    decoder = shutil.which("ffmpeg")
    if not decoder:
        raise ConfigError("Install FFmpeg to run CPU Foley.")
    try:
        rendered = subprocess.run(
            [decoder, "-nostdin", "-v", "error", "-threads", "1", "-i", ref.path,
             "-map", "0:V:0", "-an", "-vf", f"fps={VIDEO_FEATURE_FPS},scale=32:32,format=gray",
             "-frames:v", str(VIDEO_FEATURE_FPS * 120 + 1), "-filter_threads", "1",
             "-threads", "1", "-f", "rawvideo", "pipe:1"],
            check=True, capture_output=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"Cannot decode video: {Path(ref.path).name}.") from exc
    frames = np.frombuffer(rendered.stdout, dtype=np.uint8).reshape(-1, 32 * 32)
    if not 0 < len(frames) <= VIDEO_FEATURE_FPS * 120:
        raise ConfigError("CPU Foley requires a readable video up to 120 seconds.")
    return frames.astype(np.float32) / 255


def _cpu_foley(ref, prompt, backend, seed):
    frames = _video_frames(ref)
    motion = np.mean(np.abs(np.diff(frames, axis=0, prepend=frames[:1])), axis=1)
    brightness = frames.mean(axis=1)
    ticks = np.arange(round(len(frames) * FOLEY_RATE / VIDEO_FEATURE_FPS)) / FOLEY_RATE
    positions = np.arange(len(frames)) / VIDEO_FEATURE_FPS
    envelope = np.interp(ticks, positions, 0.02 + 0.5 * motion + 0.05 * brightness)
    identity = hashlib.sha256(f"{backend}\0{prompt}".encode()).digest()
    rng = np.random.default_rng(seed % 2**32)
    carrier = 0.6 * np.sin(2 * np.pi * (110 + identity[0]) * ticks) + 0.18 * rng.standard_normal(len(ticks))
    return (envelope * carrier).astype(np.float32)[:, None], FOLEY_RATE


def native_preflight(config):
    from arrietty.training.native_runner import SUPPORTED_BACKENDS, default_native_runner_path

    settings = config.audio_midi
    if settings.native_runner is None and config.trainer.backend in SUPPORTED_BACKENDS:
        runner = default_native_runner_path()
    else:
        runner = _input(settings.native_runner, "native runner Python")
        if runner.suffix.lower() != ".py":
            raise ConfigError("The native runner must be a local Python file.")
    checkpoint = settings.native_checkpoint
    if checkpoint is None or not checkpoint.exists():
        raise ConfigError("Provide the locally provisioned native checkpoint or snapshot directory.")
    return runner.resolve(), checkpoint.resolve()


def _native_render(config, source, prompt, scratch):
    from arrietty.training.native_runner import default_native_runner_path

    runner, checkpoint = native_preflight(config)
    output = Path(scratch) / "native.wav"
    output.unlink(missing_ok=True)
    command = [
        sys.executable, str(runner), "--backend", config.trainer.backend, "--variant",
        config.trainer.model_variant, "--checkpoint", str(checkpoint),
        "--input", str(source.resolve()), "--prompt", prompt, "--seed", str(config.eval.seed),
        "--device", str(config.trainer.device), "--output", str(output.resolve()),
    ]
    if runner == default_native_runner_path():
        if config.audio_midi.upstream_source is not None:
            command.extend(["--upstream-source", str(config.audio_midi.upstream_source.resolve())])
        if config.audio_midi.reference_audio is not None:
            command.extend(["--reference-audio", str(config.audio_midi.reference_audio.resolve())])
        if config.audio_midi.lyrics:
            command.extend(["--lyrics", config.audio_midi.lyrics])
        qmode = getattr(config.trainer, "quantization_mode", "none")
        if qmode and qmode != "none":
            command.extend(["--quantization-mode", str(qmode)])
        swap_count = int(getattr(config.trainer, "block_swap_count", 0) or 0)
        if swap_count > 0:
            command.extend(["--block-swap-count", str(swap_count)])
        res_blocks = int(getattr(config.trainer, "block_swap_resident_blocks", -1))
        if res_blocks >= 0:
            command.extend(["--block-swap-resident-blocks", str(res_blocks)])
        res_frac = float(getattr(config.trainer, "block_swap_resident_fraction", 1.0))
        if res_frac < 1.0:
            command.extend(["--block-swap-resident-fraction", str(res_frac)])
        if not bool(getattr(config.trainer, "quantization_fail_if_unsupported", True)):
            command.append("--allow-unsupported-quantization")
        if not bool(getattr(config.trainer, "block_swap_fail_if_unsupported", True)):
            command.append("--allow-unsupported-block-swap")
    try:
        subprocess.run(command, check=True, cwd=runner.parent, timeout=900, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        tail = f"\n{detail[-800:]}" if detail else ""
        raise ConfigError(f"{config.trainer.backend} native runner failed: {exc}{tail}") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"{config.trainer.backend} native runner failed: {exc}") from exc
    return _read_audio(_input(output, "native runner output WAV"))


def _render(config, source, prompt, scratch):
    foley = config.trainer.backend in VIDEO_INPUT
    source = _input(source, "source video" if foley else "source vocal audio")
    if config.audio_midi.engine == "native":
        return _native_render(config, source, prompt, scratch)
    from arrietty.training.audio_midi import require_synthetic_cpu_engine_allowed

    require_synthetic_cpu_engine_allowed(config.trainer.backend)
    if foley:
        return _cpu_foley(VideoRef(path=str(source)), prompt, config.trainer.backend, config.eval.seed)
    audio, rate = _read_audio(source)
    # A lightweight timbre baseline preserves the source pitch and timing.
    previous = np.concatenate((audio[:1], audio[:-1]))
    return 0.75 * audio + 0.25 * previous, rate


def _features(audio):
    padded = np.pad(audio.T, ((0, 0), (FEATURES - 1, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, FEATURES, axis=1)


def _identity(config):
    return {"backend": config.trainer.backend, "variant": config.trainer.model_variant,
            "engine": config.audio_midi.engine, "version": 1}


def validate_adapter(data):
    variants = YINGMUSIC_VARIANTS if data['backend'] == 'yingmusic_singer' else VARIANTS[data['backend']]
    if (data["version"] != 1 or data["variant"] not in variants
            or data["engine"] not in {"cpu", "native"}):
        raise ValueError("adapter identity")
    left = np.asarray(data["left"], dtype=np.float32)
    right = np.asarray(data["right"], dtype=np.float32)
    scale = data["scale"]
    if (left.ndim != 2 or not 1 <= left.shape[0] <= FEATURES or left.shape[1] != FEATURES
            or right.shape != (left.shape[0],) or not np.isfinite(left).all()
            or not np.isfinite(right).all() or not np.isfinite(scale) or scale <= 0):
        raise ValueError("waveform projection")
    return left, right, scale


def _training_examples(config, manifest, scratch):
    column = "video_path" if config.trainer.backend in VIDEO_INPUT else "source_audio_path"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {column, "audio_path"} <= set(rows.fieldnames or ()):
            raise ConfigError(f"Training CSV requires {column} and audio_path.")
        for line, row in enumerate(rows, start=2):
            source_path = (row.get(column) or "").strip()
            target_path = (row.get("audio_path") or "").strip()
            if not source_path or not target_path:
                raise ConfigError(f"Training CSV row {line} requires {column} and audio_path.")
            prompt = row.get("caption") or config.audio_midi.prompt
            base, rate = _render(config, manifest.parent / source_path, prompt, scratch)
            target, target_rate = _read_audio(_input(manifest.parent / target_path, "target audio"))
            # Use the overlapping interval on the input timeline.
            count = min(len(base), (len(target) * rate + target_rate - 1) // target_rate)
            if not count:
                raise ConfigError("Training input and target have no overlapping samples.")
            indices = np.linspace(0, count - 1, min(count, 32768), dtype=np.int64)
            outputs = np.interp(indices * target_rate / rate, np.arange(len(target)), target.mean(axis=1))
            yield _features(base)[:, indices].reshape(-1, FEATURES), np.tile(outputs, base.shape[1])


def fit_projection(config, pairs, update_metrics, *, variants=None):
    import torch

    if not pairs:
        raise ConfigError("The paired training manifest has no rows.")

    def tensors(rows):
        return tuple(torch.as_tensor(np.concatenate(values), dtype=torch.float32)
                     for values in zip(*rows, strict=True))

    x, y = tensors(pairs)
    rank = min(FEATURES, config.lora.rank)
    scale = config.lora.alpha / rank
    generator = torch.Generator(device="cpu").manual_seed(config.eval.seed)
    left = torch.nn.Parameter(torch.randn(rank, FEATURES, generator=generator) / FEATURES**0.5)
    right = torch.nn.Parameter(torch.zeros(rank))
    optimizer = torch.optim.Adam([left, right], lr=config.trainer.learning_rate)
    epochs = config.trainer.epochs
    for epoch in range(1, epochs + 1):
        if variants and epoch > 1:
            x, y = tensors(variants(epoch - 1))
        optimizer.zero_grad()
        prediction = x[:, -1] + ((x @ left.T) @ right) * scale
        loss = torch.nn.functional.mse_loss(prediction, y)
        loss.backward()
        optimizer.step()
        update_metrics(epoch, epochs, {"global_step": epoch, "epoch": epoch, "loss": float(loss.detach())})
    adapter = {**_identity(config), "left": left.detach().tolist(), "right": right.detach().tolist(), "scale": scale}
    validate_adapter(adapter)
    return adapter


def train_foley_svc(config, *, run_dir, log_event, update_metrics):
    manifest = _input(config.dataset.manifest_csv, "paired training CSV")
    with TemporaryDirectory(dir=run_dir) as scratch:
        pairs = list(_training_examples(config, manifest, scratch))
    adapter = fit_projection(config, pairs, update_metrics)
    path = run_dir / "final_adapter" / PRESET_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, adapter)
    log_event("info", "complete", "Saved waveform projection adapter.", {"path": str(path)})


def generate_foley_svc(config, *, run_dir, log_event, update_metrics):
    settings = config.audio_midi
    preset = None
    if config.eval.adapter_path:
        preset = read_preset(config.eval.adapter_path, backend=config.trainer.backend,
                             variant=config.trainer.model_variant)
        if preset["engine"] != settings.engine:
            raise ConfigError("The waveform adapter requires the same engine used during fitting.")
    source = settings.source_video if config.trainer.backend in VIDEO_INPUT else settings.source_audio
    with TemporaryDirectory(dir=run_dir) as scratch:
        audio, rate = _render(config, source, settings.prompt, scratch)
    if preset:
        left, right, scale = validate_adapter(preset)
        audio = audio + (_features(audio) @ (right @ left)).T * scale
    output = _output_path(config, run_dir, ".wav")
    sf.write(output, np.clip(audio, -1, 1), rate, subtype="PCM_16")
    update_metrics(1, 1, {"global_step": 1})
    log_event("info", "sample", "Rendered WAV.", {"path": str(output)})
