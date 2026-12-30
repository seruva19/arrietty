"""Local reference generation and fitting over frozen CPU or native renders."""
from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np
import soundfile as sf

from arrietty.config import ConfigError
from arrietty.training import encoder_cache, music_flow
from arrietty.training.audio_midi import PRESET_FILE, _input, _midi, _read_audio, read_preset
from arrietty.training.foley_svc import _features, fit_projection, native_preflight, validate_adapter
from arrietty.training.music_analysis import _output_path, _write_json


def _native_render(config, scratch, *, symbolic):
    from arrietty.training.native_runner import default_native_runner_path

    runner, checkpoint = native_preflight(config)
    settings = config.audio_midi
    with TemporaryDirectory(dir=scratch) as directory:
        output = Path(directory).resolve() / ("native.mid" if symbolic else "native.wav")
        command = [
            sys.executable, str(runner), "--backend", config.trainer.backend, "--variant",
            config.trainer.model_variant, "--checkpoint", str(checkpoint),
            "--prompt", settings.prompt, "--seed", str(config.eval.seed),
            "--device", str(config.trainer.device), "--output", str(output),
        ]
        if config.trainer.backend in {"jam_0_5", "open_qwen_music", "openbeats1", "groovamusic", "qwen3_tts", "voxcpm2"}:
            command.extend(["--lyrics", settings.lyrics])
        if settings.reference_audio is not None:
            command.extend(["--reference-audio", str(_input(settings.reference_audio, "reference audio").resolve())])
        source = settings.midi_path if symbolic else settings.source_audio
        if source is not None:
            command.extend(["--input", str(_input(source, "conditioning file").resolve())])
        if runner == default_native_runner_path():
            if settings.upstream_source is not None:
                command.extend(["--upstream-source", str(settings.upstream_source.resolve())])
            qmode = getattr(config.trainer, "quantization_mode", "none")
            if qmode and qmode != "none":
                command.extend(["--quantization-mode", str(qmode)])
            phase_offload = getattr(config.trainer, "phase_offload_mode", "none")
            if phase_offload and phase_offload != "none":
                command.extend(["--phase-offload-mode", str(phase_offload)])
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
            if config.trainer.backend == "groovamusic":
                precision = str(getattr(config.trainer, "precision", "") or "").strip().lower()
                if precision in {"fp32", "float32", "no"}:
                    command.extend(["--dtype", "fp32"])
                elif (
                    precision in {"bf16", "bfloat16", "fp16", "float16", "auto"}
                    and str(config.trainer.device).strip().lower() != "cpu"
                ):
                    command.extend(["--dtype", precision])
        try:
            subprocess.run(command, cwd=runner.parent, check=True, timeout=900, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            tail = f"\n{detail[-800:]}" if detail else ""
            raise ConfigError(f"{config.trainer.backend} native runner failed: {exc}{tail}") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise ConfigError(f"{config.trainer.backend} native runner failed: {exc}") from exc
        _input(output, "native runner output")
        return _midi(output) if symbolic else _read_audio(output)


def _cpu_audio(settings, identity):
    source = settings.source_audio
    if source is None:
        rate = 16000
        audio = np.zeros((rate, 1), dtype=np.float32)
    else:
        audio, rate = _read_audio(_input(source, "source WAV"))
    ticks = np.arange(len(audio)) / rate
    frequency = 110 + identity[0]
    carrier = np.sin(2 * np.pi * frequency * ticks)
    overtone = np.sin(2 * np.pi * (1.5 + identity[1] / 255) * frequency * ticks)
    envelope = np.minimum(1, np.minimum(ticks, ticks[-1] - ticks) * 50)
    return (0.75 * audio + (envelope * (0.2 * carrier + 0.06 * overtone))[:, None]).astype(np.float32), rate


def _note_groups(midi):
    for track in midi.tracks:
        notes = [msg for msg in track if msg.type == "note_on" and msg.velocity]
        if notes:
            yield notes


def _cpu_midi(settings, identity):
    seed_pitches = []
    if settings.midi_path is not None:
        seed = _midi(_input(settings.midi_path, "seed MIDI"))
        seed_pitches = [notes[-1].note for notes in _note_groups(seed)]
    midi = mido.MidiFile()
    for channel, (program, default_root) in enumerate(((0, 60), (48, 48), (32, 36))):
        track = midi.add_track()
        track.append(mido.Message("program_change", channel=channel, program=program))
        root = seed_pitches[channel % len(seed_pitches)] if seed_pitches else default_root
        for index in range(8):
            pitch = min(127, root + identity[index + channel * 8] % 7)
            track.append(mido.Message("note_on", channel=channel, note=pitch, velocity=82, time=30 if index else 0))
            track.append(mido.Message("note_off", channel=channel, note=pitch, time=210))
    return midi


def _render(config, scratch):
    settings = config.audio_midi
    backend = config.trainer.backend
    if not settings.prompt.strip() and not (backend == "mmt" and settings.midi_path):
        raise ConfigError(f"Provide a prompt for {backend}.")
    if backend == "jam_0_5" and not settings.lyrics.strip():
        raise ConfigError("Provide lyrics for JAM-0.5.")
    if settings.engine == "native":
        return _native_render(config, scratch, symbolic=backend == "mmt")
    from arrietty.training.audio_midi import require_synthetic_cpu_engine_allowed

    require_synthetic_cpu_engine_allowed(backend)
    identity = hashlib.sha256(
        f"{backend}\0{config.eval.seed}\0{settings.prompt}\0{settings.lyrics}".encode()
    ).digest()
    return _cpu_midi(settings, identity) if backend == "mmt" else _cpu_audio(settings, identity)


def _pitch_features(notes):
    pitches = np.asarray([msg.note / 127 for msg in notes], dtype=np.float32)
    return _features(pitches[:, None])[0]


def _pitch_pairs(base, target):
    target_tracks = list(_note_groups(target))
    for index, notes in enumerate(_note_groups(base)):
        features = _pitch_features(notes)
        pitches = [msg.note / 127 for msg in target_tracks[index % len(target_tracks)]]
        yield features, np.interp(np.linspace(0, len(pitches) - 1, len(notes)), np.arange(len(pitches)), pitches)


def _audio_pair(base, target):
    audio, rate = base
    expected, target_rate = target
    count = min(len(audio), (len(expected) * rate + target_rate - 1) // target_rate)
    indices = np.linspace(0, count - 1, min(count, 32768), dtype=np.int64)
    samples = np.interp(indices * target_rate / rate, np.arange(len(expected)), expected.mean(axis=1))
    features = _features(audio)
    return features[:, indices].reshape(-1, features.shape[-1]), np.tile(samples, audio.shape[1])


def _training_pairs(config, manifest, scratch):
    symbolic = config.trainer.backend == "mmt"
    target_column = "midi_path" if symbolic else "audio_path"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            settings = replace(
                config.audio_midi,
                prompt=(row.get("caption") or "").strip() or config.audio_midi.prompt,
                lyrics=(row.get("lyrics") or "").strip() or config.audio_midi.lyrics,
            )
            if symbolic and (seed := (row.get("seed_midi_path") or "").strip()):
                settings.midi_path = manifest.parent / seed
            if config.trainer.backend in {"melodyflow", "audio_omni", "open_qwen_music", "musicgen_stem", "stage"} and (source := (row.get("source_audio_path") or "").strip()):
                settings.source_audio = manifest.parent / source
            target = _input(manifest.parent / (row.get(target_column) or "").strip(), target_column)
            base = _render(replace(config, audio_midi=settings), scratch)
            if symbolic:
                yield from _pitch_pairs(base, _midi(target))
            else:
                yield _audio_pair(base, _read_audio(target))


def _checkpoint_identity(checkpoint):
    if not checkpoint.is_dir():
        return checkpoint
    files = []
    for path in checkpoint.rglob("*"):
        relative = path.relative_to(checkpoint)
        if "__pycache__" in relative.parts or ".part." in relative.as_posix() or not path.is_file():
            continue
        stat = path.stat()
        files.append((relative.as_posix(), stat.st_size, stat.st_mtime_ns))
    return str(checkpoint), tuple(sorted(files))


def _render_cache(config, manifest, scratch, log_event, pairs=None):
    """Renderers exit synchronously. Release their scratch area before fitting."""
    import torch

    settings = config.audio_midi
    if settings.engine != "native":
        from arrietty.training.audio_midi import require_synthetic_cpu_engine_allowed
        require_synthetic_cpu_engine_allowed(config.trainer.backend)
    if pairs:
        rows = [(replace(settings, prompt=p.prompt), (p.chosen_audio, p.rejected_audio)) for p in pairs]
    else:
        rows = []
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                source = settings.source_audio
                if config.trainer.backend in {"melodyflow", "audio_omni", "open_qwen_music", "musicgen_stem", "stage"} and (name := (row.get("source_audio_path") or "").strip()):
                    source = manifest.parent / name
                current = replace(settings, source_audio=source,
                                  prompt=(row.get("caption") or "").strip() or settings.prompt,
                                  lyrics=(row.get("lyrics") or "").strip() or settings.lyrics)
                rows.append((current, (_input(manifest.parent / row["audio_path"].strip(), "audio_path"),)))

    def key(row):
        current, paths = row
        return encoder_cache.identity((current.prompt, current.lyrics, current.source_audio,
                                       current.reference_audio, paths))

    def encode(row, *, crop_index, seed):
        current, paths = row
        render = replace(config, audio_midi=current)
        if crop_index:
            render = replace(render, eval=replace(config.eval, seed=seed % (2**31)))
        base = _render(render, Path(work.name))
        features = [tuple(torch.as_tensor(x) for x in _audio_pair(base, _read_audio(path))) for path in paths]
        return torch.as_tensor(base[0]), base[1], features

    revision = [settings]
    if settings.engine == "native":
        runner, checkpoint = native_preflight(config)
        revision.append(encoder_cache.identity((runner, _checkpoint_identity(checkpoint))))
    work = TemporaryDirectory(dir=scratch)
    return encoder_cache.EncoderCache(config, rows, encode, work.cleanup, log_event,
                                      device="cpu", section=revision, key=key)


def train_open_generation(config, *, run_dir, log_event, update_metrics):
    if config.trainer.backend == "auffusion" and (
        music_flow.pairs_for(config) or music_flow.native_requested(config) or config.trainer.optimizer_type != "adamw"
        or config.audio_diffusion.timestep_metrics or config.audio_diffusion.timestep_sampling != "uniform"
        or config.audio_diffusion.flow_shift != 1 or config.audio_diffusion.dispersive_weight
        or config.audio_diffusion.contrastive_fm_weight or config.audio_diffusion.repa_weight
        or config.audio_diffusion.timestep_mode != "continuous" or config.audio_diffusion.num_timestep_buckets > 0
        or config.audio_diffusion.min_snr_gamma
        or config.audio_diffusion.midi_repa_weight or config.audio_diffusion.self_flow_weight
    ):
        from arrietty.training.auffusion_flow import train

        return train(config, run_dir, log_event, update_metrics)
    manifest = _input(config.dataset.manifest_csv, "training CSV")
    if config.trainer.backend in {
        "auffusion", "stable_audio_open_small", "melodyflow",
        "open_qwen_music", "openbeats1", "groovamusic", "musicgen_stem", "stage",
    } and encoder_cache.enabled(config):
        cache = _render_cache(config, manifest, run_dir, log_event)

        def variants(epoch):
            return [cache.get(i, epoch)[2][0] for i in range(len(cache.items))]

        adapter = fit_projection(config, variants(0), update_metrics,
                                 variants=variants if cache.spec.multi_crop_k > 1 else None)
        cache.finish()
    else:
        adapter = fit_projection(config, list(_training_pairs(config, manifest, run_dir)), update_metrics)
    path = run_dir / "final_adapter" / PRESET_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, adapter)
    log_event("info", "complete", "Saved generation projection adapter.", {"path": str(path)})


def _project_midi(midi, weights):
    for track in midi.tracks:
        notes = [msg for msg in track if msg.type == "note_on" and msg.velocity]
        if not notes:
            continue
        projected = np.clip(np.rint([msg.note for msg in notes] + 127 * (_pitch_features(notes) @ weights)), 0, 127)
        pitches = iter(projected.astype(int).tolist())
        active = {}
        for msg in track:
            if msg.type == "note_on" and msg.velocity:
                active.setdefault((msg.channel, msg.note), []).append(pitch := next(pitches))
                msg.note = pitch
            elif msg.type in {"note_off", "note_on"} and (queue := active.get((msg.channel, msg.note))):
                msg.note = queue.pop(0)


def generate_open_generation(config, *, run_dir, log_event, update_metrics):
    weights = None
    flow = config.trainer.backend == "auffusion" and (
        music_flow.has_stack(config) or
        (config.eval.adapter_path and (config.eval.adapter_path / "lora.pt").is_file()))
    if config.eval.adapter_path and not flow:
        adapter = read_preset(config.eval.adapter_path, backend=config.trainer.backend,
                              variant=config.trainer.model_variant)
        if adapter["engine"] != config.audio_midi.engine:
            raise ConfigError("The projection adapter requires the same engine used during fitting.")
        left, right, scale = validate_adapter(adapter)
        weights = (right @ left) * scale
    rendered = _render(config, run_dir)
    if config.trainer.backend == "mmt":
        output = _output_path(config, run_dir, ".mid")
        if weights is not None:
            _project_midi(rendered, weights)
        rendered.save(output)
    else:
        output = _output_path(config, run_dir, ".wav")
        audio, rate = rendered
        if flow:
            from arrietty.training.auffusion_flow import project

            audio = project(config, audio)
        if weights is not None:
            audio = audio + (_features(audio) @ weights).T
        sf.write(output, np.clip(audio, -1, 1), rate, subtype="PCM_16")
    update_metrics(1, 1, {"global_step": 1})
    log_event("info", "sample", "Generated artifact.", {"path": str(output)})
