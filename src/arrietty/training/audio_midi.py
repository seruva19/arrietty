"""Deterministic local audio and MIDI processing and fitted output adapters."""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from arrietty.config import ConfigError
from arrietty.configs.audio_midi import MIDI_OUTPUT, STEMS


def _extract_audio_features(feature_extractor, mono, target_sr: int):
    try:
        return feature_extractor(audio=mono, sampling_rate=target_sr, return_tensors="pt")
    except TypeError:
        return feature_extractor(mono, sampling_rate=target_sr, return_tensors="pt")


def _mido():
    import mido

    return mido

PRESET_FILE = "audio-midi-preset.json"
SYNTHETIC_CPU_ENGINE_ENV = "ARRIETTY_ALLOW_SYNTHETIC_CPU_ENGINE"
SAM_REPOS = {"sam_audio_base": "facebook/sam-audio-base", "sam_audio_large": "facebook/sam-audio-large"}
DEFORMER_REPO = "facebook/DeFormer"
DEFORMER_WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".ckpt")
DEFORMER_KNOWN_VARIANTS = frozenset({"deformer_s", "deformer_m", "deformer_paper", "deformer_paper_adv"})


def require_synthetic_cpu_engine_allowed(backend: str) -> None:
    """Gate legacy synthetic CPU stand-in engines behind an explicit test-only env flag."""
    if os.environ.get(SYNTHETIC_CPU_ENGINE_ENV) == "1":
        return
    raise ConfigError(
        f"{backend}: synthetic CPU fallback engine ('cpu') is disabled. "
        f"Select engine='native' and install the native {backend} environment "
        f"(Studio -> Environments & Assets or docs/backends/{backend}/README.md). "
        f"For automated tests only, set {SYNTHETIC_CPU_ENGINE_ENV}=1."
    )


def _resolve_separator_module(separator):
    """Unwrap audio-separator's inner PyTorch nn.Module when available."""
    import torch

    candidates = [
        getattr(separator, "model_instance", None),
        getattr(separator, "arch_specific_model", None),
    ]
    for obj in list(candidates):
        if obj is None:
            continue
        if isinstance(obj, torch.nn.Module):
            return obj
        for attr in ("model", "net", "module", "separator", "demucs_model"):
            inner = getattr(obj, attr, None)
            if isinstance(inner, torch.nn.Module):
                return inner
    return None


def _requested_quantization_mode(config) -> str:
    return str(getattr(config.trainer, "quantization_mode", "none") or "none")


def _reject_unapplied_audio_midi_optimization(config, backend_name: str, *, reason: str) -> None:
    from arrietty.block_swap_config import block_swap_requested

    qmode = _requested_quantization_mode(config)
    if qmode != "none" and bool(getattr(config.trainer, "quantization_fail_if_unsupported", True)):
        raise ConfigError(
            f"{backend_name}: quantization_mode={qmode!r} is unsupported because {reason}."
        )
    if block_swap_requested(config) and bool(getattr(config.trainer, "block_swap_fail_if_unsupported", True)):
        raise ConfigError(
            f"{backend_name}: transformer block swap is unsupported because {reason}."
        )


def _separator_opt_context(separator, config, backend_name: str):
    import torch
    from arrietty.block_swap_config import block_swap_requested
    from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

    qmode = _requested_quantization_mode(config)
    swap = block_swap_requested(config)
    if qmode == "none" and not swap:
        return nullcontext()
    arch = _resolve_separator_module(separator)
    if arch is not None:
        return optimize_loaded_model(
            freeze_loaded_model(arch), config, device=torch.device(config.trainer.device), mode="infer",
        )
    _reject_unapplied_audio_midi_optimization(
        config, backend_name, reason="audio-separator did not expose an nn.Module",
    )
    return nullcontext()


def _input(path, label):
    if path is None or not path.is_file():
        raise ConfigError(f"Provide an existing {label} file.")
    return path


def sam_preflight(config):
    repo = SAM_REPOS[config.trainer.model_variant]
    local = config.trainer.checkpoints_dir
    native_ckpt = getattr(getattr(config, "audio_midi", None), "native_checkpoint", None)

    def complete(path):
        return (path / "config.json").is_file() and (path / "checkpoint.pt").is_file()

    for candidate in (
        native_ckpt,
        local,
        (local / config.trainer.model_variant) if local else None,
    ):
        if candidate and complete(Path(candidate)):
            return str(candidate)
    from huggingface_hub import get_token, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(repo, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and complete(cached):
        return str(cached)
    if not (os.environ.get("HF_TOKEN") or get_token()):
        raise ConfigError("SAM Audio is gated. Accept the SAM License and provide an approved HF token or complete local cache.")
    raise ConfigError(f"Provision the approved {repo} snapshot locally before running SAM Audio.")


def _resolve_deformer_checkpoint(path: Path, variant: str) -> Path | None:
    variant_norm = variant.strip().lower()
    if path.is_file():
        if path.suffix.lower() not in DEFORMER_WEIGHT_SUFFIXES:
            return None
        stem = path.stem.lower()
        if stem in DEFORMER_KNOWN_VARIANTS and variant_norm and stem != variant_norm:
            return None
        return path
    if path.is_dir():
        for suffix in DEFORMER_WEIGHT_SUFFIXES:
            candidate = path / f"{variant}{suffix}"
            if candidate.is_file():
                return candidate
        if variant_norm != variant:
            for suffix in DEFORMER_WEIGHT_SUFFIXES:
                candidate = path / f"{variant_norm}{suffix}"
                if candidate.is_file():
                    return candidate
    return None


def deformer_preflight(config):
    local = config.trainer.checkpoints_dir
    native_ckpt = getattr(getattr(config, "audio_midi", None), "native_checkpoint", None)
    variant = str(getattr(config.trainer, "model_variant", None) or "deformer_m")

    for candidate in (
        native_ckpt,
        local,
        (local / variant) if local else None,
    ):
        if candidate:
            resolved = _resolve_deformer_checkpoint(Path(candidate), variant)
            if resolved is not None:
                return str(resolved)
    from huggingface_hub import get_token, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(DEFORMER_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None:
        resolved = _resolve_deformer_checkpoint(cached, variant)
        if resolved is not None:
            return str(resolved)
    if not (os.environ.get("HF_TOKEN") or get_token()):
        raise ConfigError(
            "DeFormer is gated (facebook/DeFormer, CC-BY-NC-4.0). Request access on Hugging Face "
            f"and provide an approved HF token or local {variant}.pt checkpoint."
        )
    raise ConfigError(
        f"Provision the approved {DEFORMER_REPO} checkpoint ({variant}.pt) locally before running DeFormer."
    )


def _read_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ConfigError("Input audio must have finite samples.")
    return audio, rate


def _midi(path):
    midi = _mido().MidiFile(path)
    if midi.type == 2 or not any(msg.type == "note_on" and msg.velocity for track in midi.tracks for msg in track):
        raise ConfigError("MIDI must contain playable notes on a synchronous timeline.")
    return midi


def _notes(path, notes, *, velocity=85):
    mido = _mido()
    midi = mido.MidiFile()
    track = midi.add_track()
    events = []
    for pitch, start, end in notes:
        events.extend([(start, True, pitch), (end, False, pitch)])
    previous = 0
    for tick, on, pitch in sorted(events):
        track.append(mido.Message("note_on" if on else "note_off", note=pitch,
                                  velocity=velocity if on else 0, time=tick - previous))
        previous = tick
    midi.save(path)


def _synth(path):
    rate = 22050
    midi = _midi(path)
    if midi.length > 300:
        raise ConfigError("The CPU synthesizer supports up to 300 seconds.")
    audio = np.zeros((max(1, round(midi.length * rate)), 2), dtype=np.float32)
    active = {}
    seconds = 0.0

    def render(note, start, velocity, stop):
        if stop <= start:
            return
        t = np.arange(stop - start) / rate
        hz = 440 * 2 ** ((note - 69) / 12)
        signal = (np.sin(2 * np.pi * hz * t) + 0.18 * np.sin(4 * np.pi * hz * t))
        envelope = np.minimum(1, np.minimum(t, t[-1] - t) * 180)
        audio[start:stop] += (signal * envelope * velocity / 127 * 0.18)[:, None]

    for msg in midi:
        seconds += msg.time
        stop = min(len(audio), round(seconds * rate))
        if msg.type in {"note_on", "note_off"}:
            key = (msg.channel, msg.note)
            if key in active:
                render(msg.note, *active.pop(key), stop)
            if msg.type == "note_on" and msg.velocity:
                active[key] = (stop, msg.velocity)
    for (_, note), onset in active.items():
        render(note, *onset, len(audio))
    return audio, rate


def _transcribe(audio, rate, threshold):
    size = max(128, round(rate * 0.09))
    notes = []
    for start in range(0, len(audio), size):
        frame = np.pad(audio[start:start + size].mean(axis=1), (0, max(0, start + size - len(audio))))
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(size)))
        frequencies = np.fft.rfftfreq(size, 1 / rate)
        peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] > spectrum[2:])) + 1
        peaks = peaks[(frequencies[peaks] >= 55) & (frequencies[peaks] <= 4000)]
        peaks = sorted(peaks, key=lambda index: -spectrum[index])[:4]
        picks = {round(69 + 12 * np.log2(frequencies[index] / 440)) for index in peaks
                 if spectrum[index] >= max(0.01, threshold * spectrum.max())}
        a, b = round(start * 960 / rate), round(min(start + size, len(audio)) * 960 / rate)
        if b > a:
            notes.extend((note, a, b) for note in sorted(picks))
    if not notes:
        raise ConfigError("No pitched notes were detected.")
    return notes


def _bands(audio, rate, names):
    bins = np.fft.rfftfreq(len(audio), 1 / rate)
    spectrum = np.fft.rfft(audio, axis=0)
    # Disjoint bands preserve mixture additivity in the CPU fallback.
    if "ac_guitar" in names or len(names) == 12:
        cuts = {
            "bass": (0, 140),
            "drums": (140, 260),
            "piano": (260, 440),
            "keys": (440, 680),
            "ac_guitar": (680, 1000),
            "e_guitar": (1000, 1450),
            "vocals": (1450, 2400),
            "strings": (2400, 3300),
            "wind": (3300, 4400),
            "sitar": (4400, 5800),
            "pitched_perc": (5800, 8000),
            "sfx": (8000, 1e9),
        }
    else:
        cuts = {"bass": (0, 180), "piano": (180, 300), "vocals": (300, 2400),
                "guitar": (2400, 3500), "drums": (3500, 1e9)}
    residual = spectrum.copy()
    stems = {}
    for stem in names:
        if stem == "other":
            continue
        low, high = cuts[stem]
        mask = (bins >= low) & (bins < high)
        stems[stem] = np.fft.irfft(spectrum * mask[:, None], n=len(audio), axis=0)
        residual[mask] = 0
    if "other" in names:
        stems["other"] = np.fft.irfft(residual, n=len(audio), axis=0)
    return stems


def _manifest_path(manifest, value):
    return manifest.parent / value


def train_audio_midi(config, *, run_dir, log_event, update_metrics):
    backend = config.trainer.backend
    manifest = _input(config.dataset.manifest_csv, "training CSV")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ConfigError("The fitting manifest has no rows.")
    preset = {"backend": backend, "variant": config.trainer.model_variant, "version": 1}
    target = run_dir / "final_adapter" / PRESET_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    if backend == "text2midi" and config.audio_midi.engine == "native":
        from arrietty.training.text2midi_native import fit

        fit(config, rows, manifest, target.parent, update_metrics)
        preset["projection_lora"] = True
    elif config.audio_midi.engine == "native" and backend != "basic_pitch":
        levels = []
        with tempfile.TemporaryDirectory(dir=run_dir) as scratch:
            for index, row in enumerate(rows):
                settings = replace(config.audio_midi, prompt=row.get("caption") or config.audio_midi.prompt)
                key = "midi_path" if backend == "fluidsynth" else "audio_path"
                source = _input(_manifest_path(manifest, row.get(key) or ""), key)
                setattr(settings, "midi_path" if backend == "fluidsynth" else "source_audio", source)
                output = Path(scratch) / f"calibration-{index}.wav"
                _native(replace(config, audio_midi=settings), output, {})
                audio, _ = _read_audio(output)
                levels.append(float(np.sqrt(np.mean(audio**2))))
        preset["gain"] = float(np.clip(0.20 / max(float(np.mean(levels)), 0.001), 0.2, 3.0))
    elif backend == "text2midi":
        require_synthetic_cpu_engine_allowed(backend)
        pitches = Counter()
        for row in rows:
            midi = _midi(_input(_manifest_path(manifest, row.get("midi_path") or ""), "training MIDI"))
            pitches.update(msg.note for track in midi.tracks for msg in track if msg.type == "note_on" and msg.velocity)
        preset["pitch"] = min(pitches, key=lambda note: (-pitches[note], note))
    elif backend == "fluidsynth":
        require_synthetic_cpu_engine_allowed(backend)
        peak = max(float(np.max(np.abs(_synth(_input(
            _manifest_path(manifest, row.get("midi_path") or ""), "training MIDI"
        ))[0]))) for row in rows)
        preset["gain"] = min(3.0, 0.65 / max(peak, 0.001))
    else:
        if config.audio_midi.engine != "native":
            require_synthetic_cpu_engine_allowed(backend)
        energy = []
        for row in rows:
            audio, _ = _read_audio(_input(_manifest_path(manifest, row.get("audio_path") or ""), "training WAV"))
            energy.append(float(np.sqrt(np.mean(audio**2))))
        rms = float(np.mean(energy))
        if backend == "basic_pitch":
            preset["threshold"] = float(np.clip(rms, 0.08, 0.45))
        else:
            preset["gain"] = float(np.clip(0.20 / max(rms, 0.001), 0.2, 3.0))
    target.write_text(json.dumps(preset, sort_keys=True) + "\n", encoding="utf-8")
    if not preset.get("projection_lora"):
        update_metrics(1, 1, {"global_step": 1, "epoch": 1})
    log_event("info", "Saved audio/MIDI adapter.", {"path": str(target)})


def read_preset(path, *, backend=None, variant=None):
    if path.is_dir():
        path = path / PRESET_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        from arrietty.configs.audio_midi import FOLEY_SVC_VARIANTS, MUSIC_VARIANTS, OPEN_GENERATION_VARIANTS, VARIANTS, VOCAL_VARIANTS

        name = data["backend"]
        if name in FOLEY_SVC_VARIANTS.keys() | OPEN_GENERATION_VARIANTS.keys() | VOCAL_VARIANTS.keys() | {'yingmusic_singer'}:
            if data.get('kind') == 'native_vocal_checkpoint' and name in VOCAL_VARIANTS:
                from arrietty.training.vocal_training import load_export

                load_export(path, data)
            else:
                from arrietty.training.foley_svc import validate_adapter

                validate_adapter(data)
            if backend is not None and (backend != name or variant != data["variant"]):
                raise ValueError("adapter identity")
            return data
        if name in MUSIC_VARIANTS:
            from arrietty.training.music_analysis import validate_music_preset

            validate_music_preset(data)
            if backend is not None and (backend != name or variant != data["variant"]):
                raise ValueError("preset identity")
            return data
        value = data.get("pitch") if name == "text2midi" else data.get("threshold" if name == "basic_pitch" else "gain")
        valid_value = (type(value) is int and 0 <= value <= 127) if name == "text2midi" else (
            type(value) in {int, float} and 0 < value <= (1 if name == "basic_pitch" else 3)
        )
        if name == "text2midi" and data.get("projection_lora") is True:
            from arrietty.training.text2midi_native import ADAPTER_FILE

            valid_value = (path.parent / ADAPTER_FILE).is_file()
        if (data["version"] != 1 or data["variant"] not in VARIANTS[name] or not valid_value
                or (backend is not None and (name != backend or data["variant"] != variant))):
            raise ValueError("preset identity or parameters")
        return data
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ConfigError(f"Incompatible audio/MIDI preset: {path.name}") from exc


def _native(config, output, preset):
    settings = config.audio_midi
    backend = config.trainer.backend
    if backend == "fluidsynth":
        program = shutil.which("fluidsynth")
        font = _input(settings.soundfont, "SoundFont (.sf2)")
        if font.suffix.lower() != ".sf2":
            raise ConfigError("Native synthesis requires a caller-provided .sf2 SoundFont.")
        midi = _input(settings.midi_path, "source MIDI")
        _midi(midi)
        gain = 0.2 * preset.get("gain", 1.0)
        if program:
            subprocess.run([program, "-ni", "-F", str(output), "-r", "44100", "-g",
                            str(gain), str(font), str(midi)], check=True)
        else:
            import fluidsynth

            synth = fluidsynth.Synth(gain=gain, samplerate=44100)
            try:
                if synth.sfload(str(font), update_midi_preset=1) < 0:
                    raise ConfigError("FluidSynth failed to load the SoundFont.")
                synth.midi2audio(str(midi), str(output))
            finally:
                synth.delete()
        _read_audio(output)
    elif backend == "basic_pitch":
        from basic_pitch.inference import predict

        kwargs = {"onset_threshold": preset.get("threshold", 0.5)}
        if settings.native_checkpoint is not None:
            kwargs["model_or_model_path"] = settings.native_checkpoint
        _, midi, _ = predict(str(_input(settings.source_audio, "source WAV")), **kwargs)
        midi.write(str(output))
        _midi(output)
    elif backend == "demucs":
        source = _input(settings.source_audio, "source WAV")
        root = config.trainer.checkpoints_dir
        if not root or not root.is_dir():
            raise ConfigError("Provision a local Demucs model repository first.")
        variant = config.trainer.model_variant
        qmode = _requested_quantization_mode(config)
        from arrietty.block_swap_config import block_swap_requested

        if qmode != "none" or block_swap_requested(config):
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
            from arrietty.training.model_optimization import (
                freeze_loaded_model,
                move_unswapped_to_device,
                optimize_loaded_model,
            )

            device = torch.device(config.trainer.device)
            model = get_model(variant, repo=Path(root)).eval()
            audio, rate = _read_audio(source)
            wav_tensor = torch.from_numpy(audio.T.copy()).float()
            target_sr = int(getattr(model, "samplerate", rate))
            if rate != target_sr:
                import torchaudio.functional as TAF

                wav_tensor = TAF.resample(wav_tensor, rate, target_sr)
                rate = target_sr
            target_ch = int(getattr(model, "audio_channels", 2))
            if wav_tensor.shape[0] == 1 and target_ch > 1:
                wav_tensor = wav_tensor.repeat(target_ch, 1)
            elif wav_tensor.shape[0] > target_ch:
                if target_ch == 1:
                    wav_tensor = wav_tensor.mean(dim=0, keepdim=True)
                else:
                    wav_tensor = wav_tensor[:target_ch]
            ref = wav_tensor.mean(0)
            ref_mean = float(ref.mean())
            ref_std = float(ref.std()) if ref.numel() > 1 else 0.0
            if ref_std > 1e-8:
                wav_norm = (wav_tensor - ref_mean) / ref_std
            else:
                wav_norm = wav_tensor - ref_mean
            freeze_loaded_model(model)
            with optimize_loaded_model(model, config, device=device, mode="infer") as opt_session, torch.inference_mode():
                move_unswapped_to_device(model, device, opt_session)
                separated = apply_model(
                    model, wav_norm.unsqueeze(0).to(device), shifts=0, split=True, device=device,
                )[0].detach().float().cpu().numpy()
            if ref_std > 1e-8:
                separated = separated * ref_std + ref_mean
            else:
                separated = separated + ref_mean
            sources = list(getattr(model, "sources", ("drums", "bass", "other", "vocals")))
            if "vocals" not in sources:
                raise ConfigError("Demucs model did not expose a vocals stem.")
            gain = preset.get("gain", 1.0)
            stem_filenames = {f"{stem_name.lower()}.wav" for stem_name in sources}
            for idx, stem_name in enumerate(sources):
                sf.write(output.with_name(f"{stem_name}.wav"), separated[idx].T * gain, rate)
            if output.name.lower() not in stem_filenames:
                shutil.copyfile(output.with_name("vocals.wav"), output)
        else:
            from demucs.separate import main

            with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
                main(["--repo", str(root), "-n", variant, "-o", scratch, "--device",
                      config.trainer.device, "--shifts", "0", str(source)])
                directory = Path(scratch) / variant / source.stem
                _input(directory / "vocals.wav", "Demucs vocal output")
                stems_written = list(directory.glob("*.wav"))
                for stem in stems_written:
                    audio, rate = _read_audio(stem)
                    sf.write(output.with_name(stem.name), audio * preset.get("gain", 1.0), rate)
                if output.name.lower() not in {stem.name.lower() for stem in stems_written}:
                    shutil.copyfile(output.with_name("vocals.wav"), output)
    elif backend == "bs_roformer":
        import torch
        from audio_separator.separator import Separator
        from arrietty.configs.audio_midi import expected_stems_for_variant

        source = _input(settings.source_audio, "source WAV")
        checkpoint = _input(settings.native_checkpoint, "local audio-separator model")
        expected_stems = expected_stems_for_variant(backend, config.trainer.model_variant)
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            separator = Separator(model_file_dir=str(checkpoint.parent), output_dir=scratch, output_format="WAV")
            separator.torch_device = torch.device(config.trainer.device)
            separator.load_model(checkpoint.name)
            with _separator_opt_context(separator, config, "bs_roformer"):
                files = separator.separate(str(source), custom_output_names={
                    "Vocals": "vocals",
                    "Instrumental": "other",
                    "Other": "other",
                    "Drums": "drums",
                    "Bass": "bass",
                    "Guitar": "guitar",
                    "Piano": "piano",
                })
            stems = {Path(file).stem.lower(): Path(scratch) / file for file in files}
            if not set(expected_stems).issubset(stems):
                missing = sorted(set(expected_stems) - set(stems))
                raise ConfigError(
                    f"The selected RoFormer checkpoint ({config.trainer.model_variant}) is missing expected stems: {missing}"
                )
            for name in expected_stems:
                audio, rate = _read_audio(stems[name])
                sf.write(output.with_name(f"{name}.wav"), audio * preset.get("gain", 1.0), rate)
            if output.name.lower() not in {f"{name.lower()}.wav" for name in expected_stems}:
                shutil.copyfile(output.with_name("vocals.wav"), output)
    elif backend == "text2midi":
        from arrietty.training.text2midi_native import generate

        generate(config, output, preset)
        _midi(output)
    elif backend == "apollo":
        _reject_unapplied_audio_midi_optimization(
            config, "apollo", reason="upstream Apollo runs in a separate subprocess",
        )
        if settings.upstream_source is None:
            raise ConfigError("Provide the upstream Apollo source directory.")
        script = _input(settings.upstream_source / "inference.py", "Apollo inference.py")
        checkpoint = _input(settings.native_checkpoint, "local Apollo checkpoint")
        source = _input(settings.source_audio, "source WAV")
        subprocess.run(
            [sys.executable, str(script), "--in_wav", str(source), "--out_wav", str(output),
             "--checkpoint", str(checkpoint), "--device", config.trainer.device],
            cwd=script.parent, check=True,
        )
        audio, rate = _read_audio(output)
        sf.write(output, audio * preset.get("gain", 1.0), rate)
    elif backend == "sam_audio":
        location = sam_preflight(config)
        import importlib.machinery as _ilm
        import importlib.util as _ilu
        import types as _types

        if _ilu.find_spec("xformers") is None and "xformers" not in sys.modules:
            import torch
            import torch.nn.functional as _F

            def _memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None, **_kw):
                q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                bias = attn_bias
                is_causal = False
                if bias is not None and not isinstance(bias, torch.Tensor):
                    bname = type(bias).__name__
                    if isinstance(bias, _LowerTriangularFromBottomRightMask) or bname == "LowerTriangularFromBottomRightMask":
                        if q.shape[1] == k.shape[1]:
                            bias, is_causal = None, True
                        else:
                            bias = bias.materialize(
                                (q.shape[0], 1, q.shape[1], k.shape[1]),
                                dtype=q.dtype, device=q.device,
                            )
                    elif isinstance(bias, _LowerTriangularMask) or bname in {"LowerTriangularMask", "_LowerTriangularMask"}:
                        bias, is_causal = None, True
                    elif hasattr(bias, "materialize"):
                        bias = bias.materialize(
                            (q.shape[0], q.shape[2], q.shape[1], k.shape[1]),
                            dtype=q.dtype, device=q.device,
                        )
                    else:
                        raise NotImplementedError(f"Unsupported xFormers attn_bias fallback: {bname}")
                out = _F.scaled_dot_product_attention(
                    q_t, k_t, v_t, attn_mask=bias, dropout_p=p, is_causal=is_causal, scale=scale,
                )
                return out.transpose(1, 2).contiguous()

            _xf = _types.ModuleType("xformers")
            _xf.__spec__ = _ilm.ModuleSpec("xformers", None, is_package=True)
            _xf.__path__ = []
            _xf_ops = _types.ModuleType("xformers.ops")
            _xf_ops.__spec__ = _ilm.ModuleSpec("xformers.ops", None, is_package=True)
            _xf_ops.__path__ = []
            _xf_fmha = _types.ModuleType("xformers.ops.fmha")
            _xf_fmha.__spec__ = _ilm.ModuleSpec("xformers.ops.fmha", None, is_package=True)
            _xf_fmha.__path__ = []
            _xf_ab = _types.ModuleType("xformers.ops.fmha.attn_bias")
            _xf_ab.__spec__ = _ilm.ModuleSpec("xformers.ops.fmha.attn_bias", None)

            class _AttentionBias:
                def __init__(self, *a, **kw):
                    pass

                def materialize(self, shape, dtype=torch.float32, device="cpu"):
                    return torch.zeros(shape, dtype=dtype, device=device)

            class _LowerTriangularMask(_AttentionBias):
                def materialize(self, shape, dtype=torch.float32, device="cpu"):
                    bsz, nh, q_len, k_len = shape
                    tril = torch.tril(torch.ones((q_len, k_len), dtype=torch.bool, device=device))
                    base = torch.where(tril, 0.0, float("-inf")).to(dtype)
                    return base.view(1, 1, q_len, k_len).expand(bsz, nh, q_len, k_len)

            class _LowerTriangularFromBottomRightMask(_LowerTriangularMask):
                def materialize(self, shape, dtype=torch.float32, device="cpu"):
                    bsz, nh, q_len, k_len = shape
                    tril = torch.tril(
                        torch.ones((q_len, k_len), dtype=torch.bool, device=device),
                        diagonal=k_len - q_len,
                    )
                    base = torch.where(tril, 0.0, float("-inf")).to(dtype)
                    return base.view(1, 1, q_len, k_len).expand(bsz, nh, q_len, k_len)

            class _BlockDiagonalMask(_AttentionBias):
                @classmethod
                def from_seqlens(cls, q_seqlen, kv_seqlen=None, device=None):
                    inst = cls()
                    inst.q_seqlen = list(q_seqlen)
                    inst.kv_seqlen = list(kv_seqlen) if kv_seqlen is not None else list(q_seqlen)
                    return inst

                def make_causal(self):
                    return _BlockDiagonalCausalMask.from_seqlens(self.q_seqlen, self.kv_seqlen)

                def materialize(self, shape, dtype=torch.float32, device="cpu"):
                    bsz, _nh, q_len, k_len = shape
                    mask = torch.full((bsz, 1, q_len, k_len), float("-inf"), dtype=dtype, device=device)
                    q0 = k0 = 0
                    for ql, kl in zip(self.q_seqlen, self.kv_seqlen):
                        mask[:, :, q0:q0 + ql, k0:k0 + kl] = 0.0
                        q0 += ql
                        k0 += kl
                    return mask

            class _BlockDiagonalCausalMask(_BlockDiagonalMask):
                def materialize(self, shape, dtype=torch.float32, device="cpu"):
                    bsz, _nh, q_len, k_len = shape
                    mask = torch.full((bsz, 1, q_len, k_len), float("-inf"), dtype=dtype, device=device)
                    q0 = k0 = 0
                    for ql, kl in zip(self.q_seqlen, self.kv_seqlen):
                        tril = torch.tril(torch.ones((ql, kl), dtype=torch.bool, device=device))
                        mask[:, :, q0:q0 + ql, k0:k0 + kl] = torch.where(tril, 0.0, float("-inf")).to(dtype)
                        q0 += ql
                        k0 += kl
                    return mask

            _xf_ops.memory_efficient_attention = _memory_efficient_attention
            _xf_ops.AttentionBias = _AttentionBias
            _xf_ops.LowerTriangularMask = _LowerTriangularMask
            _xf_ops.LowerTriangularFromBottomRightMask = _LowerTriangularFromBottomRightMask
            _xf_ops.BlockDiagonalMask = _BlockDiagonalMask
            _xf_ops.BlockDiagonalCausalMask = _BlockDiagonalCausalMask
            _xf_ops.fmha = _xf_fmha
            _xf_ab.AttentionBias = _AttentionBias
            _xf_ab.LowerTriangularMask = _LowerTriangularMask
            _xf_ab.LowerTriangularFromBottomRightMask = _LowerTriangularFromBottomRightMask
            _xf_ab.BlockDiagonalMask = _BlockDiagonalMask
            _xf_ab.BlockDiagonalCausalMask = _BlockDiagonalCausalMask
            _xf_ab.BlockDiagonalPaddedKeysMask = _BlockDiagonalMask
            _xf_ab.BlockDiagonalCausalWithOffsetPaddedKeysMask = _BlockDiagonalCausalMask
            _xf_fmha.attn_bias = _xf_ab
            _xf_fmha.memory_efficient_attention = _memory_efficient_attention
            _xf.ops = _xf_ops
            sys.modules["xformers"] = _xf
            sys.modules["xformers.ops"] = _xf_ops
            sys.modules["xformers.ops.fmha"] = _xf_fmha
            sys.modules["xformers.ops.fmha.attn_bias"] = _xf_ab

        from sam_audio import SAMAudio, SAMAudioProcessor
        import inspect as _sam_inspect
        import sam_audio.ranking as _sam_ranking_mod

        _sam_model_mod = _sam_inspect.getmodule(SAMAudio)
        _orig_create_ranker = getattr(_sam_model_mod, "create_ranker", None) or getattr(_sam_ranking_mod, "create_ranker", None)
        if callable(_orig_create_ranker) and not getattr(_orig_create_ranker, "_arrietty_optional_ranker", False):
            def _optional_create_ranker(cfg, *a, _fn=_orig_create_ranker, **kw):
                # Arrietty calls model.separate(..., reranking_candidates=1), so
                # optional visual/text rankers (ImageBind / laion_clap) are unused.
                return None

            _optional_create_ranker._arrietty_optional_ranker = True
            if _sam_model_mod is not None and hasattr(_sam_model_mod, "create_ranker"):
                _sam_model_mod.create_ranker = _optional_create_ranker
            if hasattr(_sam_ranking_mod, "create_ranker"):
                _sam_ranking_mod.create_ranker = _optional_create_ranker

        source = _input(settings.source_audio, "source WAV")
        if not settings.prompt.strip():
            raise ConfigError("Provide a SAM Audio target prompt.")

        for cls in SAMAudio.__mro__:
            raw_attr = cls.__dict__.get("_from_pretrained")
            if raw_attr is None:
                continue
            raw_fn = raw_attr.__func__ if hasattr(raw_attr, "__func__") else raw_attr
            if getattr(raw_fn, "_arrietty_hf1_compat", False):
                break
            params = inspect.signature(raw_fn).parameters
            if "proxies" in params or "resume_download" in params:
                def _compat_from_pretrained(target_cls, *args, _raw=raw_fn, _params=params, **kwargs):
                    if "proxies" in _params:
                        kwargs.setdefault("proxies", None)
                    if "resume_download" in _params:
                        kwargs.setdefault("resume_download", None)
                    return _raw(target_cls, *args, **kwargs)

                _compat_from_pretrained._arrietty_hf1_compat = True
                cls._from_pretrained = classmethod(_compat_from_pretrained)
                break

        import torch
        from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

        device = config.trainer.device
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        amp_dtype = None
        if use_cuda:
            cc_major = torch.cuda.get_device_capability(torch.device(device))[0]
            amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        processor = SAMAudioProcessor.from_pretrained(location)
        model = SAMAudio.from_pretrained(location)
        if amp_dtype is not None:
            model = model.to(device=device, dtype=amp_dtype).eval()
        else:
            model = model.to(device).eval()

        freeze_loaded_model(model)
        inputs = processor(audios=[str(source)], descriptions=[settings.prompt]).to(device)
        with optimize_loaded_model(model, config, device=torch.device(device), mode="infer"), torch.inference_mode():
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    result = model.separate(inputs, predict_spans=False, reranking_candidates=1)
            else:
                result = model.separate(inputs, predict_spans=False, reranking_candidates=1)
        target = result.target[0] if isinstance(result.target, (list, tuple)) else result.target.squeeze(0)
        separated = target.detach().float().cpu().numpy()
        sf.write(output, separated.T * preset.get("gain", 1.0),
                 processor.audio_sampling_rate)
    elif backend == "mimi":
        source = _input(settings.source_audio, "source WAV")
        ckpt = settings.native_checkpoint or config.trainer.checkpoints_dir
        if ckpt is None or not Path(ckpt).is_dir():
            raise ConfigError("Provision the local Kyutai Mimi snapshot directory first.")
        import torch
        from transformers import AutoFeatureExtractor, MimiModel
        from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
        audio, rate = _read_audio(source)
        mono = audio.mean(axis=1)
        device = str(config.trainer.device)
        feature_extractor = AutoFeatureExtractor.from_pretrained(str(ckpt), local_files_only=True)
        target_sr = int(getattr(feature_extractor, "sampling_rate", 24000))
        if rate != target_sr:
            import torchaudio.functional as TAF

            mono = TAF.resample(torch.from_numpy(mono), rate, target_sr).numpy()
        model = MimiModel.from_pretrained(str(ckpt), local_files_only=True).to(device).eval()
        freeze_loaded_model(model)
        with optimize_loaded_model(model, config, device=torch.device(device), mode="infer"), torch.inference_mode():
            inputs = _extract_audio_features(feature_extractor, mono, target_sr)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            decoded = model(**inputs, num_quantizers=8).audio_values
        wav = decoded.squeeze().detach().float().cpu().numpy()
        sf.write(output, wav * preset.get("gain", 1.0), target_sr)
    elif backend == "xcodec2":
        source = _input(settings.source_audio, "source WAV")
        ckpt = settings.native_checkpoint or config.trainer.checkpoints_dir
        if ckpt is None or not Path(ckpt).is_dir():
            raise ConfigError("Provision the local HKUSTAudio/xcodec2-hf snapshot directory first.")
        import torch
        from scipy import signal as scipy_signal
        from transformers import AutoFeatureExtractor, Xcodec2Model
        from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
        audio, rate = _read_audio(source)
        mono = np.asarray(audio.mean(axis=1), dtype=np.float32)
        device = str(config.trainer.device)
        feature_extractor = AutoFeatureExtractor.from_pretrained(str(ckpt), local_files_only=True)
        target_sr = int(getattr(feature_extractor, "sampling_rate", 16000) or 16000)
        if rate != target_sr:
            g = math.gcd(target_sr, rate)
            mono = scipy_signal.resample_poly(mono, target_sr // g, rate // g).astype(np.float32, copy=False)
        model = Xcodec2Model.from_pretrained(str(ckpt), local_files_only=True).to(device).eval()
        freeze_loaded_model(model)
        with optimize_loaded_model(model, config, device=torch.device(device), mode="infer"), torch.inference_mode():
            inputs = _extract_audio_features(feature_extractor, mono, target_sr)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model(**inputs)
            decoded = getattr(out, "audio_values", None)
            if decoded is None:
                decoded = out[0] if isinstance(out, (tuple, list)) else out
        wav = decoded.squeeze().detach().float().cpu().numpy()
        sf.write(output, wav * preset.get("gain", 1.0), target_sr)
    elif backend == "deformer":
        import torch
        from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

        source = _input(settings.source_audio, "source WAV")
        location = deformer_preflight(config)
        if settings.upstream_source is not None and settings.upstream_source.is_dir():
            src_str = str(settings.upstream_source.resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        try:
            import deformer as deformer_pkg
        except ImportError as exc:
            raise ConfigError(
                "Install the upstream Meta DeFormer runtime or set audio_midi.upstream_source "
                "to a local facebook/DeFormer checkout."
            ) from exc
        device = str(config.trainer.device)
        gain = preset.get("gain", 1.0)
        load_model_fn = getattr(deformer_pkg, "load_model", None)
        separator_cls = getattr(deformer_pkg, "Separator", None)
        if not callable(load_model_fn) or separator_cls is None:
            raise ConfigError("Upstream deformer package must expose load_model and Separator.")
        model = load_model_fn(location, device=device)
        if isinstance(model, torch.nn.Module):
            model = model.to(device).eval()
            freeze_loaded_model(model)
            ctx = optimize_loaded_model(model, config, device=torch.device(device), mode="infer")
        else:
            _reject_unapplied_audio_midi_optimization(
                config, "deformer", reason="DeFormer loader did not expose an nn.Module",
            )
            ctx = nullcontext()
        separator = separator_cls(model)
        audio, rate = _read_audio(source)
        wav_tensor = torch.from_numpy(audio.T)
        with ctx, torch.inference_mode():
            separated = separator.separate(wav_tensor, rate)
        stem_names = STEMS["deformer"]
        if isinstance(separated, dict):
            stem_arrays = {}
            for name in stem_names:
                if name not in separated:
                    continue
                val = separated[name]
                arr = val.detach().float().cpu().numpy() if hasattr(val, "detach") else np.asarray(val, dtype=np.float32)
                arr = np.squeeze(arr)
                if arr.ndim == 2 and arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
                    arr = arr.T
                stem_arrays[name] = arr
        else:
            arr = separated.detach().float().cpu().numpy() if hasattr(separated, "detach") else np.asarray(separated, dtype=np.float32)
            if arr.ndim == 4:
                arr = arr[0]
            if arr.shape[0] != len(stem_names):
                raise ConfigError(f"Expected {len(stem_names)} DeFormer stems, got shape {tuple(arr.shape)}.")
            stem_arrays = {
                name: (arr[idx].T if arr[idx].ndim == 2 and arr[idx].shape[0] <= 4 else arr[idx])
                for idx, name in enumerate(stem_names)
            }
        if not set(stem_names).issubset(stem_arrays):
            missing = sorted(set(stem_names) - set(stem_arrays))
            raise ConfigError(f"DeFormer output missing stems: {missing}")
        for name in stem_names:
            sf.write(output.with_name(f"{name}.wav"), stem_arrays[name] * gain, rate)
        if output.name.lower() not in {f"{name.lower()}.wav" for name in stem_names}:
            sf.write(output, stem_arrays["vocals"] * gain, rate)
    elif backend == "scnet":
        import torch

        source = _input(settings.source_audio, "source WAV")
        checkpoint = _input(settings.native_checkpoint, "local SCNet PyTorch checkpoint")
        if output.name.lower() in {"drums.wav", "bass.wav", "other.wav"}:
            raise ConfigError(
                f"SCNet writes 4 sibling stems alongside output; rename '{output.name}' "
                "(e.g. 'vocals.wav' or 'scnet.wav') so non-vocal stems are not overwritten."
            )
        gain = preset.get("gain", 1.0)
        try:
            from audio_separator.separator import Separator
        except ImportError:
            Separator = None
        use_audio_separator = (
            Separator is not None
            and settings.upstream_source is None
            and (
                (checkpoint.parent / f"{checkpoint.stem}.yaml").is_file()
                or checkpoint.suffix.lower() in {".ckpt", ".pth", ".pt"}
            )
        )
        if use_audio_separator:
            with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
                separator = Separator(model_file_dir=str(checkpoint.parent), output_dir=scratch, output_format="WAV")
                separator.torch_device = torch.device(config.trainer.device)
                separator.load_model(checkpoint.name)
                with _separator_opt_context(separator, config, "scnet"):
                    files = separator.separate(str(source), custom_output_names={
                        "Vocals": "vocals", "Drums": "drums", "Bass": "bass", "Other": "other",
                    })
                stems = {Path(file).stem.lower(): Path(scratch) / file for file in files}
                if not set(STEMS[backend]).issubset(stems):
                    raise ConfigError("The selected SCNet checkpoint must produce vocals, drums, bass, and other stems.")
                for name in STEMS[backend]:
                    audio, rate = _read_audio(stems[name])
                    sf.write(output.with_name(f"{name}.wav"), audio * gain, rate)
                if output.name.lower() not in {f"{name.lower()}.wav" for name in STEMS[backend]}:
                    shutil.copyfile(output.with_name("vocals.wav"), output)
        else:
            _reject_unapplied_audio_midi_optimization(
                config, "scnet", reason="upstream SCNet runs in a separate subprocess",
            )
            if settings.upstream_source is None or not settings.upstream_source.is_dir():
                raise ConfigError("Install audio-separator or provide the upstream SCNet source directory.")
            script = _input(settings.upstream_source / "scnet" / "inference.py", "SCNet inference.py")
            with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
                in_stage = Path(scratch) / "in"
                out_stage = Path(scratch) / "out"
                in_stage.mkdir(parents=True, exist_ok=True)
                out_stage.mkdir(parents=True, exist_ok=True)
                staged_source = in_stage / source.name
                shutil.copyfile(source, staged_source)
                cmd = [
                    sys.executable, str(script), "--input_dir", str(in_stage),
                    "--output_dir", str(out_stage), "--checkpoint_path", str(checkpoint),
                ]
                subprocess.run(cmd, cwd=settings.upstream_source, check=True)
                found: dict[str, Path] = {}
                for wav_path in sorted(out_stage.rglob("*.wav")):
                    key = wav_path.stem.lower()
                    if key in found:
                        raise ConfigError(f"SCNet inference produced ambiguous duplicate stem '{key}.wav'.")
                    found[key] = wav_path
                for name in STEMS[backend]:
                    if name not in found:
                        raise ConfigError(f"SCNet inference did not produce {name}.wav.")
                    audio, rate = _read_audio(found[name])
                    sf.write(output.with_name(f"{name}.wav"), audio * gain, rate)
                if output.name.lower() not in {f"{name.lower()}.wav" for name in STEMS[backend]}:
                    shutil.copyfile(output.with_name("vocals.wav"), output)
    elif backend == "clearervoice":
        import torch
        from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

        source = _input(settings.source_audio, "source WAV")
        ckpt = settings.native_checkpoint or config.trainer.checkpoints_dir
        if ckpt is None or not Path(ckpt).exists():
            raise ConfigError("Provision the local ClearerVoice MossFormer2 48 kHz checkpoint first.")
        ckpt_path = Path(ckpt).resolve()
        ckpt_root = ckpt_path if ckpt_path.is_dir() else ckpt_path.parent
        weight_suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}
        weight_files = (
            [ckpt_path] if ckpt_path.is_file()
            else [p for p in ckpt_root.rglob("*") if p.is_file() and p.suffix.lower() in weight_suffixes]
        )
        if not weight_files:
            raise ConfigError(f"No ClearerVoice weight artifact found under {ckpt_root}.")
        task = "speech_super_resolution" if config.trainer.model_variant == "mossformer2_sr_48k" else "speech_enhancement"
        model_name = "MossFormer2_SR_48K" if task == "speech_super_resolution" else "MossFormer2_SE_48K"
        if settings.upstream_source is not None and settings.upstream_source.is_dir():
            src_str = str(settings.upstream_source.resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        try:
            from clearvoice import ClearVoice
        except ImportError as exc:
            raise ConfigError("Install clearvoice or set audio_midi.upstream_source to a ClearerVoice-Studio checkout.") from exc

        @contextmanager
        def _clearvoice_local_env():
            prev_cwd = Path.cwd()
            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            prev_ms = os.environ.get("MODELSCOPE_CACHE")
            with tempfile.TemporaryDirectory(dir=output.parent) as stage_dir:
                stage_ckpt = Path(stage_dir) / "checkpoints" / model_name
                stage_ckpt.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.symlink(ckpt_root, stage_ckpt, target_is_directory=True)
                except OSError:
                    shutil.copytree(ckpt_root, stage_ckpt)
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["MODELSCOPE_CACHE"] = str(ckpt_root)
                os.chdir(stage_dir)
                try:
                    yield ckpt_root
                finally:
                    os.chdir(prev_cwd)
                    if prev_offline is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev_offline
                    if prev_ms is None:
                        os.environ.pop("MODELSCOPE_CACHE", None)
                    else:
                        os.environ["MODELSCOPE_CACHE"] = prev_ms

        init_sig = inspect.signature(ClearVoice.__init__)
        with _clearvoice_local_env() as local_root:
            kwargs: dict[str, object] = {"task": task, "model_names": [model_name]}
            if "checkpoint_dir" in init_sig.parameters:
                kwargs["checkpoint_dir"] = str(local_root)
            elif "model_dir" in init_sig.parameters:
                kwargs["model_dir"] = str(local_root)
            cv = ClearVoice(**kwargs)
            loaded_mod = None
            for entry in getattr(cv, "models", ()) or ():
                candidate = getattr(entry, "model", entry)
                if isinstance(candidate, torch.nn.Module):
                    loaded_mod = candidate
                    break
            if loaded_mod is not None:
                freeze_loaded_model(loaded_mod)
                ctx = optimize_loaded_model(loaded_mod, config, device=torch.device(config.trainer.device), mode="infer")
            else:
                _reject_unapplied_audio_midi_optimization(
                    config, "clearervoice", reason="ClearVoice wrapper did not expose an nn.Module",
                )
                ctx = nullcontext()
            with ctx, torch.inference_mode():
                enhanced = cv(input_path=str(source), online_write=False)
            cv.write(enhanced, output_path=str(output))
        audio, rate = _read_audio(output)
        sf.write(output, audio * preset.get("gain", 1.0), rate)
    elif backend == "flashsr":
        import torch
        from scipy import signal as scipy_signal
        from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

        source = _input(settings.source_audio, "source WAV")
        ckpt = settings.native_checkpoint or config.trainer.checkpoints_dir
        if ckpt is None or not Path(ckpt).exists():
            raise ConfigError("Provision the local LAION FlashSR snapshot directory first.")
        if settings.upstream_source is not None and settings.upstream_source.is_dir():
            src_str = str(settings.upstream_source.resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        try:
            from FlashSR.FlashSR import FlashSR as FlashSRModel
        except ImportError as exc:
            raise ConfigError("Install FlashSR or set audio_midi.upstream_source to a FlashSR checkout.") from exc
        ckpt_dir = Path(ckpt) if Path(ckpt).is_dir() else Path(ckpt).parent
        weights_dir = ckpt_dir / "weights" if (ckpt_dir / "weights").is_dir() else ckpt_dir
        student = weights_dir / "student_ldm.pth"
        vocoder = weights_dir / "sr_vocoder.pth"
        vae = weights_dir / "vae.pth"
        device = str(config.trainer.device)
        sr_model = FlashSRModel(
            str(student) if student.is_file() else str(ckpt),
            str(vocoder) if vocoder.is_file() else None,
            str(vae) if vae.is_file() else None,
        )
        if isinstance(sr_model, torch.nn.Module):
            sr_model = sr_model.to(device).eval()
            freeze_loaded_model(sr_model)
            ctx = optimize_loaded_model(sr_model, config, device=torch.device(device), mode="infer")
        else:
            _reject_unapplied_audio_midi_optimization(
                config, "flashsr", reason="FlashSR wrapper did not expose an nn.Module",
            )
            ctx = nullcontext()
        audio, rate = _read_audio(source)
        mono_np = np.asarray(audio.mean(axis=1), dtype=np.float32)
        target_in_sr = int(getattr(sr_model, "input_sample_rate", 48000) or 48000)
        target_out_sr = int(getattr(sr_model, "output_sample_rate", 48000) or 48000)
        if rate != target_in_sr:
            g = math.gcd(target_in_sr, rate)
            mono_np = scipy_signal.resample_poly(mono_np, target_in_sr // g, rate // g).astype(np.float32, copy=False)
        chunk_len = 245760
        orig_len = len(mono_np)
        chunks = []
        with ctx, torch.inference_mode():
            for start in range(0, max(orig_len, 1), chunk_len):
                seg = mono_np[start:start + chunk_len]
                if len(seg) < chunk_len:
                    seg = np.pad(seg, (0, chunk_len - len(seg)))
                out_seg = sr_model(torch.from_numpy(seg).unsqueeze(0).to(device), lowpass_input=False)
                if hasattr(out_seg, "detach"):
                    out_seg = out_seg.detach().float().cpu().numpy().squeeze()
                chunks.append(np.asarray(out_seg, dtype=np.float32).reshape(-1))
        out_wav = np.concatenate(chunks)[: max(orig_len, 1)]
        sf.write(output, out_wav * preset.get("gain", 1.0), target_out_sr)
    else:
        raise ConfigError(f"The native {backend} checkpoint runtime is unavailable; select the local CPU engine.")


def generate_audio_midi(config, *, run_dir, log_event, update_metrics):
    backend, settings = config.trainer.backend, config.audio_midi
    preset = read_preset(config.eval.adapter_path, backend=backend, variant=config.trainer.model_variant) \
        if config.eval.adapter_path else {}
    if preset.get("projection_lora") and settings.engine != "native":
        raise ConfigError("The Text2midi projection adapter requires the native engine.")
    suffix = ".mid" if backend in MIDI_OUTPUT else ".wav"
    configured = config.eval.audio_output or run_dir / "samples"
    output = configured.with_suffix(suffix) if configured.suffix else configured / f"{backend}{suffix}"
    output.parent.mkdir(parents=True, exist_ok=True)
    gain = preset.get("gain", 1.0)
    if settings.engine == "native":
        _native(config, output, preset)
    else:
        require_synthetic_cpu_engine_allowed(backend)
        _reject_unapplied_audio_midi_optimization(
            config, backend, reason="the local CPU fallback engine does not load the native PyTorch model",
        )
        if backend == "text2midi":
            prompt = settings.prompt.strip()
            if not prompt:
                raise ConfigError("Provide a text prompt for Text2midi.")
            digest = hashlib.sha256(prompt.encode()).digest()
            root = preset.get("pitch", 60)
            _notes(output, [(min(127, root + digest[i] % 8), 240 * i, 240 * i + 210) for i in range(8)])
        elif backend == "fluidsynth":
            audio, rate = _synth(_input(settings.midi_path, "source MIDI"))
            sf.write(output, audio * gain, rate)
        else:
            audio, rate = _read_audio(_input(settings.source_audio, "source WAV"))
            if backend == "basic_pitch":
                _notes(output, _transcribe(audio, rate, preset.get("threshold", 0.25)))
            elif backend in STEMS:
                names = STEMS[backend]
                if backend == "demucs" and config.trainer.model_variant != "htdemucs_6s":
                    names = names[:4]
                stems = _bands(audio, rate, names)
                for name, stem in stems.items():
                    sf.write(output.with_name(f"{name}.wav"), stem * gain, rate)
                if output.name.lower() not in {f"{name.lower()}.wav" for name in names}:
                    sf.write(output, stems["vocals"] * gain, rate)
            elif backend == "sam_audio":
                prompt = settings.prompt.strip().lower()
                if not prompt:
                    raise ConfigError("Provide a SAM Audio target prompt.")
                stem = next((name for name in ("bass", "vocals", "drums") if name in prompt), "vocals")
                isolated = _bands(audio, rate, (stem,))[stem]
                sf.write(output, isolated * gain, rate)
            else:
                # One-tap de-emphasis reversal for a lightweight restoration baseline.
                previous = np.concatenate((audio[:1], audio[:-1]))
                sf.write(output, np.clip((audio + 0.25 * (audio - previous)) * gain, -1, 1), rate)
    update_metrics(1, 1, {"global_step": 1})
    log_event("info", "Generated artifact.", {"path": str(output)})
