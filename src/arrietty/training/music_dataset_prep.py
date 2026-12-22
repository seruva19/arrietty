"""Stereo analysis and preparation for channel-first 48 kHz audio."""

import csv
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4
import re

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from arrietty.audio_loudness import RATE, integrated_lufs, true_peak
from arrietty.audio_loudness import _k_weight as _k_weight
from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import _is_instrumental_lyric, chunk_geometry

HOP = 480
COLUMNS = ("audio_path", "caption", "lyrics", "bpm", "key", "lufs", "duration_seconds",
           "seconds_start", "seconds_total", "section", "quality_score",
           "sample_weight", "quarantine")


def apply_safe_audio_augmentations(waveform, *, phase_flip_prob, random_gain_db, generator):
    """Use one gain and polarity for both channels."""
    gain = _augmentation_gain(phase_flip_prob, random_gain_db, generator)
    return waveform * (gain / max(1.0, abs(gain) * float(waveform.abs().max())))


def _augmentation_gain(phase_flip_prob, random_gain_db, generator):
    flip, jitter = torch.rand(2, generator=generator, device=generator.device).tolist()
    gain = 10 ** ((2 * jitter - 1) * random_gain_db / 20)
    return -gain if flip < phase_flip_prob else gain


def normalize_loudness(waveform, target_lufs=-14.0, peak_ceiling_db=-1.0, *, level=None, gain=1.0):
    if level is None:
        level = integrated_lufs(waveform)
    if not math.isfinite(level):
        raise ConfigError("Cannot normalize silent audio")
    return _limit(waveform * (gain * 10 ** ((target_lufs - level) / 20)), peak_ceiling_db)


def _limit(waveform, ceiling_db):
    ceiling = 10 ** (ceiling_db / 20)
    knee = 0.9 * ceiling
    values = np.asarray(waveform)
    if np.abs(values).max() > knee:
        excess = np.maximum(0, np.abs(values) - knee)
        values = np.sign(values) * (np.minimum(np.abs(values), knee) + (ceiling - knee) * np.tanh(excess / (ceiling - knee)))
    return torch.from_numpy(values) * min(1.0, ceiling / max(true_peak(values), 1e-12))


def _frames(waveform, *, hop=HOP):
    array = np.asarray(waveform)
    step = max(1, int(hop))
    return np.pad(array, ((0, 0), (0, -array.shape[-1] % step))).reshape(2, -1, step)


def _activity(frames):
    # A track-wide mean can shift silent intervals away from zero.
    return np.sqrt(frames.var(axis=2).mean(axis=0))


def analyze_frames(waveform, *, rate=RATE):
    """10 ms stereo RMS and positive spectral flux, computed in bounded batches."""
    hop = max(1, int(round(float(rate) * 0.01)))
    frames = _frames(waveform, hop=hop)
    rms = _activity(frames)
    flux = np.zeros(len(rms))
    previous = np.zeros((1, hop // 2 + 1))
    window = np.hanning(hop)
    for start in range(0, len(rms), 1024):
        spectra = np.abs(np.fft.rfft(frames[:, start:start + 1024] * window)).mean(0)
        flux[start:start + len(spectra)] = np.maximum(0, np.diff(spectra, axis=0, prepend=previous)).sum(1)
        previous = spectra[-1:]
    return rms, flux


def estimate_bpm(flux, *, hop_seconds=HOP / RATE):
    x = flux - np.mean(flux)
    power = np.abs(np.fft.rfft(x, 2 * len(x))) ** 2
    correlation = np.fft.irfft(power)
    min_lag = max(1, int(round(0.30 / hop_seconds)))
    max_lag = max(min_lag + 1, int(round(1.01 / hop_seconds)))
    if len(x) <= min_lag + 1 or correlation[0] <= 0:
        return 0
    lag = min_lag + np.argmax(correlation[min_lag:min(max_lag, len(x))])
    return round((60.0 / hop_seconds) / lag, 1) if correlation[lag] > 0 else 0


def estimate_key(waveform):
    major = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    minor = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    size = 16384
    freq = np.fft.rfftfreq(size, 1 / RATE)
    band = (freq >= 55) & (freq <= 4000)
    pitches = np.rint(69 + 12 * np.log2(freq[band] / 440)).astype(int) % 12
    chroma = np.zeros(12)
    audio = np.asarray(waveform)
    for begin in range(0, audio.shape[-1] - size + 1, size):
        spectrum = np.abs(np.fft.rfft(audio[:, begin:begin + size] * np.hanning(size))).sum(0)
        chroma += np.bincount(pitches, weights=spectrum[band], minlength=12)
    if chroma.std() == 0:
        return "unknown"
    names = "C C# D Eb E F F# G Ab A Bb B".split()
    return max((np.corrcoef(chroma, np.roll(profile, i))[0, 1], f"{name} {mode}")
               for mode, profile in (("major", major), ("minor", minor)) for i, name in enumerate(names))[1]


def _chunk_plan(length, section):
    width, overlap = chunk_geometry(section)
    stride = width - overlap
    tolerance = min(RATE // 10, stride - RATE) if section.beat_aligned_chunking else 0
    projected = 1 + math.ceil(max(0, length - width) / (stride - tolerance))
    if projected > 10000:
        raise ConfigError(f"Projected {projected} chunks exceeds 10000 per track")
    return width, overlap, tolerance


def lrc_timestamps(lyrics):
    return sorted({60 * int(m) + float(s) for m, s in re.findall(r"\[(\d+):(\d{2}(?:\.\d+)?)\]", lyrics)})


def spectral_onsets(flux, *, hop=HOP):
    """Return attack positions in samples at the analysis rate."""
    if not len(flux):
        return np.empty(0, dtype=int)
    # Suppress nearby spectral fluctuations from the same attack (±60 ms).
    neighborhood = np.lib.stride_tricks.sliding_window_view(np.pad(flux, 6), 13)
    peaks = (flux == neighborhood.max(axis=1)) & (flux > np.percentile(flux, 75))
    return np.flatnonzero(peaks & (flux > flux.max() * 0.1)) * max(1, int(hop))


def chunk_ranges(length, flux, section, *, lrc_text="", offset=0.0):
    width, overlap, tolerance = _chunk_plan(length, section)
    onsets = spectral_onsets(flux) if section.beat_aligned_chunking else ()
    cues = np.array([round((time - offset) * RATE) for time in lrc_timestamps(lrc_text)])
    start = 0
    count = 0
    while start < length:
        count += 1
        if count > 10000:
            raise ConfigError("Timed slicing exceeds 10000 chunks per track")
        end = min(start + width, length)
        eligible = cues[(cues >= start + RATE) & (cues <= end - overlap)] if end < length else ()
        if len(eligible):
            end = int(eligible[-1]) + overlap
        elif section.beat_aligned_chunking and end < length and len(onsets):
            cut = end - overlap
            closest = int(onsets[np.argmin(abs(onsets - cut))])
            if abs(closest - cut) <= tolerance:
                end = min(length, closest + overlap)
        yield start, end
        if end == length:
            break
        start = end - overlap


def _metrics(audio, rms):
    samples = np.asarray(audio)
    level = float(np.sqrt(np.mean(samples ** 2)))
    width = float(np.std(samples[0] - samples[1])) / max(2 * level, 1e-9)
    active = rms[rms > 1e-4]
    low, high = np.percentile(active, (10, 95))
    dynamics = 20 * math.log10(high / low)
    correlation = np.mean(samples[0] * samples[1]) / max(np.prod(np.sqrt(np.mean(samples ** 2, axis=1))), 1e-10)
    score = 3 * len(active) / len(rms) + 3 * (np.abs(samples).max() < 0.999)
    score += 2 * min(1, dynamics / 12) + 2 * np.clip(correlation + 1, 0, 1)
    return float(score), f"RMS {20 * math.log10(level):.1f} dB, dynamics {dynamics:.1f} dB, stereo width {width:.2f}"


def _chunk_lyrics(lyrics, start, end, multiple, policy, path):
    # LRC lines may have multiple timestamps. Use half-open absolute intervals.
    pattern = r"\[(\d+):(\d{2}(?:\.\d+)?)\]"
    if not re.search(pattern, lyrics):
        if not multiple or _is_instrumental_lyric(lyrics) or policy == "duplicate":
            return lyrics
        if policy == "omit":
            return ""
        raise ConfigError(
            f"{path} has untimed vocal lyrics and spans multiple chunks. Supply timestamped .lrc lyrics, "
            'enable auto_lyrics, keep the track within one chunk, or set untimed_lyrics_policy to "omit" or "duplicate".'
        )
    lines = []
    for line in lyrics.splitlines():
        for minutes, seconds in re.findall(pattern, line):
            timestamp = 60 * int(minutes) + float(seconds)
            if start <= timestamp < end:
                lines.append((timestamp, re.sub(pattern, "", line).strip()))
    return "\n".join(text for _, text in sorted(lines))


def _center(audio):
    return audio - audio.mean(dim=1, keepdim=True, dtype=torch.float64).to(audio.dtype)


def _plugin(name, method, hooks):
    if name in hooks:
        return hooks[name]
    try:
        module = importlib.import_module(name)
        if name == "demucs":
            from demucs.apply import apply_model
            from demucs.pretrained import get_model

            repo = os.environ.get("DEMUCS_REPO")
            if not repo:
                raise ConfigError("Set DEMUCS_REPO to a local htdemucs model directory or supply hooks['demucs']")
            model = get_model("htdemucs", repo=Path(repo)).cpu().eval()

            def clean(audio):
                def resample(value, length):
                    return torch.nn.functional.interpolate(value, size=length, mode="linear", align_corners=False)
                with torch.inference_mode():
                    mix = resample(audio[None], round(audio.size(1) * model.samplerate / RATE))
                    stems = apply_model(model, mix, shifts=0, split=True)
                    vocals = stems[:, model.sources.index("vocals")]
                    return resample(vocals, audio.size(1))[0]
            return clean
        if name == "faster_whisper":
            model = module.WhisperModel("small", local_files_only=True)

            def transcribe(audio):
                mono = audio.mean(0).numpy()
                segments, _ = model.transcribe(mono[:len(mono) // 3 * 3].reshape(-1, 3).mean(1))
                return " ".join(segment.text.strip() for segment in segments)
            return transcribe
        if name == "essentia":
            dsp = importlib.import_module("essentia.standard")
            rhythm = dsp.RhythmExtractor2013()
            key = dsp.KeyExtractor(sampleRate=RATE)

            def detect(audio):
                mono = audio.mean(0).numpy()
                bpm = rhythm(dsp.Resample(inputSampleRate=RATE, outputSampleRate=44100)(mono))[0]
                note, mode, *_ = key(mono)
                return float(bpm), f"{note} {mode}"
            return detect
        if name == "audiobox_aesthetics":
            predictor = importlib.import_module(name + ".infer").initialize_predictor()

            def score(audio):
                result = predictor.forward([{"path": audio, "sample_rate": RATE}])[0]
                return float(np.mean(list(result.values())))
            return score
        callback = getattr(module, method)
        if not callable(callback):
            raise ConfigError(f"{name}.{method} must accept a stereo audio tensor")
        return callback
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ConfigError(f"Cannot load {name} with local weights. Install its {method} adapter or supply hooks['{name}']") from exc


def _plugin_specs(section):
    for name, method in ((section.stem_cleaner, "clean"), (section.auto_lyrics, "transcribe"),
                         (section.auto_captioner, "caption"),
                         ("audiobox_aesthetics" if section.aesthetics_filter == "audiobox" else "none", "score"),
                         ("essentia" if section.use_essentia_dsp else "none", "detect")):
        if name not in ("none", "dsp"):
            yield name, method


def _plugins(section, hooks):
    return {method: _plugin(name, method, hooks) for name, method in _plugin_specs(section)}


def _plugin_identity(section, hooks):
    identities = {}
    for name, method in _plugin_specs(section):
        if name in hooks:
            continue
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError, RuntimeError) as exc:
            raise ConfigError(f"Cannot load {name}.{method} with local weights") from exc
        file = getattr(module, "__file__", None)
        identity = [getattr(module, "__version__", None), getattr(module, "MODEL_ID", None),
                    _digest(Path(file)) if file and Path(file).is_file() else None]
        if name == "demucs":
            repo = os.environ.get("DEMUCS_REPO")
            identity.extend(["htdemucs", repo])
            if repo and Path(repo).is_dir():
                identity.extend((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                                for p in sorted(Path(repo).iterdir()) if p.is_file())
        elif name == "faster_whisper":
            identity.append("small")
        identities[name] = identity
    return identities


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare_track(path, caption, lyrics, offset, total, section, plugins, output, fingerprint, *, load_audio):
    audio = load_audio(path)
    _chunk_plan(audio.size(1), section)  # Reject excessive work before running plugins or DSP.
    if "clean" in plugins:
        audio = torch.as_tensor(plugins["clean"](audio), dtype=torch.float32)
        if audio.ndim != 2 or audio.size(0) != 2 or not torch.isfinite(audio).all():
            raise ConfigError("Stem cleaner must return finite 48 kHz stereo [2, samples]")
    total = float(total or (offset + audio.size(1) / RATE))
    if not 0 <= offset < total < math.inf or offset + audio.size(1) / RATE > total + 0.001:
        raise ConfigError(f"Invalid manifest timing for {path}")
    audio = _center(audio)
    rms, flux = analyze_frames(audio)
    active = np.flatnonzero(rms > 1e-4)
    if len(active) * HOP < section.min_chunk_seconds * RATE:
        return
    first, last = active[0], active[-1] + 1
    audio = audio[:, first * HOP:last * HOP]
    flux = flux[first:last]
    if "detect" in plugins:
        bpm, key = plugins["detect"](audio)
    else:
        bpm, key = estimate_bpm(flux), estimate_key(audio)
    rng = torch.Generator().manual_seed(int(fingerprint[:16], 16))
    for start, end in chunk_ranges(audio.size(1), flux, section):
        piece = _center(audio[:, start:end])
        levels = _activity(_frames(piece))
        fraction = float(np.mean(levels > 1e-4))
        duration = (end - start) / RATE
        if 1 - fraction > section.max_silence_ratio or fraction * duration < section.min_chunk_seconds:
            continue
        quality, details = _metrics(piece, levels)
        if "score" in plugins:
            quality = float(plugins["score"](piece))
        if not math.isfinite(quality) or not 0 <= quality <= 10:
            raise ConfigError("Expected aesthetics score in [0, 10]")
        if section.aesthetics_filter != "none" and quality < section.min_aesthetics_score:
            continue
        tag = "intro" if not start else "outro" if end == audio.size(1) else "body"
        text = caption or path.stem
        if section.auto_captioner == "dsp":
            text = f"{text}, {bpm:g} BPM, {key}, {details}"
        elif "caption" in plugins:
            text = plugins["caption"](piece)
        seconds_start = offset + (first * HOP + start) / RATE
        seconds_end = offset + (first * HOP + end) / RATE
        words = (plugins["transcribe"](piece) if "transcribe" in plugins else
                 _chunk_lyrics(lyrics, seconds_start, seconds_end, start != 0 or end != audio.size(1),
                               section.untimed_lyrics_policy, path))
        level = integrated_lufs(piece)
        if not math.isfinite(level):
            continue
        assessment = compute_sample_quality_weight(
            piece,
            lufs=level,
            rms=levels,
            audiobox_pq=quality if section.aesthetics_filter == "audiobox" else None,
        )
        gain = _augmentation_gain(section.phase_flip_prob, section.random_gain_db, rng)
        piece = normalize_loudness(piece, section.target_lufs, section.peak_ceiling_db, level=level, gain=gain)
        filename = f"{fingerprint[:24]}-{start}.wav"
        sf.write(output / filename, piece.numpy().T, RATE, subtype="FLOAT")
        yield dict(audio_path=filename, caption=text, lyrics=words, bpm=bpm, key=key,
                   lufs=round(integrated_lufs(piece), 3), duration_seconds=duration,
                   seconds_start=seconds_start, seconds_total=total,
                   section=tag, quality_score=round(quality, 3),
                   sample_weight=round(assessment.sample_weight, 4),
                   quarantine=assessment.quarantine)


def _read_cache(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path, data):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare_music_dataset(section, *, run_dir, sources, load_audio, settings, seed=0, source_manifests=(), hooks=None):
    """Prepare a cached manifest from a source iterator and a channel-first stereo loader."""
    output = (section.dataset_prep_output_dir or Path(run_dir) / "prepared_dataset").resolve()
    destination = output / "manifest.csv"
    for source in source_manifests:
        if source and (source.resolve() == destination.resolve() or
                       (source.exists() and destination.exists() and source.samefile(destination))):
            raise ConfigError("Prepared manifest must not overwrite the source manifest")
    settings = dict(settings)
    settings.update(seed=seed, version=3, plugins=_plugin_identity(section, hooks or {}))
    jobs = {}
    columns = dict.fromkeys(COLUMNS)
    for path, caption, lyrics, offset, total, *extras in sources(output):
        # Optional per-source conditioning follows every chunk, including cache hits.
        conditioning, = extras or ({},)
        columns.update(dict.fromkeys(conditioning))
        if not path.is_file():
            raise ConfigError(f"Missing audio: {path}")
        for suffix in (".txt", ".lrc"):
            if not lyrics and path.with_suffix(suffix).is_file():
                lyrics = path.with_suffix(suffix).read_text(encoding="utf-8-sig").strip()
        key = json.dumps([settings, path.resolve(), _digest(path), caption, lyrics, offset, total, *extras], default=str)
        jobs[hashlib.sha256(key.encode()).hexdigest()] = (path, caption, lyrics, offset, total, conditioning)
    if not jobs:
        raise ConfigError("No training audio found")
    if hooks:
        output = output / "hooks" / uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.csv"
    report = output / "dataset_prep_report.json"
    fingerprint = hashlib.sha256("".join(jobs).encode()).hexdigest()
    rows = []
    plugins = None
    for digest, source in jobs.items():
        record = output / f"{digest}.json"
        if record.is_file() and not hooks:
            cached = _read_cache(record)
            if (
                cached.get("version") == 3
                and "rows" in cached
                and "files" in cached
                and all(all(col in row for col in COLUMNS) for row in cached["rows"])
                and all(
                    Path(name).name == name and (output / name).is_file() and _digest(output / name) == sha
                    for name, sha in cached["files"].items()
                )
            ):
                rows.extend(cached["rows"])
                continue
        if plugins is None:
            plugins = _plugins(section, hooks or {})
        *track, conditioning = source
        chunks = [{**chunk, **conditioning} for chunk in
                  _prepare_track(*track, section, plugins, output, digest, load_audio=load_audio)]
        if not hooks:
            files = {r["audio_path"]: _digest(output / r["audio_path"]) for r in chunks}
            _write_json(record, dict(version=3, files=files, rows=chunks))
        rows.extend(chunks)
    if not rows:
        raise ConfigError("No chunks passed silence, duration and quality filters")
    if plugins is None and manifest.is_file() and report.is_file():
        saved = _read_cache(report)
        if saved.get("version") == 3 and saved.get("fingerprint") == fingerprint and saved.get("manifest_sha256") == _digest(manifest):
            return manifest
    temporary = manifest.with_suffix(".csv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(manifest)
    _write_json(report, dict(version=3, fingerprint=fingerprint, manifest_sha256=_digest(manifest),
                             tracks=len(jobs), chunks=len(rows)))
    return manifest


def trim_silence(waveform, *, threshold_db=-50.0, margin_seconds=0.05, rate=RATE):
    """Return a channel-first slice and its original sample offset."""
    if not math.isfinite(threshold_db) or threshold_db > 0 or not math.isfinite(margin_seconds) or margin_seconds < 0:
        raise ConfigError("Invalid silence threshold or margin")
    active = np.flatnonzero(np.abs(np.asarray(waveform)).reshape(-1, waveform.shape[-1]).max(0) > 10 ** (threshold_db / 20))
    if not len(active):
        raise ConfigError("No audio above the silence threshold")
    margin = round(margin_seconds * rate)
    start = max(0, int(active[0]) - margin)
    return waveform[..., start:int(active[-1]) + margin + 1], start


def vocal_chunks(path, options):
    """Yield audio, source times and relative lyric onsets, preserving the original files."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.T.copy())
    if not wave.numel() or not wave.isfinite().all() or len(wave) > 2:
        raise ConfigError(f"Expected finite mono or stereo vocals in {path}")
    if rate != RATE:
        from torchaudio.functional import resample

        wave = resample(wave, rate, RATE)
    offset = 0
    if options.trim_silence:
        wave, offset = trim_silence(wave, threshold_db=options.silence_threshold_db,
                                    margin_seconds=options.silence_margin_seconds)
    ranges = [(0, wave.shape[-1])]
    lines = []
    if options.align_lrc:
        sidecar = path.with_suffix(".lrc")
        if not sidecar.is_file():
            raise ConfigError(f"Missing lyric sidecar {sidecar}")
        text = sidecar.read_text(encoding="utf-8-sig")
        lines = sorted((stamp, line.rsplit("]", 1)[-1].strip()) for line in text.splitlines()
                       for stamp in lrc_timestamps(line) if line.rsplit("]", 1)[-1].strip())
        if not lines:
            raise ConfigError(f"No timed lyrics in {sidecar}")
        ranges = chunk_ranges(wave.shape[-1], (), options, lrc_text=text, offset=offset / RATE)
    for left, right in ranges:
        start, end = (offset + left) / RATE, (offset + right) / RATE
        chunk = wave[:, left:right]
        if options.normalize_loudness:
            chunk = normalize_loudness(chunk)
        cues = [(max(0, stamp - start), lyric) for i, (stamp, lyric) in enumerate(lines)
                if stamp < end and (i == len(lines) - 1 or lines[i + 1][0] > start)]
        yield chunk, start, end, cues


def random_crop_waveform(waveform, crop_samples: int, *, generator=None):
    """Randomly crop a channel-first waveform tensor to ``crop_samples``."""
    if crop_samples <= 0:
        raise ConfigError("crop_samples must be positive")
    total = int(waveform.shape[-1])
    if total <= crop_samples:
        return waveform
    max_start = total - crop_samples
    if generator is not None:
        start = int(torch.randint(0, max_start + 1, (), generator=generator, device=generator.device).item())
    else:
        start = int(torch.randint(0, max_start + 1, ()).item())
    return waveform[..., start : start + crop_samples]


def tiled_vae_encode(waveform, encode_fn, *, tile_samples: int = 48000 * 30, overlap_samples: int = 48000 * 2):
    """Encode long stereo waveforms with overlap-add tiled crossfade to prevent OOM."""
    if tile_samples <= 0 or overlap_samples < 0 or overlap_samples >= tile_samples:
        raise ConfigError("Invalid tiled VAE window or overlap")
    total = int(waveform.shape[-1])
    if total <= tile_samples:
        return encode_fn(waveform)
    stride = tile_samples - overlap_samples
    pieces = []
    pos = 0
    while pos < total:
        end = min(total, pos + tile_samples)
        lat = encode_fn(waveform[..., pos:end])
        pieces.append((pos, end, lat))
        if end == total:
            break
        pos += stride
    # Infer latent frame rate from first tile and crossfade overlapping tail/head frames.
    first_pos, first_end, first_lat = pieces[0]
    fps = float(first_lat.shape[-1]) / float(first_end - first_pos)
    out_frames = max(1, round(total * fps))
    acc = torch.zeros((*first_lat.shape[:-1], out_frames), dtype=torch.float32, device=first_lat.device)
    weights = torch.zeros(out_frames, dtype=torch.float32, device=first_lat.device)
    for idx, (start, end, lat) in enumerate(pieces):
        lat_f = lat.float()
        f_len = lat_f.shape[-1]
        f_start = min(max(0, round(start * fps)), max(0, out_frames - f_len))
        f_end = min(out_frames, f_start + f_len)
        span = f_end - f_start
        win = torch.ones(span, dtype=torch.float32, device=lat_f.device)
        ov_frames = min(span // 2, round(overlap_samples * fps))
        if ov_frames > 0:
            ramp = torch.linspace(0.0, 1.0, ov_frames + 2, device=lat_f.device)[1:-1]
            if idx > 0:
                win[:ov_frames] = ramp
            if idx < len(pieces) - 1:
                win[-ov_frames:] = ramp.flip(0)
        acc[..., f_start:f_end] += lat_f[..., :span] * win
        weights[f_start:f_end] += win
    return (acc / weights.clamp_min(1e-6)).to(first_lat.dtype)


# ---------------------------------------------------------------------------
# Arrietty v0.5.0: Bar/Section Slicer, Metadata-Synced Augmentations,
# Per-Sample Quality Weighting, and Adaptive Curriculum Ordering.
# ---------------------------------------------------------------------------

_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_NOTE_TO_PC = {
    "c": 0, "b#": 0,
    "c#": 1, "db": 1,
    "d": 2,
    "d#": 3, "eb": 3,
    "e": 4, "fb": 4,
    "f": 5, "e#": 5,
    "f#": 6, "gb": 6,
    "g": 7,
    "g#": 8, "ab": 8,
    "a": 9,
    "a#": 10, "bb": 10,
    "b": 11, "cb": 11,
}
_KEY_PATTERN = re.compile(r"\b([A-Ga-g][#b]?)\s+(major|minor|maj|min)\b", re.IGNORECASE)
_BPM_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*(bpm)\b", re.IGNORECASE)

_GENRE_KEYWORDS = frozenset({
    "pop", "rock", "jazz", "electronic", "edm", "hip-hop", "hiphop", "rap", "trap",
    "classical", "folk", "metal", "ambient", "house", "techno", "dnb", "r&b", "rnb",
    "soul", "funk", "blues", "country", "indie", "lo-fi", "lofi", "synthwave",
    "orchestral", "cinematic", "reggae", "latin", "punk", "disco", "k-pop", "j-pop",
})
_MOOD_KEYWORDS = frozenset({
    "happy", "sad", "dark", "bright", "energetic", "calm", "melancholic", "uplifting",
    "aggressive", "dreamy", "chill", "romantic", "epic", "nostalgic", "tense",
    "peaceful", "euphoric", "moody", "warm", "haunting", "playful", "intense",
})
_INSTRUMENT_KEYWORDS = frozenset({
    "piano", "guitar", "acoustic guitar", "electric guitar", "bass", "drums", "synth",
    "synthesizer", "violin", "cello", "strings", "brass", "trumpet", "saxophone",
    "flute", "vocals", "vocal", "choir", "organ", "harp", "percussion", "808",
    "rhodes", "pads", "arpeggio", "kick", "snare", "hi-hat",
})


@dataclass(frozen=True, slots=True)
class BarSectionSlice:
    start_sample: int
    end_sample: int
    start_seconds: float
    end_seconds: float
    bars: int
    bpm: float
    boundary_reason: str
    novelty_score: float = 0.0

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True, slots=True)
class SyncedAugmentationResult:
    waveform: torch.Tensor
    key: str = "unknown"
    bpm: float | None = None
    caption: str = ""
    semitones: float = 0.0
    rate_factor: float = 1.0
    dropped_stems: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SampleQualityAssessment:
    sample_weight: float
    quarantine: bool
    integrated_lufs: float
    true_peak_db: float
    clipping_ratio: float
    silence_ratio: float
    audiobox_pq: float | None = None
    reasons: tuple[str, ...] = ()


def _as_stereo_tensor(waveform) -> torch.Tensor:
    tensor = torch.as_tensor(waveform, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2 or tensor.size(0) not in (1, 2) or not tensor.numel():
        raise ConfigError("Expected non-empty mono or stereo channel-first audio [C, samples]")
    if not torch.isfinite(tensor).all():
        raise ConfigError("Audio contains non-finite values")
    return tensor.expand(2, -1).contiguous() if tensor.size(0) == 1 else tensor.contiguous()


def _section_novelty_curve(waveform_np: np.ndarray, *, rate: int = RATE, hop: int = HOP, window_frames: int = 100) -> np.ndarray:
    """Compute a normalized [0, 1] section-change novelty curve via local spectral contrast."""
    frames = _frames(waveform_np)
    n_frames = frames.shape[1]
    if n_frames < 4:
        return np.zeros(n_frames, dtype=np.float64)
    # 16-bin log spectral summary per 10 ms frame for fast self-contrast.
    win = np.hanning(hop)
    n_bins = hop // 2 + 1
    edges = np.linspace(0, n_bins, 17, dtype=int)
    features = np.zeros((n_frames, 16), dtype=np.float64)
    for start in range(0, n_frames, 1024):
        spec = np.abs(np.fft.rfft(frames[:, start:start + 1024] * win, axis=-1)).mean(0)
        log_spec = np.log1p(spec)
        for idx in range(16):
            lo, hi = int(edges[idx]), max(int(edges[idx]) + 1, int(edges[idx + 1]))
            features[start:start + len(log_spec), idx] = log_spec[:, lo:hi].mean(axis=-1)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-9)
    half = max(4, min(window_frames, n_frames // 4))
    cumsum = np.vstack([np.zeros((1, 16), dtype=np.float64), np.cumsum(features, axis=0)])
    novelty = np.zeros(n_frames, dtype=np.float64)
    for idx in range(half, n_frames - half):
        left = (cumsum[idx] - cumsum[idx - half]) / half
        right = (cumsum[idx + half] - cumsum[idx]) / half
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        cos_sim = float(np.dot(left, right) / denom) if denom > 1e-12 else 1.0
        novelty[idx] = max(0.0, 1.0 - cos_sim)
    peak = float(novelty.max())
    if peak > 1e-9:
        novelty /= peak
    return novelty


def slice_bar_and_section_aligned(
    waveform,
    *,
    bpm: float | None = None,
    bars_per_chunk: int = 8,
    beats_per_bar: int = 4,
    rate: int = RATE,
    min_chunk_seconds: float = 4.0,
    max_chunk_seconds: float = 60.0,
    section_novelty_threshold: float = 0.65,
    overlap_bars: int = 0,
) -> list[BarSectionSlice]:
    """Slice audio strictly along downbeat bar boundaries and section transitions."""
    if bars_per_chunk not in (4, 8, 16) and bars_per_chunk < 1:
        raise ConfigError("bars_per_chunk must be a positive integer (typically 4, 8, or 16)")
    if beats_per_bar < 1 or rate <= 0:
        raise ConfigError("beats_per_bar and rate must be positive")
    if not (0.0 < min_chunk_seconds <= max_chunk_seconds):
        raise ConfigError("Invalid min_chunk_seconds / max_chunk_seconds bounds")
    if overlap_bars < 0 or overlap_bars >= bars_per_chunk:
        raise ConfigError("overlap_bars must satisfy 0 <= overlap_bars < bars_per_chunk")

    stereo = _as_stereo_tensor(waveform)
    total_samples = int(stereo.size(-1))
    samples_np = stereo.cpu().numpy()
    hop = max(1, int(round(float(rate) * 0.01)))
    hop_seconds = hop / float(rate)
    _, flux = analyze_frames(samples_np, rate=rate)

    detected_bpm = (
        float(bpm)
        if (bpm is not None and math.isfinite(bpm) and bpm > 0)
        else float(estimate_bpm(flux, hop_seconds=hop_seconds))
    )
    if detected_bpm <= 0.0:
        detected_bpm = 120.0
    beat_samples = (60.0 / detected_bpm) * rate
    bar_samples = max(1, int(round(beat_samples * beats_per_bar)))
    min_samples = int(round(min_chunk_seconds * rate))
    max_samples = int(round(max_chunk_seconds * rate))
    if bar_samples > max_samples:
        raise ConfigError(
            f"Single bar duration ({bar_samples / rate:.2f}s at {detected_bpm:.1f} BPM) "
            f"exceeds max_chunk_seconds ({max_chunk_seconds:.2f}s)"
        )

    onsets = spectral_onsets(flux, hop=hop)
    anchor = 0
    if len(onsets):
        first_onset = int(onsets[0])
        if first_onset < bar_samples:
            anchor = first_onset

    novelty = _section_novelty_curve(
        samples_np,
        rate=rate,
        window_frames=max(8, int(round((bar_samples / hop) * 2))),
    )
    bar_grid = list(range(anchor, total_samples, bar_samples))
    if not bar_grid or bar_grid[0] > 0:
        bar_grid = [0] + [pos for pos in bar_grid if pos > 0]
    if bar_grid[-1] < total_samples:
        bar_grid.append(total_samples)

    def _bar_novelty(sample_pos: int) -> float:
        if not len(novelty):
            return 0.0
        frame = min(len(novelty) - 1, max(0, int(round(sample_pos / hop))))
        lo = max(0, frame - 8)
        hi = min(len(novelty), frame + 9)
        return float(novelty[lo:hi].max()) if hi > lo else 0.0

    slices: list[BarSectionSlice] = []
    start_idx = 0
    last_idx = len(bar_grid) - 1

    while start_idx < last_idx:
        start_sample = bar_grid[start_idx]
        if total_samples - start_sample <= min_samples and slices:
            prev = slices[-1]
            if total_samples - prev.start_sample <= max_samples:
                merged_bars = max(1, int(round((total_samples - prev.start_sample) / bar_samples)))
                slices[-1] = BarSectionSlice(
                    start_sample=prev.start_sample,
                    end_sample=total_samples,
                    start_seconds=prev.start_sample / rate,
                    end_seconds=total_samples / rate,
                    bars=merged_bars,
                    bpm=detected_bpm,
                    boundary_reason="track_end",
                    novelty_score=prev.novelty_score,
                )
            break

        target_idx = min(last_idx, start_idx + bars_per_chunk)
        while target_idx > start_idx + 1 and (bar_grid[target_idx] - start_sample) > max_samples:
            target_idx -= 1

        chosen_idx = target_idx
        reason = "track_end" if chosen_idx == last_idx else "bar_grid"
        chosen_novelty = _bar_novelty(bar_grid[chosen_idx])

        # Search for a strong section transition on the bar grid within valid duration bounds.
        best_sec_idx = None
        best_sec_score = section_novelty_threshold
        search_lo = start_idx + 1
        search_hi = min(last_idx - 1, target_idx + 1)
        for cand_idx in range(search_lo, search_hi + 1):
            span = bar_grid[cand_idx] - start_sample
            if span < min_samples or span > max_samples:
                continue
            score = _bar_novelty(bar_grid[cand_idx])
            if score >= best_sec_score:
                best_sec_score = score
                best_sec_idx = cand_idx
        if best_sec_idx is not None and best_sec_idx != last_idx:
            chosen_idx = best_sec_idx
            reason = "section_transition"
            chosen_novelty = best_sec_score

        end_sample = bar_grid[chosen_idx]
        if end_sample <= start_sample:
            break
        n_bars = max(1, chosen_idx - start_idx)
        slices.append(
            BarSectionSlice(
                start_sample=start_sample,
                end_sample=end_sample,
                start_seconds=start_sample / rate,
                end_seconds=end_sample / rate,
                bars=n_bars,
                bpm=detected_bpm,
                boundary_reason=reason,
                novelty_score=round(chosen_novelty, 4),
            )
        )
        if chosen_idx >= last_idx:
            break
        step_bars = max(1, (chosen_idx - start_idx) - overlap_bars)
        start_idx = start_idx + step_bars

    if not slices and total_samples > 0:
        slices.append(
            BarSectionSlice(
                start_sample=0,
                end_sample=total_samples,
                start_seconds=0.0,
                end_seconds=total_samples / rate,
                bars=max(1, int(round(total_samples / bar_samples))),
                bpm=detected_bpm,
                boundary_reason="track_end",
                novelty_score=0.0,
            )
        )
    return slices


def transpose_key_label(key: str, semitones: int | float) -> str:
    """Transpose a musical key string such as 'C major' or 'F# minor' by ``semitones``."""
    text = str(key or "").strip()
    if not text or text.casefold() == "unknown":
        return "unknown"
    match = _KEY_PATTERN.search(text)
    if not match:
        return text
    tonic, mode_raw = match.group(1), match.group(2).casefold()
    pc = _NOTE_TO_PC.get(tonic.casefold())
    if pc is None:
        return text
    shift = int(round(float(semitones)))
    new_tonic = _NOTE_NAMES[(pc + shift) % 12]
    mode = "minor" if mode_raw.startswith("min") else "major"
    return f"{new_tonic} {mode}"


def _sync_key_in_caption(caption: str, semitones: int | float) -> str:
    if not caption or not semitones:
        return caption

    def _replace(match: re.Match[str]) -> str:
        return transpose_key_label(match.group(0), semitones)

    return _KEY_PATTERN.sub(_replace, caption)


def _sync_bpm_in_caption(caption: str, rate_factor: float) -> str:
    if not caption or abs(rate_factor - 1.0) < 1e-9:
        return caption

    def _replace(match: re.Match[str]) -> str:
        old_bpm = float(match.group(1))
        unit = match.group(2)
        new_bpm = round(old_bpm * rate_factor, 1)
        formatted = f"{new_bpm:g}"
        return f"{formatted} {unit}"

    return _BPM_PATTERN.sub(_replace, caption)


def _phase_vocoder_stretch(
    waveform: torch.Tensor,
    stretch_factor: float,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> torch.Tensor:
    """Pure-PyTorch STFT phase vocoder stretching duration by ``stretch_factor`` without altering pitch."""
    if not math.isfinite(stretch_factor) or stretch_factor <= 0:
        raise ConfigError("stretch_factor must be finite and positive")
    orig_len = int(waveform.size(-1))
    target_len = max(1, int(round(orig_len * stretch_factor)))
    if abs(stretch_factor - 1.0) < 1e-6 or orig_len < 64:
        return F.interpolate(waveform.unsqueeze(0), size=target_len, mode="linear", align_corners=False)[0]

    fft_size = min(n_fft, max(64, 1 << (orig_len.bit_length() - 1)))
    hop = max(16, min(hop_length, fft_size // 4))
    window = torch.hann_window(fft_size, device=waveform.device, dtype=torch.float32)
    stft = torch.stft(
        waveform.float(),
        n_fft=fft_size,
        hop_length=hop,
        win_length=fft_size,
        window=window,
        center=True,
        return_complex=True,
    )
    n_channels, n_freqs, n_frames = stft.shape
    if n_frames < 2:
        return F.interpolate(waveform.unsqueeze(0), size=target_len, mode="linear", align_corners=False)[0]

    rate = 1.0 / float(stretch_factor)
    time_steps = torch.arange(0.0, float(n_frames - 1), rate, device=waveform.device, dtype=torch.float32)
    if time_steps.numel() == 0:
        time_steps = torch.zeros(1, device=waveform.device, dtype=torch.float32)

    omega = (2.0 * math.pi * hop / fft_size) * torch.arange(n_freqs, device=waveform.device, dtype=torch.float32)
    phase_acc = torch.angle(stft[:, :, 0])
    out = torch.empty((n_channels, n_freqs, time_steps.numel()), dtype=torch.complex64, device=waveform.device)

    for out_idx, t_val in enumerate(time_steps.tolist()):
        idx0 = int(math.floor(t_val))
        idx1 = min(n_frames - 1, idx0 + 1)
        alpha = t_val - idx0
        c0 = stft[:, :, idx0]
        c1 = stft[:, :, idx1]
        mag = (1.0 - alpha) * c0.abs() + alpha * c1.abs()
        out[:, :, out_idx] = torch.polar(mag, phase_acc)
        dphi = torch.angle(c1) - torch.angle(c0) - omega
        dphi = dphi - 2.0 * math.pi * torch.round(dphi / (2.0 * math.pi))
        phase_acc = phase_acc + omega + dphi

    stretched = torch.istft(
        out,
        n_fft=fft_size,
        hop_length=hop,
        win_length=fft_size,
        window=window,
        center=True,
        length=target_len,
    )
    return stretched.to(waveform.dtype)


def _fft_resample(waveform: torch.Tensor, target_len: int) -> torch.Tensor:
    """Band-limited FFT resampling preserving waveform shape [C, target_len]."""
    orig_len = int(waveform.size(-1))
    if orig_len == target_len:
        return waveform.clone()
    spec = torch.fft.rfft(waveform.float(), dim=-1)
    target_bins = target_len // 2 + 1
    if target_bins > spec.size(-1):
        pad = torch.zeros((*spec.shape[:-1], target_bins - spec.size(-1)), dtype=spec.dtype, device=spec.device)
        resized = torch.cat((spec, pad), dim=-1)
    else:
        resized = spec[..., :target_bins]
    resampled = torch.fft.irfft(resized, n=target_len, dim=-1) * (target_len / float(orig_len))
    return resampled.to(waveform.dtype)


def pitch_shift_with_key_sync(
    waveform,
    *,
    semitones: float,
    key: str = "unknown",
    caption: str = "",
    rate: int = RATE,
    max_semitones: float = 2.0,
) -> SyncedAugmentationResult:
    """Shift audio pitch within ±2 semitones while synchronizing musical key & caption metadata."""
    del rate  # Pitch ratio is sample-rate invariant.
    if not math.isfinite(semitones) or abs(float(semitones)) > max_semitones + 1e-9:
        raise ConfigError(f"semitones must be within [-{max_semitones}, +{max_semitones}]")
    stereo = _as_stereo_tensor(waveform)
    orig_len = int(stereo.size(-1))
    if abs(float(semitones)) < 1e-6:
        return SyncedAugmentationResult(waveform=stereo.clone(), key=key, caption=caption, semitones=0.0)
    ratio = 2.0 ** (float(semitones) / 12.0)
    stretched = _phase_vocoder_stretch(stereo, stretch_factor=ratio)
    shifted = _fft_resample(stretched, orig_len)
    peak = float(shifted.abs().max())
    if peak > 1.0:
        shifted = shifted / peak
    new_key = transpose_key_label(key, semitones)
    new_caption = _sync_key_in_caption(caption, semitones)
    return SyncedAugmentationResult(
        waveform=shifted,
        key=new_key,
        caption=new_caption,
        semitones=float(semitones),
        rate_factor=1.0,
    )


def time_stretch_with_bpm_sync(
    waveform,
    *,
    rate_factor: float,
    bpm: float | None = None,
    caption: str = "",
    rate: int = RATE,
    max_deviation: float = 0.05,
) -> SyncedAugmentationResult:
    """Time-stretch audio within ±5% while keeping pitch constant and syncing BPM metadata."""
    del rate
    if not math.isfinite(rate_factor) or not (1.0 - max_deviation - 1e-9 <= float(rate_factor) <= 1.0 + max_deviation + 1e-9):
        raise ConfigError(f"rate_factor must be within [{1.0 - max_deviation:.2f}, {1.0 + max_deviation:.2f}]")
    stereo = _as_stereo_tensor(waveform)
    # Faster tempo (rate_factor > 1) produces a shorter waveform (stretch_factor = 1 / rate_factor).
    stretched = _phase_vocoder_stretch(stereo, stretch_factor=1.0 / float(rate_factor))
    peak = float(stretched.abs().max())
    if peak > 1.0:
        stretched = stretched / peak
    new_bpm = round(float(bpm) * float(rate_factor), 2) if (bpm is not None and bpm > 0) else bpm
    new_caption = _sync_bpm_in_caption(caption, float(rate_factor))
    return SyncedAugmentationResult(
        waveform=stretched,
        bpm=new_bpm,
        caption=new_caption,
        semitones=0.0,
        rate_factor=float(rate_factor),
    )


def stem_dropout_augment(
    waveform,
    *,
    stems: dict[str, torch.Tensor] | None = None,
    separator=None,
    drop_prob: float = 0.25,
    allowed_stems: tuple[str, ...] = ("drums", "bass", "other", "vocals"),
    max_drop: int = 1,
    generator: torch.Generator | None = None,
    caption: str = "",
) -> SyncedAugmentationResult:
    """Drop up to ``max_drop`` stems using pre-separated stems or a separator hook (demucs/bs_roformer)."""
    if not (0.0 <= drop_prob <= 1.0) or max_drop < 0:
        raise ConfigError("Invalid drop_prob or max_drop for stem_dropout_augment")
    stereo = _as_stereo_tensor(waveform)
    resolved_stems = stems
    if resolved_stems is None and separator is not None:
        resolved_stems = separator(stereo)
    if not resolved_stems or max_drop == 0:
        return SyncedAugmentationResult(waveform=stereo.clone(), caption=caption, dropped_stems=())

    normalized = {str(name).strip().lower(): _as_stereo_tensor(tensor) for name, tensor in resolved_stems.items()}
    if len(normalized) < 2:
        return SyncedAugmentationResult(waveform=stereo.clone(), caption=caption, dropped_stems=())

    allowed = {name.strip().lower() for name in allowed_stems}
    candidates = [name for name in normalized if name in allowed]
    dropped: list[str] = []
    for name in candidates:
        if len(dropped) >= min(max_drop, len(normalized) - 1):
            break
        u = float(torch.rand((), generator=generator).item()) if generator is not None else float(torch.rand(()).item())
        if u < drop_prob:
            dropped.append(name)

    if not dropped:
        return SyncedAugmentationResult(waveform=stereo.clone(), caption=caption, dropped_stems=())

    kept = [tensor for name, tensor in normalized.items() if name not in dropped]
    min_len = min(int(t.size(-1)) for t in kept)
    mixed = sum(t[..., :min_len] for t in kept)
    peak = float(mixed.abs().max())
    if peak > 1.0:
        mixed = mixed / peak
    updated_caption = caption
    if updated_caption:
        suffix = ", ".join(f"no {stem}" for stem in dropped)
        updated_caption = f"{updated_caption}, {suffix}"
    return SyncedAugmentationResult(
        waveform=mixed,
        caption=updated_caption,
        dropped_stems=tuple(dropped),
    )


def _classify_caption_tag(token: str) -> str:
    lowered = token.strip().casefold()
    if ":" in lowered:
        prefix = lowered.split(":", 1)[0].strip()
        if prefix in ("genre", "style"):
            return "genre"
        if prefix in ("mood", "vibe", "emotion"):
            return "mood"
        if prefix in ("instrument", "instruments", "inst"):
            return "instrument"
    if lowered in _GENRE_KEYWORDS or any(f" {kw}" in f" {lowered}" for kw in _GENRE_KEYWORDS):
        return "genre"
    if lowered in _MOOD_KEYWORDS or any(f" {kw}" in f" {lowered}" for kw in _MOOD_KEYWORDS):
        return "mood"
    if lowered in _INSTRUMENT_KEYWORDS or any(f" {kw}" in f" {lowered}" for kw in _INSTRUMENT_KEYWORDS):
        return "instrument"
    return "other"


def structured_caption_dropout(
    caption: str,
    *,
    lyrics: str = "",
    drop_genre_prob: float = 0.2,
    drop_mood_prob: float = 0.2,
    drop_instrument_prob: float = 0.2,
    preserve_lyrics: bool = True,
    generator: torch.Generator | None = None,
) -> tuple[str, str]:
    """Independently drop genre, mood, and instrument caption tags while preserving lyrics."""
    for name, prob in (
        ("drop_genre_prob", drop_genre_prob),
        ("drop_mood_prob", drop_mood_prob),
        ("drop_instrument_prob", drop_instrument_prob),
    ):
        if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
            raise ConfigError(f"{name} must be in [0.0, 1.0]")

    def _draw() -> float:
        return float(torch.rand((), generator=generator).item()) if generator is not None else float(torch.rand(()).item())

    drop_flags = {
        "genre": _draw() < drop_genre_prob,
        "mood": _draw() < drop_mood_prob,
        "instrument": _draw() < drop_instrument_prob,
        "other": False,
    }
    raw_tokens = [tok.strip() for tok in str(caption or "").split(",") if tok.strip()]
    kept = [tok for tok in raw_tokens if not drop_flags[_classify_caption_tag(tok)]]
    out_caption = ", ".join(kept)
    out_lyrics = str(lyrics) if preserve_lyrics else ""
    return out_caption, out_lyrics


def compute_sample_quality_weight(
    waveform,
    *,
    lufs: float | None = None,
    peak: float | None = None,
    rms: np.ndarray | None = None,
    audiobox_pq: float | None = None,
    min_weight: float = 0.2,
    max_weight: float = 1.0,
    quarantine_threshold: float = 0.35,
) -> SampleQualityAssessment:
    """Score clip technical quality into sample_weight in [0.2, 1.0] and quarantine flag."""
    if not (0.0 < min_weight <= max_weight <= 1.0):
        raise ConfigError("min_weight and max_weight must satisfy 0 < min_weight <= max_weight <= 1.0")
    stereo = _as_stereo_tensor(waveform)
    samples_np = stereo.cpu().numpy()

    measured_lufs = float(integrated_lufs(samples_np)) if lufs is None else float(lufs)
    measured_peak = float(true_peak(samples_np)) if peak is None else float(peak)
    peak_db = 20.0 * math.log10(max(measured_peak, 1e-8))
    clipping_ratio = float(np.mean(np.abs(samples_np) >= 0.995))
    frame_rms = _activity(_frames(samples_np)) if rms is None else np.asarray(rms, dtype=np.float64)
    silence_ratio = float(np.mean(frame_rms < 1e-4)) if len(frame_rms) else 1.0

    reasons: list[str] = []
    # Loudness component: ideal training range around [-24, -6] LUFS.
    if not math.isfinite(measured_lufs) or measured_lufs < -45.0 or measured_lufs > -2.0:
        lufs_score = 0.0
        reasons.append("extreme_loudness")
    else:
        lufs_score = math.exp(-max(0.0, abs(measured_lufs + 14.0) - 4.0) / 10.0)

    # Peak & clipping component.
    if clipping_ratio > 0.01 or peak_db > 0.2:
        reasons.append("clipping")
    peak_score = max(0.0, 1.0 - min(1.0, clipping_ratio * 25.0)) * math.exp(-max(0.0, peak_db + 0.5) / 2.5)

    # Silence component.
    if silence_ratio > 0.45:
        reasons.append("excess_silence")
    silence_score = max(0.0, 1.0 - max(0.0, silence_ratio - 0.1) / 0.7)

    raw_score = 0.35 * lufs_score + 0.35 * peak_score + 0.30 * silence_score
    if audiobox_pq is not None:
        if not math.isfinite(audiobox_pq) or not (0.0 <= audiobox_pq <= 10.0):
            raise ConfigError("audiobox_pq must be finite and within [0, 10]")
        pq_norm = float(audiobox_pq) / 10.0
        if pq_norm < 0.35:
            reasons.append("low_audiobox_pq")
        raw_score = 0.65 * raw_score + 0.35 * pq_norm

    raw_score = max(0.0, min(1.0, raw_score))
    weight = min_weight + (max_weight - min_weight) * raw_score
    quarantine = bool(raw_score < quarantine_threshold or clipping_ratio > 0.05 or silence_ratio > 0.75 or not math.isfinite(measured_lufs))
    return SampleQualityAssessment(
        sample_weight=float(round(max(min_weight, min(max_weight, weight)), 6)),
        quarantine=quarantine,
        integrated_lufs=measured_lufs if math.isfinite(measured_lufs) else -160.0,
        true_peak_db=float(round(peak_db, 4)),
        clipping_ratio=float(round(clipping_ratio, 6)),
        silence_ratio=float(round(silence_ratio, 6)),
        audiobox_pq=audiobox_pq,
        reasons=tuple(dict.fromkeys(reasons)),
    )


class CurriculumOrderSampler(torch.utils.data.Sampler[int]):
    """Adaptive curriculum sampler progressing from clean short clips to full complex tracks."""

    def __init__(
        self,
        samples: list[dict[str, object]],
        *,
        progress: float = 0.0,
        exclude_quarantined: bool = True,
        seed: int = 0,
    ):
        if not samples:
            raise ConfigError("CurriculumOrderSampler requires at least one sample")
        self.samples = list(samples)
        self.exclude_quarantined = bool(exclude_quarantined)
        self.seed = int(seed)
        self._progress = 0.0
        self.set_progress(progress)

    def set_progress(self, progress: float) -> None:
        if not math.isfinite(progress) or not (0.0 <= progress <= 1.0):
            raise ConfigError("Curriculum progress must be within [0.0, 1.0]")
        self._progress = float(progress)

    def _difficulty(self, sample: dict[str, object]) -> float:
        duration = float(sample.get("duration_seconds", 16.0) or 16.0)
        weight = float(sample.get("sample_weight", 1.0) or 1.0)
        complexity = float(sample.get("complexity", 0.5) or 0.5)
        dur_norm = min(1.0, max(0.0, duration / 60.0))
        quality_penalty = 1.0 - min(1.0, max(0.0, weight))
        return 0.45 * dur_norm + 0.35 * quality_penalty + 0.20 * min(1.0, max(0.0, complexity))

    @staticmethod
    def _parse_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("", "0", "false", "no", "off", "n"):
                return False
            if text in ("1", "true", "yes", "on", "y"):
                return True
            raise ConfigError(f"Invalid quarantine boolean value: {value!r}")
        return bool(value)

    def active_indices(self, progress: float | None = None) -> list[int]:
        prog = self._progress if progress is None else float(progress)
        if not math.isfinite(prog) or not (0.0 <= prog <= 1.0):
            raise ConfigError("Curriculum progress must be within [0.0, 1.0]")
        eligible = [
            idx for idx, item in enumerate(self.samples)
            if not (self.exclude_quarantined and self._parse_bool(item.get("quarantine", False)))
        ]
        if not eligible:
            raise ConfigError("All samples are quarantined; no eligible samples remain for curriculum sampling")
        ranked = sorted(eligible, key=lambda idx: (self._difficulty(self.samples[idx]), idx))
        if prog < 0.35:
            # Stage 1: cleanest & shortest bar-aligned clips (top 40% easiest, at least 1).
            cap = max(1, int(math.ceil(len(ranked) * 0.4)))
            return ranked[:cap]
        if prog < 0.70:
            # Stage 2: expand to 75% of catalog, easy-first ordering.
            cap = max(1, int(math.ceil(len(ranked) * 0.75)))
            return ranked[:cap]
        # Stage 3: full eligible catalog including complex long tracks.
        return ranked

    def __iter__(self):
        return iter(self.active_indices())

    def __len__(self) -> int:
        return len(self.active_indices())
