from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any


SUPPORTED_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg"}
_INTERNAL_RUN_AUDIO_DIRS = {"lada-audio", "audio-preparation"}


def inspect_audio(
    path: str | Path,
    *,
    minimum_seconds: float = 0.25,
    minimum_rms: float = 1e-5,
    maximum_peak: float = 1.0,
    verifiable_mir_enabled: bool = False,
    max_true_peak_dbtp: float = -1.0,
    min_phase_corr: float = -0.2,
    target_lufs: float = -14.0,
    max_vocal_per: float = 0.35,
    vocal_per_provenance: str = "asr_transcript",
    lyrics: str = "",
    vocal_transcript: str | None = None,
) -> dict[str, Any]:
    source = Path(path)
    if source.suffix.lower() != ".wav":
        import soundfile

        samples, sample_rate = soundfile.read(str(source), always_2d=True, dtype="float32")
        frames, channels = samples.shape
        width = 0
        raw = b""
    else:
        try:
            with wave.open(str(source), "rb") as handle:
                channels = handle.getnchannels()
                sample_rate = handle.getframerate()
                frames = handle.getnframes()
                width = handle.getsampwidth()
                raw = handle.readframes(frames)
        except wave.Error:
            try:
                import soundfile
            except ImportError as exc:
                raise ValueError("WAV encoding requires the soundfile package for validation") from exc
            samples, sample_rate = soundfile.read(str(source), always_2d=True, dtype="float32")
            frames, channels = samples.shape
            width = 0
            raw = b""
    duration = frames / sample_rate if sample_rate else 0.0
    peak = rms = 0.0
    non_finite_samples = False
    if width == 0:
        import numpy as np

        values = np.asarray(samples, dtype=np.float64)
        if values.size and not bool(np.isfinite(values).all()):
            peak = rms = None
            non_finite_samples = True
        elif values.size:
            peak = float(np.abs(values).max())
            rms = float(math.sqrt(float((values * values).mean())))
    elif width in {1, 2, 3, 4} and raw:
        if len(raw) % width:
            raise ValueError("WAV PCM data ends with an incomplete sample")
        scale = 1 << (8 * width - 1)
        if width == 1:
            values = (sample - 128 for sample in raw)
        else:
            modulus = scale * 2

            def signed_values():
                for offset in range(0, len(raw), width):
                    sample = int.from_bytes(raw[offset : offset + width], "little")
                    yield sample - modulus if sample >= scale else sample

            values = signed_values()
        peak_value = 0
        total_squared = 0
        count = 0
        for value in values:
            peak_value = max(peak_value, abs(value))
            total_squared += value * value
            count += 1
        if count:
            peak = peak_value / scale
            rms = math.sqrt(total_squared / count) / scale
    issues = []
    if non_finite_samples:
        issues.append("audio contains non-finite samples")
    if channels not in {1, 2}:
        issues.append(f"unsupported channel count: {channels}")
    if sample_rate < 16000:
        issues.append(f"sample rate too low: {sample_rate}")
    if duration < minimum_seconds:
        issues.append(f"audio too short: {duration:.3f}s")
    if rms is not None and rms < minimum_rms:
        issues.append("audio is silent")
    if peak is not None and peak > maximum_peak:
        issues.append("audio exceeds normalized range")
    mir_payload: dict[str, Any] | None = None
    vocal_per_payload: dict[str, Any] | None = None
    if verifiable_mir_enabled and not non_finite_samples and frames > 0 and channels in {1, 2} and sample_rate >= 16000:
        import soundfile
        from arrietty.training.verifiable_rewards import (
            MirTargetConstraints,
            compute_vocal_per,
            score_graded_mir,
        )

        mir_samples = samples if width == 0 else soundfile.read(str(source), always_2d=True, dtype="float32")[0]
        clamped_min_phase = max(-1.0, min(1.0, float(min_phase_corr)))
        mir_constraints = MirTargetConstraints(
            target_lufs=float(target_lufs),
            max_true_peak_dbtp=float(max_true_peak_dbtp),
            min_stereo_phase_corr=clamped_min_phase,
            max_stereo_phase_corr=max(0.995, clamped_min_phase),
        )
        mir_res = score_graded_mir(mir_samples, sample_rate=sample_rate, constraints=mir_constraints)
        mir_payload = mir_res.to_dict()
        tp_dbtp = float(mir_res.deterministic_metrics["true_peak_dbtp"])
        phase_corr = float(mir_res.deterministic_metrics["stereo_phase_corr"])
        clip_ratio = float(mir_res.deterministic_metrics["clip_ratio"])
        if tp_dbtp > max_true_peak_dbtp:
            issues.append(
                f"true peak {tp_dbtp:.2f} dBTP exceeds maximum {max_true_peak_dbtp:.2f} dBTP"
            )
        if channels == 2 and phase_corr < min_phase_corr:
            issues.append(
                f"stereo phase correlation {phase_corr:.3f} below minimum {min_phase_corr:.3f}"
            )
        if clip_ratio > 0.005:
            issues.append(f"clipping ratio {clip_ratio:.4f} exceeds 0.0050")
        if lyrics and lyrics.strip() and vocal_transcript is not None:
            per_res = compute_vocal_per(
                lyrics,
                vocal_transcript,
                provenance=vocal_per_provenance,
                require_independent_asr=(vocal_per_provenance == "asr_transcript"),
            )
            vocal_per_payload = per_res.to_dict()
            if per_res.per > max_vocal_per:
                issues.append(f"vocal PER {per_res.per:.3f} exceeds maximum {max_vocal_per:.3f}")
    result = {
        "path": str(source.resolve()), "ok": not issues, "issues": issues,
        "sample_rate": sample_rate, "channels": channels, "duration_seconds": round(duration, 4),
        "peak": round(peak, 6) if peak is not None else None,
        "rms": round(rms, 6) if rms is not None else None,
    }
    if mir_payload is not None:
        result["verifiable_mir"] = mir_payload
    if vocal_per_payload is not None:
        result["vocal_per"] = vocal_per_payload
    return result


def inspect_wav(path: str | Path, *, minimum_seconds: float = 0.25) -> dict[str, Any]:
    return inspect_audio(path, minimum_seconds=minimum_seconds)


def inspect_audio_tree(root: str | Path, *, minimum_seconds: float = 0.25) -> dict[str, Any]:
    source = Path(root)
    reports = [inspect_audio(path, minimum_seconds=minimum_seconds) for path in source.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES]
    return {"root": str(source.resolve()), "ok": bool(reports) and all(item["ok"] for item in reports), "audio": reports}


def _is_internal_run_audio_path(path: Path, run_root: Path | None) -> bool:
    if run_root is None:
        return False
    try:
        relative = path.resolve().relative_to(run_root)
    except (OSError, ValueError):
        return False
    return bool(relative.parts) and relative.parts[0] in _INTERNAL_RUN_AUDIO_DIRS


def inspect_audio_paths(
    paths: list[Path],
    *,
    minimum_seconds: float = 0.25,
    minimum_rms: float = 1e-5,
    maximum_peak: float = 1.0,
    run_root: str | Path | None = None,
    verifiable_mir_enabled: bool = False,
    max_true_peak_dbtp: float = -1.0,
    min_phase_corr: float = -0.2,
    target_lufs: float = -14.0,
    max_vocal_per: float = 0.35,
    vocal_per_provenance: str = "asr_transcript",
    lyrics: str = "",
    vocal_transcript: str | None = None,
) -> dict[str, Any]:
    candidates: set[Path] = set()
    resolved_run_root = Path(run_root).resolve() if run_root is not None else None
    for path in paths:
        if _is_internal_run_audio_path(path, resolved_run_root):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES:
            candidates.add(path.resolve())
        elif path.is_dir():
            candidates.update(
                item.resolve()
                for item in path.rglob("*")
                if item.is_file()
                and item.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES
                and not _is_internal_run_audio_path(item, resolved_run_root)
            )
    extra_mir_kwargs: dict[str, Any] = {}
    if verifiable_mir_enabled:
        extra_mir_kwargs = {
            "verifiable_mir_enabled": True,
            "max_true_peak_dbtp": max_true_peak_dbtp,
            "min_phase_corr": min_phase_corr,
            "target_lufs": target_lufs,
            "max_vocal_per": max_vocal_per,
            "vocal_per_provenance": vocal_per_provenance,
            "lyrics": lyrics,
            "vocal_transcript": vocal_transcript,
        }
    reports = [
        inspect_audio(
            path,
            minimum_seconds=minimum_seconds,
            minimum_rms=minimum_rms,
            maximum_peak=maximum_peak,
            **extra_mir_kwargs,
        )
        for path in sorted(candidates)
    ]
    # Runtime output directories may contain intermediate stems alongside the
    # final mix. A deliberately instrumental generation can have a silent vocal
    # stem while still producing a valid, non-silent deliverable.
    return {"roots": [str(path.resolve()) for path in paths], "ok": any(item["ok"] for item in reports), "audio": reports}
