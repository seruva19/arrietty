"""Offline Subtractive Training dataset builder for (full_mix, mix_minus_stem, delta_caption) pairs.

Enforces three pre-training invariants before emitting audio-conditioned layering pairs:
1. Backend audio-conditioning capability check (rejects symbolic, non-trainable, or unconditioned backends).
2. Stem-energy & backing-energy threshold (rejects silent/near-silent target stems or empty backing mixes).
3. Stem-leakage & superposition guard (rejects cross-stem bleed via bounded-lag normalized correlation and
   verifies linear mix reconstruction when an explicit full_mix is supplied alongside stems).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import soundfile as sf

from arrietty.backend_manifest import BACKEND_MANIFESTS
from arrietty.data.structured_captions import (
    StructuredCaption,
    StructuredCaptionError,
    render_structured_caption,
)


class SubtractivePairError(ValueError):
    """Raised when subtractive pair configuration, backend capability, or audio inputs are invalid."""


_STEM_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# Audio-conditioning columns recognized across Arrietty backend dataset contracts.
_AUDIO_CONDITION_COLUMNS: tuple[str, ...] = (
    "source_audio_path",
    "audio_condition_path",
    "init_audio_path",
    "condition_audio_path",
    "reference_audio_path",
    "vocal_audio_path",
    "vocal_path",
    "melody_path",
)

# Trainable backends supporting audio-conditioned + text/delta-caption generation or stem layering.
_EXPLICIT_AUDIO_CONDITIONED_TEXT_BACKENDS: Mapping[str, tuple[str, str]] = {
    "acestep": ("source_audio_path", "caption"),
    "acemusic_flash": ("source_audio_path", "caption"),
    "audiox": ("audio_condition_path", "caption"),
    "ezaudio": ("source_audio_path", "caption"),
    "melodyflow": ("source_audio_path", "caption"),
    "musicgen_stem": ("source_audio_path", "caption"),
    "stage": ("source_audio_path", "caption"),
    "open_qwen_music": ("source_audio_path", "caption"),
    "openbeats1": ("source_audio_path", "caption"),
    "audio_omni": ("source_audio_path", "caption"),
    "mulacover": ("source_audio_path", "caption"),
    "coco_mulla": ("source_audio_path", "caption"),
    "jasco": ("source_audio_path", "caption"),
    "musecontrollite": ("source_audio_path", "caption"),
    "versband": ("vocal_audio_path", "caption"),
    "llambada": ("vocal_path", "caption"),
    "songecho": ("source_audio_path", "caption"),
}

_EXCLUDED_TASK_GROUPS: frozenset[str] = frozenset(
    {
        "MIDI & Symbolic Music",
        "Audio Processing & Stems",
    }
)


def _require_non_bool_float(value: Any, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise SubtractivePairError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise SubtractivePairError(f"{name} must be finite")
    return out


@dataclass(frozen=True, slots=True)
class SubtractiveBackendCapability:
    backend: str
    target_audio_column: str = "audio_path"
    condition_audio_column: str = "source_audio_path"
    caption_column: str = "caption"


def resolve_subtractive_backend_capability(backend: str) -> SubtractiveBackendCapability:
    """Validate that ``backend`` supports trainable audio-conditioned + delta-caption pairs."""
    if not isinstance(backend, str) or not backend.strip():
        raise SubtractivePairError("backend must be a non-empty string")
    backend_id = backend.strip()
    manifest = BACKEND_MANIFESTS.get(backend_id)
    if manifest is None:
        raise SubtractivePairError(f"Unknown backend for subtractive training: {backend_id!r}")

    from arrietty.model_backends.registry import get_backend_module

    module = get_backend_module(backend_id)
    if not bool(getattr(module, "TRAINING_SUPPORTED", True)):
        raise SubtractivePairError(
            f"Backend {backend_id!r} does not support training and cannot consume subtractive pairs"
        )
    if bool(getattr(module, "SYMBOLIC_DATA_ONLY", False)):
        raise SubtractivePairError(
            f"Backend {backend_id!r} is symbolic/MIDI-only and does not support audio-conditioned subtractive pairs"
        )

    task_group = str(manifest.card.get("task", {}).get("group", ""))
    if task_group in _EXCLUDED_TASK_GROUPS:
        raise SubtractivePairError(
            f"Backend {backend_id!r} belongs to task group {task_group!r}, not audio-conditioned generation"
        )
    if manifest.config_spec is not None and manifest.config_spec.section == "music_captioning":
        raise SubtractivePairError(
            f"Backend {backend_id!r} is an audio-captioning backend, not an audio-conditioned audio generator"
        )

    if backend_id in _EXPLICIT_AUDIO_CONDITIONED_TEXT_BACKENDS:
        cond_col, cap_col = _EXPLICIT_AUDIO_CONDITIONED_TEXT_BACKENDS[backend_id]
        return SubtractiveBackendCapability(
            backend=backend_id,
            target_audio_column="audio_path",
            condition_audio_column=cond_col,
            caption_column=cap_col,
        )

    dataset_card = manifest.card.get("dataset")
    if isinstance(dataset_card, Mapping):
        req = tuple(str(c) for c in dataset_card.get("required_columns", ()))
        opt = tuple(str(c) for c in dataset_card.get("optional_columns", ()))
        all_cols = set(req) | set(opt)
        cond_col = next((col for col in _AUDIO_CONDITION_COLUMNS if col in all_cols), None)
        has_caption = "caption" in all_cols or "prompt" in all_cols
        if cond_col is not None and has_caption:
            cap_col = "caption" if "caption" in all_cols else "prompt"
            return SubtractiveBackendCapability(
                backend=backend_id,
                target_audio_column="audio_path",
                condition_audio_column=cond_col,
                caption_column=cap_col,
            )

    raise SubtractivePairError(
        f"Backend {backend_id!r} does not declare audio-conditioning + caption support required for subtractive pairs"
    )


def supports_subtractive_audio_conditioning(backend: str) -> bool:
    """Return True iff ``backend`` can train on (full_mix, mix_minus_stem, delta_caption) pairs."""
    try:
        resolve_subtractive_backend_capability(backend)
    except SubtractivePairError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class SubtractiveTrackInput:
    track_id: str
    stems: Mapping[str, Path | str]
    full_mix: Path | str | None = None
    base_caption: str = ""
    stem_descriptions: Mapping[str, str] = field(default_factory=dict)
    structured_caption: StructuredCaption | Mapping[str, Any] | None = None
    target_stems: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, str) or not self.track_id.strip():
            raise SubtractivePairError("track_id must be a non-empty string")
        cleaned_id = _STEM_ID_RE.sub("_", self.track_id.strip()).strip("_")
        if not cleaned_id:
            raise SubtractivePairError(f"track_id {self.track_id!r} contains no valid identifier characters")
        object.__setattr__(self, "track_id", cleaned_id)

        if not isinstance(self.stems, Mapping) or not self.stems:
            raise SubtractivePairError(f"Track {cleaned_id!r}: stems must be a non-empty mapping")
        norm_stems: dict[str, Path] = {}
        for raw_name, raw_path in sorted(self.stems.items(), key=lambda kv: str(kv[0]).casefold()):
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise SubtractivePairError(f"Track {cleaned_id!r}: stem names must be non-empty strings")
            stem_key = _STEM_ID_RE.sub("_", raw_name.strip().lower()).strip("_")
            if not stem_key:
                raise SubtractivePairError(f"Track {cleaned_id!r}: invalid stem name {raw_name!r}")
            if stem_key in norm_stems:
                raise SubtractivePairError(
                    f"Track {cleaned_id!r}: duplicate normalized stem key {stem_key!r} (from {raw_name!r})"
                )
            if not isinstance(raw_path, (Path, str)) or not str(raw_path).strip():
                raise SubtractivePairError(f"Track {cleaned_id!r}: stem {stem_key!r} path is empty")
            norm_stems[stem_key] = Path(raw_path)

        if self.full_mix is None and len(norm_stems) < 2:
            raise SubtractivePairError(
                f"Track {cleaned_id!r}: at least 2 stems are required when full_mix is not provided"
            )
        object.__setattr__(self, "stems", norm_stems)
        if self.full_mix is not None:
            if not isinstance(self.full_mix, (Path, str)) or not str(self.full_mix).strip():
                raise SubtractivePairError(f"Track {cleaned_id!r}: full_mix must be a valid path or None")
            object.__setattr__(self, "full_mix", Path(self.full_mix))

        if not isinstance(self.base_caption, str):
            raise SubtractivePairError("base_caption must be a string")
        object.__setattr__(self, "base_caption", " ".join(self.base_caption.split()))

        if not isinstance(self.stem_descriptions, Mapping):
            raise SubtractivePairError("stem_descriptions must be a mapping")
        norm_desc: dict[str, str] = {}
        for k, v in self.stem_descriptions.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise SubtractivePairError("stem_descriptions keys and values must be strings")
            sk = _STEM_ID_RE.sub("_", k.strip().lower()).strip("_")
            sv = " ".join(v.split())
            if sk and sv:
                norm_desc[sk] = sv
        object.__setattr__(self, "stem_descriptions", norm_desc)

        if self.target_stems is not None:
            if not isinstance(self.target_stems, Sequence) or isinstance(
                self.target_stems, (str, bytes, bytearray)
            ):
                raise SubtractivePairError("target_stems must be a sequence of stem names")
            targets: list[str] = []
            for name in self.target_stems:
                if not isinstance(name, str) or not name.strip():
                    raise SubtractivePairError("target_stems entries must be non-empty strings")
                sk = _STEM_ID_RE.sub("_", name.strip().lower()).strip("_")
                if sk not in norm_stems:
                    raise SubtractivePairError(
                        f"Track {cleaned_id!r}: target stem {sk!r} is not present in stems"
                    )
                if sk not in targets:
                    targets.append(sk)
            if not targets:
                raise SubtractivePairError(f"Track {cleaned_id!r}: target_stems resolved to empty")
            object.__setattr__(self, "target_stems", tuple(targets))


@dataclass(frozen=True, slots=True)
class SubtractiveGuardConfig:
    min_stem_rms_db: float = -45.0
    min_backing_rms_db: float = -55.0
    min_stem_energy_ratio: float = 0.01
    max_leakage_correlation: float = 0.25
    max_leakage_lag_ms: float = 2.0
    max_residual_error_ratio: float = 0.05
    max_caption_tokens: int = 128

    def __post_init__(self) -> None:
        stem_db = _require_non_bool_float(self.min_stem_rms_db, "min_stem_rms_db")
        back_db = _require_non_bool_float(self.min_backing_rms_db, "min_backing_rms_db")
        ratio = _require_non_bool_float(self.min_stem_energy_ratio, "min_stem_energy_ratio")
        corr = _require_non_bool_float(self.max_leakage_correlation, "max_leakage_correlation")
        lag_ms = _require_non_bool_float(self.max_leakage_lag_ms, "max_leakage_lag_ms")
        resid = _require_non_bool_float(self.max_residual_error_ratio, "max_residual_error_ratio")
        if stem_db > 0.0 or back_db > 0.0:
            raise SubtractivePairError("RMS dBFS thresholds must be <= 0.0")
        if not (0.0 <= ratio < 1.0):
            raise SubtractivePairError("min_stem_energy_ratio must be in [0.0, 1.0)")
        if not (0.0 < corr <= 1.0):
            raise SubtractivePairError("max_leakage_correlation must be in (0.0, 1.0]")
        if not (0.0 <= lag_ms <= 50.0):
            raise SubtractivePairError("max_leakage_lag_ms must be in [0.0, 50.0]")
        if not (0.0 <= resid <= 1.0):
            raise SubtractivePairError("max_residual_error_ratio must be in [0.0, 1.0]")
        if type(self.max_caption_tokens) is not int or self.max_caption_tokens < 4:
            raise SubtractivePairError("max_caption_tokens must be an integer >= 4")


@dataclass(frozen=True, slots=True)
class SubtractivePairRecord:
    pair_id: str
    track_id: str
    removed_stem: str
    full_mix_path: Path
    mix_minus_stem_path: Path
    delta_caption: str
    caption_truncated: bool
    caption_warnings: tuple[str, ...]
    sample_rate_hz: int
    channels: int
    duration_sec: float
    stem_rms_db: float
    backing_rms_db: float
    stem_energy_ratio: float
    leakage_correlation: float
    residual_error_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "track_id": self.track_id,
            "removed_stem": self.removed_stem,
            "full_mix_path": str(self.full_mix_path),
            "mix_minus_stem_path": str(self.mix_minus_stem_path),
            "delta_caption": self.delta_caption,
            "caption_truncated": self.caption_truncated,
            "caption_warnings": list(self.caption_warnings),
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "duration_sec": round(self.duration_sec, 6),
            "stem_rms_db": round(self.stem_rms_db, 4),
            "backing_rms_db": round(self.backing_rms_db, 4),
            "stem_energy_ratio": round(self.stem_energy_ratio, 6),
            "leakage_correlation": round(self.leakage_correlation, 6),
            "residual_error_ratio": round(self.residual_error_ratio, 6),
        }


@dataclass(frozen=True, slots=True)
class SubtractiveRejection:
    track_id: str
    removed_stem: str
    reason_code: str
    detail: str
    metrics: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "removed_stem": self.removed_stem,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class SubtractiveBuildReport:
    backend: str
    capability: SubtractiveBackendCapability
    output_dir: Path
    manifest_csv: Path
    pairs: tuple[SubtractivePairRecord, ...]
    rejections: tuple[SubtractiveRejection, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "target_audio_column": self.capability.target_audio_column,
            "condition_audio_column": self.capability.condition_audio_column,
            "caption_column": self.capability.caption_column,
            "output_dir": str(self.output_dir),
            "manifest_csv": str(self.manifest_csv),
            "accepted_count": len(self.pairs),
            "rejected_count": len(self.rejections),
            "pairs": [p.to_dict() for p in self.pairs],
            "rejections": [r.to_dict() for r in self.rejections],
        }


def _read_verified_audio(path: Path, label: str) -> tuple[np.ndarray, int]:
    if not path.is_file():
        raise SubtractivePairError(f"{label} audio file does not exist: {path}")
    try:
        wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise SubtractivePairError(f"Failed to read {label} audio {path}: {exc}") from exc
    if wave.shape[0] < 1 or rate < 1:
        raise SubtractivePairError(f"{label} audio is empty: {path}")
    if wave.shape[1] not in (1, 2):
        raise SubtractivePairError(f"{label} audio must have 1 or 2 channels (got {wave.shape[1]}): {path}")
    if not np.isfinite(wave).all():
        raise SubtractivePairError(f"{label} audio contains non-finite samples: {path}")
    return wave, int(rate)


def _align_channels(arrays: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    target_channels = max(arr.shape[1] for arr in arrays.values())
    aligned: dict[str, np.ndarray] = {}
    for key, arr in arrays.items():
        if arr.shape[1] == target_channels:
            aligned[key] = arr
        elif arr.shape[1] == 1 and target_channels == 2:
            aligned[key] = np.repeat(arr, 2, axis=1)
        else:
            raise SubtractivePairError(f"Cannot reconcile channel count for {key}")
    return aligned, target_channels


def _rms_db(wave: np.ndarray) -> float:
    mean_sq = float(np.mean(np.square(wave, dtype=np.float64)))
    if mean_sq <= 1e-24:
        return -120.0
    return float(10.0 * math.log10(mean_sq))


def _max_lagged_1d_corr(s: np.ndarray, b: np.ndarray, max_lag: int) -> float:
    s_centered = s - np.mean(s)
    b_centered = b - np.mean(b)
    if float(np.dot(s_centered, s_centered)) <= 1e-20 or float(np.dot(b_centered, b_centered)) <= 1e-20:
        return 0.0
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            s_view, b_view = s_centered, b_centered
        elif lag > 0:
            s_view, b_view = s_centered[:-lag], b_centered[lag:]
        else:
            s_view, b_view = s_centered[-lag:], b_centered[:lag]
        if len(s_view) < 2:
            continue
        denom = math.sqrt(float(np.dot(s_view, s_view)) * float(np.dot(b_view, b_view)))
        if denom <= 1e-20:
            continue
        corr = abs(float(np.dot(s_view, b_view)) / denom)
        if corr > best:
            best = corr
    return min(1.0, best)


def compute_max_lagged_leakage_correlation(
    stem: np.ndarray,
    backing: np.ndarray,
    *,
    sample_rate_hz: int,
    max_lag_ms: float = 2.0,
) -> float:
    """Return max_{|lag| <= max_lag} |corr(stem, shift(backing, lag))| across channels and mono fold."""
    num_frames = int(stem.shape[0])
    num_channels = int(stem.shape[1]) if stem.ndim == 2 else 1
    max_lag = min(int(round(sample_rate_hz * max_lag_ms / 1000.0)), max(0, num_frames // 4))
    best = 0.0
    if stem.ndim == 1:
        return _max_lagged_1d_corr(stem.astype(np.float64), backing.astype(np.float64), max_lag)
    for ch in range(num_channels):
        corr_ch = _max_lagged_1d_corr(
            stem[:, ch].astype(np.float64), backing[:, ch].astype(np.float64), max_lag
        )
        if corr_ch > best:
            best = corr_ch
    if num_channels > 1:
        corr_mono = _max_lagged_1d_corr(
            np.mean(stem, axis=1, dtype=np.float64),
            np.mean(backing, axis=1, dtype=np.float64),
            max_lag,
        )
        if corr_mono > best:
            best = corr_mono
    return min(1.0, best)


def render_delta_caption(
    stem_name: str,
    *,
    stem_description: str | None = None,
    base_caption: str = "",
    structured_caption: StructuredCaption | Mapping[str, Any] | None = None,
    max_tokens: int = 128,
    tokenizer_fn: Callable[[str], Sequence[Any] | int] | None = None,
) -> tuple[str, bool, tuple[str, ...]]:
    """Deterministically render the subtractive delta instruction with token-budget enforcement."""
    if not isinstance(stem_name, str) or not stem_name.strip():
        raise SubtractivePairError("stem_name must be a non-empty string")
    clean_stem = " ".join(stem_name.replace("_", " ").split())
    clean_desc = " ".join((stem_description or "").split())
    clean_base = " ".join((base_caption or "").split())

    subject = f"{clean_desc} ({clean_stem})" if clean_desc else clean_stem
    delta_summary = (
        f"Add {subject} to the backing mix ({clean_base})"
        if clean_base
        else f"Add {subject} to the backing mix"
    )

    if structured_caption is not None:
        try:
            base_scap = (
                structured_caption
                if isinstance(structured_caption, StructuredCaption)
                else StructuredCaption.from_dict(structured_caption)
            )
            merged_dict = base_scap.to_dict()
            global_dict = dict(merged_dict["global"])
            existing_summary = global_dict.get("summary") or ""
            global_dict["summary"] = (
                f"{delta_summary}. {existing_summary}".strip() if existing_summary else delta_summary
            )
            extra = dict(global_dict.get("extra_attributes") or {})
            extra["subtractive_target_stem"] = clean_stem
            global_dict["extra_attributes"] = extra
            merged_dict["global"] = global_dict
            rendered = render_structured_caption(
                merged_dict, max_tokens=max_tokens, tokenizer_fn=tokenizer_fn
            )
        except StructuredCaptionError as exc:
            raise SubtractivePairError(f"Invalid structured_caption for delta prompt: {exc}") from exc
        return rendered.prompt, rendered.truncated, rendered.warnings

    rendered = render_structured_caption(
        {"global": {"summary": delta_summary}},
        max_tokens=max_tokens,
        tokenizer_fn=tokenizer_fn,
    )
    return rendered.prompt, rendered.truncated, rendered.warnings


def build_subtractive_pairs(
    tracks: Sequence[SubtractiveTrackInput],
    *,
    output_dir: Path | str,
    backend: str,
    guards: SubtractiveGuardConfig | None = None,
    strict: bool = False,
    audio_subtype: str = "FLOAT",
    tokenizer_fn: Callable[[str], Sequence[Any] | int] | None = None,
) -> SubtractiveBuildReport:
    """Build offline (full_mix, mix_minus_stem, delta_caption) pairs and manifest.csv."""
    if type(strict) is not bool:
        raise SubtractivePairError("strict must be a boolean")
    if audio_subtype not in {"FLOAT", "PCM_16", "PCM_24"}:
        raise SubtractivePairError("audio_subtype must be one of FLOAT, PCM_16, PCM_24")
    if not isinstance(tracks, Sequence) or isinstance(tracks, (str, bytes, bytearray)) or not tracks:
        raise SubtractivePairError("tracks must be a non-empty sequence of SubtractiveTrackInput")
    for item in tracks:
        if not isinstance(item, SubtractiveTrackInput):
            raise SubtractivePairError("All entries in tracks must be SubtractiveTrackInput instances")

    capability = resolve_subtractive_backend_capability(backend)
    cfg = guards or SubtractiveGuardConfig()

    # Validate track_id, pair_id, and output WAV filename uniqueness upfront before creating directories.
    precheck_track_ids: set[str] = set()
    precheck_pair_ids: set[str] = set()
    precheck_wav_names: set[str] = set()
    for track in tracks:
        if track.track_id in precheck_track_ids:
            raise SubtractivePairError(f"Duplicate track_id in subtractive build: {track.track_id!r}")
        precheck_track_ids.add(track.track_id)
        planned_stems = (
            track.target_stems if track.target_stems is not None else tuple(sorted(track.stems.keys()))
        )
        for stem_name in planned_stems:
            pair_id = f"{track.track_id}__add_{stem_name}"
            full_name = f"{pair_id}__full_mix.wav"
            minus_name = f"{pair_id}__mix_minus_{stem_name}.wav"
            if (
                pair_id in precheck_pair_ids
                or full_name in precheck_wav_names
                or minus_name in precheck_wav_names
            ):
                raise SubtractivePairError(
                    f"Colliding subtractive pair identifier or output filename across tracks: {pair_id!r}"
                )
            precheck_pair_ids.add(pair_id)
            precheck_wav_names.add(full_name)
            precheck_wav_names.add(minus_name)

    out_root = Path(output_dir).resolve()
    audio_dir = out_root / "pairs"
    audio_dir.mkdir(parents=True, exist_ok=True)

    accepted: list[SubtractivePairRecord] = []
    rejections: list[SubtractiveRejection] = []

    for track in tracks:

        raw_arrays: dict[str, np.ndarray] = {}
        sample_rate: int | None = None
        frame_count: int | None = None

        for stem_name, stem_path in track.stems.items():
            wave, rate = _read_verified_audio(stem_path, f"track {track.track_id} stem {stem_name}")
            if sample_rate is None:
                sample_rate = rate
                frame_count = wave.shape[0]
            elif rate != sample_rate:
                raise SubtractivePairError(
                    f"Track {track.track_id!r}: stem {stem_name!r} sample rate {rate} != {sample_rate}"
                )
            elif wave.shape[0] != frame_count:
                raise SubtractivePairError(
                    f"Track {track.track_id!r}: stem {stem_name!r} frame count {wave.shape[0]} != {frame_count}"
                )
            raw_arrays[stem_name] = wave

        assert sample_rate is not None and frame_count is not None
        explicit_mix: np.ndarray | None = None
        if track.full_mix is not None:
            mix_wave, mix_rate = _read_verified_audio(
                track.full_mix, f"track {track.track_id} full_mix"
            )
            if mix_rate != sample_rate:
                raise SubtractivePairError(
                    f"Track {track.track_id!r}: full_mix sample rate {mix_rate} != {sample_rate}"
                )
            if mix_wave.shape[0] != frame_count:
                raise SubtractivePairError(
                    f"Track {track.track_id!r}: full_mix frame count {mix_wave.shape[0]} != {frame_count}"
                )
            raw_arrays["__full_mix__"] = mix_wave

        aligned, channels = _align_channels(raw_arrays)
        if "__full_mix__" in aligned:
            explicit_mix = aligned.pop("__full_mix__")

        stem_sum = np.zeros((frame_count, channels), dtype=np.float32)
        for arr in aligned.values():
            stem_sum = stem_sum + arr

        full_mix_wave = explicit_mix if explicit_mix is not None else stem_sum
        candidate_stems = (
            track.target_stems if track.target_stems is not None else tuple(sorted(aligned.keys()))
        )
        raw_backing_peaks: list[float] = []
        for stem_name in candidate_stems:
            if explicit_mix is not None and len(aligned) == 1:
                raw_back = full_mix_wave - aligned[stem_name]
            else:
                raw_back = np.zeros_like(full_mix_wave)
                for other_name, other_wave in aligned.items():
                    if other_name != stem_name:
                        raw_back = raw_back + other_wave
            raw_backing_peaks.append(float(np.max(np.abs(raw_back))))

        # Uniform linear headroom scaling across full_mix, stems, and derived backings prevents clipping
        # while strictly preserving mix == backing + stem.
        peak = max(
            float(np.max(np.abs(full_mix_wave))),
            max(float(np.max(np.abs(arr))) for arr in aligned.values()),
            max(raw_backing_peaks, default=0.0),
        )
        gain = min(1.0, 0.98 / peak) if peak > 0.98 else 1.0
        if gain < 1.0:
            full_mix_wave = (full_mix_wave * gain).astype(np.float32)
            stem_sum = (stem_sum * gain).astype(np.float32)
            aligned = {k: (v * gain).astype(np.float32) for k, v in aligned.items()}

        mix_energy = float(np.sum(np.square(full_mix_wave, dtype=np.float64)))
        duration_sec = frame_count / sample_rate

        for stem_name in candidate_stems:
            stem_wave = aligned[stem_name]
            if explicit_mix is not None and len(aligned) == 1:
                backing_wave = (full_mix_wave - stem_wave).astype(np.float32)
            else:
                backing_wave = np.zeros_like(full_mix_wave)
                for other_name, other_wave in aligned.items():
                    if other_name != stem_name:
                        backing_wave = backing_wave + other_wave

            stem_db = _rms_db(stem_wave)
            backing_db = _rms_db(backing_wave)
            stem_energy = float(np.sum(np.square(stem_wave, dtype=np.float64)))
            backing_energy = float(np.sum(np.square(backing_wave, dtype=np.float64)))
            energy_ratio = stem_energy / max(mix_energy, 1e-20)
            residual_wave = full_mix_wave - (backing_wave + stem_wave)
            residual_energy = float(np.sum(np.square(residual_wave, dtype=np.float64)))
            residual_ratio = residual_energy / max(mix_energy, 1e-20)
            leakage_corr = compute_max_lagged_leakage_correlation(
                stem_wave,
                backing_wave,
                sample_rate_hz=sample_rate,
                max_lag_ms=cfg.max_leakage_lag_ms,
            )

            metrics = {
                "stem_rms_db": round(stem_db, 4),
                "backing_rms_db": round(backing_db, 4),
                "stem_energy_ratio": round(energy_ratio, 6),
                "leakage_correlation": round(leakage_corr, 6),
                "residual_error_ratio": round(residual_ratio, 6),
            }

            rejection: SubtractiveRejection | None = None
            if (
                stem_energy <= 0.0
                or stem_db < cfg.min_stem_rms_db
                or energy_ratio < cfg.min_stem_energy_ratio
            ):
                rejection = SubtractiveRejection(
                    track_id=track.track_id,
                    removed_stem=stem_name,
                    reason_code="low_stem_energy",
                    detail=(
                        f"Stem {stem_name!r} energy is zero or below threshold "
                        f"(rms_db={stem_db:.2f} < {cfg.min_stem_rms_db:.2f} or "
                        f"energy_ratio={energy_ratio:.4f} < {cfg.min_stem_energy_ratio:.4f})"
                    ),
                    metrics=metrics,
                )
            elif backing_energy <= 0.0 or backing_db < cfg.min_backing_rms_db:
                rejection = SubtractiveRejection(
                    track_id=track.track_id,
                    removed_stem=stem_name,
                    reason_code="low_backing_energy",
                    detail=(
                        f"Backing mix without {stem_name!r} is silent/near-silent "
                        f"(rms_db={backing_db:.2f} < {cfg.min_backing_rms_db:.2f})"
                    ),
                    metrics=metrics,
                )
            elif residual_ratio > cfg.max_residual_error_ratio:
                rejection = SubtractiveRejection(
                    track_id=track.track_id,
                    removed_stem=stem_name,
                    reason_code="mix_reconstruction_leakage",
                    detail=(
                        f"Mix reconstruction residual ratio {residual_ratio:.4f} exceeds "
                        f"max_residual_error_ratio={cfg.max_residual_error_ratio:.4f}"
                    ),
                    metrics=metrics,
                )
            elif leakage_corr > cfg.max_leakage_correlation:
                rejection = SubtractiveRejection(
                    track_id=track.track_id,
                    removed_stem=stem_name,
                    reason_code="stem_leakage",
                    detail=(
                        f"Cross-stem bleed correlation {leakage_corr:.4f} exceeds "
                        f"max_leakage_correlation={cfg.max_leakage_correlation:.4f}"
                    ),
                    metrics=metrics,
                )

            if rejection is not None:
                if strict:
                    raise SubtractivePairError(f"{rejection.reason_code}: {rejection.detail}")
                rejections.append(rejection)
                continue

            delta_prompt, truncated, cap_warnings = render_delta_caption(
                stem_name,
                stem_description=track.stem_descriptions.get(stem_name),
                base_caption=track.base_caption,
                structured_caption=track.structured_caption,
                max_tokens=cfg.max_caption_tokens,
                tokenizer_fn=tokenizer_fn,
            )

            pair_id = f"{track.track_id}__add_{stem_name}"
            full_path = audio_dir / f"{pair_id}__full_mix.wav"
            minus_path = audio_dir / f"{pair_id}__mix_minus_{stem_name}.wav"
            sf.write(str(full_path), full_mix_wave, sample_rate, subtype=audio_subtype)
            sf.write(str(minus_path), backing_wave, sample_rate, subtype=audio_subtype)

            accepted.append(
                SubtractivePairRecord(
                    pair_id=pair_id,
                    track_id=track.track_id,
                    removed_stem=stem_name,
                    full_mix_path=full_path,
                    mix_minus_stem_path=minus_path,
                    delta_caption=delta_prompt,
                    caption_truncated=truncated,
                    caption_warnings=cap_warnings,
                    sample_rate_hz=sample_rate,
                    channels=channels,
                    duration_sec=duration_sec,
                    stem_rms_db=stem_db,
                    backing_rms_db=backing_db,
                    stem_energy_ratio=energy_ratio,
                    leakage_correlation=leakage_corr,
                    residual_error_ratio=residual_ratio,
                )
            )

    manifest_csv = out_root / "manifest.csv"
    base_columns = [
        "id",
        "track_id",
        "removed_stem",
        "audio_path",
        "source_audio_path",
        "audio_condition_path",
        "caption",
        "full_mix_path",
        "mix_minus_stem_path",
        "delta_caption",
        "sample_rate_hz",
        "channels",
        "duration_sec",
        "stem_rms_db",
        "backing_rms_db",
        "stem_energy_ratio",
        "leakage_correlation",
        "residual_error_ratio",
        "caption_truncated",
    ]
    for dynamic_col in (
        capability.target_audio_column,
        capability.condition_audio_column,
        capability.caption_column,
    ):
        if dynamic_col not in base_columns:
            base_columns.append(dynamic_col)

    with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=base_columns)
        writer.writeheader()
        for rec in accepted:
            rel_full = rec.full_mix_path.relative_to(out_root).as_posix()
            rel_minus = rec.mix_minus_stem_path.relative_to(out_root).as_posix()
            row: dict[str, Any] = {
                "id": rec.pair_id,
                "track_id": rec.track_id,
                "removed_stem": rec.removed_stem,
                "audio_path": rel_full,
                "source_audio_path": rel_minus,
                "audio_condition_path": rel_minus,
                "caption": rec.delta_caption,
                "full_mix_path": rel_full,
                "mix_minus_stem_path": rel_minus,
                "delta_caption": rec.delta_caption,
                "sample_rate_hz": rec.sample_rate_hz,
                "channels": rec.channels,
                "duration_sec": f"{rec.duration_sec:.6f}",
                "stem_rms_db": f"{rec.stem_rms_db:.4f}",
                "backing_rms_db": f"{rec.backing_rms_db:.4f}",
                "stem_energy_ratio": f"{rec.stem_energy_ratio:.6f}",
                "leakage_correlation": f"{rec.leakage_correlation:.6f}",
                "residual_error_ratio": f"{rec.residual_error_ratio:.6f}",
                "caption_truncated": str(rec.caption_truncated).lower(),
            }
            row[capability.target_audio_column] = rel_full
            row[capability.condition_audio_column] = rel_minus
            row[capability.caption_column] = rec.delta_caption
            writer.writerow(row)

    return SubtractiveBuildReport(
        backend=capability.backend,
        capability=capability,
        output_dir=out_root,
        manifest_csv=manifest_csv,
        pairs=tuple(accepted),
        rejections=tuple(rejections),
    )
