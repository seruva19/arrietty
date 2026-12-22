"""Interactive Waveform Repaint / Extend / LEGO Stem-Layering core DSP & backend routing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from arrietty.config_base import ConfigError

RegionEditMode = Literal["repaint", "extend", "lego_add", "lego_remove"]

_MODE_ALLOWED_BACKENDS: dict[str, tuple[str, ...]] = {
    "repaint": ("acestep", "acemusic_flash", "diffrhythm2", "stable_audio3"),
    "extend": ("acestep", "acemusic_flash", "diffrhythm2", "stable_audio3"),
    "lego_add": ("audio_omni", "musicgen_stem", "anyaccomp", "stage"),
    "lego_remove": ("stage", "audio_omni", "demucs", "bs_roformer", "deformer"),
}


@dataclass(frozen=True, slots=True)
class RegionEditRequest:
    source_path: Path
    mode: RegionEditMode
    start_ns: int
    end_ns: int
    bpm: float = 120.0
    snap_bars: int = 1
    crossfade_ms: float = 40.0
    target_stem: str = ""
    prompt: str = ""
    backend_id: str = ""


def resolve_region_edit_backend(mode: str, backend_id: str = "") -> str:
    """Resolve and validate the backend for a region edit ``mode``."""
    norm_mode = str(mode or "").strip().lower()
    allowed = _MODE_ALLOWED_BACKENDS.get(norm_mode)
    if allowed is None:
        raise ConfigError(
            f"Unsupported region edit mode {mode!r}; expected one of {tuple(_MODE_ALLOWED_BACKENDS.keys())}."
        )
    chosen = str(backend_id or "").strip().lower()
    if not chosen:
        return allowed[0]
    if chosen not in allowed:
        raise ConfigError(
            f"Backend {chosen!r} does not support region edit mode {norm_mode!r} "
            f"(supported: {', '.join(allowed)})."
        )
    return chosen


def snap_region_bounds_ns(
    start_ns: int,
    end_ns: int,
    *,
    bpm: float,
    beats_per_bar: int = 4,
    snap_bars: int = 1,
    duration_ns: int,
) -> tuple[int, int]:
    """Snap [start_ns, end_ns] to bar boundaries when ``snap_bars > 0`` and clamp to [0, duration_ns]."""
    if duration_ns <= 0:
        raise ConfigError("duration_ns must be positive.")
    if bpm <= 0 or not np.isfinite(bpm):
        raise ConfigError(f"bpm must be finite and positive, got {bpm!r}")
    if beats_per_bar <= 0:
        raise ConfigError(f"beats_per_bar must be positive, got {beats_per_bar!r}")
    if snap_bars < 0:
        raise ConfigError(f"snap_bars must be non-negative, got {snap_bars!r}")

    s = max(0, min(int(start_ns), int(duration_ns)))
    e = max(0, min(int(end_ns), int(duration_ns)))

    if snap_bars > 0:
        bar_ns = (60.0 / float(bpm)) * float(beats_per_bar) * 1_000_000_000.0
        grid_ns = bar_ns * float(snap_bars)
        if grid_ns > 0:
            s = int(round(s / grid_ns) * grid_ns)
            e = int(round(e / grid_ns) * grid_ns)
            s = max(0, min(s, int(duration_ns)))
            e = max(0, min(e, int(duration_ns)))
            if e <= s:
                step = max(1, int(round(grid_ns)))
                if s + step <= int(duration_ns):
                    e = s + step
                else:
                    s = max(0, int(duration_ns) - step)
                    e = int(duration_ns)

    if e <= s:
        raise ConfigError(f"Invalid region bounds after clamping: start_ns={s}, end_ns={e}, duration_ns={duration_ns}")
    return s, e


def _as_channel_first(audio: np.ndarray, *, label: str) -> tuple[np.ndarray, bool]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
        was_1d = True
    elif arr.ndim == 2:
        was_1d = False
    else:
        raise ConfigError(f"{label} must be 1D or 2D array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ConfigError(f"{label} contains NaN or Inf samples")
    return arr, was_1d


def _hann_ramp(length: int) -> np.ndarray:
    """Raised-cosine [0 -> 1] ramp with zero gain bump on coherent signals and smooth edges."""
    if length <= 0:
        return np.zeros((0,), dtype=np.float32)
    if length == 1:
        return np.array([0.5], dtype=np.float32)
    t = np.linspace(0.0, np.pi, length, dtype=np.float32)
    return 0.5 * (1.0 - np.cos(t))


def apply_region_splice(
    original: np.ndarray,
    edited_segment: np.ndarray,
    sample_rate: int,
    *,
    mode: str,
    start_sample: int,
    end_sample: int,
    crossfade_ms: float = 40.0,
) -> np.ndarray:
    """Splice ``edited_segment`` into ``original`` with click-free raised-cosine crossfades.

    - ``repaint`` / ``lego_add`` / ``lego_remove`` preserve exact length and leave audio outside
      ``[start_sample, end_sample]`` bit-for-bit untouched.
    - ``extend`` splices additional duration at ``end_sample`` (tail or interior boundary).
    """
    norm_mode = str(mode or "").strip().lower()
    if norm_mode not in _MODE_ALLOWED_BACKENDS:
        raise ConfigError(f"Unsupported region edit mode: {mode!r}")
    if sample_rate <= 0:
        raise ConfigError(f"sample_rate must be positive, got {sample_rate!r}")
    if crossfade_ms < 0 or not np.isfinite(crossfade_ms):
        raise ConfigError(f"crossfade_ms must be finite and >= 0, got {crossfade_ms!r}")

    orig_2d, was_1d = _as_channel_first(original, label="original")
    edit_2d, _ = _as_channel_first(edited_segment, label="edited_segment")
    if orig_2d.shape[0] != edit_2d.shape[0]:
        raise ConfigError(
            f"Channel mismatch between original ({orig_2d.shape[0]}) and edited_segment ({edit_2d.shape[0]})"
        )

    n_orig = orig_2d.shape[1]
    n_edit = edit_2d.shape[1]
    s = int(start_sample)
    e = int(end_sample)
    fade_target = int(round(float(sample_rate) * float(crossfade_ms) / 1000.0))

    if norm_mode in ("repaint", "lego_add", "lego_remove"):
        if not (0 <= s < e <= n_orig):
            raise ConfigError(f"Invalid splice bounds [{s}, {e}) for length {n_orig}")
        region_len = e - s
        if n_edit != region_len:
            raise ConfigError(
                f"Edited segment length ({n_edit}) must match region length ({region_len}) for mode={norm_mode!r}"
            )
        out = orig_2d.copy()
        blended = edit_2d.copy()

        # Keep crossfades strictly inside [s, e) so samples outside [s, e) stay bit-for-bit identical
        # and leave at least 1 center sample unblended when region_len >= 3.
        max_fade = max(0, (region_len - 1) // 2)
        fade = min(fade_target, max_fade)
        if fade > 0:
            w_in = _hann_ramp(fade)[np.newaxis, :]
            w_out = 1.0 - w_in
            blended[:, :fade] = orig_2d[:, s : s + fade] * w_out + edit_2d[:, :fade] * w_in
            blended[:, -fade:] = edit_2d[:, -fade:] * w_out + orig_2d[:, e - fade : e] * w_in

        out[:, s:e] = blended
        return out[0] if was_1d else out

    # mode == "extend"
    if not (0 <= e <= n_orig):
        raise ConfigError(f"Invalid extend boundary end_sample={e} for length {n_orig}")
    if n_edit <= 0:
        raise ConfigError("edited_segment must be non-empty for extend mode")

    prefix = orig_2d[:, :e]
    suffix = orig_2d[:, e:]

    # Overlap-crossfade left boundary (prefix tail <-> edited head)
    left_fade = min(fade_target, prefix.shape[1], n_edit // 2)
    if left_fade > 0:
        w_in = _hann_ramp(left_fade)[np.newaxis, :]
        w_out = 1.0 - w_in
        left_seam = prefix[:, -left_fade:] * w_out + edit_2d[:, :left_fade] * w_in
        head_part = prefix[:, :-left_fade]
        edit_body = edit_2d[:, left_fade:]
    else:
        left_seam = np.zeros((orig_2d.shape[0], 0), dtype=np.float32)
        head_part = prefix
        edit_body = edit_2d

    if suffix.shape[1] > 0:
        right_fade = min(fade_target, suffix.shape[1], edit_body.shape[1] // 2)
        if right_fade > 0:
            w_in = _hann_ramp(right_fade)[np.newaxis, :]
            w_out = 1.0 - w_in
            right_seam = edit_body[:, -right_fade:] * w_out + suffix[:, :right_fade] * w_in
            edit_mid = edit_body[:, :-right_fade]
            tail_part = suffix[:, right_fade:]
        else:
            right_seam = np.zeros((orig_2d.shape[0], 0), dtype=np.float32)
            edit_mid = edit_body
            tail_part = suffix
        out = np.concatenate([head_part, left_seam, edit_mid, right_seam, tail_part], axis=1)
    else:
        out = np.concatenate([head_part, left_seam, edit_body], axis=1)

    return out[0] if was_1d else out
