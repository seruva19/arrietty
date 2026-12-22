"""DAW AI region actions (repaint, extend, lego_add, lego_remove) and exact-frame section stitching."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence
import uuid

import numpy as np
from scipy import signal
import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.daw_project import (
    DawAutomationLane,
    DawMarkerSpec,
    DawProjectDocument,
    DawTake,
    get_project_lock,
    resolve_project_read_path,
    resolve_project_write_path,
    save_daw_project,
)
from arrietty.daw_render import (
    eval_automation_curve,
    hann_fade_in,
    hann_fade_out,
    sec_to_frames,
)

_ALLOWED_ACTIONS = frozenset({"repaint", "extend", "lego_add", "lego_remove", "lego_extract", "cover"})
_SPLICE_XFADE_SEC = 0.010


@dataclass(frozen=True, slots=True)
class AiSectionSegment:
    index: int
    start_sec: float
    end_sec: float
    render_start_sec: float
    render_end_sec: float
    prompt: str
    lora: str | None = None
    time_envelopes: Mapping[str, tuple[tuple[float, float], ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True, slots=True)
class DawAiActionResult:
    status: Literal["completed", "planned"]
    action: str
    backend_id: str
    document: DawProjectDocument
    take: DawTake | None
    segments: tuple[AiSectionSegment, ...]
    notes: tuple[str, ...] = ()
    planned_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "action": self.action,
            "backend_id": self.backend_id,
            "document": self.document.to_dict(),
            "take": self.take.to_dict() if self.take is not None else None,
            "segment_count": len(self.segments),
            "notes": list(self.notes),
            "planned_reason": self.planned_reason,
        }


def build_time_envelope_for_region(
    lane: DawAutomationLane,
    start_sec: float,
    end_sec: float,
) -> tuple[tuple[float, float], ...]:
    """Slice and normalize a DAW automation lane over ``[start_sec, end_sec]`` into ``[0.0, 1.0]``."""
    if not isinstance(lane, DawAutomationLane):
        raise ConfigError("Expected a DawAutomationLane")
    s_val = float(start_sec)
    e_val = float(end_sec)
    if not (math.isfinite(s_val) and math.isfinite(e_val)) or e_val <= s_val:
        raise ConfigError(f"Invalid region bounds: start_sec={start_sec}, end_sec={end_sec}")
    if not lane.points:
        raise ConfigError(f"Automation lane {lane.id!r} has no points")

    span = e_val - s_val
    start_v = float(eval_automation_curve(lane.points, s_val))
    end_v = float(eval_automation_curve(lane.points, e_val))

    out: list[tuple[float, float]] = [(0.0, start_v)]
    end_points: list[float] = []
    for t_pt, v_pt in lane.points:
        if s_val < t_pt < e_val:
            t_norm = max(0.0, min(1.0, (t_pt - s_val) / span))
            out.append((t_norm, float(v_pt)))
        elif t_pt == e_val:
            end_points.append(float(v_pt))
    if end_points:
        for v_end in end_points:
            out.append((1.0, v_end))
    else:
        out.append((1.0, end_v))
    return tuple(out)


def plan_section_segments(
    markers: Sequence[DawMarkerSpec],
    start_sec: float,
    end_sec: float,
    *,
    default_prompt: str = "",
    default_lora: str | None = None,
    crossfade_sec: float = 0.15,
    steering_lanes: Sequence[DawAutomationLane] = (),
) -> tuple[AiSectionSegment, ...]:
    """Split ``[start_sec, end_sec]`` only where marker prompt or LoRA changes, with context handles."""
    s_val = float(start_sec)
    e_val = float(end_sec)
    xfade = float(crossfade_sec)
    if not math.isfinite(xfade) or xfade < 0.0:
        raise ConfigError(f"crossfade_sec must be finite and >= 0, got {crossfade_sec!r}")
    if not (math.isfinite(s_val) and math.isfinite(e_val)) or e_val <= s_val:
        raise ConfigError(f"Invalid section bounds: start_sec={start_sec}, end_sec={end_sec}")
    xf = max(0.0, float(crossfade_sec))
    half_xf = 0.5 * xf

    ordered_markers = sorted(markers, key=lambda m: (m.time_sec, m.id))
    cur_prompt = str(default_prompt)
    cur_lora = default_lora

    # Establish active state at start_sec from markers at or before start_sec
    for m in ordered_markers:
        if m.time_sec <= s_val:
            if m.prompt is not None:
                cur_prompt = m.prompt
            if m.lora is not None:
                cur_lora = m.lora

    raw_spans: list[tuple[float, float, str, str | None]] = []
    span_start = s_val
    for m in ordered_markers:
        if m.time_sec <= s_val or m.time_sec >= e_val:
            continue
        next_prompt = m.prompt if m.prompt is not None else cur_prompt
        next_lora = m.lora if m.lora is not None else cur_lora
        if next_prompt != cur_prompt or next_lora != cur_lora:
            if m.time_sec > span_start:
                raw_spans.append((span_start, m.time_sec, cur_prompt, cur_lora))
                span_start = m.time_sec
            cur_prompt = next_prompt
            cur_lora = next_lora

    raw_spans.append((span_start, e_val, cur_prompt, cur_lora))

    segments: list[AiSectionSegment] = []
    n_seg = len(raw_spans)
    for idx, (seg_start, seg_end, seg_prompt, seg_lora) in enumerate(raw_spans):
        r_start = max(s_val, seg_start - half_xf) if idx > 0 else s_val
        r_end = min(e_val, seg_end + half_xf) if idx < n_seg - 1 else e_val
        env_map: dict[str, tuple[tuple[float, float], ...]] = {}
        for lane in steering_lanes:
            if lane.param_id.startswith("rfm_steering:") and lane.points:
                slot_id = lane.param_id.split(":", 1)[1]
                env_map[slot_id] = build_time_envelope_for_region(lane, r_start, r_end)
        segments.append(
            AiSectionSegment(
                index=idx,
                start_sec=seg_start,
                end_sec=seg_end,
                render_start_sec=r_start,
                render_end_sec=r_end,
                prompt=seg_prompt,
                lora=seg_lora,
                time_envelopes=MappingProxyType(env_map),
            )
        )
    return tuple(segments)


def _ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2].copy()


def stitch_section_audio(
    segments: Sequence[np.ndarray],
    *,
    sample_rate_hz: int,
    expected_frames: int,
    crossfade_sec: float = 0.15,
    mode: Literal["equal_power", "hann"] = "equal_power",
) -> np.ndarray:
    """Overlap-crossfade context-handled segments so total length equals ``expected_frames`` EXACTLY."""
    if not segments:
        raise ConfigError("stitch_section_audio requires at least one segment")
    if expected_frames <= 0:
        raise ConfigError(f"expected_frames must be > 0, got {expected_frames}")
    if mode not in ("equal_power", "hann"):
        raise ConfigError(f"Unsupported crossfade mode: {mode!r}")

    stereo_segs = [_ensure_stereo_f32(seg) for seg in segments]
    if len(stereo_segs) == 1:
        single = stereo_segs[0]
        if len(single) == expected_frames:
            return single
        if len(single) > expected_frames:
            return single[:expected_frames].copy()
        out = np.zeros((expected_frames, 2), dtype=np.float32)
        out[: len(single)] = single
        return out

    xf_frames = max(0, sec_to_frames(crossfade_sec, sample_rate_hz))
    acc = stereo_segs[0].astype(np.float64)

    for nxt_f32 in stereo_segs[1:]:
        nxt = nxt_f32.astype(np.float64)
        ov = min(xf_frames, len(acc), len(nxt))
        if ov <= 0:
            acc = np.concatenate([acc, nxt], axis=0)
            continue
        if mode == "equal_power":
            theta = np.linspace(0.0, 0.5 * math.pi, ov, dtype=np.float64)
            w_out = np.cos(theta)[:, None]
            w_in = np.sin(theta)[:, None]
        else:
            w_out = hann_fade_out(ov)[:, None]
            w_in = hann_fade_in(ov)[:, None]

        blended = acc[-ov:] * w_out + nxt[:ov] * w_in
        acc = np.concatenate([acc[:-ov], blended, nxt[ov:]], axis=0)

    if len(acc) > expected_frames:
        acc = acc[:expected_frames]
    elif len(acc) < expected_frames:
        pad = np.zeros((expected_frames - len(acc), 2), dtype=np.float64)
        acc = np.concatenate([acc, pad], axis=0)
    return acc.astype(np.float32)


def _read_stereo_at_sr(path: Path, target_sr: int) -> np.ndarray:
    raw, src_sr = sf.read(str(path), dtype="float32", always_2d=True)
    stereo = _ensure_stereo_f32(raw)
    if int(src_sr) != int(target_sr):
        g = math.gcd(int(target_sr), int(src_sr))
        stereo = signal.resample_poly(stereo.astype(np.float64), int(target_sr) // g, int(src_sr) // g, axis=0).astype(
            np.float32
        )
    return stereo


def _splice_region_with_edge_xfade(
    orig: np.ndarray,
    patch: np.ndarray,
    f0: int,
    f1: int,
    sr: int,
) -> np.ndarray:
    """Splice ``patch`` into ``orig[f0:f1]`` with 10 ms Hann boundary crossfades; outside is verbatim."""
    out = orig.astype(np.float64, copy=True)
    patch_f64 = patch.astype(np.float64)
    region_len = f1 - f0
    if region_len <= 0:
        return out.astype(np.float32)

    if len(patch_f64) != region_len:
        if len(patch_f64) > region_len:
            patch_f64 = patch_f64[:region_len]
        else:
            padded = np.zeros((region_len, 2), dtype=np.float64)
            padded[: len(patch_f64)] = patch_f64
            patch_f64 = padded

    edge = min(sec_to_frames(_SPLICE_XFADE_SEC, sr), region_len // 2)
    out[f0:f1] = patch_f64
    if edge >= 2:
        w_in = hann_fade_in(edge)[:, None]
        w_out = hann_fade_out(edge)[:, None]
        out[f0 : f0 + edge] = orig[f0 : f0 + edge] * w_out + patch_f64[:edge] * w_in
        out[f1 - edge : f1] = patch_f64[region_len - edge :] * w_out + orig[f1 - edge : f1] * w_in
    return out.astype(np.float32)


def execute_daw_ai_action(
    doc: DawProjectDocument,
    *,
    project_root: Path,
    track_id: str,
    clip_id: str,
    action: Literal["repaint", "extend", "lego_add", "lego_remove"],
    start_sec: float,
    end_sec: float,
    backend_id: str = "acestep",
    prompt: str = "",
    lora: str | None = None,
    crossfade_sec: float = 0.15,
    synth_fn: Callable[[AiSectionSegment, int], np.ndarray] | None = None,
    persist: bool = True,
) -> DawAiActionResult:
    """Execute a non-destructive AI region edit on a clip, appending a new aligned take."""
    if action not in _ALLOWED_ACTIONS:
        raise ConfigError(f"Unsupported DAW AI action {action!r}; allowed: {sorted(_ALLOWED_ACTIONS)}")
    s_val = float(start_sec)
    e_val = float(end_sec)
    xfade = float(crossfade_sec)
    if not math.isfinite(xfade) or xfade < 0.0:
        raise ConfigError(f"crossfade_sec must be finite and >= 0, got {crossfade_sec!r}")
    if not (math.isfinite(s_val) and math.isfinite(e_val)) or e_val <= s_val:
        raise ConfigError(f"Invalid AI action region: [{start_sec}, {end_sec}]")

    target_track = None
    target_track_idx = -1
    for t_idx, trk in enumerate(doc.tracks):
        if trk.id == track_id:
            target_track = trk
            target_track_idx = t_idx
            break
    if target_track is None:
        raise ConfigError(f"Track {track_id!r} not found in DAW project {doc.slug!r}")

    target_clip = None
    target_clip_idx = -1
    for c_idx, clip in enumerate(target_track.clips):
        if clip.id == clip_id:
            target_clip = clip
            target_clip_idx = c_idx
            break
    if target_clip is None:
        raise ConfigError(f"Clip {clip_id!r} not found on track {track_id!r}")

    steering_lanes = tuple(l for l in target_track.automation_lanes if l.param_id.startswith("rfm_steering:"))
    segments = plan_section_segments(
        doc.markers,
        s_val,
        e_val,
        default_prompt=prompt,
        default_lora=lora,
        crossfade_sec=crossfade_sec,
        steering_lanes=steering_lanes,
    )

    if synth_fn is None:
        return DawAiActionResult(
            status="planned",
            action=action,
            backend_id=backend_id,
            document=doc,
            take=None,
            segments=segments,
            notes=("AI backend weights/runtime unavailable locally; returning planned action spec.",),
            planned_reason="weights_or_runtime_unavailable",
        )

    sr = doc.sample_rate_hz
    rendered_parts = [synth_fn(seg, sr) for seg in segments]
    region_frames = max(1, sec_to_frames(e_val - s_val, sr))
    stitched = stitch_section_audio(
        rendered_parts,
        sample_rate_hz=sr,
        expected_frames=region_frames,
        crossfade_sec=crossfade_sec,
    )

    notes: list[str] = []
    active_take = target_clip.active_take
    if active_take is not None and active_take.audio_path:
        src_path = resolve_project_read_path(project_root, doc.slug, active_take.audio_path)
        orig_audio = _read_stereo_at_sr(src_path, sr)
    else:
        orig_audio = np.zeros((max(1, sec_to_frames(target_clip.duration_sec, sr)), 2), dtype=np.float32)

    new_duration = target_clip.duration_sec
    if action in ("repaint", "lego_add", "lego_remove", "lego_extract"):
        rel_start_sec = max(0.0, s_val - target_clip.start_sec + target_clip.offset_sec)
        rel_end_sec = max(rel_start_sec, e_val - target_clip.start_sec + target_clip.offset_sec)
        f0 = min(len(orig_audio), sec_to_frames(rel_start_sec, sr))
        f1 = min(len(orig_audio), sec_to_frames(rel_end_sec, sr))
        if f1 <= f0:
            raise ConfigError(
                f"Region [{s_val}, {e_val}] does not overlap source clip buffer of length {len(orig_audio) / sr:.3f}s"
            )
        final_audio = _splice_region_with_edge_xfade(orig_audio, stitched, f0, f1, sr)
    elif action == "cover":
        final_audio = stitched
        new_duration = max(0.1, float(len(final_audio)) / float(sr))
    else:
        # extend: append generated tail with 10 ms edge crossfade and grow clip.duration_sec
        ext_sec = e_val - s_val
        desired_end = target_clip.start_sec + target_clip.duration_sec + ext_sec
        # Clamp if extending past next clip on same track
        later_starts = [
            c.start_sec
            for c in target_track.clips
            if c.id != target_clip.id and c.start_sec >= target_clip.start_sec + target_clip.duration_sec - 1e-6
        ]
        if later_starts:
            next_start = min(later_starts)
            if desired_end > next_start:
                clamped_ext = max(0.0, next_start - (target_clip.start_sec + target_clip.duration_sec))
                notes.append(
                    f"Extension clamped from {ext_sec:.3f}s to {clamped_ext:.3f}s to avoid overlapping next clip at {next_start:.3f}s."
                )
                ext_sec = clamped_ext
                stitched = stitched[: max(1, sec_to_frames(ext_sec, sr))]
        new_duration = target_clip.duration_sec + ext_sec
        ov = min(sec_to_frames(_SPLICE_XFADE_SEC, sr), len(orig_audio), len(stitched))
        if ov >= 2:
            w_out = hann_fade_out(ov)[:, None]
            w_in = hann_fade_in(ov)[:, None]
            blend = orig_audio[-ov:].astype(np.float64) * w_out + stitched[:ov].astype(np.float64) * w_in
            final_audio = np.concatenate([orig_audio[:-ov], blend.astype(np.float32), stitched[ov:]], axis=0)
        else:
            final_audio = np.concatenate([orig_audio, stitched], axis=0)

    new_take_id = f"take_{uuid.uuid4().hex[:10]}"
    take_filename = f"{new_take_id}.wav"

    def _commit_doc() -> tuple[DawProjectDocument, DawTake]:
        out_path = resolve_project_write_path(project_root, doc.slug, "takes", take_filename, overwrite=False)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), final_audio, sr, subtype="PCM_24")

        new_take = DawTake(
            id=new_take_id,
            label=f"{action} ({backend_id})",
            kind="audio",
            audio_path=f"takes/{take_filename}",
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata={
                "action": action,
                "backend_id": backend_id,
                "prompt": prompt,
                "lora": lora,
                "start_sec": s_val,
                "end_sec": e_val,
                "segment_count": len(segments),
            },
        )
        updated_clip = replace(
            target_clip,
            duration_sec=new_duration,
            active_take_id=new_take.id,
            takes=(*target_clip.takes, new_take),
        )
        new_clips = list(target_track.clips)
        new_clips[target_clip_idx] = updated_clip
        updated_track = replace(target_track, clips=tuple(new_clips))
        new_tracks = list(doc.tracks)
        new_tracks[target_track_idx] = updated_track
        updated_doc = replace(doc, tracks=tuple(new_tracks))
        return updated_doc, new_take

    if persist:
        updated_doc, new_take = _commit_doc()
        saved_doc = save_daw_project(project_root, updated_doc)
        return DawAiActionResult(
            status="completed",
            action=action,
            backend_id=backend_id,
            document=saved_doc,
            take=new_take,
            segments=segments,
            notes=tuple(notes),
        )

    with get_project_lock(project_root, doc.slug):
        updated_doc, new_take = _commit_doc()
    return DawAiActionResult(
        status="completed",
        action=action,
        backend_id=backend_id,
        document=updated_doc,
        take=new_take,
        segments=segments,
        notes=tuple(notes),
    )
