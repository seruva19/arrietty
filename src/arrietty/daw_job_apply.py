"""Failure-atomic output discovery and application helpers for DAW AI jobs (torch-free)."""
from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.daw_ai_actions import _read_stereo_at_sr, _splice_region_with_edge_xfade
from arrietty.daw_project import (
    DawClip,
    DawProjectDocument,
    DawTake,
    DawTrack,
    get_project_lock,
    load_daw_project,
    resolve_project_read_path,
    resolve_project_write_path,
    save_daw_project,
)
from arrietty.daw_render import hann_fade_in, hann_fade_out, render_daw_project, sec_to_frames
from arrietty.score_import import import_score

_SPLICE_XFADE_SEC = 0.010


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_contained(candidate: Path, boundary: Path) -> bool:
    try:
        return candidate.resolve().is_relative_to(boundary.resolve())
    except OSError:
        return False


def resolve_job_source_audio(
    project_root: Path, slug: str, job_id: str, *, track_id: str | None, clip_id: str | None, source_mode: str,
) -> tuple[Path, dict[str, Any]]:
    """Resolve clip audio or auto-bounce master mix into projects/<slug>/staging/ without holding lock during render."""
    if source_mode not in ("auto", "clip", "master"):
        raise ConfigError(f"source_mode must be 'auto', 'clip', or 'master'; got {source_mode!r}")
    with get_project_lock(project_root, slug):
        doc = load_daw_project(project_root, slug)

    target_track = next((t for t in doc.tracks if track_id and t.id == track_id), None)
    target_clip = next((c for c in target_track.clips if clip_id and c.id == clip_id), None) if target_track else None

    def _clip_ctx(t: DawTrack, c: DawClip, take_id: str) -> dict[str, Any]:
        return {
            "resolved_mode": "clip", "track_id": t.id, "clip_id": c.id, "active_take_id": take_id,
            "clip_start_sec": c.start_sec, "clip_offset_sec": c.offset_sec, "clip_duration_sec": c.duration_sec,
        }

    if source_mode == "clip":
        if target_track is None or target_clip is None:
            raise ConfigError("source_mode='clip' requires valid track_id and clip_id.")
        if target_track.kind != "audio" or target_clip.kind != "audio":
            raise ConfigError("source_mode='clip' requires an audio track and audio clip.")
        take = target_clip.active_take
        if take is None or not take.audio_path:
            raise ConfigError("Selected clip has no active audio take.")
        src = resolve_project_read_path(project_root, slug, take.audio_path, allowed_subdirs=("takes", "bounces", "exports"))
        if not src.is_file():
            raise ConfigError(f"Selected clip audio file not found: {take.audio_path}")
        return src, _clip_ctx(target_track, target_clip, take.id)

    if source_mode == "auto" and target_track and target_clip and target_track.kind == "audio" and target_clip.kind == "audio":
        take = target_clip.active_take
        if take and take.audio_path:
            src = resolve_project_read_path(project_root, slug, take.audio_path, allowed_subdirs=("takes", "bounces", "exports"))
            if src.is_file():
                return src, _clip_ctx(target_track, target_clip, take.id)

    has_audible = any(
        (c.active_take is not None and ((c.active_take.kind == "audio" and c.active_take.audio_path) or (c.active_take.kind == "midi" and c.active_take.notes)))
        for t in doc.tracks if t.kind != "send_return" and not t.mute for c in t.clips
    )
    if not has_audible:
        raise ConfigError("Project has no audible audio or MIDI clips to render.")
    staged = resolve_project_write_path(project_root, slug, "staging", f"job_{job_id}_src.wav", overwrite=True)
    staged.parent.mkdir(parents=True, exist_ok=True)
    render_daw_project(doc, project_root=project_root, output_path=staged)
    return staged, {"resolved_mode": "master", "track_id": None, "clip_id": None, "active_take_id": None}


def extract_steering_json(project_root: Path, doc: DawProjectDocument, track_id: str | None) -> tuple[str, list[str]]:
    """Serialize provisioned steering automation lanes without importing torch."""
    track = next((t for t in doc.tracks if track_id and t.id == track_id), None)
    if track is None:
        return "", []
    steering_root = project_root / "models" / "steering"
    slots: list[dict[str, Any]] = []
    warnings: list[str] = []
    for lane in track.automation_lanes:
        if not lane.param_id.startswith("rfm_steering:") or not lane.points:
            continue
        slot_id = lane.param_id.split(":", 1)[1]
        vec_path = steering_root / f"{slot_id}.pt"
        if not vec_path.is_file() or not is_contained(vec_path, steering_root):
            warnings.append(f"Skipped unprovisioned steering slot {slot_id!r}.")
            continue
        slots.append({
            "slot_id": slot_id,
            "vector_path": str(vec_path.resolve()),
            "time_envelope": [[float(t_sec), float(val)] for t_sec, val in lane.points],
        })
    return (json.dumps(slots) if slots else ""), warnings


def discover_run_artifacts(run_dir: Path, suffix: str) -> list[Path]:
    """Locate run-owned artifacts strictly inside run_dir, preferring eval.outputs.json."""
    found: list[Path] = []
    manifest_path = run_dir / "eval.outputs.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in data.get("outputs") or ():
                raw = item.get("path") if isinstance(item, dict) else None
                if not raw:
                    continue
                p = Path(str(raw))
                if not p.is_absolute():
                    p = run_dir / p
                if p.is_file() and p.suffix.lower() == suffix and is_contained(p, run_dir):
                    found.append(p.resolve())
        except Exception:
            pass
    if found:
        return found
    for p in sorted(run_dir.rglob(f"*{suffix}")):
        if p.is_file() and is_contained(p, run_dir):
            found.append(p.resolve())
    return found


def apply_stems_output(
    project_root: Path,
    job: Any,
    run_dir: Path,
    created_files: list[Path],
) -> dict[str, Any]:
    wavs = {p.stem.lower(): p for p in discover_run_artifacts(run_dir, ".wav")}
    missing = [s for s in job.expected_stems if s.lower() not in wavs]
    if missing:
        raise ConfigError(f"Stem job missing expected outputs: {missing}")

    staged_entries: list[tuple[str, str, float]] = []
    for stem in job.expected_stems:
        src = wavs[stem.lower()]
        info = sf.info(str(src))
        dur = max(0.1, float(info.frames) / float(info.samplerate or 48000))
        fname = f"stem_{job.job_id}_{stem}.wav"
        dst = resolve_project_write_path(project_root, job.slug, "takes", fname, overwrite=False)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        created_files.append(dst)
        staged_entries.append((stem, fname, dur))

    with get_project_lock(project_root, job.slug):
        with job._lock:
            if job.cancel_requested:
                raise ConfigError("Job was cancelled before commit.")
        doc = load_daw_project(project_root, job.slug)
        new_tracks: list[DawTrack] = list(doc.tracks)
        added_ids: list[str] = []
        start_sec = float(job.context.get("clip_start_sec") or 0.0)
        for stem, fname, dur in staged_entries:
            tid = f"trk_{uuid.uuid4().hex[:8]}"
            cid = f"clip_{uuid.uuid4().hex[:8]}"
            take_id = f"take_{uuid.uuid4().hex[:8]}"
            take = DawTake(
                id=take_id,
                label=f"{stem} ({job.backend})",
                kind="audio",
                audio_path=f"takes/{fname}",
                created_at=utc_now(),
                metadata={"job_id": job.job_id, "backend": job.backend, "stem": stem},
            )
            clip = DawClip(
                id=cid,
                name=stem.replace("_", " ").title(),
                kind="audio",
                start_sec=start_sec,
                duration_sec=dur,
                takes=(take,),
                active_take_id=take_id,
            )
            new_tracks.append(DawTrack(id=tid, name=f"Stem: {stem}", kind="audio", clips=(clip,)))
            added_ids.append(tid)
        save_daw_project(project_root, replace(doc, tracks=tuple(new_tracks)), expected_revision=doc.revision)
    return {"tracks_added": added_ids, "stems": list(job.expected_stems)}


def apply_midi_output(
    project_root: Path,
    job: Any,
    run_dir: Path,
    created_files: list[Path],
) -> dict[str, Any]:
    mids = discover_run_artifacts(run_dir, ".mid")
    if not mids:
        raise ConfigError("MIDI extraction job produced no .mid output.")
    src = mids[0]
    raw = src.read_bytes()
    score, warnings, _fmt = import_score(src.name, raw)
    notes: list[dict[str, Any]] = []
    max_end = 0.0
    for track in score.tracks:
        for note in track.notes:
            start_s = float(score.seconds(note.start))
            end_s = float(score.seconds(note.start + note.duration))
            dur_s = max(0.02, end_s - start_s)
            notes.append({
                "pitch": int(note.pitch),
                "start_sec": round(start_s, 4),
                "duration_sec": round(dur_s, 4),
                "velocity": int(note.velocity),
            })
            max_end = max(max_end, start_s + dur_s)
    notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
    fname = f"midi_{job.job_id}.mid"
    dst = resolve_project_write_path(project_root, job.slug, "takes", fname, overwrite=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    created_files.append(dst)

    with get_project_lock(project_root, job.slug):
        with job._lock:
            if job.cancel_requested:
                raise ConfigError("Job was cancelled before commit.")
        doc = load_daw_project(project_root, job.slug)
        tid = f"trk_{uuid.uuid4().hex[:8]}"
        cid = f"clip_{uuid.uuid4().hex[:8]}"
        take_id = f"take_{uuid.uuid4().hex[:8]}"
        take = DawTake(
            id=take_id,
            label=f"MIDI ({job.backend})",
            kind="midi",
            midi_path=f"takes/{fname}",
            notes=tuple(notes),
            created_at=utc_now(),
            metadata={"job_id": job.job_id, "backend": job.backend, "warnings": list(warnings)},
        )
        clip = DawClip(
            id=cid,
            name=f"Extracted MIDI ({job.backend})",
            kind="midi",
            start_sec=float(job.context.get("clip_start_sec") or 0.0),
            duration_sec=max(1.0, max_end),
            takes=(take,),
            active_take_id=take_id,
        )
        new_track = DawTrack(id=tid, name=f"MIDI: {job.backend}", kind="midi", clips=(clip,))
        save_daw_project(project_root, replace(doc, tracks=(*doc.tracks, new_track)), expected_revision=doc.revision)
    return {"track_id": tid, "clip_id": cid, "note_count": len(notes), "warnings": list(warnings)}


def apply_ai_action_output(
    project_root: Path,
    job: Any,
    run_dir: Path,
    created_files: list[Path],
) -> dict[str, Any]:
    wavs = discover_run_artifacts(run_dir, ".wav")
    if not wavs:
        raise ConfigError("ACE-Step AI job produced no .wav output.")
    gen_path = wavs[0]
    action = str(job.context.get("ai_action", "repaint"))
    s_val = float(job.context.get("start_sec", 0.0))
    e_val = float(job.context.get("end_sec", 0.0))

    with get_project_lock(project_root, job.slug):
        with job._lock:
            if job.cancel_requested:
                raise ConfigError("Job was cancelled before commit.")
        doc = load_daw_project(project_root, job.slug)
        sr = doc.sample_rate_hz
        gen_audio = _read_stereo_at_sr(gen_path, sr)
        t_idx = next((i for i, t in enumerate(doc.tracks) if t.id == job.context.get("track_id")), None)
        c_idx = (
            next((i for i, c in enumerate(doc.tracks[t_idx].clips) if c.id == job.context.get("clip_id")), None)
            if t_idx is not None else None
        )
        take_id = f"take_{uuid.uuid4().hex[:10]}"
        fname = f"{take_id}.wav"
        dst = resolve_project_write_path(project_root, job.slug, "takes", fname, overwrite=False)
        dst.parent.mkdir(parents=True, exist_ok=True)

        if t_idx is not None and c_idx is not None:
            target_track = doc.tracks[t_idx]
            target_clip = target_track.clips[c_idx]
            orig_take = target_clip.active_take
            orig_audio = (
                _read_stereo_at_sr(
                    resolve_project_read_path(
                        project_root, job.slug, orig_take.audio_path, allowed_subdirs=("takes", "bounces", "exports")
                    ),
                    sr,
                )
                if orig_take and orig_take.audio_path else gen_audio
            )
            new_dur = target_clip.duration_sec
            clip_start_f = min(len(orig_audio), sec_to_frames(max(0.0, target_clip.offset_sec), sr))
            clip_end_f = min(
                len(orig_audio),
                clip_start_f + sec_to_frames(max(0.0, target_clip.duration_sec), sr),
            )
            if action in ("repaint", "lego_add", "lego_extract"):
                rel_s = max(0.0, s_val - target_clip.start_sec + target_clip.offset_sec)
                rel_e = max(rel_s, e_val - target_clip.start_sec + target_clip.offset_sec)
                f0 = min(len(orig_audio), sec_to_frames(rel_s, sr))
                f1 = min(len(orig_audio), sec_to_frames(rel_e, sr))
                region_len = max(1, f1 - f0)
                region_tol = sec_to_frames(0.25, sr)
                if abs(len(gen_audio) - region_len) <= region_tol:
                    patch_audio = gen_audio[:region_len]
                elif len(gen_audio) >= f1:
                    patch_audio = gen_audio[f0:f1]
                else:
                    raise ConfigError(
                        f"Generated audio ({len(gen_audio) / float(sr):.2f}s) does not cover "
                        f"the requested clip region [{rel_s:.2f}s, {rel_e:.2f}s]."
                    )
                final_audio = _splice_region_with_edge_xfade(orig_audio, patch_audio, f0, f1, sr)
            elif action == "cover":
                if clip_start_f > 0:
                    prefix = orig_audio[:clip_start_f]
                    final_audio = np.concatenate([prefix, gen_audio], axis=0)
                else:
                    final_audio = gen_audio
                new_dur = max(0.1, float(len(gen_audio)) / float(sr))
            else:
                base_audio = orig_audio[:clip_end_f] if clip_end_f > 0 else orig_audio
                ext_frames = max(1, sec_to_frames(max(0.1, e_val - s_val), sr))
                tail = gen_audio[-ext_frames:] if len(gen_audio) > ext_frames else gen_audio
                ov = min(sec_to_frames(_SPLICE_XFADE_SEC, sr), len(base_audio), len(tail))
                if ov >= 2:
                    blend = (
                        base_audio[-ov:].astype(np.float64) * hann_fade_out(ov)[:, None]
                        + tail[:ov].astype(np.float64) * hann_fade_in(ov)[:, None]
                    ).astype(np.float32)
                    final_audio = np.concatenate([base_audio[:-ov], blend, tail[ov:]], axis=0)
                else:
                    final_audio = np.concatenate([base_audio, tail], axis=0)
                visible_frames = max(1, len(final_audio) - clip_start_f)
                new_dur = max(target_clip.duration_sec, float(visible_frames) / float(sr))

            sf.write(str(dst), final_audio, sr, subtype="PCM_24")
            created_files.append(dst)
            new_take = DawTake(
                id=take_id, label=f"{action} (acestep)", kind="audio",
                audio_path=f"takes/{fname}", created_at=utc_now(),
                metadata={"job_id": job.job_id, "action": action, "backend_id": "acestep"},
            )
            updated_clip = replace(
                target_clip, duration_sec=new_dur, active_take_id=take_id, takes=(*target_clip.takes, new_take)
            )
            clips = list(target_track.clips)
            clips[c_idx] = updated_clip
            tracks = list(doc.tracks)
            tracks[t_idx] = replace(target_track, clips=tuple(clips))
            save_daw_project(project_root, replace(doc, tracks=tuple(tracks)), expected_revision=doc.revision)
            return {"track_id": target_track.id, "clip_id": target_clip.id, "take_id": take_id, "action": action}

        sf.write(str(dst), gen_audio, sr, subtype="PCM_24")
        created_files.append(dst)
        tid = f"trk_{uuid.uuid4().hex[:8]}"
        cid = f"clip_{uuid.uuid4().hex[:8]}"
        new_take = DawTake(
            id=take_id, label=f"{action} (acestep)", kind="audio",
            audio_path=f"takes/{fname}", created_at=utc_now(),
            metadata={"job_id": job.job_id, "action": action, "backend_id": "acestep"},
        )
        clip = DawClip(
            id=cid, name=f"AI {action}", kind="audio",
            start_sec=0.0, duration_sec=max(0.1, float(len(gen_audio)) / float(sr)),
            takes=(new_take,), active_take_id=take_id,
        )
        new_track = DawTrack(id=tid, name=f"AI: {action}", kind="audio", clips=(clip,))
        save_daw_project(project_root, replace(doc, tracks=(*doc.tracks, new_track)), expected_revision=doc.revision)
        return {"track_id": tid, "clip_id": cid, "take_id": take_id, "action": action}
