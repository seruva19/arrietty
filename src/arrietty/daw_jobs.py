"""Asynchronous DAW AI job orchestrator backed by TrainerManager (0-daemon, torch-free)."""
from __future__ import annotations

import logging
import math
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from arrietty.acestep_runner import acestep_allowed_task_types, resolve_acestep_variant
from arrietty.config import AcestepConfig, RunConfig, TrainerConfig
from arrietty.config_base import ConfigError
from arrietty.configs.eval import EvalConfig
from arrietty.configs.audio_midi import VARIANTS as AUDIO_MIDI_VARIANTS
from arrietty.configs.audio_midi import AudioMidiConfig, expected_stems_for_variant
from arrietty.daw_job_apply import (
    apply_ai_action_output,
    apply_midi_output,
    apply_stems_output,
    extract_steering_json,
    resolve_job_source_audio,
    utc_now,
)
from arrietty.daw_project import (
    get_project_lock,
    load_daw_project,
    validate_daw_slug,
)
from arrietty.upstream_prepare import validate_project_contained_path

JobAction = Literal["explode_stems", "extract_midi", "ai_action"]
JobStatus = Literal["queued", "running", "applying", "succeeded", "failed", "cancelled"]
_TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
_STEM_BACKENDS = ("bs_roformer", "deformer")
_MIDI_BACKENDS = {"basic_pitch": "basic_pitch_icassp2022", "yourmt3_plus": "yourmt3_plus_moe"}
_DEFORMER_ALIASES = {"deformer_12stem": "deformer_m"}
_BS_ROFORMER_ALIASES = {
    "bs_roformer_viperx_1297": "bs_roformer_vocals",
    "bs_roformer_ep_317_1297": "bs_roformer_vocals",
}
logger = logging.getLogger(__name__)

_AI_ACTION_TO_TASK = {
    "repaint": "repaint",
    "extend": "complete",
    "lego_add": "lego",
    "lego_extract": "extract",
    "cover": "cover",
}
_ALLOWED_REPAINT_MODES = frozenset({"balanced", "aggressive"})


@dataclass
class DawJobRecord:
    job_id: str
    slug: str
    run_id: str
    action: JobAction
    backend: str
    variant: str
    status: JobStatus = "queued"
    applied: bool = False
    cancel_requested: bool = False
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    error: str | None = None
    expected_stems: tuple[str, ...] = ()
    result_summary: dict[str, Any] = field(default_factory=dict)
    run_dir: Path | None = None
    context: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.job_id, "slug": self.slug, "run_id": self.run_id, "action": self.action,
                "backend": self.backend, "variant": self.variant, "status": self.status, "applied": self.applied,
                "created_at": self.created_at, "updated_at": self.updated_at, "error": self.error,
                "expected_stems": list(self.expected_stems), "result_summary": dict(self.result_summary),
            }


class DawJobManager:
    """Manages async DAW AI jobs via TrainerManager with observational GETs and atomic apply."""

    def __init__(self, project_root: Path, trainer_manager: Any, *, poll_interval_sec: float = 0.05) -> None:
        self.project_root = Path(project_root).resolve()
        self.trainer_manager = trainer_manager
        self._poll_interval = max(0.02, float(poll_interval_sec))
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, DawJobRecord] = {}
        self._wake = threading.Condition(self._jobs_lock)
        self._watcher = threading.Thread(target=self._watch_loop, name="arrietty-daw-job-watcher", daemon=True)
        self._watcher.start()

    def _default_vendor_repo(self) -> Path:
        return self.project_root / "vendor" / "ACE-Step-1.5"

    def _default_checkpoints_dir(self, backend: str) -> Path:
        if backend == "acestep":
            cand = self._default_vendor_repo() / "checkpoints"
            return cand if cand.exists() else (self.project_root / "models" / "acestep")
        return self.project_root / "models" / backend

    def _find_provisioned_checkpoint(self, backend: str, variant: str) -> Path | None:
        models_dir = self.project_root / "models"
        for cand in (models_dir / backend / variant, models_dir / backend):
            if cand.is_file():
                return cand
            if cand.is_dir():
                for ext in ("*.ckpt", "*.pt", "*.pth", "*.safetensors", "*.onnx"):
                    hit = next(cand.glob(ext), None)
                    if hit is not None:
                        return hit
        return None

    def _register_and_start(self, record: DawJobRecord, config: RunConfig) -> DawJobRecord:
        run_rec = self.trainer_manager.start_run(config)
        run_id = getattr(run_rec, "run_id", None) or (run_rec["run_id"] if isinstance(run_rec, dict) else "")
        run_dir_raw = getattr(run_rec, "output_dir", None) or (run_rec.get("output_dir") if isinstance(run_rec, dict) else None)
        with record._lock:
            record.run_id = str(run_id)
            record.run_dir = Path(run_dir_raw).resolve() if run_dir_raw else (config.output_dir / record.run_id).resolve()
            record.status = "running"
            record.updated_at = utc_now()
        with self._wake:
            self._jobs[record.job_id] = record
            self._wake.notify_all()
        return record

    def submit_explode_stems(
        self, slug: str, *, backend: str = "bs_roformer", variant: str | None = None,
        track_id: str | None = None, clip_id: str | None = None, source_mode: str = "auto",
    ) -> DawJobRecord:
        validated_slug = validate_daw_slug(slug)
        if backend not in _STEM_BACKENDS:
            raise ConfigError(f"Unsupported stem separation backend {backend!r}; allowed: {_STEM_BACKENDS}")
        resolved_variant = variant or ("bs_roformer_sw" if backend == "bs_roformer" else "deformer_m")
        if backend == "deformer":
            resolved_variant = _DEFORMER_ALIASES.get(resolved_variant, resolved_variant)
        elif backend == "bs_roformer":
            resolved_variant = _BS_ROFORMER_ALIASES.get(resolved_variant, resolved_variant)
        allowed_variants = AUDIO_MIDI_VARIANTS[backend]
        if resolved_variant not in allowed_variants:
            raise ConfigError(f"Unsupported variant {resolved_variant!r} for {backend}; allowed: {allowed_variants}")
        expected = expected_stems_for_variant(backend, resolved_variant)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        src_path, ctx = resolve_job_source_audio(
            self.project_root, validated_slug, job_id, track_id=track_id, clip_id=clip_id, source_mode=source_mode
        )
        config = RunConfig(
            project_name=f"daw_{validated_slug}_{job_id}",
            output_dir=self.project_root / "outputs" / "daw_jobs" / validated_slug,
            run_mode="generate",
            trainer=TrainerConfig(
                checkpoints_dir=self._default_checkpoints_dir(backend), backend=backend, model_variant=resolved_variant
            ),
            audio_midi=AudioMidiConfig(
                engine="native", source_audio=src_path, native_checkpoint=self._find_provisioned_checkpoint(backend, resolved_variant)
            ),
        )
        record = DawJobRecord(
            job_id=job_id, slug=validated_slug, run_id="", action="explode_stems",
            backend=backend, variant=resolved_variant, expected_stems=expected, context=ctx,
        )
        return self._register_and_start(record, config)

    def submit_extract_midi(
        self, slug: str, *, backend: str = "basic_pitch",
        track_id: str | None = None, clip_id: str | None = None, source_mode: str = "auto",
    ) -> DawJobRecord:
        validated_slug = validate_daw_slug(slug)
        if backend not in _MIDI_BACKENDS:
            raise ConfigError(f"Unsupported MIDI extraction backend {backend!r}; allowed: {sorted(_MIDI_BACKENDS)}")
        variant = _MIDI_BACKENDS[backend]
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        src_path, ctx = resolve_job_source_audio(
            self.project_root, validated_slug, job_id, track_id=track_id, clip_id=clip_id, source_mode=source_mode
        )
        config = RunConfig(
            project_name=f"daw_{validated_slug}_{job_id}",
            output_dir=self.project_root / "outputs" / "daw_jobs" / validated_slug,
            run_mode="generate",
            trainer=TrainerConfig(
                checkpoints_dir=self._default_checkpoints_dir(backend), backend=backend, model_variant=variant
            ),
            audio_midi=AudioMidiConfig(
                engine="native", source_audio=src_path, native_checkpoint=self._find_provisioned_checkpoint(backend, variant)
            ),
        )
        record = DawJobRecord(
            job_id=job_id, slug=validated_slug, run_id="", action="extract_midi",
            backend=backend, variant=variant, context=ctx,
        )
        return self._register_and_start(record, config)

    def submit_ai_action(
        self, slug: str, *, track_id: str | None = None, clip_id: str | None = None,
        source_mode: str = "clip", action: str = "repaint", start_sec: float = 0.0, end_sec: float = 0.0,
        backend_id: str = "acestep", prompt: str = "", lyrics: str = "", lora: str | None = None,
        instruction: str = "", repaint_mode: str = "balanced", repaint_strength: float = 0.5,
        model_variant: str | None = None,
    ) -> DawJobRecord:
        validated_slug = validate_daw_slug(slug)
        if backend_id != "acestep":
            raise ConfigError(f"Unsupported Region AI backend {backend_id!r}; only 'acestep' is supported.")
        if action == "lego_remove":
            raise ConfigError(
                "AI action 'lego_remove' is not supported by ACE-Step "
                "(use 'lego_extract' to isolate a stem or 'repaint' to replace a region)."
            )
        if action not in _AI_ACTION_TO_TASK:
            raise ConfigError(f"Unsupported AI action {action!r}; allowed: {sorted(_AI_ACTION_TO_TASK)}")
        norm_action = action
        task_type = _AI_ACTION_TO_TASK[norm_action]
        mode_value = str(repaint_mode).strip().lower()
        if mode_value not in _ALLOWED_REPAINT_MODES:
            raise ConfigError(
                f"Unsupported repaint_mode {repaint_mode!r}; allowed: {sorted(_ALLOWED_REPAINT_MODES)}"
            )
        strength_value = float(repaint_strength)
        if not (math.isfinite(strength_value) and 0.0 <= strength_value <= 1.0):
            raise ConfigError("repaint_strength must be a finite number between 0.0 and 1.0.")
        s_val, e_val = float(start_sec), float(end_sec)
        if not (math.isfinite(s_val) and math.isfinite(e_val) and s_val >= 0.0):
            raise ConfigError("start_sec and end_sec must be finite and >= 0.")
        if norm_action != "cover" and e_val <= s_val:
            raise ConfigError(f"end_sec ({e_val}) must be greater than start_sec ({s_val}).")

        resolved_variant = model_variant or ("turbo" if task_type in ("repaint", "cover") else "base")
        if task_type not in acestep_allowed_task_types(resolved_variant):
            raise ConfigError(
                f"ACE-Step variant {resolved_variant!r} ({resolve_acestep_variant(resolved_variant)}) "
                f"does not support action {norm_action!r} (task_type={task_type!r}); use a Base variant."
            )
        adapter_path = (
            validate_project_contained_path(str(lora).strip(), self.project_root, label="lora")
            if (lora is not None and str(lora).strip()) else None
        )
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        src_path, ctx = resolve_job_source_audio(
            self.project_root, validated_slug, job_id, track_id=track_id, clip_id=clip_id, source_mode=source_mode
        )
        with get_project_lock(self.project_root, validated_slug):
            doc = load_daw_project(self.project_root, validated_slug)
        steering_json, steering_warnings = extract_steering_json(self.project_root, doc, ctx.get("track_id"))

        if ctx["resolved_mode"] == "clip":
            clip_offset = float(ctx["clip_offset_sec"])
            clip_dur = float(ctx["clip_duration_sec"])
            rel_start = max(0.0, s_val - float(ctx["clip_start_sec"]) + clip_offset)
            rel_end = -1.0 if norm_action == "cover" else max(rel_start + 0.05, e_val - float(ctx["clip_start_sec"]) + clip_offset)
            if norm_action == "extend":
                target_dur = max(1.0, clip_offset + clip_dur + max(0.0, e_val - s_val))
            elif norm_action == "cover":
                target_dur = max(1.0, clip_dur)
            else:
                target_dur = max(1.0, rel_end, clip_offset + clip_dur)
        else:
            rel_start, rel_end = s_val, (-1.0 if norm_action == "cover" else e_val)
            target_dur = max(1.0, e_val if e_val > 0 else 10.0)

        config = RunConfig(
            project_name=f"daw_{validated_slug}_{job_id}",
            output_dir=self.project_root / "outputs" / "daw_jobs" / validated_slug,
            run_mode="generate",
            trainer=TrainerConfig(
                checkpoints_dir=self._default_checkpoints_dir("acestep"),
                backend="acestep",
                vendor_repo=self._default_vendor_repo(),
                model_variant=resolved_variant,
            ),
            eval=EvalConfig(
                adapter_path=adapter_path, style_prompt=str(prompt), lyrics=str(lyrics), duration_seconds=target_dur
            ),
            acestep=AcestepConfig(
                task_type=task_type, src_audio=src_path, repainting_start=rel_start, repainting_end=rel_end,
                instruction=str(instruction), repaint_mode=mode_value,
                repaint_strength=strength_value, steering_slots_json=steering_json,
            ),
        )
        ctx.update({
            "ai_action": norm_action, "start_sec": s_val, "end_sec": e_val, "prompt": str(prompt),
            "lora": str(adapter_path) if adapter_path else None, "steering_warnings": steering_warnings,
        })
        record = DawJobRecord(
            job_id=job_id, slug=validated_slug, run_id="", action="ai_action",
            backend="acestep", variant=resolved_variant, context=ctx,
        )
        return self._register_and_start(record, config)

    def list_jobs(self, slug: str) -> list[dict[str, Any]]:
        validated_slug = validate_daw_slug(slug)
        with self._jobs_lock:
            items = [j for j in self._jobs.values() if j.slug == validated_slug]
        return [j.to_dict() for j in sorted(items, key=lambda x: x.created_at, reverse=True)]

    def get_job(self, slug: str, job_id: str) -> dict[str, Any] | None:
        validated_slug = validate_daw_slug(slug)
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None or job.slug != validated_slug:
            return None
        payload = job.to_dict()
        logs: list[dict[str, Any]] = []
        if job.run_id and hasattr(self.trainer_manager, "get_events"):
            try:
                logs = list(self.trainer_manager.get_events(job.run_id, limit=50))
            except KeyError:
                logs = []
        payload["logs"] = logs
        if payload["status"] == "succeeded":
            try:
                with get_project_lock(self.project_root, validated_slug):
                    payload["document"] = load_daw_project(self.project_root, validated_slug).to_dict()
            except Exception:
                pass
        return payload

    def cancel_job(self, slug: str, job_id: str) -> dict[str, Any] | None:
        validated_slug = validate_daw_slug(slug)
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None or job.slug != validated_slug:
            return None
        run_to_stop = ""
        with job._lock:
            if job.status in _TERMINAL_STATUSES or job.status == "applying":
                return job.to_dict()
            job.cancel_requested = True
            job.status = "cancelled"
            job.updated_at = utc_now()
            job._done_event.set()
            run_to_stop = job.run_id
        if run_to_stop and hasattr(self.trainer_manager, "stop_run"):
            self.trainer_manager.stop_run(run_to_stop)
        return job.to_dict()

    def wait_for_job(self, job_id: str, timeout: float = 10.0) -> DawJobRecord | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        job._done_event.wait(timeout=timeout)
        return job

    def _watch_loop(self) -> None:
        while True:
            with self._wake:
                active = [j for j in self._jobs.values() if j.status in ("queued", "running")]
                if not active:
                    self._wake.wait(timeout=0.5)
                    continue
            for job in active:
                try:
                    self._poll_one(job)
                except Exception as exc:
                    logger.exception("Unhandled error while polling DAW job %s", job.job_id)
                    self._mark_failed(job, f"Internal job watcher error: {exc}")
            with self._wake:
                self._wake.wait(timeout=self._poll_interval)

    def _poll_one(self, job: DawJobRecord) -> None:
        with job._lock:
            if job.status not in ("queued", "running") or job.cancel_requested:
                return
            run_id = job.run_id
        try:
            run_state = self.trainer_manager.get_run(run_id)
        except KeyError:
            run_state = None
        if not isinstance(run_state, dict):
            self._mark_failed(job, "Run record unavailable.")
            return
        rstatus = str(run_state.get("status", ""))
        if rstatus in ("queued", "running"):
            with job._lock:
                if job.status in ("queued", "running") and not job.cancel_requested:
                    job.status = "queued" if rstatus == "queued" else "running"
                    job.updated_at = utc_now()
            return
        if rstatus in ("stopped", "cancelled"):
            with job._lock:
                if job.status not in _TERMINAL_STATUSES:
                    job.status = "cancelled"
                    job.updated_at = utc_now()
                    job._done_event.set()
            return
        if rstatus == "failed":
            self._mark_failed(job, str(run_state.get("error") or "Backend run failed."))
            return
        if rstatus == "completed":
            self._apply_completed(job, run_state)
            return
        self._mark_failed(job, f"Unexpected backend run status: {rstatus!r}.")

    def _mark_failed(self, job: DawJobRecord, error: str) -> None:
        with job._lock:
            if job.status in _TERMINAL_STATUSES:
                return
            job.status = "failed"
            job.error = error
            job.updated_at = utc_now()
            job._done_event.set()

    def _apply_completed(self, job: DawJobRecord, run_state: dict[str, Any]) -> None:
        with job._lock:
            if job.applied or job.cancel_requested or job.status in _TERMINAL_STATUSES or job.status == "applying":
                return
            job.status = "applying"
            job.updated_at = utc_now()
            run_dir = Path(run_state["output_dir"]).resolve() if run_state.get("output_dir") else job.run_dir

        created_files: list[Path] = []
        try:
            if run_dir is None or not run_dir.is_dir():
                raise ConfigError("Run output directory not found.")
            if job.action == "explode_stems":
                summary = apply_stems_output(self.project_root, job, run_dir, created_files)
            elif job.action == "extract_midi":
                summary = apply_midi_output(self.project_root, job, run_dir, created_files)
            else:
                summary = apply_ai_action_output(self.project_root, job, run_dir, created_files)
            with job._lock:
                job.applied = True
                job.status = "succeeded"
                job.result_summary = summary
                job.updated_at = utc_now()
                job._done_event.set()
        except Exception as exc:
            for p in created_files:
                p.unlink(missing_ok=True)
            self._mark_failed(job, str(exc))
