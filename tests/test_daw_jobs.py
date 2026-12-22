"""Contract & acceptance tests for Arrange DAW async AI jobs, ACE-Step edit tasks, and containment."""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from starlette.applications import Starlette
from starlette.testclient import TestClient

from arrietty.acestep_runner import build_acestep_generate_commands
from arrietty.api_studio_daw import build_studio_daw_routes
from arrietty.config_base import ConfigError
from arrietty.config_run import RunConfig
from arrietty.configs import audio_midi as audio_midi_cfg
from arrietty.config import dump_run_config
from arrietty.configs.training import AcestepConfig
from arrietty.daw_project import (
    _WRITABLE_SUBDIRS,
    DawClip,
    DawProjectDocument,
    DawTake,
    DawTrack,
    load_daw_project,
    resolve_project_read_path,
    resolve_project_write_path,
    save_daw_project,
)
from arrietty.training import acestep_infer


_SAME_ORIGIN = {"Origin": "http://127.0.0.1:8000", "Host": "127.0.0.1:8000"}


def _write_sine_wav(path: Path, *, sec: float = 2.0, sr: int = 48000, freq: float = 220.0, amp: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(round(sec * sr)), dtype=np.float32) / float(sr)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([wave, wave], axis=-1)
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def _write_minimal_midi(path: Path, *, tpq: int = 480, bpm: float = 120.0, beats: int = 4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    us_per_beat = int(round(60_000_000 / bpm))
    tempo_bytes = struct.pack(">I", us_per_beat)[1:]

    def _vlq(val: int) -> bytes:
        out = [val & 0x7F]
        val >>= 7
        while val:
            out.append((val & 0x7F) | 0x80)
            val >>= 7
        return bytes(reversed(out))

    track_data = (
        b"\x00\xff\x51\x03" + tempo_bytes
        + b"\x00\x90\x3c\x64"
        + _vlq(tpq * beats) + b"\x80\x3c\x00"
        + b"\x00\xff\x2f\x00"
    )
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track = b"MTrk" + struct.pack(">I", len(track_data)) + track_data
    path.write_bytes(header + track)
    return path


def _seed_audio_project(project_root: Path, slug: str = "demo_song") -> tuple[str, str, str]:
    doc = save_daw_project(project_root, DawProjectDocument(slug=slug, title="Demo Song"), create_only=True)
    wav_path = resolve_project_write_path(project_root, slug, "takes", "lead.wav", overwrite=True)
    _write_sine_wav(wav_path, sec=2.0, sr=48000, freq=220.0, amp=0.3)
    take = DawTake(
        id="take_orig",
        label="Lead Original",
        kind="audio",
        audio_path="takes/lead.wav",
        created_at="2026-01-01T00:00:00Z",
    )
    clip = DawClip(
        id="clip_lead",
        name="Lead Clip",
        kind="audio",
        start_sec=0.0,
        duration_sec=2.0,
        offset_sec=0.0,
        takes=(take,),
        active_take_id="take_orig",
    )
    track = DawTrack(id="trk_lead", name="Lead", kind="audio", clips=(clip,))
    midi_clip = DawClip(
        id="clip_midi",
        name="Chords",
        kind="midi",
        start_sec=0.0,
        duration_sec=2.0,
        takes=(DawTake(id="take_midi", label="MIDI", kind="midi", notes=({"pitch": 60, "start_sec": 0.0, "duration_sec": 0.5, "velocity": 100},)),),
        active_take_id="take_midi",
    )
    midi_track = DawTrack(id="trk_midi", name="Keys MIDI", kind="midi", clips=(midi_clip,))
    updated = replace(doc, tracks=(track, midi_track))
    save_daw_project(project_root, updated, expected_revision=doc.revision)
    return slug, "trk_lead", "clip_lead"


@dataclass
class _FakeRunRecord:
    run_id: str
    output_dir: Path
    status: str = "queued"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "output_dir": str(self.output_dir),
            "status": self.status,
            "error": self.error,
        }


class _FakeTrainerManager:
    """Deterministic fake TrainerManager matching start_run/get_run/get_events/stop_run contract."""

    def __init__(self, *, delay_sec: float = 0.05, fail_message: str | None = None, hold_event: threading.Event | None = None) -> None:
        self.delay_sec = delay_sec
        self.fail_message = fail_message
        self.hold_event = hold_event
        self._lock = threading.Lock()
        self._runs: dict[str, _FakeRunRecord] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._stopped: set[str] = set()
        self.configs: list[RunConfig] = []

    def start_run(self, config: RunConfig, **_kwargs: Any) -> _FakeRunRecord:
        assert isinstance(config, RunConfig)
        assert config.run_mode == "generate"
        self.configs.append(config)
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        run_dir = config.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        rec = _FakeRunRecord(run_id=run_id, output_dir=run_dir, status="running")
        with self._lock:
            self._runs[run_id] = rec
            self._events[run_id] = [
                {"index": 0, "level": "info", "kind": "lifecycle", "message": f"Started {config.trainer.backend}"},
            ]

        def _worker() -> None:
            if self.hold_event is not None:
                self.hold_event.wait(timeout=5.0)
            elif self.delay_sec > 0:
                time.sleep(self.delay_sec)
            with self._lock:
                if run_id in self._stopped:
                    rec.status = "stopped"
                    self._events[run_id].append({"index": 1, "level": "warning", "kind": "control", "message": "Stopped"})
                    return
            if self.fail_message:
                with self._lock:
                    rec.status = "failed"
                    rec.error = self.fail_message
                    self._events[run_id].append({"index": 1, "level": "error", "kind": "lifecycle", "message": self.fail_message})
                return
            self._produce_outputs(config, run_dir)
            with self._lock:
                if run_id in self._stopped:
                    rec.status = "stopped"
                    return
                rec.status = "completed"
                self._events[run_id].append({"index": 1, "level": "info", "kind": "lifecycle", "message": "Completed"})

        threading.Thread(target=_worker, daemon=True).start()
        return rec

    def _produce_outputs(self, config: RunConfig, run_dir: Path) -> None:
        backend = config.trainer.backend
        samples_dir = run_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[dict[str, Any]] = []
        if backend in ("bs_roformer", "deformer"):
            expected_fn = getattr(audio_midi_cfg, "expected_stems_for_variant", None)
            stems = expected_fn(backend, config.trainer.model_variant) if callable(expected_fn) else audio_midi_cfg.STEMS[backend]
            for idx, stem in enumerate(stems):
                wav = _write_sine_wav(samples_dir / f"{stem}.wav", sec=1.0, sr=48000, freq=220.0 + idx * 40.0)
                outputs.append({"path": str(wav), "kind": "audio", "stem": stem})
        elif backend in ("basic_pitch", "yourmt3_plus"):
            mid = _write_minimal_midi(samples_dir / f"{backend}.mid", bpm=120.0, beats=4)
            outputs.append({"path": str(mid), "kind": "midi"})
        elif backend == "acestep":
            # Full-length audio with a distinct 880Hz tone so repaint boundary preservation is testable
            wav = _write_sine_wav(samples_dir / "acestep_out.wav", sec=2.0, sr=48000, freq=880.0, amp=0.5)
            outputs.append({"path": str(wav), "kind": "audio"})
        manifest = {
            "version": 1,
            "kind": "standalone_evaluation_outputs",
            "status": "completed",
            "outputs": outputs,
        }
        (run_dir / "eval.outputs.json").write_text(json.dumps(manifest), encoding="utf-8")

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._runs.get(run_id)
            return rec.to_dict() if rec is not None else None

    def get_events(self, run_id: str, *, after: int = -1, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if run_id not in self._events:
                raise KeyError(run_id)
            events = [ev for ev in self._events[run_id] if ev["index"] > after]
            return events[-limit:] if limit is not None else events

    def stop_run(self, run_id: str) -> bool:
        with self._lock:
            rec = self._runs.get(run_id)
            if rec is None or rec.status in ("completed", "failed", "stopped"):
                return False
            self._stopped.add(run_id)
            return True


def _make_client(project_root: Path, manager: Any = None) -> TestClient:
    sig = inspect.signature(build_studio_daw_routes)
    if "manager" in sig.parameters:
        routes = build_studio_daw_routes(project_root, manager=manager)
    else:
        routes = build_studio_daw_routes(project_root)
    return TestClient(Starlette(routes=routes))


# ---------------------------------------------------------------------------
# Wave 1A: ACE-Step Edit Config, Parser, Runner Capability Matrix
# ---------------------------------------------------------------------------

def test_acestep_config_edit_fields_and_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = AcestepConfig()
    for field_name in (
        "task_type",
        "src_audio",
        "repainting_start",
        "repainting_end",
        "instruction",
        "repaint_mode",
        "repaint_strength",
        "steering_slots_json",
    ):
        assert hasattr(cfg, field_name), f"AcestepConfig missing required field {field_name}"

    assert cfg.task_type == "text2music"
    assert cfg.src_audio is None
    assert cfg.repainting_start == 0.0
    assert cfg.repainting_end == -1.0

    # Inherited HostPreparation validation must still fire
    with pytest.raises(ConfigError):
        AcestepConfig(target_lufs=-50.0)

    # Invalid edit enum / bounds must fail with ConfigError
    with pytest.raises(ConfigError):
        AcestepConfig(task_type="invalid_task")
    with pytest.raises(ConfigError):
        AcestepConfig(repaint_strength=1.5)

    # Default serialization omits new default edit fields
    base_rc = RunConfig(project_name="test_acestep_cfg", output_dir=tmp_path / "out")
    dumped_default = dump_run_config(base_rc)
    assert "repainting_start" not in dumped_default
    assert "repaint_strength" not in dumped_default

    # Non-default edit config round-trips with relative src_audio
    src_rel = Path("audio/input.wav")
    (tmp_path / "audio").mkdir()
    _write_sine_wav(tmp_path / src_rel, sec=0.5)
    edit_cfg = AcestepConfig.from_dict(
        {
            "task_type": "repaint",
            "src_audio": str(src_rel),
            "repainting_start": 0.1,
            "repainting_end": 0.4,
            "instruction": "Fill vocals",
            "repaint_mode": "aggressive",
            "repaint_strength": 0.75,
        },
        base_dir=tmp_path,
    )
    assert edit_cfg.task_type == "repaint"
    assert edit_cfg.src_audio == (tmp_path / src_rel).resolve()
    assert edit_cfg.repaint_mode == "aggressive"
    assert edit_cfg.repaint_strength == pytest.approx(0.75)


def test_acestep_infer_parser_and_runner_capability_gate(tmp_path: Path) -> None:
    parser = acestep_infer._build_parser()
    src = _write_sine_wav(tmp_path / "src.wav", sec=1.0)
    parsed = parser.parse_args(
        [
            "--vendor-repo", str(tmp_path),
            "--checkpoint-dir", str(tmp_path),
            "--config-path", "acestep-v15-base",
            "--caption", "warm synth",
            "--output-dir", str(tmp_path / "out"),
            "--task-type", "repaint",
            "--src-audio", str(src),
            "--repainting-start", "0.2",
            "--repainting-end", "0.8",
            "--instruction", "Add strings",
            "--repaint-mode", "conservative",
            "--repaint-strength", "0.6",
        ]
    )
    assert parsed.task_type == "repaint"
    assert parsed.src_audio == str(src)
    assert parsed.repainting_start == pytest.approx(0.2)
    assert parsed.repainting_end == pytest.approx(0.8)
    assert parsed.instruction == "Add strings"
    assert parsed.repaint_mode == "conservative"
    assert parsed.repaint_strength == pytest.approx(0.6)

    # Pure runner check: non-text2music requires src_audio
    from arrietty.configs.training import TrainerConfig

    vendor = tmp_path / "vendor"
    (vendor / "checkpoints").mkdir(parents=True)
    rc_missing_src = RunConfig(
        project_name="test_missing_src",
        output_dir=tmp_path / "out",
        trainer=TrainerConfig(
            checkpoints_dir=vendor / "checkpoints",
            backend="acestep",
            vendor_repo=vendor,
            model_variant="acestep_v15_turbo",
        ),
        acestep=AcestepConfig(task_type="repaint"),
    )
    with pytest.raises(ConfigError):
        build_acestep_generate_commands(rc_missing_src, run_dir=tmp_path / "run_missing")

    # Pure runner check: Turbo variant MUST reject Base-only tasks (lego/extract/complete)
    rc_turbo_lego = RunConfig(
        project_name="test_turbo_lego",
        output_dir=tmp_path / "out",
        trainer=TrainerConfig(
            checkpoints_dir=vendor / "checkpoints",
            backend="acestep",
            vendor_repo=vendor,
            model_variant="acestep_v15_turbo",
        ),
        acestep=AcestepConfig(task_type="lego", src_audio=src),
    )
    with pytest.raises(ConfigError):
        build_acestep_generate_commands(rc_turbo_lego, run_dir=tmp_path / "run_turbo")

    # Base variant accepts lego and emits flags
    rc_base_lego = RunConfig(
        project_name="test_base_lego",
        output_dir=tmp_path / "out",
        trainer=TrainerConfig(
            checkpoints_dir=vendor / "checkpoints",
            backend="acestep",
            vendor_repo=vendor,
            model_variant="acestep_v15_base",
        ),
        acestep=AcestepConfig(
            task_type="lego",
            src_audio=src,
            repainting_start=0.2,
            repainting_end=0.8,
            instruction="Add cello",
        ),
    )
    cmd = build_acestep_generate_commands(rc_base_lego, run_dir=tmp_path / "run_base")[0]
    assert "--task-type" in cmd and "lego" in cmd
    assert "--src-audio" in cmd and str(src) in cmd
    assert "--instruction" in cmd and "Add cello" in cmd


# ---------------------------------------------------------------------------
# Wave 1B: Stem Contract, Staging Containment & Fail-Closed API
# ---------------------------------------------------------------------------

def test_expected_stems_for_variant_contract() -> None:
    fn = getattr(audio_midi_cfg, "expected_stems_for_variant", None)
    assert callable(fn), "configs.audio_midi.expected_stems_for_variant is missing"
    assert fn("bs_roformer", "bs_roformer_sw") == ("vocals", "drums", "bass", "other", "guitar", "piano")
    assert fn("bs_roformer", "bs_roformer_viperx_1297") == ("vocals", "other")
    assert fn("bs_roformer", "bs_roformer_ep_317_1297") == ("vocals", "other")
    assert len(fn("deformer", "deformer_m")) == 12


def test_daw_staging_containment_and_media_isolation(tmp_path: Path) -> None:
    assert "staging" in _WRITABLE_SUBDIRS, "'staging' must be in daw_project._WRITABLE_SUBDIRS"
    slug, _, _ = _seed_audio_project(tmp_path)
    staged = resolve_project_write_path(tmp_path, slug, "staging", "job_test_src.wav", overwrite=True)
    _write_sine_wav(staged, sec=0.2)
    assert staged.is_file()

    # Media endpoint MUST reject staging
    client = _make_client(tmp_path, manager=None)
    resp = client.get(f"/api/daw/projects/{slug}/media/staging/job_test_src.wav")
    assert resp.status_code == 400

    # Read helper with allowed_subdirs rejects staging
    sig = inspect.signature(resolve_project_read_path)
    assert "allowed_subdirs" in sig.parameters
    with pytest.raises(ConfigError):
        resolve_project_read_path(tmp_path, slug, "staging/job_test_src.wav", allowed_subdirs=("takes", "bounces"))

    # Symlink escape check (skip only if OS denies symlink creation without privilege)
    outside = tmp_path / "outside_secret.wav"
    _write_sine_wav(outside, sec=0.1)
    takes_dir = tmp_path / "projects" / slug / "takes"
    link_path = takes_dir / "evil.wav"
    try:
        os.symlink(outside, link_path)
    except OSError:
        pytest.skip("Symlink creation unavailable without elevation on this host")
    with pytest.raises(ConfigError):
        resolve_project_read_path(tmp_path, slug, "takes/evil.wav", allowed_subdirs=("takes", "bounces"))


def test_daw_ai_endpoints_fail_closed_503_without_manager(tmp_path: Path) -> None:
    slug, track_id, clip_id = _seed_audio_project(tmp_path)
    client = _make_client(tmp_path, manager=None)
    for path, payload in (
        (f"/api/daw/projects/{slug}/explode-stems", {"backend": "bs_roformer", "source_mode": "master"}),
        (f"/api/daw/projects/{slug}/extract-midi", {"backend": "basic_pitch", "source_mode": "master"}),
        (
            f"/api/daw/projects/{slug}/ai-action",
            {
                "track_id": track_id,
                "clip_id": clip_id,
                "action": "repaint",
                "start_sec": 0.2,
                "end_sec": 0.8,
                "backend_id": "acestep",
            },
        ),
    ):
        resp = client.post(path, json=payload, headers=_SAME_ORIGIN)
        assert resp.status_code == 503, f"Expected 503 fail-closed when manager=None on {path}, got {resp.status_code}"


# ---------------------------------------------------------------------------
# Wave 2: End-to-End DAW Job Lifecycle via HTTP API
# ---------------------------------------------------------------------------

def _wait_http_terminal(client: TestClient, slug: str, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/daw/projects/{slug}/jobs/{job_id}")
        assert resp.status_code == 200, f"Unexpected status {resp.status_code}: {resp.text}"
        last = resp.json()
        if last.get("status") in ("succeeded", "failed", "cancelled"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout}s; last={last}")


def test_daw_jobs_explode_stems_6stem_2stem_and_deformer_alias(tmp_path: Path) -> None:
    slug, track_id, clip_id = _seed_audio_project(tmp_path, "song_a")
    _seed_audio_project(tmp_path, "song_b")
    fake_mgr = _FakeTrainerManager(delay_sec=0.03)
    client = _make_client(tmp_path, manager=fake_mgr)

    # 1. BS-RoFormer SW 6-stem
    r1 = client.post(
        f"/api/daw/projects/{slug}/explode-stems",
        json={"backend": "bs_roformer", "variant": "bs_roformer_sw", "track_id": track_id, "clip_id": clip_id, "source_mode": "clip"},
        headers=_SAME_ORIGIN,
    )
    assert r1.status_code == 202, r1.text
    job1 = r1.json()
    assert "job_id" in job1 and "run_id" in job1
    assert len(job1["expected_stems"]) == 6
    done1 = _wait_http_terminal(client, slug, job1["job_id"])
    assert done1["status"] == "succeeded", done1
    assert "document" in done1
    assert len(done1["document"]["tracks"]) == 2 + 6

    # Cross-slug isolation: song_b MUST NOT see or cancel song_a's job
    assert client.get(f"/api/daw/projects/song_b/jobs/{job1['job_id']}").status_code == 404
    assert client.post(f"/api/daw/projects/song_b/jobs/{job1['job_id']}/cancel", headers=_SAME_ORIGIN).status_code == 404

    # Observational GET: repeated GET does not increment revision
    rev_before = load_daw_project(tmp_path, slug).revision
    assert client.get(f"/api/daw/projects/{slug}/jobs/{job1['job_id']}").status_code == 200
    assert load_daw_project(tmp_path, slug).revision == rev_before

    # 2. Two-stem BS-RoFormer
    r2 = client.post(
        f"/api/daw/projects/{slug}/explode-stems",
        json={"backend": "bs_roformer", "variant": "bs_roformer_viperx_1297", "source_mode": "master"},
        headers=_SAME_ORIGIN,
    )
    assert r2.status_code == 202, r2.text
    done2 = _wait_http_terminal(client, slug, r2.json()["job_id"])
    assert done2["status"] == "succeeded", done2
    assert len(done2["expected_stems"]) == 2

    # 3. DeFormer 12-stem alias -> deformer_m
    r3 = client.post(
        f"/api/daw/projects/{slug}/explode-stems",
        json={"backend": "deformer", "variant": "deformer_12stem", "track_id": track_id, "clip_id": clip_id, "source_mode": "clip"},
        headers=_SAME_ORIGIN,
    )
    assert r3.status_code == 202, r3.text
    assert r3.json()["variant"] == "deformer_m"
    done3 = _wait_http_terminal(client, slug, r3.json()["job_id"])
    assert done3["status"] == "succeeded", done3
    assert len(done3["expected_stems"]) == 12


def test_daw_jobs_extract_midi_basic_pitch_and_yourmt3(tmp_path: Path) -> None:
    slug, track_id, clip_id = _seed_audio_project(tmp_path)
    fake_mgr = _FakeTrainerManager(delay_sec=0.03)
    client = _make_client(tmp_path, manager=fake_mgr)

    for backend in ("basic_pitch", "yourmt3_plus"):
        r = client.post(
            f"/api/daw/projects/{slug}/extract-midi",
            json={"backend": backend, "track_id": track_id, "clip_id": clip_id, "source_mode": "clip"},
            headers=_SAME_ORIGIN,
        )
        assert r.status_code == 202, r.text
        done = _wait_http_terminal(client, slug, r.json()["job_id"])
        assert done["status"] == "succeeded", done
        midi_tracks = [t for t in done["document"]["tracks"] if t["kind"] == "midi"]
        newest = midi_tracks[-1]
        take = newest["clips"][0]["takes"][0]
        assert take["midi_path"].startswith("takes/midi_")
        assert len(take["notes"]) >= 1


def test_daw_jobs_ai_action_validation_and_non_destructive_splice(tmp_path: Path) -> None:
    slug, track_id, clip_id = _seed_audio_project(tmp_path)
    fake_mgr = _FakeTrainerManager(delay_sec=0.03)
    client = _make_client(tmp_path, manager=fake_mgr)

    # Unsupported backend -> 400
    assert client.post(
        f"/api/daw/projects/{slug}/ai-action",
        json={"track_id": track_id, "clip_id": clip_id, "action": "repaint", "start_sec": 0.2, "end_sec": 0.8, "backend_id": "qwen3_tts"},
        headers=_SAME_ORIGIN,
    ).status_code == 400

    # Untrusted upstream_source / checkpoint_path rejected -> 400
    assert client.post(
        f"/api/daw/projects/{slug}/explode-stems",
        json={"backend": "deformer", "source_mode": "master", "upstream_source": "/tmp/evil"},
        headers=_SAME_ORIGIN,
    ).status_code == 400

    # Explicit clip mode on MIDI clip -> 400 (no silent master fallback)
    assert client.post(
        f"/api/daw/projects/{slug}/ai-action",
        json={"track_id": "trk_midi", "clip_id": "clip_midi", "source_mode": "clip", "action": "repaint", "start_sec": 0.2, "end_sec": 0.8, "backend_id": "acestep"},
        headers=_SAME_ORIGIN,
    ).status_code == 400

    # Turbo variant + Base-only action (lego_add) -> 400
    assert client.post(
        f"/api/daw/projects/{slug}/ai-action",
        json={"track_id": track_id, "clip_id": clip_id, "action": "lego_add", "start_sec": 0.2, "end_sec": 0.8, "backend_id": "acestep", "model_variant": "acestep_v15_turbo"},
        headers=_SAME_ORIGIN,
    ).status_code == 400

    # Overflowing JSON integer start_sec -> 400 (never 500)
    assert client.post(
        f"/api/daw/projects/{slug}/ai-action",
        content=f'{{"track_id":"{track_id}","clip_id":"{clip_id}","action":"repaint","start_sec":{10**400},"end_sec":1.0,"backend_id":"acestep"}}',
        headers={**_SAME_ORIGIN, "content-type": "application/json"},
    ).status_code == 400

    # Valid repaint: preserves samples outside [0.5, 1.0]
    r = client.post(
        f"/api/daw/projects/{slug}/ai-action",
        json={
            "track_id": track_id,
            "clip_id": clip_id,
            "source_mode": "clip",
            "action": "repaint",
            "start_sec": 0.5,
            "end_sec": 1.0,
            "backend_id": "acestep",
            "prompt": "bright lead",
        },
        headers=_SAME_ORIGIN,
    )
    assert r.status_code == 202, r.text
    done = _wait_http_terminal(client, slug, r.json()["job_id"])
    assert done["status"] == "succeeded", done
    doc = load_daw_project(tmp_path, slug)
    lead_clip = doc.tracks[0].clips[0]
    assert len(lead_clip.takes) == 2
    assert lead_clip.active_take_id != "take_orig"

    orig_wav, _ = sf.read(str(resolve_project_read_path(tmp_path, slug, "takes/lead.wav")), dtype="float32")
    new_wav, sr = sf.read(str(resolve_project_read_path(tmp_path, slug, lead_clip.active_take.audio_path)), dtype="float32")
    # Unchanged outside [0.5, 1.0] (with margin for 10ms crossfade)
    assert np.allclose(orig_wav[: int(0.45 * sr)], new_wav[: int(0.45 * sr)], atol=1e-4)
    assert np.allclose(orig_wav[int(1.05 * sr) :], new_wav[int(1.05 * sr) :], atol=1e-4)
    # Changed inside [0.6, 0.9]
    assert not np.allclose(orig_wav[int(0.6 * sr) : int(0.9 * sr)], new_wav[int(0.6 * sr) : int(0.9 * sr)], atol=1e-2)


def test_daw_jobs_cancel_prevents_apply_and_is_idempotent(tmp_path: Path) -> None:
    slug, track_id, clip_id = _seed_audio_project(tmp_path)
    hold = threading.Event()
    fake_mgr = _FakeTrainerManager(hold_event=hold)
    client = _make_client(tmp_path, manager=fake_mgr)

    r = client.post(
        f"/api/daw/projects/{slug}/explode-stems",
        json={"backend": "bs_roformer", "variant": "bs_roformer_viperx_1297", "track_id": track_id, "clip_id": clip_id, "source_mode": "clip"},
        headers=_SAME_ORIGIN,
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    rev_before = load_daw_project(tmp_path, slug).revision

    # Cancel while running
    c = client.post(f"/api/daw/projects/{slug}/jobs/{job_id}/cancel", headers=_SAME_ORIGIN)
    assert c.status_code == 200, c.text
    assert c.json()["status"] == "cancelled"
    hold.set()
    time.sleep(0.15)
    # Must NEVER have applied after cancel
    assert load_daw_project(tmp_path, slug).revision == rev_before
    after = client.get(f"/api/daw/projects/{slug}/jobs/{job_id}").json()
    assert after["status"] == "cancelled"


def test_daw_jobs_torch_free_import() -> None:
    spec = importlib.util.find_spec("arrietty.daw_jobs")
    assert spec is not None, "arrietty.daw_jobs module not implemented yet"
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['torchaudio'] = None; "
        "import arrietty.daw_jobs, arrietty.api_studio_daw, arrietty.acestep_runner; "
        "print('TORCH_FREE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "TORCH_FREE_OK" in proc.stdout, proc.stderr


def test_daw_jobs_rejects_lego_remove_and_invalid_repaint_params(tmp_path: Path) -> None:
    from arrietty.config_base import ConfigError
    from arrietty.daw_jobs import DawJobManager

    slug, _, _ = _seed_audio_project(tmp_path)
    mgr = DawJobManager(tmp_path, _FakeTrainerManager(delay_sec=0.02), poll_interval_sec=0.02)

    with pytest.raises(ConfigError, match="lego_remove"):
        mgr.submit_ai_action(slug, action="lego_remove", start_sec=0.2, end_sec=0.6)
    with pytest.raises(ConfigError, match="repaint_mode"):
        mgr.submit_ai_action(slug, action="repaint", start_sec=0.2, end_sec=0.6, repaint_mode="invalid")
    with pytest.raises(ConfigError, match="repaint_strength"):
        mgr.submit_ai_action(slug, action="repaint", start_sec=0.2, end_sec=0.6, repaint_strength=float("nan"))
    with pytest.raises(ConfigError, match="repaint_strength"):
        mgr.submit_ai_action(slug, action="repaint", start_sec=0.2, end_sec=0.6, repaint_strength=1.5)


def test_daw_jobs_watcher_survives_poll_exception_and_unknown_status(tmp_path: Path) -> None:
    from arrietty.daw_jobs import DawJobManager

    slug, track_id, clip_id = _seed_audio_project(tmp_path)

    class _FlakyManager(_FakeTrainerManager):
        def __init__(self, root: Path) -> None:
            super().__init__(delay_sec=0.02)
            self.root = root
            self._order: list[str] = []

        def start_run(self, config: RunConfig, **kwargs: Any) -> _FakeRunRecord:
            rec = super().start_run(config, **kwargs)
            self._order.append(rec.run_id)
            return rec

        def get_run(self, run_id: str) -> dict[str, Any]:
            idx = self._order.index(run_id) if run_id in self._order else -1
            if idx == 0:
                raise RuntimeError("transient registry fault")
            if idx == 1:
                return {"run_id": run_id, "status": "mystery_state", "output_dir": str(self.root)}
            return super().get_run(run_id)

    fake = _FlakyManager(tmp_path)
    mgr = DawJobManager(tmp_path, fake, poll_interval_sec=0.02)

    j1 = mgr.submit_ai_action(
        slug,
        action="repaint",
        track_id=track_id,
        clip_id=clip_id,
        start_sec=0.2,
        end_sec=0.6,
    )
    r1 = mgr.wait_for_job(j1.job_id, timeout=3.0)
    assert r1 is not None and r1.status == "failed"
    assert "watcher error" in (r1.error or "").lower()

    # Watcher thread must STILL be alive and mark unknown statuses as failed
    j2 = mgr.submit_ai_action(
        slug,
        action="repaint",
        track_id=track_id,
        clip_id=clip_id,
        start_sec=0.2,
        end_sec=0.6,
    )
    r2 = mgr.wait_for_job(j2.job_id, timeout=3.0)
    assert r2 is not None and r2.status == "failed"
    assert "mystery_state" in (r2.error or "")

    # And a normal third job must still succeed on the same watcher
    j3 = mgr.submit_ai_action(
        slug,
        action="repaint",
        track_id=track_id,
        clip_id=clip_id,
        start_sec=0.2,
        end_sec=0.6,
    )
    r3 = mgr.wait_for_job(j3.job_id, timeout=5.0)
    assert r3 is not None and r3.status == "succeeded"


def test_daw_jobs_trimmed_clip_offset_repaint_extend_and_cover(tmp_path: Path) -> None:
    from dataclasses import replace
    import numpy as np
    import soundfile as sf
    from arrietty.daw_job_apply import apply_ai_action_output
    from arrietty.daw_jobs import DawJobRecord
    from arrietty.daw_project import load_daw_project, save_daw_project

    slug, _, _ = _seed_audio_project(tmp_path)
    sr = 48_000
    # Write a 4.0s source file with distinct amplitudes per second: 0.1, 0.2, 0.3, 0.4
    doc = load_daw_project(tmp_path, slug)
    take_path = tmp_path / "projects" / slug / doc.tracks[0].clips[0].active_take.audio_path
    full_audio = np.concatenate(
        [np.full((sr, 2), amp, dtype=np.float32) for amp in (0.1, 0.2, 0.3, 0.4)], axis=0
    )
    sf.write(str(take_path), full_audio, sr, subtype="PCM_24")

    # Trim clip: offset=1.5s, duration=1.5s (visible audio is [1.5s .. 3.0s]), placed at start=0.0s
    clip = doc.tracks[0].clips[0]
    trimmed = replace(clip, offset_sec=1.5, duration_sec=1.5)
    doc = replace(doc, tracks=(replace(doc.tracks[0], clips=(trimmed,)),))
    save_daw_project(tmp_path, doc, expected_revision=doc.revision)

    # 1. Repaint [0.5s .. 1.0s] on timeline => [2.0s .. 2.5s] inside source audio
    run_dir = tmp_path / "run_repaint"
    run_dir.mkdir()
    gen_full = np.full((4 * sr, 2), 0.05, dtype=np.float32)
    gen_full[2 * sr : int(2.5 * sr)] = 0.75
    sf.write(str(run_dir / "out.wav"), gen_full, sr, subtype="PCM_24")
    job_r = DawJobRecord(
        job_id="job_r", slug=slug, run_id="r1", action="ai_action", backend="acestep", variant="turbo",
        context={
            "track_id": doc.tracks[0].id, "clip_id": clip.id,
            "ai_action": "repaint", "start_sec": 0.5, "end_sec": 1.0,
        },
    )
    apply_ai_action_output(tmp_path, job_r, run_dir, [])
    doc_r = load_daw_project(tmp_path, slug)
    out_r, _ = sf.read(str(tmp_path / "projects" / slug / doc_r.tracks[0].clips[0].active_take.audio_path))
    assert abs(float(np.mean(out_r[int(2.2 * sr) : int(2.3 * sr)])) - 0.75) < 0.02
    assert abs(float(np.mean(out_r[int(1.6 * sr) : int(1.7 * sr)])) - 0.20) < 0.02

    # 2. Extend by 0.5s must append after clip_end (3.0s), NOT after full file (4.0s)
    run_ext = tmp_path / "run_ext"
    run_ext.mkdir()
    sf.write(str(run_ext / "ext.wav"), np.full((int(0.5 * sr), 2), 0.6, dtype=np.float32), sr, subtype="PCM_24")
    job_e = DawJobRecord(
        job_id="job_e", slug=slug, run_id="r2", action="ai_action", backend="acestep", variant="base",
        context={
            "track_id": doc.tracks[0].id, "clip_id": clip.id,
            "ai_action": "extend", "start_sec": 1.5, "end_sec": 2.0,
        },
    )
    apply_ai_action_output(tmp_path, job_e, run_ext, [])
    doc_e = load_daw_project(tmp_path, slug)
    clip_e = doc_e.tracks[0].clips[0]
    assert 1.9 <= clip_e.duration_sec <= 2.05

    # 3. Cover on offset_sec=1.5s clip preserves offset alignment so playback starts at cover[0]
    run_cov = tmp_path / "run_cov"
    run_cov.mkdir()
    sf.write(str(run_cov / "cov.wav"), np.full((int(1.2 * sr), 2), 0.55, dtype=np.float32), sr, subtype="PCM_24")
    job_c = DawJobRecord(
        job_id="job_c", slug=slug, run_id="r3", action="ai_action", backend="acestep", variant="turbo",
        context={
            "track_id": doc.tracks[0].id, "clip_id": clip.id,
            "ai_action": "cover", "start_sec": 0.0, "end_sec": 1.2,
        },
    )
    apply_ai_action_output(tmp_path, job_c, run_cov, [])
    doc_c = load_daw_project(tmp_path, slug)
    clip_c = doc_c.tracks[0].clips[0]
    assert abs(clip_c.duration_sec - 1.2) < 0.05
    out_c, _ = sf.read(str(tmp_path / "projects" / slug / clip_c.active_take.audio_path))
    assert abs(float(np.mean(out_c[int(1.6 * sr) : int(2.6 * sr)])) - 0.55) < 0.02
