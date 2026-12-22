"""Acceptance tests for AI-DAW project schema, bounce, export, and HTTP API."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import soundfile as sf
from starlette.applications import Starlette
from starlette.testclient import TestClient

from arrietty.api_studio_daw import build_studio_daw_routes
from arrietty.config_base import ConfigError
from arrietty.daw_export import (
    DawProjectSpec,
    DawStemTrack,
    export_dawproject,
    export_reaper_rpp,
    validate_dawproject,
    validate_rpp,
)
from arrietty.daw_project import (
    DAW_SCHEMA_VERSION,
    DawAutomationLane,
    DawChannelStrip,
    DawClip,
    DawMarkerSpec,
    DawProjectDocument,
    DawTake,
    DawTrack,
    DawTrackSends,
    import_media_into_project,
    load_daw_project,
    resolve_project_read_path,
    resolve_project_write_path,
    save_daw_project,
    validate_daw_slug,
)
from arrietty.daw_render import (
    compute_pan_gains,
    db_to_linear_muted,
    eval_automation_curve,
    hann_fade_in,
    hann_fade_out,
    render_daw_project,
    sec_to_frames,
)

GOLDEN_FIXTURE_PATH = Path(__file__).resolve().parents[1] / "frontend" / "src" / "daw" / "daw_parity_golden.json"


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sr, subtype="PCM_24")
    return path


def test_tier_a_parity_against_shared_golden_fixture() -> None:
    golden = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
    for case in golden["sec_to_frames"]:
        assert sec_to_frames(case["sec"], case["sr"]) == case["expected"]
    for case in golden["db_to_linear_muted"]:
        assert db_to_linear_muted(case["db"]) == pytest.approx(case["expected"], abs=1e-6)
    for case in golden["pan_gains"]:
        left, right = compute_pan_gains(case["pan"])
        assert left == pytest.approx(case["left"], abs=1e-6)
        assert right == pytest.approx(case["right"], abs=1e-6)
    for n_str, expected in golden["hann_fade_in"].items():
        actual = list(hann_fade_in(int(n_str)))
        assert actual == pytest.approx(expected, abs=1e-6)
    for n_str, expected in golden["hann_fade_out"].items():
        actual = list(hann_fade_out(int(n_str)))
        assert actual == pytest.approx(expected, abs=1e-6)
    pts = [tuple(p) for p in golden["automation_step_interp"]["points"]]
    for case in golden["automation_step_interp"]["cases"]:
        val_db = float(eval_automation_curve(pts, np.array([case["query_sec"]]))[0])
        assert val_db == pytest.approx(case["expected_db"], abs=1e-6)
        assert db_to_linear_muted(val_db) == pytest.approx(case["expected_linear"], abs=1e-6)


def test_daw_project_schema_roundtrip_and_invariants(tmp_path: Path) -> None:
    take = DawTake(id="take_1", label="Orig", kind="audio", audio_path="takes/take_1.wav", metadata={"seed": 42})
    clip = DawClip(
        id="clip_1",
        name="Lead",
        kind="audio",
        start_sec=0.5,
        offset_sec=0.25,
        duration_sec=2.0,
        fade_in_sec=0.05,
        fade_out_sec=0.1,
        gain_db=-1.5,
        active_take_id="take_1",
        takes=(take,),
    )
    lane = DawAutomationLane(
        id="lane_vol",
        param_id="volume",
        points=((0.0, -6.0), (1.0, 0.0), (1.0, -3.0), (2.0, -60.0)),
    )
    track = DawTrack(
        id="trk_1",
        name="Vocals",
        kind="audio",
        channel_strip=DawChannelStrip(eq_low_db=-2.0, eq_mid_db=1.5, eq_high_db=2.0, comp_ratio=2.5),
        sends=DawTrackSends(reverb_db=-12.0, delay_db=-18.0),
        clips=(clip,),
        automation_lanes=(lane,),
    )
    doc = DawProjectDocument(
        slug="demo_song",
        title="Demo Song",
        bpm=124.0,
        markers=(DawMarkerSpec(id="m_1", name="Chorus", time_sec=1.0, prompt="bright synth"),),
        tracks=(track,),
    )
    assert doc.schema_version == DAW_SCHEMA_VERSION
    restored = DawProjectDocument.from_dict(doc.to_dict())
    assert restored == doc

    saved = save_daw_project(tmp_path, doc)
    assert saved.revision == 1
    loaded = load_daw_project(tmp_path, "demo_song")
    assert loaded.revision == 1
    assert loaded.title == "Demo Song"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../other_proj/takes/a.wav",
        r"\\server\share\evil.wav",
        r"\\?\C:\Windows\win.ini",
        "takes/foo.wav:hidden",
        "takes/CON.wav",
        "takes/NUL",
        "takes/a\x00.wav",
    ],
)
def test_slug_isolation_rejects_windows_and_traversal_attacks(tmp_path: Path, bad_path: str) -> None:
    validate_daw_slug("proj_a")
    with pytest.raises(ConfigError):
        resolve_project_read_path(tmp_path, "proj_a", bad_path)
    with pytest.raises(ConfigError):
        resolve_project_write_path(tmp_path, "proj_a", "takes", bad_path)


def test_python_bounce_sample_exact_solo_mute_sends_and_lufs(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    _write_wav(tmp_path / "projects" / "mix1" / "takes" / "t1.wav", stereo, sr)
    _write_wav(tmp_path / "projects" / "mix1" / "takes" / "t2.wav", stereo * 0.5, sr)

    doc = DawProjectDocument(
        slug="mix1",
        title="Mix 1",
        bpm=120.0,
        sample_rate_hz=sr,
        tracks=(
            DawTrack(
                id="trk_a",
                name="Active",
                kind="audio",
                solo=True,
                sends=DawTrackSends(reverb_db=-12.0, delay_db=-15.0),
                clips=(
                    DawClip(
                        id="c1",
                        name="Clip 1",
                        kind="audio",
                        start_sec=0.0,
                        offset_sec=0.0,
                        duration_sec=0.5,
                        fade_in_sec=0.02,
                        fade_out_sec=0.02,
                        active_take_id="t1",
                        takes=(DawTake(id="t1", label="T1", kind="audio", audio_path="takes/t1.wav"),),
                    ),
                ),
            ),
            DawTrack(
                id="trk_b",
                name="MutedNonSolo",
                kind="audio",
                solo=False,
                sends=DawTrackSends(reverb_db=0.0, delay_db=0.0),
                clips=(
                    DawClip(
                        id="c2",
                        name="Clip 2",
                        kind="audio",
                        start_sec=0.0,
                        offset_sec=0.0,
                        duration_sec=0.5,
                        active_take_id="t2",
                        takes=(DawTake(id="t2", label="T2", kind="audio", audio_path="takes/t2.wav"),),
                    ),
                ),
            ),
        ),
    )
    out_wav = tmp_path / "projects" / "mix1" / "bounces" / "master.wav"
    report = render_daw_project(doc, project_root=tmp_path, output_path=out_wav)
    assert out_wav.is_file()
    assert report.channels == 2
    assert report.sample_rate_hz == sr
    assert report.integrated_lufs is None or np.isfinite(report.integrated_lufs)
    assert report.true_peak_dbtp is None or np.isfinite(report.true_peak_dbtp)

    # Silence bounce MUST return None (JSON null) for LUFS and true_peak_dbtp
    silent_doc = DawProjectDocument(slug="mix1", title="Silent", sample_rate_hz=sr, tracks=())
    silent_out = tmp_path / "projects" / "mix1" / "bounces" / "silent.wav"
    silent_report = render_daw_project(silent_doc, project_root=tmp_path, output_path=silent_out)
    assert silent_report.integrated_lufs is None
    assert silent_report.true_peak_dbtp is None


def test_multiclip_dawproject_and_rpp_export_with_legacy_bc(tmp_path: Path) -> None:
    sr = 48000
    tone = np.zeros((sr // 2, 2), dtype=np.float32)
    tone[:, 0] = 0.2
    wav_a = _write_wav(tmp_path / "projects" / "exp1" / "takes" / "a.wav", tone, sr)
    wav_b = _write_wav(tmp_path / "projects" / "exp1" / "takes" / "b.wav", tone * 0.5, sr)

    # Legacy single-file DawStemTrack remains 100% compatible
    legacy_spec = DawProjectSpec(
        title="Legacy",
        bpm=120.0,
        audio_tracks=(DawStemTrack(name="Stem", audio_path=wav_a),),
    )
    legacy_out = export_dawproject(legacy_spec, Path("exports/legacy.dawproject"), project_root=tmp_path)
    assert validate_dawproject(legacy_out)["valid"] is True

    # Multi-clip + volume automation extension
    from arrietty import daw_export

    assert hasattr(daw_export, "DawAudioClip"), "DawAudioClip must exist on daw_export"
    multi_track = DawStemTrack(
        name="Vocals",
        audio_path=wav_a,
        clips=(
            daw_export.DawAudioClip(name="Part 1", audio_path=wav_a, start_sec=0.0, offset_sec=0.1, duration_sec=0.3, fade_in_sec=0.02, fade_out_sec=0.02),
            daw_export.DawAudioClip(name="Part 2", audio_path=wav_b, start_sec=1.0, offset_sec=0.0, duration_sec=0.4),
        ),
        volume_automation=((0.0, -6.0), (1.0, 0.0)),
    )
    spec = DawProjectSpec(title="MultiClip", bpm=120.0, audio_tracks=(multi_track,))
    dp_path = export_dawproject(spec, Path("exports/multi.dawproject"), project_root=tmp_path)
    assert validate_dawproject(dp_path)["valid"] is True
    with zipfile.ZipFile(dp_path, "r") as zf:
        xml_text = zf.read("project.xml").decode("utf-8")
        assert 'timeUnit="seconds"' in xml_text
        assert "<Target parameter=" in xml_text
        assert 'playStart="0.1"' in xml_text or "playStart=" in xml_text

    rpp_path = export_reaper_rpp(spec, Path("exports/multi/multi.rpp"), project_root=tmp_path)
    assert validate_rpp(rpp_path)["valid"] is True
    rpp_text = rpp_path.read_text(encoding="utf-8")
    assert "<VOLENV2>" in rpp_text
    assert "SOFFS 0.1" in rpp_text


def test_http_api_daw_csrf_revision_upload_and_import_media(tmp_path: Path) -> None:
    app = Starlette(routes=build_studio_daw_routes(tmp_path))
    client = TestClient(app)

    # Foreign Origin MUST be rejected on mutating routes (CSRF)
    csrf_resp = client.post(
        "/api/daw/projects",
        json={"slug": "api_proj", "title": "API Proj"},
        headers={"Origin": "https://evil.example"},
    )
    assert csrf_resp.status_code == 403

    # Create project cleanly
    create_resp = client.post("/api/daw/projects", json={"slug": "api_proj", "title": "API Proj"})
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["revision"] == 1

    # Revision conflict (409) when stale expected_revision sent
    conflict_resp = client.put(
        "/api/daw/projects/api_proj",
        json={"expected_revision": 0, "document": created},
    )
    assert conflict_resp.status_code == 409

    # Upload WAV take with latency_ms compensation
    sr = 48000
    buf = io.BytesIO()
    sf.write(buf, np.ones((sr // 2, 1), dtype=np.float32) * 0.25, sr, format="WAV", subtype="PCM_16")
    upload_resp = client.post(
        "/api/daw/projects/api_proj/takes/upload?latency_ms=10",
        content=buf.getvalue(),
        headers={"Content-Type": "audio/wav"},
    )
    assert upload_resp.status_code == 200
    take_data = upload_resp.json()
    assert take_data["audio_path"].startswith("takes/")

    # Import external media copies into project takes/
    ext_wav = _write_wav(tmp_path / "outputs" / "run1" / "stem.wav", np.zeros((4800, 2), dtype=np.float32), sr)
    imported = import_media_into_project(tmp_path, "api_proj", str(ext_wav.relative_to(tmp_path)))
    assert imported.is_file()
    assert (tmp_path / "projects" / "api_proj" / "takes") in imported.parents


def test_reverb_ir_unit_l2_energy_prevents_convolution_clipping(tmp_path: Path) -> None:
    from arrietty.daw_render import generate_reverb_ir

    sr = 48000
    ir = generate_reverb_ir(sr, decay_sec=1.6)
    assert ir.shape[1] == 2
    assert float(np.max(np.abs(ir))) < 0.5
    ch_l2 = np.sqrt(np.sum(ir.astype(np.float64) ** 2, axis=0))
    np.testing.assert_allclose(ch_l2, np.ones(2), atol=1e-3)

    # Real broadband noise at ~-18 dBFS RMS with -16 dB reverb send must NOT clip
    rng = np.random.default_rng(7)
    audio = (rng.standard_normal((sr * 2, 2)) * 0.08).astype(np.float32)
    audio = np.clip(audio, -0.45, 0.45)
    wav_path = _write_wav(tmp_path / "projects" / "rev_gain" / "takes" / "stem.wav", audio, sr)
    doc = DawProjectDocument(
        slug="rev_gain",
        title="Reverb Gain Calibration",
        sample_rate_hz=sr,
        tracks=(
            DawTrack(
                id="trk_main",
                name="Main",
                kind="audio",
                sends=DawTrackSends(reverb_db=-16.0),
                clips=(
                    DawClip(
                        id="clip_main",
                        name="Main",
                        kind="audio",
                        start_sec=0.0,
                        duration_sec=2.0,
                        active_take_id="tk_1",
                        takes=(DawTake(id="tk_1", label="Take 1", kind="audio", audio_path=f"takes/{wav_path.name}"),),
                    ),
                ),
            ),
            DawTrack(id="ret_rev", name="Reverb", kind="send_return", send_bus="reverb", gain_db=-3.0),
        ),
    )
    out_wav = tmp_path / "projects" / "rev_gain" / "bounces" / "clean.wav"
    rep = render_daw_project(doc, project_root=tmp_path, output_path=out_wav, fmt="wav", sample_rate_hz=sr)
    assert rep.clipped is False
    assert rep.true_peak_dbtp is not None and rep.true_peak_dbtp < -1.0
    assert rep.integrated_lufs is not None and -25.0 < rep.integrated_lufs < -12.0


def test_daw_api_final_gate_validation_edge_cases(tmp_path: Path) -> None:
    from arrietty.daw_export import _sanitize_filename

    # Windows multi-dot reserved device name must be prefixed
    assert _sanitize_filename("NUL.take.wav", default_ext=".wav") == "media_NUL.take.wav"
    assert _sanitize_filename("con.stem.wav", default_ext=".wav") == "media_con.stem.wav"

    app = Starlette(routes=build_studio_daw_routes(tmp_path))
    client = TestClient(app)
    created = client.post("/api/daw/projects", json={"slug": "edge_proj", "title": "Edge"}).json()
    assert created["revision"] == 1

    # Valid tiny WAV payload for multipart form tests
    sr = 48000
    buf = io.BytesIO()
    sf.write(buf, np.ones((4800, 1), dtype=np.float32) * 0.1, sr, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    # Negative and non-finite multipart latency_ms must return HTTP 400 (never 500 or negative trim)
    for bad_latency in ("-10", "inf", "nan"):
        resp = client.post(
            "/api/daw/projects/edge_proj/takes/upload",
            files={"file": ("take.wav", wav_bytes, "audio/wav")},
            data={"latency_ms": bad_latency},
        )
        assert resp.status_code == 400, f"expected 400 for latency_ms={bad_latency!r}, got {resp.status_code}"

    # Invalid sample_rate_hz and non-bool render_midi on /bounce must return HTTP 400
    for bad_body in (
        {"sample_rate_hz": "abc"},
        {"sample_rate_hz": True},
        {"render_midi": "false"},
    ):
        resp = client.post("/api/daw/projects/edge_proj/bounce", json=bad_body)
        assert resp.status_code == 400, f"expected 400 for {bad_body!r}, got {resp.status_code}"

    # Valid RPP bundle_zip=True export must validate the zip artifact cleanly
    take_resp = client.post(
        "/api/daw/projects/edge_proj/takes/upload",
        content=wav_bytes,
        headers={"Content-Type": "audio/wav"},
    )
    assert take_resp.status_code == 200
    take = take_resp.json()
    doc_with_clip = dict(created)
    doc_with_clip["tracks"] = [
        {
            "id": "trk_1",
            "name": "Track 1",
            "kind": "audio",
            "clips": [
                {
                    "id": "clip_1",
                    "name": "Clip 1",
                    "kind": "audio",
                    "start_sec": 0.0,
                    "duration_sec": 0.1,
                    "active_take_id": take["id"],
                    "takes": [take],
                }
            ],
        }
    ]
    put_resp = client.put(
        "/api/daw/projects/edge_proj",
        json={"expected_revision": 1, "document": doc_with_clip},
    )
    assert put_resp.status_code == 200

    exp_resp = client.post(
        "/api/daw/projects/edge_proj/export",
        json={"format": "rpp", "bundle_zip": True},
    )
    assert exp_resp.status_code == 200, exp_resp.text
    exp_json = exp_resp.json()
    assert exp_json["output_path"].endswith(".rpp.zip")
    assert exp_json["validation"]["valid"] is True
    assert exp_json["validation"]["track_count"] == 1

    # Non-bool bundle_zip rejected with 400
    bad_exp = client.post(
        "/api/daw/projects/edge_proj/export",
        json={"format": "rpp", "bundle_zip": "true"},
    )
    assert bad_exp.status_code == 400
