"""Unit and graph-execution tests for the 6 DSP effect & export utility nodes."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from arrietty import audio_dsp_fx
from arrietty.artifact_contracts import AudioRef, Provenance
from arrietty.config import ConfigError
from arrietty.graph import compile_graph_spec, graph_catalog
from arrietty.training.audio_utilities import execute_audio_utility


def _sine(freq_hz: float, duration_sec: float = 0.5, rate: int = 24000, amp: float = 0.35, stereo: bool = True) -> np.ndarray:
    t = np.arange(int(round(duration_sec * rate)), dtype=np.float64) / rate
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if not stereo:
        return wave
    return np.column_stack((wave, wave * 0.8))


def _write_wav(path: Path, samples: np.ndarray, rate: int = 24000) -> Path:
    sf.write(path, samples, rate, subtype="PCM_24")
    return path


def test_parametric_eq_mono_and_stereo_shapes_and_frequency_response() -> None:
    rate = 24000
    low = _sine(80.0, 0.4, rate, amp=0.25, stereo=False)
    high = _sine(6000.0, 0.4, rate, amp=0.25, stereo=False)
    mono = (low + high).astype(np.float32)

    out_mono, rep_mono = audio_dsp_fx.parametric_eq(mono, rate, hpf_hz=300.0, high_gain_db=6.0)
    assert out_mono.shape == mono.shape
    assert np.isfinite(out_mono).all()
    assert "hpf" in rep_mono["active_bands"]
    assert "high_shelf" in rep_mono["active_bands"]
    assert rep_mono["sample_rate_hz"] == rate
    assert rep_mono["channels"] == 1

    # HPF at 300 Hz strongly attenuates 80 Hz tone relative to untouched signal
    low_only_out, _ = audio_dsp_fx.parametric_eq(low, rate, hpf_hz=400.0)
    assert float(np.sqrt(np.mean(low_only_out**2))) < 0.3 * float(np.sqrt(np.mean(low**2)))

    # Stereo preserves 2D shape & flat 0 dB EQ is near-identity
    stereo = _sine(440.0, 0.3, rate, amp=0.3, stereo=True)
    flat, rep_flat = audio_dsp_fx.parametric_eq(stereo, rate)
    assert flat.shape == stereo.shape
    assert rep_flat["active_bands"] == []
    assert np.allclose(flat, stereo, atol=1e-5)


def test_dynamics_compressor_and_true_peak_limiter() -> None:
    rate = 24000
    loud = _sine(440.0, 0.5, rate, amp=0.95, stereo=True)
    out, rep = audio_dsp_fx.dynamics_process(
        loud,
        rate,
        threshold_db=-20.0,
        ratio=4.0,
        knee_db=4.0,
        makeup_gain_db=18.0,
        limiter_enabled=True,
        peak_limit_dbtp=-1.0,
        lookahead_ms=5.0,
    )
    assert out.shape == loud.shape
    assert np.isfinite(out).all()
    assert rep["compressor_engaged"] is True
    assert rep["max_gain_reduction_db"] > 3.0
    assert rep["limiter_engaged"] is True
    assert rep["true_peak_dbtp"] is not None
    assert rep["true_peak_dbtp"] <= -0.85

    # Mono 1D input works cleanly without IndexError
    mono = _sine(330.0, 0.4, rate, amp=0.5, stereo=False)
    out_m, rep_m = audio_dsp_fx.dynamics_process(mono, rate, threshold_db=-20.0, ratio=4.0)
    assert out_m.shape == mono.shape
    assert np.isfinite(out_m).all()
    assert rep_m["channels"] == 1


def test_time_pitch_stretch_and_shift_preserves_sample_rate() -> None:
    rate = 24000
    stereo = _sine(440.0, 0.5, rate, amp=0.3, stereo=True)

    # Faster tempo (2.0x) halves duration while preserving sample rate & channels
    faster, rep_fast = audio_dsp_fx.time_pitch_process(stereo, rate, tempo_ratio=2.0, pitch_semitones=0.0)
    assert np.isfinite(faster).all()
    assert faster.shape[1] == 2
    assert rep_fast["sample_rate_hz"] == rate
    assert 0.20 <= rep_fast["output_duration_sec"] <= 0.30

    # Pure pitch shift (+7 semitones) keeps duration close to input
    pitched, rep_pitch = audio_dsp_fx.time_pitch_process(stereo, rate, tempo_ratio=1.0, pitch_semitones=7.0)
    assert np.isfinite(pitched).all()
    assert pitched.shape[1] == 2
    assert abs(rep_pitch["output_duration_sec"] - rep_pitch["input_duration_sec"]) < 0.08

    # Bypass returns exact shape
    bypassed, rep_b = audio_dsp_fx.time_pitch_process(stereo, rate, tempo_ratio=1.0, pitch_semitones=0.0)
    assert rep_b["bypassed"] is True
    assert np.allclose(bypassed, stereo, atol=1e-6)


def test_edit_stitch_crossfade_resample_and_seamless_loop() -> None:
    clip_a = _sine(220.0, 0.4, 24000, amp=0.3, stereo=True)
    clip_b = _sine(440.0, 0.4, 16000, amp=0.3, stereo=False)  # different SR & mono -> auto-aligned

    out, rate, rep = audio_dsp_fx.edit_stitch_audio(
        [(clip_a, 24000), (clip_b, 16000)],
        crossfade_sec=0.05,
        loop_count=2,
        seamless_loop=True,
        fade_in_sec=0.02,
        fade_out_sec=0.02,
    )
    assert rate == 24000
    assert out.ndim == 2 and out.shape[1] == 2
    assert np.isfinite(out).all()
    assert rep["input_clips"] == 2
    assert rep["loop_count"] == 2
    assert rep["seamless_loop"] is True
    # 0.4 + 0.4 - 0.05 = 0.75s, folded by 0.05s -> 0.70s, looped 2x -> ~1.40s
    assert 1.25 <= rep["duration_sec"] <= 1.55


def test_mid_side_width_and_mono_bass() -> None:
    rate = 24000
    t = np.arange(int(0.5 * rate), dtype=np.float64) / rate
    # Stereo signal with out-of-phase 60 Hz bass (pure Side) + in-phase 1 kHz mid
    bass = 0.3 * np.sin(2.0 * math.pi * 60.0 * t)
    mid_tone = 0.3 * np.sin(2.0 * math.pi * 1000.0 * t)
    stereo = np.column_stack((mid_tone + bass, mid_tone - bass)).astype(np.float32)

    # Width=0 collapses completely to mono (L == R, correlation == 1.0)
    mono_out, rep_mono = audio_dsp_fx.mid_side_process(stereo, rate, stereo_width=0.0)
    assert np.isfinite(mono_out).all()
    assert np.allclose(mono_out[:, 0], mono_out[:, 1], atol=1e-6)
    assert rep_mono["stereo_correlation"] == pytest.approx(1.0, abs=1e-3)

    # Mono-bass crossover at 200 Hz removes low-frequency Side energy -> correlation increases sharply
    tight, rep_tight = audio_dsp_fx.mid_side_process(stereo, rate, stereo_width=1.0, mono_bass_hz=200.0)
    assert np.isfinite(tight).all()
    assert rep_tight["stereo_correlation"] > 0.85


def test_export_audio_bundle_formats_manifest_zip_and_ffmpeg_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rate = 24000
    tracks = [
        {"name": "vocals", "samples": _sine(440.0, 0.25, rate, stereo=True), "rate": rate},
        {"name": "drums", "samples": _sine(120.0, 0.25, rate, stereo=False), "rate": rate},
    ]

    first, zip_path, manifest_path, manifest = audio_dsp_fx.export_audio_bundle(
        tracks,
        tmp_path / "flac_bundle",
        export_format="flac",
        create_zip=True,
        bundle_name="stem-pack",
    )
    assert first.is_file() and first.suffix == ".flac"
    assert manifest_path.is_file()
    assert zip_path is not None and zip_path.is_file()
    assert manifest["track_count"] == 2
    assert len(manifest["tracks"][0]["sha256"]) == 64
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert {"vocals.flac", "drums.flac", "manifest.json"} <= names

    # Simulate missing ffmpeg -> graceful lossless fallback for mp3 & opus
    monkeypatch.setattr(audio_dsp_fx.shutil, "which", lambda _cmd: None)
    mp3_first, _, _, mp3_manifest = audio_dsp_fx.export_audio_bundle(
        tracks[:1], tmp_path / "mp3_fallback", export_format="mp3", create_zip=False,
    )
    assert mp3_first.suffix == ".wav"
    assert mp3_manifest["tracks"][0]["fallback_used"] is True
    assert mp3_manifest["tracks"][0]["actual_format"] == "wav_24"

    opus_first, _, _, opus_manifest = audio_dsp_fx.export_audio_bundle(
        tracks[:1], tmp_path / "opus_fallback", export_format="opus", create_zip=False,
    )
    assert opus_first.suffix == ".flac"
    assert opus_manifest["tracks"][0]["fallback_used"] is True
    assert opus_manifest["tracks"][0]["actual_format"] == "flac"


def test_dsp_nodes_catalog_compile_and_multi_input_execution(tmp_path: Path) -> None:
    catalog = {item["type"]: item for item in graph_catalog(tmp_path)["node_types"]}
    expected_nodes = {
        "audio_eq",
        "audio_dynamics",
        "audio_time_pitch",
        "audio_edit_stitch",
        "audio_mid_side",
        "audio_export_bundle",
    }
    assert expected_nodes <= set(catalog)

    wav1 = _write_wav(tmp_path / "clip1.wav", _sine(300.0, 0.3, 24000, stereo=True), 24000)
    wav2 = _write_wav(tmp_path / "clip2.wav", _sine(500.0, 0.3, 24000, stereo=True), 24000)

    # Graph chain: (src1, src2) -> audio_edit_stitch -> audio_eq -> audio_dynamics -> audio_mid_side -> audio_export_bundle
    graph = {
        "version": 8,
        "name": "dsp-chain-test",
        "nodes": [
            {"id": "src1", "type": "audio_source", "params": {"path": str(wav1)}},
            {"id": "src2", "type": "audio_source", "params": {"path": str(wav2)}},
            {"id": "stitch", "type": "audio_edit_stitch", "params": {"crossfade_sec": 0.05, "loop_count": 1}},
            {"id": "eq", "type": "audio_eq", "params": {"hpf_hz": 80.0, "high_gain_db": 2.0}},
            {"id": "dyn", "type": "audio_dynamics", "params": {"threshold_db": -18.0, "ratio": 3.0}},
            {"id": "tp", "type": "audio_time_pitch", "params": {"tempo_ratio": 1.1, "pitch_semitones": 0.0}},
            {"id": "ms", "type": "audio_mid_side", "params": {"stereo_width": 1.2, "mono_bass_hz": 120.0}},
            {"id": "exp", "type": "audio_export_bundle", "params": {"export_format": "wav_24", "create_zip": True}},
        ],
        "edges": [
            {"source": "src1", "source_port": "audio", "target": "stitch", "target_port": "audio"},
            {"source": "src2", "source_port": "audio", "target": "stitch", "target_port": "audio"},
            {"source": "stitch", "source_port": "audio", "target": "eq", "target_port": "audio"},
            {"source": "eq", "source_port": "audio", "target": "dyn", "target_port": "audio"},
            {"source": "dyn", "source_port": "audio", "target": "tp", "target_port": "audio"},
            {"source": "tp", "source_port": "audio", "target": "ms", "target_port": "audio"},
            {"source": "ms", "source_port": "audio", "target": "exp", "target_port": "audio"},
        ],
    }
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    stage_types = [stage.utility.node_type for stage in compiled.execution if stage.utility is not None]
    assert stage_types == [
        "audio_source",
        "audio_source",
        "audio_edit_stitch",
        "audio_eq",
        "audio_dynamics",
        "audio_time_pitch",
        "audio_mid_side",
        "audio_export_bundle",
    ]

    # Execute the compiled stages end-to-end via execute_audio_utility
    prov = Provenance(source="test-run", transform="dsp-chain")
    outputs: dict[str, AudioRef] = {}
    for idx, stage in enumerate(compiled.execution):
        assert stage.utility is not None
        upstream_inputs = [(link, outputs[link.source]) for link in stage.input_links]
        upstream = upstream_inputs[0][1] if upstream_inputs else None
        _ann, audio_ref, artifacts = execute_audio_utility(
            stage.utility,
            tmp_path / f"run_stage_{idx:02d}",
            upstream,
            prov,
            lambda: None,
            upstream_inputs=upstream_inputs,
        )
        assert audio_ref is not None
        outputs[stage.node_id] = audio_ref
        if stage.utility.node_type == "audio_export_bundle":
            assert any(p.suffix == ".zip" for p in artifacts)
            manifest_file = next(p for p in artifacts if p.name == "manifest.json")
            payload = json.loads(manifest_file.read_text(encoding="utf-8"))
            assert payload["track_count"] == 1
            assert payload["tracks"][0]["actual_format"] == "wav_24"


def test_stem_mixer_audio_10_bus_and_job_queue_validation(tmp_path: Path) -> None:
    from arrietty.graph_execution import _DYNAMIC_STEM_BUS_RE
    from arrietty.training.job_queue import JobQueue

    assert _DYNAMIC_STEM_BUS_RE.match("audio_2")
    assert _DYNAMIC_STEM_BUS_RE.match("audio_10")
    assert _DYNAMIC_STEM_BUS_RE.match("audio_19")
    assert _DYNAMIC_STEM_BUS_RE.match("audio_100")
    assert not _DYNAMIC_STEM_BUS_RE.match("audio_1")
    assert not _DYNAMIC_STEM_BUS_RE.match("audio_0")

    # Pending entry missing cancel_requested is rejected
    assert not JobQueue._is_valid_job_entry({
        "id": "j1",
        "status": "pending",
        "config_path": "a.yaml",
        "graph_path": "g.json",
        "config_sha256": "abc",
        "graph_sha256": "def",
        "name": "w",
    })
    # Running entry missing run_id is rejected
    assert not JobQueue._is_valid_job_entry({
        "id": "j2",
        "status": "running",
        "cancel_requested": False,
        "config_path": "a.yaml",
        "graph_path": "g.json",
        "run_id": None,
    })
    # Valid running entry passes
    assert JobQueue._is_valid_job_entry({
        "id": "j3",
        "status": "running",
        "cancel_requested": False,
        "config_path": "a.yaml",
        "graph_path": "g.json",
        "run_id": "run-123",
    })


def test_p1_5_p1_6_p2_2_dsp_hardening_and_windows_dedup(tmp_path: Path) -> None:
    # P2-2: Tiny Time/Pitch buffers (8, 32, 55, 64 samples) with tempo_ratio=2.0 must not crash or ignore stretch
    for n_samples, expected in [(8, 4), (32, 16), (55, 28), (64, 32)]:
        buf = np.sin(np.linspace(0.0, 4.0 * math.pi, n_samples, dtype=np.float32))
        out, rep = audio_dsp_fx.time_pitch_process(buf, 16000, tempo_ratio=2.0, pitch_semitones=0.0)
        assert np.isfinite(out).all()
        assert abs(len(out) - expected) <= 2, f"n={n_samples}: got {len(out)}, expected ~{expected}"
        assert rep["bypassed"] is False

    # P1-5: Case-insensitive deduplication + Windows reserved device name protection
    rate = 24000
    tracks = [
        {"name": "Vocals", "samples": _sine(440.0, 0.1, rate, stereo=True), "rate": rate},
        {"name": "vocals", "samples": _sine(880.0, 0.1, rate, stereo=True), "rate": rate},
        {"name": "CON", "samples": _sine(220.0, 0.1, rate, stereo=True), "rate": rate},
    ]
    _, zip_path, _, manifest = audio_dsp_fx.export_audio_bundle(
        tracks, tmp_path / "case_dedup", export_format="wav_24", create_zip=True, bundle_name="NUL",
    )
    assert manifest["bundle_name"].lower().startswith("track_")
    exported_files = [t["file"] for t in manifest["tracks"]]
    assert len({f.casefold() for f in exported_files}) == 3
    assert manifest["tracks"][0]["sha256"] != manifest["tracks"][1]["sha256"]
    assert zip_path is not None and zip_path.is_file()

    # P1-6: Memory limit preflight rejects extreme projected expansion before allocation
    big = np.zeros((2_000_000, 2), dtype=np.float32)
    with pytest.raises(ConfigError, match="safe.*limit"):
        audio_dsp_fx.time_pitch_process(big, 48000, tempo_ratio=0.25, pitch_semitones=24.0)
    with pytest.raises(ConfigError, match="safe sample limit"):
        audio_dsp_fx.edit_stitch_audio([(big, 48000)], loop_count=64)

    # P2-10: JobQueue snapshot raises ValueError (409) instead of KeyError (404) when hashes/run_mode are missing
    from arrietty.training.job_queue import JobQueue

    q = JobQueue(tmp_path, manager=None)
    with pytest.raises(ValueError, match="snapshot"):
        q._verify_snapshot({"id": "j1", "status": "running", "config_path": "a.yaml", "graph_path": "g.json"})

    # Final gate P2-1: Time/Pitch guards oversized INPUT STFT even when tempo_ratio=4.0 shrinks output
    huge_input = np.zeros((16_000_001,), dtype=np.float32)
    with pytest.raises(ConfigError, match="safe memory limit"):
        audio_dsp_fx.time_pitch_process(huge_input, 48000, tempo_ratio=4.0, pitch_semitones=0.0)

    # Final gate P1-4: Artifact indexer exposes bundle ZIP, .opus, manifest.json, and batch reports
    from arrietty.training.artifact_index import load_artifact_index

    run_dir = tmp_path / "run_bundle_idx"
    bundle_dir = run_dir / "samples" / "stage-01" / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_wav(bundle_dir / "mix.flac", _sine(440.0, 0.1, rate, stereo=True), rate)
    (bundle_dir / "track.opus").write_bytes(b"OggSfakeopus")
    (bundle_dir / "audio-bundle.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (bundle_dir / "manifest.json").write_text('{"tracks": []}', encoding="utf-8")
    batch_dir = run_dir / "samples" / "batch"
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "batch.summary.json").write_text('{"status": "completed"}', encoding="utf-8")
    (batch_dir / "batch.output-manifest.csv").write_text("id,audio_path\n", encoding="utf-8")
    (batch_dir / "batch.report.json").write_text('{"valid_count": 1}', encoding="utf-8")

    idx = load_artifact_index(run_dir, refresh=True)
    indexed_names = {Path(a["relative_path"]).name for a in idx["artifacts"]}
    assert {
        "mix.flac",
        "track.opus",
        "audio-bundle.zip",
        "manifest.json",
        "batch.summary.json",
        "batch.output-manifest.csv",
        "batch.report.json",
    } <= indexed_names

