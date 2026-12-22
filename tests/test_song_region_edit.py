"""Acceptance tests for Waveform Repaint / Extend / LEGO Stem-Layering (#10a)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.config_base import ConfigError
from arrietty.song_region_edit import (
    apply_region_splice,
    resolve_region_edit_backend,
    snap_region_bounds_ns,
)


def test_region_edit_backend_routing_and_mismatch_rejection() -> None:
    assert resolve_region_edit_backend("repaint") == "acestep"
    assert resolve_region_edit_backend("extend", "acemusic_flash") == "acemusic_flash"
    assert resolve_region_edit_backend("lego_add") == "audio_omni"
    assert resolve_region_edit_backend("lego_add", "musicgen_stem") == "musicgen_stem"
    assert resolve_region_edit_backend("lego_remove", "stage") == "stage"

    with pytest.raises(ConfigError):
        resolve_region_edit_backend("repaint", "audio_omni")
    with pytest.raises(ConfigError):
        resolve_region_edit_backend("lego_add", "acestep")


def test_bpm_snap_bounds_to_bars() -> None:
    # At 120 BPM, 4 beats/bar => 1 bar = 2.0 sec = 2_000_000_000 ns
    start_ns, end_ns = snap_region_bounds_ns(
        1_800_000_000, 6_200_000_000, bpm=120.0, beats_per_bar=4, snap_bars=1, duration_ns=10_000_000_000
    )
    assert start_ns == 2_000_000_000
    assert end_ns == 6_000_000_000


def test_repaint_and_lego_preserve_exact_length_and_untouched_audio() -> None:
    sr = 48000
    n = sr * 2  # 2 seconds stereo
    orig = np.zeros((2, n), dtype=np.float32)
    orig[0] = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    orig[1] = np.linspace(0.5, -0.5, n, dtype=np.float32)

    start, end = sr // 2, sr + sr // 2  # 0.5s .. 1.5s
    edited = np.full((2, end - start), 0.25, dtype=np.float32)

    for mode in ("repaint", "lego_add", "lego_remove"):
        out = apply_region_splice(orig, edited, sr, mode=mode, start_sample=start, end_sample=end, crossfade_ms=40.0)
        assert out.shape == orig.shape
        assert np.all(np.isfinite(out))
        # Outside [start, end] must be bit-for-bit identical
        assert np.array_equal(out[:, :start], orig[:, :start])
        assert np.array_equal(out[:, end:], orig[:, end:])
        # Interior of edited region matches edited segment
        mid = (start + end) // 2
        assert np.allclose(out[:, mid], edited[:, mid - start], atol=1e-5)


def test_extend_at_tail_and_interior_boundary() -> None:
    sr = 48000
    orig = np.ones((2, sr), dtype=np.float32) * 0.2
    ext = np.ones((2, sr // 2), dtype=np.float32) * 0.4

    # Tail extend
    tail_out = apply_region_splice(orig, ext, sr, mode="extend", start_sample=0, end_sample=sr, crossfade_ms=40.0)
    assert tail_out.shape[1] > orig.shape[1]
    assert np.all(np.isfinite(tail_out))

    # Interior extend at 0.5s
    interior_out = apply_region_splice(orig, ext, sr, mode="extend", start_sample=0, end_sample=sr // 2, crossfade_ms=40.0)
    assert interior_out.shape[1] > orig.shape[1]
    assert np.all(np.isfinite(interior_out))


def test_song_regions_edit_api_endpoint_and_containment(tmp_path: Path) -> None:
    src_wav = tmp_path / "track.wav"
    sr = 48000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    wave = np.stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t), 0.2 * np.sin(2.0 * np.pi * 220.0 * t)], axis=-1)
    sf.write(str(src_wav), wave, sr)

    app = create_app(project_root=tmp_path, trusted_test_client=True)
    with TestClient(app) as client:
        ok = client.post(
            "/api/song-regions/edit",
            json={
                "source_path": "track.wav",
                "mode": "repaint",
                "start_ns": 500_000_000,
                "end_ns": 1_500_000_000,
                "bpm": 120.0,
                "snap_bars": 0,
                "crossfade_ms": 40.0,
                "prompt": "bright guitar",
                "dry_run": True,
            },
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["backend_id"] == "acestep"
        assert data["mode"] == "repaint"

        # Path escape rejected
        esc = client.post(
            "/api/song-regions/edit",
            json={
                "source_path": "../outside.wav",
                "mode": "repaint",
                "start_ns": 0,
                "end_ns": 500_000_000,
            },
        )
        assert esc.status_code in (400, 403)
