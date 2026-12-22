"""Acceptance tests for DAW Project Exporter (.dawproject v1.0 & REAPER .rpp) (#10b)."""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.config_base import ConfigError
from arrietty.daw_export import (
    DawMarker,
    DawMidiTrack,
    DawProjectSpec,
    DawStemTrack,
    export_dawproject,
    export_reaper_rpp,
    midi_duration_seconds,
    validate_dawproject,
    validate_rpp,
)


def _write_wav(path: Path, sec: float = 1.0, sr: int = 44100) -> Path:
    n = int(sec * sr)
    data = np.zeros((n, 2), dtype=np.float32)
    sf.write(str(path), data, sr)
    return path


def _write_minimal_midi(path: Path, *, tpq: int = 480, bpm: float = 120.0, beats: int = 4) -> Path:
    # Build minimal valid SMF format 0 with SetTempo + NoteOn/NoteOff spanning `beats`
    us_per_beat = int(round(60_000_000 / bpm))
    tempo_bytes = struct.pack(">I", us_per_beat)[1:]
    delta_ticks = tpq * beats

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
        + _vlq(delta_ticks) + b"\x80\x3c\x00"
        + b"\x00\xff\x2f\x00"
    )
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track = b"MTrk" + struct.pack(">I", len(track_data)) + track_data
    path.write_bytes(header + track)
    return path


def test_midi_duration_and_dawproject_and_rpp_export_with_collision_disambiguation(tmp_path: Path) -> None:
    wav_a = _write_wav(tmp_path / "vocals.wav", sec=1.5)
    dup_dir = tmp_path / "alt"
    dup_dir.mkdir()
    wav_b = _write_wav(dup_dir / "vocals.wav", sec=2.0)  # duplicate basename!
    midi_file = _write_minimal_midi(tmp_path / "lead.mid", bpm=120.0, beats=4)

    midi_dur = midi_duration_seconds(midi_file)
    assert abs(midi_dur - 2.0) < 0.05

    spec = DawProjectSpec(
        title="DAW Export Test Song",
        artist="Arrietty",
        bpm=128.0,
        time_sig_num=4,
        time_sig_den=4,
        audio_tracks=(
            DawStemTrack(name="Vocals", audio_path=wav_a, gain_db=-1.5, pan=-0.1),
            DawStemTrack(name="Vocals", audio_path=wav_b, gain_db=0.0, pan=0.2),
        ),
        midi_tracks=(DawMidiTrack(name="Lead MIDI", midi_path=midi_file),),
        markers=(DawMarker(name="Chorus", time_sec=0.5),),
    )

    # .dawproject
    daw_path = export_dawproject(spec, tmp_path / "out.dawproject", project_root=tmp_path)
    daw_info = validate_dawproject(daw_path)
    assert daw_info["valid"] is True
    assert daw_info["audio_track_count"] == 2
    assert daw_info["midi_track_count"] == 1
    assert daw_info["marker_count"] == 1
    # Both duplicate basenames preserved distinctly
    assert len(set(daw_info["referenced_media"])) == 3

    # REAPER .rpp
    rpp_path = export_reaper_rpp(spec, tmp_path / "reaper_out" / "song.rpp", project_root=tmp_path)
    rpp_info = validate_rpp(rpp_path)
    assert rpp_info["valid"] is True
    assert rpp_info["track_count"] == 3
    assert rpp_info["marker_count"] == 1
    assert len(set(rpp_info["media_files"])) == 3


def test_validate_dawproject_rejects_zip_slip(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.dawproject"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "pwn")
    with pytest.raises((ValueError, ConfigError)):
        validate_dawproject(bad_zip)


def test_studio_export_daw_api_endpoint(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "drums.wav", sec=1.0)
    app = create_app(project_root=tmp_path, trusted_test_client=True)
    with TestClient(app) as client:
        resp = client.post(
            "/api/studio/export-daw",
            json={
                "format": "dawproject",
                "title": "API Export",
                "bpm": 120.0,
                "audio_tracks": [{"name": "Drums", "audio_path": str(wav.relative_to(tmp_path))}],
                "markers": [{"name": "Drop", "time_sec": 0.25}],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["validation"]["valid"] is True
        assert Path(body["output_path"]).is_file()


def test_daw_project_export_graph_node_compile_and_execute(tmp_path: Path) -> None:
    from arrietty.artifact_contracts import Provenance
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.training.audio_utilities import execute_audio_utility

    wav = _write_wav(tmp_path / "bass.wav", sec=1.2)
    midi = _write_minimal_midi(tmp_path / "bass.mid")
    graph = {
        "version": 8,
        "name": "daw-export-graph",
        "nodes": [
            {"id": "src", "type": "audio_source", "params": {"path": str(wav.relative_to(tmp_path))}},
            {
                "id": "daw",
                "type": "daw_project_export",
                "params": {
                    "format": "dawproject",
                    "title": "Graph Session",
                    "bpm": 124.0,
                    "midi_paths": str(midi.relative_to(tmp_path)),
                    "markers_json": '[{"name": "Chorus", "time_sec": 0.5}]',
                },
            },
        ],
        "edges": [{"source": "src", "source_port": "audio", "target": "daw", "target_port": "audio"}],
    }
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    stage_types = [s.utility.node_type for s in compiled.execution if s.utility is not None]
    assert stage_types == ["audio_source", "daw_project_export"]
    prov = Provenance(source="test-run", transform="daw-export")
    outputs = {}
    generated = []
    for idx, stage in enumerate(compiled.execution):
        assert stage.utility is not None
        upstream_inputs = [(link, outputs[link.source]) for link in stage.input_links]
        upstream = upstream_inputs[0][1] if upstream_inputs else None
        _ann, audio_ref, artifacts = execute_audio_utility(
            stage.utility,
            tmp_path / f"stage_{idx:02d}",
            upstream,
            prov,
            lambda: None,
            upstream_inputs=upstream_inputs,
        )
        if audio_ref is not None:
            outputs[stage.node_id] = audio_ref
        if stage.utility.node_type == "daw_project_export":
            generated = artifacts
    daw_files = [p for p in generated if p.suffix == ".dawproject"]
    assert len(daw_files) == 1
    info = validate_dawproject(daw_files[0])
    assert info["valid"] is True
    assert info["audio_track_count"] == 1
    assert info["midi_track_count"] == 1
    assert info["marker_count"] == 1
