from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from arrietty import audio_dsp
from arrietty.api import create_app
from arrietty.config import ConfigError
from arrietty.graph import compile_graph_spec, materialize_graph_run
from arrietty.graph_shared import GRAPH_VERSION
from arrietty.training.runtime import TrainerManager

ROOT = Path(__file__).resolve().parents[1]


def _tone(seconds: float, rate: int, *, frequency: float = 440.0, amplitude: float = 0.25, channels: int = 1) -> np.ndarray:
    t = np.arange(round(seconds * rate)) / rate
    wave = (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return np.repeat(wave[:, None], channels, axis=1)


def _node(node_type: str, node_id: str, **params) -> dict:
    return {"id": node_id, "type": node_type, "params": params}


def _edge(source: str, source_port: str, target: str, target_port: str) -> dict:
    return {"source": source, "source_port": source_port, "target": target, "target_port": target_port}


def _prefixed_backend_graph(backend: str, prefix: str) -> dict:
    raw = json.loads((ROOT / f"configs/{backend}/workflow-inference.json").read_text(encoding="utf-8"))
    for node in raw["nodes"]:
        node["id"] = f"{prefix}{node['id']}"
        params = node.get("params") or {}
        if node["type"] == "checkpoint_index":
            params["selected_checkpoint_path"] = ""
        if node["type"] == f"assets_{backend}":
            params["download_checkpoints"] = False
        if node["type"] == f"runtime_{backend}":
            params["device"] = "cpu"
            params["precision"] = "fp32"
        if node["type"] == f"inference_{backend}":
            params["compare_base"] = False
            params["output_policy"] = "run_relative"
        if "source_audio" in params:
            params["source_audio"] = ""
        if "engine" in params:
            params["engine"] = "cpu"
    for edge in raw["edges"]:
        edge["source"] = f"{prefix}{edge['source']}"
        edge["target"] = f"{prefix}{edge['target']}"
    return raw


def _run_graph(tmp_path: Path, graph: dict):
    compiled = compile_graph_spec(graph, tmp_path)
    config_path, snapshot_path = materialize_graph_run(compiled, tmp_path)
    manager = TrainerManager(tmp_path)
    run = manager.start_run(config_path, graph_path=snapshot_path)
    state = manager.wait_for_run(run.run_id)
    assert state["status"] == "completed", state.get("error")
    lineage = json.loads((run.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    return compiled, run, lineage


def test_probe_a_bs_roformer_branching_dag_mixback_and_visual_payload(tmp_path: Path):
    """Axis-3 Probe A: Source -> BS-RoFormer -> (vocals -> Postprocess, other) -> Stem Mixer -> Inspector."""
    rate = 24_000
    mixture = _tone(1.5, rate, frequency=880.0, amplitude=0.2, channels=2) + _tone(
        1.5, rate, frequency=110.0, amplitude=0.2, channels=2
    )
    source_wav = tmp_path / "song.wav"
    sf.write(source_wav, mixture, rate, subtype="FLOAT")

    bs = _prefixed_backend_graph("bs_roformer", "bs-")
    graph = {
        "name": "Probe A Branching DAG",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_source", "src", path=str(source_wav)),
            *bs["nodes"],
            _node("audio_postprocess", "post-vocals", target_lufs=-16, peak_limit_dbtp=-1.0),
            _node(
                "audio_stem_mixer",
                "mixer",
                vocals_gain_db=1.5,
                vocals_pan=-0.25,
                instrumental_gain_db=-1.0,
                instrumental_pan=0.25,
                peak_limit_dbtp=-1.0,
            ),
            _node("audio_inspector", "inspect"),
        ],
        "edges": [
            *bs["edges"],
            _edge("src", "audio", "bs-inference", "audio"),
            _edge("bs-inference", "vocals", "post-vocals", "audio"),
            _edge("post-vocals", "audio", "mixer", "vocals"),
            _edge("bs-inference", "other", "mixer", "instrumental"),
            _edge("mixer", "audio", "inspect", "audio"),
        ],
    }

    compiled, run, lineage = _run_graph(tmp_path, graph)
    assert [stage.node_id for stage in compiled.execution] == [
        "src",
        "bs-inference",
        "post-vocals",
        "mixer",
        "inspect",
    ]
    assert compiled.execution[1].output_ports == ["vocals", "other"]
    assert len(compiled.execution[3].input_links) == 2

    # Determinism & output verification
    mix_reports = list(run.sample_dir.rglob("mix.report.json"))
    assert len(mix_reports) == 1
    mix_report = json.loads(mix_reports[0].read_text(encoding="utf-8"))
    assert mix_report["sample_rate_hz"] == rate
    assert mix_report["channels"] == 2
    assert mix_report["active_stems"] == ["vocals", "instrumental"]
    assert mix_report["true_peak_dbtp"] <= -0.95

    visual_files = list(run.sample_dir.rglob("*.visual.json"))
    assert len(visual_files) >= 2  # mixer + inspector
    visual_bytes = visual_files[-1].read_bytes()
    assert len(visual_bytes) <= 32_768  # well within 64 KB ceiling (~24 KB JSON)
    visual = json.loads(visual_bytes.decode("utf-8"))
    assert visual["waveform_bins"] == 512
    assert visual["mel_frames"] == 256
    assert visual["mel_bands"] == 64
    assert len(base64.b64decode(visual["waveform_peaks_i8_b64"])) == 512 * 2
    assert len(base64.b64decode(visual["mel_uint8_b64"])) == 256 * 64
    assert visual["integrated_lufs"] is not None
    assert visual["true_peak_dbtp"] is not None
    assert visual["dynamic_range_db"] is not None


def test_demucs_four_stem_fan_out_and_fan_in_mixer(tmp_path: Path):
    rate = 22_050
    sig = (
        _tone(1.0, rate, frequency=100.0, amplitude=0.15)
        + _tone(1.0, rate, frequency=800.0, amplitude=0.15)
        + _tone(1.0, rate, frequency=5000.0, amplitude=0.15)
    )
    src = tmp_path / "band.wav"
    sf.write(src, sig, rate, subtype="FLOAT")

    demucs = _prefixed_backend_graph("demucs", "dm-")
    graph = {
        "name": "4-Stem Demucs Mixback",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_source", "src", path=str(src)),
            *demucs["nodes"],
            _node(
                "audio_stem_mixer",
                "mixer",
                vocals_gain_db=3.0,
                drums_pan=-0.5,
                bass_mute=False,
                other_gain_db=-6.0,
                peak_limit_dbtp=-1.0,
            ),
        ],
        "edges": [
            *demucs["edges"],
            _edge("src", "audio", "dm-inference", "audio"),
            _edge("dm-inference", "vocals", "mixer", "vocals"),
            _edge("dm-inference", "drums", "mixer", "drums"),
            _edge("dm-inference", "bass", "mixer", "bass"),
            _edge("dm-inference", "other", "mixer", "other"),
        ],
    }

    compiled, run, lineage = _run_graph(tmp_path, graph)
    assert [stage.node_id for stage in compiled.execution] == ["src", "dm-inference", "mixer"]
    assert set(compiled.execution[1].output_ports) == {"vocals", "drums", "bass", "other"}
    assert len(compiled.execution[2].input_links) == 4
    report = json.loads(next(run.sample_dir.rglob("mix.report.json")).read_text(encoding="utf-8"))
    assert len(report["stems"]) == 4
    assert report["true_peak_dbtp"] <= -0.95


def test_mix_stems_resampling_pan_solo_mute_and_limiter():
    s16 = _tone(1.0, 16_000, frequency=440.0, amplitude=0.8, channels=1)
    s48 = _tone(1.5, 48_000, frequency=880.0, amplitude=0.8, channels=2)

    # Resample + pad_longest + hard left/right pan + limiter
    mixed, rate, report = audio_dsp.mix_stems(
        [
            {"name": "vocals", "samples": s16, "rate": 16_000, "gain_db": 6.0, "pan": -1.0, "mute": False, "solo": False},
            {"name": "other", "samples": s48, "rate": 48_000, "gain_db": 6.0, "pan": 1.0, "mute": False, "solo": False},
        ],
        peak_limit_dbtp=-1.0,
        align_mode="pad_longest",
    )
    assert rate == 48_000
    assert mixed.shape == (int(1.5 * 48_000), 2)
    assert report["limiter_engaged"] is True
    assert audio_dsp.true_peak(mixed) <= 10 ** (-1.0 / 20) + 1e-4

    # Solo overrides mute on other channels + trim_shortest
    solo_mix, solo_rate, solo_report = audio_dsp.mix_stems(
        [
            {"name": "vocals", "samples": s16, "rate": 16_000, "gain_db": 0.0, "pan": -1.0, "mute": False, "solo": True},
            {"name": "other", "samples": s48, "rate": 48_000, "gain_db": 0.0, "pan": 1.0, "mute": False, "solo": False},
        ],
        align_mode="trim_shortest",
    )
    assert solo_rate == 48_000
    assert len(solo_mix) == 48_000
    assert solo_report["active_stems"] == ["vocals"]
    # Pan -1.0 puts energy on Left channel, near-zero on Right channel
    assert float(np.sqrt(np.mean(solo_mix[:, 0] ** 2))) > 0.4
    assert float(np.sqrt(np.mean(solo_mix[:, 1] ** 2))) < 1e-5


def test_dag_validation_rejects_cycles_empty_mixer_and_duplicate_single_ports(tmp_path: Path):
    src = tmp_path / "a.wav"
    sf.write(src, _tone(0.5, 16_000), 16_000)

    # Empty stem mixer
    with pytest.raises(ConfigError, match="connect at least one audio or stem input"):
        compile_graph_spec({"name": "Empty", "version": GRAPH_VERSION, "nodes": [_node("audio_stem_mixer", "m")], "edges": []}, tmp_path)

    # Cycle detection
    cyclic = {
        "name": "Cycle",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_postprocess", "a"),
            _node("audio_postprocess", "b"),
            _node("audio_inspector", "c"),
        ],
        "edges": [
            _edge("a", "audio", "b", "audio"),
            _edge("b", "audio", "a", "audio"),
            _edge("b", "audio", "c", "audio"),
        ],
    }
    with pytest.raises(ConfigError, match="cycle"):
        compile_graph_spec(cyclic, tmp_path)

    # Duplicate input to single-input non-multi port
    dup = {
        "name": "Dup",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_source", "s1", path=str(src)),
            _node("audio_source", "s2", path=str(src)),
            _node("audio_postprocess", "p"),
        ],
        "edges": [
            _edge("s1", "audio", "p", "audio"),
            _edge("s2", "audio", "p", "audio"),
        ],
    }
    with pytest.raises(ConfigError, match="already connected"):
        compile_graph_spec(dup, tmp_path)

    # Multi-input on Stem Mixer extra `audio` port succeeds
    multi_ok = {
        "name": "MultiAudio",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_source", "s1", path=str(src)),
            _node("audio_source", "s2", path=str(src)),
            _node("audio_stem_mixer", "m"),
        ],
        "edges": [
            _edge("s1", "audio", "m", "audio"),
            _edge("s2", "audio", "m", "audio"),
        ],
    }
    compiled = compile_graph_spec(multi_ok, tmp_path)
    assert len(compiled.execution[-1].input_links) == 2


def test_api_audio_visual_endpoint_and_security(tmp_path: Path):
    (tmp_path / "web").mkdir()
    sample = tmp_path / "clip.wav"
    sf.write(sample, _tone(1.0, 24_000, frequency=523.25, amplitude=0.3, channels=2), 24_000)
    app = create_app(tmp_path, trusted_test_client=True)
    client = TestClient(app)

    res = client.get("/api/files/audio-visual", params={"path": "clip.wav"})
    assert res.status_code == 200
    body = res.json()
    assert body["sample_rate_hz"] == 24_000
    assert body["channels"] == 2
    assert body["waveform_bins"] == 512
    assert body["mel_frames"] == 256
    assert body["mel_bands"] == 64
    assert len(res.content) <= 32_768

    # Cache hit returns identical payload
    res2 = client.get("/api/files/audio-visual", params={"path": "clip.wav"})
    assert res2.status_code == 200
    assert res2.json() == body

    # Traversal rejected
    assert client.get("/api/files/audio-visual", params={"path": "../secret.wav"}).status_code == 403
    assert client.get("/api/files/audio-visual", params={"path": "missing.wav"}).status_code == 404

    # Bundled quickstart:// CC0 audio assets work in both audio-visual and audition (non-audio / unknown stay 404)
    qs_vis = client.get("/api/files/audio-visual", params={"path": "quickstart://quickstart_loop.flac"})
    assert qs_vis.status_code == 200
    assert qs_vis.json()["waveform_bins"] == 512
    qs_aud = client.get("/api/files/audition", params={"path": "quickstart://quickstart_loop.flac"})
    assert qs_aud.status_code == 200
    assert qs_aud.headers["content-type"].startswith("audio/flac")
    assert client.get("/api/files/audio-visual", params={"path": "quickstart://quickstart_melody.mid"}).status_code == 404
    assert client.get("/api/files/audio-visual", params={"path": "quickstart://../secret.wav"}).status_code == 404


CROSS_BACKEND_CHAIN_TEMPLATES = (
    (
        "configs/acestep/workflow-chain-stem-vocal-swap-master.json",
        ["gen-inference", "stems-inference", "vocal-inference", "stem-mixer", "master-inference", "final-inspector"],
    ),
    (
        "configs/demucs/workflow-chain-song-demucs-mixback.json",
        ["gen-inference", "stems-inference", "stem-mixer", "postprocess", "final-inspector"],
    ),
    (
        "configs/basic_pitch/workflow-chain-audio-midi-fluidsynth.json",
        ["source-audio", "midi-inference", "synth-inference", "postprocess", "final-inspector"],
    ),
    (
        "configs/acestep_captioner/workflow-chain-caption-dataset-prep.json",
        ["source-audio", "slicer", "cap-inference", "dataset-manifest"],
    ),
    (
        "configs/acestep/workflow-chain-song-slice-align-manifest.json",
        ["gen-inference", "slicer", "aligner", "dataset-manifest"],
    ),
    (
        "configs/hunyuanvideo_foley/workflow-chain-video-foley-music-bed.json",
        ["music-bed", "foley-inference", "stem-mixer", "lufs-master", "final-inspector"],
    ),
    (
        "configs/bs_roformer/workflow-chain-vocals-inspect-rvc.json",
        ["source-audio", "stems-inference", "vocals-inspector", "rvc-inference", "stem-mixer"],
    ),
    (
        "configs/acestep/workflow-chain-sweep-ab-review.json",
        ["inference"],
    ),
)


def test_eight_cross_backend_chain_templates_discover_and_compile(tmp_path: Path):
    from arrietty.graph_templates import _template_entries

    discovered = {entry.path.resolve() for entry in _template_entries(ROOT) if entry.path is not None}
    sample_wav = tmp_path / "sample.wav"
    sf.write(sample_wav, _tone(1.0, 24_000, frequency=440.0, amplitude=0.25, channels=2), 24_000)
    sample_mp4 = tmp_path / "sample.mp4"
    sample_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    for rel_path, expected_stages in CROSS_BACKEND_CHAIN_TEMPLATES:
        full_path = (ROOT / rel_path).resolve()
        assert full_path.is_file(), f"Missing template: {rel_path}"
        assert full_path in discovered, f"Template not discovered by catalog: {rel_path}"

        graph = json.loads(full_path.read_text(encoding="utf-8"))
        assert graph["version"] == GRAPH_VERSION
        for node in graph["nodes"]:
            if node["type"] == "audio_source" and not node["params"].get("path"):
                node["params"]["path"] = str(sample_wav)
            elif node["type"] == "video_source" and not node["params"].get("path"):
                node["params"]["path"] = str(sample_mp4)
        compiled = compile_graph_spec(graph, ROOT)
        assert [stage.node_id for stage in compiled.execution] == expected_stages

        if rel_path.endswith("workflow-chain-sweep-ab-review.json"):
            assert len(compiled.execution[0].children) == 4


def test_rvc_audio_chain_rejects_conflicting_explicit_source_path(tmp_path: Path):
    src = tmp_path / "vox.wav"
    sf.write(src, _tone(0.5, 24_000), 24_000)
    graph = json.loads((ROOT / "configs/bs_roformer/workflow-chain-vocals-inspect-rvc.json").read_text(encoding="utf-8"))
    for node in graph["nodes"]:
        if node["type"] == "audio_source":
            node["params"]["path"] = str(src)
        if node["type"] == "rvc_source":
            node["params"]["source_path"] = str(src)
    with pytest.raises(ConfigError, match="clear the explicit source audio"):
        compile_graph_spec(graph, ROOT)


def test_transparent_limiter_strict_bypass_null_test_below_ceiling():
    rate = 24_000
    ceiling_dbtp = -1.0
    ceiling_linear = 10 ** (ceiling_dbtp / 20)
    # 0.94 * ceiling used to fall inside the old knee = 0.9 * ceiling waveshaper!
    clean_signal = _tone(0.5, rate, frequency=440.0, amplitude=0.94 * ceiling_linear, channels=2)
    assert audio_dsp.true_peak(clean_signal) <= ceiling_linear

    mixed, out_rate, report = audio_dsp.mix_stems(
        [{"name": "vocals", "samples": clean_signal, "rate": rate, "gain_db": 0.0, "pan": 0.0}],
        peak_limit_dbtp=ceiling_dbtp,
        normalize_lufs=None,
    )
    assert out_rate == rate
    assert report["limiter_engaged"] is False
    assert report["null_test_residual_db"] <= -120.0
    assert float(np.max(np.abs(mixed - clean_signal))) < 1e-6

    # Quiet signal with gentle LUFS normalization below ceiling also bypasses waveshaper
    quiet = _tone(0.8, rate, frequency=440.0, amplitude=0.05, channels=2)
    norm_mix, _, norm_report = audio_dsp.mix_stems(
        [{"name": "vocals", "samples": quiet, "rate": rate, "gain_db": 0.0, "pan": 0.0}],
        peak_limit_dbtp=-1.0,
        normalize_lufs=-24.0,
    )
    assert norm_report["limiter_engaged"] is False
    assert norm_report["null_test_residual_db"] <= -120.0
    assert audio_dsp.true_peak(norm_mix) <= ceiling_linear


def test_demucs_6stem_port_validation_checks_connected_model_variant(tmp_path: Path):
    src = tmp_path / "song.wav"
    sf.write(src, _tone(0.5, 24_000, channels=2), 24_000)

    def _build(variant: str) -> dict:
        demucs = _prefixed_backend_graph("demucs", "dm-")
        for node in demucs["nodes"]:
            if node["type"] == "model_demucs":
                node["params"]["model_variant"] = variant
        return {
            "name": f"Demucs {variant} guitar test",
            "version": GRAPH_VERSION,
            "nodes": [
                _node("audio_source", "src", path=str(src)),
                *demucs["nodes"],
                _node("audio_stem_mixer", "mixer"),
            ],
            "edges": [
                *demucs["edges"],
                _edge("src", "audio", "dm-inference", "audio"),
                _edge("dm-inference", "guitar", "mixer", "audio"),
            ],
        }

    with pytest.raises(ConfigError, match="htdemucs_6s"):
        compile_graph_spec(_build("htdemucs"), tmp_path)

    compiled = compile_graph_spec(_build("htdemucs_6s"), tmp_path)
    assert [stage.node_id for stage in compiled.execution] == ["src", "dm-inference", "mixer"]


def test_ogg_media_routes_and_visual_etag_cache(tmp_path: Path):
    (tmp_path / "web").mkdir(exist_ok=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    ogg_path = tmp_path / "clip.ogg"
    sf.write(ogg_path, _tone(0.5, 24_000, channels=2), 24_000, format="OGG", subtype="VORBIS")

    with TestClient(
        create_app(tmp_path, allow_external_output=True, trusted_test_client=True),
        base_url="http://127.0.0.1",
    ) as client:
        audition = client.get("/api/files/audition", params={"path": "clip.ogg"})
        assert audition.status_code == 200
        assert audition.headers["content-type"].startswith("audio/ogg")

        vis1 = client.get("/api/files/audio-visual", params={"path": "clip.ogg"})
        assert vis1.status_code == 200
        etag = vis1.headers.get("etag")
        assert etag

        vis304 = client.get(
            "/api/files/audio-visual",
            params={"path": "clip.ogg"},
            headers={"If-None-Match": etag},
        )
        assert vis304.status_code == 304


def test_dynamic_n_channel_stem_mixer_phase_invert_and_aux_buses(tmp_path: Path):
    tone = _tone(0.5, 24_000, frequency=330.0, channels=2, amplitude=0.25)
    cancelled, sr, report = audio_dsp.mix_stems(
        [
            {"name": "piano", "bus": "piano", "samples": tone, "rate": 24_000, "invert_phase": False},
            {"name": "aux_1", "bus": "aux_1", "samples": tone, "rate": 24_000, "invert_phase": True},
        ],
        peak_limit_dbtp=-1.0,
    )
    assert sr == 24_000
    assert float(np.max(np.abs(cancelled))) < 1e-6
    assert report["bus_count"] == 2
    assert report["stems"][1]["invert_phase"] is True
    assert report["stems"][0]["peak_dbfs"] is not None
    assert report["stems"][0]["integrated_lufs"] is not None

    src_a = tmp_path / "piano.wav"
    src_b = tmp_path / "aux1.wav"
    src_c = tmp_path / "aux2.wav"
    sf.write(src_a, tone, 24_000)
    sf.write(src_b, tone, 24_000)
    sf.write(src_c, _tone(0.5, 24_000, frequency=660.0, channels=2, amplitude=0.15), 24_000)

    graph = {
        "name": "Dynamic N-Bus Mixer",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_source", "s1", path=str(src_a)),
            _node("audio_source", "s2", path=str(src_b)),
            _node("audio_source", "s3", path=str(src_c)),
            _node(
                "audio_stem_mixer",
                "mixer",
                piano_gain_db=0.0,
                aux_1_gain_db=0.0,
                aux_1_invert_phase=True,
                aux_2_gain_db=-3.0,
                aux_2_pan=0.5,
            ),
        ],
        "edges": [
            _edge("s1", "audio", "mixer", "piano"),
            _edge("s2", "audio", "mixer", "aux_1"),
            _edge("s3", "audio", "mixer", "aux_2"),
        ],
    }
    compiled = compile_graph_spec(graph, tmp_path)
    assert compiled.execution[-1].node_id == "mixer"
    mixer_params = compiled.execution[-1].utility.params
    assert mixer_params["aux_1_invert_phase"] is True
    assert mixer_params["aux_2_pan"] == 0.5


def test_run_stem_mixer_preview_endpoint_returns_safe_urls_and_loudness(tmp_path: Path):
    (tmp_path / "web").mkdir(exist_ok=True)
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    voc = tmp_path / "vocals.wav"
    pia = tmp_path / "piano.wav"
    aux = tmp_path / "aux1.wav"
    sf.write(voc, _tone(0.5, 24_000, frequency=440.0, channels=2, amplitude=0.2), 24_000)
    sf.write(pia, _tone(0.5, 24_000, frequency=554.0, channels=2, amplitude=0.2), 24_000)
    sf.write(aux, _tone(0.5, 24_000, frequency=660.0, channels=2, amplitude=0.15), 24_000)

    graph = {
        "name": "Live Preview Stem Mixer",
        "version": GRAPH_VERSION,
        "nodes": [
            _node("audio_source", "s_voc", path=str(voc)),
            _node("audio_source", "s_pia", path=str(pia)),
            _node("audio_source", "s_aux", path=str(aux)),
            _node(
                "audio_stem_mixer",
                "mixer",
                vocals_gain_db=1.0,
                piano_pan=-0.25,
                aux_1_invert_phase=True,
            ),
        ],
        "edges": [
            _edge("s_voc", "audio", "mixer", "vocals"),
            _edge("s_pia", "audio", "mixer", "piano"),
            _edge("s_aux", "audio", "mixer", "aux_1"),
        ],
    }

    with TestClient(
        create_app(tmp_path, allow_external_output=True, trusted_test_client=True),
        base_url="http://127.0.0.1",
    ) as client:
        launch = client.post("/api/graphs/launch", json={"graph": graph})
        assert launch.status_code == 200, launch.text
        run_id = launch.json()["run_id"]
        status = ""
        for _ in range(80):
            run_body = client.get(f"/api/runs/{run_id}").json()
            status = run_body["status"] if "status" in run_body else run_body["run"]["status"]
            if status in {"completed", "failed", "cancelled"}:
                break
            import time
            time.sleep(0.05)
        assert status == "completed"

        resp = client.get(f"/api/runs/{run_id}/stem-mixer")
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["bus_count"] == 3
        assert payload["mix_url"]
        assert client.get(payload["mix_url"]).status_code == 200
        by_bus = {item["bus"]: item for item in payload["stems"]}
        assert set(by_bus) == {"vocals", "piano", "aux_1"}
        assert by_bus["aux_1"]["invert_phase"] is True
        for bus_item in by_bus.values():
            assert bus_item["preview_url"]
            assert bus_item["peak_dbfs"] is not None
            assert bus_item["integrated_lufs"] is not None
            assert client.get(bus_item["preview_url"]).status_code == 200

        # Final gate P1-5: Explicit node_id must NOT fall back to another mixer's report
        matching = client.get(f"/api/runs/{run_id}/stem-mixer", params={"node_id": "mixer"})
        assert matching.status_code == 200, matching.text
        missing = client.get(f"/api/runs/{run_id}/stem-mixer", params={"node_id": "other-unexecuted-mixer"})
        assert missing.status_code == 404
        assert missing.json()["code"] == "stem_mixer_not_found"
