"""Unit and end-to-end tests for control-flow nodes: graph_batch_map and graph_if_switch."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from arrietty import graph_control_flow
from arrietty.config_base import ConfigError
from arrietty.graph import compile_graph_spec, graph_catalog, materialize_graph_run
from arrietty.training.runtime import TrainerManager


def _run_graph(tmp_path: Path, graph: dict) -> tuple[dict, Path, Path]:
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    config_path, snapshot_path = materialize_graph_run(compiled, tmp_path)
    manager = TrainerManager(tmp_path)
    record = manager.start_run(config_path, graph_path=snapshot_path)
    outcome = manager.wait_for_run(record.run_id)
    return outcome, record.output_dir, record.sample_dir


def _write_tone(path: Path, freq_hz: float, duration_sec: float = 0.5, rate: int = 24000, stereo: bool = True, amp: float = 0.3) -> Path:
    t = np.arange(int(round(duration_sec * rate)), dtype=np.float64) / rate
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    data = np.column_stack((wave, wave * 0.9)) if stereo else wave
    sf.write(path, data, rate, subtype="PCM_24")
    return path


def test_control_flow_catalog_and_cycle_rejection(tmp_path: Path) -> None:
    catalog = {item["type"]: item for item in graph_catalog(tmp_path)["node_types"]}
    assert "graph_batch_map" in catalog
    assert "graph_if_switch" in catalog
    fields = {field["key"]: field for field in catalog["graph_batch_map"]["fields"]}
    assert fields["input_dir"]["kind"] == "path"
    peaks = {field["key"]: field for field in catalog["audio_postprocess"]["fields"]}
    assert "BS.1770" in peaks["true_peak_db"]["label"]
    assert "Default limiter" in peaks["peak_limit_dbtp"]["label"]
    assert catalog["graph_batch_map"]["category"] == "control"
    assert catalog["graph_if_switch"]["category"] == "control"
    switch_out_keys = [port["key"] for port in catalog["graph_if_switch"]["outputs"]]
    assert {"true_branch", "false_branch", "annotation"} <= set(switch_out_keys)

    wav = _write_tone(tmp_path / "src.wav", 440.0, 0.4)
    # Cycle: switch -> eq -> switch must be rejected at compile time
    cyclic_graph = {
        "version": 8,
        "name": "cyclic-switch",
        "nodes": [
            {"id": "sw", "type": "graph_if_switch", "params": {"metric": "selector", "selector_value": "true"}},
            {"id": "eq", "type": "audio_eq", "params": {"low_gain_db": 2.0}},
        ],
        "edges": [
            {"source": "sw", "source_port": "true_branch", "target": "eq", "target_port": "audio"},
            {"source": "eq", "source_port": "audio", "target": "sw", "target_port": "audio"},
        ],
    }
    with pytest.raises(ConfigError):
        compile_graph_spec(cyclic_graph, project_root=tmp_path)

    # Valid switch with local file compiles cleanly
    valid_graph = {
        "version": 8,
        "name": "valid-switch",
        "nodes": [
            {"id": "sw", "type": "graph_if_switch", "params": {"path": str(wav), "metric": "duration_sec", "operator": ">=", "threshold": 0.2}},
            {"id": "eq", "type": "audio_eq", "params": {}},
            {"id": "dyn", "type": "audio_dynamics", "params": {}},
        ],
        "edges": [
            {"source": "sw", "source_port": "true_branch", "target": "eq", "target_port": "audio"},
            {"source": "sw", "source_port": "false_branch", "target": "dyn", "target_port": "audio"},
        ],
    }
    compiled = compile_graph_spec(valid_graph, project_root=tmp_path)
    assert [st.node_id for st in compiled.execution] == ["sw", "eq", "dyn"]


def test_batch_map_discovery_json_manifest_and_continue_on_error(tmp_path: Path) -> None:
    folder = tmp_path / "inputs"
    folder.mkdir()
    good1 = _write_tone(folder / "a_song.wav", 220.0, 0.3)
    good2 = _write_tone(folder / "b_song.wav", 330.0, 0.4)
    corrupt = folder / "c_broken.wav"
    corrupt.write_bytes(b"not-a-valid-wav")

    # continue_on_error=True keeps valid files and logs corrupt file in errors
    rows, errors = graph_control_flow.discover_batch_items(
        {"input_dir": str(folder), "glob_pattern": "*.wav", "continue_on_error": True, "max_items": 10},
        None,
    )
    assert [Path(r["audio_path"]).name for r in rows] == ["a_song.wav", "b_song.wav"]
    assert len(errors) == 1
    assert errors[0]["id"] == "c_broken"

    # continue_on_error=False fails fast on corrupt file
    with pytest.raises(ConfigError, match="c_broken"):
        graph_control_flow.discover_batch_items(
            {"input_dir": str(folder), "glob_pattern": "*.wav", "continue_on_error": False, "max_items": 10},
            None,
        )

    # JSON manifest discovery works with relative paths
    manifest_json = tmp_path / "batch.json"
    manifest_json.write_text(
        json.dumps([{"id": "first", "audio_path": f"inputs/{good1.name}"}, f"inputs/{good2.name}"]),
        encoding="utf-8",
    )
    jrows, jerrors = graph_control_flow.discover_batch_items(
        {"manifest_path": str(manifest_json), "continue_on_error": False, "max_items": 10},
        None,
    )
    assert len(jrows) == 2 and jerrors == []
    assert jrows[0]["id"] == "first"


def test_end_to_end_if_switch_skips_unselected_branch_without_side_effects(tmp_path: Path) -> None:
    short_wav = _write_tone(tmp_path / "short.wav", 440.0, duration_sec=0.35, stereo=False)
    graph = {
        "version": 8,
        "name": "switch-diverge-test",
        "nodes": [
            {"id": "src", "type": "audio_source", "params": {"path": str(short_wav)}},
            {
                "id": "sw",
                "type": "graph_if_switch",
                "params": {"metric": "channels", "operator": "==", "threshold": 2.0},
            },
            {"id": "true_eq", "type": "audio_eq", "params": {"high_gain_db": 4.0}},
            {"id": "false_dyn", "type": "audio_dynamics", "params": {"threshold_db": -16.0, "ratio": 3.0}},
        ],
        "edges": [
            {"source": "src", "source_port": "audio", "target": "sw", "target_port": "audio"},
            {"source": "sw", "source_port": "true_branch", "target": "true_eq", "target_port": "audio"},
            {"source": "sw", "source_port": "false_branch", "target": "false_dyn", "target_port": "audio"},
        ],
    }
    outcome, output_dir, sample_dir = _run_graph(tmp_path, graph)
    assert outcome["status"] == "completed", outcome.get("error")

    lineage = json.loads((output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    by_node = {st["node_id"]: st for st in lineage["stages"]}
    assert by_node["sw"]["switch_decision"]["chosen_branch"] == "false_branch"
    assert by_node["true_eq"]["status"] == "skipped"
    assert by_node["true_eq"]["reason"] == "unselected_branch"
    assert by_node["false_dyn"]["status"] == "completed"

    # Zero side-effect files created for skipped branch (stage-03 is true_eq, stage-04 is false_dyn)
    assert not (sample_dir / "stage-03").exists()
    assert (sample_dir / "stage-04" / "00001.dynamics.json").is_file()


def test_end_to_end_if_switch_converging_diamond(tmp_path: Path) -> None:
    stereo_wav = _write_tone(tmp_path / "stereo.wav", 440.0, duration_sec=0.45, stereo=True)
    graph = {
        "version": 8,
        "name": "switch-diamond-test",
        "nodes": [
            {"id": "src", "type": "audio_source", "params": {"path": str(stereo_wav)}},
            {
                "id": "sw",
                "type": "graph_if_switch",
                "params": {"metric": "duration_sec", "operator": ">=", "threshold": 0.4},
            },
            {"id": "true_eq", "type": "audio_eq", "params": {"low_gain_db": 3.0}},
            {"id": "false_ms", "type": "audio_mid_side", "params": {"stereo_width": 0.5}},
            {"id": "export", "type": "audio_export_bundle", "params": {"export_format": "wav_24", "create_zip": True}},
        ],
        "edges": [
            {"source": "src", "source_port": "audio", "target": "sw", "target_port": "audio"},
            {"source": "sw", "source_port": "true_branch", "target": "true_eq", "target_port": "audio"},
            {"source": "sw", "source_port": "false_branch", "target": "false_ms", "target_port": "audio"},
            {"source": "true_eq", "source_port": "audio", "target": "export", "target_port": "audio"},
            {"source": "false_ms", "source_port": "audio", "target": "export", "target_port": "audio"},
        ],
    }
    outcome, output_dir, _sample_dir = _run_graph(tmp_path, graph)
    assert outcome["status"] == "completed", outcome.get("error")

    lineage = json.loads((output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    by_node = {st["node_id"]: st for st in lineage["stages"]}
    assert by_node["true_eq"]["status"] == "completed"
    assert by_node["false_ms"]["status"] == "skipped"
    assert by_node["export"]["status"] == "completed"
    assert any(path.endswith(".zip") for path in lineage["outputs"])


def test_end_to_end_batch_map_executes_downstream_subgraph_per_item(tmp_path: Path) -> None:
    folder = tmp_path / "batch_audio"
    folder.mkdir()
    _write_tone(folder / "01_short.wav", 260.0, duration_sec=0.25, stereo=True)
    _write_tone(folder / "02_long.wav", 520.0, duration_sec=0.60, stereo=True)
    (folder / "03_corrupt.wav").write_bytes(b"corrupt")

    # Batch/Map -> If/Switch (duration >= 0.4) -> (true: EQ, false: Dynamics) -> Export Bundle
    graph = {
        "version": 8,
        "name": "batch-map-subgraph-test",
        "nodes": [
            {
                "id": "batch",
                "type": "graph_batch_map",
                "params": {
                    "input_dir": str(folder),
                    "glob_pattern": "*.wav",
                    "continue_on_error": True,
                    "max_items": 10,
                },
            },
            {
                "id": "sw",
                "type": "graph_if_switch",
                "params": {"metric": "duration_sec", "operator": ">=", "threshold": 0.4},
            },
            {"id": "eq", "type": "audio_eq", "params": {"high_gain_db": 2.0}},
            {"id": "dyn", "type": "audio_dynamics", "params": {"threshold_db": -18.0, "ratio": 2.5}},
            {"id": "exp", "type": "audio_export_bundle", "params": {"export_format": "wav_24", "create_zip": False}},
        ],
        "edges": [
            {"source": "batch", "source_port": "audio", "target": "sw", "target_port": "audio"},
            {"source": "sw", "source_port": "true_branch", "target": "eq", "target_port": "audio"},
            {"source": "sw", "source_port": "false_branch", "target": "dyn", "target_port": "audio"},
            {"source": "eq", "source_port": "audio", "target": "exp", "target_port": "audio"},
            {"source": "dyn", "source_port": "audio", "target": "exp", "target_port": "audio"},
        ],
    }
    outcome, out_dir, _sample_dir = _run_graph(tmp_path, graph)
    assert outcome["status"] == "completed", outcome.get("error")

    lineage = json.loads((out_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    summary_rel = next(p for p in lineage["outputs"] if p.endswith("batch.summary.json"))
    manifest_rel = next(p for p in lineage["outputs"] if p.endswith("batch.output-manifest.csv"))
    summary = json.loads((out_dir / summary_rel).read_text(encoding="utf-8"))
    assert summary["total_items"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert (out_dir / manifest_rel).is_file()

    # Item 01_short went to false_branch (dyn), item 02_long went to true_branch (eq)
    item1_stages = {st["node_id"]: st["status"] for st in lineage["stages"] if st.get("batch_item") == "01_short"}
    item2_stages = {st["node_id"]: st["status"] for st in lineage["stages"] if st.get("batch_item") == "02_long"}
    assert item1_stages["dyn"] == "completed" and item1_stages["eq"] == "skipped"
    assert item2_stages["eq"] == "completed" and item2_stages["dyn"] == "skipped"


def test_p1_1_bpm_switch_routing_and_p1_7_multirow_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _write_tone(tmp_path / "beat.wav", 220.0, duration_sec=0.5, stereo=True)
    # Mock audio_dsp.analyze to return deterministic "bpm" (real key returned by audio_dsp.analyze)
    monkeypatch.setattr(graph_control_flow.audio_dsp, "analyze", lambda samples, rate: {"bpm": 128.0})
    samples, rate = graph_control_flow.audio_dsp.read_audio(wav)
    measured = graph_control_flow.measure_switch_metric(samples, rate, "bpm")
    assert measured == pytest.approx(128.0)
    assert graph_control_flow.evaluate_switch_condition(measured, metric="bpm", operator=">=", threshold=120.0) is True
    assert graph_control_flow.evaluate_switch_condition(measured, metric="bpm", operator="<", threshold=100.0) is False

    # P1-7: Multi-row annotation collection into If/Switch must raise ConfigError instead of silently dropping rows
    wav2 = _write_tone(tmp_path / "beat2.wav", 330.0, duration_sec=0.5, stereo=True)
    csv_path = tmp_path / "multi.csv"
    graph_control_flow.write_collection(csv_path, [
        {"id": "a", "audio_path": str(wav)},
        {"id": "b", "audio_path": str(wav2)},
    ])
    ann = graph_control_flow.AnnotationRef(path=str(csv_path), row_count=2, provenance=graph_control_flow.Provenance(source="t"))
    with pytest.raises(ConfigError, match="2-row collection"):
        graph_control_flow.execute_if_switch(
            {"metric": "duration_sec", "operator": ">=", "threshold": 0.1},
            tmp_path / "sw_out",
            ann,
            graph_control_flow.Provenance(source="t"),
            lambda: None,
        )


def test_p1_2_batch_mixed_join_scheduling_and_invalid_batch_topologies(tmp_path: Path) -> None:
    folder = tmp_path / "batch_in"
    folder.mkdir()
    _write_tone(folder / "item1.wav", 300.0, duration_sec=0.3, stereo=True)
    _write_tone(folder / "item2.wav", 450.0, duration_sec=0.3, stereo=True)
    bed = _write_tone(tmp_path / "bed.wav", 150.0, duration_sec=0.3, stereo=True)

    # Batch declared BEFORE independent audio_source; both feed stem mixer
    graph = {
        "version": 8,
        "name": "batch-mixed-join-test",
        "nodes": [
            {"id": "batch", "type": "graph_batch_map", "params": {"input_dir": str(folder), "glob_pattern": "*.wav"}},
            {"id": "eq", "type": "audio_eq", "params": {"low_gain_db": 1.0}},
            {"id": "bed_src", "type": "audio_source", "params": {"path": str(bed)}},
            {"id": "mix", "type": "audio_stem_mixer", "params": {}},
        ],
        "edges": [
            {"source": "batch", "source_port": "audio", "target": "eq", "target_port": "audio"},
            {"source": "eq", "source_port": "audio", "target": "mix", "target_port": "vocals"},
            {"source": "bed_src", "source_port": "audio", "target": "mix", "target_port": "drums"},
        ],
    }
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    stage_ids = [st.node_id for st in compiled.execution]
    assert stage_ids.index("bed_src") < stage_ids.index("batch")

    outcome, out_dir, _ = _run_graph(tmp_path, graph)
    assert outcome["status"] == "completed", outcome.get("error")
    lineage = json.loads((out_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    summary_rel = next(p for p in lineage["outputs"] if p.endswith("batch.summary.json"))
    summary = json.loads((out_dir / summary_rel).read_text(encoding="utf-8"))
    assert summary["status"] == "completed" and summary["succeeded"] == 2

    # Joining two independent Batch/Map streams must be rejected at compile time
    bad_join = {
        "version": 8,
        "name": "two-batch-join",
        "nodes": [
            {"id": "b1", "type": "graph_batch_map", "params": {"input_dir": str(folder), "glob_pattern": "*.wav"}},
            {"id": "b2", "type": "graph_batch_map", "params": {"input_dir": str(folder), "glob_pattern": "*.wav"}},
            {"id": "mix", "type": "audio_stem_mixer", "params": {}},
        ],
        "edges": [
            {"source": "b1", "source_port": "audio", "target": "mix", "target_port": "vocals"},
            {"source": "b2", "source_port": "audio", "target": "mix", "target_port": "drums"},
        ],
    }
    with pytest.raises(ConfigError, match="independent Batch/Map streams"):
        compile_graph_spec(bad_join, project_root=tmp_path)

    # P2-1: Parent-traversing glob pattern must be rejected
    with pytest.raises(ConfigError, match="parent traversal"):
        graph_control_flow.discover_batch_items({"input_dir": str(folder), "glob_pattern": "../*.wav"}, None)


def test_p1_3_all_failed_batch_fails_parent_and_p2_5_stable_mixer_bus_names(tmp_path: Path) -> None:
    folder = tmp_path / "short_batch"
    folder.mkdir()
    _write_tone(folder / "s1.wav", 300.0, duration_sec=0.2, stereo=True)
    _write_tone(folder / "s2.wav", 400.0, duration_sec=0.2, stereo=True)

    # trim_start_sec=5.0 exceeds 0.2s -> every item fails downstream even with continue_on_error=True
    fail_graph = {
        "version": 8,
        "name": "all-failed-batch",
        "nodes": [
            {"id": "batch", "type": "graph_batch_map", "params": {"input_dir": str(folder), "continue_on_error": True}},
            {"id": "edit", "type": "audio_edit_stitch", "params": {"trim_start_sec": 5.0}},
        ],
        "edges": [
            {"source": "batch", "source_port": "audio", "target": "edit", "target_port": "audio"},
        ],
    }
    outcome, out_dir, _ = _run_graph(tmp_path, fail_graph)
    assert outcome["status"] == "failed"
    summary_files = list(out_dir.rglob("*.summary.json"))
    assert summary_files
    summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
    assert summary["status"] == "failed" and summary["succeeded"] == 0 and summary["failed"] == 2

    # P2-5: Skipping first generic audio input into Stem Mixer must NOT rename audio_2 -> audio
    wav = _write_tone(tmp_path / "mix_src.wav", 440.0, duration_sec=0.3, stereo=True)
    bus_graph = {
        "version": 8,
        "name": "stable-bus-after-skip",
        "nodes": [
            {"id": "src", "type": "audio_source", "params": {"path": str(wav)}},
            {"id": "sw", "type": "graph_if_switch", "params": {"metric": "selector", "selector_value": "false"}},
            {
                "id": "mix",
                "type": "audio_stem_mixer",
                "params": {"audio_gain_db": -12.0, "audio_2_gain_db": 3.0},
            },
        ],
        "edges": [
            {"source": "src", "source_port": "audio", "target": "sw", "target_port": "audio"},
            {"source": "sw", "source_port": "true_branch", "target": "mix", "target_port": "audio"},
            {"source": "sw", "source_port": "false_branch", "target": "mix", "target_port": "audio"},
        ],
    }
    mix_outcome, mix_out, _ = _run_graph(tmp_path, bus_graph)
    assert mix_outcome["status"] == "completed", mix_outcome.get("error")
    reports = list(mix_out.rglob("mix.report.json"))
    assert len(reports) == 1
    rep = json.loads(reports[0].read_text(encoding="utf-8"))
    assert len(rep["stems"]) == 1
    assert rep["stems"][0]["name"] == "audio_2"
    assert rep["stems"][0]["gain_db"] == pytest.approx(3.0)


def test_final_gate_p1_1_batch_map_discovery_errors_and_all_skipped_fail(tmp_path: Path) -> None:
    # Scenario A: 3 items where Switch skips all terminal nodes -> skipped=3, succeeded=0 -> workflow fails (no false success)
    skip_dir = tmp_path / "all_skip_batch"
    skip_dir.mkdir()
    for idx in range(3):
        _write_tone(skip_dir / f"clip_{idx}.wav", 440.0, duration_sec=0.25)

    skip_graph = {
        "version": 8,
        "name": "batch-all-skipped-fails",
        "nodes": [
            {"id": "batch", "type": "graph_batch_map", "params": {"input_dir": str(skip_dir), "continue_on_error": True}},
            {"id": "sw", "type": "graph_if_switch", "params": {"metric": "selector", "selector_value": "false"}},
            {"id": "eq", "type": "audio_eq", "params": {"low_gain_db": 1.0}},
        ],
        "edges": [
            {"source": "batch", "source_port": "audio", "target": "sw", "target_port": "audio"},
            {"source": "sw", "source_port": "true_branch", "target": "eq", "target_port": "audio"},
        ],
    }
    outcome, out_dir, _ = _run_graph(tmp_path, skip_graph)
    assert outcome["status"] == "failed"
    summary = json.loads(next(out_dir.rglob("*.summary.json")).read_text(encoding="utf-8"))
    assert summary["status"] == "skipped"
    assert summary["succeeded"] == 0
    assert summary["skipped"] == 3
    assert summary["failed"] == 0

    # Scenario B: 4 files, 1 corrupt audio file fails discovery validation -> total=4, succeeded=3, failed=1, partial_success
    mixed_dir = tmp_path / "discovery_err_batch"
    mixed_dir.mkdir()
    for idx in range(3):
        _write_tone(mixed_dir / f"good_{idx}.wav", 330.0 + idx * 40.0, duration_sec=0.2)
    (mixed_dir / "z_corrupt.wav").write_bytes(b"NOT_A_VALID_WAV_HEADER")

    mixed_graph = {
        "version": 8,
        "name": "batch-discovery-error-accounting",
        "nodes": [
            {"id": "batch", "type": "graph_batch_map", "params": {"input_dir": str(mixed_dir), "continue_on_error": True}},
            {"id": "eq", "type": "audio_eq", "params": {"low_gain_db": 1.5}},
        ],
        "edges": [
            {"source": "batch", "source_port": "audio", "target": "eq", "target_port": "audio"},
        ],
    }
    m_outcome, m_out, _ = _run_graph(tmp_path, mixed_graph)
    assert m_outcome["status"] == "completed", m_outcome.get("error")
    m_summary = json.loads(next(m_out.rglob("*.summary.json")).read_text(encoding="utf-8"))
    assert m_summary["status"] == "partial_success"
    assert m_summary["total_items"] == 4
    assert m_summary["succeeded"] == 3
    assert m_summary["failed"] == 1
    assert m_summary["skipped"] == 0

    # Scenario C: 2 invalid files, 0 valid files, continue_on_error=True -> writes summary/manifest and fails cleanly
    all_bad_dir = tmp_path / "all_invalid_batch"
    all_bad_dir.mkdir()
    (all_bad_dir / "bad_01.wav").write_bytes(b"CORRUPT_1")
    (all_bad_dir / "bad_02.wav").write_bytes(b"CORRUPT_2")

    all_bad_graph = {
        "version": 8,
        "name": "batch-all-invalid-writes-summary",
        "nodes": [
            {"id": "batch", "type": "graph_batch_map", "params": {"input_dir": str(all_bad_dir), "continue_on_error": True}},
            {"id": "eq", "type": "audio_eq", "params": {"low_gain_db": 1.0}},
        ],
        "edges": [
            {"source": "batch", "source_port": "audio", "target": "eq", "target_port": "audio"},
        ],
    }
    b_outcome, b_out, _ = _run_graph(tmp_path, all_bad_graph)
    assert b_outcome["status"] == "failed"
    b_summary = json.loads(next(b_out.rglob("*.summary.json")).read_text(encoding="utf-8"))
    assert b_summary["status"] == "failed"
    assert b_summary["total_items"] == 2
    assert b_summary["succeeded"] == 0
    assert b_summary["failed"] == 2
    assert b_summary["skipped"] == 0
    assert all(item.get("stage") == "discovery" for item in b_summary["items"])
    assert not list(b_out.rglob("*.output-manifest.csv"))
    assert list(b_out.rglob("batch.report.json"))
