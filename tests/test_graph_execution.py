from __future__ import annotations

import json
import struct
import threading
import wave
from pathlib import Path

import pytest

from arrietty.artifact_contracts import AudioRef, ContractError, Provenance
from arrietty.cli import generate_command
from arrietty.config import ConfigError, load_run_config
from arrietty.graph import compile_graph_spec, materialize_graph_run
from arrietty.graph_sink_select import select_graph_sink
from arrietty.graph_templates import _inference_template_graph
from arrietty.training.artifact_index import load_artifact_index
from arrietty.training.runtime import TrainerManager


def _inference(root: Path, backend: str, prefix: str = "") -> dict:
    graph = _inference_template_graph(root, backend)
    graph["name"] = "Audio workflow"
    for node in graph["nodes"]:
        params = node["params"]
        if node["type"] == "checkpoint_index":
            params["selected_checkpoint_path"] = str(root / "adapter")
        if node["type"] == f"assets_{backend}":
            params["download_checkpoints"] = False
        if node["type"] == f"runtime_{backend}":
            params.update(device="cpu", precision="fp32")
        node["id"] = prefix + node["id"]
    for edge in graph["edges"]:
        edge["source"] = prefix + edge["source"]
        edge["target"] = prefix + edge["target"]
    return graph


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def _sweep(root: Path, backend: str = "acestep", **params) -> dict:
    graph = _inference(root, backend)
    graph["nodes"].append({"id": "grid", "type": "parameter_sweep", "params": params})
    graph["edges"].append({"source": "grid", "source_port": "sweep", "target": "inference", "target_port": "sweep"})
    return graph


def _chain(root: Path, *, consumer: str = "sonicmaster", source_rate: int = 24_000, target_rate: int = 24_000) -> dict:
    first, second = _inference(root, "acestep", "first-"), _inference(root, consumer, "second-")
    _node(first, "first-inference")["params"].update(audio_output_sample_rate=source_rate, audio_output_channels=1)
    _node(second, "second-inference")["params"].update(audio_input_sample_rate=target_rate, audio_input_channels=1)
    if consumer == "sonicmaster":
        next(node for node in second["nodes"] if "source_audio" in node["params"])["params"]["source_audio"] = ""
    if consumer == "sonicmaster":
        next(node for node in second["nodes"] if "source_audio" in node["params"])["params"]["source_audio"] = ""
    edge = {"source": "first-inference", "source_port": "audio", "target": "second-inference", "target_port": "audio"}
    return {**first, "nodes": first["nodes"] + second["nodes"], "edges": first["edges"] + second["edges"] + [edge]}


def _wav(path: Path, rate: int = 24_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x00\x10" * 8000)


def _mock_children(monkeypatch, seen, *, rate=24_000, blocking=None):
    def render(_manager, run):
        config = load_run_config(run.record.config_path)
        seen.append(config)
        if blocking is not None:
            blocking.set()
            assert run.stop_event.wait(10)
            run.record.status = "cancelled"
            return
        if config.trainer.backend in {"sonicmaster", "seedvc"}:
            source = getattr(config, config.trainer.backend).source_audio
            with wave.open(str(source), "rb") as stream:
                assert stream.getframerate() == rate
                assert stream.getnchannels() == 1
                assert stream.readframes(1) == b"\x00\x10"
        _wav(run.record.sample_dir / "render.wav", rate)
        run.record.status = "running"
        run.completion_ready = True

    monkeypatch.setattr(TrainerManager, "_execute_run_body", render)


def _launch(root: Path, graph: dict):
    compiled = compile_graph_spec(graph, root)
    config_path, graph_path = materialize_graph_run(compiled, root)
    manager = TrainerManager(root)
    run = manager.start_run(config_path, graph_path=graph_path)
    return manager, run


def test_sweep_compiles_and_reloads_four_labeled_points(tmp_path):
    graph = _sweep(tmp_path, seed=[17, 3], cfg_scale="1, 2.5", max_runs=4)
    plan = compile_graph_spec(graph, tmp_path)
    children = plan.execution[0].children
    assert [(child.config.eval.seed, child.config.eval.cfg_strength) for child in children] == [
        (17, 1.0), (17, 2.5), (3, 1.0), (3, 2.5),
    ]
    assert children[0].label == "seed=17 · cfg_scale=1.0"
    assert len({child.label for child in children}) == 4
    assert plan.diagnostics[-1]["child_runs"] == plan.diagnostics[-1]["max_runs"] == 4
    config_path, graph_path = materialize_graph_run(plan, tmp_path)
    reloaded = compile_graph_spec(json.loads(graph_path.read_text(encoding="utf-8")), tmp_path)
    assert reloaded.to_dict()["execution"] == plan.to_dict()["execution"]
    assert config_path.read_text(encoding="utf-8") == reloaded.yaml_text
    with pytest.raises(ConfigError, match="requires its workflow.graph.json"):
        load_run_config(config_path)
    _node(graph, "grid")["params"]["max_runs"] = 3
    with pytest.raises(ConfigError, match="4 child runs, exceeding max_runs 3"):
        compile_graph_spec(graph, tmp_path)


@pytest.mark.parametrize("params, message", [
    ({"seed": [1, 1]}, "duplicate"),
    ({"seed": [True]}, "seed values"),
    ({"cfg_scale": "nan"}, "cfg_scale values"),
    ({"lora_strength": [0.5]}, "does not support.*lora_strength"),
])
def test_sweep_rejects_invalid_axes(tmp_path, params, message):
    with pytest.raises(ConfigError, match=message):
        compile_graph_spec(_sweep(tmp_path, **params), tmp_path)


def test_sweep_compiles_lora_strength_for_stable_audio(tmp_path):
    plan = compile_graph_spec(_sweep(tmp_path, "stable_audio3", lora_strength=[0, 0.5]), tmp_path)
    assert [child.config.stable_audio3.lora_strength for child in plan.execution[0].children] == [0, 0.5]


def test_sweep_rejects_seed_when_scalar_backend_does_not_consume_it(tmp_path):
    with pytest.raises(ConfigError, match="audiogen does not support.*seed"):
        compile_graph_spec(_sweep(tmp_path, "audiogen", seed=[4, 5]), tmp_path)


def test_chain_can_sweep_terminal_guidance(tmp_path):
    graph = _chain(tmp_path)
    graph["nodes"].append({"id": "grid", "type": "parameter_sweep", "params": {"seed": [7, 9], "cfg_scale": [2]}})
    graph["edges"].append({
        "source": "grid", "source_port": "sweep", "target": "second-inference", "target_port": "sweep",
    })
    terminal = compile_graph_spec(graph, tmp_path).execution[-1]
    assert [(child.config.eval.seed, child.config.sonicmaster.guidance_scale) for child in terminal.children] == [(7, 2), (9, 2)]


def test_mock_sweep_persists_labels_on_review_artifacts(tmp_path, monkeypatch):
    seen = []
    _mock_children(monkeypatch, seen)
    manager, run = _launch(tmp_path, _sweep(tmp_path, seed=[4, 5], cfg_scale=[1, 2], max_runs=4))
    assert manager.wait_for_run(run.run_id)["status"] == "completed"
    assert len(seen) == 4
    samples = [item for item in load_artifact_index(run.output_dir, refresh=True)["artifacts"] if item["kind"] == "sample"]
    assert {item["sweep_id"] for item in samples} == {"sweep-01", "sweep-02", "sweep-03", "sweep-04"}
    assert {item["sweep_label"] for item in samples} == {f"seed={seed} · cfg_scale={cfg}.0" for seed in [4, 5] for cfg in [1, 2]}


def test_managed_cli_uses_snapshot_workspace_outside_current_directory(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    plan = compile_graph_spec(_sweep(root, seed=[4, 5]), root)
    config_path, _ = materialize_graph_run(plan, root)
    monkeypatch.chdir(tmp_path)
    seen = []
    _mock_children(monkeypatch, seen)
    assert generate_command(str(config_path)) == 0
    assert [config.eval.seed for config in seen] == [4, 5]


def test_sweep_cancellation_stops_active_child_and_blocks_next(tmp_path, monkeypatch):
    seen = []
    started = threading.Event()
    _mock_children(monkeypatch, seen, blocking=started)
    manager, run = _launch(tmp_path, _sweep(tmp_path, seed=[4, 5]))
    assert started.wait(10)
    assert manager.stop_run(run.run_id)
    assert manager.wait_for_run(run.run_id)["status"] == "cancelled"
    assert len(seen) == 1


@pytest.mark.parametrize("consumer", ["seedvc", "sonicmaster"])
def test_audio_chain_compiles_and_hands_off_wav_with_lineage(tmp_path, monkeypatch, consumer):
    graph = _chain(tmp_path, consumer=consumer)
    graph["nodes"].append({
        "id": "upstream-quality", "type": "audio_quality_gate", "params": {"minimum_seconds": 0.1},
    })
    graph["edges"].append({
        "source": "first-inference", "source_port": "samples", "target": "upstream-quality", "target_port": "samples",
    })
    upstream_only = compile_graph_spec(select_graph_sink(graph, "first-inference"), tmp_path)
    assert upstream_only.config.quality.audio_minimum_seconds == 0.1
    assert not upstream_only.execution
    selected = select_graph_sink(graph, "second-inference")
    compiled = compile_graph_spec(selected, tmp_path)
    first, second = compiled.execution
    assert first.node_id == "first-inference"
    assert first.children[0].config.quality.audio_minimum_seconds == 0.1
    assert second.input_link is not None
    assert second.input_link.source == first.node_id
    assert second.input_link.required.sample_rate_hz == 24_000
    assert second.input_link.output.kind == "audio"
    seen = []
    _mock_children(monkeypatch, seen)
    manager, run = _launch(tmp_path, selected)
    outcome = manager.wait_for_run(run.run_id)
    assert outcome["status"] == "completed", outcome
    assert [config.trainer.backend for config in seen] == ["acestep", consumer]
    lineage = json.loads((run.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    upstream, downstream = lineage["stages"]
    handoff = downstream["input"]
    assert handoff == upstream["output"]
    assert handoff["sample_rate_hz"] == 24_000 and handoff["channels"] == 1
    assert handoff["provenance"]["source"] == upstream["child_run_id"]
    assert handoff["path"] == str(getattr(seen[1], consumer).source_audio)


def test_audio_chain_rejects_wrong_port_rate_and_channels(tmp_path):
    graph = _chain(tmp_path)
    link = graph["edges"][-1]
    link["source_port"] = "samples"
    with pytest.raises(ConfigError, match="Port mismatch:.*sample_collection.*audio"):
        compile_graph_spec(graph, tmp_path)
    link["source_port"] = "audio"
    _node(graph, "second-inference")["params"]["audio_input_sample_rate"] = 48_000
    with pytest.raises(ConfigError, match=r"sample rate \(Hz\) 24000, consumer requires 48000"):
        compile_graph_spec(graph, tmp_path)
    _node(graph, "second-inference")["params"].update(audio_input_sample_rate=24_000, audio_input_channels=2)
    with pytest.raises(ConfigError, match="channel count 1, consumer requires 2"):
        compile_graph_spec(graph, tmp_path)


def test_audio_chain_rejects_actual_wav_rate_before_starting_consumer(tmp_path, monkeypatch):
    seen = []
    _mock_children(monkeypatch, seen, rate=16_000)
    manager, run = _launch(tmp_path, _chain(tmp_path, source_rate=0))
    outcome = manager.wait_for_run(run.run_id)
    assert outcome["status"] == "failed"
    assert "16000, consumer requires 24000" in outcome["error"]
    assert len(seen) == 1


def test_audio_ref_reads_float_wav_and_rejects_truncated_data(tmp_path):
    path = tmp_path / "float.wav"
    fmt = struct.pack("<HHIIHH", 3, 2, 48_000, 48_000 * 8, 8, 32)
    frames = struct.pack("<ff", 0.1, -0.1)
    chunks = struct.pack("<4sI", b"fmt ", len(fmt)) + fmt + struct.pack("<4sI", b"data", len(frames)) + frames
    data = struct.pack("<4sI4s", b"RIFF", len(chunks) + 4, b"WAVE") + chunks
    path.write_bytes(data)
    ref = AudioRef.from_wav(path, artifact_id="render", provenance=Provenance(source="producer"))
    assert (ref.sample_rate_hz, ref.channels) == (48_000, 2)
    path.write_bytes(data[:-1])
    with pytest.raises(ContractError, match="truncated"):
        AudioRef.from_wav(path, artifact_id="render", provenance=Provenance())
