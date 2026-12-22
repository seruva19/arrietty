from __future__ import annotations

import json
import wave
from array import array
from pathlib import Path

import pytest
import yaml

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph
from arrietty.training import artifact_index, runtime_execute
from arrietty.training.runtime_state import ManagedRun, RunRecord


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def _graph(root: Path, output_root: Path) -> dict:
    graph = _inference_template_graph(root, "musicgen", _node_type_map(root))
    _node(graph, "model")["params"]["checkpoints_dir"] = str(root / "model-assets" / "weights")
    _node(graph, "checkpoint-stack")["params"].update(
        selected_checkpoint_path=str(root / "trained-adapter"), selected_checkpoint_step=12,
    )
    _node(graph, "generation-prompt")["params"].update(
        lyrics="retained lyrics", style_prompt="warm strings", seed=17, candidate_count=1,
    )
    target = next((node for node in graph["nodes"] if node["type"] == "output_target"), None)
    if target is None:
        _node(graph, "inference")["params"]["workflow_output_dir"] = str(output_root)
    else:
        target["params"]["output_dir"] = str(output_root)
    return graph


def _compiled(root: Path):
    return compile_graph_spec(_graph(root, root / "workflow-output"), project_root=root)


def _loaded(compiled, root: Path) -> RunConfig:
    return RunConfig.from_dict(yaml.safe_load(compiled.yaml_text), base_dir=root)


def _managed(config: RunConfig, run_id: str) -> ManagedRun:
    run_dir = (config.output_dir / run_id).resolve()
    run_dir.mkdir(parents=True)
    return ManagedRun(record=RunRecord(
        run_id=run_id, project_name=config.project_name, model_variant=config.trainer.model_variant,
        config_path=run_dir / "config.resolved.yaml", output_dir=run_dir, sample_dir=run_dir / "samples",
        dataset_json=run_dir / "dataset.json", tensor_dir=run_dir / "tensors",
        backend=config.trainer.backend, run_mode="generate", status="running",
    ))


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(array("h", [1000, -1000] * 2000).tobytes())


def _mock_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_execute, "_runtime_contract", lambda *_: ("native", "mock", "generate"))
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)

    def generate(managed, config, label, module, function):
        if config.trainer.backend == "folkrnn":
            path = config.folkrnn.output_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("X:1\nK:C\nCDEF|\n", encoding="utf-8")
        else:
            target = config.eval.audio_output
            path = target if target.suffix.lower() == ".wav" else target / "generated.wav"
            _write_wav(path)

    monkeypatch.setattr(runtime_execute, "_execute_native_trainer", generate)


def _manifest(managed: ManagedRun) -> dict:
    return json.loads((managed.record.output_dir / "eval.outputs.json").read_text(encoding="utf-8"))


def test_template_compiles_target_policy_and_yaml_roundtrip(tmp_path: Path) -> None:
    compiled = _compiled(tmp_path)
    config = compiled.config
    assert config.output_dir == (tmp_path / "workflow-output").resolve()
    assert config.eval.output_policy == "run_relative"
    assert config.eval.audio_output == Path("inference")
    assert config.eval.lyrics == "retained lyrics"
    assert config.eval.style_prompt == "warm strings"
    assert any(item["code"] == "prompt_field_unsupported" for item in compiled.to_dict()["diagnostics"])
    restored = _loaded(compiled, tmp_path)
    assert restored.output_dir == config.output_dir
    assert restored.eval.output_policy == "run_relative"
    assert restored.eval.audio_output == Path("inference")
    assert restored.eval.lyrics == config.eval.lyrics
    assert restored.eval.reference_audio == config.eval.reference_audio


def test_legacy_graph_and_explicit_absolute_output_keep_historical_meaning(tmp_path: Path) -> None:
    graph = _graph(tmp_path, tmp_path / "new-target")
    graph["nodes"] = [node for node in graph["nodes"] if node["type"] != "output_target"]
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] != "artifact-output"]
    params = _node(graph, "inference")["params"]
    params.pop("output_policy", None)
    params.pop("workflow_output_dir", None)
    explicit = tmp_path / "user-selected" / "audio.wav"
    params["audio_output"] = str(explicit)
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    assert compiled.config.eval.output_policy == "legacy_explicit"
    assert compiled.config.eval.audio_output == explicit.resolve()
    assert compiled.config.output_dir == (tmp_path / "model-assets" / "eval-output").resolve()
    restored = _loaded(compiled, tmp_path)
    assert restored.eval.audio_output == explicit.resolve()
    payload = yaml.safe_load(compiled.yaml_text)
    payload["eval"].pop("output_policy")
    assert RunConfig.from_dict(payload, base_dir=tmp_path).eval.audio_output == explicit.resolve()


@pytest.mark.parametrize("bad", ["../escape.wav", "sub/../../escape", "/tmp/escape.wav", "C:\\escape\\out.wav"])
def test_run_relative_rejects_absolute_and_escaping_paths(tmp_path: Path, bad: str) -> None:
    payload = yaml.safe_load(_compiled(tmp_path).yaml_text)
    payload["eval"]["audio_output"] = bad
    with pytest.raises(ConfigError, match="run-relative"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_two_real_generation_dispatches_write_distinct_wavs_and_index(tmp_path: Path, monkeypatch) -> None:
    from arrietty.artifact_contracts import validate_reference

    _mock_native(monkeypatch)
    compiled = _compiled(tmp_path)
    paths = []
    for run_id in ("run-one", "run-two"):
        config = _loaded(compiled, tmp_path)
        config.eval.compare_base = False
        managed = _managed(config, run_id)
        runtime_execute.execute_backend_run(managed, config)
        manifest = _manifest(managed)
        assert manifest["version"] == 1 and manifest["status"] == "generated"
        assert manifest["status_scope"] == "generation"
        assert manifest["run_ref"]["run_id"] == run_id
        assert len(manifest["outputs"]) == 1
        output = manifest["outputs"][0]
        path = Path(output["path"])
        assert path.is_file() and path.is_relative_to(managed.record.sample_dir)
        assert validate_reference(output["artifact_ref"], kind="audio").status == "valid"
        assert output["artifact_ref"]["sample_rate_hz"] == 8000
        assert output["artifact_ref"]["channels"] == 1
        index = artifact_index.write_artifact_index(managed.record.output_dir)
        assert any(item["name"] == "eval.outputs.json" for item in index["artifacts"])
        assert artifact_index.artifact_path(managed.record.output_dir, output["artifact_id"]) == path
        assert config.to_dict()["eval"]["audio_output"] == "inference"
        assert RunConfig.from_dict(config.to_dict(), base_dir=tmp_path).eval.audio_output == Path("inference")
        paths.append(path)
    assert paths[0] != paths[1]
    assert all(path.is_relative_to((tmp_path / "workflow-output").resolve()) for path in paths)
    assert not (tmp_path / "model-assets" / "eval-output").exists()


def test_comparison_and_candidates_keep_distinct_routes_and_lineage(tmp_path: Path, monkeypatch) -> None:
    _mock_native(monkeypatch)
    monkeypatch.setattr(runtime_execute, "GENERATION_ADAPTER_POLICIES", {
        **runtime_execute.GENERATION_ADAPTER_POLICIES, "musicgen": "optional-base",
    })
    config = _loaded(_compiled(tmp_path), tmp_path)
    config.eval.compare_base = True
    config.eval.candidate_count = 2
    managed = _managed(config, "comparison-run")
    runtime_execute.execute_backend_run(managed, config)
    manifest = _manifest(managed)
    assert manifest["status"] == "generated"
    assert {(item["variant"], item["candidate"], item["seed"]) for item in manifest["attempts"]} == {
        ("base", 1, 17), ("base", 2, 18), ("lora", 1, 17), ("lora", 2, 18),
    }
    paths = [Path(item["path"]) for item in manifest["outputs"]]
    assert len(paths) == len(set(paths)) == 4
    assert all(path.is_file() and path.is_relative_to(managed.record.sample_dir) for path in paths)
    index = artifact_index.write_artifact_index(managed.record.output_dir)
    ids = {item["artifact_id"] for item in index["artifacts"] if item["kind"] == "sample"}
    assert ids == {item["artifact_id"] for item in manifest["outputs"]}


def test_symbolic_comparison_routes_each_candidate_inside_run(tmp_path: Path, monkeypatch) -> None:
    _mock_native(monkeypatch)
    config = _loaded(_compiled(tmp_path), tmp_path)
    config.trainer.backend = "folkrnn"
    config.folkrnn.output_path = None
    config.folkrnn.adapter_path = tmp_path / "selected-adapter"
    config.eval.compare_base = True
    config.eval.candidate_count = 2
    managed = _managed(config, "symbolic-run")
    runtime_execute.execute_backend_run(managed, config)
    manifest = _manifest(managed)
    assert manifest["status"] == "generated"
    assert len(manifest["outputs"]) == 4
    for output in manifest["outputs"]:
        path = Path(output["path"])
        assert path.suffix == ".abc" and path.is_file()
        assert path.is_relative_to(managed.record.sample_dir)
        assert output["artifact_ref"]["kind"] == "score"
        assert artifact_index.artifact_path(managed.record.output_dir, output["artifact_id"]) == path


@pytest.mark.parametrize("failure", ["missing", "failed"])
def test_missing_or_failed_generation_never_claims_completion(tmp_path: Path, monkeypatch, failure: str) -> None:
    _mock_native(monkeypatch)
    config = _loaded(_compiled(tmp_path), tmp_path)
    config.eval.compare_base = False
    managed = _managed(config, failure)

    def generate(managed, config, label, module, function):
        if failure == "failed":
            _write_wav(config.eval.audio_output / "partial.wav")
            raise RuntimeError("synthetic backend failure")

    monkeypatch.setattr(runtime_execute, "_execute_native_trainer", generate)
    with pytest.raises((ConfigError, RuntimeError)):
        runtime_execute.execute_backend_run(managed, config)
    manifest = _manifest(managed)
    assert manifest["status"] == failure
    assert manifest["attempts"][0]["status"] == failure
    assert all(item["status"] != "generated" for item in manifest["outputs"])


def test_symlink_escape_and_explicit_backend_destination_are_rejected(tmp_path: Path, monkeypatch) -> None:
    _mock_native(monkeypatch)
    config = _loaded(_compiled(tmp_path), tmp_path)
    config.eval.compare_base = False
    managed = _managed(config, "symlink-run")
    outside = tmp_path / "outside"
    outside.mkdir()
    managed.record.sample_dir.mkdir()
    try:
        (managed.record.sample_dir / "inference").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    with pytest.raises(ConfigError, match="symlink"):
        runtime_execute.execute_backend_run(managed, config)
    assert not list(outside.iterdir())

    other = _loaded(_compiled(tmp_path), tmp_path)
    other.trainer.backend = "folkrnn"
    selected = tmp_path / "explicit.abc"
    other.folkrnn.output_path = selected
    managed_other = _managed(other, "explicit-run")
    with pytest.raises(ConfigError, match="legacy_explicit"):
        runtime_execute.execute_backend_run(managed_other, other)
    assert other.folkrnn.output_path == selected
    assert not selected.exists()


def test_old_index_reference_and_url_keep_opaque_id_and_scope(tmp_path: Path) -> None:
    run_dir = tmp_path / "old-run"
    sample = run_dir / "samples" / "old.wav"
    _write_wav(sample)
    outside = tmp_path / "outside.wav"
    _write_wav(outside)
    legacy_id = "old-opaque-sample-id"
    payload = {
        "version": 3, "run_dir": str(run_dir), "artifacts": [
            {"kind": "sample", "artifact_id": legacy_id, "path": str(sample),
             "relative_path": "samples/old.wav", "artifact_ref": {
                 "kind": "audio", "version": 0, "audio_path": str(sample),
                 "sample_rate": 8000, "channels": 1, "producer_note": "preserved",
             }},
            {"kind": "sample", "artifact_id": "escape-id", "path": str(outside),
             "relative_path": "../outside.wav"},
        ],
    }
    cache = run_dir / "artifacts.json"
    original = json.dumps(payload)
    cache.write_text(original, encoding="utf-8")
    index = artifact_index.load_artifact_index(run_dir)
    item = next(item for item in index["artifacts"] if item["kind"] == "sample")
    assert item["artifact_id"] == legacy_id
    assert item["artifact_ref"]["version"] == 1
    assert item["artifact_ref"]["sample_rate_hz"] == 8000
    assert item["artifact_ref"]["producer_note"] == "preserved"
    assert artifact_index.artifact_path(run_dir, legacy_id) == sample.resolve()
    assert artifact_index.artifact_path(run_dir, "escape-id") is None
    assert cache.read_text(encoding="utf-8") == original


def test_legacy_external_retention_still_obeys_declared_scope(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    selected = tmp_path / "external" / "selected.wav"
    unrelated = selected.parent / "unrelated.wav"
    _write_wav(selected)
    _write_wav(unrelated)
    (run_dir / "events.jsonl").write_text(json.dumps({
        "kind": "sample", "payload": {"path": str(selected), "other": str(unrelated)},
    }) + "\n", encoding="utf-8")
    retained = artifact_index.materialize_declared_outputs(run_dir, selected)
    assert retained == [run_dir / "samples" / "selected.wav"]
    assert selected.is_file() and unrelated.is_file()
    assert not (run_dir / "samples" / "unrelated.wav").exists()


def test_manager_uses_workflow_root_for_actual_mocked_generation(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training.runtime import TrainerManager

    _mock_native(monkeypatch)
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    monkeypatch.setattr("arrietty.training.runtime.validate_vendor_repo", lambda *_: None)
    monkeypatch.setattr("arrietty.adapter_quality.inspect_adapter_tree", lambda *_args, **_kwargs: {"ok": True})
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager, "_ensure_checkpoints", lambda *_: None)
    config = _loaded(_compiled(tmp_path), tmp_path)
    config.eval.compare_base = False
    config.trainer.capture_system_stats = False
    config.quality.audio_fail_run = False
    config.quality.adapter_fail_run = False
    record = manager.start_run(config)
    final = manager.wait_for_run(record.run_id)
    assert final["status"] == "completed", final.get("error")
    assert record.output_dir.resolve().is_relative_to((tmp_path / "workflow-output").resolve())
    manifest = json.loads((record.output_dir / "eval.outputs.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "generated"
    output = manifest["outputs"][0]
    assert artifact_index.artifact_path(record.output_dir, output["artifact_id"]) == Path(output["path"])
    assert not (tmp_path / "model-assets" / "eval-output").exists()
