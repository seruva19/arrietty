"""CPU-only coverage of eval output scope and graph integration."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

import arrietty.api as api
from arrietty.config import ConfigError
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _graph_templates, _inference_template_graph
from arrietty.server_security import validate_config_output_scope


def _error_body(response):
    body = response.json()
    assert set(body) == {"code", "message", "hint"}
    assert body["code"] == "invalid_request" and body["hint"] is None
    assert isinstance(body["message"], str) and body["message"]
    return body


def _scope_config(
    root: Path,
    *,
    audio_output: object = Path("inference"),
    policy: str = "run_relative",
    bound: bool = False,
    output_dir: Path | None = None,
    sample_subdir: str | Path = "samples",
) -> SimpleNamespace:
    return SimpleNamespace(
        output_dir=output_dir if output_dir is not None else root / "workflow",
        eval=SimpleNamespace(audio_output=audio_output, output_policy=policy, _output_bound=bound),
        dataset=SimpleNamespace(dataset_json=None, yue_jsonl=None, tensor_dir=None),
        trainer=SimpleNamespace(
            backend="musicgen", checkpoints_dir=root / "checkpoints",
            precompute_cache_dir=None, sample_subdir=sample_subdir,
        ),
    )


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def _inference_graph(
    root: Path, backend: str = "musicgen", *, output_root: Path | None = None,
) -> dict:
    definitions = _node_type_map(root)
    graph = _inference_template_graph(root, backend, definitions)
    graph["name"] = "Output scope test"
    _node(graph, "checkpoint-stack")["params"].update(
        selected_checkpoint_path=str(root / "adapter"), selected_checkpoint_step=10,
    )
    target = root / "workflow-output" if output_root is None else output_root
    output_node = next((node for node in graph["nodes"] if node["type"] == "output_target"), None)
    if output_node is None:
        _node(graph, "inference")["params"]["workflow_output_dir"] = str(target)
    else:
        output_node["params"]["output_dir"] = str(target)
    if backend == "musicgen":
        prompt = _node(graph, "generation-prompt")
        prompt["params"].update({
            field["key"]: field["default"]
            for field in definitions["generation_prompt"]["fields"]
            if "default" in field
        })
        prompt["params"].update(
            lyrics="retained lyrics", style_prompt="", reference_audio=None,
            duration_seconds=30.0, seed=0, steps=16, cfg_strength=2.0, candidate_count=1,
        )
    return graph


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory symlink creation is unavailable: {exc}")


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "project"
    (root / "web").mkdir(parents=True)
    (root / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    manager = Mock()
    manager.list_runs.return_value = []
    manager.start_run.return_value.to_dict.return_value = {
        "run_id": "scope-123", "project_name": "Recorded project", "status": "queued",
    }
    monkeypatch.setattr(api, "get_trainer_manager", lambda _root: manager)
    with TestClient(api.create_app(root, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        yield root, client, manager


@pytest.mark.parametrize(
    ("destination", "sample_subdir"),
    [
        (Path("inference"), "samples"),
        (Path("nested/result.wav"), Path("review/samples")),
        ("nested/result.wav", "samples"),
        (None, "samples"),
    ],
)
def test_unbound_destination_is_relative_to_target_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination, sample_subdir,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    config = _scope_config(root, audio_output=destination, sample_subdir=sample_subdir)
    validate_config_output_scope(config, root, allow_external=False)
    assert config.eval.audio_output == destination


@pytest.mark.parametrize(
    "bad",
    [
        "../outside.wav", "nested/../inside.wav", "/absolute.wav", "C:/absolute.wav",
        r"C:\absolute.wav", r"..\outside.wav", r"\\server\share\file.wav", "~/outside.wav",
    ],
)
def test_unbound_audio_rejects_nonportable_destinations_even_with_external_opt_in(
    tmp_path: Path, bad: str,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _scope_config(root, audio_output=bad)
    for allow_external in (False, True):
        with pytest.raises(ConfigError, match="run-relative"):
            validate_config_output_scope(config, root, allow_external=allow_external)


@pytest.mark.parametrize(
    "bad", ["../elsewhere", "inside/../samples", "/absolute", "C:/absolute", r"..\elsewhere"],
)
def test_unbound_sample_subdir_must_be_portable_and_contained(tmp_path: Path, bad: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _scope_config(root, sample_subdir=bad)
    for allow_external in (False, True):
        with pytest.raises(ValueError, match="trainer.sample_subdir"):
            validate_config_output_scope(config, root, allow_external=allow_external)


def test_unbound_sample_directory_symlink_cannot_escape_output_target(tmp_path: Path) -> None:
    root = tmp_path / "project"
    output_dir = root / "workflow"
    output_dir.mkdir(parents=True)
    outside_samples = root / "elsewhere"
    outside_samples.mkdir()
    _link(output_dir / "samples", outside_samples)
    config = _scope_config(root)
    for allow_external in (False, True):
        with pytest.raises(ValueError, match="trainer.sample_subdir"):
            validate_config_output_scope(config, root, allow_external=allow_external)


@pytest.mark.parametrize("outside_project", [False, True])
def test_unbound_audio_symlink_cannot_escape_samples(tmp_path: Path, outside_project: bool) -> None:
    root = tmp_path / "project"
    samples = root / "workflow" / "samples"
    samples.mkdir(parents=True)
    escape = tmp_path / "external" if outside_project else root / "elsewhere"
    escape.mkdir()
    _link(samples / "redirect", escape)
    config = _scope_config(root, audio_output=Path("redirect/result.wav"))
    for allow_external in (False, True):
        with pytest.raises(ValueError, match=r"eval\.audio_output.*sample_subdir"):
            validate_config_output_scope(config, root, allow_external=allow_external)


def test_external_output_target_requires_opt_in(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _scope_config(root, output_dir=tmp_path / "external")
    with pytest.raises(ValueError, match="output_dir"):
        validate_config_output_scope(config, root, allow_external=False)
    validate_config_output_scope(config, root, allow_external=True)
    assert config.eval.audio_output == Path("inference")


def test_symlinked_output_target_requires_external_opt_in(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    target = root / "linked-output"
    _link(target, external)
    config = _scope_config(root, output_dir=target)
    with pytest.raises(ValueError, match="output_dir"):
        validate_config_output_scope(config, root, allow_external=False)
    validate_config_output_scope(config, root, allow_external=True)


def test_run_relative_still_checks_other_output_candidates(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _scope_config(root)
    for owner, field in (
        (config.dataset, "tensor_dir"), (config.trainer, "precompute_cache_dir"),
    ):
        setattr(owner, field, tmp_path / f"external-{field}")
        with pytest.raises(ValueError, match=field):
            validate_config_output_scope(config, root, allow_external=False)
        validate_config_output_scope(config, root, allow_external=True)
        setattr(owner, field, None)
    config.trainer.checkpoints_dir = tmp_path / "external-checkpoints"
    validate_config_output_scope(config, root, allow_external=False)
    with pytest.raises(ValueError, match="checkpoints_dir"):
        validate_config_output_scope(config, root, allow_external=False, include_checkpoint_download=True)
    validate_config_output_scope(config, root, allow_external=True, include_checkpoint_download=True)


def test_bound_output_is_checked_as_an_actual_path(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    actual = root / "workflow" / "run-123" / "samples" / "inference" / "result.wav"
    config = _scope_config(root, audio_output=actual, bound=True)
    validate_config_output_scope(config, root, allow_external=False)
    config.eval.audio_output = tmp_path / "external" / "result.wav"
    with pytest.raises(ValueError, match=r"eval\.audio_output"):
        validate_config_output_scope(config, root, allow_external=False)
    validate_config_output_scope(config, root, allow_external=True)


def test_bound_output_symlink_is_checked_as_an_actual_path(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    _link(root / "bound-link", external)
    config = _scope_config(root, audio_output=root / "bound-link" / "result.wav", bound=True)
    with pytest.raises(ValueError, match=r"eval\.audio_output"):
        validate_config_output_scope(config, root, allow_external=False)
    validate_config_output_scope(config, root, allow_external=True)


def test_legacy_explicit_paths_keep_historical_scope_and_external_behavior(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _scope_config(root, policy="legacy_explicit", audio_output=root / "chosen" / "old.wav")
    (config.output_dir / "review").mkdir(parents=True)
    config.trainer.sample_subdir = "review/../samples"
    validate_config_output_scope(config, root, allow_external=False)
    config.eval.audio_output = tmp_path / "external.wav"
    with pytest.raises(ValueError, match=r"eval\.audio_output"):
        validate_config_output_scope(config, root, allow_external=False)
    config.trainer.sample_subdir = "../escaped"
    validate_config_output_scope(config, root, allow_external=True)


def test_compiled_legacy_destination_is_project_based_not_sample_based(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    graph = _inference_graph(root)
    sink = _node(graph, "inference")["params"]
    sink.update(output_policy="legacy_explicit", audio_output="chosen/legacy.wav")
    config = compile_graph_spec(graph, project_root=root).config
    assert config.output_dir == (root / "workflow-output").resolve()
    assert config.eval.audio_output == (root / "chosen" / "legacy.wav").resolve()
    validate_config_output_scope(config, root, allow_external=False)
    sink["audio_output"] = str(tmp_path / "external.wav")
    config = compile_graph_spec(graph, project_root=root).config
    with pytest.raises(ValueError, match=r"eval\.audio_output"):
        validate_config_output_scope(config, root, allow_external=False)
    validate_config_output_scope(config, root, allow_external=True)


def test_run_graph_download_only_serves_the_indexed_project_snapshot(studio) -> None:
    root, client, manager = studio
    snapshot = root / "output" / "graph-configs" / "workflow" / "saved.graph.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text('{"name":"Saved"}', encoding="utf-8")
    manager.get_run.return_value = {"graph_path": str(snapshot)}
    response = client.get("/api/runs/example/graph")
    assert response.status_code == 200
    assert response.json() == {"name": "Saved"}
    assert "attachment" in response.headers["content-disposition"]
    manager.get_run.assert_called_once_with("example")

    outside = root.parent / "outside.graph.json"
    outside.write_text("{}", encoding="utf-8")
    manager.get_run.return_value = {"graph_path": str(outside)}
    assert client.get("/api/runs/example/graph").status_code == 404


def test_graph_api_exposes_warnings_after_run_relative_scope_validation(studio) -> None:
    root, client, manager = studio
    graph = _inference_graph(root)
    _node(graph, "inference")["params"]["audio_output"] = "inference"
    request = {"graph": graph, "sink_node_id": "inference", "workflow_id": "saved-experiment-2"}
    response = client.post("/api/graphs/compile", json=request)
    assert response.status_code == 200, response.text
    wire = response.json()
    assert wire["config"]["eval"]["output_policy"] == "run_relative"
    assert wire["config"]["eval"]["audio_output"] == "inference"
    assert wire["config"]["eval"]["lyrics"] == "retained lyrics"
    assert "diagnostics" not in wire["config"]
    warning = next(item for item in wire["diagnostics"] if item["field"] == "lyrics")
    assert warning["code"] == "prompt_field_unsupported"
    assert warning["status"] == "unsupported"
    assert warning["node_id"] == "generation-prompt"
    assert warning["config_path"] == "eval.lyrics"
    launched = client.post("/api/graphs/launch", json=request)
    assert launched.status_code == 200, launched.text
    assert launched.json()["run_id"] == "scope-123"
    assert launched.json()["diagnostics"] == wire["diagnostics"]
    manager.start_run.assert_called_once()
    assert manager.start_run.call_args.kwargs["sink_node_id"] == "inference"
    assert manager.start_run.call_args.kwargs["workflow_id"] == "saved-experiment-2"


@pytest.mark.parametrize("endpoint", ["/api/graphs/compile", "/api/graphs/launch"])
def test_graph_api_identifies_missing_required_input(studio, endpoint: str) -> None:
    root, client, manager = studio
    graph = _inference_graph(root)
    graph["edges"] = [edge for edge in graph["edges"]
                      if (edge["target"], edge["target_port"]) != ("inference", "model")]
    response = client.post(endpoint, json={"graph": graph, "sink_node_id": "inference"})
    assert response.status_code == 400
    issue = response.json()
    assert (issue["code"], issue["node_id"], issue["port_key"], issue["sink_node_id"]) == (
        "graph_input_required", "inference", "model", "inference",
    )
    manager.start_run.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/api/graphs/compile", "/api/graphs/launch"])
def test_graph_api_rejects_external_target_before_start(studio, endpoint: str) -> None:
    root, client, manager = studio
    graph = _inference_graph(root, output_root=root.parent / "external")
    response = client.post(endpoint, json={"graph": graph, "sink_node_id": "inference"})
    assert response.status_code == 400
    assert "project root" in _error_body(response)["message"]
    manager.start_run.assert_not_called()


@pytest.mark.parametrize("bad", ["../escape.wav", "C:/escape.wav"])
def test_graph_api_rejects_invalid_relative_destinations(studio, bad: str) -> None:
    root, client, manager = studio
    graph = _inference_graph(root)
    _node(graph, "inference")["params"]["audio_output"] = bad
    for endpoint in ("/api/graphs/compile", "/api/graphs/launch"):
        response = client.post(endpoint, json={"graph": graph, "sink_node_id": "inference"})
        assert response.status_code == 400
        assert "run-relative" in _error_body(response)["message"]
    manager.start_run.assert_not_called()


def test_graph_api_rejects_audio_symlink_escape_within_project(studio) -> None:
    root, client, manager = studio
    graph = _inference_graph(root)
    samples = root / "workflow-output" / "samples"
    samples.mkdir(parents=True)
    outside_samples = root / "elsewhere"
    outside_samples.mkdir()
    _link(samples / "inference", outside_samples)
    for endpoint in ("/api/graphs/compile", "/api/graphs/launch"):
        response = client.post(endpoint, json={"graph": graph, "sink_node_id": "inference"})
        assert response.status_code == 400
        error = _error_body(response)
        assert "eval.audio_output" in error["message"]
        assert "sample_subdir" in error["message"]
    manager.start_run.assert_not_called()


def test_graph_launch_still_reports_manager_failure(studio) -> None:
    root, client, manager = studio
    manager.start_run.side_effect = RuntimeError("simulated manager failure")
    graph = _inference_graph(root)
    response = client.post("/api/graphs/launch", json={"graph": graph, "sink_node_id": "inference"})
    assert response.status_code == 400
    assert _error_body(response)["message"] == "simulated manager failure"
    manager.start_run.assert_called_once()


def test_mulacover_template_keeps_sink_destination_and_conditioning(tmp_path: Path) -> None:
    graph = _inference_graph(tmp_path, "mulacover")
    sink = _node(graph, "inference")["params"]
    source = _node(graph, "source")["params"]
    prompt = _node(graph, "prompt")["params"]
    sampler = _node(graph, "sampling")["params"]
    assert sampler["output_audio"] == ""
    assert source["symbolic_save_dir"] == ""
    sink["audio_output"] = "covers/final.wav"
    sampler["seed"] = 73
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.backend == "mulacover"
    assert config.output_dir == (tmp_path / "workflow-output").resolve()
    assert config.eval.output_policy == "run_relative"
    assert config.eval.audio_output == Path("covers/final.wav")
    assert config.eval.adapter_path == (tmp_path / "adapter").resolve()
    assert config.eval.seed == config.mulacover.seed == 73
    assert config.mulacover.output_audio is None
    assert config.mulacover.symbolic_save_dir is None
    assert config.mulacover.conditioning_mode == source["conditioning_mode"]
    assert config.mulacover.lyrics == prompt["lyrics"]
    assert config.mulacover.tags == prompt["tags"]
    assert str(config.mulacover.melody_midi) == str(Path(source["melody_midi"]).resolve())
    assert str(config.mulacover.chord_midi) == str(Path(source["chord_midi"]).resolve())
    validate_config_output_scope(config, tmp_path, allow_external=False)


@pytest.mark.parametrize("override", [False, True])
def test_mulacover_legacy_backend_destination_is_preserved(tmp_path: Path, override: bool) -> None:
    graph = _inference_graph(tmp_path, "mulacover")
    _node(graph, "inference")["params"].update(
        output_policy="legacy_explicit", audio_output="sink-choice.wav",
    )
    sampler = _node(graph, "sampling")["params"]
    if override:
        sampler["output_audio"] = str(tmp_path / "chosen" / "legacy.wav")
    expected = (
        tmp_path / "chosen" / "legacy.wav"
        if override else tmp_path / "workflow-output" / "mulacover.wav"
    ).resolve()
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.eval.output_policy == "legacy_explicit"
    assert config.eval.audio_output == expected
    assert config.mulacover.output_audio == expected
    validate_config_output_scope(config, tmp_path, allow_external=False)


@pytest.mark.parametrize(
    ("node_id", "field"), [("sampling", "output_audio"), ("source", "symbolic_save_dir")],
)
def test_mulacover_explicit_backend_destinations_still_require_legacy_policy(
    tmp_path: Path, node_id: str, field: str,
) -> None:
    graph = _inference_graph(tmp_path, "mulacover")
    _node(graph, node_id)["params"][field] = str(tmp_path / "explicit")
    with pytest.raises(ConfigError, match=rf"mulacover\.{field}.*legacy_explicit"):
        compile_graph_spec(graph, project_root=tmp_path)


@pytest.mark.parametrize("bad", ["../escape.wav", "C:/escape.wav"])
def test_mulacover_invalid_sink_request_is_not_hidden_by_extension(tmp_path: Path, bad: str) -> None:
    graph = _inference_graph(tmp_path, "mulacover")
    _node(graph, "inference")["params"]["audio_output"] = bad
    with pytest.raises(ConfigError, match="run-relative"):
        compile_graph_spec(graph, project_root=tmp_path)


def test_mulacover_compile_endpoint_keeps_relative_sink(studio) -> None:
    root, client, manager = studio
    graph = _inference_graph(root, "mulacover")
    _node(graph, "inference")["params"]["audio_output"] = "cover.wav"
    response = client.post("/api/graphs/compile", json={"graph": graph, "sink_node_id": "inference"})
    assert response.status_code == 200, response.text
    wire = response.json()
    assert wire["config"]["eval"]["output_policy"] == "run_relative"
    assert wire["config"]["eval"]["audio_output"] == "cover.wav"
    assert wire["config"]["mulacover"].get("output_audio") is None
    manager.start_run.assert_not_called()


def test_acestep_launch_validates_manifest_before_preparing_backend(studio, monkeypatch) -> None:
    root, client, manager = studio
    repository = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    definitions = _node_type_map(repository)
    graph = next(template["graph"] for template in _graph_templates(repository, definitions)
                 if template["name"] == "ACE-Step Training")
    dataset = root / "training.csv"
    dataset.write_text("id,audio_path,caption\ntrack,missing.wav,Example\n", encoding="utf-8")
    _node(graph, "dataset-source")["params"]["manifest_csv"] = str(dataset)
    _node(graph, "artifact-output")["params"].update(
        output_dir=str(root / "output" / "training"), tensor_dir=str(root / "output" / "tensors"),
    )
    _node(graph, "model")["params"].update(
        checkpoints_dir=str(root / "checkpoints"), vendor_repo=str(root / "vendor" / "ACE-Step-1.5"),
    )
    payload = {"graph": graph, "sink_node_id": "trainer"}
    assert client.post("/api/graphs/compile", json=payload).status_code == 200
    preflight = {**payload, "check_training_inputs": True}
    checked = client.post("/api/graphs/compile", json=preflight)
    assert checked.status_code == 400
    issue = checked.json()
    assert "missing.wav" in issue["message"]
    assert issue["code"] == "dataset_manifest_invalid"
    assert issue["node_id"] == "dataset-source"
    assert issue["field_key"] == "manifest_csv"
    response = client.post("/api/graphs/launch", json=payload)
    assert response.status_code == 400
    assert response.json() == issue
    manager.start_run.assert_not_called()
    assert not (root / "output" / "graph-configs").exists()
    (root / "missing.wav").touch()
    assert client.post("/api/graphs/compile", json=preflight).status_code == 200
    manager.start_run.assert_not_called()
    assert not (root / "output" / "graph-configs").exists()
    assert client.post("/api/graphs/launch", json=payload).status_code == 200
    manager.start_run.assert_called_once()
