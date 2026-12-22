"""CPU-only coverage of graph diagnostics over the studio API."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

import arrietty.api as api
import arrietty.backend_capabilities as backend_capabilities
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile_inputs import resolve_optional_sink_inputs
from arrietty.graph_templates import _inference_template_graph


def _error_body(response):
    body = response.json()
    assert set(body) == {"code", "message", "hint"}
    assert body["code"] == "invalid_request" and body["hint"] is None
    assert isinstance(body["message"], str) and body["message"]
    return body


@pytest.fixture
def studio_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    manager = Mock()
    manager.list_runs.return_value = []
    manager.start_run.return_value.to_dict.return_value = {
        "run_id": "run-api-123",
        "project_name": "Recorded project",
        "status": "queued",
    }
    monkeypatch.setattr(api, "get_trainer_manager", lambda _root: manager)
    with TestClient(api.create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        yield client, manager


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def _inference_graph(root: Path, backend: str) -> dict:
    definitions = _node_type_map(root)
    graph = _inference_template_graph(root, backend, definitions)
    graph["name"] = "Diagnostic workflow"
    _node(graph, "checkpoint-stack")["params"].update(
        selected_checkpoint_path=str(root / "output" / "checkpoint"),
        selected_checkpoint_step=10,
    )
    prompt = _node(graph, "generation-prompt")
    prompt["params"].update({
        field["key"]: field["default"]
        for field in definitions["generation_prompt"]["fields"]
        if "default" in field
    })
    prompt["params"].update(
        lyrics="",
        style_prompt="",
        reference_audio=None,
        duration_seconds=30.0,
        seed=0,
        steps=16,
        cfg_strength=2.0,
        candidate_count=1,
    )
    if backend == "yue2":
        sink = _node(graph, "inference")
        optional = resolve_optional_sink_inputs(
            sink_node=sink,
            definitions=definitions,
            node_index={node["id"]: node for node in graph["nodes"]},
            normalized_edges=graph["edges"],
        )
        pair = optional.get("adapter_pair")
        if pair is not None:
            pair["params"].update(generation_mode="base", bundle_path="", ar_adapter_path="", nar_adapter_path="")
            _node(graph, "checkpoint-stack")["params"].update(
                selected_checkpoint_path="", selected_checkpoint_step=None,
            )
            sink["params"]["compare_base"] = False
    return graph


@pytest.mark.parametrize(
    ("backend", "field", "value", "code", "status"),
    [
        ("musicgen", "lyrics", "retained lyrics", "prompt_field_unsupported", "unsupported"),
    ],
)
def test_compile_endpoint_exposes_real_warnings(
    studio_api, tmp_path: Path, backend: str, field: str, value: str, code: str, status: str,
) -> None:
    client, manager = studio_api
    graph = _inference_graph(tmp_path, backend)
    _node(graph, "generation-prompt")["params"][field] = value

    response = client.post("/api/graphs/compile", json={"graph": graph, "sink_node_id": "inference"})

    assert response.status_code == 200, response.text
    wire = response.json()
    assert wire["config"]["eval"][field] == value
    assert "diagnostics" not in wire["config"]
    assert isinstance(wire["yaml"], str)
    matches = [item for item in wire["diagnostics"] if item["field"] == field]
    assert len(matches) == 1
    diagnostic = matches[0]
    assert diagnostic["code"] == code
    assert diagnostic["severity"] == "warning"
    assert diagnostic["status"] == status
    assert diagnostic["backend"] == backend
    assert diagnostic["operation"] == "generate"
    assert diagnostic["node_id"] == "generation-prompt"
    assert diagnostic["node_type"] == "generation_prompt"
    assert diagnostic["config_path"] == f"eval.{field}"
    assert status in diagnostic["message"].lower()
    assert diagnostic["capability"]["status"] == status
    assert isinstance(diagnostic["capability"]["evidence"], list)
    manager.list_runs.assert_called_once_with()
    manager.start_run.assert_not_called()


def test_compile_endpoint_exposes_simulated_unknown_warning_contract_for_yue2_style_prompt(
    studio_api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, manager = studio_api
    backend = "yue2"
    field = "style_prompt"
    value = "warm strings"
    code = "prompt_field_unknown"
    status = backend_capabilities.UNKNOWN
    declared_capability = backend_capabilities.prompt_field_capability(backend, field)
    assert declared_capability["status"] == backend_capabilities.SUPPORTED
    real_capability_record = backend_capabilities.capability_record

    # This simulates unknown metadata only; YuE2's real declaration is supported.
    def capability_record_with_unknown_yue2_style_prompt(*args, **kwargs):
        record = real_capability_record(*args, **kwargs)
        request_values = (*args, *kwargs.values())
        if (
            backend in request_values
            and record.get("operation") == declared_capability["operation"]
            and record.get("feature") == declared_capability["feature"]
        ):
            return {**record, "status": backend_capabilities.UNKNOWN}
        return record

    monkeypatch.setattr(
        backend_capabilities,
        "capability_record",
        capability_record_with_unknown_yue2_style_prompt,
    )
    graph = _inference_graph(tmp_path, backend)
    _node(graph, "generation-prompt")["params"][field] = value

    response = client.post("/api/graphs/compile", json={"graph": graph, "sink_node_id": "inference"})

    assert response.status_code == 200, response.text
    wire = response.json()
    assert wire["config"]["eval"][field] == value
    assert "diagnostics" not in wire["config"]
    assert isinstance(wire["yaml"], str)
    matches = [item for item in wire["diagnostics"] if item["field"] == field]
    assert len(matches) == 1
    diagnostic = matches[0]
    assert diagnostic["code"] == code
    assert diagnostic["severity"] == "warning"
    assert diagnostic["status"] == status
    assert diagnostic["backend"] == backend
    assert diagnostic["operation"] == "generate"
    assert diagnostic["node_id"] == "generation-prompt"
    assert diagnostic["node_type"] == "generation_prompt"
    assert diagnostic["config_path"] == f"eval.{field}"
    assert status in diagnostic["message"].lower()
    assert diagnostic["capability"]["status"] == status
    assert isinstance(diagnostic["capability"]["evidence"], list)
    manager.list_runs.assert_called_once_with()
    manager.start_run.assert_not_called()


def test_compile_endpoint_preserves_declared_yue2_style_prompt_without_unknown_warning(
    studio_api, tmp_path: Path,
) -> None:
    client, manager = studio_api
    backend = "yue2"
    field = "style_prompt"
    value = "warm strings"
    declared_capability = backend_capabilities.prompt_field_capability(backend, field)
    assert declared_capability["status"] == backend_capabilities.SUPPORTED
    graph = _inference_graph(tmp_path, backend)
    _node(graph, "generation-prompt")["params"][field] = value

    response = client.post("/api/graphs/compile", json={"graph": graph, "sink_node_id": "inference"})

    assert response.status_code == 200, response.text
    wire = response.json()
    assert wire["config"]["eval"][field] == value
    assert "diagnostics" not in wire["config"]
    assert isinstance(wire["yaml"], str)
    style_prompt_diagnostics = [item for item in wire["diagnostics"] if item["field"] == field]
    assert style_prompt_diagnostics == []
    manager.list_runs.assert_called_once_with()
    manager.start_run.assert_not_called()


@pytest.mark.parametrize("with_warning", [False, True])
def test_launch_adds_diagnostics_from_one_compilation(
    studio_api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_warning: bool,
) -> None:
    client, manager = studio_api
    graph = _inference_graph(tmp_path, "musicgen")
    if with_warning:
        _node(graph, "generation-prompt")["params"]["lyrics"] = "retained lyrics"

    compiled_objects = []
    real_compile = api.compile_graph_spec

    def capture_compile(*args, **kwargs):
        compiled = real_compile(*args, **kwargs)
        compiled_objects.append(compiled)
        return compiled

    monkeypatch.setattr(api, "compile_graph_spec", capture_compile)
    response = client.post("/api/graphs/launch", json={"graph": graph, "sink_node_id": "inference"})

    assert response.status_code == 200, response.text
    wire = response.json()
    assert wire["run_id"] == "run-api-123"
    assert wire["project_name"] == "Recorded project"
    assert wire["status"] == "queued"
    assert len(compiled_objects) == 1
    expected = json.loads(json.dumps(compiled_objects[0].to_dict()["diagnostics"]))
    assert wire["diagnostics"] == expected
    if with_warning:
        diagnostic = next(item for item in wire["diagnostics"] if item["field"] == "lyrics")
        assert diagnostic["code"] == "prompt_field_unsupported"
        assert diagnostic["node_id"] == "generation-prompt"
    else:
        assert wire["diagnostics"] == []

    manager.list_runs.assert_called_once_with()
    manager.start_run.assert_called_once()
    call = manager.start_run.call_args
    assert len(call.args) == 1
    assert str(call.args[0]) == wire["generated_config_path"]
    assert str(call.kwargs["graph_path"]) == wire["graph_path"]
    assert call.kwargs["workflow_name"] == str(
        compiled_objects[0].graph.get("name") or compiled_objects[0].config.project_name
    )
    manager.start_run.return_value.to_dict.assert_called_once_with()


def test_invalid_sink_remains_an_error_without_starting(studio_api, tmp_path: Path) -> None:
    client, manager = studio_api
    graph = _inference_graph(tmp_path, "musicgen")
    graph["nodes"].append({**_node(graph, "inference"), "id": "other-inference"})
    graph["edges"].extend(
        {**edge, "target": "other-inference"}
        for edge in list(graph["edges"]) if edge["target"] == "inference"
    )
    for endpoint in ("/api/graphs/compile", "/api/graphs/launch"):
        response = client.post(endpoint, json={"graph": graph, "sink_node_id": "missing-sink"})
        assert response.status_code == 400, response.text
        assert _error_body(response)["message"]
    manager.start_run.assert_not_called()


def test_selected_output_compiles_and_launches_the_same_saved_graph(studio_api, tmp_path: Path) -> None:
    from arrietty.graph_templates import _template_graph

    client, manager = studio_api
    graph = _template_graph(tmp_path, 'acestep')
    _node(graph, 'checkpoint-stack')['params'].update(
        selected_checkpoint_path=str(tmp_path / 'output' / 'checkpoint'), selected_checkpoint_step=10,
    )
    _node(graph, 'model')['params']['future_unknown_parameter'] = {'keep': [1, 2]}
    saved = client.post('/api/graphs/workflows', json={'name': graph['name'], 'graph': graph})
    assert saved.status_code in (200, 201), saved.text
    loaded_response = client.get(f"/api/graphs/workflows/{saved.json()['slug']}")
    assert loaded_response.status_code == 200, loaded_response.text
    loaded = loaded_response.json()['graph']
    assert loaded['edges'] == graph['edges']
    assert _node(loaded, 'model')['params']['future_unknown_parameter'] == {'keep': [1, 2]}
    assert _node(loaded, 'runtime')['hidden_fields'] == _node(graph, 'runtime')['hidden_fields']
    payload = {'graph': loaded, 'sink_node_id': 'inference'}
    checked = client.post('/api/graphs/compile', json=payload)
    assert checked.status_code == 200, checked.text
    launched = client.post('/api/graphs/launch', json=payload)
    assert launched.status_code == 200, launched.text
    result = launched.json()
    assert Path(result['generated_config_path']).read_text(encoding='utf-8') == checked.json()['yaml']
    snapshot = json.loads(Path(result['graph_path']).read_text(encoding='utf-8'))
    assert snapshot == checked.json()['graph']
    assert {node['id'] for node in snapshot['nodes']} & {'trainer', 'inference'} == {'inference'}
    assert manager.start_run.call_args.kwargs['sink_node_id'] == 'inference'

    single_sink = _inference_graph(tmp_path, 'musicgen')
    for endpoint in ('/api/graphs/compile', '/api/graphs/launch'):
        response = client.post(endpoint, json={'graph': single_sink, 'sink_node_id': 'missing-sink'})
        assert response.status_code == 400, response.text
    assert manager.start_run.call_count == 1


def test_launch_preserves_manager_failure(studio_api, tmp_path: Path) -> None:
    client, manager = studio_api
    manager.start_run.side_effect = RuntimeError("simulated manager failure")
    graph = _inference_graph(tmp_path, "musicgen")
    _node(graph, "generation-prompt")["params"]["lyrics"] = "retained lyrics"

    response = client.post("/api/graphs/launch", json={"graph": graph, "sink_node_id": "inference"})

    assert response.status_code == 400
    assert _error_body(response)["message"] == "simulated manager failure"
    manager.start_run.assert_called_once()
