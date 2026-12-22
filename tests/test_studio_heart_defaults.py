from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest


def _heart_model(project_root: Path) -> dict[str, object]:
    return {
        "id": "model",
        "type": "model_heartlib",
        "params": {
            "model_variant": "heartmula_3b",
            "checkpoints_dir": str(project_root / "checkpoints" / "heartlib"),
            "vendor_repo": str(project_root / "vendor" / "heartlib"),
            "bridge_path": str(project_root / "bridges" / "heartcodec.pt"),
        },
    }


def _extend(optional_inputs: dict[str, dict[str, object] | None], project_root: Path) -> dict[str, object]:
    from arrietty.model_backends import heartlib

    payload: dict[str, object] = {"trainer": {}}
    heartlib.extend_compile_payload(
        payload,
        model_node=_heart_model(project_root),
        optional_inputs=optional_inputs,
        output_dir=project_root / "output" / "heartlib-run",
    )
    return payload


def test_heartlib_compile_defaults_to_official_encoder_when_token_source_absent(project_root: Path) -> None:
    payload = _extend({}, project_root)

    assert payload["heartlib"]["token_source"] == "official_encoder"


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, "official_encoder"),
        ({"token_source": ""}, "official_encoder"),
        ({"token_source": "exact"}, "exact"),
        ({"token_source": "bridge_experimental"}, "bridge_experimental"),
    ],
)
def test_heartlib_compile_uses_connected_token_source_params(
    project_root: Path, params: dict[str, object], expected: str,
) -> None:
    payload = _extend({"token_source": {"params": params}}, project_root)

    assert payload["heartlib"]["token_source"] == expected


def test_heartlib_compile_rejects_invalid_connected_token_source(project_root: Path) -> None:
    from arrietty.model_backends import heartlib

    with pytest.raises(ValueError, match="Unsupported HeartMuLa token_source: nope"):
        heartlib.extend_compile_payload(
            {"trainer": {}},
            model_node=_heart_model(project_root),
            optional_inputs={"token_source": {"params": {"token_source": "nope"}}},
            output_dir=project_root / "output" / "heartlib-run",
        )


def _current_heart_inference_graph(
    project_root: Path,
    *,
    extra_nodes: list[dict[str, object]] | None = None,
    extra_edges: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    from arrietty.graph_shared import GRAPH_VERSION

    return {
        "version": GRAPH_VERSION,
        "name": "HeartMuLa Inference",
        "nodes": [
            _heart_model(project_root),
            {"id": "runtime", "type": "runtime_heartlib", "params": {}},
            {"id": "inference", "type": "inference_heartlib", "params": {}},
            {"id": "tags", "type": "heartlib_tags", "params": {}},
            {"id": "sampler", "type": "heartlib_sampling", "params": {}},
            *(extra_nodes or []),
        ],
        "edges": [
            {"source": "model", "source_port": "model", "target": "inference", "target_port": "model"},
            {"source": "runtime", "source_port": "runtime", "target": "inference", "target_port": "runtime"},
            {"source": "tags", "source_port": "tags", "target": "inference", "target_port": "tags"},
            {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
            *(extra_edges or []),
        ],
    }


def test_heartlib_normalize_does_not_inject_missing_token_source(project_root: Path) -> None:
    from arrietty.graph_normalize import normalize_graph_spec

    graph = _current_heart_inference_graph(project_root)
    original = deepcopy(graph)

    normalized = normalize_graph_spec(graph, project_root)

    assert normalized["version"] == graph["version"]
    assert normalized["name"] == graph["name"]
    assert [
        (node["id"], node["type"], node["params"])
        for node in normalized["nodes"]
    ] == [
        (node["id"], node["type"], node["params"])
        for node in graph["nodes"]
    ]
    node_types = {node["id"]: node["type"] for node in normalized["nodes"]}
    assert node_types["runtime"] == "runtime_heartlib"
    assert node_types["inference"] == "inference_heartlib"
    native_edges = {
        (edge["source"], edge["source_port"], edge["target"], edge["target_port"])
        for edge in normalized["edges"]
    }
    assert {
        ("model", "model", "inference", "model"),
        ("runtime", "runtime", "inference", "runtime"),
        ("tags", "tags", "inference", "tags"),
        ("sampler", "sampler", "inference", "sampler"),
    } <= native_edges
    assert normalized["edges"] == graph["edges"]
    assert all(node["type"] != "heartlib_token_source" for node in normalized["nodes"])
    assert graph == original


def test_heartlib_normalize_does_not_connect_disconnected_token_source_node(project_root: Path) -> None:
    from arrietty.graph_normalize import normalize_graph_spec

    token_node = {
        "id": "custom-token",
        "type": "heartlib_token_source",
        "params": {"token_source": "bridge_experimental"},
    }
    graph = _current_heart_inference_graph(project_root, extra_nodes=[token_node])
    original = deepcopy(graph)

    normalized = normalize_graph_spec(graph, project_root)

    token_nodes = [node for node in normalized["nodes"] if node["type"] == "heartlib_token_source"]
    assert [(node["id"], node["params"]) for node in token_nodes] == [
        ("custom-token", {"token_source": "bridge_experimental"})
    ]
    assert normalized["edges"] == graph["edges"]
    assert not any(
        edge["source"] == "custom-token"
        and edge["target"] == "inference"
        and edge["target_port"] == "token_source"
        for edge in normalized["edges"]
    )
    assert graph == original


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"token_source": ""},
        {"token_source": "official_encoder"},
        {"token_source": "exact"},
        {"token_source": "bridge_experimental"},
    ],
)
def test_heartlib_normalize_preserves_connected_token_source_node_and_edge(
    project_root: Path, params: dict[str, object],
) -> None:
    from arrietty.graph_normalize import normalize_graph_spec

    token_node = {
        "id": "token-source",
        "type": "heartlib_token_source",
        "params": params,
        "position": {"x": 1180.0, "y": 260.0},
    }
    token_edge = {
        "source": "token-source",
        "source_port": "token_source",
        "target": "inference",
        "target_port": "token_source",
    }
    graph = _current_heart_inference_graph(project_root, extra_nodes=[token_node], extra_edges=[token_edge])
    original = deepcopy(graph)

    normalized = normalize_graph_spec(graph, project_root)

    token_nodes = [node for node in normalized["nodes"] if node["type"] == "heartlib_token_source"]
    assert token_nodes == [token_node]
    assert token_edge in normalized["edges"]
    assert normalized["edges"] == graph["edges"]
    assert graph == original


@pytest.mark.parametrize("version_state", ["absent", "old"])
def test_heartlib_normalize_rejects_absent_or_old_version_without_mutating_input(
    project_root: Path, version_state: str,
) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_normalize import normalize_graph_spec
    from arrietty.graph_shared import GRAPH_VERSION

    graph = _current_heart_inference_graph(project_root)
    if version_state == "absent":
        graph.pop("version")
        expected_error = "Graph version is required"
    else:
        graph["version"] = GRAPH_VERSION - 1
        expected_error = "Unsupported graph version"
    original = deepcopy(graph)

    with pytest.raises(ConfigError, match=expected_error):
        normalize_graph_spec(graph, project_root)

    assert graph == original
