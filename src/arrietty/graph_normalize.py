from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.contracts import discover_project_paths
from arrietty.graph_controls import validate_control_state_value
from arrietty.graph_shared import DEFAULT_NODE_POSITIONS, GRAPH_VERSION, _normalize_position


def normalize_graph_spec(graph: dict[str, Any], project_root: Path | None = None) -> dict[str, Any]:
    if not isinstance(graph, dict):
        raise ConfigError("Graph payload must be a mapping.")
    if "version" not in graph:
        raise ConfigError(f"Graph version is required; expected {GRAPH_VERSION}.")
    version = graph["version"]
    if type(version) is not int or version != GRAPH_VERSION:
        raise ConfigError(f"Unsupported graph version {version!r}; expected {GRAPH_VERSION}.")

    paths = discover_project_paths(project_root)
    candidate = json.loads(json.dumps(graph))
    raw_nodes = candidate.get("nodes")
    if raw_nodes is None:
        raw_nodes = []
    if not isinstance(raw_nodes, list):
        raise ConfigError("Graph nodes must be a list.")
    raw_edges = candidate.get("edges")
    if raw_edges is None:
        raw_edges = []
    if not isinstance(raw_edges, list):
        raise ConfigError("Graph edges must be a list.")

    normalized_nodes: list[dict[str, Any]] = []
    for raw_node in raw_nodes:
        if not isinstance(raw_node, dict):
            raise ConfigError("Graph nodes must be objects.")
        node_id = str(raw_node.get("id", "")).strip()
        node_type = str(raw_node.get("type", "")).strip()
        if not node_id:
            raise ConfigError("Every node must have an id.")
        if not node_type:
            raise ConfigError(f"Node {node_id} is missing a type.")
        params = raw_node.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ConfigError(f"Node params must be a mapping: {node_id}")
        node = {
            "id": node_id,
            "type": node_type,
            "params": params,
            "position": _normalize_position(raw_node.get("position"), node_type),
        }
        if "hidden_fields" in raw_node:
            hidden = raw_node["hidden_fields"]
            if not isinstance(hidden, list) or not all(isinstance(item, str) for item in hidden):
                raise ConfigError(f"Node hidden_fields must be a list of strings: {node_id}")
            node["hidden_fields"] = hidden
        if "control_state" in raw_node:
            validate_control_state_value(raw_node["control_state"], node_id)
            node["control_state"] = raw_node["control_state"]
        if "hide_unused_optional_ports" in raw_node:
            hidden_ports = raw_node["hide_unused_optional_ports"]
            if type(hidden_ports) is not bool:
                raise ConfigError(f"Node hide_unused_optional_ports must be a boolean: {node_id}")
            node["hide_unused_optional_ports"] = hidden_ports
        normalized_nodes.append(node)

    normalized_edges: list[dict[str, Any]] = []
    for edge in raw_edges:
        if not isinstance(edge, dict):
            raise ConfigError("Graph edges must be objects.")
        normalized_edges.append(dict(edge))
    normalized = {
        "version": candidate["version"],
        "name": str(candidate.get("name", "Untitled Graph")).strip() or "Untitled Graph",
        "nodes": normalized_nodes,
        "edges": normalized_edges,
    }
    _apply_default_layout(normalized, preserve_existing=True)
    _normalize_song_regions(normalized, paths.root)
    return normalized


def _normalize_song_regions(graph: dict[str, Any], project_root: Path) -> None:
    # Workflow save, load and listing already pass through this normalizer.
    # A new empty node is a draft; an existing value must be valid and is
    # canonicalized without creating new identities during save or reopen.
    for node in graph.get("nodes", []):
        if node.get("type") != "song_regions_editor":
            continue
        params = node.get("params")
        if not isinstance(params, dict):
            raise ConfigError(f"Node params must be a mapping: {node.get('id')}")
        unknown = sorted(set(params) - {"song_regions"})
        if unknown:
            raise ConfigError(f"Song Regions Editor has unsupported parameters: {unknown}.")
        value = params.get("song_regions")
        if value is None:
            continue
        from arrietty.data.song_regions import RegionManifest, SongRegionsError

        try:
            params["song_regions"] = RegionManifest.from_dict(value, project_root).to_dict()
        except SongRegionsError as exc:
            raise ConfigError(f"Song Regions Editor ({node.get('id')}): {exc}") from exc


def _apply_default_layout(
    graph: dict[str, Any], *, preserve_existing: bool = False, avoid_collisions: bool = False,
) -> None:
    seen: dict[str, int] = {}
    occupied: set[tuple[float, float]] = set()
    for node in graph.get("nodes", []):
        node_type = str(node.get("type", ""))
        count = seen.get(node_type, 0)
        seen[node_type] = count + 1
        default = DEFAULT_NODE_POSITIONS.get(node_type, {"x": 120, "y": 120})
        offset = 34 * count
        position = node.get("position")
        if preserve_existing and isinstance(position, dict):
            x = position.get("x")
            y = position.get("y")
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                resolved_x = float(x)
                resolved_y = float(y)
                if avoid_collisions:
                    while (resolved_x, resolved_y) in occupied:
                        resolved_y += 180.0
                node["position"] = {"x": resolved_x, "y": resolved_y}
                occupied.add((resolved_x, resolved_y))
                continue
        resolved_x = float(default["x"])
        resolved_y = float(default["y"] + offset)
        if avoid_collisions:
            while (resolved_x, resolved_y) in occupied:
                resolved_y += 180.0
        node["position"] = {"x": resolved_x, "y": resolved_y}
        occupied.add((resolved_x, resolved_y))
