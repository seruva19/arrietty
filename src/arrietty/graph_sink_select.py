from __future__ import annotations

from copy import deepcopy
from typing import Any

from arrietty.config import ConfigError
from arrietty.graph_control_flow import conditional_branch_endpoints
from arrietty.graph_execution import is_audio_flow_target_port
from arrietty.graph_shared import SINK_NODE_TYPES, TRAINER_NODE_TYPES
from arrietty.workspace_controls import WORKSPACE_NODE_TYPES


def audio_edges(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [edge for edge in graph.get("edges") or []
            if is_audio_flow_target_port(edge.get("target_port"))]


def select_graph_sink(
    graph: dict[str, Any], sink_node_id: str | None = None, *, include_outputs: bool = False,
) -> dict[str, Any]:
    """Return the connected runnable component for one sink in a multi-action graph."""
    selected = deepcopy(graph)
    nodes = list(selected.get("nodes") or [])
    sinks = [node for node in nodes if node.get("type") in SINK_NODE_TYPES]
    links = audio_edges(selected)
    if sink_node_id:
        target = next((node for node in sinks if node.get("id") == sink_node_id), None)
        if target is None:
            raise ConfigError(f"Runnable node not found: {sink_node_id}")
    elif len(sinks) > 1:
        upstream = {edge["source"] for edge in links}
        terminals = [node for node in sinks if node["id"] not in upstream]
        trainers = [node for node in terminals if node.get("type") in TRAINER_NODE_TYPES]
        choices = trainers or (terminals if links else [])
        if len(choices) != 1:
            branch_endpoints = conditional_branch_endpoints(nodes, links)
            if branch_endpoints and choices and {node["id"] for node in choices} <= branch_endpoints:
                stage_ids = set(branch_endpoints)
                while True:
                    up = {edge["source"] for edge in links if edge["target"] in stage_ids}
                    if up <= stage_ids:
                        break
                    stage_ids.update(up)
                without_links = {**selected, "edges": [edge for edge in selected["edges"] if edge not in links]}
                keep = {
                    node["id"] for stage_id in stage_ids
                    for node in select_graph_sink(without_links, stage_id, include_outputs=True)["nodes"]
                }
                return {
                    **selected,
                    "nodes": [node for node in nodes if node["id"] in keep],
                    "edges": [edge for edge in selected["edges"] if edge["source"] in keep and edge["target"] in keep],
                }
            raise ConfigError("Choose which trainer or inference node to run.")
        target = choices[0]
    if len(sinks) <= 1:
        return selected
    workspace_control_ids = {
        str(node.get("id")) for node in nodes if str(node.get("type", "")) in WORKSPACE_NODE_TYPES
    }

    target_id = str(target["id"])
    if links:
        include_outputs |= any(edge["source"] == target_id for edge in links)
        stage_ids = {target_id}
        while True:
            upstream = {edge["source"] for edge in links if edge["target"] in stage_ids}
            if upstream <= stage_ids:
                break
            stage_ids.update(upstream)
        if len(stage_ids) > 1 or any(edge["target"] in stage_ids for edge in links):
            without_links = {**selected, "edges": [edge for edge in selected["edges"] if edge not in links]}
            keep = {
                node["id"] for stage_id in stage_ids
                for node in select_graph_sink(without_links, stage_id, include_outputs=True)["nodes"]
            }
            return {**selected, "nodes": [node for node in nodes if node["id"] in keep], "edges": [
                edge for edge in selected["edges"] if edge["source"] in keep and edge["target"] in keep
            ]}
    removed_sinks = {str(node["id"]) for node in sinks if node is not target}
    remaining_nodes = [node for node in nodes if str(node.get("id")) not in removed_sinks]
    remaining_ids = {str(node["id"]) for node in remaining_nodes}
    checkpoint_ids = {
        str(node["id"]) for node in remaining_nodes if node.get("type") == "checkpoint_index"
    }
    edges = [
        edge for edge in selected.get("edges") or []
        if str(edge.get("source")) in remaining_ids and str(edge.get("target")) in remaining_ids
    ]

    if target.get("type") not in TRAINER_NODE_TYPES:
        edges = [edge for edge in edges if str(edge.get("target")) not in checkpoint_ids]
        reverse: dict[str, set[str]] = {node_id: set() for node_id in remaining_ids}
        for edge in edges:
            reverse[str(edge["target"])].add(str(edge["source"]))
        connected = {target_id} | workspace_control_ids
        pending = [target_id]
        while pending:
            current = pending.pop()
            for source in reverse[current] - connected:
                connected.add(source)
                pending.append(source)
        if include_outputs:
            pending = [target_id]
            downstream = {target_id}
            while pending:
                current = pending.pop()
                for edge in edges:
                    observer = edge["target"]
                    if edge["source"] == current and observer not in downstream and reverse[observer] <= connected:
                        connected.add(observer)
                        downstream.add(observer)
                        pending.append(observer)
        selected["nodes"] = [node for node in remaining_nodes if str(node["id"]) in connected]
        selected["edges"] = [
            edge for edge in edges
            if str(edge["source"]) in connected and str(edge["target"]) in connected
        ]
        return selected

    adjacency: dict[str, set[str]] = {node_id: set() for node_id in remaining_ids}
    for edge in edges:
        source, destination = str(edge["source"]), str(edge["target"])
        adjacency[source].add(destination)
        adjacency[destination].add(source)
    connected = {target_id} | workspace_control_ids
    pending = [target_id]
    while pending:
        current = pending.pop()
        for neighbor in adjacency[current] - connected:
            connected.add(neighbor)
            pending.append(neighbor)

    selected["nodes"] = [node for node in remaining_nodes if str(node["id"]) in connected]
    selected["edges"] = [
        edge for edge in edges
        if str(edge["source"]) in connected and str(edge["target"]) in connected
    ]
    return selected
