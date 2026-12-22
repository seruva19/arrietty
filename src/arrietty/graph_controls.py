from __future__ import annotations

from copy import deepcopy
from typing import Any

from arrietty.config import ConfigError
from arrietty.graph_shared import (
    ROLE_ADAPTER_PACKAGE,
    ROLE_ADAPTER_QUALITY_POLICY,
    ROLE_ADAPTER_TARGETING,
    ROLE_AUDIO_QUALITY_POLICY,
    ROLE_CROSS_RUN_OBSERVER,
    ROLE_DATASET_RECIPE_TRANSFORM,
    ROLE_DATASET_SOURCE_TRANSFORM,
    ROLE_EVALUATION_COVERAGE,
    ROLE_LOGGING_POLICY,
    ROLE_METRICS_VIEW,
    ROLE_SAMPLE_COLLECTION,
)

CONTROL_ACTIVE = "active"
CONTROL_BYPASSED = "bypassed"
CONTROL_MUTED = "muted"
CONTROL_STATES = frozenset({CONTROL_ACTIVE, CONTROL_BYPASSED, CONTROL_MUTED})

BYPASS_ROLES = frozenset({
    ROLE_DATASET_SOURCE_TRANSFORM,
    ROLE_DATASET_RECIPE_TRANSFORM,
    ROLE_ADAPTER_TARGETING,
    ROLE_LOGGING_POLICY,
    ROLE_ADAPTER_QUALITY_POLICY,
    ROLE_AUDIO_QUALITY_POLICY,
})
MUTE_ROLES = frozenset({
    ROLE_SAMPLE_COLLECTION,
    ROLE_METRICS_VIEW,
    ROLE_CROSS_RUN_OBSERVER,
    ROLE_EVALUATION_COVERAGE,
    ROLE_ADAPTER_PACKAGE,
})

BYPASS_SUPPORT_HINT = "Bypass is available only on pass-through processing and gate nodes."
MUTE_SUPPORT_HINT = "Mute is available only on review and observer nodes."


def control_state(node: dict[str, Any]) -> str:
    value = node.get("control_state", CONTROL_ACTIVE)
    return str(value) if isinstance(value, str) else ""


def validate_control_state_value(value: Any, node_id: str) -> None:
    if not isinstance(value, str) or value not in CONTROL_STATES:
        raise ConfigError(
            f"Node control_state must be one of active, bypassed, muted: {node_id}"
        )


def control_support(definition: dict[str, Any]) -> dict[str, bool]:
    role = definition.get("role")
    return {
        "bypass": role in BYPASS_ROLES,
        "mute": role in MUTE_ROLES,
    }


def validate_graph_control_states(
    nodes: list[dict[str, Any]],
    definitions: dict[str, dict[str, Any]],
) -> None:
    for node in nodes:
        node_id = str(node.get("id", ""))
        raw_state = node.get("control_state", CONTROL_ACTIVE)
        validate_control_state_value(raw_state, node_id)
        state = str(raw_state)
        if state == CONTROL_ACTIVE:
            continue
        definition = definitions.get(str(node.get("type", "")), {})
        support = control_support(definition)
        title = str(definition.get("title") or node.get("type") or "Node")
        if state == CONTROL_BYPASSED and not support["bypass"]:
            raise ConfigError(f"{title} ({node_id}) does not support bypass. {BYPASS_SUPPORT_HINT}")
        if state == CONTROL_MUTED and not support["mute"]:
            raise ConfigError(f"{title} ({node_id}) does not support mute. {MUTE_SUPPORT_HINT}")


def _port(ports: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    return next((port for port in ports if str(port.get("key")) == key), None)


def _pairable_bypass_ports(
    definition: dict[str, Any],
    input_key: str,
    output_key: str,
) -> bool:
    if input_key == output_key:
        return True
    input_port = _port(definition.get("inputs", []), input_key)
    output_port = _port(definition.get("outputs", []), output_key)
    return bool(
        input_port and output_port
        and str(input_port.get("kind", "")) == str(output_port.get("kind", ""))
    )


def _rewire_bypassed_node(
    graph: dict[str, Any],
    node_id: str,
    definitions: dict[str, dict[str, Any]],
) -> None:
    nodes = [node for node in graph.get("nodes", []) if str(node.get("id")) != node_id]
    node = next((node for node in graph.get("nodes", []) if str(node.get("id")) == node_id), None)
    if node is None:
        return
    definition = definitions.get(str(node.get("type", "")), {})
    incoming = [edge for edge in graph.get("edges", []) if str(edge.get("target")) == node_id]
    outgoing = [edge for edge in graph.get("edges", []) if str(edge.get("source")) == node_id]
    edges = [
        edge for edge in graph.get("edges", [])
        if str(edge.get("source")) != node_id and str(edge.get("target")) != node_id
    ]
    seen = {
        (
            str(edge.get("source")), str(edge.get("source_port")),
            str(edge.get("target")), str(edge.get("target_port")),
        )
        for edge in edges
    }
    for source_edge in incoming:
        for target_edge in outgoing:
            input_key = str(source_edge.get("target_port", ""))
            output_key = str(target_edge.get("source_port", ""))
            if not _pairable_bypass_ports(definition, input_key, output_key):
                continue
            replacement = {
                "source": source_edge["source"],
                "source_port": source_edge["source_port"],
                "target": target_edge["target"],
                "target_port": target_edge["target_port"],
            }
            key = (
                str(replacement["source"]), str(replacement["source_port"]),
                str(replacement["target"]), str(replacement["target_port"]),
            )
            if key not in seen:
                seen.add(key)
                edges.append(replacement)
    graph["nodes"] = nodes
    graph["edges"] = edges


def project_graph_control_states(
    graph: dict[str, Any],
    definitions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return the executable graph view without changing the canonical editor graph."""
    validate_graph_control_states(list(graph.get("nodes") or []), definitions)
    projected = deepcopy(graph)
    nodes = list(projected.get("nodes") or [])
    muted = {
        str(node.get("id"))
        for node in nodes
        if control_state(node) == CONTROL_MUTED
    }
    bypassed = [
        str(node.get("id"))
        for node in nodes
        if control_state(node) == CONTROL_BYPASSED
    ]
    if muted:
        projected["nodes"] = [
            node for node in nodes
            if str(node.get("id")) not in muted
        ]
        projected["edges"] = [
            edge for edge in projected.get("edges", [])
            if str(edge.get("source")) not in muted and str(edge.get("target")) not in muted
        ]
    for node_id in bypassed:
        _rewire_bypassed_node(projected, node_id, definitions)
    return projected
