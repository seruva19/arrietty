from __future__ import annotations

from typing import Any

from arrietty.artifact_contracts import AudioRef, ContractError, VideoRef
from arrietty.config import ConfigError
from arrietty.graph_execution import AudioLink, VideoLink, is_stem_mixer_bus_port
from arrietty.workspace_controls import WORKSPACE_NODE_TYPES
from arrietty.graph_shared import (
    BACKEND_TO_RECIPE_NODE_TYPE as BACKEND_TO_RECIPE_NODE_TYPE,
    ROLE_CUSTOM_NODE,
    ROLE_WORKSPACE_CONTROL,
    _explicit_required_sink_ports,
)
from arrietty.graph_validate_helpers import (
    _describe_contract_values, _matches_contract, _node_backend,
    _node_display_name, _node_role, _only_sink_node,
)

class MissingGraphInput(ConfigError):
    def __init__(self, message: str, node_id: str, port_key: str) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.port_key = port_key


def _build_node_index(
    nodes: list[dict[str, Any]], definitions: dict[str, dict[str, Any]], *, check_singletons: bool = True,
) -> dict[str, dict[str, Any]]:
    node_index: dict[str, dict[str, Any]] = {}
    type_counts: dict[str, int] = {}
    for node in nodes:
        node_id = str(node.get("id", "")).strip()
        node_type = str(node.get("type", "")).strip()
        if node_id in node_index:
            raise ConfigError(f"Duplicate node id: {node_id}")
        if node_type not in definitions:
            raise ConfigError(f"Unsupported node type: {node_type}")
        node_index[node_id] = node
        type_counts[node_type] = type_counts.get(node_type, 0) + 1
    for node_type, count in type_counts.items():
        if check_singletons and definitions[node_type].get("singleton", False) and count > 1:
            raise ConfigError(f"Graph supports only one {node_type} node.")
    return node_index


def _normalize_edges(
    edges: list[dict[str, Any]],
    *,
    node_index: dict[str, dict[str, Any]],
    definitions: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for edge in edges:
        source = str(edge.get("source", "")).strip()
        target = str(edge.get("target", "")).strip()
        if source not in node_index or target not in node_index:
            raise ConfigError(f"Edge references unknown node(s): {source} -> {target}")
        if source == target:
            raise ConfigError(f"Self-referential edge is not allowed: {source}")
        source_def = definitions[node_index[source]["type"]]
        target_def = definitions[node_index[target]["type"]]
        source_port = str(edge.get("source_port", "")).strip() or None
        target_port = str(edge.get("target_port", "")).strip() or None
        source_port = source_port or _infer_port(source_def.get("outputs", []), kind=_kind_for_port(target_def.get("inputs", []), target_port))
        target_port = target_port or _infer_port(target_def.get("inputs", []), kind=_kind_for_port(source_def.get("outputs", []), source_port))
        if source_port is None or target_port is None:
            raise ConfigError(f"Could not infer ports for edge: {source} -> {target}")
        source_meta = _port_meta(source_def.get("outputs", []), source_port)
        target_meta = _port_meta(target_def.get("inputs", []), target_port)
        if target_meta is None and node_index[target]["type"] == "audio_stem_mixer" and is_stem_mixer_bus_port(target_port):
            target_meta = {"key": target_port, "label": target_port, "kind": "audio", "required": False}
        if source_meta is None:
            raise ConfigError(f"Node {source} has no output port '{source_port}'.")
        if target_meta is None:
            raise ConfigError(f"Node {target} has no input port '{target_port}'.")
        if source_meta["kind"] != target_meta["kind"]:
            raise ConfigError(
                f"Port mismatch: {source}:{source_port} ({source_meta['kind']}) -> {target}:{target_port} ({target_meta['kind']})"
            )
        if source_meta["kind"] == "audio":
            audio_link(
                node_index[source],
                node_index[target],
                source_port,
                target_port,
                node_index=node_index,
                edges=edges,
            )
        allowed_source_types = {str(value) for value in target_meta.get("allowed_source_types", [])}
        allowed_source_roles = {str(value) for value in target_meta.get("allowed_source_roles", [])}
        allowed_source_backends = {str(value) for value in target_meta.get("allowed_source_backends", [])}
        source_node = node_index[source]
        source_role = _node_role(source_node, definitions)
        source_backend = _node_backend(source_node, definitions)
        if allowed_source_types and source_node["type"] not in allowed_source_types:
            raise ConfigError(
                f"Connection not allowed: {source_node['type']} cannot feed {target}:{target_port}. "
                f"Expected one of: {', '.join(sorted(allowed_source_types))}"
            )
        if allowed_source_roles and source_role not in allowed_source_roles:
            raise ConfigError(
                f"Connection not allowed: {_node_display_name(source_node, definitions)} cannot feed "
                f"{target_def['title']}:{target_meta['label']}. Expected { _describe_contract_values(sorted(allowed_source_roles)) }."
            )
        if allowed_source_backends and source_backend not in allowed_source_backends:
            backend_note = source_backend or "generic"
            raise ConfigError(
                f"Connection not allowed: {_node_display_name(source_node, definitions)} targets backend "
                f"'{backend_note}', but {target_def['title']}:{target_meta['label']} expects "
                f"{', '.join(sorted(allowed_source_backends))}."
            )
        key = (source, source_port, target, target_port)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(
            {
                "source": source,
                "source_port": source_port,
                "target": target,
                "target_port": target_port,
            }
        )
    return normalized


def video_link(producer: dict[str, Any], consumer: dict[str, Any]) -> VideoLink:
    value = (producer.get("params") or {}).get("path")
    ref = VideoRef(path=value.strip() if isinstance(value, str) else value)
    if not ref.validate().valid:
        raise MissingGraphInput(f"{producer['id']}: provide a local video path.", producer["id"], "video")
    return VideoLink(producer["id"], consumer["id"], ref)


def _resolve_producer_model_variant(
    producer: dict[str, Any],
    node_index: dict[str, dict[str, Any]] | None,
    edges: list[dict[str, str]] | None,
) -> str | None:
    direct = (producer.get("params") or {}).get("model_variant")
    if direct is not None:
        return str(direct)
    if not node_index or not edges:
        return None
    producer_id = producer.get("id")
    if not producer_id:
        return None
    producer_type = str(producer.get("type", ""))
    expected_model_type = (
        f"model_{producer_type.removeprefix('inference_')}"
        if producer_type.startswith("inference_")
        else None
    )
    visited: set[str] = {producer_id}
    stack: list[str] = [
        str(edge.get("source", "")).strip()
        for edge in edges
        if str(edge.get("target", "")).strip() == producer_id
        and str(edge.get("target_port", "")).strip() == "model"
    ]
    while stack:
        current_id = stack.pop()
        if not current_id or current_id in visited:
            continue
        visited.add(current_id)
        node = node_index.get(current_id)
        if not node:
            continue
        node_type = str(node.get("type", ""))
        variant = (node.get("params") or {}).get("model_variant")
        if variant is not None and (expected_model_type is None or node_type == expected_model_type):
            return str(variant)
        for edge in edges:
            if (
                str(edge.get("target", "")).strip() == current_id
                and str(edge.get("target_port", "")).strip() == "model"
            ):
                stack.append(str(edge.get("source", "")).strip())
    return None


def audio_link(
    producer: dict[str, Any],
    consumer: dict[str, Any],
    source_port: str = "audio",
    target_port: str = "audio",
    *,
    node_index: dict[str, dict[str, Any]] | None = None,
    edges: list[dict[str, str]] | None = None,
) -> AudioLink:
    def contract(node: dict[str, Any], direction: str) -> AudioRef:
        values = {}
        for field, attribute, maximum in (
            ("sample_rate", "sample_rate_hz", 384_000), ("channels", "channels", 64),
        ):
            key = f"audio_{direction}_{field}"
            value = (node.get("params") or {}).get(key, 0)
            if type(value) is not int or not 0 <= value <= maximum:
                raise ConfigError(f"{node['id']}:{key} must be an integer between 0 and {maximum}.")
            values[attribute] = value or None
        return AudioRef(**values)

    output = contract(producer, "output")
    required = contract(consumer, "input")
    source, target = producer["id"], consumer["id"]
    try:
        output.require_format(required, link=f"{source}:{source_port} -> {target}:{target_port}")
    except ContractError as exc:
        raise ConfigError(str(exc)) from exc
    if producer.get("type", "inference_demucs") == "inference_demucs" and source_port in {"piano", "guitar"}:
        resolved_variant = _resolve_producer_model_variant(producer, node_index, edges)
        if resolved_variant not in {None, "htdemucs_6s"}:
            raise ConfigError("Guitar and piano outputs require htdemucs_6s.")
    return AudioLink(source, target, output, required, source_port, target_port)


def _validate_required_nodes(node_index: dict[str, dict[str, Any]], definitions: dict[str, dict[str, Any]]) -> None:
    _only_sink_node(node_index)
    present_types = {node["type"] for node in node_index.values()}
    for node_type in present_types:
        if definitions[node_type].get("singleton", False):
            matches = [node for node in node_index.values() if node["type"] == node_type]
            if len(matches) > 1:
                raise ConfigError(f"Graph supports only one {node_type} node.")


def _validate_edge_contracts(
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
    definitions: dict[str, dict[str, Any]],
) -> None:
    incoming: dict[tuple[str, str], list[dict[str, str]]] = {}
    for edge in edges:
        key = (edge["target"], edge["target_port"])
        target_def = definitions[node_index[edge["target"]]["type"]]
        target_meta = _port_meta(target_def.get("inputs", []), edge["target_port"])
        bucket = incoming.setdefault(key, [])
        if bucket and not bool(target_meta and target_meta.get("multi", False)):
            other = bucket[0]
            target_def = definitions[node_index[edge["target"]]["type"]]
            raise ConfigError(
                f"Input port already connected: {target_def['title']} ({edge['target']}):{edge['target_port']} "
                f"(from {other['source']} and {edge['source']})"
            )
        bucket.append(edge)

    for node_id, node in node_index.items():
        definition = definitions[node["type"]]
        role = definition.get("role")
        prompt_key = "generation" if role == "inference_sink" else "prompt" if role == "evaluation_sink" else None
        suite_selected = False
        suite_edges = incoming.get((node_id, "prompt_suite"), []) if prompt_key else []
        if suite_edges:
            suite_node = node_index[suite_edges[0]["source"]]
            if suite_node["type"] != "prompt_suite":
                raise ConfigError(f"{definition['title']} ({node_id}) requires a directly connected Prompt Suite.")
            params = suite_node.get("params") or {}
            if not isinstance(params, dict):
                raise ConfigError(f"Node params must be a mapping: {suite_node['id']}")
            from arrietty.prompt_suites import PromptSuite

            PromptSuite.from_dict(params.get("prompt_suite"))
            suite_selected = True
            if incoming.get((node_id, prompt_key)):
                raise ConfigError(f"{definition['title']} ({node_id}) must select either a Generation Prompt or a Prompt Suite, not both.")
        # The collector can resolve an absent source, but executable current
        # graphs must connect these policies and declare their catalog ports.
        explicit_required = _explicit_required_sink_ports(role, definition.get("backend"))
        declared = {str(port.get("key", "")) for port in definition.get("inputs", [])}
        missing_ports = explicit_required - declared
        if missing_ports:
            raise ConfigError(
                f"{definition['title']} ({node_id}) lacks required catalog ports: "
                + ", ".join(sorted(missing_ports))
            )
        for port in definition.get("inputs", []):
            if (port.get("required", True) or port["key"] in explicit_required) and not incoming.get((node_id, port["key"])):
                if suite_selected and port["key"] == prompt_key:
                    continue
                raise MissingGraphInput(
                    f"{definition['title']} ({node_id}) requires input '{port['label']}'.",
                    node_id, port["key"],
                )


def _validate_graph_path(
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
    definitions: dict[str, dict[str, Any]] | None = None,
) -> None:
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_index}
    reverse: dict[str, set[str]] = {node_id: set() for node_id in node_index}
    for edge in edges:
        adjacency[edge["source"]].add(edge["target"])
        reverse[edge["target"]].add(edge["source"])
    _validate_acyclic(adjacency)

    sink = _only_sink_node(node_index)["id"]
    connected = {
        node_id: adjacency[node_id] | reverse[node_id]
        for node_id in node_index
    }
    active = _walk(sink, connected)
    standalone: set[str] = {
        node_id for node_id, node in node_index.items()
        if str(node.get("type", "")) in WORKSPACE_NODE_TYPES
    }
    if definitions is not None:
        for node_id, node in node_index.items():
            definition = definitions.get(str(node.get("type", "")), {})
            role = definition.get("role")
            if role == ROLE_WORKSPACE_CONTROL or (
                role == ROLE_CUSTOM_NODE and not definition.get("inputs") and not definition.get("outputs")
            ):
                standalone.add(node_id)
    message = "Every node must belong to the active trainer and review component. "
    missing = sorted(
        node["id"] for node in node_index.values()
        if node["id"] not in active and node["id"] not in standalone
    )
    if missing:
        raise ConfigError(
            message + "Disconnected nodes: " + ", ".join(missing)
        )


def _validate_acyclic(adjacency: dict[str, set[str]]) -> None:
    indegree = {node_id: 0 for node_id in adjacency}
    for targets in adjacency.values():
        for target in targets:
            indegree[target] += 1
    ready = [node_id for node_id, count in indegree.items() if count == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for target in adjacency[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if visited != len(adjacency):
        cyclic = sorted(node_id for node_id, count in indegree.items() if count > 0)
        raise ConfigError("Graph contains a cycle involving: " + ", ".join(cyclic))


def _walk(start: str, graph: dict[str, set[str]]) -> set[str]:
    seen = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for target in graph[current]:
            if target in seen:
                continue
            seen.add(target)
            stack.append(target)
    return seen


def _direct_connected_node(
    start_node_id: str,
    *,
    target_port: str,
    definitions: dict[str, dict[str, Any]],
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
    accepted_roles: set[str] | None = None,
    accepted_types: set[str] | None = None,
) -> dict[str, Any] | None:
    """Resolve only the source of this input, never another upstream branch."""
    direct = [edge for edge in edges if edge["target"] == start_node_id and edge["target_port"] == target_port]
    if not direct:
        return None
    if len(direct) > 1:
        raise ConfigError(f"Input port already connected: {start_node_id}:{target_port}")
    node = node_index.get(direct[0]["source"])
    if (node is None
            or (accepted_types is not None and node["type"] not in accepted_types)
            or (accepted_roles is not None and _node_role(node, definitions) not in accepted_roles)):
        raise ConfigError(f"Expected a direct compatible source at {start_node_id}:{target_port}.")
    return node


def _resolve_optional_connected_node(
    start_node_id: str,
    *,
    target_port: str,
    definitions: dict[str, dict[str, Any]],
    accepted_types: set[str] | None = None,
    accepted_roles: set[str] | None = None,
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
) -> dict[str, Any] | None:
    direct_sources = [
        edge["source"]
        for edge in edges
        if edge["target"] == start_node_id and edge["target_port"] == target_port
    ]
    if not direct_sources:
        return None
    if len(direct_sources) > 1:
        raise ConfigError(f"Input port already connected: {start_node_id}:{target_port}")
    return _resolve_connected_node(
        direct_sources[0],
        definitions=definitions,
        accepted_types=accepted_types,
        accepted_roles=accepted_roles,
        node_index=node_index,
        edges=edges,
        missing_message="",
        optional=True,
    )


def _resolve_connected_node(
    start_node_id: str,
    *,
    definitions: dict[str, dict[str, Any]],
    accepted_types: set[str] | None = None,
    accepted_roles: set[str] | None = None,
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
    missing_message: str,
    target_port: str | None = None,
    optional: bool = False,
) -> dict[str, Any] | None:
    if target_port is not None:
        direct_sources = [
            edge["source"]
            for edge in edges
            if edge["target"] == start_node_id and edge["target_port"] == target_port
        ]
        if not direct_sources:
            raise ConfigError(missing_message)
        if len(direct_sources) > 1:
            raise ConfigError(f"Input port already connected: {start_node_id}:{target_port}")
        start_node_id = direct_sources[0]

    reverse_edges: dict[str, list[str]] = {}
    for edge in edges:
        reverse_edges.setdefault(edge["target"], []).append(edge["source"])

    visited: set[str] = set()
    matches: list[dict[str, Any]] = []
    stack = [start_node_id]

    while stack:
        node_id = stack.pop()
        if node_id in visited:
            continue
        visited.add(node_id)
        node = node_index.get(node_id)
        if node is None:
            continue
        if _matches_contract(node, definitions=definitions, accepted_types=accepted_types, accepted_roles=accepted_roles):
            matches.append(node)
            continue
        stack.extend(reverse_edges.get(node_id, []))

    unique_matches = {match["id"]: match for match in matches}
    if not unique_matches:
        if optional:
            return None
        raise ConfigError(missing_message)
    if len(unique_matches) > 1:
        raise ConfigError(
            f"Ambiguous branch resolution for {start_node_id}. Matches: "
            + ", ".join(_node_display_name(match, definitions) for match in unique_matches.values())
        )
    return next(iter(unique_matches.values()))


def _resolve_output_nodes(
    start_node_id: str,
    *,
    source_port: str,
    definitions: dict[str, dict[str, Any]],
    accepted_types: set[str] | None = None,
    accepted_roles: set[str] | None = None,
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
) -> list[dict[str, Any]]:
    direct_targets = [
        edge["target"]
        for edge in edges
        if edge["source"] == start_node_id and edge["source_port"] == source_port
    ]
    if not direct_targets:
        return []

    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge["source"], []).append(edge["target"])

    visited: set[str] = set()
    matches: dict[str, dict[str, Any]] = {}
    stack = list(direct_targets)

    while stack:
        node_id = stack.pop()
        if node_id in visited:
            continue
        visited.add(node_id)
        node = node_index.get(node_id)
        if node is None:
            continue
        if _matches_contract(node, definitions=definitions, accepted_types=accepted_types, accepted_roles=accepted_roles):
            matches[node["id"]] = node
            continue
        stack.extend(adjacency.get(node_id, []))
    return list(matches.values())
def _kind_for_port(ports: list[dict[str, Any]], key: str | None) -> str | None:
    if key is None:
        return None
    meta = _port_meta(ports, key)
    return str(meta["kind"]) if meta else None


def _infer_port(ports: list[dict[str, Any]], *, kind: str | None) -> str | None:
    if len(ports) == 1:
        return str(ports[0]["key"])
    if kind is None:
        return None
    matches = [str(port["key"]) for port in ports if str(port.get("kind")) == kind]
    if len(matches) == 1:
        return matches[0]
    return None


def _port_meta(ports: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    for port in ports:
        if str(port.get("key")) == key:
            return port
    return None
