from __future__ import annotations

from typing import Any

from arrietty.config import ConfigError
from arrietty.graph_shared import MODEL_NODE_TYPES, ROLE_LABELS, SINK_NODE_TYPES


def _params(node: dict[str, Any] | None) -> dict[str, Any]:
    if node is None:
        return {}
    value = node.get("params") or {}
    if not isinstance(value, dict):
        raise ConfigError(f"Node params must be a mapping: {node.get('id')}")
    return value


def _required_param(node: dict[str, Any], key: str) -> str:
    value = str(_params(node).get(key, "")).strip()
    if not value:
        raise ConfigError(f"Node {node.get('id')} requires {key}.")
    return value


def _clean_optional(node: dict[str, Any], key: str) -> str | None:
    value = str(_params(node).get(key, "")).strip()
    return value or None


def _only_node(node_index: dict[str, dict[str, Any]], node_type: str) -> dict[str, Any]:
    matches = [node for node in node_index.values() if node["type"] == node_type]
    if len(matches) != 1:
        raise ConfigError(f"Graph requires exactly one {node_type} node.")
    return matches[0]


def _only_sink_node(node_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    matches = [node for node in node_index.values() if node["type"] in SINK_NODE_TYPES]
    if len(matches) != 1:
        raise ConfigError("Graph requires exactly one trainer/runtime sink node.")
    return matches[0]


def _optional_node(node_index: dict[str, dict[str, Any]], node_type: str) -> dict[str, Any] | None:
    matches = [node for node in node_index.values() if node["type"] == node_type]
    if len(matches) > 1:
        raise ConfigError(f"Graph supports only one {node_type} node.")
    return matches[0] if matches else None


def _only_model_node(node_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    matches = [node for node in node_index.values() if node["type"] in MODEL_NODE_TYPES]
    if len(matches) != 1:
        raise ConfigError("Graph requires exactly one model node.")
    return matches[0]


def _node_role(node: dict[str, Any], definitions: dict[str, dict[str, Any]]) -> str | None:
    definition = definitions.get(str(node.get("type", "")).strip())
    value = definition.get("role") if definition else None
    return str(value).strip() if value else None


def _node_backend(node: dict[str, Any], definitions: dict[str, dict[str, Any]]) -> str | None:
    definition = definitions.get(str(node.get("type", "")).strip())
    value = definition.get("backend") if definition else None
    return str(value).strip() if value else None


def _node_display_name(node: dict[str, Any], definitions: dict[str, dict[str, Any]]) -> str:
    definition = definitions.get(str(node.get("type", "")).strip()) or {}
    title = str(definition.get("title", node.get("type", "node"))).strip()
    node_id = str(node.get("id", "")).strip()
    return f"{title} ({node_id})" if node_id else title


def _describe_contract_values(values: set[str] | list[str]) -> str:
    return ", ".join(ROLE_LABELS.get(value, value.replace("_", " ")) for value in values)


def _matches_contract(
    node: dict[str, Any], *, definitions: dict[str, dict[str, Any]],
    accepted_types: set[str] | None = None, accepted_roles: set[str] | None = None,
) -> bool:
    node_type = str(node.get("type", "")).strip()
    if accepted_types and node_type in accepted_types:
        return True
    node_role = _node_role(node, definitions)
    return bool(accepted_roles and node_role in accepted_roles)
