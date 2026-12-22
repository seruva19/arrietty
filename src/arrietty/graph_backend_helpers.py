from __future__ import annotations

from typing import Any

from arrietty.config import ConfigError
from arrietty.graph_layout import DEFAULT_NODE_POSITIONS


def params(node: dict[str, Any] | None) -> dict[str, Any]:
    if node is None:
        return {}
    value = node.get("params") or {}
    if not isinstance(value, dict):
        raise ConfigError(f"Node params must be a mapping: {node.get('id')}")
    return value


def required_param(node: dict[str, Any], key: str) -> str:
    value = str(params(node).get(key, "")).strip()
    if not value:
        raise ConfigError(f"Node {node.get('id')} requires {key}.")
    return value


def split_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").replace("|", ",").split(",") if item.strip()]


def normalize_position(value: Any, node_type: str) -> dict[str, float]:
    if isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return {"x": float(x), "y": float(y)}
    default = DEFAULT_NODE_POSITIONS.get(node_type, {"x": 120, "y": 120})
    return {"x": float(default["x"]), "y": float(default["y"])}


# Compatibility aliases for existing compiler imports. Backend modules use the
# public names above so graph_shared can discover them without a cycle.
_params = params
_required_param = required_param
_split_list = split_list
_normalize_position = normalize_position
