from __future__ import annotations

from typing import Any

from arrietty.graph_backend_helpers import normalize_position


def node_payload(
    definition: dict[str, Any],
    node_id: str,
    overrides: dict[str, Any] | None = None,
    *,
    hidden_fields: list[str] | None = None,
) -> dict[str, Any]:
    params = {field["key"]: field["default"] for field in definition.get("fields", [])}
    if overrides:
        params.update(overrides)
    payload = {
        "id": node_id,
        "type": definition["type"],
        "params": params,
        "position": normalize_position(definition.get("canvas"), definition["type"]),
    }
    if hidden_fields:
        payload["hidden_fields"] = list(hidden_fields)
    return payload
