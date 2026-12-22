"""Diagnostics for generic graph prompt controls, based on source declarations."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from arrietty.backend_capabilities import SUPPORTED, UNKNOWN, UNSUPPORTED, prompt_field_capability


_TEXT_FIELDS = ("lyrics", "style_prompt", "reference_audio")
_GENERATION_NUMERIC_DEFAULTS: dict[str, int | float] = {
    "duration_seconds": 30.0,
    "seed": 0,
    "steps": 16,
    "cfg_strength": 2.0,
    "candidate_count": 1,
}
_SAMPLE_PLAN_NUMERIC_DEFAULTS: dict[str, int | float] = {
    "duration_seconds": 10.0,
    "seed": 42,
    "steps": 16,
    "cfg_strength": 2.0,
}


def prompt_text_value(value: Any) -> str:
    """Keep text as text, treating a JSON null as an empty control."""
    return "" if value is None else str(value)


def prompt_reference_value(value: Any) -> str | None:
    """Keep reference paths separate from text and treat null as empty."""
    if value is None:
        return None
    return str(value).strip() or None


def _empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _decimal(value: Any) -> Decimal:
    if isinstance(value, bool):
        return Decimal(int(value))
    return Decimal(str(value).strip())


def _numeric_default_matches(value: Any, default: Any, fallback: int | float) -> bool:
    # Compare numeric representations without rounding large integer seeds or
    # mistaking serialized strings such as "2.0" for changed controls.
    try:
        default_number = _decimal(default)
    except (InvalidOperation, TypeError, ValueError):
        default_number = _decimal(fallback)
    try:
        return _decimal(value) == default_number
    except (InvalidOperation, TypeError, ValueError):
        return False


def prompt_control_diagnostics(
    *,
    backend: str,
    node: dict[str, Any] | None,
    definitions: dict[str, dict[str, Any]],
    sample_plan: bool = False,
) -> list[dict[str, Any]]:
    """Describe supplied generic controls, without modifying the graph or config.

    Only fields read into the generic eval payload are considered. Prompt IDs
    are metadata, and backend-specific conditioning nodes are not inspected.
    Catalog defaults identify serialized defaults; compiler defaults are used
    when a catalog default is absent or not numeric.
    """
    if node is None:
        return []
    params = node.get("params") or {}
    if not isinstance(params, dict):
        raise TypeError("Prompt node params must be a mapping.")
    definition = definitions.get(str(node.get("type", "")), {})
    defaults = {
        item["key"]: item["default"]
        for item in (definition.get("fields") or [])
        if isinstance(item, dict) and "key" in item and "default" in item
    }
    numeric_defaults = _SAMPLE_PLAN_NUMERIC_DEFAULTS if sample_plan else _GENERATION_NUMERIC_DEFAULTS
    diagnostics: list[dict[str, Any]] = []
    for field in (*_TEXT_FIELDS, *numeric_defaults):
        if field not in params or _empty(params[field]):
            continue
        if field in numeric_defaults and _numeric_default_matches(
            params[field], defaults.get(field, numeric_defaults[field]), numeric_defaults[field]
        ):
            continue
        capability = prompt_field_capability(backend, field)
        status = capability["status"]
        if status == SUPPORTED:
            continue
        if status == UNSUPPORTED:
            code = "prompt_field_unsupported"
            message = (
                f"Backend '{backend}' declares generic prompt field '{field}' unsupported. "
                "Review or remove it, or check documented backend-specific conditioning inputs; "
                "this is a source declaration, not verified execution."
            )
        elif status == UNKNOWN:
            code = "prompt_field_unknown"
            message = (
                f"Support for generic prompt field '{field}' on backend '{backend}' is unknown. "
                "The source declarations do not establish whether it is handled; check the "
                "backend's documented conditioning inputs or remove the field."
            )
        else:
            code = "prompt_field_unresolved"
            message = (
                f"The capability status for generic prompt field '{field}' on backend '{backend}' "
                "is not recognized. Check the backend's documented inputs before relying on it."
            )
        diagnostics.append({
            "code": code,
            "severity": "warning",
            "message": message,
            "backend": backend,
            "operation": capability["operation"],
            "node_id": node.get("id"),
            "node_type": node.get("type"),
            "field": field,
            "feature": capability["feature"],
            "config_path": f"eval.{field}",
            "status": status,
            "capability": capability,
        })
    return diagnostics


def unknown_reference_validation_message(
    diagnostics: list[dict[str, Any]], error: Exception,
) -> str | None:
    """Keep existing reference validation while accurately describing unknown evidence."""
    if "eval.reference_audio" not in str(error):
        return None
    for diagnostic in diagnostics:
        if diagnostic["field"] != "reference_audio" or diagnostic["status"] != UNKNOWN:
            continue
        locations = ", ".join(
            f"{item['source']}:{item['symbol']}"
            for item in diagnostic["capability"]["evidence"]
        ) or "no conclusive source evidence"
        return (
            f"Support for eval.reference_audio on backend '{diagnostic['backend']}' is unknown "
            f"({locations}). Existing typed reference-audio validation did not accept it; "
            "remove the reference or choose a backend with declared reference-audio support."
        )
    return None
