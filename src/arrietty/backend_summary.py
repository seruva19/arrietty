"""Compact model-card projection for the metadata-only Studio catalog."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import Any

from arrietty.backend_model_cards import backend_model_card, backend_model_card_ids


@lru_cache(maxsize=1)
def _cached_backend_summaries() -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for backend in backend_model_card_ids():
        card = backend_model_card(backend)
        readiness = card["readiness"]
        summaries[backend] = {
            "display_name": card["display_name"],
            "task": {key: card["task"][key] for key in ("group", "subtask", "label")},
            "upstream_search": [
                value for upstream in card["source"]["upstreams"]
                for value in (upstream["label"], upstream["url"])
            ],
            "training": [
                {key: item[key] for key in ("kind", "status", "label")}
                for item in card["training_kinds"]
            ],
            "license_status": readiness["license_status"],
            "license_note": readiness["license_note"],
            "non_commercial": readiness["non_commercial"],
            "gated": readiness["gated"],
            "vram_label": card["vram"]["ui_label"],
            "platforms": {
                name: {key: capability[key] for key in ("status", "note")}
                for name, capability in card["platforms"].items()
            },
        }
    return summaries


def backend_summaries() -> dict[str, dict[str, Any]]:
    """Return independent summaries without cards, evidence, or graph bodies."""
    return deepcopy(_cached_backend_summaries())
