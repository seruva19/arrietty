from __future__ import annotations

from typing import Any

from arrietty.config import ConfigError
from arrietty.graph_shared import ROLE_ADAPTER_QUALITY_POLICY, ROLE_AUDIO_QUALITY_POLICY, _params
from arrietty.graph_validate import _resolve_output_nodes


def resolve_training_quality(
    *,
    sink_node: dict[str, Any],
    definitions: dict[str, dict[str, Any]],
    node_index: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
) -> dict[str, Any]:
    adapter_nodes = [
        node_index[edge["target"]]
        for edge in edges
        if edge["source"] == sink_node["id"]
        and edge["source_port"] == "artifacts"
        and definitions[node_index[edge["target"]]["type"]].get("role") == ROLE_ADAPTER_QUALITY_POLICY
    ]
    if len(adapter_nodes) > 1:
        raise ConfigError("The artifacts branch contains more than one Adapter Quality Gate.")
    adapter = _params(adapter_nodes[0]) if adapter_nodes else {}

    audio_nodes = _resolve_output_nodes(
        sink_node["id"],
        source_port="samples",
        definitions=definitions,
        accepted_roles={ROLE_AUDIO_QUALITY_POLICY},
        node_index=node_index,
        edges=edges,
    )
    if len(audio_nodes) > 1:
        raise ConfigError("The samples branch contains more than one Audio Quality Gate.")
    audio = _params(audio_nodes[0]) if audio_nodes else {}
    return {
        "audio_minimum_seconds": float(audio.get("minimum_seconds", 0.25)),
        "audio_minimum_rms": float(audio.get("minimum_rms", 1e-5)),
        "audio_maximum_peak": float(audio.get("maximum_peak", 1.0)),
        "audio_fail_run": bool(audio.get("fail_run", True)),
        "audio_verifiable_mir_enabled": bool(audio.get("verifiable_mir_enabled", False)),
        "audio_target_lufs": float(audio.get("target_lufs", -14.0)),
        "audio_max_true_peak_dbtp": float(audio.get("max_true_peak_dbtp", -1.0)),
        "audio_min_phase_corr": float(audio.get("min_phase_corr", 0.0)),
        "audio_max_vocal_per": float(audio.get("max_vocal_per", 1.0)),
        "audio_vocal_per_provenance": str(audio.get("vocal_per_provenance", "asr_transcript") or "asr_transcript"),
        "adapter_minimum_bytes": int(adapter.get("minimum_bytes", 1024)),
        "adapter_require_tensors": bool(adapter.get("require_tensors", True)),
        "adapter_require_nonzero": bool(adapter.get("require_nonzero", True)),
        "adapter_require_finite": bool(adapter.get("require_finite", True)),
        "adapter_fail_run": bool(adapter.get("fail_run", True)),
    }
