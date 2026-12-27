from __future__ import annotations

from typing import Any

from arrietty.config import ConfigError
from arrietty.graph_validate import _node_display_name, _resolve_optional_connected_node


def resolve_optional_sink_inputs(
    *,
    sink_node: dict[str, Any],
    definitions: dict[str, dict[str, Any]],
    node_index: dict[str, dict[str, Any]],
    normalized_edges: list[dict[str, str]],
) -> dict[str, dict[str, Any] | None]:
    resolved: dict[str, dict[str, Any] | None] = {}
    sink_definition = definitions[sink_node["type"]]
    for port in sink_definition.get("inputs", []):
        port_key = str(port.get("key", "")).strip()
        if not port_key:
            continue
        accepted_roles = {
            str(role).strip()
            for role in (port.get("allowed_source_roles") or [])
            if str(role).strip()
        }
        if not accepted_roles:
            resolved[port_key] = None
            continue
        node = _resolve_optional_connected_node(
            sink_node["id"],
            target_port=port_key,
            definitions=definitions,
            accepted_roles=accepted_roles,
            node_index=node_index,
            edges=normalized_edges,
        )
        allowed_backends = {
            str(item).strip()
            for item in (port.get("allowed_source_backends") or [])
            if str(item).strip()
        }
        if node is not None and allowed_backends:
            node_backend = str(definitions[node["type"]].get("backend") or "").strip() or None
            if node_backend not in allowed_backends:
                raise ConfigError(
                    f"{sink_definition['title']} expects '{port.get('label', port_key)}' from backend "
                    f"{', '.join(sorted(allowed_backends))}, but got {_node_display_name(node, definitions)}."
                )
        resolved[port_key] = node
    return resolved


def connected_music_policies(optional_inputs, payload=None):
    from arrietty.configs.music_policies import MUSIC_POLICIES
    from arrietty.graph_shared import _params, _split_list

    policies = {}
    if payload is not None:
        from arrietty.configs.music_policies import DIFFUSION_BACKENDS, flow_options

        backend = payload["trainer"]["backend"]
        for node in ("music_flow", "music_preparation"):
            if optional_inputs.get(node):
                key = "audio_diffusion" if backend in DIFFUSION_BACKENDS else backend
                params = _params(optional_inputs[node])
                payload.setdefault(key, {}).update(flow_options(params) if node == "music_flow" else params)
    for key in MUSIC_POLICIES:
        if not optional_inputs.get(key):
            continue
        params = dict(_params(optional_inputs[key]))
        if key == "few_shot" and "few_shot_preset" in params:
            preset = params.pop("few_shot_preset")
            if "preset" in params and params["preset"] != preset:
                raise ConfigError("Conflicting few-shot preset and few_shot_preset values")
            params["preset"] = preset
        if key == "multilora_stack":
            from arrietty.configs.music_policies import MAX_MULTILORA_SLOTS

            slots = []
            for index in range(1, MAX_MULTILORA_SLOTS + 1):
                prefix = f"slot_{index}_"
                slot = {k.removeprefix(prefix): params.pop(k) for k in list(params) if k.startswith(prefix)}
                if slot.get("adapter_path"):
                    slots.append(slot)
            params["multilora_slots"] = slots
        elif key == "reward_scorer":
            for component_key in ("reward_components", "eval_reward_components"):
                if isinstance(params.get(component_key), str):
                    params[component_key] = _split_list(params[component_key])
        policies[key] = params
    return policies
