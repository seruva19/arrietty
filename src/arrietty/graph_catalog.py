from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any

from arrietty.backend_capabilities import backend_capability_contract, registered_backend_capabilities
from arrietty.backend_readiness import backend_release_readiness
from arrietty.graph_catalog_audio import utility_node_definitions
from arrietty.graph_catalog_data import data_node_definitions
from arrietty.graph_catalog_evaluation import evaluation_node_definitions
from arrietty.graph_catalog_runtime import runtime_node_definitions
from arrietty.graph_catalog_training import music_policy_ports, training_node_definitions
from arrietty.graph_catalog_workspace import workspace_node_definitions
from arrietty.graph_controls import control_support
from arrietty.graph_node_order import node_type_order
from arrietty.graph_paths import _default_paths
from arrietty.inference_capabilities import inference_capabilities, unsupported_prompt_fields
from arrietty.model_backends.node_specs import asset_node_spec, inference_node_spec


# These are presentation categories, not claims that a node has only one use.
# Unknown execution roles fail explicitly rather than being guessed from titles.
_EXECUTION_ROLE_CATEGORIES = {
    **dict.fromkeys((
        "training_sink", "training_policy", "training_target_policy", "loss_policy",
        "lora_policy", "optimizer_policy", "checkpoint_policy", "objective_policy",
    ), "trainer"),
    **dict.fromkeys((
        "prompt_policy", "sampler_policy", "guidance_policy", "timestep_policy",
        "conditioning_policy", "style_policy", "generation_mode_policy",
    ), "sampler"),
    **dict.fromkeys((
        "runtime_policy", "runtime_modifier", "logging_policy", "output_policy",
        "sample_policy", "backend_recipe", "data_policy", "symbolic_data_policy",
        "paired_data_policy", "audio_pair_policy", "renderer_policy", "token_source_policy",
        "tags_policy", "preprocess_policy", "precompute_policy", "schema_policy",
        "tracking_policy", "augmentation_policy", "lyrics_policy", "sketch_policy",
        "dropout_policy", "attribute_policy", "adapter_source", "adapter_pair_policy",
        "base_initialization",
    ), "runtime"),
}


def _split_execution_categories(definitions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return a category-only projection without mutating the supplied definitions."""
    result: dict[str, dict[str, Any]] = {}
    for node_type, definition in definitions.items():
        if definition.get("category") != "execution":
            result[node_type] = definition
            continue
        role = definition.get("role")
        if not isinstance(role, str) or role not in _EXECUTION_ROLE_CATEGORIES:
            raise ValueError(f"{node_type}: unmapped execution role {role!r}")
        result[node_type] = {**definition, "category": _EXECUTION_ROLE_CATEGORIES[role]}
    return result


_SETUP_ROLE_ORDER = {
    "dataset_source_origin": 10,
    "video_source": 12,
    "paired_data_policy": 12, "audio_pair_policy": 12, "symbolic_data_policy": 12,
    "model_source": 20, "adapter_builder": 30, "runtime_policy": 40,
    "eval_prompt": 50, "prompt_policy": 55, "style_policy": 55,
    "sampler_policy": 60, "conditioning_policy": 60, "generation_mode_policy": 60,
    "data_policy": 60, "token_source_policy": 60, "renderer_policy": 60,
    "tags_policy": 60, "lyrics_policy": 60, "sketch_policy": 60,
    "guidance_policy": 60, "timestep_policy": 60, "training_target_policy": 60,
    "adapter_source": 60, "adapter_pair_policy": 60,
    "output_policy": 90, "inference_sink": 95,
}

_SETUP_INPUT_ROLES = {
    "video_source",
    "paired_data_policy", "audio_pair_policy", "symbolic_data_policy", "prompt_policy",
    "style_policy", "sampler_policy", "conditioning_policy", "generation_mode_policy",
    "data_policy", "token_source_policy", "renderer_policy", "adapter_source", "adapter_pair_policy",
}


def _setup_descriptor(definition: dict[str, Any]) -> dict[str, Any] | None:
    """Describe a node's guided controls using its existing field schema."""
    role = definition.get("role")
    if role not in _SETUP_ROLE_ORDER:
        return None
    fields = definition.get("fields", [])
    available = {field["key"] for field in fields}
    keys = list(definition.get("summary_fields") or [])
    if role == "eval_prompt":
        keys = ["style_prompt", "lyrics", *keys]
    keys.extend(field["key"] for field in fields if field.get("required") or field.get("kind") == "score")
    if role in _SETUP_INPUT_ROLES:
        keys.extend(field["key"] for field in fields if field.get("kind") == "path"
                    or (role == "prompt_policy" and field.get("kind") in {"string", "multiline"}))
    keys.extend(definition.get("setup_fields", ()))
    keys = list(dict.fromkeys(key for key in keys if key in available))
    descriptor: dict[str, Any] = {"order": _SETUP_ROLE_ORDER[role], "fields": keys}
    if role == "inference_sink" and definition.get("backend"):
        from arrietty.graph_templates import (
            _TEMPLATE_INFERENCE_TRAINING_ONLY_RECIPE_FIELDS, _TEMPLATE_RECIPE_FIELD_OWNERS,
        )

        backend = str(definition["backend"])
        # Older saved graphs may predate per-node hidden_fields. These are
        # capability constraints, independent of how the graph was created.
        exclusions = {
            "eval_prompt": unsupported_prompt_fields(backend, [
                "lyrics", "style_prompt", "reference_audio", "duration_seconds", "seed",
                "steps", "cfg_strength", "candidate_count",
            ]),
            "runtime_policy": ["batch_size", "gradient_accumulation", "epochs", "max_grad_norm",
                               "num_workers", "gradient_checkpointing", "offload_encoder"],
        }
        training_only = _TEMPLATE_INFERENCE_TRAINING_ONLY_RECIPE_FIELDS.get(backend, set())
        for owner, owned_fields in _TEMPLATE_RECIPE_FIELD_OWNERS.get(backend, {}).values():
            exclusions.setdefault(owner, []).extend(key for key in owned_fields if key in training_only)
        descriptor["exclude_fields_by_role"] = exclusions
    return descriptor


def _node_type_catalog(root: Path, definitions: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    definitions = _node_type_map(root) if definitions is None else definitions
    result = []
    ordered_types = node_type_order()
    catalog_types = [*ordered_types]
    catalog_types.extend(
        node_type for node_type in sorted(definitions)
        if node_type not in ordered_types and definitions[node_type].get("source") == "custom"
    )
    for node_type in catalog_types:
        definition = definitions[node_type]
        projection = {**definition, "control": control_support(definition)}
        setup = _setup_descriptor(definition)
        result.append({**projection, "setup": setup} if setup is not None else projection)
    return result


def _backend_node_map(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    from arrietty.graph_shared import _explicit_required_sink_ports
    from arrietty.model_backends.registry import iter_backend_modules

    definitions: dict[str, dict[str, Any]] = {}
    for module in iter_backend_modules():
        build_node_definitions = getattr(module, "build_node_definitions", None)
        if callable(build_node_definitions):
            backend_definitions = build_node_definitions(root, defaults)
            assets_type = f"assets_{module.BACKEND}"
            backend_definitions[assets_type] = asset_node_spec(
                backend=str(module.BACKEND),
                graph_name=str(module.GRAPH_NAME),
                download_default=bool(getattr(module, "ASSET_DOWNLOAD_DEFAULT", True)),
            )
            assets_port = {
                "key": "assets",
                "label": "model assets",
                "kind": "model_assets",
                "required": True,
                "allowed_source_roles": ["asset_provisioner"],
                "allowed_source_backends": [str(module.BACKEND)],
            }
            trainer_type = getattr(module, "TRAINER_NODE_TYPE", None)
            training_supported = bool(getattr(module, "TRAINING_SUPPORTED", True))
            if training_supported and trainer_type is not None:
                trainer = backend_definitions[str(trainer_type)]
                trainer.setdefault("inputs", []).append(assets_port)
                inference_inputs = list(trainer.get("inputs", []))
            else:
                build_inference_inputs = getattr(module, "build_inference_input_ports", None)
                if not callable(build_inference_inputs):
                    raise RuntimeError(
                        f"Inference-only backend {module.BACKEND!r} must define build_inference_input_ports()"
                    )
                inference_inputs = list(build_inference_inputs())
                inference_inputs.append(assets_port)
            inference_inputs[:0] = getattr(module, "INFERENCE_EXTRA_INPUTS", ())
            inference_type = f"inference_{module.BACKEND}"
            backend_definitions[inference_type] = inference_node_spec(
                node_type=inference_type,
                title=f"{module.GRAPH_NAME} Live Inference",
                description=(
                    f"Process source audio with a separate style-reference WAV using {module.GRAPH_NAME}."
                    if getattr(module, "NO_GENERATION_PROMPT", False) else
                    f"Generate audio with {module.GRAPH_NAME} from the checkpoint selected in a connected Checkpoint Stack."
                ),
                backend=str(module.BACKEND),
                extra_inputs=[port for port in inference_inputs
                              if port["key"] not in getattr(module, "INFERENCE_OMIT_INPUTS", set())],
                capabilities=inference_capabilities(str(module.BACKEND)),
                symbolic_output=bool(getattr(module, "SYMBOLIC_DATA_ONLY", False)),
                no_generation_prompt=bool(getattr(module, "NO_GENERATION_PROMPT", False)),
            )
            for sink in backend_definitions.values():
                if sink.get("role") in {"training_sink", "inference_sink"}:
                    sink["inputs"] = [*sink["inputs"], *music_policy_ports(module.BACKEND, training=sink["role"] == "training_sink")]
            readiness = backend_release_readiness(str(module.BACKEND))
            for definition in backend_definitions.values():
                required_ports = _explicit_required_sink_ports(
                    definition.get("role"), definition.get("backend")
                )
                if required_ports:
                    # Inference already inherited the unmodified trainer ports.
                    # Copy matching dictionaries so trainer-only requirements
                    # do not change the inference contract.
                    definition["inputs"] = [
                        {**port, "required": True} if port.get("key") in required_ports else port
                        for port in definition.get("inputs", [])
                    ]
                if definition.get("backend") == str(module.BACKEND):
                    definition["release_readiness"] = dict(readiness)
            definitions.update(backend_definitions)
    return definitions


_BUILTIN_RAW_CACHE_MAX = 32
_BUILTIN_RAW_CACHE: OrderedDict[tuple[Any, ...], dict[str, dict[str, Any]]] = OrderedDict()
_BUILTIN_SPLIT_CACHE: OrderedDict[tuple[Any, ...], dict[str, dict[str, Any]]] = OrderedDict()


def _cache_get(
    cache: OrderedDict[tuple[Any, ...], dict[str, dict[str, Any]]],
    key: tuple[Any, ...],
) -> dict[str, dict[str, Any]] | None:
    cached = cache.get(key)
    if cached is not None:
        cache.move_to_end(key)
    return cached


def _cache_put(
    cache: OrderedDict[tuple[Any, ...], dict[str, dict[str, Any]]],
    key: tuple[Any, ...],
    value: dict[str, dict[str, Any]],
) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _BUILTIN_RAW_CACHE_MAX:
        cache.popitem(last=False)


def _clear_builtin_node_type_cache() -> None:
    _BUILTIN_RAW_CACHE.clear()
    _BUILTIN_SPLIT_CACHE.clear()


def _build_raw_builtin_node_type_map(root: Path) -> dict[str, dict[str, Any]]:
    defaults = _default_paths(root)
    definitions = data_node_definitions(defaults)
    definitions.update(workspace_node_definitions())
    definitions.update(utility_node_definitions())
    definitions.update(training_node_definitions(defaults))
    definitions.update(runtime_node_definitions())
    definitions.update(evaluation_node_definitions())
    definitions.update(_backend_node_map(root, defaults))

    from arrietty.graph_field_help import apply_graph_field_help

    annotated = apply_graph_field_help(definitions)
    registry = registered_backend_capabilities()
    contracts = registry["backends"]
    for definition in annotated.values():
        backend = str(definition.get("backend", ""))
        if backend:
            definition["release_readiness"] = backend_release_readiness(backend)
            if definition.get("role") in {"model_source", "training_sink", "inference_sink"}:
                contract = contracts.get(backend)
                if contract is None:
                    contract = backend_capability_contract(backend)
                definition["capability_contract"] = deepcopy(contract)
    preflight = annotated.get("training_preflight")
    if preflight is not None:
        preflight["capability_contracts"] = registry
    return annotated


def _builtin_node_type_map(root: Path) -> dict[str, dict[str, Any]]:
    from arrietty.model_backends import registry as backend_registry

    resolved_root = str(root.resolve())
    raw_key = (
        resolved_root,
        id(backend_registry.iter_backend_modules),
        id(backend_release_readiness),
        id(registered_backend_capabilities),
        id(backend_capability_contract),
    )
    split_key = (raw_key, id(_split_execution_categories))
    cached_split = _cache_get(_BUILTIN_SPLIT_CACHE, split_key)
    if cached_split is not None:
        return dict(cached_split)

    raw = _cache_get(_BUILTIN_RAW_CACHE, raw_key)
    if raw is None:
        raw = _build_raw_builtin_node_type_map(root)
        _cache_put(_BUILTIN_RAW_CACHE, raw_key, raw)

    split = _split_execution_categories(raw)
    _cache_put(_BUILTIN_SPLIT_CACHE, split_key, split)
    return dict(split)


def _node_type_map(root: Path) -> dict[str, dict[str, Any]]:
    """Return built-ins plus currently trusted workspace custom node plugins."""
    definitions = _builtin_node_type_map(root)
    from arrietty.custom_nodes import active_custom_node_definitions

    definitions.update(active_custom_node_definitions(root, builtin_types=set(definitions)))
    return definitions
