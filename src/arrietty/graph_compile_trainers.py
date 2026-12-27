from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig, dump_run_config
from arrietty.graph_compile_inputs import connected_music_policies, resolve_optional_sink_inputs
from arrietty.graph_compile_quality import resolve_training_quality
from arrietty.graph_shared import (
    CompiledGraph,
    ROLE_ADAPTER_BUILDER,
    ROLE_ADAPTER_TARGETING,
    ROLE_DATASET_FINALIZER,
    ROLE_DATASET_RECIPE_POLICY,
    ROLE_DATASET_RECIPE_TRANSFORM,
    ROLE_DATASET_SOURCE,
    ROLE_DATASET_SOURCE_TRANSFORM,
    ROLE_LOGGING_POLICY,
    ROLE_MODEL_SOURCE,
    ROLE_OPTIMIZER_POLICY,
    ROLE_OUTPUT_POLICY,
    ROLE_RUNTIME_POLICY,
    ROLE_SAMPLE_POLICY,
    ROLE_SAMPLE_PLAN,
    ROLE_SCHEDULER_POLICY,
    ROLE_CHECKPOINT_POLICY,
    ROLE_CHECKPOINT_COLLECTION,
    _backend_for_model_type,
    _backend_for_runtime_type,
    _backend_for_trainer_type,
    _clean_optional,
    _params,
    _required_param,
    _split_list,
)
from arrietty.graph_validate import (
    _direct_connected_node,
    _node_display_name,
    _resolve_connected_node,
    _resolve_output_nodes,
)
from arrietty.model_backends.registry import get_backend_module
from arrietty.prompt_suites import compile_prompt_suite, suite_preview_diagnostic
from arrietty.prompt_diagnostics import (
    prompt_control_diagnostics,
    prompt_reference_value,
    prompt_text_value,
    unknown_reference_validation_message,
)


_DATASET_PREPROCESS_TYPES = {
    "dataset_profile",
    "dataset_validator",
    "dataset_filter",
    "group_split",
    "duplicate_audit",
    "batch_segment_planner",
    "captioner",
    "loudness_transform",
    "audio_resample",
    "silence_trim",
    "preprocess_materialize",
}


_DATASET_PORT_KINDS = {"dataset_source", "dataset_recipe"}
_DATASET_CONSUMER_ROLES = {
    ROLE_DATASET_SOURCE_TRANSFORM,
    ROLE_DATASET_RECIPE_POLICY,
    ROLE_DATASET_RECIPE_TRANSFORM,
    ROLE_DATASET_FINALIZER,
}


def _dataset_recipe_path(
    final_node_id: str,
    *,
    node_index: dict[str, dict[str, Any]],
    definitions: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Follow only dataset/recipe ports and reject unsupported data topology."""
    def port(node_id: str, direction: str, key: str) -> dict[str, Any] | None:
        node = node_index.get(node_id)
        definition = definitions.get(str(node.get("type")), {}) if node else {}
        return next((item for item in definition.get(direction, []) if item.get("key") == key), None)

    reverse_path: list[dict[str, Any]] = []
    path_edges: list[dict[str, str]] = []
    visited: set[str] = set()
    current = final_node_id
    while True:
        node = node_index.get(current)
        if node is None or node.get("type") not in definitions:
            raise ConfigError(f"Dataset recipe references unknown node {current}.")
        definition = definitions[node["type"]]
        role = definition.get("role")
        if role not in _DATASET_CONSUMER_ROLES | {ROLE_DATASET_SOURCE}:
            raise ConfigError(f"Dataset recipe reaches unsupported node {current} ({node['type']}) through a data port.")
        if role in {ROLE_DATASET_SOURCE_TRANSFORM, ROLE_DATASET_RECIPE_TRANSFORM} and node["type"] not in _DATASET_PREPROCESS_TYPES:
            raise ConfigError(f"Dataset recipe node {current} ({node['type']}) is not an approved linear operation.")
        visited.add(current)
        reverse_path.append(node)
        if role == ROLE_DATASET_SOURCE:
            break
        data_ports = [item for item in definition.get("inputs", []) if item.get("kind") in _DATASET_PORT_KINDS]
        port_keys = {item["key"] for item in data_ports}
        incoming = [edge for edge in edges if edge["target"] == current and edge["target_port"] in port_keys]
        if not incoming:
            names = ", ".join(f"{current}:{key}" for key in sorted(port_keys)) or current
            raise ConfigError(f"Dataset recipe is missing a data connection at {names}; connect one dataset source or recipe.")
        if len(incoming) > 1:
            descriptions = ", ".join(
                f"{edge['source']}:{edge['source_port']} -> {current}:{edge['target_port']}" for edge in incoming
            )
            raise ConfigError(f"Dataset recipe merge at {current}: {descriptions}. Connect exactly one data input for a LINEAR plan.")
        edge = incoming[0]
        source_id = edge["source"]
        source_port = port(source_id, "outputs", edge["source_port"])
        target_port = port(current, "inputs", edge["target_port"])
        if source_port is None or target_port is None or source_port.get("kind") != target_port.get("kind"):
            raise ConfigError(
                f"Dataset recipe port mismatch: {source_id}:{edge['source_port']} -> {current}:{edge['target_port']}."
            )
        if source_id in visited:
            raise ConfigError(
                f"Dataset recipe cycle: {source_id}:{edge['source_port']} -> {current}:{edge['target_port']} "
                "revisits a node. Remove the cycle for a LINEAR plan."
            )
        path_edges.append(edge)
        current = source_id

    for path_edge in path_edges:
        source_id = path_edge["source"]
        continuations: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for edge in edges:
            if edge["source"] != source_id:
                continue
            source_port = port(source_id, "outputs", edge["source_port"])
            target_port = port(edge["target"], "inputs", edge["target_port"])
            target = node_index.get(edge["target"])
            target_definition = definitions.get(str(target.get("type")), {}) if target else {}
            if not source_port or not target_port or source_port.get("kind") not in _DATASET_PORT_KINDS:
                continue
            if source_port.get("kind") != target_port.get("kind") or target_definition.get("role") not in _DATASET_CONSUMER_ROLES:
                continue
            key = (edge["source_port"], edge["target"], edge["target_port"])
            if key not in seen:
                seen.add(key)
                continuations.append(edge)
        if len(continuations) > 1:
            descriptions = ", ".join(
                f"{source_id}:{edge['source_port']} -> {edge['target']}:{edge['target_port']}"
                for edge in continuations
            )
            raise ConfigError(
                f"Dataset recipe branch at {source_id}: {descriptions}. Keep one dataset/recipe continuation; "
                "unrelated quality and trainer connections may remain."
            )

    path = list(reversed(reverse_path))
    policies = [node for node in path if definitions[node["type"]].get("role") == ROLE_DATASET_RECIPE_POLICY]
    if len(policies) != 1:
        raise ConfigError(
            f"Dataset recipe ending at {final_node_id} requires exactly one dataset recipe policy on its data ports; "
            f"found {len(policies)}."
        )
    return path


def _dataset_preprocess_steps(
    final_node_id: str,
    *,
    node_index: dict[str, dict[str, Any]],
    definitions: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
    backend: str,
    path: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    from arrietty.data.operation_executor import DatasetOperationPlan

    data_path = path if path is not None else _dataset_recipe_path(
        final_node_id, node_index=node_index, definitions=definitions, edges=edges
    )
    ordered: list[dict[str, Any]] = []
    for node in data_path:
        if node.get("type") in _DATASET_PREPROCESS_TYPES:
            params = dict(_params(node))
            if node["type"] == "dataset_validator" and params.get("target_backend") == "connected":
                params["target_backend"] = backend
            ordered.append({"type": node["type"], "params": params})
    plan = DatasetOperationPlan.from_legacy(ordered)
    if any(
        operation.type == "batch_segment_planner"
        and operation.params.get("output_mode", "observer") == "planning_rows"
        for operation in plan.operations
    ):
        raise ConfigError(
            "Batch Segment Planner planning_rows cannot feed a trainer graph. Use observer, "
            "or the explicit planning-only executor API for downstream analysis."
        )
    return plan.to_legacy_steps()


def _checkpoint_evaluator_bindings(
    *,
    selected_output_node: dict[str, Any],
    node_index: dict[str, dict[str, Any]],
    definitions: dict[str, dict[str, Any]],
    edges: list[dict[str, str]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return input-bound evaluators; their ``samples`` output is optional."""
    bindings: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for evaluator in node_index.values():
        if evaluator.get("type") != "evaluation_matrix":
            continue
        checkpoint_stack = _direct_connected_node(
            evaluator["id"], target_port="checkpoints", definitions=definitions,
            accepted_roles={ROLE_CHECKPOINT_COLLECTION}, node_index=node_index, edges=edges,
        )
        if checkpoint_stack is None:
            continue
        checkpoint_output_node = _direct_connected_node(
            checkpoint_stack["id"], target_port="artifacts", definitions=definitions,
            accepted_roles={ROLE_OUTPUT_POLICY}, node_index=node_index, edges=edges,
        )
        if checkpoint_output_node is None or checkpoint_output_node["id"] != selected_output_node["id"]:
            continue
        plan_node = _direct_connected_node(
            evaluator["id"], target_port="plan", definitions=definitions,
            accepted_roles={ROLE_SAMPLE_PLAN}, node_index=node_index, edges=edges,
        )
        if plan_node is not None:
            bindings.append((evaluator, plan_node))
    bindings.sort(key=lambda binding: str(binding[0]["id"]))
    return bindings


def _compile_trainer_graph(
    *,
    project_root: Path,
    normalized: dict[str, Any],
    node_index: dict[str, dict[str, Any]],
    normalized_edges: list[dict[str, str]],
    definitions: dict[str, dict[str, Any]],
    sink_node: dict[str, Any],
) -> CompiledGraph:
    backend = _backend_for_trainer_type(sink_node["type"])
    backend_module = get_backend_module(backend)

    symbolic_data_only = bool(
        (getattr(backend_module, "SYMBOLIC_DATA_ONLY", False) or getattr(backend_module, "DIRECT_DATA_ONLY", False))
        and not getattr(backend_module, "DATASET_MANIFEST_INPUT", False)
    )
    clip_node = None if symbolic_data_only else _resolve_connected_node(
        sink_node["id"],
        target_port="dataset",
        definitions=definitions,
        accepted_roles={ROLE_DATASET_FINALIZER},
        node_index=node_index,
        edges=normalized_edges,
        missing_message=f"{definitions[sink_node['type']]['title']} requires a dataset branch that ends in a dataset finalizer such as clip_window.",
    )
    dataset_path = [] if symbolic_data_only else _dataset_recipe_path(
        clip_node["id"],
        node_index=node_index,
        definitions=definitions,
        edges=normalized_edges,
    )
    caption_node = None if symbolic_data_only else next(
        node for node in dataset_path if definitions[node["type"]].get("role") == ROLE_DATASET_RECIPE_POLICY
    )
    dataset_source_node = None if symbolic_data_only else dataset_path[0]
    scheduler_node = _resolve_connected_node(
        sink_node["id"],
        target_port="scheduler",
        definitions=definitions,
        accepted_roles={ROLE_SCHEDULER_POLICY},
        node_index=node_index,
        edges=normalized_edges,
        missing_message=f"{definitions[sink_node['type']]['title']} requires a scheduler node.",
    )
    optimizer_node = _resolve_connected_node(
        scheduler_node["id"],
        definitions=definitions,
        accepted_roles={ROLE_OPTIMIZER_POLICY},
        node_index=node_index,
        edges=normalized_edges,
        missing_message="The scheduler branch must resolve to an optimizer node.",
    )
    adapter_source_node = _resolve_connected_node(
        optimizer_node["id"],
        target_port="adapter",
        definitions=definitions,
        accepted_roles={ROLE_ADAPTER_BUILDER, ROLE_ADAPTER_TARGETING},
        node_index=node_index,
        edges=normalized_edges,
        missing_message="The optimizer branch must resolve to a trainable adapter node such as LoRA Adapter.",
    )
    adapter_targeting_node = (
        adapter_source_node
        if definitions[adapter_source_node["type"]].get("role") == ROLE_ADAPTER_TARGETING
        else None
    )
    adapter_node = (
        _resolve_connected_node(
            adapter_targeting_node["id"],
            definitions=definitions,
            accepted_roles={ROLE_ADAPTER_BUILDER},
            node_index=node_index,
            edges=normalized_edges,
            missing_message="Adapter Targeting must be attached to a trainable adapter node such as LoRA Adapter.",
        )
        if adapter_targeting_node is not None
        else adapter_source_node
    )
    model_node = _resolve_connected_node(
        adapter_node["id"],
        definitions=definitions,
        accepted_roles={ROLE_MODEL_SOURCE},
        node_index=node_index,
        edges=normalized_edges,
        missing_message="The adapter branch must resolve to a model source node.",
    )
    runtime_node = _resolve_connected_node(
        sink_node["id"],
        target_port="runtime",
        definitions=definitions,
        accepted_roles={ROLE_RUNTIME_POLICY},
        node_index=node_index,
        edges=normalized_edges,
        missing_message=f"{definitions[sink_node['type']]['title']} requires a runtime profile node.",
    )
    runtime_backend = _backend_for_runtime_type(runtime_node["type"])
    if runtime_backend != backend:
        raise ConfigError(
            f"Runtime backend mismatch: {_node_display_name(runtime_node, definitions)} targets '{runtime_backend}', "
            f"but {_node_display_name(sink_node, definitions)} targets '{backend}'."
        )
    logger_node = _resolve_connected_node(
        sink_node["id"],
        target_port="runtime",
        definitions=definitions,
        accepted_roles={ROLE_LOGGING_POLICY},
        node_index=node_index,
        edges=normalized_edges,
        missing_message=f"{definitions[sink_node['type']]['title']} requires a Training Log on its runtime branch.",
    )
    checkpoint_node = _resolve_connected_node(
        sink_node["id"],
        target_port="checkpointing",
        definitions=definitions,
        accepted_roles={ROLE_CHECKPOINT_POLICY},
        node_index=node_index,
        edges=normalized_edges,
        missing_message=f"{definitions[sink_node['type']]['title']} requires checkpointing.",
    )
    output_nodes = _resolve_output_nodes(
        sink_node["id"],
        source_port="artifacts",
        definitions=definitions,
        accepted_roles={ROLE_OUTPUT_POLICY},
        node_index=node_index,
        edges=normalized_edges,
    )
    sample_output_nodes = _resolve_output_nodes(
        sink_node["id"],
        source_port="samples",
        definitions=definitions,
        accepted_roles={ROLE_SAMPLE_POLICY},
        node_index=node_index,
        edges=normalized_edges,
    )
    optional_inputs = resolve_optional_sink_inputs(
        sink_node=sink_node,
        definitions=definitions,
        node_index=node_index,
        normalized_edges=normalized_edges,
    )

    if not output_nodes:
        raise ConfigError(f"{definitions[sink_node['type']]['title']} requires an Artifact Output sink.")
    if not sample_output_nodes:
        raise ConfigError(f"{definitions[sink_node['type']]['title']} requires a Sample Output sink.")
    if len(output_nodes) > 1:
        raise ConfigError(
            f"{definitions[sink_node['type']]['title']} currently supports one Artifact Output sink, but the "
            f"artifacts branch resolves to: {', '.join(_node_display_name(node, definitions) for node in output_nodes)}."
        )
    if len(sample_output_nodes) > 1:
        raise ConfigError(
            f"{definitions[sink_node['type']]['title']} currently supports one Sample Output sink, but the samples "
            f"branch resolves to: {', '.join(_node_display_name(node, definitions) for node in sample_output_nodes)}."
        )
    output_node = output_nodes[0]
    sample_output_node = sample_output_nodes[0]
    quality_payload = resolve_training_quality(
        sink_node=sink_node,
        definitions=definitions,
        node_index=node_index,
        edges=normalized_edges,
    )
    sample_plan_node = (
        _direct_connected_node(
            sample_output_node["id"],
            target_port="plan",
            definitions=definitions,
            accepted_roles={ROLE_SAMPLE_PLAN},
            node_index=node_index,
            edges=normalized_edges,
        )
        if sample_output_node is not None
        else None
    )
    evaluator_bindings = _checkpoint_evaluator_bindings(
        selected_output_node=output_node,
        node_index=node_index,
        definitions=definitions,
        edges=normalized_edges,
    )
    if len(evaluator_bindings) > 1:
        evaluator_names = ", ".join(
            _node_display_name(evaluator, definitions)
            for evaluator, _ in evaluator_bindings
        )
        raise ConfigError(
            f"Ambiguous checkpoint evaluator for {_node_display_name(sink_node, definitions)}: "
            f"{evaluator_names}. Keep exactly one evaluator connected to this trainer's Checkpoint Stack "
            "and Sample Plan."
        )
    checkpoint_evaluator, evaluator_plan_node = (
        evaluator_bindings[0] if evaluator_bindings else (None, None)
    )
    evaluation_plan_node = evaluator_plan_node or sample_plan_node

    model_backend = _backend_for_model_type(model_node["type"])
    if model_backend != backend:
        raise ConfigError(
            f"Backend mismatch: {_node_display_name(model_node, definitions)} targets '{model_backend}', "
            f"but {_node_display_name(sink_node, definitions)} targets '{backend}'."
        )

    # Validate and expand the entire selected suite before backend compile hooks.
    suite_compilation = None
    if evaluation_plan_node is not None and evaluation_plan_node["type"] == "prompt_suite":
        suite_compilation = compile_prompt_suite(
            _params(evaluation_plan_node).get("prompt_suite"), backend=backend,
        )

    output_dir = Path(_required_param(output_node, "output_dir"))
    project_name = str(normalized.get("name", "node-graph-run")).strip() or "node-graph-run"

    dataset_payload: dict[str, Any] = {
        "tensor_dir": _clean_optional(output_node, "tensor_dir"),
    } if symbolic_data_only else {
        "manifest_csv": _clean_optional(dataset_source_node, "manifest_csv"),
        "dataset_json": _clean_optional(dataset_source_node, "dataset_json"),
        "yue_jsonl": _clean_optional(dataset_source_node, "yue_jsonl"),
        "tensor_dir": _clean_optional(output_node, "tensor_dir"),
        "audio_dir": _clean_optional(dataset_source_node, "audio_dir"),
        "caption_column": str(_params(caption_node).get("caption_column", "caption") or "caption"),
        "custom_tag": str(_params(caption_node).get("custom_tag", "") or ""),
        "tag_position": str(_params(caption_node).get("tag_position", "prepend") or "prepend"),
        "genre_ratio": int(_params(caption_node).get("genre_ratio", 0)),
        "max_duration": float(_params(clip_node).get("max_duration", 240)),
        "all_instrumental": bool(_params(caption_node).get("all_instrumental", False)),
        "preprocess_steps": _dataset_preprocess_steps(
            clip_node["id"],
            node_index=node_index,
            definitions=definitions,
            edges=normalized_edges,
            backend=backend,
            path=dataset_path,
        ),
    }

    runtime_params = _params(runtime_node)
    # Missing legacy runtime fields must not turn on a formerly hidden option.
    # For older saved graphs that omitted a supported field, keep its catalog default.
    runtime_gc_default = next(
        (field.get("default", True) for field in definitions[runtime_node["type"]].get("fields", [])
         if field.get("key") == "gradient_checkpointing"),
        False,
    )
    checkpoint_resume_from = _clean_optional(checkpoint_node, "resume_from")
    checkpoint_resume_mode = _params(checkpoint_node).get("resume_mode", "native")
    asset_params = _params(optional_inputs.get("assets"))
    quantization_params = _params(optional_inputs.get("quantization"))
    optimization_params = _params(optional_inputs.get("optimization"))
    block_swap_node = optional_inputs.get("block_swap")
    block_swap_params = _params(block_swap_node)
    precompute_params = _params(optional_inputs.get("precompute_cache"))
    cache_budget = precompute_params.get("verify_vram_budget_gb", 0)
    if cache_budget in ("0", "16", "24"):
        cache_budget = int(cache_budget)
    from arrietty.graph_optimization import resolve_block_swap_trainer_fields
    block_swap_fields = resolve_block_swap_trainer_fields(
        optimization_params,
        block_swap_params,
        has_block_swap_node=block_swap_node is not None,
    )
    trainer_payload: dict[str, Any] = {
        "backend": backend,
        "model_variant": str(_required_param(model_node, "model_variant")),
        "checkpoints_dir": str(_required_param(model_node, "checkpoints_dir")),
        "device": str(runtime_params.get("device", "cuda")),
        "precision": str(runtime_params.get("precision", "bf16")),
        "batch_size": int(runtime_params.get("batch_size", 1)),
        "gradient_accumulation": int(runtime_params.get("gradient_accumulation", 4)),
        "epochs": int(runtime_params.get("epochs", 100)),
        "learning_rate": float(_params(optimizer_node).get("learning_rate", 1.0e-4)),
        "warmup_steps": int(_params(scheduler_node).get("warmup_steps", 100)),
        "weight_decay": float(_params(optimizer_node).get("weight_decay", 0.01)),
        "max_grad_norm": float(runtime_params.get("max_grad_norm", 1.0)),
        "optimizer_type": str(_params(optimizer_node).get("optimizer_type", "adamw")),
        "scheduler_type": str(_params(scheduler_node).get("scheduler_type", "cosine")),
        "save_every": int(_params(checkpoint_node).get("save_every", 10)),
        "log_every": int(_params(logger_node).get("scalar_every", 10)) if logger_node else 10,
        "log_heavy_every": int(_params(logger_node).get("log_heavy_every", 50)) if logger_node else 50,
        "log_level": str(_params(logger_node).get("log_level", "info") or "info") if logger_node else "info",
        "capture_system_stats": bool(_params(logger_node).get("capture_system_stats", True)) if logger_node else True,
        "sample_every_n_epochs": int(_params(sample_output_node).get("sample_every_n_epochs", 0)) if sample_output_node else 0,
        "sample_subdir": str(_params(sample_output_node).get("sample_subdir", "samples") or "samples"),
        "resume_from": checkpoint_resume_from,
        "resume_mode": checkpoint_resume_mode,
        "auto_download_checkpoints": bool(asset_params.get(
            "download_checkpoints", runtime_params.get("auto_download_checkpoints", False)
        )),
        "asset_offline_mode": bool(asset_params.get("offline_mode", False)),
        "num_workers": int(runtime_params.get("num_workers", 0)),
        "gradient_checkpointing": bool(runtime_params.get("gradient_checkpointing", runtime_gc_default) or optimization_params.get("gradient_checkpointing", False)),
        "gradient_checkpointing_fail_if_unsupported": bool(
            optimization_params.get("fail_if_unsupported", True)
            if optimization_params.get("gradient_checkpointing", False)
            else runtime_params.get("gradient_checkpointing_fail_if_unsupported", True)
        ),
        "offload_encoder": bool(runtime_params.get("offload_encoder", False) or optimization_params.get("offload_encoder", False)),
        "offload_encoder_fail_if_unsupported": bool(
            optimization_params.get("fail_if_unsupported", True)
            if optimization_params.get("offload_encoder", False)
            else runtime_params.get("offload_encoder_fail_if_unsupported", True)
        ),
        "quantization_mode": str(optimization_params.get(
            "quantization_mode", quantization_params.get("mode", "none")
        ) or "none"),
        "quantize_frozen_only": bool(optimization_params.get(
            "quantize_frozen_only", quantization_params.get("frozen_only", True)
        )),
        "quantization_fail_if_unsupported": bool(optimization_params.get(
            "fail_if_unsupported", quantization_params.get("fail_if_unsupported", True)
        )),
        "phase_offload_mode": str(optimization_params.get("phase_offload_mode", "none") or "none"),
        "phase_offload_fail_if_unsupported": bool(optimization_params.get("fail_if_unsupported", True)),
        **block_swap_fields,
        "precompute_vae_latents": bool(precompute_params.get("vae_latents", False)),
        "precompute_conditioning_embeddings": bool(precompute_params.get("conditioning_embeddings", False)),
        "precompute_cache_dir": str(precompute_params.get("cache_dir", "cache/precompute") or "cache/precompute"),
        "precompute_reuse": bool(precompute_params.get("reuse", True)),
        "precompute_multi_crop_k": precompute_params.get("multi_crop_k", 1),
        "precompute_allow_static_cache_with_aug": precompute_params.get("allow_static_cache_with_aug", False),
        "precompute_verify_vram_budget_gb": cache_budget,
        "precompute_rebuild": bool(precompute_params.get("rebuild", False)),
        "offload_after_precompute": bool(precompute_params.get("offload_after_precompute", True)),
        "precompute_fail_if_unsupported": bool(precompute_params.get("fail_if_unsupported", True)),
    }

    adapter = _params(adapter_node)
    rank_map = adapter.get("fisher_rank_map") or {}
    if isinstance(rank_map, str):
        try:
            rank_map = json.loads(rank_map)
        except ValueError as exc:
            raise ConfigError("Fisher rank map must be a JSON object of module names and ranks") from exc
    lora_payload: dict[str, Any] = {
        **{key: adapter[key] for key in ("adapter_kind", "use_rslora", "init_mode", "block_scope",
                                         "fisher_ppx_enabled", "ema_mode", "ema_power", "dop_enabled", "anchor_alpha",
                                         "lora_pro_enabled", "lora_pro_eps", "lora_pro_allow_loraplus_compose")
           if key in adapter},
        **{key: _params(optimizer_node).get(key, adapter.get(key, default)) for key, default in (
            ("loraplus_lr_ratio", 1.0), ("loraplus_scope", "lora_ab"), ("loraplus_lr_embedding", 0.0),
            ("loraplus_fail_if_unsupported", True),
        )},
        "fisher_rank_map": rank_map,
        "rank": int(_params(adapter_node).get("rank", 64)),
        "alpha": int(_params(adapter_node).get("alpha", 128)),
        "dropout": float(_params(adapter_node).get("dropout", 0.1)),
        "target_modules": _split_list(
            _params(adapter_targeting_node).get("target_modules", _params(adapter_node).get("target_modules", ""))
        ),
        "attention_type": str(
            _params(adapter_targeting_node).get("attention_type", _params(adapter_node).get("attention_type", "both"))
        ),
        "bias": str(_params(adapter_targeting_node).get("bias", _params(adapter_node).get("bias", "none"))),
    }

    from arrietty.configs.training import LoraConfig

    LoraConfig.from_dict(lora_payload).validate_loraplus(backend)
    payload: dict[str, Any] = {
        "project_name": project_name,
        "output_dir": str(output_dir),
        "dataset": dataset_payload,
        "trainer": trainer_payload,
        "lora": dict(lora_payload),
        "quality": quality_payload,
    }
    if evaluation_plan_node is not None:
        plan = _params(evaluation_plan_node)
        evaluator = _params(checkpoint_evaluator)
        if suite_compilation is not None:
            payload["eval"] = {
                "prompt_suite": suite_compilation.suite.to_dict(),
                "compare_base": bool(evaluator.get("compare_base", False)),
                "evaluate_saved_checkpoints": bool(evaluator.get("evaluate_saved_checkpoints", False)),
                "compare_base_once": bool(evaluator.get("compare_base_once", True)),
                "seeds_per_prompt": int(evaluator.get("seeds_per_prompt", 1)),
                "audio_output": trainer_payload["sample_subdir"],
            }
        else:
            payload["eval"] = {
                "prompt_id": str(plan.get("prompt_id", "")),
                "lyrics": prompt_text_value(plan.get("lyrics")),
                "style_prompt": prompt_text_value(plan.get("style_prompt")),
                "reference_audio": prompt_reference_value(plan.get("reference_audio")),
                "duration_seconds": float(plan.get("duration_seconds", 10.0)),
                "seed": int(plan.get("seed", 42)),
                "steps": int(plan.get("steps", 16)),
                "cfg_strength": float(plan.get("cfg_strength", 2.0)),
                "compare_base": bool(evaluator.get("compare_base", False)),
                "evaluate_saved_checkpoints": bool(evaluator.get("evaluate_saved_checkpoints", False)),
                "compare_base_once": bool(evaluator.get("compare_base_once", True)),
                "seeds_per_prompt": int(evaluator.get("seeds_per_prompt", 1)),
                "audio_output": trainer_payload["sample_subdir"],
            }
    backend_module.extend_compile_payload(
        payload,
        model_node=model_node,
        optional_inputs={**optional_inputs, "runtime": runtime_node},
        output_dir=output_dir,
    )
    # Backend hooks may supply historical defaults, but an explicitly enabled
    # connected optimization or legacy runtime control must not be erased.
    for key in ("gradient_checkpointing", "offload_encoder"):
        if optimization_params.get(key, False) or runtime_params.get(key, False):
            payload["trainer"][key] = True
        if optimization_params.get(key, False):
            payload["trainer"][f"{key}_fail_if_unsupported"] = bool(optimization_params.get("fail_if_unsupported", True))
    # Asset policy is a connected, first-class graph input.  Backend hooks may
    # add backend-specific asset metadata, but must not silently replace the
    # user's Download Checkpoints choice.  Unsupported downloads are rejected
    # by the backend validator with an actionable error.
    payload.setdefault("trainer", {})["auto_download_checkpoints"] = bool(
        asset_params.get("download_checkpoints", runtime_params.get("auto_download_checkpoints", False))
    )
    # The connected checkpoint node, not a backend default, owns this request.
    payload.setdefault("trainer", {}).update({
        "resume_from": checkpoint_resume_from,
        "resume_mode": checkpoint_resume_mode,
    })
    # Backend hooks provide defaults and model-specific sections. Connected
    # generic adapter nodes remain the user's source of truth so visible Arrietty
    # controls always determine the compiled values.
    payload.setdefault("lora", {}).update(lora_payload)

    if suite_compilation is not None:
        eval_section = payload.get("eval")
        if not isinstance(eval_section, dict) or eval_section.get("prompt_suite") != suite_compilation.suite.to_dict():
            raise ConfigError("Backend compiler changed the selected PromptSuite.")
    diagnostics = [] if suite_compilation is not None else prompt_control_diagnostics(
        backend=backend,
        node=evaluation_plan_node,
        definitions=definitions,
        sample_plan=True,
    )
    from arrietty.graph_optimization import optimization_skip_diagnostics, validate_optimization_requests

    payload.update(connected_music_policies(optional_inputs, payload))
    pref_payload = payload.get("preference_rl")
    if isinstance(pref_payload, dict) and pref_payload.get("iterative_dpo_enabled"):
        payload["trainer"].setdefault("iterative_dpo_phase_isolation", True)
    requested_trainer = dict(payload["trainer"])
    validate_optimization_requests(backend, "train", optimization_params, payload)
    try:
        config = RunConfig.from_dict(payload, base_dir=project_root)
    except ConfigError as exc:
        message = unknown_reference_validation_message(diagnostics, exc)
        if message is not None:
            raise ConfigError(message) from None
        raise
    diagnostics.extend(optimization_skip_diagnostics(
        requested_trainer, config.trainer,
        optional_inputs.get("optimization") or optional_inputs.get("quantization") or runtime_node,
        block_swap_node=block_swap_node,
    ))
    if suite_compilation is not None:
        if config.eval.prompt_suite != suite_compilation.suite:
            raise ConfigError("Compiled config lost the selected PromptSuite.")
        selected_stack = (
            _direct_connected_node(
                checkpoint_evaluator["id"], target_port="checkpoints", definitions=definitions,
                accepted_roles={ROLE_CHECKPOINT_COLLECTION}, node_index=node_index, edges=normalized_edges,
            ) if checkpoint_evaluator is not None else None
        )
        diagnostics.append(suite_preview_diagnostic(
            suite_compilation, backend=backend, node_id=evaluation_plan_node["id"],
            checkpoint_count=None, compare_base=config.eval.compare_base,
            compare_base_once=config.eval.compare_base_once,
            legacy_seeds_per_prompt=config.eval.seeds_per_prompt,
            binding={
                "mode": "checkpoint_evaluator" if checkpoint_evaluator is not None else "sample_output",
                "trainer_node_id": sink_node["id"], "output_node_id": output_node["id"],
                "checkpoint_node_id": selected_stack["id"] if selected_stack is not None else None,
                "evaluator_node_id": checkpoint_evaluator["id"] if checkpoint_evaluator is not None else None,
                "plan_node_id": evaluation_plan_node["id"],
            },
        ))
    normalized["edges"] = normalized_edges
    return CompiledGraph(
        graph=normalized,
        config=config,
        config_payload=config.to_dict(),
        yaml_text=dump_run_config(config),
        diagnostics=diagnostics,
    )
