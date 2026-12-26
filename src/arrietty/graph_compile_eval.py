from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path, PureWindowsPath
from typing import Any

from arrietty.config import ConfigError, RunConfig, dump_run_config
from arrietty.configs.eval import backend_output_fields
from arrietty.generation_capabilities import generation_adapter_policy
from arrietty.graph_compile_inputs import connected_music_policies, resolve_optional_sink_inputs
from arrietty.graph_execution import AudioStagePlan, ChildRunPlan, sweep_grid
from arrietty.graph_shared import (
    CompiledGraph,
    ROLE_ADAPTER_SOURCE,
    ROLE_ADAPTER_QUALITY_POLICY,
    ROLE_AUDIO_QUALITY_POLICY,
    ROLE_CHECKPOINT_COLLECTION,
    ROLE_EVAL_PROMPT,
    ROLE_MODEL_SOURCE,
    ROLE_OUTPUT_POLICY,
    ROLE_SAMPLE_PLAN,
    _backend_for_model_type,
    _clean_optional,
    _params,
)
from arrietty.graph_validate import (
    video_link,
    _direct_connected_node,
    _resolve_connected_node,
    _resolve_optional_connected_node,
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


# These scalar generators consume the configured seed themselves. Prompt Suite
# supports additional routes by seeding an RNG scope around the backend.
_SCALAR_SEED_BACKENDS = frozenset({
    "acemusic_flash", "acestep", "audioldm", "audioldm2", "audiox", "diffrhythm", "diffrhythm2", "fluxmusic",
    "heartlib", "llambada", "lumina_t2music", "musicgen", "musicldm", "mustango", "openmusic",
    "seedvc", "shao", "songbloom", "songgen", "songgeneration", "sonicmaster", "stable_audio3",
    "stable_audio_open", "tango", "tango2", "tangoflux", "versband", "yue", "yue2",
})
_AUDIO_PROCESSOR_CFG = {
    "seedvc": ("seedvc", "guidance_scale"),
    "sonicmaster": ("sonicmaster", "guidance_scale"),
}


def _compile_eval_graph(
    *,
    project_root: Path,
    normalized: dict[str, Any],
    node_index: dict[str, dict[str, Any]],
    normalized_edges: list[dict[str, str]],
    definitions: dict[str, dict[str, Any]],
    sink_node: dict[str, Any],
    deferred_audio_input: bool = False,
) -> CompiledGraph:
    live_inference = str(sink_node["type"]).startswith("inference_")
    model_node = _resolve_connected_node(
        sink_node["id"],
        target_port="model",
        definitions=definitions,
        accepted_roles={ROLE_MODEL_SOURCE},
        node_index=node_index,
        edges=normalized_edges,
        missing_message="evaluation_run requires a model node connected to its 'model' port.",
    )
    backend = _backend_for_model_type(model_node["type"])
    backend_module = get_backend_module(backend)
    adapter_policy = generation_adapter_policy(backend)
    symbolic_output = bool(getattr(backend_module, "SYMBOLIC_DATA_ONLY", False))
    suite_node = _direct_connected_node(
        sink_node["id"], target_port="prompt_suite", definitions=definitions,
        accepted_types={"prompt_suite"}, accepted_roles={ROLE_SAMPLE_PLAN},
        node_index=node_index, edges=normalized_edges,
    )
    sweep_node = _direct_connected_node(
        sink_node["id"], target_port="sweep", definitions=definitions,
        accepted_types={"parameter_sweep"}, node_index=node_index, edges=normalized_edges,
    )
    if suite_node is not None and (sweep_node is not None or deferred_audio_input):
        raise ConfigError("Prompt Suite cannot be combined with a Parameter Sweep or an audio handoff.")
    suite_compilation = None
    if suite_node is not None:
        scalar_node = _direct_connected_node(
            sink_node["id"], target_port="generation" if live_inference else "prompt",
            definitions=definitions, accepted_roles={ROLE_EVAL_PROMPT},
            node_index=node_index, edges=normalized_edges,
        )
        if scalar_node is not None:
            raise ConfigError("Select either a Generation Prompt or a Prompt Suite, not both.")
        suite_compilation = compile_prompt_suite(_params(suite_node).get("prompt_suite"), backend=backend)
        prompt_node = None
    else:
        prompt_node = None if symbolic_output or getattr(backend_module, "NO_GENERATION_PROMPT", False) else _resolve_connected_node(
            sink_node["id"],
            target_port="generation" if live_inference else "prompt",
            definitions=definitions,
            accepted_roles={ROLE_EVAL_PROMPT},
            node_index=node_index,
            edges=normalized_edges,
            missing_message="Live inference requires a Generation Prompt node.",
        )

    sink_backend = str(definitions[sink_node["type"]].get("backend") or "").strip()
    if sink_backend and sink_backend != backend:
        raise ConfigError(
            f"Inference backend mismatch: {definitions[sink_node['type']]['title']} targets '{sink_backend}', "
            f"but the connected model targets '{backend}'."
        )
    project_name = str(normalized.get("name", "eval-run")).strip() or "eval-run"
    optional_inputs = resolve_optional_sink_inputs(
        sink_node=sink_node,
        definitions=definitions,
        node_index=node_index,
        normalized_edges=normalized_edges,
    )
    policies = connected_music_policies(optional_inputs)
    has_stack = bool(policies.get("multilora_stack", {}).get("multilora_slots"))
    adapter_pair_params = _params(optional_inputs.get("adapter_pair"))

    model_params = _params(model_node)
    checkpoints_dir = str(model_params.get("checkpoints_dir", "")).strip()
    if not checkpoints_dir:
        raise ConfigError("model node requires checkpoints_dir for evaluation_run.")
    model_variant = str(model_params.get("model_variant", "")).strip()
    vendor_repo = _clean_optional(model_node, "vendor_repo")

    if live_inference:
        checkpoint_input = _direct_connected_node(
            sink_node["id"], target_port="checkpoints", definitions=definitions,
            accepted_roles={ROLE_CHECKPOINT_COLLECTION, ROLE_ADAPTER_QUALITY_POLICY},
            node_index=node_index, edges=normalized_edges,
        )
        if checkpoint_input is None:
            raise ConfigError("Live inference requires a Checkpoint Stack.")
        if definitions[checkpoint_input["type"]].get("role") == ROLE_ADAPTER_QUALITY_POLICY:
            adapter_quality_node = checkpoint_input
            checkpoint_node = _direct_connected_node(
                checkpoint_input["id"], target_port="checkpoints", definitions=definitions,
                accepted_roles={ROLE_CHECKPOINT_COLLECTION}, node_index=node_index, edges=normalized_edges,
            )
            if checkpoint_node is None:
                raise ConfigError("The connected Adapter Quality Gate requires a Checkpoint Stack.")
        else:
            checkpoint_node = checkpoint_input
            adapter_quality_node = None
        adapter_params = _params(checkpoint_node)
        adapter_path = str(adapter_params.get("selected_checkpoint_path") or "").strip()
        pair_bundle = str(adapter_pair_params.get("bundle_path", "") or "").strip()
        pair_members = any(
            str(adapter_pair_params.get(key, "") or "").strip()
            for key in ("ar_adapter_path", "nar_adapter_path")
        )
        base_generation = (
            backend == "yue2"
            and str(adapter_pair_params.get("generation_mode", "adapter") or "adapter") == "base"
        )
        if not adapter_path and pair_bundle:
            adapter_path = pair_bundle
        base_without_adapter = adapter_policy == "optional-base" or not bool(
            getattr(backend_module, "TRAINING_SUPPORTED", True)
        )
        if not adapter_path and not has_stack and not (backend == "yue2" and pair_members) and not base_generation and not base_without_adapter:
            raise ConfigError("Checkpoint Stack has no selected checkpoint. Select one in the Runs panel first.")
        raw_step = adapter_params.get("selected_checkpoint_step")
    else:
        adapter_node = _resolve_connected_node(
            sink_node["id"],
            target_port="adapter",
            definitions=definitions,
            accepted_roles={ROLE_ADAPTER_SOURCE},
            node_index=node_index,
            edges=normalized_edges,
            missing_message="evaluation_run requires an adapter_source node connected to its 'adapter' port.",
        )
        adapter_params = _params(adapter_node)
        adapter_path = str(adapter_params.get("adapter_path", "")).strip()
        if not adapter_path:
            raise ConfigError("adapter_source requires adapter_path for evaluation_run.")
        raw_step = adapter_params.get("checkpoint_step")
        adapter_quality_node = None
    checkpoint_step = int(raw_step) if raw_step is not None and str(raw_step).strip() not in ("", "0") else None
    adapter_quality = _params(adapter_quality_node)

    prompt_params = _params(prompt_node)
    sink_params = _params(sink_node)
    quality_nodes = _resolve_output_nodes(
        sink_node["id"],
        source_port="samples",
        definitions=definitions,
        accepted_roles={ROLE_AUDIO_QUALITY_POLICY},
        node_index=node_index,
        edges=normalized_edges,
    )
    if len(quality_nodes) > 1:
        raise ConfigError("The inference samples branch contains more than one Audio Quality Gate.")
    quality = _params(quality_nodes[0]) if quality_nodes else {}

    runtime_params = _params(optional_inputs.get("runtime"))
    asset_params = _params(optional_inputs.get("assets"))
    optimization_params = _params(optional_inputs.get("optimization"))
    block_swap_node = optional_inputs.get("block_swap")
    block_swap_params = _params(block_swap_node)
    legacy_quantization_params = _params(optional_inputs.get("quantization"))
    from arrietty.graph_optimization import resolve_block_swap_trainer_fields
    block_swap_fields = resolve_block_swap_trainer_fields(
        optimization_params,
        block_swap_params,
        has_block_swap_node=block_swap_node is not None,
    )
    trainer_payload: dict[str, Any] = {
        "backend": backend,
        "checkpoints_dir": checkpoints_dir,
        "model_variant": model_variant or "diffrhythm2",
        "device": str(runtime_params.get("device", model_params.get("device", "cuda"))),
        "precision": str(runtime_params.get("precision", model_params.get("precision", "bf16"))),
        "auto_download_checkpoints": bool(asset_params.get(
            "download_checkpoints", runtime_params.get("auto_download_checkpoints", True)
        )),
        "asset_offline_mode": bool(asset_params.get("offline_mode", False)),
        "batch_size": 1,
        "gradient_accumulation": 1,
        "epochs": 1,
        "learning_rate": 1e-4,
        "warmup_steps": 0,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "optimizer_type": "adamw",
        "scheduler_type": "cosine",
        "save_every": 0,
        "log_every": 1,
        "log_heavy_every": 1,
        "log_level": "info",
        "capture_system_stats": True,
        "sample_every_n_epochs": 0,
        "sample_subdir": "samples",
        "num_workers": 0,
        "gradient_checkpointing": bool(optimization_params.get("gradient_checkpointing", False)),
        "gradient_checkpointing_fail_if_unsupported": bool(optimization_params.get("fail_if_unsupported", True)),
        "offload_encoder": bool(optimization_params.get("offload_encoder", False)),
        "offload_encoder_fail_if_unsupported": bool(optimization_params.get("fail_if_unsupported", True)),
        "quantization_mode": str(optimization_params.get(
            "quantization_mode", legacy_quantization_params.get("mode", "none")
        ) or "none"),
        "quantize_frozen_only": bool(optimization_params.get(
            "quantize_frozen_only", legacy_quantization_params.get("frozen_only", True)
        )),
        "quantization_fail_if_unsupported": bool(optimization_params.get(
            "fail_if_unsupported", legacy_quantization_params.get("fail_if_unsupported", True)
        )),
        "phase_offload_mode": str(optimization_params.get("phase_offload_mode", "none") or "none"),
        "phase_offload_fail_if_unsupported": bool(optimization_params.get("fail_if_unsupported", True)),
        **block_swap_fields,
    }
    if vendor_repo:
        trainer_payload["vendor_repo"] = vendor_repo

    audio_output_raw = str(sink_params.get("audio_output", "eval")).strip() or "eval"
    output_policy = str(sink_params.get("output_policy") or "legacy_explicit").strip()
    if output_policy not in {"legacy_explicit", "run_relative"}:
        raise ConfigError(f"Unsupported eval.output_policy: {output_policy}")
    output_node = _resolve_optional_connected_node(
        sink_node["id"], target_port="workflow_output", definitions=definitions,
        accepted_roles={ROLE_OUTPUT_POLICY}, node_index=node_index, edges=normalized_edges,
    )
    connected_target = str(_params(output_node).get("output_dir", "") or "").strip()
    field_target = str(sink_params.get("workflow_output_dir", "") or "").strip()
    if output_node is not None and not connected_target:
        raise ConfigError("The connected Output Target requires output_dir.")

    def target_path(value: str) -> Path:
        path = Path(value).expanduser()
        if PureWindowsPath(value).drive and not path.is_absolute():
            raise ConfigError("The workflow output target is not a supported absolute path on this platform.")
        return (path if path.is_absolute() else project_root / path).resolve()

    if connected_target and field_target and target_path(connected_target) != target_path(field_target):
        raise ConfigError("The connected Output Target and Workflow Output Target field disagree.")
    selected_target = target_path(connected_target or field_target) if connected_target or field_target else None
    if output_policy == "run_relative" and selected_target is None:
        raise ConfigError("Run-relative output requires a workflow Output Target.")
    output_dir = selected_target if selected_target is not None else (Path(checkpoints_dir).parent / "eval-output")

    search_node = optional_inputs.get("search")
    search_params = _params(search_node)
    eval_payload: dict[str, Any] = {
        "adapter_path": adapter_path or None,
        "checkpoint_step": checkpoint_step,
        "prompt_id": str(prompt_params.get("prompt_id", "")),
        "lyrics": prompt_text_value(prompt_params.get("lyrics")),
        "style_prompt": prompt_text_value(prompt_params.get("style_prompt")),
        "reference_audio": prompt_reference_value(prompt_params.get("reference_audio")),
        "duration_seconds": float(prompt_params.get("duration_seconds", 30.0)),
        "seed": int(prompt_params.get("seed", 0)),
        "steps": int(prompt_params.get("steps", 16)),
        "cfg_strength": float(prompt_params.get("cfg_strength", 2.0)),
        "candidate_count": int(prompt_params.get("candidate_count", 1)),
        "compare_base": bool(sink_params.get("compare_base", live_inference)),
        "audio_output": audio_output_raw,
        "output_policy": output_policy,
    }
    if search_node is not None:
        eval_payload.update({
            "search_mode": str(search_params.get("search_mode", "sequential_best_of_n") or "none").strip(),
            "search_candidates": int(search_params.get("search_candidates", 4)),
            "search_total_nfe_budget": int(search_params.get("search_total_nfe_budget", 0)),
            "search_step_scale": float(search_params.get("search_step_scale", 0.35)),
            "search_proposal_mode": str(search_params.get("search_proposal_mode", "variance_preserving") or "variance_preserving").strip(),
            "search_verifier_fallback": bool(search_params.get("search_verifier_fallback", True)),
        })
    if suite_compilation is not None:
        eval_payload["prompt_suite"] = suite_compilation.suite.to_dict()

    backend_module = get_backend_module(backend)
    lora_payload: dict[str, Any] = {
        "rank": 64,
        "alpha": 128,
        "dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "attention_type": "both",
        "bias": "none",
    }
    lora_payload.update(dict(getattr(backend_module, "LORA_OVERRIDES", {})))
    targets = lora_payload.get("target_modules")
    if isinstance(targets, str):
        lora_payload["target_modules"] = [item.strip() for item in targets.split(",") if item.strip()]

    dataset_payload: dict[str, Any] = {}
    dataset_source = optional_inputs.get("dataset_source")
    if dataset_source is not None:
        dataset_payload = {
            key: value
            for key in ("manifest_csv", "dataset_json", "yue_jsonl", "audio_dir")
            if (value := _clean_optional(dataset_source, key)) is not None
        }

    payload: dict[str, Any] = {
        "project_name": project_name,
        "output_dir": str(output_dir),
        "run_mode": "generate",
        "dataset": dataset_payload,
        "trainer": trainer_payload,
        "lora": lora_payload,
        "eval": eval_payload,
        "quality": {
            "audio_minimum_seconds": float(quality.get("minimum_seconds", 0.25)),
            "audio_minimum_rms": float(quality.get("minimum_rms", 1e-5)),
            "audio_maximum_peak": float(quality.get("maximum_peak", 1.0)),
            "audio_fail_run": bool(quality.get("fail_run", True)),
            "audio_verifiable_mir_enabled": bool(quality.get("verifiable_mir_enabled", False)),
            "audio_target_lufs": float(quality.get("target_lufs", -14.0)),
            "audio_max_true_peak_dbtp": float(quality.get("max_true_peak_dbtp", -1.0)),
            "audio_min_phase_corr": float(quality.get("min_phase_corr", 0.0)),
            "audio_max_vocal_per": float(quality.get("max_vocal_per", 1.0)),
            "audio_vocal_per_provenance": str(quality.get("vocal_per_provenance", "asr_transcript") or "asr_transcript"),
            "adapter_minimum_bytes": int(adapter_quality.get("minimum_bytes", 1024)),
            "adapter_require_tensors": bool(adapter_quality.get("require_tensors", True)),
            "adapter_require_nonzero": bool(adapter_quality.get("require_nonzero", True)),
            "adapter_require_finite": bool(adapter_quality.get("require_finite", True)),
            "adapter_fail_run": bool(adapter_quality.get("fail_run", True)),
        },
    }
    if live_inference:
        backend_module.extend_compile_payload(
            payload,
            model_node=model_node,
            optional_inputs=optional_inputs,
            output_dir=output_dir,
        )
        # SA3 builds its section from scratch above. Leave unset values to the
        # config default, but preserve explicit zero for config validation.
        if backend == "stable_audio3":
            strength = sink_params.get("lora_strength")
            if strength is not None and strength != "":
                try:
                    strength = float(strength)
                except (TypeError, ValueError, OverflowError):
                    raise ConfigError("stable_audio3.lora_strength must be finite") from None
                if not math.isfinite(strength):
                    raise ConfigError("stable_audio3.lora_strength must be finite")
                payload["stable_audio3"]["lora_strength"] = strength
        # As in training graphs, the connected Assets node owns this policy.
        # A backend that only supports local assets can reject True explicitly;
        # it must not erase the control and compile the unchanged config.
        payload.setdefault("trainer", {})["auto_download_checkpoints"] = bool(
            asset_params.get("download_checkpoints", runtime_params.get("auto_download_checkpoints", True))
        )
        if (adapter_policy == "optional-base" and not has_stack and not payload["eval"].get("adapter_path")
                and not payload.get(backend, {}).get("adapter_path")):
            payload["eval"]["compare_base"] = False

    if suite_compilation is not None:
        eval_section = payload.get("eval")
        if not isinstance(eval_section, dict) or eval_section.get("prompt_suite") != suite_compilation.suite.to_dict():
            raise ConfigError("Backend compiler changed the selected PromptSuite.")

    if output_policy == "run_relative":
        # Backend-specific destinations must not silently override the new
        # run-owned destination. Template defaults are cleared explicitly;
        # a user-selected destination requires the legacy explicit policy.
        output_fields = backend_output_fields(backend)
        for node in node_index.values():
            params = _params(node)
            for key in sorted(output_fields):
                value = params.get(key)
                if value is not None and str(value).strip():
                    raise ConfigError(
                        f"{backend}.{key} is an explicit output destination; clear it for run-relative output "
                        "or select legacy_explicit."
                    )
        if output_fields:
            section = payload.setdefault(backend, {})
            if not isinstance(section, dict):
                raise ConfigError(f"Invalid {backend} configuration section")
            for key in sorted(output_fields):
                section[key] = None
        # An extension may populate eval.audio_output with a legacy absolute
        # destination. The sink owns this request under run-relative policy;
        # keep all other extension fields and legacy behavior unchanged.
        payload["eval"]["audio_output"] = audio_output_raw

    diagnostics = [] if suite_compilation is not None else prompt_control_diagnostics(
        backend=backend,
        node=prompt_node,
        definitions=definitions,
    )
    for edge in normalized_edges:
        if edge["target"] == sink_node["id"] and edge["target_port"] == "video":
            settings = payload["audio_midi"]
            if str(settings.get("source_video") or "").strip():
                raise ConfigError(f"{backend}: clear the explicit source video to use the connected input.")
            link = video_link(node_index[edge["source"]], sink_node)
            settings["source_video"] = link.output.path
    from arrietty.graph_optimization import optimization_skip_diagnostics, validate_optimization_requests

    # Backend hooks must not erase a connected explicit optimization request.
    for key in ("gradient_checkpointing", "offload_encoder"):
        if optimization_params.get(key, False):
            payload["trainer"][key] = True
            payload["trainer"][f"{key}_fail_if_unsupported"] = bool(optimization_params.get("fail_if_unsupported", True))
    payload.update(connected_music_policies(optional_inputs, payload))
    requested_trainer = dict(payload["trainer"])
    validate_optimization_requests(backend, "generate", optimization_params, payload)
    try:
        audio_settings = payload.get("music_captioning") or payload.get("audio_midi") or payload.get(backend, {})
        explicit_audio = audio_settings.get("source_audio") or (audio_settings.get("source_path") if backend == "rvc" else "")
        if deferred_audio_input and str(explicit_audio or "").strip():
            raise ConfigError(f"{backend}: clear the explicit source audio to use the connected audio input.")
        config = RunConfig.from_dict(payload, base_dir=project_root, validate=False)
        config.validate(deferred_audio_input=deferred_audio_input)
    except ConfigError as exc:
        message = unknown_reference_validation_message(diagnostics, exc)
        if message is not None:
            raise ConfigError(message) from None
        raise
    diagnostics.extend(optimization_skip_diagnostics(
        requested_trainer, config.trainer,
        optional_inputs.get("optimization") or optional_inputs.get("quantization") or optional_inputs.get("runtime"),
        block_swap_node=block_swap_node,
    ))
    if suite_compilation is not None:
        if config.eval.prompt_suite != suite_compilation.suite:
            raise ConfigError("Compiled config lost the selected PromptSuite.")
        selected_adapter = has_stack or any(path is not None for path in (
            config.eval.adapter_path, config.eval.ar_adapter_path, config.eval.nar_adapter_path,
        ))
        diagnostics.append(suite_preview_diagnostic(
            suite_compilation, backend=backend, node_id=suite_node["id"],
            checkpoint_count=1 if selected_adapter else None,
            compare_base=config.eval.compare_base, compare_base_once=config.eval.compare_base_once,
            legacy_seeds_per_prompt=config.eval.seeds_per_prompt,
            binding={
                "mode": "standalone", "sink_node_id": sink_node["id"],
                "output_node_id": output_node["id"] if output_node is not None else None,
                "checkpoint_node_id": checkpoint_node["id"] if live_inference else adapter_node["id"],
                "checkpoint_step": checkpoint_step, "plan_node_id": suite_node["id"],
            },
        ))
    execution = []
    if search_node is not None and config.eval.search_mode != "none":
        from arrietty.training.inference_search import resolve_equal_nfe_budget

        nfe_plan = resolve_equal_nfe_budget(
            baseline_steps=config.eval.steps,
            baseline_candidates=config.eval.candidate_count,
            search_candidates=config.eval.search_candidates,
            total_nfe_budget=config.eval.search_total_nfe_budget,
        )
        diagnostics.append({
            "kind": "inference_search_preview",
            "severity": "info",
            "node_id": search_node["id"],
            "message": (
                f"Sequential Inference Search ({config.eval.search_mode}) budgeted "
                f"{nfe_plan.total_nfe_budget} NFEs across {nfe_plan.search_candidates} candidates."
            ),
            "search_mode": config.eval.search_mode,
            "total_nfe_budget": nfe_plan.total_nfe_budget,
            "search_candidates": nfe_plan.search_candidates,
            "candidate_steps": list(nfe_plan.candidate_steps),
        })
    if sweep_node is not None:
        if output_policy != "run_relative":
            raise ConfigError("Parameter Sweep requires run-relative output and an Output Target.")
        if config.eval.candidate_count != 1:
            raise ConfigError("Parameter Sweep requires one candidate per child. Set Candidate Count to 1.")
        budget, points = sweep_grid(_params(sweep_node))
        children = _compile_sweep_children(
            payload, points, backend=backend, project_root=project_root, deferred_audio_input=deferred_audio_input,
        )
        execution.append(AudioStagePlan(sink_node["id"], children))
        diagnostics.append({
            "kind": "parameter_sweep_preview", "severity": "info", "node_id": sweep_node["id"],
            "message": f"Parameter Sweep will launch {len(children)} of {budget} allowed child runs.",
            "child_runs": len(children), "max_runs": budget,
            "requested_samples": len(children) * (2 if config.eval.compare_base else 1),
            "children": [{"id": child.id, "label": child.label, "values": child.values} for child in children],
        })
    normalized["edges"] = normalized_edges
    return CompiledGraph(
        graph=normalized,
        config=config,
        config_payload=config.to_dict(),
        yaml_text=dump_run_config(config),
        diagnostics=diagnostics,
        execution=execution,
    )


def _compile_sweep_children(
    payload: dict[str, Any], points: list[dict[str, int | float]], *, backend: str,
    project_root: Path, deferred_audio_input: bool,
) -> list[ChildRunPlan]:
    from arrietty.training.evaluation_grid_config import _ROUTE_FIELDS, _SECTION_FIELDS

    fields = _ROUTE_FIELDS.get(backend, frozenset())
    axis_fields = {"seed": "seed", "cfg_scale": "cfg_strength"}
    supported_axes = {
        "seed": backend in _SCALAR_SEED_BACKENDS,
        "cfg_scale": "cfg_strength" in fields or backend in _AUDIO_PROCESSOR_CFG,
        "lora_strength": backend == "stable_audio3",
    }
    for axis in points[0]:
        if not supported_axes[axis]:
            raise ConfigError(f"{backend} does not support the Parameter Sweep axis '{axis}'.")
    children = []
    for index, values in enumerate(points, start=1):
        child = deepcopy(payload)
        for axis, value in values.items():
            if axis == "lora_strength":
                if not child["eval"].get("adapter_path"):
                    raise ConfigError("LoRA strength sweep requires a selected adapter.")
                child.setdefault("stable_audio3", {})["lora_strength"] = value
                continue
            field = axis_fields[axis]
            child["eval"][field] = value
            section_field = _SECTION_FIELDS.get(backend, {}).get(field)
            if axis == "cfg_scale" and backend in _AUDIO_PROCESSOR_CFG:
                section_field = _AUDIO_PROCESSOR_CFG[backend]
            if section_field:
                section, key = section_field
                child.setdefault(section, {})[key] = value
        label = " · ".join(f"{axis}={value}" for axis, value in values.items())
        config = RunConfig.from_dict(child, base_dir=project_root, validate=False)
        config.validate(deferred_audio_input=deferred_audio_input)
        children.append(ChildRunPlan(f"sweep-{index:02d}", config, label, values))
    return children
