from __future__ import annotations

from typing import Any

from arrietty.backend_model_cards import backend_comparison_title
from arrietty.graph_layout import DEFAULT_NODE_POSITIONS, POLICY_FALLBACK
from arrietty.optimization_defaults import gradient_checkpointing_default
from arrietty.runtime_capabilities import runtime_fields_for_backend


def model_node_spec(
    *,
    node_type: str,
    title: str,
    description: str,
    backend: str,
    canvas_key: str,
    summary_fields: list[str],
    fields: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "type": node_type,
        "title": title,
        "category": "model",
        "description": description,
        "role": "model_source",
        "backend": backend,
        "singleton": False,
        # A backend that declares no position gets the policy ladder rather than a crash.
        "canvas": DEFAULT_NODE_POSITIONS.get(canvas_key, POLICY_FALLBACK),
        "inputs": [],
        "outputs": [{"key": "model", "label": "model", "kind": "model"}],
        "summary_fields": summary_fields,
        "fields": fields,
    }


def asset_node_spec(*, backend: str, graph_name: str, download_default: bool = True) -> dict[str, Any]:
    """Return the explicit source/checkpoint provisioning node for a backend."""
    node_type = f"assets_{backend}"
    return {
        "type": node_type,
        "title": f"{graph_name} Assets",
        "category": "model",
        "description": "Download the model checkpoints and runtime assets a run needs; backend source ships with the repository.",
        "role": "asset_provisioner",
        "backend": backend,
        "singleton": False,
        "canvas": DEFAULT_NODE_POSITIONS.get(node_type, {"x": 620, "y": 340}),
        "inputs": [],
        "outputs": [{"key": "assets", "label": "ready assets", "kind": "model_assets"}],
        "summary_fields": ["download_checkpoints"],
        "fields": [
            {
                "key": "download_checkpoints",
                "label": "Model Checkpoints",
                "kind": "boolean",
                "section": "Automatic provisioning",
                "default": download_default,
                "help": "Download all published model assets required by the selected variant before launch.",
            },
            {
                "key": "offline_mode",
                "label": "Offline Mode",
                "kind": "boolean",
                "section": "Network",
                "default": False,
                "help": "Never access the network; fail preflight with an exact list of missing assets.",
            },
        ],
    }


def runtime_node_spec(
    *,
    node_type: str,
    title: str,
    description: str,
    backend: str,
    canvas_key: str,
    fields: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "type": node_type,
        "title": title,
        "category": "execution",
        "description": description,
        "role": "runtime_policy",
        "backend": backend,
        "singleton": False,
        # A backend that declares no position gets the policy ladder rather than a crash.
        "canvas": DEFAULT_NODE_POSITIONS.get(canvas_key, POLICY_FALLBACK),
        "inputs": [],
        "outputs": [{"key": "runtime", "label": "runtime", "kind": "runtime"}],
        "summary_fields": ["device", "batch_size", "epochs"],
        "fields": [
            {**field, "default": False}
            if field.get("key") == "gradient_checkpointing" and not gradient_checkpointing_default(backend)
            else field
            for field in runtime_fields_for_backend(backend, fields)
        ],
    }


def policy_node_spec(
    *,
    node_type: str,
    title: str,
    description: str,
    backend: str,
    role: str,
    canvas_key: str,
    output_key: str,
    output_label: str,
    output_kind: str,
    summary_fields: list[str],
    fields: list[dict[str, Any]],
    ui_hidden: bool = False,
) -> dict[str, Any]:
    return {
        "type": node_type,
        "title": title,
        "category": "execution",
        "description": description,
        "role": role,
        "backend": backend,
        "singleton": False,
        "ui_hidden": ui_hidden,
        # A backend that declares no position gets the policy ladder rather than a crash.
        "canvas": DEFAULT_NODE_POSITIONS.get(canvas_key, POLICY_FALLBACK),
        "inputs": [],
        "outputs": [{"key": output_key, "label": output_label, "kind": output_kind}],
        "summary_fields": summary_fields,
        "fields": fields,
    }


def trainer_node_spec(
    *,
    node_type: str,
    title: str,
    description: str,
    backend: str,
    canvas_key: str,
    runtime_stage: list[str],
    extra_inputs: list[dict[str, Any]],
    include_dataset: bool = True,
) -> dict[str, Any]:
    return {
        "type": node_type,
        "title": title,
        "category": "execution",
        "description": description,
        "role": "training_sink",
        "backend": backend,
        "singleton": True,
        # A backend that declares no position gets the policy ladder rather than a crash.
        "canvas": DEFAULT_NODE_POSITIONS.get(canvas_key, POLICY_FALLBACK),
        "inputs": [
            *([{"key": "dataset", "label": "dataset", "kind": "dataset", "allowed_source_roles": ["dataset_finalizer"]}]
              if include_dataset else []),
            {"key": "scheduler", "label": "scheduler", "kind": "scheduler", "allowed_source_roles": ["scheduler_policy"]},
            {"key": "runtime", "label": "runtime", "kind": "runtime", "allowed_source_roles": runtime_stage + ["logging_policy"]},
            {"key": "checkpointing", "label": "checkpointing", "kind": "checkpointing", "allowed_source_roles": ["checkpoint_policy"]},
            {"key": "quantization", "label": "frozen quantization", "kind": "quantization", "required": False, "allowed_source_roles": ["quantization_policy"]},
            {"key": "optimization", "label": "model optimization", "kind": "optimization", "required": False, "allowed_source_roles": ["optimization_policy"]},
            {"key": "block_swap", "label": "block swap", "kind": "block_swap_policy", "required": False, "allowed_source_roles": ["block_swap_policy"]},
            {"key": "precompute_cache", "label": "precompute cache", "kind": "precompute_cache", "required": False, "allowed_source_roles": ["cache_policy"]},
            *extra_inputs,
        ],
        "outputs": [
            {"key": "artifacts", "label": "artifacts", "kind": "artifacts", "multi": True},
            {"key": "samples", "label": "samples", "kind": "samples", "multi": True},
            {"key": "metrics", "label": "metrics", "kind": "metrics_stream", "multi": True},
        ],
        "summary_fields": [],
        "fields": [],
    }


def inference_node_spec(
    *,
    node_type: str,
    title: str,
    description: str,
    backend: str,
    extra_inputs: list[dict[str, Any]],
    capabilities: list[str] | None = None,
    symbolic_output: bool = False,
    no_generation_prompt: bool = False,
) -> dict[str, Any]:
    from arrietty.graph_execution import AUDIO_INPUT_BACKENDS
    from arrietty.configs.audio_midi import (
        MIDI_INPUT, MIDI_OUTPUT, OPEN_GENERATION_VARIANTS, REPRESENTATION, STEMS, VIDEO_INPUT, VOCAL_VARIANTS,
    )
    from arrietty.configs.music_captioning import MODELS as CAPTION_MODELS

    ignored_training_ports = {"dataset", "scheduler", "checkpointing"}
    inference_inputs = [
        port
        for port in extra_inputs
        if str(port.get("key", "")) not in ignored_training_ports | {"runtime"}
        and not bool(port.get("training_only"))
    ]
    comparison_title = backend_comparison_title(backend)
    comparison_model = {
        "Base vs LoRA": "trained-LoRA",
        "Base vs Conditioning Preset": "conditioning preset",
    }.get(comparison_title, "fine-tuned model")
    inference_description = (
        f"Generate matched base-model and {comparison_model} ABC notation."
        if symbolic_output else
        f"Compare processed base-model and {comparison_model} audio for in-workflow listening."
        if no_generation_prompt else
        f"Generate matched base-model and {comparison_model} audio for in-workflow listening."
    )
    return {
        "type": node_type,
        "title": title.replace("Live Inference", f"{comparison_title} Comparison"),
        "category": "evaluation",
        "description": description + " " + inference_description,
        "role": "inference_sink",
        "backend": backend,
        "capabilities": list(capabilities or []),
        "singleton": True,
        "canvas": DEFAULT_NODE_POSITIONS.get("evaluation_run", {"x": 1240, "y": 430}),
        "inputs": [
            {
                "key": "dataset_source",
                "label": "dataset source",
                "kind": "dataset_source",
                "required": False,
                "allowed_source_roles": ["dataset_source_origin", "dataset_source_transform"],
            },
            {
                "key": "model",
                "label": "model",
                "kind": "model",
                "allowed_source_roles": ["model_source"],
                "allowed_source_backends": [backend],
            },
            {
                "key": "checkpoints",
                "label": "checkpoint stack",
                "kind": "checkpoint_collection",
                "allowed_source_roles": ["checkpoint_collection", "adapter_quality_policy"],
            },
            {
                "key": "workflow_output",
                "label": "output target",
                "kind": "artifact_collection",
                "required": False,
                "allowed_source_roles": ["output_policy"],
            },
            *([] if symbolic_output or no_generation_prompt else [{
                "key": "generation",
                "label": "generation prompt",
                "kind": "eval_prompt",
                "allowed_source_roles": ["eval_prompt"],
            }]),
            {
                "key": "prompt_suite",
                "label": "prompt suite",
                "kind": "sample_plan",
                "required": False,
                "allowed_source_types": ["prompt_suite"],
                "allowed_source_roles": ["sample_plan"],
            },
            {
                "key": "runtime",
                "label": "runtime",
                "kind": "runtime",
                "required": False,
                "allowed_source_roles": ["runtime_policy", "runtime_modifier"],
                "allowed_source_backends": [backend],
            },
            {
                "key": "block_swap",
                "label": "block swap",
                "kind": "block_swap_policy",
                "required": False,
                "allowed_source_roles": ["block_swap_policy"],
            },
            *([] if symbolic_output or no_generation_prompt else [
                {"key": "sweep", "label": "parameter sweep", "kind": "sample_plan", "required": False,
                 "allowed_source_types": ["parameter_sweep"]},
                {"key": "search", "label": "inference search", "kind": "inference_search_policy", "required": False,
                 "allowed_source_roles": ["inference_search_policy"]},
            ]),
            *([{"key": "audio", "label": "audio input", "kind": "audio", "required": False}]
              if backend in AUDIO_INPUT_BACKENDS else []),
            *([{"key": "midi", "label": "MIDI input", "kind": "midi", "required": False}]
              if backend in MIDI_INPUT else []),
            *([{"key": "video", "label": "video", "kind": "video", "required": False,
                "allowed_source_types": ["video_source"]}] if backend in VIDEO_INPUT else []),
            *([{"key": "annotation", "label": "caption, lyrics and manifest", "kind": "music_annotation",
                "required": False, "allowed_source_roles": ["inference_sink", "evaluation_sink"]
                if backend in CAPTION_MODELS else ["inference_sink"]}]
              if not no_generation_prompt or backend in OPEN_GENERATION_VARIANTS.keys() | VOCAL_VARIANTS.keys()
              | CAPTION_MODELS.keys() else []),
            *inference_inputs,
        ],
        "outputs": [
            {"key": "samples", "label": "samples", "kind": "sample_collection", "multi": True},
            {"key": "metrics", "label": "metrics", "kind": "metrics_stream", "multi": True},
            *([] if symbolic_output or backend in MIDI_OUTPUT | REPRESENTATION else [{"key": "audio", "label": "audio output", "kind": "audio"}]),
            *([{"key": "midi", "label": "MIDI output", "kind": "midi"}] if backend in MIDI_OUTPUT else []),
            *([{"key": "annotation", "label": "caption, lyrics and manifest", "kind": "music_annotation"}]
              if backend in CAPTION_MODELS else []),
            *[{"key": stem, "label": stem, "kind": "audio"} for stem in STEMS.get(backend, ())],
        ],
        "summary_fields": ["compare_base", "audio_output"],
        "fields": [
            *([] if symbolic_output else [
                {"key": "audio_output_sample_rate", "label": "Output sample rate (Hz)", "kind": "integer", "default": 0,
                 "help": "Audio link contract. Use 0 to inspect the produced WAV at runtime."},
                {"key": "audio_output_channels", "label": "Output channels", "kind": "integer", "default": 0},
            ]),
            *([
                {"key": "audio_input_sample_rate", "label": "Input sample rate (Hz)", "kind": "integer", "default": 0,
                 "help": "Required WAV sample rate for an audio link. Use 0 to accept the producer rate."},
                {"key": "audio_input_channels", "label": "Input channels", "kind": "integer", "default": 0},
            ] if backend in AUDIO_INPUT_BACKENDS else []),
            {
                "key": "compare_base",
                "label": f"Compare {comparison_title}",
                "kind": "boolean",
                "section": "Comparison",
                "default": True,
                "help": (
                    f"Compare the same source and reference WAV under base and {comparison_model} effects."
                    if no_generation_prompt else
                    f"Generate matched base-model and {comparison_model} samples with the same prompt and seed."
                ),
            },
            *([{
                "key": "lora_strength",
                "label": "LoRA Strength",
                "kind": "number",
                "section": "Comparison",
                "default": 1.0,
                "help": (
                    "Set the loaded LoRA adapter strength: 0 disables it and 1 is the default. "
                    "This is separate from classifier-free guidance (CFG)."
                ),
            }] if backend == "stable_audio3" else []),
            {
                "key": "audio_output",
                "label": "ABC Output Subdir" if symbolic_output else "Audio Output Subdir",
                "kind": "string",
                "section": "Output",
                "default": "inference",
                "help": "Run-relative destinations are beneath this run's samples directory; legacy destinations retain their explicit meaning.",
            },
            {"key": "output_policy", "label": "Output Policy", "kind": "select", "section": "Output", "default": "legacy_explicit", "options": ["legacy_explicit", "run_relative"]},
            {"key": "workflow_output_dir", "label": "Workflow Output Target", "kind": "path", "section": "Output", "default": "", "help": "Use the same directory as an Output Target, or connect an Output Target to the output target input. Required for run-relative output."},
        ],
    }
