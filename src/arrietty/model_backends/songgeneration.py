from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import (
    runtime_profile_fields,
    songgeneration_description_fields,
    songgeneration_output_mode_fields,
    songgeneration_prompt_audio_fields,
)
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "songgeneration"
GRAPH_NAME = "SongGeneration"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.songgeneration", "train_songgeneration_lora"), "generate": ("native", "arrietty.training.songgeneration", "generate_songgeneration")}
MODEL_NODE_TYPE = "model_songgeneration"
TRAINER_NODE_TYPE = "trainer_songgeneration"
RUNTIME_NODE_TYPE = "runtime_songgeneration"
OUTPUT_SUFFIX = "node-songgeneration-v2"
CLIP_WINDOW_OVERRIDES = {"max_duration": 270}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"
LORA_OVERRIDES = {"rank": 32, "alpha": 64, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 40}
LOG_OVERRIDES = {"scalar_every": 5, "log_heavy_every": 25}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
OPTIMIZATION_OVERRIDES = {
    "quantization_mode": "int8",
    "quantize_frozen_only": True,
    "fail_if_unsupported": True,
}
PRECOMPUTE_OVERRIDES = {
    "vae_latents": True,
    "conditioning_embeddings": False,
    "cache_dir": "cache/precompute/songgeneration",
    "reuse": True,
    "rebuild": False,
    "offload_after_precompute": True,
    "fail_if_unsupported": True,
}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "songgeneration_descriptions",
    "songgeneration_prompt_audio",
    "songgeneration_output_mode",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="SongGeneration Model",
            description="LeVo / SongGeneration checkpoints and vendor workspace for arrietty-owned finetuning.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "songgeneration_v2_large",
                    "options": [
                        "songgeneration_base",
                        "songgeneration_base_new",
                        "songgeneration_base_full",
                        "songgeneration_large",
                        "songgeneration_v2_large",
                    ],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["songgeneration_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["songgeneration_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="SongGeneration Runtime Profile",
            description="Execution policy for arrietty-native SongGeneration finetuning and sampling.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=8, batch_size_default=1, grad_accum_default=8),
        ),
        "songgeneration_descriptions": policy_node_spec(
            node_type="songgeneration_descriptions",
            title="SongGeneration Descriptions",
            description="Column mapping and normalization policy for SongGeneration textual descriptions.",
            backend=BACKEND,
            role="prompt_policy",
            canvas_key="songgeneration_descriptions",
            output_key="prompt",
            output_label="prompt",
            output_kind="prompt",
            summary_fields=["description_column", "fallback_caption_column"],
            fields=songgeneration_description_fields(),
        ),
        "songgeneration_prompt_audio": policy_node_spec(
            node_type="songgeneration_prompt_audio",
            title="SongGeneration Prompt Audio",
            description="Prompt-audio and auto-style column mapping for SongGeneration training manifests.",
            backend=BACKEND,
            role="conditioning_policy",
            canvas_key="songgeneration_prompt_audio",
            output_key="conditioning",
            output_label="conditioning",
            output_kind="conditioning",
            summary_fields=["prompt_audio_column", "auto_prompt_column", "prompt_seconds"],
            fields=songgeneration_prompt_audio_fields(),
        ),
        "songgeneration_output_mode": policy_node_spec(
            node_type="songgeneration_output_mode",
            title="SongGeneration Output Mode",
            description="Evaluation-sampling mode for SongGeneration: mixed, vocal, bgm, or separated stems.",
            backend=BACKEND,
            role="generation_mode_policy",
            canvas_key="songgeneration_output_mode",
            output_key="mode",
            output_label="mode",
            output_kind="mode",
            summary_fields=["generate_type", "use_flash_attn"],
            fields=songgeneration_output_mode_fields(),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="SongGeneration Trainer",
            description="Arrietty-owned SongGeneration finetune sink. Feed it dataset, optimizer schedule, runtime profile, and SongGeneration prompt policies.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "mode", "label": "mode", "kind": "mode", "required": False, "allowed_source_roles": ["generation_mode_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["songgeneration_descriptions"], "prompt"),
        node_payload(definitions["songgeneration_prompt_audio"], "conditioning"),
        node_payload(definitions["songgeneration_output_mode"], "mode", {"use_flash_attn": False}),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "prompt", "source_port": "prompt", "target": "trainer", "target_port": "prompt"},
        {"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"},
        {"source": "mode", "source_port": "mode", "target": "trainer", "target_port": "mode"},
    ]


def build_inference_extra_nodes(
    definitions: dict[str, dict[str, Any]], _root: Path,
) -> list[dict[str, Any]]:
    # Prompt-audio columns describe manifest rows and have no meaning for a
    # single inference request. Keep only the effective output-mode control.
    return [node_payload(definitions["songgeneration_output_mode"], "mode", {"use_flash_attn": False})]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "mode", "source_port": "mode", "target": "inference", "target_port": "mode"}]


def _param(optional_inputs: dict[str, dict[str, Any] | None], key: str, *ports: str, default: Any) -> Any:
    for port in ports:
        node = optional_inputs.get(port)
        params = _params(node)
        if key in params:
            return params[key]
    return default


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    trainer = payload.setdefault("trainer", {})
    trainer["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["songgeneration"] = {
        "description_column": str(_param(optional_inputs, "description_column", "prompt", default="descriptions") or "descriptions"),
        "fallback_caption_column": str(_param(optional_inputs, "fallback_caption_column", "prompt", default="caption") or "caption"),
        "normalize_case": bool(_param(optional_inputs, "normalize_case", "prompt", default=True)),
        "prompt_audio_column": str(_param(optional_inputs, "prompt_audio_column", "conditioning", default="prompt_audio_path") or "prompt_audio_path"),
        "auto_prompt_column": str(_param(optional_inputs, "auto_prompt_column", "conditioning", default="auto_prompt_audio_type") or "auto_prompt_audio_type"),
        "prompt_seconds": float(_param(optional_inputs, "prompt_seconds", "conditioning", default=10.0)),
        "generate_type": str(_param(optional_inputs, "generate_type", "mode", default="mixed") or "mixed"),
        "use_flash_attn": bool(_param(optional_inputs, "use_flash_attn", "mode", default=False)),
        "low_mem": bool(_param(optional_inputs, "low_mem", "mode", default=False)),
        "sample_dir": str(output_dir / "samples"),
    }
