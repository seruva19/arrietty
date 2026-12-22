from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import shao_sampling_fields, shao_tags_fields, runtime_profile_fields
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "shao"
GRAPH_NAME = "Shao"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.shao", "train_shao_lora"), "generate": ("native", "arrietty.training.shao_generate", "generate_shao")}
MODEL_NODE_TYPE = "model_shao"
TRAINER_NODE_TYPE = "trainer_shao"
RUNTIME_NODE_TYPE = "runtime_shao"
OUTPUT_SUFFIX = "node-shao-v1"
CLIP_WINDOW_OVERRIDES = {"max_duration": 18}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 20}
LOG_OVERRIDES = {"scalar_every": 2, "log_heavy_every": 10}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "shao_tags",
    "shao_sampling",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="Shao Model",
            description="Shao backbone auto-converted from Megatron to HF Llama, with DAC codec.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "shao_v1",
                    "options": ["shao_v1"],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["shao_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["shao_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="Shao Runtime Profile",
            description="Execution policy for Shao LoRA training and generation.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "shao_tags": policy_node_spec(
            node_type="shao_tags",
            title="Shao Tags",
            description="Tags/caption column mapping for Shao instrumental prompt construction.",
            backend=BACKEND,
            role="tags_policy",
            canvas_key="shao_tags",
            output_key="tags",
            output_label="tags",
            output_kind="tags",
            summary_fields=["tags_column", "caption_column"],
            fields=shao_tags_fields(),
        ),
        "shao_sampling": policy_node_spec(
            node_type="shao_sampling",
            title="Shao Sampling",
            description="Sampling controls for Shao generation (temperature, top-k, audio length).",
            backend=BACKEND,
            role="sampler_policy",
            canvas_key="shao_sampling",
            output_key="sampler",
            output_label="sampler",
            output_kind="sampler",
            summary_fields=["temperature", "topk", "max_audio_seconds"],
            fields=shao_sampling_fields(),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="Shao Trainer",
            description="Arrietty-owned Shao backend sink for DAC-token LoRA training and generation.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "tags", "label": "tags", "kind": "tags", "required": False, "allowed_source_roles": ["tags_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["shao_tags"], "tags"),
        node_payload(definitions["shao_sampling"], "sampler"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "tags", "source_port": "tags", "target": "trainer", "target_port": "tags"},
        {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
    ]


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
    payload["shao"] = {
        "tags_column": str(_param(optional_inputs, "tags_column", "tags", default="tags") or "tags"),
        "caption_column": str(_param(optional_inputs, "caption_column", "tags", default="caption") or "caption"),
        "temperature": float(_param(optional_inputs, "temperature", "sampler", default=1.0)),
        "topk": int(_param(optional_inputs, "topk", "sampler", default=50)),
        "max_audio_seconds": float(_param(optional_inputs, "max_audio_seconds", "sampler", default=18.0)),
        "sample_dir": str(output_dir / "samples"),
    }
