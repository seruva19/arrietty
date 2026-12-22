from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import (
    runtime_profile_fields,
    stable_audio3_dataset_fields,
    stable_audio3_lora_fields,
    stable_audio3_prompt_fields,
)
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param, split_list as _split_list
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "stable_audio3"
GRAPH_NAME = "Stable Audio 3"
RUNTIME_CONTRACT = {"train": ("managed", "arrietty.training.stable_audio3", "execute_stable_audio3_training"), "generate": ("subprocess", "arrietty.training.stable_audio3", "build_stable_audio3_generate_commands")}
MODEL_NODE_TYPE = "model_stable_audio3"
TRAINER_NODE_TYPE = "trainer_stable_audio3"
RUNTIME_NODE_TYPE = "runtime_stable_audio3"
OUTPUT_SUFFIX = "node-stable-audio-3"
CLIP_WINDOW_OVERRIDES = {"max_duration": 120}
# Module-name substrings matched by the vendor train_lora.py --include filter. Must be a
# LIST (the command builder splats target_modules into --include; a bare string would splat
# into individual characters). These are SA3's attention projections (models/transformer.py).
ADAPTER_TARGETS = ["to_q", "to_kv", "to_qkv", "to_out"]
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 0}
OPTIMIZER_HIDDEN_FIELDS = ["weight_decay"]
SCHEDULER_HIDDEN_FIELDS = ["scheduler_type", "warmup_steps"]
LOG_OVERRIDES = {"scalar_every": 25, "log_heavy_every": 100}
CHECKPOINT_OVERRIDES = {"save_every": 500}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "stable_audio3_prompt",
    "stable_audio3_lora",
    "stable_audio3_dataset",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="Stable Audio 3 Model",
            description="Stable Audio 3 base checkpoint and vendor workspace for upstream LoRA fine-tuning.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "medium-base",
                    "options": ["small-music-base", "small-sfx-base", "medium-base"],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["stable_audio3_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["stable_audio3_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="Stable Audio 3 Runtime Profile",
            description="Execution policy for upstream Stable Audio 3 LoRA training.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=1, grad_accum_default=1, auto_download_default=True),
        ),
        "stable_audio3_prompt": policy_node_spec(
            node_type="stable_audio3_prompt",
            title="Stable Audio 3 Prompt",
            description="Manifest column mapping for Stable Audio 3 text prompts.",
            backend=BACKEND,
            role="prompt_policy",
            canvas_key="stable_audio3_prompt",
            output_key="prompt",
            output_label="prompt",
            output_kind="prompt",
            summary_fields=["prompt_column", "fallback_prompt_column"],
            fields=stable_audio3_prompt_fields(),
        ),
        "stable_audio3_lora": policy_node_spec(
            node_type="stable_audio3_lora",
            title="Stable Audio 3 LoRA",
            description="Adapter type, precision, layer exclusions, and step budget for upstream train_lora.py.",
            backend=BACKEND,
            role="lora_policy",
            canvas_key="stable_audio3_lora",
            output_key="lora_policy",
            output_label="lora policy",
            output_kind="lora_policy",
            summary_fields=["adapter_type", "steps", "base_precision"],
            fields=stable_audio3_lora_fields(),
        ),
        "stable_audio3_dataset": policy_node_spec(
            node_type="stable_audio3_dataset",
            title="Stable Audio 3 Dataset",
            description="Materialization and logger policy for the upstream audio-plus-text dataset folder.",
            backend=BACKEND,
            role="preprocess_policy",
            canvas_key="stable_audio3_dataset",
            output_key="preprocess",
            output_label="preprocess",
            output_kind="preprocess",
            summary_fields=["materialize_mode", "logger"],
            fields=stable_audio3_dataset_fields(),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="Stable Audio 3 Trainer",
            description="Stable Audio 3 LoRA trainer sink. Uses upstream train_lora.py after manifest materialization.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "lora_policy", "label": "lora policy", "kind": "lora_policy", "required": False, "allowed_source_roles": ["lora_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "preprocess", "label": "preprocess", "kind": "preprocess", "required": False, "allowed_source_roles": ["preprocess_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["stable_audio3_prompt"], "prompt"),
        node_payload(definitions["stable_audio3_lora"], "sa3-lora"),
        node_payload(definitions["stable_audio3_dataset"], "sa3-dataset"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "prompt", "source_port": "prompt", "target": "trainer", "target_port": "prompt"},
        {"source": "sa3-lora", "source_port": "lora_policy", "target": "trainer", "target_port": "lora_policy"},
        {"source": "sa3-dataset", "source_port": "preprocess", "target": "trainer", "target_port": "preprocess"},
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
    payload["stable_audio3"] = {
        "prompt_column": str(_param(optional_inputs, "prompt_column", "prompt", default="caption") or "caption"),
        "fallback_prompt_column": str(_param(optional_inputs, "fallback_prompt_column", "prompt", default="title") or "title"),
        "normalize_case": bool(_param(optional_inputs, "normalize_case", "prompt", default=False)),
        "adapter_type": str(_param(optional_inputs, "adapter_type", "lora_policy", default="dora-rows") or "dora-rows"),
        "base_precision": str(_param(optional_inputs, "base_precision", "lora_policy", default="bf16") or "bf16"),
        "steps": int(_param(optional_inputs, "steps", "lora_policy", default=1000)),
        "demo_every": int(_param(optional_inputs, "demo_every", "lora_policy", default=500)),
        "seed": int(_param(optional_inputs, "seed", "lora_policy", default=42)),
        "exclude_modules": _split_list(_param(optional_inputs, "exclude_modules", "lora_policy", default="seconds_total")),
        "svd_bases_path": str(_param(optional_inputs, "svd_bases_path", "lora_policy", default="") or ""),
        "materialize_mode": str(_param(optional_inputs, "materialize_mode", "preprocess", default="symlink") or "symlink"),
        "logger": str(_param(optional_inputs, "logger", "preprocess", default="csv") or "csv"),
        "sample_dir": str(output_dir / "samples"),
    }
