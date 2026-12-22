from __future__ import annotations

from pathlib import Path
from typing import Any
from arrietty.checkpoint_catalog import VARIANT_REPOS

from arrietty.graph_node_fields import (
    acestep_recipe_fields,
    acestep_runtime_fields,
    acestep_timestep_fields,
)
from arrietty.model_backends.template_helpers import node_payload
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)


BACKEND = "acestep"
GRAPH_NAME = "ACE-Step"
RUNTIME_CONTRACT = {"train": ("managed", "arrietty.training.acestep", "execute_acestep_training"), "generate": ("subprocess", "arrietty.acestep_runner", "build_acestep_generate_commands")}
MODEL_NODE_TYPE = "model_acestep"
TRAINER_NODE_TYPE = "trainer_acestep"
RUNTIME_NODE_TYPE = "runtime_acestep"
OUTPUT_SUFFIX = "node-acestep-xl"
CLIP_WINDOW_OVERRIDES = {"max_duration": 240}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj"
LORA_OVERRIDES = {"rank": 64, "alpha": 128, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 100}
LOG_OVERRIDES = {"scalar_every": 10, "log_heavy_every": 50}
CHECKPOINT_OVERRIDES = {"save_every": 10}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 10, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "acestep_recipe",
    "acestep_guidance",
    "acestep_timestep",
    "acestep_dataloader",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="ACE-Step Model",
            description="ACE-Step checkpoint and vendor source selection.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "xl_base",
                    "options": list(VARIANT_REPOS),
                },
                {
                    "key": "base_model",
                    "label": "Base Model",
                    "kind": "string",
                    "section": "Model",
                    "default": "xl_base",
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["acestep_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["ace_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="ACE-Step Runtime Profile",
            description="Execution policy for ACE-Step: device, precision, loop sizing, workers, and download behavior.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=acestep_runtime_fields(),
        ),
        "acestep_recipe": policy_node_spec(
            node_type="acestep_recipe",
            title="ACE-Step Recipe",
            description="ACE-Step-specific recipe knobs that are not generic execution policy.",
            backend=BACKEND,
            role="backend_recipe",
            canvas_key="acestep_recipe",
            output_key="recipe",
            output_label="recipe",
            output_kind="recipe",
            summary_fields=["cfg_ratio", "dataset_json"],
            fields=acestep_recipe_fields(),
            ui_hidden=True,
        ),
        "acestep_guidance": policy_node_spec(
            node_type="acestep_guidance",
            title="ACE-Step Guidance",
            description="ACE-Step guidance ratio kept separate from the rest of runtime policy.",
            backend=BACKEND,
            role="guidance_policy",
            canvas_key="acestep_guidance",
            output_key="guidance",
            output_label="guidance",
            output_kind="guidance",
            summary_fields=["cfg_ratio"],
            fields=[{"key": "cfg_ratio", "label": "CFG Ratio", "kind": "number", "section": "Guidance", "default": 0.15}],
        ),
        "acestep_timestep": policy_node_spec(
            node_type="acestep_timestep",
            title="ACE-Step Timestep",
            description="ACE-Step timestep schedule controls surfaced from the upstream training CLI.",
            backend=BACKEND,
            role="timestep_policy",
            canvas_key="acestep_timestep",
            output_key="timestep",
            output_label="timestep",
            output_kind="timestep",
            summary_fields=["shift", "num_inference_steps"],
            fields=acestep_timestep_fields(),
        ),
        "acestep_dataloader": policy_node_spec(
            node_type="acestep_dataloader",
            title="ACE-Step DataLoader",
            description="Upstream worker transfer, prefetch, and worker-lifetime policy.",
            backend=BACKEND,
            role="data_policy",
            canvas_key="acestep_dataloader",
            output_key="dataloader",
            output_label="dataloader",
            output_kind="dataloader_policy",
            summary_fields=["pin_memory", "prefetch_factor", "persistent_workers"],
            fields=[
                {"key": "pin_memory", "label": "Pin Memory", "kind": "boolean", "section": "Transfer", "default": True},
                {"key": "prefetch_factor", "label": "Prefetch Factor", "kind": "number", "section": "Workers", "default": 2, "min": 0, "step": 1},
                {"key": "persistent_workers", "label": "Persistent Workers", "kind": "boolean", "section": "Workers", "default": True},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="ACE-Step Trainer",
            description="Final ACE-Step trainer sink. Feed it the prepared dataset, optimizer schedule, runtime profile, and run services.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "recipe", "label": "recipe", "kind": "recipe", "required": False, "allowed_source_roles": ["backend_recipe"], "allowed_source_backends": [BACKEND]},
                {"key": "guidance", "label": "guidance", "kind": "guidance", "required": False, "allowed_source_roles": ["guidance_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "timestep", "label": "timestep", "kind": "timestep", "required": False, "allowed_source_roles": ["timestep_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "dataloader", "label": "dataloader", "kind": "dataloader_policy", "required": False, "training_only": True, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["acestep_guidance"], "guidance", {"cfg_ratio": 0.15}),
        node_payload(definitions["acestep_timestep"], "timestep", {"shift": 3.0, "num_inference_steps": 8}),
        node_payload(definitions["acestep_dataloader"], "dataloader"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "guidance", "source_port": "guidance", "target": "trainer", "target_port": "guidance"},
        {"source": "timestep", "source_port": "timestep", "target": "trainer", "target_port": "timestep"},
        {"source": "dataloader", "source_port": "dataloader", "target": "trainer", "target_port": "dataloader"},
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["acestep_guidance"], "guidance", {"cfg_ratio": 0.15}),
        node_payload(definitions["acestep_timestep"], "timestep", {"shift": 3.0, "num_inference_steps": 8}),
    ]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "guidance", "source_port": "guidance", "target": "inference", "target_port": "guidance"},
        {"source": "timestep", "source_port": "timestep", "target": "inference", "target_port": "timestep"},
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
    dataset = payload.setdefault("dataset", {})
    dataset["dataset_json"] = str(_param(optional_inputs, "dataset_json", "recipe", default="") or dataset.get("dataset_json") or (output_dir / "dataset.json"))
    dataset["tensor_dir"] = str(dataset.get("tensor_dir") or (output_dir / "tensors"))

    trainer = payload.setdefault("trainer", {})
    trainer["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    trainer["base_model"] = str(_params(model_node).get("base_model", trainer.get("model_variant", "")) or trainer.get("model_variant", ""))
    trainer["cfg_ratio"] = float(_param(optional_inputs, "cfg_ratio", "guidance", "recipe", default=trainer.get("cfg_ratio", 0.15)))

    payload["acestep"] = {
        "shift": float(_param(optional_inputs, "shift", "timestep", default=3.0)),
        "num_inference_steps": int(_param(optional_inputs, "num_inference_steps", "timestep", default=8)),
        "pin_memory": bool(_param(optional_inputs, "pin_memory", "dataloader", default=True)),
        "prefetch_factor": int(_param(optional_inputs, "prefetch_factor", "dataloader", default=2)),
        "persistent_workers": bool(_param(optional_inputs, "persistent_workers", "dataloader", default=True)),
    }
