from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload
from arrietty.graph_node_fields import runtime_profile_fields


BACKEND = "funmusic"
GRAPH_NAME = "FunMusic"
RUNTIME_CONTRACT = {"train": ("managed", "arrietty.training.funmusic", "execute_funmusic_training"), "generate": ("subprocess", "arrietty.training.funmusic", "build_funmusic_generate_commands")}
MODEL_NODE_TYPE = "model_funmusic"
TRAINER_NODE_TYPE = "trainer_funmusic"
RUNTIME_NODE_TYPE = "runtime_funmusic"
OUTPUT_SUFFIX = "node-funmusic-lora"
CLIP_WINDOW_OVERRIDES = {"max_duration": 240}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.1, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 500}
OPTIMIZER_HIDDEN_FIELDS = ["weight_decay"]
SCHEDULER_HIDDEN_FIELDS = ["scheduler_type"]
LOG_OVERRIDES = {"scalar_every": 10, "log_heavy_every": 100}
CHECKPOINT_OVERRIDES = {"save_every": 500}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "funmusic_data", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    project_root = Path(defaults["dataset_manifest"]).parents[1]
    vendor_default = str((project_root / "vendor" / "FunMusic").resolve())
    checkpoints_default = str((project_root / "checkpoints" / "funmusic").resolve())
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="FunMusic Model",
            description="FunAudioLLM FunMusic (InspireMusic) LLM checkpoint and source workspace.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": "InspireMusic-1.5B", "options": ["InspireMusic-Base", "InspireMusic-Base-24kHz", "InspireMusic-1.5B", "InspireMusic-1.5B-24kHz", "InspireMusic-1.5B-Long"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": checkpoints_default},
                {"key": "vendor_repo", "label": "Vendor Repo", "kind": "path", "section": "Paths", "default": vendor_default},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="FunMusic Runtime Profile",
            description="Distributed runtime settings for the official FunMusic LLM LoRA trainer.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=_runtime_fields(),
        ),
        "funmusic_data": policy_node_spec(
            node_type="funmusic_data",
            title="FunMusic Packed Data",
            description="Maps manifest rows to FunMusic parquet shards produced by its tokenizer preprocessing pipeline.",
            backend=BACKEND,
            role="data_policy",
            canvas_key="funmusic_data",
            output_key="data",
            output_label="packed data",
            output_kind="data_policy",
            summary_fields=["parquet_column", "validation_split"],
            fields=[
                {"key": "parquet_column", "label": "Parquet Path Column", "kind": "string", "section": "Dataset", "default": "funmusic_parquet"},
                {"key": "split_column", "label": "Split Column", "kind": "string", "section": "Dataset", "default": "split"},
                {"key": "validation_split", "label": "Validation Split", "kind": "string", "section": "Dataset", "default": "validation"},
                {"key": "prefetch", "label": "Prefetch", "kind": "number", "section": "Runtime", "default": 100},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="FunMusic LoRA Trainer",
            description="Official FunMusic LLM trainer with its PEFT LoRA path enabled.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "packed data", "kind": "data_policy", "required": False, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "distributed", "label": "distributed runtime", "kind": "distributed_runtime", "required": False, "training_only": True, "allowed_source_roles": ["runtime_modifier"]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["funmusic_data"], "funmusic-data"),
        node_payload(definitions["distributed_runtime"], "distributed-runtime"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "funmusic-data", "source_port": "data", "target": "trainer", "target_port": "data"},
        {"source": "distributed-runtime", "source_port": "distributed", "target": "trainer", "target_port": "distributed"},
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["funmusic_data"], "funmusic-data")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "funmusic-data", "source_port": "data", "target": "inference", "target_port": "data"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    del output_dir
    params = _params(optional_inputs.get("data"))
    distributed = _params(optional_inputs.get("distributed"))
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["funmusic"] = {
        "parquet_column": str(params.get("parquet_column", "funmusic_parquet") or "funmusic_parquet"),
        "split_column": str(params.get("split_column", "split") or "split"),
        "validation_split": str(params.get("validation_split", "validation") or "validation"),
        "num_processes": int(distributed.get("num_processes", 1)),
        "prefetch": int(params.get("prefetch", 100)),
    }


def _runtime_fields() -> list[dict[str, Any]]:
    fields = runtime_profile_fields(epochs_default=8, batch_size_default=1, grad_accum_default=4)
    next(field for field in fields if field["key"] == "num_workers")["default"] = 1
    return fields
