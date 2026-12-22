from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "muse"
GRAPH_NAME = "Muse"
RUNTIME_CONTRACT = {"train": ("managed", "arrietty.training.muse", "execute_muse_training"), "generate": ("subprocess", "arrietty.training.muse", "build_muse_generate_commands")}
MODEL_NODE_TYPE = "model_muse"
TRAINER_NODE_TYPE = "trainer_muse"
RUNTIME_NODE_TYPE = "runtime_muse"
OUTPUT_SUFFIX = "node-muse-0.6b"
CLIP_WINDOW_OVERRIDES = {"max_duration": 240}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 100}
LOG_OVERRIDES = {"scalar_every": 1, "log_heavy_every": 20}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["manifest_csv", "dataset_json", "yue_jsonl", "audio_dir"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "muse_data", "muse_sampler", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Muse Model", backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            description="Muse 0.6B music-token language model and official source workspace.",
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": "Muse-0.6b", "options": ["Muse-0.6b"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["muse_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendor Repo", "kind": "path", "section": "Paths", "default": defaults["muse_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Muse Runtime Profile", backend=BACKEND,
            description="Transformers/PEFT LoRA process and precision settings.", canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=8, batch_size_default=1, grad_accum_default=8),
        ),
        "muse_data": policy_node_spec(
            node_type="muse_data", title="Muse Token Dataset", backend=BACKEND, role="data_policy",
            description="Pre-tokenized ms-swift messages JSONL produced with MuCodec.", canvas_key="muse_data",
            output_key="data", output_label="token data", output_kind="data_policy",
            summary_fields=["train_jsonl", "validation_jsonl"], fields=[
                {"key": "train_jsonl", "label": "Train JSONL", "kind": "path", "section": "Dataset", "default": str((_root / "datasets" / "muse-train.jsonl").resolve())},
                {"key": "validation_jsonl", "label": "Validation JSONL", "kind": "path", "section": "Dataset", "default": str((_root / "datasets" / "muse-validation.jsonl").resolve())},
                {"key": "max_length", "label": "Max Tokens", "kind": "number", "section": "Dataset", "default": 15000},
                {"key": "dataset_num_proc", "label": "Dataset Workers", "kind": "number", "section": "Runtime", "default": 1},
            ],
        ),
        "muse_sampler": policy_node_spec(
            node_type="muse_sampler", title="Muse Audio Sampler", backend=BACKEND, role="sampler_policy",
            description="Adapter token generation followed by MuCodec audio decoding.", canvas_key="muse_sampler",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["temperature", "decoder_steps"], fields=[
                {"key": "mucodec_repo", "label": "MuCodec Repo", "kind": "path", "section": "Paths", "default": defaults["mucodec_vendor"]},
                {"key": "decoder_python", "label": "Decoder Python", "kind": "path", "section": "Paths", "default": ""},
                {"key": "max_new_tokens", "label": "New Tokens", "kind": "number", "section": "Sampling", "default": 3000},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 0.9},
                {"key": "repetition_penalty", "label": "Repetition Penalty", "kind": "number", "section": "Sampling", "default": 1.3},
                {"key": "decoder_steps", "label": "Decoder Steps", "kind": "number", "section": "Sampling", "default": 20},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Muse LoRA Trainer", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            description="Transformers/PEFT LoRA training with adapter-aware audio sampling.",
            runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "data", "label": "token data", "kind": "data_policy", "required": False, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "distributed", "label": "distributed runtime", "kind": "distributed_runtime", "required": False, "training_only": True, "allowed_source_roles": ["runtime_modifier"]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["muse_data"], "muse-data"),
        node_payload(definitions["muse_sampler"], "muse-sampler"),
        node_payload(definitions["distributed_runtime"], "distributed-runtime"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "muse-data", "source_port": "data", "target": "trainer", "target_port": "data"},
        {"source": "muse-sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
        {"source": "distributed-runtime", "source_port": "distributed", "target": "trainer", "target_port": "distributed"},
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["muse_data"], "muse-data"), node_payload(definitions["muse_sampler"], "muse-sampler")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "muse-data", "source_port": "data", "target": "inference", "target_port": "data"},
        {"source": "muse-sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    del output_dir
    data, sampler = _params(optional_inputs.get("data")), _params(optional_inputs.get("sampler"))
    distributed = _params(optional_inputs.get("distributed"))
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["dataset"]["dataset_json"] = str(data.get("train_jsonl"))
    payload["muse"] = {
        "train_jsonl": str(data.get("train_jsonl")), "validation_jsonl": str(data.get("validation_jsonl")),
        "max_length": int(data.get("max_length", 15000)), "dataset_num_proc": int(data.get("dataset_num_proc", 1)),
        "num_processes": int(distributed.get("num_processes", 1)), "mucodec_repo": str(sampler.get("mucodec_repo")),
        "decoder_python": str(sampler.get("decoder_python") or ""),
        "max_new_tokens": int(sampler.get("max_new_tokens", 3000)), "temperature": float(sampler.get("temperature", 0.9)),
        "repetition_penalty": float(sampler.get("repetition_penalty", 1.3)), "decoder_steps": int(sampler.get("decoder_steps", 20)),
    }
