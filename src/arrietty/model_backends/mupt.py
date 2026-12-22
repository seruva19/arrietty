from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "mupt", "MuPT"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.mupt", "train_mupt_lora"),
    "generate": ("native", "arrietty.training.mupt", "generate_mupt"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_mupt", "runtime_mupt", "trainer_mupt"
OUTPUT_SUFFIX = "node-mupt"
# A stock Llama decoder over the SMT vocabulary, so PEFT needs no custom discovery.
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES, SAMPLE_OVERRIDES = {"save_every": 1}, {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "mupt_data",
    "mupt_sampling",
    "mupt_renderer",
    TRAINER_NODE_TYPE,
]


from arrietty.configs.mupt import validate_mupt_config as CONFIG_VALIDATOR  # noqa: F401

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": "Supports LoRA training on multitrack ABC scores and score continuation with built-in playback.",
    "terms": "Apache-2.0 code and weights.",
}
# A stock Llama decoder supports gradient checkpointing; workers are left off
# because the dataset tokenises in-process.
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="MuPT Model",
            description="Symbolic multitrack ABC language model on the released SMT vocabulary.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "mupt-190m", "options": ["mupt-190m", "mupt-550m", "mupt-1.97b"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["mupt_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="MuPT Runtime",
            description="Causal LM LoRA runtime over multitrack ABC token streams.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8, auto_download_default=True
            ),
        ),
        "mupt_data": policy(
            node_type="mupt_data",
            title="MuPT ABC Dataset",
            description="Maps the ABC column, the training window, and the unknown-token guard.",
            role="symbolic_data_policy",
            canvas_key="mupt_data",
            output_key="symbolic_data",
            output_label="symbolic data",
            output_kind="symbolic_data",
            summary_fields=["abc_column", "context_length"],
            fields=[
                {"key": "abc_column", "label": "ABC Path Column", "kind": "string", "section": "Manifest",
                 "default": "abc_path"},
                {"key": "context_length", "label": "Context Length", "kind": "integer", "section": "Training",
                 "default": 2048},
                {"key": "max_unknown_ratio", "label": "Maximum Unknown Tokens", "kind": "number",
                 "section": "Training", "default": 0.02,
                 "help": "Rejects a score the prepared text cannot represent, instead of training on noise."},
            ],
        ),
        "mupt_sampling": policy(
            node_type="mupt_sampling",
            title="MuPT Sampler",
            description="Continuation length and nucleus sampling controls.",
            role="sampler_policy",
            canvas_key="mupt_sampling",
            output_key="sampler",
            output_label="sampler",
            output_kind="sampler",
            summary_fields=["max_new_tokens", "top_p", "temperature"],
            fields=[
                {"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "Sampling",
                 "default": 1024},
                {"key": "top_k", "label": "Top K (0 disables)", "kind": "integer", "section": "Sampling",
                 "default": 0},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.95},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling",
                 "default": 1.0},
            ],
        ),
        "mupt_renderer": policy(
            node_type="mupt_renderer",
            title="MuPT Score Renderer",
            description="Writes ABC and MIDI and renders playback; a SoundFont is optional.",
            role="renderer_policy",
            canvas_key="mupt_renderer",
            output_key="renderer",
            output_label="renderer",
            output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path",
                 "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="MuPT LoRA Trainer",
            description="Style adaptation on multitrack ABC scores.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "symbolic data", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("mupt_"))
        for key in ("mupt_data", "mupt_sampling", "mupt_renderer")
    ]


_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "trainer", "target_port": port}
        for source, port in _PORTS
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "inference", "target_port": port}
        for source, port in _PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    sampler = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["mupt"] = {
        "abc_column": str(data.get("abc_column", "abc_path")),
        "context_length": int(data.get("context_length", 2048)),
        "max_unknown_ratio": float(data.get("max_unknown_ratio", 0.02)),
        "max_new_tokens": int(sampler.get("max_new_tokens", 1024)),
        "top_k": int(sampler.get("top_k", 0)),
        "top_p": float(sampler.get("top_p", 0.95)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
