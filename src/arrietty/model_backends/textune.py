from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.textune import validate_textune_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "textune", "Textune"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.textune", "train_textune_lora"),
    "generate": ("native", "arrietty.training.textune", "generate_textune"),
}
MODEL_NODE_TYPE = "model_textune"
RUNTIME_NODE_TYPE = "runtime_textune"
TRAINER_NODE_TYPE = "trainer_textune"
OUTPUT_SUFFIX = "node-textune"
# Stock BART naming: 18 of each attention projection across the
# 6+6 layers, plus the feed-forward pair. `o_proj` is the Llama spelling and matches
# nothing here - BART calls it `out_proj`.
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,out_proj,fc1,fc2"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "textune_data",
    "textune_description",
    "textune_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Textune generates notated music from free text. The prompt also accepts "
        "structured `Note Length`, `Meter`, and `Key` lines as conditioning; "
        "output headers are not guaranteed. Output is parsed as ABC notation."
    ),
    "terms": "MIT (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

# The description is a GENERATION control, not a training input: during training the
# descriptions come from the manifest's text column, so a node feeding one to the
# trainer would describe nothing. Hence two lists rather than one.
_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("description", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Textune Model",
            description=(
                "A 139M BART that reads English and writes ABC. Both sides use the same "
                "RoBERTa vocabulary - the notation is tokenised as ordinary text - so "
                "there is no music vocabulary in this backend at all."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "textune-base", "options": ["textune-base"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["textune_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Textune Runtime",
            description="Epochs, batch size and device.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=4, grad_accum_default=2, auto_download_default=True
            ),
        ),
        "textune_data": policy(
            node_type="textune_data", title="Textune Pairing",
            description=(
                "A description and the tune it describes. The ABC column may hold the "
                "notation inline or a path to a `.abc` file. A leading `X:` line is "
                "dropped from the target, because the tune number is the caller's."
            ),
            role="symbolic_data_policy", canvas_key="textune_data",
            output_key="symbolic_data", output_label="pairing", output_kind="symbolic_data",
            summary_fields=["text_column", "abc_column"],
            fields=[
                {"key": "text_column", "label": "Description Column", "kind": "text",
                 "section": "Dataset", "default": "caption"},
                {"key": "abc_column", "label": "ABC Column", "kind": "text",
                 "section": "Dataset", "default": "abc"},
                {"key": "max_length", "label": "Maximum Tokens", "kind": "integer",
                 "section": "Training", "default": 512},
            ],
        ),
        "textune_description": policy(
            node_type="textune_description", title="Textune Description",
            description=(
                "What to write, in words - plus the three control fields upstream's own "
                "prompts use. The optional fields condition generation; output headers "
                "are not guaranteed."
            ),
            role="prompt_policy", canvas_key="textune_description",
            output_key="prompt", output_label="description", output_kind="prompt",
            summary_fields=["prompt", "meter", "key"],
            fields=[
                {"key": "prompt", "label": "Description", "kind": "text",
                 "section": "Description", "default": "A lively original folk reel."},
                {"key": "note_length", "label": "Note Length (e.g. 1/8)", "kind": "text",
                 "section": "Control Fields", "default": "1/8"},
                {"key": "meter", "label": "Meter (e.g. 6/8)", "kind": "text",
                 "section": "Control Fields", "default": "4/4"},
                {"key": "key", "label": "Key (e.g. D, Am)", "kind": "text",
                 "section": "Control Fields", "default": "G"},
            ],
        ),
        "textune_sampling": policy(
            node_type="textune_sampling", title="Textune Sampler",
            description=(
                "Nucleus then temperature, in that order - upstream narrows to the "
                "nucleus first and only then applies temperature, which changes which "
                "tokens are in it."
            ),
            role="sampler_policy", canvas_key="textune_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["top_p", "temperature", "tunes"],
            fields=[
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.9},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.0},
                {"key": "tunes", "label": "Tunes to Write", "kind": "integer",
                 "section": "Sampling", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Textune LoRA Trainer",
            description=(
                "Sequence cross-entropy over ABC tokens."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "pairing", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Declared on the trainer because that is the only route to the
                # inference node - `inference_node_spec` builds its inputs from the
                # trainer's, and there is no inference-only direction. Optional, and the
                # description NODE is left out of the training template: during training
                # the descriptions come from the manifest. The port still has a training
                # use, which is the prompt epoch sampling writes from.
                {"key": "prompt", "label": "description", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("textune_"))
        for key in ("textune_data", "textune_sampling")
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("textune_"))
        for key in ("textune_data", "textune_sampling", "textune_description")
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "trainer", "target_port": port}
        for source, port in _TRAINING_PORTS
    ]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "inference", "target_port": port}
        for source, port in _INFERENCE_PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    description = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["textune"] = {
        "text_column": str(data.get("text_column", "caption")),
        "abc_column": str(data.get("abc_column", "abc")),
        "max_length": int(data.get("max_length", 512)),
        "prompt": str(description.get("prompt", "")),
        "note_length": str(description.get("note_length", "")),
        "meter": str(description.get("meter", "")),
        "key": str(description.get("key", "")),
        "top_p": float(sampler.get("top_p", 0.9)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "tunes": int(sampler.get("tunes", 1)),
    }
