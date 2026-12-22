from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.melodyt5 import TASKS, validate_melodyt5_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "melodyt5", "MelodyT5"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.melodyt5", "train_melodyt5_lora"),
    "generate": ("native", "arrietty.training.melodyt5", "generate_melodyt5"),
}
MODEL_NODE_TYPE = "model_melodyt5"
RUNTIME_NODE_TYPE = "runtime_melodyt5"
TRAINER_NODE_TYPE = "trainer_melodyt5"
OUTPUT_SUFFIX = "node-melodyt5"
# Every stack here is a GPT-2, so the projections are the Conv1D layers - the same
# naming as TunesFormer, and not the `q_proj`/`k_proj` of a BART or a Llama.
ADAPTER_TARGETS = "c_attn,c_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "melodyt5_data",
    "melodyt5_score",
    "melodyt5_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Seven melody tasks in one model, all of them score-to-score: generation, "
        "harmonization, segmentation, melodization, transcription, variation and "
        "cataloging. The task is named on the first line of the input, where it becomes "
        "an ordinary bar patch. Two of the tasks do not generate their melody at all - "
        "harmonization and segmentation copy it from the input character by character "
        "and let the model write only inside the annotation delimiters. Patch-index alignment and the task "
        "prefix are required to preserve copied melody content."
    ),
    "terms": "MIT (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

# The score is a GENERATION control: during training both sides come from the manifest.
# The port is declared on the trainer because that is the only route to the inference
# node, but the NODE is left out of the training template.
_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MelodyT5 Model",
            description=(
                "A bar-level encoder-decoder over 64-slot character patches, with a "
                "three-layer character decoder writing the bars. The two bar-level "
                "stacks share one set of weights, which is why the checkpoint is loaded "
                "strictly: an untied pair has different names and would leave half the "
                "model at its initialisation."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "melodyt5-base", "options": ["melodyt5-base"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["melodyt5_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MelodyT5 Runtime",
            description=(
                "Epochs, batch size and device. Both sides of every pair are padded to "
                "the batch's longest, and the padding masks are what pair each bar with "
                "the next one - so a ragged batch is normal here rather than wasteful."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=2, grad_accum_default=4,
                auto_download_default=True,
            ),
        ),
        "melodyt5_data": policy(
            node_type="melodyt5_data", title="MelodyT5 Pairing",
            description=(
                "Score-to-score pairs: an input in ABC and the output it should become. "
                "A task column names the task per row, so one corpus can mix them. An "
                "output ending mid-bar loses its tail silently, and the trainer counts "
                "those at launch."
            ),
            role="symbolic_data_policy", canvas_key="melodyt5_data",
            output_key="symbolic_data", output_label="pairing", output_kind="symbolic_data",
            summary_fields=["input_column", "output_column", "task_column"],
            fields=[
                {"key": "input_column", "label": "Input Column", "kind": "text",
                 "section": "Dataset", "default": "input"},
                {"key": "output_column", "label": "Output Column", "kind": "text",
                 "section": "Dataset", "default": "output"},
                {"key": "task_column", "label": "Task Column", "kind": "text",
                 "section": "Dataset", "default": "task"},
            ],
        ),
        "melodyt5_score": policy(
            node_type="melodyt5_score", title="MelodyT5 Score",
            description=(
                "The task, the score to transform, and what the output starts from. For "
                "harmonization and segmentation the output prefix must begin with an "
                "`E:` line: the input side opens with its task marker, and the copy "
                "aligns the two sides by patch index, so without one the whole piece is "
                "off by a bar."
            ),
            role="prompt_policy", canvas_key="melodyt5_score",
            output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["task", "input_abc"],
            fields=[
                {"key": "task", "label": "Task", "kind": "select", "section": "Task",
                 "default": "variation", "options": list(TASKS)},
                {"key": "input_abc", "label": "Input Score (ABC or a .abc path)", "kind": "text",
                 "section": "Task", "default": "L:1/8\nM:4/4\nK:C\n| CDEF GABc |"},
                {"key": "output_prefix", "label": "Output Prefix", "kind": "text",
                 "section": "Task", "default": ""},
            ],
        ),
        "melodyt5_sampling": policy(
            node_type="melodyt5_sampling", title="MelodyT5 Sampler",
            description=(
                "Nucleus, then top-k, then temperature - upstream's order, and its "
                "unusually hot default of 2.6. Left as released rather than normalised: "
                "the weights were tuned with it."
            ),
            role="sampler_policy", canvas_key="melodyt5_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["top_p", "top_k", "temperature"],
            fields=[
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.8},
                {"key": "top_k", "label": "Top K (0 disables)", "kind": "integer",
                 "section": "Sampling", "default": 8},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 2.6},
                {"key": "max_patch", "label": "Maximum Bars", "kind": "integer",
                 "section": "Sampling", "default": 128},
                {"key": "tunes", "label": "Scores to Write", "kind": "integer",
                 "section": "Sampling", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MelodyT5 LoRA Trainer",
            description=(
                "Character cross-entropy over the next OUTPUT bar, conditioned on the "
                "whole input score. The pairing across a ragged batch is done by the "
                "padding masks rather than by a fixed slice."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "pairing", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Optional, and only wired at inference - see `_INFERENCE_PORTS`.
                {"key": "prompt", "label": "score", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("melodyt5_"))
        for key in ("melodyt5_data", "melodyt5_sampling")
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("melodyt5_"))
        for key in ("melodyt5_data", "melodyt5_sampling", "melodyt5_score")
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
    score = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["melodyt5"] = {
        "input_column": str(data.get("input_column", "input")),
        "output_column": str(data.get("output_column", "output")),
        "task_column": str(data.get("task_column", "task")),
        "task": str(score.get("task", "variation")),
        "input_abc": str(score.get("input_abc", "")),
        "output_prefix": str(score.get("output_prefix", "")),
        "top_p": float(sampler.get("top_p", 0.8)),
        "top_k": int(sampler.get("top_k", 8)),
        "temperature": float(sampler.get("temperature", 2.6)),
        "max_patch": int(sampler.get("max_patch", 128)),
        "tunes": int(sampler.get("tunes", 1)),
    }
