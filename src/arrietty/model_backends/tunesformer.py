from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.tunesformer import validate_tunesformer_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "tunesformer", "TunesFormer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.tunesformer", "train_tunesformer_lora"),
    "generate": ("native", "arrietty.training.tunesformer", "generate_tunesformer"),
}
MODEL_NODE_TYPE = "model_tunesformer"
RUNTIME_NODE_TYPE = "runtime_tunesformer"
TRAINER_NODE_TYPE = "trainer_tunesformer"
OUTPUT_SUFFIX = "node-tunesformer"
# Both halves are GPT-2 stacks, so the projections are the Conv1D layers `c_attn` and
# `c_proj` - the same naming as MuPT and MIDI-LLM, and not the `q_proj`/`k_proj` of a
# BART or a Llama. The adapter target set excludes `c_fc`.
ADAPTER_TARGETS = "c_attn,c_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "tunesformer_data",
    "tunesformer_form",
    "tunesformer_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Bar patching: a tune is split into bars, each bar becomes a 32-slot patch of "
        "raw character codes, and a patch-level GPT-2 summarises the bars while a "
        "character-level GPT-2 writes them. Conditioned on counted control codes that "
        "describe the form - S: sections, B: bars per section, E: how much a section resembles the one before it - "
        "rather than on words. Position zero carries the patch summary instead of a token embedding. Generation "
        "uses the requested section and bar counts."
    ),
    "terms": "MIT (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

# The form is a GENERATION control: during training the control codes are read from the
# manifest, or derived from the tune the way IrishMAN was annotated. The port is
# declared on the trainer because that is the only route to the inference node, but the
# NODE is left out of the training template.
_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("form", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="TunesFormer Model",
            description=(
                "Two GPT-2 stacks: nine layers over bars, three over the characters "
                "within a bar. There is no vocabulary file - a character IS its `ord`, "
                "one-hot into 128 - which is why the corpus has to be ASCII."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "tunesformer-base", "options": ["tunesformer-base"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["tunesformer_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="TunesFormer Runtime",
            description=(
                "Epochs and device. Batch size is fixed at one: the forward pass "
                "squeezes the batch dimension away, so accumulate gradients instead."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=1, grad_accum_default=4,
                auto_download_default=True,
            ),
        ),
        "tunesformer_data": policy(
            node_type="tunesformer_data", title="TunesFormer Corpus",
            description=(
                "ABC notation, with an optional column of control codes. Leave the "
                "control column empty and the codes are derived from each tune the way "
                "IrishMAN was annotated. A leading `X:` line is dropped, because the "
                "tune number is the caller's."
            ),
            role="symbolic_data_policy", canvas_key="tunesformer_data",
            output_key="symbolic_data", output_label="corpus", output_kind="symbolic_data",
            summary_fields=["abc_column", "control_column"],
            fields=[
                {"key": "abc_column", "label": "ABC Column", "kind": "text",
                 "section": "Dataset", "default": "abc"},
                {"key": "control_column", "label": "Control Code Column (optional)", "kind": "text",
                 "section": "Dataset", "default": "control_code"},
            ],
        ),
        "tunesformer_form": policy(
            node_type="tunesformer_form", title="TunesFormer Form",
            description=(
                "The musical form, counted rather than described. Sections, bars per "
                "section, and how much each section after the first should resemble the "
                "one before it (0 = unrelated, 10 = identical). The ABC header is part "
                "of the conditioning too: the model was trained on bodies that always "
                "follow a K: line."
            ),
            role="prompt_policy", canvas_key="tunesformer_form",
            output_key="prompt", output_label="form", output_kind="prompt",
            summary_fields=["sections", "bars", "key"],
            fields=[
                {"key": "sections", "label": "Sections (1-8)", "kind": "integer",
                 "section": "Form", "default": 2},
                {"key": "bars", "label": "Bars per Section (1-32, comma separated)", "kind": "text",
                 "section": "Form", "default": "9,9"},
                {"key": "similarity", "label": "Similarity to Previous (0-10, comma separated)",
                 "kind": "text", "section": "Form", "default": "4"},
                {"key": "note_length", "label": "Note Length (L:)", "kind": "text",
                 "section": "Header", "default": "1/8"},
                {"key": "meter", "label": "Meter (M:)", "kind": "text",
                 "section": "Header", "default": "3/4"},
                {"key": "key", "label": "Key (K:)", "kind": "text",
                 "section": "Header", "default": "D"},
                {"key": "lead_in", "label": "Lead-in (an unfinished first bar)", "kind": "text",
                 "section": "Header", "default": ""},
            ],
        ),
        "tunesformer_sampling": policy(
            node_type="tunesformer_sampling", title="TunesFormer Sampler",
            description=(
                "Nucleus, then top-k, then temperature - upstream's order. Nucleus "
                "membership is decided before the temperature is applied, so raising the "
                "temperature reweights the survivors without letting new characters in."
            ),
            role="sampler_policy", canvas_key="tunesformer_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["top_p", "top_k", "temperature"],
            fields=[
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.8},
                {"key": "top_k", "label": "Top K (0 disables)", "kind": "integer",
                 "section": "Sampling", "default": 8},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.2},
                {"key": "max_patch", "label": "Maximum Bars", "kind": "integer",
                 "section": "Sampling", "default": 128},
                {"key": "tunes", "label": "Tunes to Write", "kind": "integer",
                 "section": "Sampling", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="TunesFormer LoRA Trainer",
            description=(
                "Character cross-entropy over the NEXT bar: the vector summarising bars "
                "0..i predicts the characters of bar i+1. Padding inside a patch is "
                "masked to -100, so a short bar costs nothing."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "corpus", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Optional, and only wired at inference - see `_INFERENCE_PORTS`.
                {"key": "prompt", "label": "form", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("tunesformer_"))
        for key in ("tunesformer_data", "tunesformer_sampling")
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("tunesformer_"))
        for key in ("tunesformer_data", "tunesformer_sampling", "tunesformer_form")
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
    form = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["tunesformer"] = {
        "abc_column": str(data.get("abc_column", "abc")),
        "control_column": str(data.get("control_column", "control_code")),
        "sections": int(form.get("sections", 2)),
        "bars": str(form.get("bars", "9,9")),
        "similarity": str(form.get("similarity", "4")),
        "note_length": str(form.get("note_length", "1/8")),
        "meter": str(form.get("meter", "3/4")),
        "key": str(form.get("key", "D")),
        "lead_in": str(form.get("lead_in", "")),
        "top_p": float(sampler.get("top_p", 0.8)),
        "top_k": int(sampler.get("top_k", 8)),
        "temperature": float(sampler.get("temperature", 1.2)),
        "max_patch": int(sampler.get("max_patch", 128)),
        "tunes": int(sampler.get("tunes", 1)),
    }
