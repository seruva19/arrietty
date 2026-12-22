from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.text2score import (
    TEXT_ENCODER,
    validate_text2score_config as CONFIG_VALIDATOR,  # noqa: F401
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "text2score", "Text2Score"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.text2score", "train_text2score_lora"),
    "generate": ("native", "arrietty.training.text2score", "generate_text2score"),
}
MODEL_NODE_TYPE = "model_text2score"
RUNTIME_NODE_TYPE = "runtime_text2score"
TRAINER_NODE_TYPE = "trainer_text2score"
OUTPUT_SUFFIX = "node-text2score"
# Both decoders are GPT-2 stacks, so the projections are the Conv1D layers. That the
# frozen ModernBERT encoder calls its own projections `Wqkv` and `Wo` is what keeps this
# list from reaching it - the separation is structural, not a convention to remember.
# The trainer checks it anyway.
ADAPTER_TARGETS = "c_attn,c_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "text2score_data",
    "text2score_plan",
    "text2score_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Sheet music from a per-measure plan - instruments, pitch range, note density, "
        "tempo, time signature, key signature and chords, measure by measure - rather "
        "than from a sentence. Upstream writes that plan with an LLM behind an OpenAI "
        "key; Arrietty takes the plan itself, so no external service sits in a training "
        "run. The plan reaches the model only through cross-attention to a frozen ModernBERT-base and never enters "
        "the generated sequence. Tempo, key, metre, and instrument controls are expressed in the generated score. "
        "The frozen encoder is excluded from the adapter."
    ),
    "terms": (
        "Apache-2.0 weights (Hugging Face card metadata). The upstream code repository "
        "carries NO licence - its pyproject points at a LICENSE file that does not "
        "exist - so nothing from it is vendored; the shared halves come from NotaGen, "
        "which is MIT."
    ),
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

# The plan is a GENERATION control: during training the plans come from the manifest.
_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("plan", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Text2Score Model",
            description=(
                "NotaGen's hierarchy - a 20-layer decoder over 16-character patches and "
                "a 6-layer character decoder - with cross-attention added to a frozen "
                f"{TEXT_ENCODER}. The architecture is recorded nowhere except the "
                "weights filename; there is no config.json."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "text2score-finetune",
                 "options": ["text2score-finetune", "text2score-pretrain"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["text2score_checkpoints"]},
                {"key": "vendor_repo", "label": "NotaGen Source", "kind": "path", "section": "Paths",
                 "default": defaults["text2score_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Text2Score Runtime",
            description=(
                "Epochs, batch size and device. The frozen text encoder runs on every step; "
                "gradient checkpointing is available for the runtime."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8,
                auto_download_default=True,
            ),
        ),
        "text2score_data": policy(
            node_type="text2score_data", title="Text2Score Pairing",
            description=(
                "A plan and the score that realises it. Either column may hold the text "
                "inline or a path. A plan over 4096 tokens is truncated silently, so the "
                "trainer counts how many were cut."
            ),
            role="symbolic_data_policy", canvas_key="text2score_data",
            output_key="symbolic_data", output_label="pairing", output_kind="symbolic_data",
            summary_fields=["plan_column", "abc_column"],
            fields=[
                {"key": "plan_column", "label": "Plan Column", "kind": "text",
                 "section": "Dataset", "default": "plan"},
                {"key": "abc_column", "label": "Score Column", "kind": "text",
                 "section": "Dataset", "default": "abc"},
            ],
        ),
        "text2score_plan": policy(
            node_type="text2score_plan", title="Text2Score Plan",
            description=(
                "The plan to realise: total measures, genre, instruments, then a block "
                "per measure giving its instruments, pitch range, note density, tempo, "
                "time signature, key signature and chords. Paste the block, or give a "
                "path to a .txt holding it."
            ),
            role="prompt_policy", canvas_key="text2score_plan",
            output_key="prompt", output_label="plan", output_kind="prompt",
            summary_fields=["plan"],
            fields=[
                {"key": "plan", "label": "Plan (or a .txt path)", "kind": "text",
                 "section": "Plan", "default": "Total Measures: 1\n\nGenre: classical chamber\n\nInstruments: Violins\n\nMeasure: 1\n  Instruments: Violins\n  Pitch Range: 60-76\n  Note Density: Moderate\n  Tempo: 108 BPM\n  Time Signature: 4/4\n  Key Signature: 0\n  Chords: [0, 4, 7]"},
            ],
        ),
        "text2score_sampling": policy(
            node_type="text2score_sampling", title="Text2Score Sampler",
            description=(
                "Top-k first, THEN nucleus, then temperature - the reverse of what this "
                "model's siblings do, and not interchangeable: k-first keeps the nucleus "
                "of the top nine, p-first keeps the top nine of the nucleus."
            ),
            role="sampler_policy", canvas_key="text2score_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["top_k", "top_p", "temperature"],
            fields=[
                {"key": "top_k", "label": "Top K (0 disables)", "kind": "integer",
                 "section": "Sampling", "default": 9},
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.9},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.2},
                {"key": "max_patch", "label": "Maximum Patches", "kind": "integer",
                 "section": "Sampling", "default": 2048},
                {"key": "scores", "label": "Scores to Write", "kind": "integer",
                 "section": "Sampling", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Text2Score LoRA Trainer",
            description=(
                "Character cross-entropy over the next 16-character patch, conditioned "
                "on the plan by cross-attention. The text encoder stays frozen, and the "
                "trainer rejects an adapter configuration that reaches it."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "pairing", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Optional, and only wired at inference - see `_INFERENCE_PORTS`.
                {"key": "prompt", "label": "plan", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("text2score_"))
        for key in ("text2score_data", "text2score_sampling")
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("text2score_"))
        for key in ("text2score_data", "text2score_sampling", "text2score_plan")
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
    plan = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["text2score"] = {
        "plan_column": str(data.get("plan_column", "plan")),
        "abc_column": str(data.get("abc_column", "abc")),
        "plan": str(plan.get("plan", "")),
        "top_k": int(sampler.get("top_k", 9)),
        "top_p": float(sampler.get("top_p", 0.9)),
        "temperature": float(sampler.get("temperature", 1.2)),
        "max_patch": int(sampler.get("max_patch", 2048)),
        "scores": int(sampler.get("scores", 1)),
    }
