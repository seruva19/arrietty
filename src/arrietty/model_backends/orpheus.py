from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.orpheus import validate_orpheus_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "orpheus", "Orpheus Music Transformer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.orpheus", "train_orpheus_lora"),
    "generate": ("native", "arrietty.training.orpheus", "generate_orpheus"),
}
MODEL_NODE_TYPE = "model_orpheus"
RUNTIME_NODE_TYPE = "runtime_orpheus"
TRAINER_NODE_TYPE = "trainer_orpheus"
OUTPUT_SUFFIX = "node-orpheus"
# LoRA targets x-transformers' attention projections. Upstream fine-tunes the last two blocks and head.
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column", "caption_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "orpheus_data",
    "orpheus_prime",
    "orpheus_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Long-form multi-instrument MIDI from a 479M or 748M decoder over an 8192-token "
        "window. Each note is two tokens, instrument and pitch first, duration and "
        "velocity last, after one onset delta per chord. Time uses a truncating 16 ms grid, and gaps and durations "
        "are clipped at 4.08 s. The released checkpoint requires the start token written by the upstream dataset "
        "builder. Multi-instrument primers retain their instrument assignments during continuation."
    ),
    "terms": "Apache-2.0 (weights and TMIDIX); MIT (vendored x-transformers)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("prime", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Orpheus Model",
            description=(
                "A 2048-wide x-transformers decoder with rotary positions over an "
                "8192-token window: medium is 8 layers and 32 heads, large 16 and 16. "
                "Neither checkpoint ships a config; the shape is these constants."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "orpheus-medium", "options": ["orpheus-medium", "orpheus-large"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["orpheus_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["orpheus_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Orpheus Runtime",
            description="Epochs, batch size and device. Trains in bfloat16 autocast, as upstream does.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8,
                auto_download_default=True,
            ),
        ),
        "orpheus_data": policy(
            node_type="orpheus_data", title="Orpheus Corpus",
            description=(
                "MIDI files. Each is tokenised whole, with the start token first, the "
                "outro token 64 chords before the end of long pieces, and the end token "
                "last - the layout of upstream's dataset maker."
            ),
            role="symbolic_data_policy", canvas_key="orpheus_data",
            output_key="symbolic_data", output_label="corpus", output_kind="symbolic_data",
            summary_fields=["midi_column", "train_window"],
            fields=[
                {"key": "midi_column", "label": "MIDI Path Column", "kind": "text",
                 "section": "Dataset", "default": "midi_path"},
                {"key": "train_window", "label": "Training Window (tokens)", "kind": "integer",
                 "section": "Training", "default": 1024},
            ],
        ),
        "orpheus_prime": policy(
            node_type="orpheus_prime", title="Orpheus Prime",
            description=(
                "A MIDI file to continue, how much of it to keep, and whether to place "
                "the outro token so the continuation ends. Empty starts from nothing."
            ),
            role="prompt_policy", canvas_key="orpheus_prime",
            output_key="prompt", output_label="prime", output_kind="prompt",
            summary_fields=["prime_midi", "prime_tokens"],
            fields=[
                {"key": "prime_midi", "label": "Prime MIDI", "kind": "path",
                 "section": "Prime", "default": ""},
                {"key": "prime_tokens", "label": "Prime Tokens", "kind": "integer",
                 "section": "Prime", "default": 512},
                {"key": "add_outro", "label": "Write an Ending", "kind": "boolean",
                 "section": "Prime", "default": False},
            ],
        ),
        "orpheus_sampling": policy(
            node_type="orpheus_sampling", title="Orpheus Sampler",
            description="Nucleus, then temperature. Generation stops at the end token.",
            role="sampler_policy", canvas_key="orpheus_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["generate_tokens", "temperature", "top_p"],
            fields=[
                {"key": "generate_tokens", "label": "Tokens to Generate", "kind": "integer",
                 "section": "Sampling", "default": 1024},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 0.9},
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.96},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Orpheus LoRA Trainer",
            description="Next-token cross-entropy with padding ignored, over the corpus's opening windows.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "corpus", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "prime", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[key], key.removeprefix("orpheus_")) for key in ("orpheus_data", "orpheus_sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("orpheus_"))
        for key in ("orpheus_data", "orpheus_sampling", "orpheus_prime")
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
    prime = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["orpheus"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "train_window": int(data.get("train_window", 1024)),
        "prime_midi": str(prime.get("prime_midi", "")),
        "prime_tokens": int(prime.get("prime_tokens", 512)),
        "add_outro": bool(prime.get("add_outro", False)),
        "generate_tokens": int(sampler.get("generate_tokens", 1024)),
        "temperature": float(sampler.get("temperature", 0.9)),
        "top_p": float(sampler.get("top_p", 0.96)),
    }
