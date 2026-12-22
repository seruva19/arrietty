from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.aria import VARIANTS, validate_aria_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "aria", "Aria"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.aria", "train_aria"),
    "generate": ("native", "arrietty.training.aria", "generate_aria"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_aria", "runtime_aria", "trainer_aria"
OUTPUT_SUFFIX = "node-aria"
ADAPTER_TARGETS = "mixed_qkv,att_proj_linear,ff_gate_proj,ff_up_proj,ff_down_proj"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "aria_data", "aria_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "The pinned medium-gen checkpoint supports PAD-masked cross-entropy LoRA and KV-cache continuation.",
    "terms": "Apache-2.0 source, aria-utils MIDI tooling, and released weights.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": {"precision"}}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="Aria Model",
            description="EleutherAI's 0.7B autoregressive transformer for expressive symbolic piano performance.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "medium-gen", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["aria_checkpoints"]},
                {"key": "vendor_repo", "label": "Pinned Aria Source", "kind": "path", "section": "Paths",
                 "default": ""},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="Aria Runtime",
            description="AdamW LoRA training; CUDA inference uses upstream's prefill and KV-cached decoder.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=3,
                batch_size_default=1,
                grad_accum_default=8,
                auto_download_default=True,
            ),
        ),
        "aria_data": policy(
            node_type="aria_data",
            title="Aria MIDI Data",
            description="Raw expressive MIDI performances tokenized with the pinned absolute-time 17,727-token vocabulary.",
            role="data_policy",
            canvas_key="aria_data",
            output_key="data",
            output_label="Aria token sequences",
            output_kind="data",
            summary_fields=["midi_column", "max_seq_len", "apply_augmentation"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "max_seq_len", "label": "Training Tokens", "kind": "integer", "section": "Windows", "default": 2048},
                {"key": "pitch_augmentation", "label": "Maximum Pitch Shift", "kind": "integer", "section": "Augmentation", "default": 5},
                {"key": "apply_augmentation", "label": "Enable Token Augmentation", "kind": "boolean", "section": "Augmentation", "default": True},
            ],
        ),
        "aria_sampling": policy(
            node_type="aria_sampling",
            title="Aria Continuation",
            description="Offline prompt continuation with min-p/top-p sampling and MIDI plus WAV output.",
            role="prompt_policy",
            canvas_key="aria_sampling",
            output_key="prompt",
            output_label="continuation settings",
            output_kind="prompt",
            summary_fields=["prompt_midi", "max_new_tokens", "temperature"],
            fields=[
                {"key": "prompt_midi", "label": "Prompt MIDI", "kind": "path", "section": "Prompt", "default": ""},
                {"key": "prompt_duration_seconds", "label": "Prompt Seconds", "kind": "number", "section": "Prompt", "default": 15.0},
                {"key": "max_new_tokens", "label": "New Tokens", "kind": "integer", "section": "Sampling", "default": 2048},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 0.98},
                {"key": "min_p", "label": "Minimum-p", "kind": "number", "section": "Sampling", "default": 0.035},
                {"key": "top_p", "label": "Top-p (optional)", "kind": "number", "section": "Sampling", "default": None},
                {"key": "force_end", "label": "Force Musical Ending", "kind": "boolean", "section": "Sampling", "default": True},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Output", "default": 1},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Output", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="Aria Trainer",
            description="PAD-masked next-token cross entropy with LoRA on all 80 attention/MLP projections.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "Aria token sequences", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "continuation settings", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["aria_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["aria_sampling"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "data", "source_port": "data", "target": "inference", "target_port": "data"},
        {"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"},
    ]


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    data, sample = params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["aria"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "max_seq_len": int(data.get("max_seq_len", 2048)),
        "pitch_augmentation": int(data.get("pitch_augmentation", 5)),
        "apply_augmentation": bool(data.get("apply_augmentation", True)),
        "prompt_midi": str(sample.get("prompt_midi", "") or "") or None,
        "prompt_duration_seconds": float(sample.get("prompt_duration_seconds", 15.0)),
        "max_new_tokens": int(sample.get("max_new_tokens", 2048)),
        "temperature": float(sample.get("temperature", 0.98)),
        "min_p": float(sample.get("min_p", 0.035)),
        "top_p": sample.get("top_p"),
        "force_end": bool(sample.get("force_end", True)),
        "num_outputs": int(sample.get("num_outputs", 1)),
        "soundfont_path": str(sample.get("soundfont_path", "") or "") or None,
    }
