from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.anyaccomp import VARIANTS, validate_anyaccomp_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "anyaccomp", "AnyAccomp"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.anyaccomp", "train_anyaccomp"),
    "generate": ("native", "arrietty.training.anyaccomp", "generate_anyaccomp"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_anyaccomp", "runtime_anyaccomp", "trainer_anyaccomp"
OUTPUT_SUFFIX = "node-anyaccomp"
# The flow-matching transformer is fine-tuned whole, as upstream trains it.
ADAPTER_TARGETS = "flow_matching_transformer"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "anyaccomp_data", "anyaccomp_condition", "anyaccomp_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Accompaniment for a vocal or solo-instrument stem: a chromagram VQ bottleneck, a flow-matching transformer and a "
        "24 kHz Vocos vocoder; the accompaniment has the input's length (3-30 s). Training needs time-aligned stem pairs "
        "and is the flow loss without the paper's REPA term. Accompaniments follow the input's rhythm (onset correlation "
        "0.17 against 0.06 for another song's vocal); harmonic agreement is weak."
    ),
    "terms": "CC BY 4.0 weights (amphion/anyaccomp) and MIT code (AmphionTeam/AnyAccomp): attribute the authors.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("condition", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="AnyAccomp Model",
            description="AnyAccomp's chromagram VQ-VAE, flow-matching transformer and 24 kHz Vocos vocoder.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["anyaccomp_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["anyaccomp_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="AnyAccomp Runtime",
            description="Melodic codes and mels are computed once per clip; every epoch visits every clip.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=8, grad_accum_default=1, auto_download_default=True),
        ),
        "anyaccomp_data": policy(
            node_type="anyaccomp_data", title="AnyAccomp Stem Pairs",
            description="Each row: a vocal or solo-instrument stem and the accompaniment recorded with it, time-aligned.",
            role="data_policy", canvas_key="anyaccomp_data", output_key="data", output_label="stem pairs", output_kind="data",
            summary_fields=["condition_column", "clip_seconds"],
            fields=[
                {"key": "condition_column", "label": "Condition Stem Column", "kind": "string", "section": "Manifest", "default": "vocal_path"},
                {"key": "accompaniment_column", "label": "Accompaniment Column", "kind": "string", "section": "Manifest", "default": "accompaniment_path"},
                {"key": "clip_seconds", "label": "Clip Seconds (3-30)", "kind": "number", "section": "Clips", "default": 10.0},
                {"key": "loss", "label": "Flow Loss", "kind": "select", "section": "Objective", "default": "mse", "options": ["mse", "l1"]},
            ],
        ),
        "anyaccomp_condition": policy(
            node_type="anyaccomp_condition", title="AnyAccomp Input Stem",
            description="The singing or solo instrument to accompany, 3-30 s; the accompaniment has its length.",
            role="prompt_policy", canvas_key="anyaccomp_condition", output_key="prompt", output_label="stem", output_kind="prompt",
            summary_fields=["condition_path"],
            fields=[
                {"key": "condition_path", "label": "Stem to Accompany", "kind": "path", "section": "Input", "default": ""},
                {"key": "write_mixture", "label": "Also Write the Mixture", "kind": "boolean", "section": "Input", "default": True},
            ],
        ),
        "anyaccomp_sampling": policy(
            node_type="anyaccomp_sampling", title="AnyAccomp Sampler",
            description="Euler steps over the flow and classifier-free guidance with upstream's rescaling (50 steps, 3.0 by default).",
            role="sampler_policy", canvas_key="anyaccomp_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["steps", "cfg_scale"],
            fields=[
                {"key": "steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 50},
                {"key": "cfg_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.0},
                {"key": "rescale_cfg", "label": "Guidance Rescale", "kind": "number", "section": "Sampling", "default": 0.75},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="AnyAccomp Flow-Matching Trainer",
            description="Upstream's flow-matching loss on accompaniment mels given melodic codes; the transformer is fine-tuned whole.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "stem pairs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "stem", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["anyaccomp_data"], "data"), node_payload(defs["anyaccomp_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["anyaccomp_condition"], "condition")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    condition = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["anyaccomp"] = {
        "condition_column": str(data.get("condition_column", "vocal_path")),
        "accompaniment_column": str(data.get("accompaniment_column", "accompaniment_path")),
        "clip_seconds": float(data.get("clip_seconds", 10.0)),
        "loss": str(data.get("loss", "mse")),
        "condition_path": str(condition.get("condition_path", "") or "") or None,
        "write_mixture": bool(condition.get("write_mixture", True)),
        "steps": int(sampler.get("steps", 50)),
        "cfg_scale": float(sampler.get("cfg_scale", 3.0)),
        "rescale_cfg": float(sampler.get("rescale_cfg", 0.75)),
    }
