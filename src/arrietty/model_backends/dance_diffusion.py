from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.dance_diffusion import validate_dance_diffusion_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "dance_diffusion", "Dance Diffusion"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.dance_diffusion", "train_dance_diffusion_lora"),
    "generate": ("native", "arrietty.training.dance_diffusion", "generate_dance_diffusion"),
}
MODEL_NODE_TYPE = "model_dance_diffusion"
RUNTIME_NODE_TYPE = "runtime_dance_diffusion"
TRAINER_NODE_TYPE = "trainer_dance_diffusion"
OUTPUT_SUFFIX = "node-dance-diffusion"
# The released UNet uses these legacy diffusers attention module names rather than
# the current `to_q` family.
ADAPTER_TARGETS = "query,key,value,proj_attn"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
# There is no caption anywhere in this model, so the caption controls are hidden
# rather than left on the canvas doing nothing.
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "dance_diffusion_data",
    "dance_diffusion_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Unconditional audio diffusion trains on raw waveforms without captions. The model has no text encoder "
        "or text prompt; sampling can be conditioned only by varying a source recording. The released checkpoint "
        "uses the v-prediction objective."
    ),
    "terms": "MIT (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("data", "data"), ("sampling", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Dance Diffusion Model",
            description=(
                "A 1D UNet that denoises raw audio. Six released models, differing in "
                "sample rate and clip length - maestro is 4.1s at 16 kHz, glitch is "
                "1.4s at 48 kHz - so the geometry follows the checkpoint."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "maestro-150k",
                 "options": ["maestro-150k", "unlocked-250k", "honk-140k", "glitch-440k",
                             "jmann-small-190k", "jmann-large-580k"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["dance_diffusion_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Dance Diffusion Runtime",
            description="Epochs, batch size and device. One example is a fixed-length clip.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=2, grad_accum_default=4, auto_download_default=True
            ),
        ),
        "dance_diffusion_data": policy(
            node_type="dance_diffusion_data", title="Dance Diffusion Audio",
            description=(
                "Audio, and nothing else - this model has no text encoder, so a manifest "
                "needs one column. Clip length follows the checkpoint unless overridden; "
                "it must survive thirteen rounds of downsampling."
            ),
            role="data_policy", canvas_key="dance_diffusion_data",
            output_key="data", output_label="audio", output_kind="data",
            summary_fields=["audio_column", "sample_size"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "sample_size", "label": "Clip Samples (0 = checkpoint default)",
                 "kind": "integer", "section": "Dataset", "default": 0},
                {"key": "random_crop", "label": "Random Crop", "kind": "boolean",
                 "section": "Dataset", "default": True},
            ],
        ),
        "dance_diffusion_sampling": policy(
            node_type="dance_diffusion_sampling", title="Dance Diffusion Sampler",
            description=(
                "There is no prompt and no guidance here. A sample either starts from "
                "noise, or starts from a recording pushed partway back towards noise - "
                "which is this model's only way of being steered."
            ),
            role="sampler_policy", canvas_key="dance_diffusion_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["generation_mode", "num_inference_steps"],
            fields=[
                {"key": "generation_mode", "label": "Mode", "kind": "select",
                 "section": "Sampling", "default": "unconditional",
                 "options": ["unconditional", "variation"]},
                {"key": "num_inference_steps", "label": "Denoising Steps", "kind": "integer",
                 "section": "Sampling", "default": 100},
                {"key": "variation_source", "label": "Variation Source (audio)", "kind": "path",
                 "section": "Variation", "default": ""},
                {"key": "variation_strength", "label": "Variation Strength", "kind": "number",
                 "section": "Variation", "default": 0.6},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Dance Diffusion LoRA Trainer",
            description=(
                "v-prediction under the cosine schedule, matching the released checkpoint's objective rather than epsilon prediction."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "audio", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("dance_diffusion_"))
        for key in ("dance_diffusion_data", "dance_diffusion_sampling")
    ]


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
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    data = params(optional_inputs.get("data"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["dance_diffusion"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "sample_size": int(data.get("sample_size", 0)),
        "random_crop": bool(data.get("random_crop", True)),
        "generation_mode": str(sampler.get("generation_mode", "unconditional")),
        "num_inference_steps": int(sampler.get("num_inference_steps", 100)),
        "variation_source": str(sampler.get("variation_source", "")),
        "variation_strength": float(sampler.get("variation_strength", 0.6)),
    }
