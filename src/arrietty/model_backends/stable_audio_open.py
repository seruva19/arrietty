from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params, required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "stable_audio_open"
GRAPH_NAME = "Stable Audio Open"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.stable_audio_open", "train_stable_audio_open_lora"), "generate": ("native", "arrietty.training.stable_audio_open", "generate_stable_audio_open")}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_stable_audio_open", "runtime_stable_audio_open", "trainer_stable_audio_open"
OUTPUT_SUFFIX = "node-stable-audio-open"
CLIP_WINDOW_OVERRIDES = {"max_duration": 47}
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "stable_audio_open_conditioning", "stable_audio_open_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="Stable Audio Open Model", description="Official Stable Audio Open 1.0 latent diffusion checkpoint.", backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
            {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": "stabilityai/stable-audio-open-1.0", "options": ["stabilityai/stable-audio-open-1.0"]},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["stable_audio_open_checkpoints"]},
            {"key": "vendor_repo", "label": "stable-audio-tools Source", "kind": "path", "section": "Paths", "default": defaults["stable_audio_open_vendor"]},
        ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="Stable Audio Open Runtime", description="Official diffusion LoRA training runtime.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
        "stable_audio_open_conditioning": policy_node_spec(node_type="stable_audio_open_conditioning", title="Stable Audio Open Conditioning", description="Caption mapping for CLAP conditioning.", backend=BACKEND, role="conditioning_policy", canvas_key="stable_audio_open_conditioning", output_key="conditioning", output_label="conditioning", output_kind="conditioning", summary_fields=["caption_column"], fields=[
            {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
            {"key": "base_precision", "label": "Frozen Base Precision", "kind": "select", "section": "Memory", "default": "bf16", "options": ["bf16", "fp16"]},
        ]),
        "stable_audio_open_sampling": policy_node_spec(node_type="stable_audio_open_sampling", title="Stable Audio Open Sampler", description="Duration, diffusion schedule, and CFG.", backend=BACKEND, role="sampler_policy", canvas_key="stable_audio_open_sampling", output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["duration_seconds", "inference_steps"], fields=[
            {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 30.0},
            {"key": "inference_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 100},
            {"key": "guidance_scale", "label": "CFG", "kind": "number", "section": "Sampling", "default": 7.0},
            {"key": "sigma_min", "label": "Sigma Min", "kind": "number", "section": "Sampling", "default": 0.3},
            {"key": "sigma_max", "label": "Sigma Max", "kind": "number", "section": "Sampling", "default": 500.0},
            {"key": "sampler_type", "label": "Sampler", "kind": "select", "section": "Sampling", "default": "dpmpp-3m-sde", "options": ["dpmpp-3m-sde", "dpmpp-2m-sde", "k-heun", "k-lms"]},
        ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="Stable Audio Open Trainer", description="LoRA fine-tuning with the official rectified/diffusion objective.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
            {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
        ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["stable_audio_open_conditioning"], "conditioning"), node_payload(defs["stable_audio_open_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "conditioning", "source_port": "conditioning", "target": "inference", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    conditioning, sampler = params(optional_inputs.get("conditioning")), params(optional_inputs.get("sampler"))
    payload["trainer"]["vendor_repo"] = str(required_param(model_node, "vendor_repo"))
    payload["stable_audio_open"] = {
        "caption_column": str(conditioning.get("caption_column", "caption")), "base_precision": str(conditioning.get("base_precision", "bf16")),
        "duration_seconds": float(sampler.get("duration_seconds", 30.0)), "inference_steps": int(sampler.get("inference_steps", 100)),
        "guidance_scale": float(sampler.get("guidance_scale", 7.0)), "sigma_min": float(sampler.get("sigma_min", 0.3)),
        "sigma_max": float(sampler.get("sigma_max", 500.0)), "sampler_type": str(sampler.get("sampler_type", "dpmpp-3m-sde")),
    }
