from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "fluxmusic"
GRAPH_NAME = "FluxMusic"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.fluxmusic", "train_fluxmusic_lora"),
    "generate": ("native", "arrietty.training.fluxmusic", "generate_fluxmusic"),
}
MODEL_NODE_TYPE = "model_fluxmusic"
TRAINER_NODE_TYPE = "trainer_fluxmusic"
RUNTIME_NODE_TYPE = "runtime_fluxmusic"
OUTPUT_SUFFIX = "node-fluxmusic"
CLIP_WINDOW_OVERRIDES = {"max_duration": 10.0}
ADAPTER_TARGETS = "qkv,proj,linear1,linear2"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
GENERATION_PROMPT_OVERRIDES = {"duration_seconds": 10.0}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "fluxmusic_conditioning", "fluxmusic_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="FluxMusic Model", description="Rectified-flow transformer for text-to-music.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Size", "kind": "select", "section": "Model", "default": "small", "options": ["small", "base", "large", "biggiant", "giant_full"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["fluxmusic_checkpoints"]},
                {"key": "vendor_repo", "label": "FluxMusic Source", "kind": "path", "section": "Paths", "default": defaults["fluxmusic_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="FluxMusic Runtime", description="Shared-environment rectified-flow runtime.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=[field for field in runtime_profile_fields(
                epochs_default=10, batch_size_default=1, grad_accum_default=4, auto_download_default=True
            ) if field["key"] != "gradient_checkpointing"],
        ),
        "fluxmusic_conditioning": policy_node_spec(
            node_type="fluxmusic_conditioning", title="FluxMusic Conditioning", description="CLAP-L and T5-XXL text conditioning.",
            backend=BACKEND, role="conditioning_policy", canvas_key="fluxmusic_conditioning", output_key="conditioning", output_label="conditioning", output_kind="conditioning",
            summary_fields=["caption_column"], fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "negative_prompt", "label": "Negative Prompt", "kind": "multiline", "section": "Guidance", "default": "low quality, gentle"},
            ],
        ),
        "fluxmusic_sampling": policy_node_spec(
            node_type="fluxmusic_sampling", title="FluxMusic Sampler", description="Euler rectified-flow sampling.",
            backend=BACKEND, role="sampler_policy", canvas_key="fluxmusic_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["sample_steps", "guidance_scale"], fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 10.0},
                {"key": "sample_steps", "label": "Flow Steps", "kind": "integer", "section": "Sampling", "default": 50},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 7.0},
                {"key": "candidates", "label": "Candidates", "kind": "integer", "section": "Sampling", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="FluxMusic Trainer", description="LoRA rectified-flow fine-tuning with AudioLDM2 latents.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["fluxmusic_conditioning"], "conditioning"), node_payload(definitions["fluxmusic_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["fluxmusic_conditioning"], "conditioning"), node_payload(definitions["fluxmusic_sampling"], "sampler")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "conditioning", "source_port": "conditioning", "target": "inference", "target_port": "conditioning"},
        {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    conditioning, sampler = _params(optional_inputs.get("conditioning")), _params(optional_inputs.get("sampler"))
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["trainer"]["gradient_checkpointing"] = False
    payload["fluxmusic"] = {
        "caption_column": str(conditioning.get("caption_column", "caption")),
        "negative_prompt": str(conditioning.get("negative_prompt", "low quality, gentle")),
        "duration_seconds": float(sampler.get("duration_seconds", 10.0)),
        "sample_steps": int(sampler.get("sample_steps", 50)),
        "guidance_scale": float(sampler.get("guidance_scale", 7.0)),
        "candidates": int(sampler.get("candidates", 1)),
    }
