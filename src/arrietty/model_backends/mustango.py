from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "mustango"
GRAPH_NAME = "Mustango"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.mustango", "train_mustango_lora"),
    "generate": ("native", "arrietty.training.mustango", "generate_mustango"),
}
MODEL_NODE_TYPE = "model_mustango"
TRAINER_NODE_TYPE = "trainer_mustango"
RUNTIME_NODE_TYPE = "runtime_mustango"
OUTPUT_SUFFIX = "node-mustango"
CLIP_WINDOW_OVERRIDES = {"max_duration": 10.0}
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "mustango_controls", "mustango_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Mustango Model", description="Controllable text-to-music latent diffusion.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Architecture", "kind": "select", "section": "Model", "default": "mustango", "options": ["mustango", "mustango-pretrained"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["mustango_checkpoints"]},
                {"key": "vendor_repo", "label": "Mustango Source", "kind": "path", "section": "Paths", "default": defaults["mustango_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Mustango Runtime", description="Shared-environment diffusion runtime.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "mustango_controls": policy_node_spec(
            node_type="mustango_controls", title="Mustango Controls", description="Beat and chord conditioning columns.",
            backend=BACKEND, role="conditioning_policy", canvas_key="mustango_controls", output_key="conditioning", output_label="controls", output_kind="conditioning",
            summary_fields=["beats_column", "chords_column"], fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "beats_column", "label": "Beats Column", "kind": "string", "section": "Dataset", "default": "beats"},
                {"key": "chords_column", "label": "Chords Column", "kind": "string", "section": "Dataset", "default": "chords"},
                {"key": "chord_times_column", "label": "Chord Times", "kind": "string", "section": "Dataset", "default": "chord_times"},
                {"key": "predict_controls", "label": "Predict Missing Controls", "kind": "boolean", "section": "Conditioning", "default": True},
            ],
        ),
        "mustango_sampling": policy_node_spec(
            node_type="mustango_sampling", title="Mustango Sampler", description="Diffusion generation controls.",
            backend=BACKEND, role="sampler_policy", canvas_key="mustango_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["inference_steps", "guidance_scale"], fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 10.0},
                {"key": "inference_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 100},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.0},
                {"key": "candidates", "label": "Candidates", "kind": "integer", "section": "Sampling", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Mustango Trainer", description="LoRA fine-tuning of the music-conditioned diffusion UNet.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "conditioning", "label": "controls", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["mustango_controls"], "conditioning"), node_payload(definitions["mustango_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["mustango_controls"], "conditioning"), node_payload(definitions["mustango_sampling"], "sampler")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "conditioning", "source_port": "conditioning", "target": "inference", "target_port": "conditioning"},
        {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    conditioning = _params(optional_inputs.get("conditioning"))
    sampler = _params(optional_inputs.get("sampler"))
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["mustango"] = {
        "caption_column": str(conditioning.get("caption_column", "caption")),
        "beats_column": str(conditioning.get("beats_column", "beats")),
        "chords_column": str(conditioning.get("chords_column", "chords")),
        "chord_times_column": str(conditioning.get("chord_times_column", "chord_times")),
        "predict_controls": bool(conditioning.get("predict_controls", True)),
        "duration_seconds": float(sampler.get("duration_seconds", 10.0)),
        "inference_steps": int(sampler.get("inference_steps", 100)),
        "guidance_scale": float(sampler.get("guidance_scale", 3.0)),
        "candidates": int(sampler.get("candidates", 1)),
    }
