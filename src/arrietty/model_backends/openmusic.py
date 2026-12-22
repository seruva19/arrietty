from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "openmusic"
GRAPH_NAME = "OpenMusic"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.openmusic", "train_openmusic_lora"),
    "generate": ("native", "arrietty.training.openmusic", "generate_openmusic"),
}
MODEL_NODE_TYPE = "model_openmusic"
TRAINER_NODE_TYPE = "trainer_openmusic"
RUNTIME_NODE_TYPE = "runtime_openmusic"
OUTPUT_SUFFIX = "node-openmusic"
CLIP_WINDOW_OVERRIDES = {"max_duration": 10.24}
ADAPTER_TARGETS = "qkv, q_linear, kv_linear, proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "openmusic_quality", "openmusic_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="OpenMusic Model", description="QA-MDT quality-aware text-to-music diffusion.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Architecture", "kind": "select", "section": "Model", "default": "qa_mdt", "options": ["qa_mdt"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["openmusic_checkpoints"]},
                {"key": "vendor_repo", "label": "OpenMusic Source", "kind": "path", "section": "Paths", "default": defaults["openmusic_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="OpenMusic Runtime", description="Unified-environment QA-MDT LoRA runtime.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=5, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "openmusic_quality": policy_node_spec(
            node_type="openmusic_quality", title="OpenMusic Quality", description="Caption and perceptual-quality conditioning.",
            backend=BACKEND, role="tags_policy", canvas_key="openmusic_quality", output_key="tags", output_label="quality", output_kind="tags",
            summary_fields=["caption_column", "default_mos"], fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "mos_column", "label": "MOS Column", "kind": "string", "section": "Dataset", "default": "mos"},
                {"key": "default_mos", "label": "Default Quality", "kind": "integer", "section": "Quality", "default": 5},
            ],
        ),
        "openmusic_sampling": policy_node_spec(
            node_type="openmusic_sampling", title="OpenMusic Sampler", description="DDIM/PLMS quality-aware sampling.",
            backend=BACKEND, role="sampler_policy", canvas_key="openmusic_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["ddim_steps", "guidance_scale"], fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 10.24},
                {"key": "ddim_steps", "label": "DDIM Steps", "kind": "integer", "section": "Sampling", "default": 100},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.5},
                {"key": "candidates", "label": "Candidates", "kind": "integer", "section": "Sampling", "default": 1},
                {"key": "use_plms", "label": "Use PLMS", "kind": "boolean", "section": "Sampling", "default": False},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="OpenMusic Trainer", description="LoRA over QA-MDT self/cross-attention with cached mel latents.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "tags", "label": "quality", "kind": "tags", "required": False, "allowed_source_roles": ["tags_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["openmusic_quality"], "tags"), node_payload(definitions["openmusic_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "tags", "source_port": "tags", "target": "trainer", "target_port": "tags"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["openmusic_quality"], "tags"), node_payload(definitions["openmusic_sampling"], "sampler")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "tags", "source_port": "tags", "target": "inference", "target_port": "tags"},
        {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    def value(port: str, key: str, default: Any) -> Any:
        return _params(optional_inputs.get(port)).get(key, default)
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["openmusic"] = {
        "caption_column": str(value("tags", "caption_column", "caption")),
        "mos_column": str(value("tags", "mos_column", "mos")),
        "default_mos": int(value("tags", "default_mos", 5)),
        "duration_seconds": float(value("sampler", "duration_seconds", 10.24)),
        "ddim_steps": int(value("sampler", "ddim_steps", 100)),
        "guidance_scale": float(value("sampler", "guidance_scale", 3.5)),
        "candidates": int(value("sampler", "candidates", 1)),
        "use_plms": bool(value("sampler", "use_plms", False)),
    }
