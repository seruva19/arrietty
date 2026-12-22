from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.graph_backend_helpers import params as _params
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "musicgen"
GRAPH_NAME = "MusicGen"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.musicgen", "train_musicgen_lora"), "generate": ("native", "arrietty.training.musicgen", "generate_musicgen")}
MODEL_NODE_TYPE = "model_musicgen"
TRAINER_NODE_TYPE = "trainer_musicgen"
RUNTIME_NODE_TYPE = "runtime_musicgen"
OUTPUT_SUFFIX = "node-musicgen"
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, out_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musicgen_conditioning", "musicgen_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MusicGen Model",
            description="Meta MusicGen text-to-music and melody-conditioned checkpoints.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": "musicgen-small", "options": ["musicgen-small", "musicgen-medium", "musicgen-large", "musicgen-melody", "musicgen-melody-large", "musicgen-stereo-small"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["musicgen_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MusicGen Runtime", description="Execution policy for native PEFT training.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "musicgen_conditioning": policy_node_spec(
            node_type="musicgen_conditioning", title="MusicGen Conditioning",
            description="Caption and optional melody-audio manifest columns.", backend=BACKEND,
            role="tags_policy", canvas_key="musicgen_conditioning", output_key="tags", output_label="conditioning", output_kind="tags",
            summary_fields=["caption_column", "melody_audio_column"], fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "melody_audio_column", "label": "Melody Audio Column", "kind": "string", "section": "Dataset", "default": "melody_audio_path"},
            ],
        ),
        "musicgen_sampling": policy_node_spec(
            node_type="musicgen_sampling", title="MusicGen Sampling", description="Generation duration and sampling controls.",
            backend=BACKEND, role="sampler_policy", canvas_key="musicgen_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["duration_seconds", "temperature", "top_k"], fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 10.0},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_k", "label": "Top K", "kind": "number", "section": "Sampling", "default": 250},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MusicGen Trainer", description="Native Transformers/PEFT decoder LoRA training.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "tags", "label": "conditioning", "kind": "tags", "required": False, "training_only": True, "allowed_source_roles": ["tags_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["musicgen_conditioning"], "tags"), node_payload(definitions["musicgen_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "tags", "source_port": "tags", "target": "trainer", "target_port": "tags"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["musicgen_sampling"], "sampler")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    def value(port: str, key: str, default: Any) -> Any:
        return _params(optional_inputs.get(port)).get(key, default)
    payload["musicgen"] = {
        "caption_column": str(value("tags", "caption_column", "caption")),
        "melody_audio_column": str(value("tags", "melody_audio_column", "melody_audio_path")),
        "duration_seconds": float(value("sampler", "duration_seconds", 10.0)),
        "temperature": float(value("sampler", "temperature", 1.0)),
        "top_k": int(value("sampler", "top_k", 250)),
        "guidance_scale": float(value("sampler", "guidance_scale", 3.0)),
    }
