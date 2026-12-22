from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "songgen"
GRAPH_NAME = "SongGen"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.songgen", "train_songgen_lora"), "generate": ("native", "arrietty.training.songgen", "generate_songgen")}
MODEL_NODE_TYPE = "model_songgen"
TRAINER_NODE_TYPE = "trainer_songgen"
RUNTIME_NODE_TYPE = "runtime_songgen"
OUTPUT_SUFFIX = "node-songgen"
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, out_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "songgen_conditioning", "songgen_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="SongGen Model", description="SongGen mixed or dual-track song generation.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Architecture", "kind": "select", "section": "Model", "default": "mixed_pro", "options": ["mixed_pro", "interleaving_A_V"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["songgen_checkpoints"]},
                {"key": "vendor_repo", "label": "SongGen Source", "kind": "path", "section": "Paths", "default": defaults["songgen_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="SongGen Runtime", description="PEFT training and XCodec execution policy.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=5, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "songgen_conditioning": policy_node_spec(
            node_type="songgen_conditioning", title="SongGen Lyrics + Tracks", description="Manifest columns for captions, lyrics, vocals, and accompaniment.",
            backend=BACKEND, role="tags_policy", canvas_key="songgen_conditioning", output_key="tags", output_label="conditioning", output_kind="tags",
            summary_fields=["caption_column", "lyrics_column"], fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Dataset", "default": "lyrics"},
                {"key": "vocal_audio_column", "label": "Vocal Track Column", "kind": "string", "section": "Dual Track", "default": "vocal_audio_path"},
                {"key": "accompaniment_audio_column", "label": "Accompaniment Column", "kind": "string", "section": "Dual Track", "default": "accompaniment_audio_path"},
            ],
        ),
        "songgen_sampling": policy_node_spec(
            node_type="songgen_sampling", title="SongGen Sampling", description="Generation uses a fixed token budget within the duration and token limits. Dual-track output uses twice as many token positions per second.", backend=BACKEND,
            role="sampler_policy", canvas_key="songgen_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["duration_seconds", "max_new_tokens"], fields=[
                {"key": "duration_seconds", "label": "Maximum Duration", "kind": "number", "section": "Sampling", "default": 30.0},
                {"key": "max_new_tokens", "label": "Max Audio Tokens", "kind": "integer", "section": "Sampling", "default": 1500},
                {"key": "do_sample", "label": "Sample", "kind": "boolean", "section": "Sampling", "default": True},
                {"key": "guidance_scale", "label": "Guidance (upstream off)", "kind": "number", "section": "Sampling", "default": 1.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="SongGen Trainer", description="Decoder-attention LoRA with reusable XCodec/text cache.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "tags", "label": "conditioning", "kind": "tags", "required": False, "training_only": True, "allowed_source_roles": ["tags_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["songgen_conditioning"], "tags"), node_payload(definitions["songgen_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "tags", "source_port": "tags", "target": "trainer", "target_port": "tags"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions["songgen_sampling"], "sampler")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    def value(port: str, key: str, default: Any) -> Any:
        return _params(optional_inputs.get(port)).get(key, default)
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["songgen"] = {
        "caption_column": str(value("tags", "caption_column", "caption")),
        "lyrics_column": str(value("tags", "lyrics_column", "lyrics")),
        "vocal_audio_column": str(value("tags", "vocal_audio_column", "vocal_audio_path")),
        "accompaniment_audio_column": str(value("tags", "accompaniment_audio_column", "accompaniment_audio_path")),
        "duration_seconds": float(value("sampler", "duration_seconds", 30.0)),
        "max_new_tokens": int(value("sampler", "max_new_tokens", 1500)),
        "do_sample": bool(value("sampler", "do_sample", True)),
        "guidance_scale": float(value("sampler", "guidance_scale", 1.0)),
    }
