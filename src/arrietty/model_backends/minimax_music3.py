from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "minimax_music3"
GRAPH_NAME = "MiniMax Music 3"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.minimax_music3", "train_minimax_music3_lora"), "generate": ("native", "arrietty.training.minimax_music3", "generate_minimax_music3")}
MODEL_NODE_TYPE = "model_minimax_music3"
TRAINER_NODE_TYPE = "trainer_minimax_music3"
RUNTIME_NODE_TYPE = "runtime_minimax_music3"
OUTPUT_SUFFIX = "node-minimax-music3"
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
ADAPTER_TARGETS = ["to_qkv", "to_out", "proj", "project_in", "project_out"]
LORA_OVERRIDES = {"rank": 64, "alpha": 64, "dropout": 0.0}
OPTIMIZER_OVERRIDES = {"learning_rate": 5.0e-5, "weight_decay": 0.01}
SCHEDULER_OVERRIDES = {"scheduler_type": "cosine", "warmup_steps": 50}
CHECKPOINT_OVERRIDES = {"save_every": 50}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "minimax_music3_conditioning", "minimax_music3_training_target", "minimax_music3_rvq", TRAINER_NODE_TYPE]


def relocate_checkpoint_params(params: dict[str, Any], checkpoints_dir: Path) -> None:
    """Relocate only Music 3 asset fields present on a model node."""
    variant_dir = checkpoints_dir / "music3"
    replacements = {
        "dit_path": variant_dir / "diffusion_models" / "minimax_music3_dit_fp16.safetensors",
        "dav_decoder_path": variant_dir / "vae" / "minimax_music3_dav.safetensors",
        "dav_encoder_path": variant_dir / "official" / "dav.pth",
    }
    for key, value in replacements.items():
        if key in params:
            params[key] = str(value)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    project_root = Path(defaults["dataset_manifest"]).parents[1]
    checkpoint_root = project_root / "checkpoints" / BACKEND / "music3"
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="MiniMax Music 3 Model",
            description="Native Music 3 DiT and DAV training assets.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": "music3", "options": ["music3"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": str(checkpoint_root.parent)},
                {"key": "dit_path", "label": "DiT Checkpoint", "kind": "path", "section": "Assets", "default": str(checkpoint_root / "diffusion_models" / "minimax_music3_dit_fp16.safetensors")},
                {"key": "dav_decoder_path", "label": "DAV Decoder", "kind": "path", "section": "Assets", "default": str(checkpoint_root / "vae" / "minimax_music3_dav.safetensors")},
                {"key": "dav_encoder_path", "label": "DAV Encoder", "kind": "path", "section": "Assets", "default": str(checkpoint_root / "official" / "dav.pth")},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="MiniMax Music 3 Runtime",
            description="Caching, block-swap and LoRA execution policy.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=200, batch_size_default=1, grad_accum_default=1, auto_download_default=True),
        ),
        "minimax_music3_conditioning": policy_node_spec(
            node_type="minimax_music3_conditioning",
            title="Music 3 Conditioning",
            description="Manifest caption/lyrics mapping and sampling controls.",
            backend=BACKEND,
            role="conditioning_policy",
            canvas_key="minimax_music3_conditioning",
            output_key="conditioning",
            output_label="conditioning",
            output_kind="conditioning",
            summary_fields=["caption_column", "lyrics_column", "duration_seconds"],
            fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Dataset", "default": "lyrics"},
                {"key": "duration_seconds", "label": "Sample Duration", "kind": "number", "section": "Sampling", "default": 10.0},
                {"key": "inference_steps", "label": "Inference Steps", "kind": "number", "section": "Sampling", "default": 30},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 1.7},
            ],
        ),
        "minimax_music3_rvq": policy_node_spec(
            node_type="minimax_music3_rvq",
            title="Music 3 AR Model / Adapter",
            description="Select the autoregressive base model and an optional AR LoRA.",
            backend=BACKEND,
            role="adapter_source",
            canvas_key="minimax_music3_rvq",
            output_key="rvq_adapter",
            output_label="AR model / adapter",
            output_kind="rvq_adapter",
            summary_fields=["ar_model", "ar_adapter_path"],
            fields=[
                {"key": "ar_adapter_path", "label": "AR LoRA", "kind": "path", "section": "Autoregressive", "default": ""},
                {"key": "ar_model", "label": "AR Model", "kind": "string", "section": "Autoregressive", "default": "MiniMaxAI/MiniMax-Music3"},
            ],
        ),
        "minimax_music3_training_target": policy_node_spec(
            node_type="minimax_music3_training_target",
            title="Music 3 Training Target",
            description="Choose renderer, autoregressive, or joint LoRA training with exact eight-codebook targets.",
            backend=BACKEND,
            role="training_target_policy",
            canvas_key="minimax_music3_training_target",
            output_key="training_target",
            output_label="training target",
            output_kind="training_target_policy",
            summary_fields=["training_components", "rvq_tokens_column"],
            fields=[
                {"key": "training_components", "label": "Components", "kind": "select", "section": "Training", "default": "renderer", "options": ["renderer", "autoregressive", "joint"]},
                {"key": "rvq_tokens_column", "label": "RVQ Tokens Column", "kind": "string", "section": "Dataset", "default": "rvq_tokens_path", "help": "Manifest column containing exact [frames, 8] RVQ token arrays."},
                {"key": "ar_target_modules", "label": "AR LoRA Targets", "kind": "multiline", "section": "Adapter", "default": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"},
                {"key": "train_depth_decoder", "label": "Train Local Decoder", "kind": "boolean", "section": "Adapter", "default": True},
                {"key": "ar_learning_rate", "label": "AR Learning Rate", "kind": "number", "section": "Optimization", "default": 2.0e-5, "min": 1.0e-8, "max": 1.0e-2, "step": 1.0e-6},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="MiniMax Music 3 Trainer",
            description="DAV caching followed by DiT LoRA training and adapter sampling.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "rvq_adapter", "label": "RVQ/AR adapter", "kind": "rvq_adapter", "required": False, "allowed_source_roles": ["adapter_source"], "allowed_source_backends": [BACKEND]},
                {"key": "training_target", "label": "training target", "kind": "training_target_policy", "required": False, "allowed_source_roles": ["training_target_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["minimax_music3_conditioning"], "conditioning"),
        node_payload(definitions["minimax_music3_training_target"], "training-target"),
        node_payload(definitions["minimax_music3_rvq"], "rvq-adapter"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"},
        {"source": "rvq-adapter", "source_port": "rvq_adapter", "target": "trainer", "target_port": "rvq_adapter"},
        {"source": "training-target", "source_port": "training_target", "target": "trainer", "target_port": "training_target"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    del output_dir
    conditioning = _params(optional_inputs.get("conditioning"))
    rvq = _params(optional_inputs.get("rvq_adapter"))
    training_target = _params(optional_inputs.get("training_target"))
    raw_ar_targets = training_target.get("ar_target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ar_targets = [str(item).strip() for item in (raw_ar_targets if isinstance(raw_ar_targets, list) else str(raw_ar_targets).replace("\n", ",").split(",")) if str(item).strip()]
    payload[BACKEND] = {
        "dit_path": _required_param(model_node, "dit_path"),
        "dav_decoder_path": _required_param(model_node, "dav_decoder_path"),
        "dav_encoder_path": _required_param(model_node, "dav_encoder_path"),
        "rvq_encoder_path": str(rvq.get("rvq_encoder_path", "") or "") or None,
        "ar_adapter_path": str(rvq.get("ar_adapter_path", "") or "") or None,
        "ar_model": str(rvq.get("ar_model", "MiniMaxAI/MiniMax-Music3")),
        "training_components": str(training_target.get("training_components", "renderer")),
        "rvq_tokens_column": str(training_target.get("rvq_tokens_column", "rvq_tokens_path")),
        "ar_target_modules": ar_targets,
        "train_depth_decoder": bool(training_target.get("train_depth_decoder", True)),
        "ar_learning_rate": float(training_target.get("ar_learning_rate", 2.0e-5)),
        "caption_column": str(conditioning.get("caption_column", "caption")),
        "lyrics_column": str(conditioning.get("lyrics_column", "lyrics")),
        "duration_seconds": float(conditioning.get("duration_seconds", 10.0)),
        "inference_steps": int(conditioning.get("inference_steps", 30)),
        "guidance_scale": float(conditioning.get("guidance_scale", 1.7)),
    }
