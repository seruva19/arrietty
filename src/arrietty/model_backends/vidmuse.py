from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.vidmuse import RELEASE_TOKEN_RATE, validate_vidmuse_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params, required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "vidmuse"
GRAPH_NAME = "VidMuse"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.vidmuse", "train_vidmuse_lora"),
    "generate": ("native", "arrietty.training.vidmuse", "generate_vidmuse"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_vidmuse", "runtime_vidmuse", "trainer_vidmuse"
OUTPUT_SUFFIX = "node-vidmuse"
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
ADAPTER_TARGETS = "out_proj,linear1,linear2,to_qkv,query,key,value,final_linear,visual_feature_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
OPTIMIZER_OVERRIDES = {"learning_rate": 3.5e-5, "weight_decay": 0.1}
SCHEDULER_OVERRIDES = {"scheduler_type": "cosine", "warmup_steps": 4000}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
OPTIMIZATION_CAPABILITIES = {
    "precompute_vae_latents": True,
    "precompute_conditioning_embeddings": True,
}
READINESS = {
    "support": "implemented",
    "note": "Supports video-conditioned LoRA training and 32 kHz mono generation with the pinned release.",
    "terms": "CC-BY-NC-4.0 source terms are applied as the stricter release boundary; checkpoint card declares CC-BY-4.0.",
    "non_commercial": True,
}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "vidmuse_video", "vidmuse_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="VidMuse Model", description="Official released video-conditioned MusicGen checkpoint.", backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
            {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": "vidmuse", "options": ["vidmuse"]},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["vidmuse_checkpoints"]},
            {"key": "vendor_repo", "label": "VidMuse Reviewed Source", "kind": "path", "section": "Paths", "default": str((root / "vendor" / "VidMuse").resolve())},
            {"key": "audiocraft_vendor", "label": "AudioCraft Runtime", "kind": "path", "section": "Paths", "default": defaults["audiocraft_vendor"]},
        ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="VidMuse Runtime", description="Video-only LoRA runtime over the released 48-layer MusicGen decoder and LST fusion.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
        "vidmuse_video": policy_node_spec(node_type="vidmuse_video", title="VidMuse Video Conditioning", description="30-second local frames at 2 fps plus uniformly sampled whole-video frames.", backend=BACKEND, role="conditioning_policy", canvas_key="vidmuse_video", output_key="conditioning", output_label="conditioning", output_kind="conditioning", summary_fields=["video_column", "global_frames", "adaptation_scope"], fields=[
            {"key": "video_column", "label": "Video Column", "kind": "string", "section": "Manifest", "default": "video_path"},
            {"key": "video_path", "label": "Inference Video", "kind": "path", "section": "Inference", "default": ""},
            {"key": "fps", "label": "Local FPS", "kind": "integer", "section": "Conditioning", "default": 2},
            {"key": "global_frames", "label": "Global Frames", "kind": "integer", "section": "Conditioning", "default": 32, "help": "The release demo uses 32; the upstream training config used 64."},
            {"key": "adaptation_scope", "label": "LoRA Scope", "kind": "select", "section": "Adaptation", "default": "decoder_lstm", "options": ["decoder", "decoder_lstm"]},
        ]),
        "vidmuse_sampling": policy_node_spec(node_type="vidmuse_sampling", title="VidMuse Sampling", description="MusicGen sampling and official overlapping long-generation stride.", backend=BACKEND, role="sampler_policy", canvas_key="vidmuse_sampling", output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["duration_seconds", "extend_stride_seconds"], fields=[
            {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 30.0},
            {"key": "extend_stride_seconds", "label": "Long-generation Stride", "kind": "number", "section": "Sampling", "default": 29.5, "help": f"Use at least {1 / RELEASE_TOKEN_RATE:g} seconds and less than 30 seconds."},
            {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
            {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 250},
            {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.0},
            {"key": "guidance_scale", "label": "CFG", "kind": "number", "section": "Sampling", "default": 3.0},
        ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="VidMuse LoRA Trainer", description="Token cross-entropy training with decoder-only or decoder plus LST/fusion LoRA.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
            {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": True, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
        ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["vidmuse_video"], "conditioning"), node_payload(defs["vidmuse_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "conditioning", "source_port": "conditioning", "target": "inference", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    conditioning, sampler = params(optional_inputs.get("conditioning")), params(optional_inputs.get("sampler"))
    payload["trainer"]["vendor_repo"] = str(required_param(model_node, "vendor_repo"))
    payload["vidmuse"] = {
        "audiocraft_vendor": str(required_param(model_node, "audiocraft_vendor")),
        "video_column": str(conditioning.get("video_column", "video_path")),
        "video_path": str(conditioning.get("video_path", "")),
        "fps": int(conditioning.get("fps", 2)), "window_seconds": 30.0,
        "global_frames": int(conditioning.get("global_frames", 32)),
        "adaptation_scope": str(conditioning.get("adaptation_scope", "decoder_lstm")),
        "duration_seconds": float(sampler.get("duration_seconds", 30.0)),
        "extend_stride_seconds": float(sampler.get("extend_stride_seconds", 29.5)),
        "temperature": float(sampler.get("temperature", 1.0)), "top_k": int(sampler.get("top_k", 250)),
        "top_p": float(sampler.get("top_p", 0.0)), "guidance_scale": float(sampler.get("guidance_scale", 3.0)),
    }
    scope = payload["vidmuse"]["adaptation_scope"]
    payload["lora"]["target_modules"] = "out_proj,linear1,linear2" if scope == "decoder" else ADAPTER_TARGETS
