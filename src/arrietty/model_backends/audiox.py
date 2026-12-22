from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.audiox import (
    ADAPTER_TARGETS,
    CONDITION_SECONDS,
    SAMPLERS,
    SAMPLE_RATE,
    SAMPLE_SIZE,
    VARIANTS,
    validate_audiox_config as CONFIG_VALIDATOR,  # noqa: F401 - graph discovery
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND, GRAPH_NAME = "audiox", "AudioX Base"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.audiox", "train_audiox_lora"),
    "generate": ("native", "arrietty.training.audiox", "generate_audiox"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_audiox", "runtime_audiox", "trainer_audiox"
OUTPUT_SUFFIX = "node-audiox"
CLIP_WINDOW_OVERRIDES = {"max_duration": SAMPLE_SIZE / SAMPLE_RATE}
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "dropout": 0.0, "target_modules": ",".join(ADAPTER_TARGETS)}
CHECKPOINT_OVERRIDES = {"save_every": 1}
ASSET_OVERRIDES = {"download_checkpoints": True}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "audiox_data", "audiox_prompt", "audiox_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Supports LoRA training and base or adapter WAV generation with pinned AudioX Base assets. Music quality and low-memory operation depend on the selected hardware and configuration.",
    "terms": "Pinned author source and weights are CC-BY-NC-4.0; non-commercial use only.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"num_workers": False}
RUNTIME_OVERRIDES = {"precision": "fp32"}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="AudioX Base Model",
            description="Pinned author AudioX Base release; 44.1 kHz stereo, about 11-second output.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Converted Assets", "kind": "path", "section": "Paths", "default": defaults.get("audiox_checkpoints", "checkpoints/audiox")},
                {"key": "vendor_repo", "label": "Pinned AudioX Source", "kind": "path", "section": "Paths", "default": None},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="AudioX Runtime",
            description="Native text-conditioned AudioX Base LoRA runtime.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=4, include_memory=False),
        ),
        "audiox_data": policy(
            node_type="audiox_data", title="AudioX Data", description="Manifest target audio and caption; video/audio columns are reserved and must be empty.",
            role="data_policy", canvas_key="audiox_data", output_key="data", output_label="AudioX data", output_kind="data",
            summary_fields=["target_audio_column", "caption_column"], fields=[
                {"key": "target_audio_column", "label": "Target Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
                {"key": "video_column", "label": "Video Column", "kind": "string", "section": "Manifest", "default": "video_path"},
                {"key": "audio_condition_column", "label": "Audio Condition Column", "kind": "string", "section": "Manifest", "default": "audio_condition_path"},
            ],
        ),
        "audiox_prompt": policy(
            node_type="audiox_prompt", title="AudioX Multimodal Prompt", description="Text conditioning (10 seconds); video and audio conditioning are unsupported.",
            role="prompt_policy", canvas_key="audiox_prompt", output_key="prompt", output_label="multimodal prompt", output_kind="prompt",
            summary_fields=["prompt", "video_path", "audio_condition_path"], fields=[
                {"key": "prompt", "label": "Text Prompt", "kind": "multiline", "section": "Prompt", "default": "A rhythmic instrumental electronic music loop"},
                {"key": "video_path", "label": "Video Path", "kind": "path", "section": "Conditioning", "default": ""},
                {"key": "audio_condition_path", "label": "Audio Condition Path", "kind": "path", "section": "Conditioning", "default": ""},
                {"key": "conditioning_seconds", "label": "Conditioning Seconds", "kind": "number", "section": "Conditioning", "default": CONDITION_SECONDS, "min": CONDITION_SECONDS, "max": CONDITION_SECONDS},
            ],
        ),
        "audiox_sampling": policy(
            node_type="audiox_sampling", title="AudioX Sampler", description="Author sampler and sigma controls; init-audio/inpainting fields are reserved and rejected by this runtime.",
            role="sampler_policy", canvas_key="audiox_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["steps", "cfg_scale", "sampler_type", "seed"], fields=[
                {"key": "steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 250, "min": 1},
                {"key": "cfg_scale", "label": "CFG", "kind": "number", "section": "Guidance", "default": 7.0, "min": 0.01},
                {"key": "sampler_type", "label": "Sampler", "kind": "select", "section": "Sampling", "default": "dpmpp-3m-sde", "options": list(SAMPLERS)},
                {"key": "sigma_min", "label": "Sigma Min", "kind": "number", "section": "Sampling", "default": 0.3},
                {"key": "sigma_max", "label": "Sigma Max", "kind": "number", "section": "Sampling", "default": 500.0},
                {"key": "seed", "label": "Seed", "kind": "integer", "section": "Sampling", "default": 0},
                {"key": "init_audio_path", "label": "Init Audio", "kind": "path", "section": "Inpainting", "default": ""},
                {"key": "init_noise_level", "label": "Init Noise", "kind": "number", "section": "Inpainting", "default": 1.0, "min": 0.01, "max": 1.0},
                {"key": "mask_cropfrom", "label": "Mask Crop From (%)", "kind": "number", "section": "Inpainting", "default": None},
                {"key": "mask_pastefrom", "label": "Mask Paste From (%)", "kind": "number", "section": "Inpainting", "default": None},
                {"key": "mask_pasteto", "label": "Mask Paste To (%)", "kind": "number", "section": "Inpainting", "default": None},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="AudioX Base LoRA Trainer",
            description="LoRA training restricted to self_attn.to_qkv.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "data", "label": "AudioX data", "kind": "data", "required": True, "training_only": True, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "multimodal prompt", "kind": "prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["audiox_data"], "data"), node_payload(defs["audiox_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["audiox_prompt"], "prompt"), node_payload(defs["audiox_sampling"], "sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}, {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"}, {"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, prompt, sampler = params(optional_inputs.get("data")), params(optional_inputs.get("prompt")), params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ",".join(ADAPTER_TARGETS)
    payload["audiox"] = {
        "target_audio_column": str(data.get("target_audio_column", "audio_path")),
        "caption_column": str(data.get("caption_column", "caption")),
        "video_column": str(data.get("video_column", "video_path")),
        "audio_condition_column": str(data.get("audio_condition_column", "audio_condition_path")),
        "prompt": str(prompt.get("prompt", "A rhythmic instrumental electronic music loop")),
        "video_path": prompt.get("video_path") or None,
        "audio_condition_path": prompt.get("audio_condition_path") or None,
        "conditioning_seconds": float(prompt.get("conditioning_seconds", CONDITION_SECONDS)),
        "steps": int(sampler.get("steps", 250)), "cfg_scale": float(sampler.get("cfg_scale", 7.0)),
        "sampler_type": str(sampler.get("sampler_type", "dpmpp-3m-sde")),
        "sigma_min": float(sampler.get("sigma_min", 0.3)), "sigma_max": float(sampler.get("sigma_max", 500.0)),
        "seed": int(sampler.get("seed", 0)), "init_audio_path": sampler.get("init_audio_path") or None,
        "init_noise_level": float(sampler.get("init_noise_level", 1.0)),
        "mask_cropfrom": sampler.get("mask_cropfrom"), "mask_pastefrom": sampler.get("mask_pastefrom"), "mask_pasteto": sampler.get("mask_pasteto"),
    }

