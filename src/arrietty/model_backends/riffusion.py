from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.riffusion import validate_riffusion_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "riffusion", "Riffusion"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.riffusion", "train_riffusion_lora"),
    "generate": ("native", "arrietty.training.riffusion", "generate_riffusion"),
}
MODEL_NODE_TYPE = "model_riffusion"
RUNTIME_NODE_TYPE = "runtime_riffusion"
TRAINER_NODE_TYPE = "trainer_riffusion"
OUTPUT_SUFFIX = "node-riffusion"
# Stable Diffusion 1.x attention projection names for the UNet.
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "riffusion_spectrogram",
    "riffusion_sampling",
    "riffusion_renderer",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Text-to-music generates a mel spectrogram image with Stable Diffusion 1.5 and reconstructs audio with "
        "Griffin-Lim. Spectrogram settings are part of the adapter contract, and an adapter is valid only for "
        "the geometry recorded with it."
    ),
    "terms": "CreativeML OpenRAIL-M (weights); MIT (upstream code)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("spectrogram", "preprocess"), ("sampling", "sampler"), ("renderer", "renderer"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Riffusion Model",
            description=(
                "Stable Diffusion 1.5 whose images are mel spectrograms. The UNet, VAE "
                "and CLIP text encoder are the stock ones; what is different is only "
                "what the pixels mean."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "riffusion-base", "options": ["riffusion-base"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["riffusion_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Riffusion Runtime",
            description=(
                "Epochs, batch size and device. One example is a fixed-size image, so "
                "memory per step does not vary with the dataset."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8, auto_download_default=True
            ),
        ),
        "riffusion_spectrogram": policy(
            node_type="riffusion_spectrogram", title="Riffusion Spectrogram",
            description=(
                "The STFT and mel geometry that defines what a pixel means. These are "
                "the released settings; changing them for the released weights trains "
                "cleanly and generates noise, so change them only for a checkpoint "
                "retrained on the new geometry."
            ),
            role="preprocess_policy", canvas_key="riffusion_spectrogram",
            output_key="preprocess", output_label="spectrogram", output_kind="preprocess",
            summary_fields=["image_width", "num_frequencies", "sample_rate"],
            fields=[
                {"key": "sample_rate", "label": "Sample Rate", "kind": "integer",
                 "section": "Spectrogram", "default": 44100},
                {"key": "step_size_ms", "label": "Hop (ms)", "kind": "integer",
                 "section": "Spectrogram", "default": 10},
                {"key": "window_duration_ms", "label": "Window (ms)", "kind": "integer",
                 "section": "Spectrogram", "default": 100},
                {"key": "padded_duration_ms", "label": "Padded Window (ms)", "kind": "integer",
                 "section": "Spectrogram", "default": 400},
                {"key": "num_frequencies", "label": "Mel Bins (image height)", "kind": "integer",
                 "section": "Spectrogram", "default": 512},
                {"key": "image_width", "label": "Time Steps (image width)", "kind": "integer",
                 "section": "Spectrogram", "default": 512},
                {"key": "min_frequency", "label": "Lowest Frequency (Hz)", "kind": "integer",
                 "section": "Mel Scale", "default": 0},
                {"key": "max_frequency", "label": "Highest Frequency (Hz)", "kind": "integer",
                 "section": "Mel Scale", "default": 10000},
                {"key": "power_for_image", "label": "Contrast Curve", "kind": "number",
                 "section": "Mel Scale", "default": 0.25},
                {"key": "stereo", "label": "Stereo", "kind": "boolean",
                 "section": "Mel Scale", "default": False},
                {"key": "audio_column", "label": "Audio Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "caption_column", "label": "Caption Column", "kind": "text",
                 "section": "Dataset", "default": "caption"},
            ],
        ),
        "riffusion_sampling": policy(
            node_type="riffusion_sampling", title="Riffusion Sampler",
            description=(
                "Diffusion sampling controls. The clip length is not here: it follows "
                "from the image width and the hop on the Spectrogram node."
            ),
            role="sampler_policy", canvas_key="riffusion_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["num_inference_steps", "guidance_scale"],
            fields=[
                {"key": "prompt", "label": "Prompt", "kind": "text", "section": "Sampling", "default": ""},
                {"key": "negative_prompt", "label": "Negative Prompt", "kind": "text",
                 "section": "Sampling", "default": ""},
                {"key": "num_inference_steps", "label": "Denoising Steps", "kind": "integer",
                 "section": "Sampling", "default": 50},
                {"key": "guidance_scale", "label": "Guidance Scale", "kind": "number",
                 "section": "Sampling", "default": 7.0},
            ],
        ),
        "riffusion_renderer": policy(
            node_type="riffusion_renderer", title="Riffusion Renderer",
            description=(
                "Phase reconstruction. The model predicts magnitudes only, so the phase "
                "is estimated by Griffin-Lim; more iterations cost time and reduce the "
                "metallic artefacts."
            ),
            role="renderer_policy", canvas_key="riffusion_renderer",
            output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["num_griffin_lim_iters"],
            fields=[
                {"key": "num_griffin_lim_iters", "label": "Griffin-Lim Iterations", "kind": "integer",
                 "section": "Playback", "default": 32},
                {"key": "max_value", "label": "Decode Gain", "kind": "number",
                 "section": "Playback", "default": 30000000.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Riffusion LoRA Trainer",
            description=(
                "Latent diffusion noise prediction over spectrogram images. The VAE and "
                "the text encoder stay frozen; LoRA touches the UNet attention only."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "preprocess", "label": "spectrogram", "kind": "preprocess", "required": True,
                 "allowed_source_roles": ["preprocess_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("riffusion_"))
        for key in ("riffusion_spectrogram", "riffusion_sampling", "riffusion_renderer")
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
    spectrogram = params(optional_inputs.get("preprocess"))
    sampler = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["riffusion"] = {
        "sample_rate": int(spectrogram.get("sample_rate", 44100)),
        "step_size_ms": int(spectrogram.get("step_size_ms", 10)),
        "window_duration_ms": int(spectrogram.get("window_duration_ms", 100)),
        "padded_duration_ms": int(spectrogram.get("padded_duration_ms", 400)),
        "num_frequencies": int(spectrogram.get("num_frequencies", 512)),
        "image_width": int(spectrogram.get("image_width", 512)),
        "min_frequency": int(spectrogram.get("min_frequency", 0)),
        "max_frequency": int(spectrogram.get("max_frequency", 10000)),
        "power_for_image": float(spectrogram.get("power_for_image", 0.25)),
        "stereo": bool(spectrogram.get("stereo", False)),
        "audio_column": str(spectrogram.get("audio_column", "audio_path")),
        "caption_column": str(spectrogram.get("caption_column", "caption")),
        "prompt": str(sampler.get("prompt", "")),
        "negative_prompt": str(sampler.get("negative_prompt", "")),
        "num_inference_steps": int(sampler.get("num_inference_steps", 50)),
        "guidance_scale": float(sampler.get("guidance_scale", 7.0)),
        "num_griffin_lim_iters": int(renderer.get("num_griffin_lim_iters", 32)),
        "max_value": float(renderer.get("max_value", 30e6)),
    }
