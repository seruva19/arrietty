from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.spectrogram_diffusion import (  # noqa: F401
    EXAMPLE_SOURCE,
    validate_spectrogram_diffusion_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "spectrogram_diffusion", "Spectrogram Diffusion"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.spectrogram_diffusion", "train_spectrogram_diffusion_lora"),
    "generate": ("native", "arrietty.training.spectrogram_diffusion", "generate_spectrogram_diffusion"),
}
MODEL_NODE_TYPE = "model_spectrogram_diffusion"
RUNTIME_NODE_TYPE = "runtime_spectrogram_diffusion"
TRAINER_NODE_TYPE = "trainer_spectrogram_diffusion"
OUTPUT_SUFFIX = "node-spectrogram-diffusion"
# The decoder's attention covers 144 tensors. The two encoders use
# `q / k / v / o` instead - a different naming in the same repository - and are frozen,
# so targeting those would match nothing here.
ADAPTER_TARGETS = "to_q,to_k,to_v"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "spectrogram_diffusion_data",
    "spectrogram_diffusion_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "A neural synthesiser that renders a score to audio with a model. Training needs paired MIDI and its "
        "recording. The released checkpoint uses a deprecated diffusers interface with compatibility handling."
    ),
    "terms": "Apache-2.0 (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Spectrogram Diffusion Model",
            description=(
                "Two encoders, a diffusion decoder over log-mel segments, and a MelGAN "
                "vocoder. The score conditions the decoder; the previous segment keeps "
                "the seams continuous."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "music-spectrogram-diffusion",
                 "options": ["music-spectrogram-diffusion"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["spectrogram_diffusion_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Spectrogram Diffusion Runtime",
            description=(
                "Epochs, batch size and device. One example is a single 5.12-second "
                "segment, so a piece contributes as many examples as it has segments."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8, auto_download_default=True
            ),
        ),
        "spectrogram_diffusion_data": policy(
            node_type="spectrogram_diffusion_data", title="Spectrogram Diffusion Pairing",
            description=(
                "Paired data: a score and the recording of it, with the audio as the "
                "target. Segment i of the score must be segment i of the audio, so the "
                "mel front-end is upstream's own rather than an approximation."
            ),
            role="symbolic_data_policy", canvas_key="spectrogram_diffusion_data",
            output_key="symbolic_data", output_label="pairing", output_kind="symbolic_data",
            summary_fields=["midi_column", "audio_column", "max_segments"],
            fields=[
                {"key": "midi_column", "label": "Score Column", "kind": "text",
                 "section": "Dataset", "default": "midi_path"},
                {"key": "audio_column", "label": "Recording Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "max_segments", "label": "Segments per Piece", "kind": "integer",
                 "section": "Training", "default": 4},
                {"key": "context_conditioning", "label": "Condition on the Previous Segment",
                 "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "spectrogram_diffusion_sampling": policy(
            node_type="spectrogram_diffusion_sampling", title="Spectrogram Diffusion Renderer",
            description=(
                "How the score is rendered. There is no prompt: the score IS the "
                "conditioning, so the only controls are how long to render and how many "
                "denoising steps to spend on each segment."
            ),
            role="sampler_policy", canvas_key="spectrogram_diffusion_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["num_inference_steps", "max_generated_segments"],
            fields=[
                {"key": "midi_source", "label": "Score to Render", "kind": "path",
                 "section": "Rendering", "default": EXAMPLE_SOURCE},
                {"key": "max_generated_segments", "label": "Segments (0 = whole score)",
                 "kind": "integer", "section": "Rendering", "default": 1},
                {"key": "num_inference_steps", "label": "Denoising Steps", "kind": "integer",
                 "section": "Sampling", "default": 100},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Spectrogram Diffusion LoRA Trainer",
            description=(
                "DDPM noise prediction over log-mel segments. LoRA touches the decoder "
                "only; the two encoders are what the conditioning means and stay frozen."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "pairing", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("spectrogram_diffusion_"))
        for key in ("spectrogram_diffusion_data", "spectrogram_diffusion_sampling")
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
    data = params(optional_inputs.get("symbolic_data"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["spectrogram_diffusion"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "audio_column": str(data.get("audio_column", "audio_path")),
        "max_segments": int(data.get("max_segments", 4)),
        "context_conditioning": bool(data.get("context_conditioning", True)),
        "midi_source": str(sampler.get("midi_source", "")),
        "max_generated_segments": int(sampler.get("max_generated_segments", 0)),
        "num_inference_steps": int(sampler.get("num_inference_steps", 100)),
    }
