from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.fish_diffusion import (  # noqa: F401
    AUGMENTATION_PROBABILITY,
    DECAY_STEPS,
    KEY_SHIFT_RANGE,
    LR_MIN,
    MAX_SLICE_SECONDS,
    SAMPLER_INTERVAL,
    SILENCE_TOP_DB,
    VARIANTS,
    validate_fish_diffusion_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "fish_diffusion", "Fish Diffusion"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.fish_diffusion", "train_fish_diffusion"),
    "generate": ("native", "arrietty.training.fish_diffusion", "generate_fish_diffusion"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_fish_diffusion", "runtime_fish_diffusion", "trainer_fish_diffusion"
OUTPUT_SUFFIX = "node-fish-diffusion"
# Upstream fine-tunes the whole DiffSVC model: content, pitch and key-shift projections,
# the WaveNet denoiser and a fresh speaker table; the vocoder and ContentVec stay frozen.
ADAPTER_TARGETS = "text_encoder,diffusion,speaker_encoder,pitch_encoder,pitch_shift_encoder"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "fish_diffusion_data", "fish_diffusion_source", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Singing voice conversion with Fish Diffusion's DiffSVC release (v2.0.0, ContentVec): a WaveNet denoiser over a "
        "1,000-step diffusion on the 44.1 kHz mel, conditioned on ContentVec units, log pitch, a key-shift input and a "
        "speaker embedding, rendered by the NSF-HiFiGAN the release carries. Fine-tuning is upstream's own noise-prediction "
        "loss on the whole model with a fresh speaker table (the release has none). Harvest replaces Praat pitch."
    ),
    "terms": (
        "Weights CC BY-NC-SA 4.0 (v2.0.0 release notes), including the embedded vocoder (fish-diffusion's beta NSF-HiFiGAN, "
        "same terms); code Apache-2.0 at the vendored tag (now MIT); ContentVec MIT. Non-commercial use only; derivatives "
        "share alike."
    ),
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Fish Diffusion Model",
            description="Fish Diffusion DiffSVC (v2.0.0 ContentVec release): WaveNet diffusion on the 44.1 kHz mel, harvest pitch, NSF-HiFiGAN.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["fish_diffusion_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["fish_diffusion_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Fish Diffusion Runtime",
            description="Mel, ContentVec units and harvest pitch once per clip (and its pitch-shifted copy); one denoiser update per batch.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=100, batch_size_default=20, grad_accum_default=1, auto_download_default=True),
        ),
        "fish_diffusion_data": policy(
            node_type="fish_diffusion_data", title="Fish Diffusion Voice Clips",
            description="Clean, sliced singing of the target voice (optional speaker column); each clip also trains once pitch-shifted.",
            role="data_policy", canvas_key="fish_diffusion_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["pitch_augmentation", "key_shift_range"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "speaker_column", "label": "Speaker Column", "kind": "string", "section": "Manifest", "default": "speaker"},
                {"key": "pitch_augmentation", "label": "Pitch-Shift Augmentation", "kind": "boolean", "section": "Augmentation", "default": True},
                {"key": "augmentation_probability", "label": "Augmentation Probability", "kind": "number", "section": "Augmentation",
                 "default": AUGMENTATION_PROBABILITY},
                {"key": "key_shift_range", "label": "Key Shift Range (semitones)", "kind": "number", "section": "Augmentation", "default": KEY_SHIFT_RANGE},
                {"key": "min_learning_rate", "label": "Final Learning Rate", "kind": "number", "section": "Schedule", "default": LR_MIN},
                {"key": "decay_steps", "label": "Cosine Decay Ends At Step", "kind": "integer", "section": "Schedule", "default": DECAY_STEPS},
            ],
        ),
        "fish_diffusion_source": policy(
            node_type="fish_diffusion_source", title="Fish Diffusion Source",
            description="The recording to convert, the adapter voice to sing it with, a key shift and the sampler interval.",
            role="prompt_policy", canvas_key="fish_diffusion_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "speaker", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "speaker", "label": "Adapter Voice", "kind": "string", "section": "Target", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0.0},
                {"key": "sampler_interval", "label": "Sampler Interval (PLMS)", "kind": "integer", "section": "Sampling", "default": SAMPLER_INTERVAL},
                {"key": "silence_top_db", "label": "Silence Threshold (dB)", "kind": "integer", "section": "Slicing", "default": SILENCE_TOP_DB},
                {"key": "max_slice_seconds", "label": "Longest Slice (s)", "kind": "number", "section": "Slicing", "default": MAX_SLICE_SECONDS},
                {"key": "loudness_norm", "label": "Loudness Normalisation", "kind": "boolean", "section": "Slicing", "default": True},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Fish Diffusion Trainer",
            description="Upstream's objective: smoothed-L1 noise prediction at uniform timesteps; whole model, warm-up cosine schedule, clipping 0.5.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "source", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["fish_diffusion_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["fish_diffusion_source"], "source")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    source = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["fish_diffusion"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "speaker_column": str(data.get("speaker_column", "speaker")),
        "pitch_augmentation": bool(data.get("pitch_augmentation", True)),
        "augmentation_probability": float(data.get("augmentation_probability", AUGMENTATION_PROBABILITY)),
        "key_shift_range": float(data.get("key_shift_range", KEY_SHIFT_RANGE)),
        "min_learning_rate": float(data.get("min_learning_rate", LR_MIN)),
        "decay_steps": int(data.get("decay_steps", DECAY_STEPS)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "speaker": str(source.get("speaker", "") or ""),
        "key_shift": float(source.get("key_shift", 0.0)),
        "sampler_interval": int(source.get("sampler_interval", SAMPLER_INTERVAL)),
        "silence_top_db": int(source.get("silence_top_db", SILENCE_TOP_DB)),
        "max_slice_seconds": float(source.get("max_slice_seconds", MAX_SLICE_SECONDS)),
        "loudness_norm": bool(source.get("loudness_norm", True)),
    }
