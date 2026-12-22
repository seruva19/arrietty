from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.rift_svc import F0_EXTRACTORS, MAX_FRAMES, VARIANTS, validate_rift_svc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "rift_svc", "RIFT-SVC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.rift_svc", "train_rift_svc"),
    "generate": ("native", "arrietty.training.rift_svc", "generate_rift_svc"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_rift_svc", "runtime_rift_svc", "trainer_rift_svc"
OUTPUT_SUFFIX = "node-rift-svc"
# Not LoRA: the DiT is fine-tuned whole with adaLN and the time embedding frozen, as upstream's README fine-tunes it.
ADAPTER_TARGETS = "transformer"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "rift_svc_data", "rift_svc_source", "rift_svc_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Singing voice conversion with RIFT-SVC v3: a rectified-flow Diffusion Transformer draws the 128-bin mel from "
        "ContentVec features, pitch and loudness under content and speaker guidance, and a 44.1 kHz NSF-HiFiGAN renders "
        "it. Pitch is extracted with harvest or CREPE."
    ),
    "terms": "CC BY-NC-SA 4.0 code and DiT weights (Pur1zumu/RIFT-SVC); OpenVPI NSF-HiFiGAN weights CC BY-NC-SA 4.0; every run is non-commercial.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="RIFT-SVC Model",
            description="RIFT-SVC v3 rectified-flow DiT (512-8, 768-12 or 1024-16) with the 2024.02 44.1 kHz NSF-HiFiGAN.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "rift-svc-v3-768-12", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["rift_svc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["rift_svc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="RIFT-SVC Runtime",
            description="Mel, loudness, pitch and ContentVec features are computed once per clip; each step trains on windows up to the configured frame limit (default 256).",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=100, batch_size_default=16, grad_accum_default=1, auto_download_default=True),
        ),
        "rift_svc_data": policy(
            node_type="rift_svc_data", title="RIFT-SVC Voice Clips",
            description="Clean singing of the target voice; a speaker column trains several voices at once.",
            role="data_policy", canvas_key="rift_svc_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["f0_extractor", "max_frames"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "speaker_column", "label": "Speaker Column", "kind": "string", "section": "Manifest", "default": "speaker"},
                {"key": "f0_extractor", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest", "options": list(F0_EXTRACTORS)},
                {"key": "max_frames", "label": "Training Window (frames)", "kind": "integer", "section": "Training", "default": MAX_FRAMES},
                {"key": "freeze_adaln_and_tembed", "label": "Freeze adaLN and Time Embedding", "kind": "boolean", "section": "Training", "default": True},
                {"key": "drop_speaker_prob", "label": "Speaker Drop Probability", "kind": "number", "section": "Training", "default": 0.0},
            ],
        ),
        "rift_svc_source": policy(
            node_type="rift_svc_source", title="RIFT-SVC Source Recording",
            description="The sung recording to convert, and which trained voice sings it.",
            role="prompt_policy", canvas_key="rift_svc_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "speaker", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "speaker", "label": "Speaker", "kind": "string", "section": "Source", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Source", "default": 0.0},
            ],
        ),
        "rift_svc_sampling": policy(
            node_type="rift_svc_sampling", title="RIFT-SVC Sampler",
            description="Euler steps through the flow and upstream's guidance against a blurred content vector and the null speaker.",
            role="sampler_policy", canvas_key="rift_svc_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["steps", "spk_cfg_strength"],
            fields=[
                {"key": "steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 32},
                {"key": "ds_cfg_strength", "label": "Content Guidance", "kind": "number", "section": "Guidance", "default": 0.2},
                {"key": "spk_cfg_strength", "label": "Speaker Guidance", "kind": "number", "section": "Guidance", "default": 0.8},
                {"key": "skip_cfg_strength", "label": "Skip-Layer Guidance", "kind": "number", "section": "Guidance", "default": 0.0},
                {"key": "cfg_skip_layers", "label": "Skipped Layer", "kind": "string", "section": "Guidance", "default": ""},
                {"key": "cfg_rescale", "label": "Guidance Rescale", "kind": "number", "section": "Guidance", "default": 0.7},
                {"key": "cvec_downsample_rate", "label": "Content Downsample Rate", "kind": "integer", "section": "Guidance", "default": 2},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="RIFT-SVC DiT Trainer",
            description="Upstream's rectified-flow MSE with log-normal times; the DiT is fine-tuned whole.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "source", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["rift_svc_data"], "data"), node_payload(defs["rift_svc_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["rift_svc_source"], "source")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    source = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    skip = str(sampler.get("cfg_skip_layers", "") or "").strip()
    payload["rift_svc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "speaker_column": str(data.get("speaker_column", "speaker")),
        "f0_extractor": str(data.get("f0_extractor", "harvest")),
        "max_frames": int(data.get("max_frames", MAX_FRAMES)),
        "freeze_adaln_and_tembed": bool(data.get("freeze_adaln_and_tembed", True)),
        "drop_speaker_prob": float(data.get("drop_speaker_prob", 0.0)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "speaker": str(source.get("speaker", "") or ""),
        "key_shift": float(source.get("key_shift", 0.0)),
        "steps": int(sampler.get("steps", 32)),
        "ds_cfg_strength": float(sampler.get("ds_cfg_strength", 0.2)),
        "spk_cfg_strength": float(sampler.get("spk_cfg_strength", 0.8)),
        "skip_cfg_strength": float(sampler.get("skip_cfg_strength", 0.0)),
        "cfg_skip_layers": int(skip) if skip else None,
        "cfg_rescale": float(sampler.get("cfg_rescale", 0.7)),
        "cvec_downsample_rate": int(sampler.get("cvec_downsample_rate", 2)),
    }
