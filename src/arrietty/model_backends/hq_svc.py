from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.hq_svc import CLIP_SECONDS, F0_EXTRACTORS, K_STEP_MAX, METHODS, SPEEDUP, VARIANTS, validate_hq_svc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "hq_svc", "HQ-SVC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.hq_svc", "train_hq_svc"),
    "generate": ("native", "arrietty.training.hq_svc", "generate_hq_svc"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_hq_svc", "runtime_hq_svc", "trainer_hq_svc"
OUTPUT_SUFFIX = "node-hq-svc"
# The Conformer and WaveNet are trained whole; FACodec and the vocoder stay frozen.
ADAPTER_TARGETS = "ddsp_model,diff_model,f0_predictor"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "hq_svc_data", "hq_svc_source", "hq_svc_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Zero-shot singing voice conversion with HQ-SVC: FACodec content and speaker features, pitch and loudness drive a "
        "DDSP synthesiser whose mel a shallow diffusion refines for a 44.1 kHz NSF-HiFiGAN; the target voice comes from "
        "reference recordings or a fine-tuned voice. Upstream released no trainer: the objective is the paper's four "
        "losses as the model computes them. Pitch comes from harvest or CREPE instead of upstream's unlicensed RMVPE."
    ),
    "terms": "HQ-SVC and FACodec weights declare Apache-2.0 in model-card metadata; HQ-SVC source has no published repository license. OpenVPI NSF-HiFiGAN weights use CC BY-NC-SA 4.0, restricting runs to non-commercial use.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="HQ-SVC Model",
            description="HQ-SVC (AAAI 2026): FACodec features, EVA fusion, DDSP + WaveNet shallow diffusion, 44.1 kHz NSF-HiFiGAN.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["hq_svc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["hq_svc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="HQ-SVC Runtime",
            description="FACodec, pitch, volume and mel are computed once per clip; each step trains on 2 s windows.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=100, batch_size_default=16, grad_accum_default=1, auto_download_default=True),
        ),
        "hq_svc_data": policy(
            node_type="hq_svc_data", title="HQ-SVC Voice Clips",
            description="Clean singing of the target voice; a speaker column trains several voices and feeds the speaker loss.",
            role="data_policy", canvas_key="hq_svc_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["f0_extractor", "clip_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "speaker_column", "label": "Speaker Column", "kind": "string", "section": "Manifest", "default": "speaker"},
                {"key": "f0_extractor", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest", "options": list(F0_EXTRACTORS)},
                {"key": "clip_seconds", "label": "Training Window (s)", "kind": "number", "section": "Training", "default": CLIP_SECONDS},
                {"key": "speaker_loss", "label": "Speaker (InfoNCE) Loss", "kind": "boolean", "section": "Training", "default": True},
                {"key": "f0_loss", "label": "Speaker-F0 Loss", "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "hq_svc_source": policy(
            node_type="hq_svc_source", title="HQ-SVC Source and Target",
            description="The recording to convert, and the target voice: reference recordings, or a voice the adapter was trained on.",
            role="prompt_policy", canvas_key="hq_svc_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "reference_path", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "reference_path", "label": "Target Reference (file or folder)", "kind": "path", "section": "Target", "default": ""},
                {"key": "speaker", "label": "Adapter Voice", "kind": "string", "section": "Target", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0.0},
                {"key": "auto_key", "label": "Match Target Pitch Range", "kind": "boolean", "section": "Pitch", "default": False},
            ],
        ),
        "hq_svc_sampling": policy(
            node_type="hq_svc_sampling", title="HQ-SVC Sampler",
            description="Shallow diffusion from the DDSP mel over the last k steps; DPM-Solver++ at 10x is the paper's choice.",
            role="sampler_policy", canvas_key="hq_svc_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["method", "speedup"],
            fields=[
                {"key": "k_step", "label": "Diffusion Steps", "kind": "integer", "section": "Sampling", "default": K_STEP_MAX},
                {"key": "speedup", "label": "Speed-up", "kind": "integer", "section": "Sampling", "default": SPEEDUP},
                {"key": "method", "label": "Sampler", "kind": "select", "section": "Sampling", "default": "dpm-solver", "options": list(METHODS)},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="HQ-SVC Trainer",
            description="The paper's objective: DDSP mel MSE + diffusion noise MSE + speaker InfoNCE + speaker-F0 L1; the model is trained whole.",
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
    return [node_payload(defs["hq_svc_data"], "data"), node_payload(defs["hq_svc_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["hq_svc_source"], "source")]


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
    payload["hq_svc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "speaker_column": str(data.get("speaker_column", "speaker")),
        "f0_extractor": str(data.get("f0_extractor", "harvest")),
        "clip_seconds": float(data.get("clip_seconds", CLIP_SECONDS)),
        "speaker_loss": bool(data.get("speaker_loss", True)),
        "f0_loss": bool(data.get("f0_loss", True)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "reference_path": str(source.get("reference_path", "") or "") or None,
        "speaker": str(source.get("speaker", "") or ""),
        "key_shift": float(source.get("key_shift", 0.0)),
        "auto_key": bool(source.get("auto_key", False)),
        "k_step": int(sampler.get("k_step", K_STEP_MAX)),
        "speedup": int(sampler.get("speedup", SPEEDUP)),
        "method": str(sampler.get("method", "dpm-solver")),
    }
