from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.freesvc import LANGUAGES, MAX_SPECLEN, PITCH_FACTOR, VARIANTS, validate_freesvc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "freesvc", "FreeSVC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.freesvc", "train_freesvc"),
    "generate": ("native", "arrietty.training.freesvc", "generate_freesvc"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_freesvc", "runtime_freesvc", "trainer_freesvc"
OUTPUT_SUFFIX = "node-freesvc"
# The prior encoder, posterior encoder, flow, decoder and a fresh multi-period discriminator train whole,
# as in upstream's train.py; SPIN and ECAPA2 stay frozen.
ADAPTER_TARGETS = "enc_p,enc_q,flow,dec"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "freesvc_data", "freesvc_source", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Zero-shot multilingual singing voice conversion with FreeSVC (ICASSP 2025), a VITS model at 24 kHz: SPIN content, "
        "an ECAPA2 speaker embedding, a coarse pitch embedding and one of eleven language ids drive a transformer prior, "
        "flow and HiFi-GAN decoder. Fine-tuning is upstream's own GAN objective on the released synthesiser with a fresh "
        "discriminator (none is released). RMVPE is replaced by harvest."
    ),
    "terms": (
        "Weights CC BY-NC-SA 4.0 (alefiury/free-svc model card; derivatives share alike); ECAPA2 CC BY-NC 4.0; code MIT "
        "(free-svc, FreeVC, VITS; the so-vits-svc parts were copied while that project was MIT); SPIN descends from HuBERT "
        "base (MIT). Non-commercial use only; the training datasets carry their own terms."
    ),
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="FreeSVC Model",
            description="FreeSVC (ICASSP 2025): multilingual VITS at 24 kHz; SPIN content, ECAPA2 voice, harvest pitch, language embedding.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["freesvc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["freesvc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="FreeSVC Runtime",
            description="Spectrograms and harvest pitch once per clip; SPIN content and the ECAPA2 embedding every step; a generator and a discriminator update per step.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=20, batch_size_default=16, grad_accum_default=1, auto_download_default=True),
        ),
        "freesvc_data": policy(
            node_type="freesvc_data", title="FreeSVC Voice Clips",
            description="Clean singing of the target voice at least 0.4 s long, with its language (a column, or one for every clip).",
            role="data_policy", canvas_key="freesvc_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["language", "max_frames"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "speaker_column", "label": "Speaker Column", "kind": "string", "section": "Manifest", "default": "speaker"},
                {"key": "language_column", "label": "Language Column", "kind": "string", "section": "Manifest", "default": "language"},
                {"key": "language", "label": "Language (when the column is empty)", "kind": "select", "section": "Manifest",
                 "default": "english", "options": list(LANGUAGES)},
                {"key": "max_frames", "label": "Training Window (13.3 ms frames)", "kind": "integer", "section": "Training", "default": MAX_SPECLEN},
            ],
        ),
        "freesvc_source": policy(
            node_type="freesvc_source", title="FreeSVC Source and Target",
            description="The recording to convert, its language, and the target voice: reference recordings, or a voice the adapter was trained on.",
            role="prompt_policy", canvas_key="freesvc_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "reference_path", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "source_language", "label": "Source Language (empty: the voice's)", "kind": "string", "section": "Source", "default": ""},
                {"key": "reference_path", "label": "Target Reference (file or folder)", "kind": "path", "section": "Target", "default": ""},
                {"key": "speaker", "label": "Adapter Voice", "kind": "string", "section": "Target", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0.0},
                {"key": "pitch_factor", "label": "Pitch Factor", "kind": "number", "section": "Pitch", "default": PITCH_FACTOR},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="FreeSVC Trainer",
            description="Upstream's objective: LSGAN + feature matching + 45 x mel + KL; synthesiser trained whole against a fresh multi-period discriminator.",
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
    return [node_payload(defs["freesvc_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["freesvc_source"], "source")]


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
    payload["freesvc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "speaker_column": str(data.get("speaker_column", "speaker")),
        "language_column": str(data.get("language_column", "language")),
        "language": str(data.get("language", "english")),
        "max_frames": int(data.get("max_frames", MAX_SPECLEN)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "source_language": str(source.get("source_language", "") or ""),
        "reference_path": str(source.get("reference_path", "") or "") or None,
        "speaker": str(source.get("speaker", "") or ""),
        "key_shift": float(source.get("key_shift", 0.0)),
        "pitch_factor": float(source.get("pitch_factor", PITCH_FACTOR)),
    }
