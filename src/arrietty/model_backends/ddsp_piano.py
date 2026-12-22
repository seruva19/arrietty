from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.ddsp_piano import (  # noqa: F401
    DEFAULT_PIANO_MODEL,
    MAESTRO_YEARS,
    SEGMENT_OVERLAP,
    SEGMENT_SECONDS,
    VARIANTS,
    WARM_UP_SECONDS,
    validate_ddsp_piano_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "ddsp_piano", "DDSP-Piano"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.ddsp_piano", "train_ddsp_piano"),
    "generate": ("native", "arrietty.training.ddsp_piano", "generate_ddsp_piano"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_ddsp_piano", "runtime_ddsp_piano", "trainer_ddsp_piano"
OUTPUT_SUFFIX = "node-ddsp-piano"
# Not LoRA: upstream's first training phase trains the 345 k-parameter context network, per-voice network and reverb whole.
ADAPTER_TARGETS = "context_network,monophonic_network,reverb_model"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "ddsp_piano_data", "ddsp_piano_score", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "DDSP-Piano v2 (IRCAM, JAES 2023): MIDI becomes 16 voices of pitch and onset velocity plus pedals; a context network "
        "and a per-voice network drive a 128-partial inharmonic synthesiser with a parametric piano tuning, filtered noise "
        "and a feedback-delay reverb for each of ten MAESTRO pianos, at 24 kHz. Fine-tuning on aligned recordings and MIDI "
        "of a piano uses upstream's spectral loss; generation renders any piano MIDI file. TensorFlow is not used; the "
        "PyTorch runtime preserves the released tensor and signal contracts."
    ),
    "terms": (
        "Apache-2.0 source; the v2 checkpoint has no separate stated weight licence. It was trained on MAESTRO v3.0.0 "
        "(CC BY-NC-SA 4.0); verify checkpoint use and distribution rights separately."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)
_PIANO_OPTIONS = [str(i) for i in range(len(MAESTRO_YEARS))]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="DDSP-Piano Model",
            description="MIDI -> 16 voices -> context + per-voice networks -> inharmonic partials + noise + FDN reverb, 24 kHz.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Release", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["ddsp_piano_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["ddsp_piano_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="DDSP-Piano Runtime",
            description="Each step synthesises 16 voices of 128 partials over a batch of 3 s segments (float32).",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=6, grad_accum_default=1, auto_download_default=True),
        ),
        "ddsp_piano_data": policy(
            node_type="ddsp_piano_data", title="DDSP-Piano Recordings",
            description="Solo piano recordings with their aligned MIDI (audio_path, midi_path); one piano and room per run.",
            role="data_policy", canvas_key="ddsp_piano_data", output_key="data", output_label="recordings", output_kind="data",
            summary_fields=["piano_model", "segment_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "piano_model", "label": "Piano Model (MAESTRO year index)", "kind": "select", "section": "Piano",
                 "default": str(DEFAULT_PIANO_MODEL), "options": _PIANO_OPTIONS},
                {"key": "segment_seconds", "label": "Segment (s)", "kind": "number", "section": "Training", "default": SEGMENT_SECONDS},
                {"key": "segment_overlap", "label": "Segment Overlap", "kind": "number", "section": "Training", "default": SEGMENT_OVERLAP},
                {"key": "resume_optimizer", "label": "Resume Adam State", "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "ddsp_piano_score": policy(
            node_type="ddsp_piano_score", title="DDSP-Piano Score",
            description="A piano MIDI file to render (sustain pedal applied; at most 16 simultaneous notes are voiced).",
            role="prompt_policy", canvas_key="ddsp_piano_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["midi_path"],
            fields=[
                {"key": "midi_path", "label": "MIDI File", "kind": "path", "section": "Score", "default": ""},
                {"key": "warm_up_seconds", "label": "Warm-up (s)", "kind": "number", "section": "Rendering", "default": WARM_UP_SECONDS},
                {"key": "max_seconds", "label": "Max Duration (s, 0 = whole file)", "kind": "number", "section": "Rendering", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="DDSP-Piano Trainer",
            description="Upstream's phase-1 fine-tune: multi-scale spectral loss, Adam 1e-3 with 0.98/10k decay, clip 3, resumed from the release.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "recordings", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "score", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ddsp_piano_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["ddsp_piano_score"], "score")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    score = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    max_seconds = float(score.get("max_seconds", 0) or 0)
    payload["ddsp_piano"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "midi_column": str(data.get("midi_column", "midi_path")),
        "piano_model": int(data.get("piano_model", DEFAULT_PIANO_MODEL)),
        "segment_seconds": float(data.get("segment_seconds", SEGMENT_SECONDS)),
        "segment_overlap": float(data.get("segment_overlap", SEGMENT_OVERLAP)),
        "resume_optimizer": bool(data.get("resume_optimizer", True)),
        "midi_path": str(score.get("midi_path", "") or "") or None,
        "warm_up_seconds": float(score.get("warm_up_seconds", WARM_UP_SECONDS)),
        "max_seconds": max_seconds if max_seconds > 0 else None,
    }
