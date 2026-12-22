from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.notochord import VARIANTS, validate_notochord_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "notochord", "Notochord"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.notochord", "train_notochord"),
    "generate": ("native", "arrietty.training.notochord", "generate_notochord"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_notochord", "runtime_notochord", "trainer_notochord"
OUTPUT_SUFFIX = "node-notochord"
ADAPTER_TARGETS = "time_emb.proj,vel_emb.proj,h_proj,projections,end_proj"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "notochord_data", "notochord_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Supports five-head LoRA training and constrained MIDI continuation with the released Lakh checkpoint.",
    "terms": "MIT source. The release checkpoint has no separate licence file; its rights remain unverified.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Notochord Model",
            description="IIL's event-level GRU over instrument, pitch, time, velocity and sequence termination.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "lakh", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["notochord_checkpoints"]},
                {"key": "vendor_repo", "label": "Pinned Source", "kind": "path", "section": "Paths",
                 "default": ""},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Notochord Runtime",
            description="Float32 AdamW training on random event windows; sequence length can grow each epoch.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=16, grad_accum_default=1,
                                          auto_download_default=True),
        ),
        "notochord_data": policy(
            node_type="notochord_data", title="Notochord MIDI Data",
            description="Raw General MIDI files using the released Lakh instrument/event convention.",
            role="data_policy", canvas_key="notochord_data", output_key="data", output_label="MIDI events", output_kind="data",
            summary_fields=["midi_column", "sequence_length", "freeze_rnn"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "sequence_length", "label": "Initial Events", "kind": "integer", "section": "Windows", "default": 64},
                {"key": "sequence_length_schedule", "label": "Events Added / Epoch", "kind": "integer", "section": "Windows", "default": 0},
                {"key": "sequence_length_max", "label": "Maximum Events", "kind": "integer", "section": "Windows", "default": 512},
                {"key": "transpose", "label": "Transpose Semitones", "kind": "integer", "section": "Augmentation", "default": 5},
                {"key": "tempo_augmentation", "label": "Tempo Variation", "kind": "number", "section": "Augmentation", "default": 0.1},
                {"key": "remap_instruments", "label": "Anonymous Instrument Remapping", "kind": "boolean", "section": "Augmentation", "default": True},
                {"key": "freeze_rnn", "label": "Freeze Recurrent Backbone", "kind": "boolean", "section": "Transfer", "default": True},
            ],
        ),
        "notochord_sampling": policy(
            node_type="notochord_sampling", title="Notochord Continuation",
            description="Constrained event sampling, optionally after ingesting a MIDI primer.",
            role="prompt_policy", canvas_key="notochord_sampling", output_key="prompt", output_label="constraints", output_kind="prompt",
            summary_fields=["primer_midi", "factorization_order", "max_events"],
            fields=[
                {"key": "primer_midi", "label": "Primer MIDI", "kind": "path", "section": "Prompt", "default": ""},
                {"key": "factorization_order", "label": "Factorization", "kind": "select", "section": "Sampling", "default": "vtip", "options": ["vtip", "vipt", "random"]},
                {"key": "allowed_instruments", "label": "Allowed Instruments", "kind": "string", "section": "Constraints", "default": "1-320"},
                {"key": "min_pitch", "label": "Minimum Pitch", "kind": "integer", "section": "Constraints", "default": 0},
                {"key": "max_pitch", "label": "Maximum Pitch", "kind": "integer", "section": "Constraints", "default": 127},
                {"key": "min_time", "label": "Minimum Delta Seconds", "kind": "number", "section": "Constraints", "default": 0.0},
                {"key": "max_time", "label": "Maximum Delta Seconds", "kind": "number", "section": "Constraints", "default": 10.0},
                {"key": "min_velocity", "label": "Minimum Note-on Velocity", "kind": "integer", "section": "Constraints", "default": 1},
                {"key": "max_velocity", "label": "Maximum Note-on Velocity", "kind": "integer", "section": "Constraints", "default": 127},
                {"key": "min_polyphony", "label": "Minimum Polyphony", "kind": "integer", "section": "Constraints", "default": 0},
                {"key": "max_polyphony", "label": "Maximum Polyphony", "kind": "integer", "section": "Constraints", "default": 8},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_p", "label": "Pitch Top-p", "kind": "number", "section": "Sampling", "default": 0.95},
                {"key": "pitch_temperature", "label": "Pitch Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "rhythm_temperature", "label": "Rhythm Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "timing_temperature", "label": "Timing Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "end_threshold", "label": "End Probability", "kind": "number", "section": "Termination", "default": 0.9},
                {"key": "max_events", "label": "Maximum Events", "kind": "integer", "section": "Termination", "default": 256},
                {"key": "max_seconds", "label": "Maximum Seconds", "kind": "number", "section": "Termination", "default": 30.0},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Output", "default": 1},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Output", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Notochord Trainer",
            description="Sum of instrument, pitch, delta-time, velocity and end-token negative log likelihoods.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "MIDI events", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "constraints", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["notochord_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["notochord_sampling"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "data", "source_port": "data", "target": "inference", "target_port": "data"},
        {"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, sample = params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["notochord"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "sequence_length": int(data.get("sequence_length", 64)),
        "sequence_length_schedule": int(data.get("sequence_length_schedule", 0)),
        "sequence_length_max": int(data.get("sequence_length_max", 512)),
        "transpose": int(data.get("transpose", 5)),
        "tempo_augmentation": float(data.get("tempo_augmentation", 0.1)),
        "remap_instruments": bool(data.get("remap_instruments", True)),
        "freeze_rnn": bool(data.get("freeze_rnn", True)),
        **{key: sample.get(key, default) for key, default in {
            "factorization_order": "vtip", "allowed_instruments": "1-320", "min_pitch": 0, "max_pitch": 127,
            "min_time": 0.0, "max_time": 10.0, "min_velocity": 1, "max_velocity": 127,
            "min_polyphony": 0, "max_polyphony": 8, "temperature": 1.0, "top_p": 0.95,
            "pitch_temperature": 1.0, "rhythm_temperature": 1.0, "timing_temperature": 1.0, "end_threshold": 0.9,
            "max_events": 256, "max_seconds": 30.0, "num_outputs": 1,
        }.items()},
        "primer_midi": str(sample.get("primer_midi", "") or "") or None,
        "soundfont_path": str(sample.get("soundfont_path", "") or "") or None,
    }
