from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.magenta_rnn import VARIANTS, validate_magenta_rnn_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "magenta_rnn", "Magenta RNN"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.magenta_rnn", "train_magenta_rnn"),
    "generate": ("native", "arrietty.training.magenta_rnn", "generate_magenta_rnn"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_magenta_rnn", "runtime_magenta_rnn", "trainer_magenta_rnn"
OUTPUT_SUFFIX = "node-magenta-rnn"
# The event LSTM trains whole, as in upstream's warm-start fine-tune.
ADAPTER_TARGETS = "lstms,output"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "magenta_rnn_data", "magenta_rnn_prompt", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Performance RNN and Melody RNN can continue a MIDI primer or train on MIDI data. "
        "The PyTorch implementation uses note_seq encodings and writes MIDI with optional rendered audio."
    ),
    "terms": (
        "Apache-2.0 code (magenta/magenta, note_seq). The .mag bundles ship without a licence of their own; only the "
        "repository-wide Apache-2.0 licence and README cover them."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Magenta RNN Model",
            description="Magenta event LSTMs: Performance RNN (with/without dynamics) or Melody RNN (basic/lookback).",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Bundle", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["magenta_rnn_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["magenta_rnn_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Magenta RNN Runtime",
            description="MIDI files are converted once by upstream's dataset pipeline; batches are drawn from a reshuffled stream. Always fp32.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=64, grad_accum_default=1, auto_download_default=True),
        ),
        "magenta_rnn_data": policy(
            node_type="magenta_rnn_data", title="Magenta RNN MIDI",
            description="MIDI files: piano performances (one program) for Performance RNN, monophonic tracks for Melody RNN.",
            role="data_policy", canvas_key="magenta_rnn_data", output_key="data", output_label="sequences", output_kind="data",
            summary_fields=["midi_column", "augmentation"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "augmentation", "label": "Stretch x5 and Transpose x7 (Performance RNN)", "kind": "boolean",
                 "section": "Training", "default": True},
            ],
        ),
        "magenta_rnn_prompt": policy(
            node_type="magenta_rnn_prompt", title="Magenta RNN Continuation",
            description="Continue the first seconds of a MIDI file (or upstream's default primer) for the requested length.",
            role="prompt_policy", canvas_key="magenta_rnn_prompt", output_key="prompt", output_label="primer", output_kind="prompt",
            summary_fields=["primer_midi", "generate_seconds"],
            fields=[
                {"key": "primer_midi", "label": "Primer MIDI", "kind": "path", "section": "Generation", "default": ""},
                {"key": "primer_seconds", "label": "Primer Seconds", "kind": "number", "section": "Generation", "default": 4.0},
                {"key": "generate_seconds", "label": "Seconds to Generate", "kind": "number", "section": "Generation", "default": 10.0},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Generation", "default": 1},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Generation", "default": 1.0},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Magenta RNN Trainer",
            description="Upstream's objective: next-event cross-entropy over unpadded positions, TF1 Adam, global-norm clipping.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "sequences", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "primer", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["magenta_rnn_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["magenta_rnn_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    prompt = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["magenta_rnn"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "augmentation": bool(data.get("augmentation", True)),
        "primer_midi": str(prompt.get("primer_midi", "") or "") or None,
        "primer_seconds": float(prompt.get("primer_seconds", 4.0)),
        "generate_seconds": float(prompt.get("generate_seconds", 10.0)),
        "num_outputs": int(prompt.get("num_outputs", 1)),
        "temperature": float(prompt.get("temperature", 1.0)),
        "soundfont_path": str(prompt.get("soundfont_path", "") or "") or None,
    }
