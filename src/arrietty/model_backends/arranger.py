from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.arranger import MAX_NOTES, SEQ_LEN, VARIANTS, validate_arranger_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "arranger", "Arranger"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.arranger", "train_arranger"),
    "generate": ("native", "arrietty.training.arranger", "generate_arranger"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_arranger", "runtime_arranger", "trainer_arranger"
OUTPUT_SUFFIX = "node-arranger"
# The BiLSTM trains whole, as upstream trains it; its beat and frequency tables stay frozen.
ADAPTER_TARGETS = "pitch_embedding,position_embedding,lstms,norms,dense"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "arranger_data", "arranger_song", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Automatic instrumentation: a bidirectional LSTM labels every note of a MIDI mixture with the instrument that "
        "plays it (Lakh pop: piano, guitar, bass, strings, brass; Bach chorales: SATB). Upstream's TensorFlow model is "
        "restated in PyTorch and matches TensorFlow on the released weights to 6e-6 in the logits. Per-note accuracy: "
        "Bach 0.94 vs 0.27 for the majority voice; Lakh 0.60 vs 0.37 on 40 clean_midi songs, rarely choosing brass."
    ),
    "terms": "MIT code and models (the checkpoints are committed to the MIT repository); the Lakh model was trained on the CC-BY 4.0 Lakh MIDI Dataset.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("song", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Arranger Model",
            description="Arranger (ISMIR 2021) BiLSTM: Lakh pop (5 instruments) or Bach chorales (4 voices).",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["arranger_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["arranger_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Arranger Runtime",
            description="Songs are read once; each epoch takes one random 500-note crop of every song, as upstream's loader does.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=20, batch_size_default=16, grad_accum_default=1, auto_download_default=True),
        ),
        "arranger_data": policy(
            node_type="arranger_data", title="Arranger Multitrack MIDI",
            description="Multitrack MIDI files; each note's label is its track's instrument (program family, or SATB part names).",
            role="data_policy", canvas_key="arranger_data", output_key="data", output_label="songs", output_kind="data",
            summary_fields=["midi_column", "seq_len"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "seq_len", "label": "Crop Length (notes)", "kind": "integer", "section": "Training", "default": SEQ_LEN},
                {"key": "pitch_augmentation", "label": "Random Transposition (-5..+6)", "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "arranger_song": policy(
            node_type="arranger_song", title="Arranger Mixture to Arrange",
            description="A MIDI file whose pitched notes are assigned to instruments; drums pass through unchanged.",
            role="prompt_policy", canvas_key="arranger_song", output_key="prompt", output_label="song", output_kind="prompt",
            summary_fields=["midi_path"],
            fields=[
                {"key": "midi_path", "label": "MIDI File", "kind": "path", "section": "Song", "default": ""},
                {"key": "max_notes", "label": "Notes per Window", "kind": "integer", "section": "Song", "default": MAX_NOTES},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Arranger Trainer",
            description="Upstream's objective: per-note cross-entropy over the instrument classes, Adam, random transposition.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "songs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "song", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["arranger_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["arranger_song"], "song")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    song = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["arranger"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "seq_len": int(data.get("seq_len", SEQ_LEN)),
        "pitch_augmentation": bool(data.get("pitch_augmentation", True)),
        "midi_path": str(song.get("midi_path", "") or "") or None,
        "max_notes": int(song.get("max_notes", MAX_NOTES)),
        "soundfont_path": str(song.get("soundfont_path", "") or "") or None,
    }
