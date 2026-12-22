from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.composers_assistant import VARIANTS, validate_composers_assistant_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload
from arrietty.score_backends import resolve_score_source, score_field

BACKEND, GRAPH_NAME = "composers_assistant", "Composer's Assistant 2"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.composers_assistant", "train_composers_assistant_lora"),
    "generate": ("native", "arrietty.training.composers_assistant", "generate_composers_assistant"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_composers_assistant", "runtime_composers_assistant", "trainer_composers_assistant"
OUTPUT_SUFFIX = "node-composers-assistant"
# T5 attention projections, encoder and decoder alike (self- and cross-attention)
ADAPTER_TARGETS = "q,k,v,o"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "composers_assistant_data", "composers_assistant_song", "composers_assistant_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Multitrack MIDI infilling: a T5 rewrites masked track-measures of a song from the rest of it. The REAPER "
        "plugin's matching release pipeline builds the training examples and writes the output back without REAPER. "
        "The 1.1.3 model uses its own packaged pipeline with the same vocabulary and sampling; 2.1 additionally uses "
        "per-cell instructions and permuted mask identifiers."
    ),
    "terms": "MIT code and models (2.1 and 1.1.3 alike); trained on public-domain, CC0 and CC-BY MIDI (disclaimer.txt).",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("song", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Composer's Assistant 2 Model",
            description="T5 infill model of the REAPER plugin: 2.1's default or optional small model, or 1.1.3's infill model (run with its own pipeline).",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["composers_assistant_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["composers_assistant_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Composer's Assistant 2 Runtime",
            description="Songs are cleaned once; each epoch draws fresh masked examples from them, as upstream does.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=4, grad_accum_default=1, auto_download_default=True),
        ),
        "composers_assistant_data": policy(
            node_type="composers_assistant_data", title="Composer's Assistant MIDI Songs",
            description="Multitrack MIDI files; upstream's builder draws 1-16 masked slices per song per epoch.",
            role="data_policy", canvas_key="composers_assistant_data", output_key="data", output_label="songs", output_kind="data",
            summary_fields=["midi_column"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "examples_per_epoch_scale", "label": "Example Passes per Epoch", "kind": "number", "section": "Training", "default": 1.0},
            ],
        ),
        "composers_assistant_song": policy(
            node_type="composers_assistant_song", title="Composer's Assistant Song to Rewrite",
            description="Which measures and tracks of a MIDI song to fill; the rest of the song is the context.",
            role="prompt_policy", canvas_key="composers_assistant_song", output_key="prompt", output_label="song", output_kind="prompt",
            summary_fields=["midi_path", "start_measure", "end_measure"],
            fields=[
                {"key": "midi_path", "label": "MIDI Song", "kind": "path", "section": "Song", "default": ""},
                score_field("composers_assistant", section="Song"),
                {"key": "start_measure", "label": "First Measure (0-based)", "kind": "integer", "section": "Song", "default": 0},
                {"key": "end_measure", "label": "End Measure (exclusive)", "kind": "integer", "section": "Song", "default": 4},
                {"key": "tracks", "label": "Tracks (comma-separated, empty = all)", "kind": "string", "section": "Song", "default": ""},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
            ],
        ),
        "composers_assistant_sampling": policy(
            node_type="composers_assistant_sampling", title="Composer's Assistant Sampler",
            description="Nucleus sampling at top-p 0.85, as the plugin samples.",
            role="sampler_policy", canvas_key="composers_assistant_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["temperature"],
            fields=[{"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0}],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Composer's Assistant 2 LoRA Trainer",
            description="T5 cross-entropy on each mask's notes, on upstream's own infill examples.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "songs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "song", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["composers_assistant_data"], "data"), node_payload(defs["composers_assistant_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["composers_assistant_song"], "song")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    song = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["composers_assistant"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "examples_per_epoch_scale": float(data.get("examples_per_epoch_scale", 1.0)),
        "midi_path": resolve_score_source(song, target="composers_assistant", output_dir=output_dir,
                                          stem="composers_assistant_song", fallback=song.get("midi_path")),
        "start_measure": int(song.get("start_measure", 0)),
        "end_measure": int(song.get("end_measure", 4)),
        "tracks": str(song.get("tracks", "") or ""),
        "temperature": float(sampler.get("temperature", 1.0)),
        "soundfont_path": str(song.get("soundfont_path", "") or "") or None,
    }
