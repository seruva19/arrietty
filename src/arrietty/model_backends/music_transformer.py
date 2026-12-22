from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.music_transformer import (  # noqa: F401
    VARIANTS,
    validate_music_transformer_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload
from arrietty.score_backends import resolve_score_source, score_field

BACKEND, GRAPH_NAME = "music_transformer", "Piano Transformer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.music_transformer", "train_music_transformer"),
    "generate": ("native", "arrietty.training.music_transformer", "generate_music_transformer"),
}
MODEL_NODE_TYPE = "model_music_transformer"
RUNTIME_NODE_TYPE = "runtime_music_transformer"
TRAINER_NODE_TYPE = "trainer_music_transformer"
OUTPUT_SUFFIX = "node-music-transformer"
ADAPTER_TARGETS = "embeddings,encoder,decoder,layer_norms"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "music_transformer_data", "music_transformer_prompt", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Magenta score2perf's released 16-layer Piano Transformer checkpoints are restated in PyTorch, including "
        "TensorFlow checkpoint conversion, Adafactor resume state, unconditional continuation, and melody-conditioned "
        "accompaniment generation. Melody exports include the conditioning melody as a separate track."
    ),
    "terms": (
        "Apache-2.0 code (magenta/magenta and tensorflow/tensor2tensor). The checkpoint files carry no separate "
        "licence; repository-wide Apache-2.0 terms and the upstream README are the available statement."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Piano Transformer Model",
            description="Magenta score2perf: unconditional piano continuation or melody-conditioned accompaniment.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["music_transformer_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["music_transformer_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Piano Transformer Runtime",
            description="Full-model fp32 training with tensor2tensor's loss, schedule, and Adafactor update.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=8, grad_accum_default=1,
                                          auto_download_default=True),
        ),
        "music_transformer_data": policy(
            node_type="music_transformer_data", title="Piano Performance MIDI",
            description="Piano MIDI encoded with score2perf's performance and absolute-melody vocabularies.",
            role="data_policy", canvas_key="music_transformer_data", output_key="data",
            output_label="performances", output_kind="data",
            summary_fields=["midi_column", "max_target_length"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "augmentation", "label": "Stretch x5 and Transpose x7", "kind": "boolean", "section": "Training", "default": True},
                {"key": "melody_replications", "label": "Melody Segment Replications", "kind": "integer", "section": "Training", "default": 10},
                {"key": "max_target_length", "label": "Maximum Performance Events", "kind": "integer", "section": "Training", "default": 2048},
                {"key": "max_input_length", "label": "Maximum Melody Events", "kind": "integer", "section": "Training", "default": 1024},
                {"key": "label_smoothing", "label": "Label Smoothing", "kind": "number", "section": "Training", "default": 0.0},
                {"key": "schedule_start_step", "label": "Schedule Start (-1 = checkpoint)", "kind": "integer", "section": "Training", "default": -1},
                {"key": "onset_grid_fps", "label": "Optional Onset Grid FPS", "kind": "number", "section": "Training", "default": 0.0},
            ],
        ),
        "music_transformer_prompt": policy(
            node_type="music_transformer_prompt", title="Piano Transformer Generation",
            description="Continue a piano primer, or generate accompaniment around a melody.",
            role="prompt_policy", canvas_key="music_transformer_prompt", output_key="prompt",
            output_label="score", output_kind="prompt", summary_fields=["decode_length", "temperature"],
            fields=[
                score_field("midi", section="Generation", label="Primer / Melody Score",
                            help="For the unconditional checkpoint this is the primer; for the melody checkpoint it is the conditioning melody."),
                {"key": "primer_midi", "label": "Primer MIDI", "kind": "path", "section": "Generation", "default": ""},
                {"key": "primer_seconds", "label": "Primer Seconds", "kind": "number", "section": "Generation", "default": 20.0},
                {"key": "melody_midi", "label": "Melody MIDI", "kind": "path", "section": "Generation", "default": ""},
                {"key": "melody_is_monophonic", "label": "Melody MIDI Is Monophonic", "kind": "boolean", "section": "Generation", "default": False},
                {"key": "decode_length", "label": "New Performance Events", "kind": "integer", "section": "Generation", "default": 1024},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Generation", "default": 1},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Generation", "default": 1.0},
                {"key": "top_k", "label": "Top K (-1 disables)", "kind": "integer", "section": "Generation", "default": -1},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Piano Transformer Trainer",
            description="Upstream padded cross-entropy and Adafactor, resumed from the released checkpoint by default.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "performances", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "score", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["music_transformer_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["music_transformer_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    prompt = params(optional_inputs.get("prompt"))
    variant = str(model_node.get("params", {}).get("model_variant", VARIANTS[0]))
    drawn = resolve_score_source(prompt, target="midi", output_dir=output_dir,
                                 stem="music-transformer-score", fallback="")
    primer = drawn if variant == "piano-transformer-unconditional" and drawn else str(prompt.get("primer_midi", "") or "") or None
    melody = drawn if variant == "piano-transformer-melody" and drawn else str(prompt.get("melody_midi", "") or "") or None
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["music_transformer"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "augmentation": bool(data.get("augmentation", True)),
        "melody_replications": int(data.get("melody_replications", 10)),
        "max_target_length": int(data.get("max_target_length", 2048)),
        "max_input_length": int(data.get("max_input_length", 1024)),
        "label_smoothing": float(data.get("label_smoothing", 0.0)),
        "schedule_start_step": int(data.get("schedule_start_step", -1)),
        "onset_grid_fps": float(data.get("onset_grid_fps", 0.0)),
        "primer_midi": primer,
        "primer_seconds": float(prompt.get("primer_seconds", 20.0)),
        "melody_midi": melody,
        "melody_is_monophonic": bool(prompt.get("melody_is_monophonic", False)),
        "decode_length": int(prompt.get("decode_length", 1024)),
        "num_outputs": int(prompt.get("num_outputs", 1)),
        "temperature": float(prompt.get("temperature", 1.0)),
        "top_k": int(prompt.get("top_k", -1)),
        "soundfont_path": str(prompt.get("soundfont_path", "") or "") or None,
    }
