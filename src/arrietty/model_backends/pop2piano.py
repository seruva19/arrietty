from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.pop2piano import (  # noqa: F401
    EXAMPLE_SOURCE,
    validate_pop2piano_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "pop2piano", "Pop2Piano"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.pop2piano", "train_pop2piano_lora"),
    "generate": ("native", "arrietty.training.pop2piano", "generate_pop2piano"),
}
MODEL_NODE_TYPE = "model_pop2piano"
RUNTIME_NODE_TYPE = "runtime_pop2piano"
TRAINER_NODE_TYPE = "trainer_pop2piano"
OUTPUT_SUFFIX = "node-pop2piano"
# T5 attention uses these projection names; `q_proj` matches nothing here.
ADAPTER_TARGETS = "q,k,v,o"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "pop2piano_pairing",
    "pop2piano_style",
    "pop2piano_renderer",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Transcribes a pop recording into a piano cover. Training needs paired audio and cover MIDI, and the "
        "arrangement style is selected from 21 composer identities. The released forward tokenizer writes "
        "TOKEN_TIME as an absolute index while the decoder accumulates it as a delta, so the operations are not inverses."
    ),
    "terms": "Weights: none declared upstream; code MIT",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("pairing", "data"), ("style", "style"), ("renderer", "renderer"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Pop2Piano Model",
            description=(
                "A T5 encoder-decoder that reads log-mel features of a recording and "
                "writes the token stream of a piano cover."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "pop2piano-base", "options": ["pop2piano-base"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["pop2piano_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Pop2Piano Runtime",
            description=(
                "Epochs, batch size and device. One batch item is a recording, which "
                "expands into as many training examples as the beat tracker finds "
                "chunks, so memory per step follows the audio rather than the count."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8, auto_download_default=True
            ),
        ),
        "pop2piano_pairing": policy(
            node_type="pop2piano_pairing", title="Pop2Piano Pairing",
            description=(
                "The dataset is paired: each row names a recording and the piano cover "
                "written for it. The cover supplies the labels, aligned to the beats "
                "the tracker finds in the audio."
            ),
            role="data_policy", canvas_key="pop2piano_pairing",
            output_key="data", output_label="pairing", output_kind="data",
            summary_fields=["source_audio", "audio_column", "midi_column", "max_chunks"],
            fields=[
                {"key": "source_audio", "label": "Recording (generation)", "kind": "path",
                 "section": "Inference", "default": EXAMPLE_SOURCE},
                {"key": "audio_column", "label": "Audio Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "midi_column", "label": "Piano MIDI Column", "kind": "text",
                 "section": "Dataset", "default": "midi_path"},
                {"key": "composer_column", "label": "Composer Column (optional)", "kind": "text",
                 "section": "Dataset", "default": "composer"},
                {"key": "max_chunks", "label": "Chunks per Recording", "kind": "integer",
                 "section": "Training", "default": 8},
                {"key": "max_label_length", "label": "Maximum Label Length", "kind": "integer",
                 "section": "Training", "default": 256},
            ],
        ),
        "pop2piano_style": policy(
            node_type="pop2piano_style", title="Pop2Piano Arranger",
            description=(
                "Which of the 21 arranger identities the cover is written in. The token "
                "is prepended to the encoder input, so it conditions the whole "
                "transcription rather than reweighting the sampler."
            ),
            role="style_policy", canvas_key="pop2piano_style",
            output_key="style", output_label="style", output_kind="style",
            summary_fields=["composer", "num_beams"],
            fields=[
                {"key": "composer", "label": "Arranger", "kind": "select", "section": "Style",
                 "default": "composer1",
                 "options": [f"composer{index}" for index in range(1, 22)]},
                {"key": "num_beams", "label": "Beams", "kind": "integer",
                 "section": "Sampling", "default": 1},
            ],
        ),
        "pop2piano_renderer": policy(
            node_type="pop2piano_renderer", title="Pop2Piano Renderer",
            description="Writes the cover as MIDI and renders playback; a SoundFont is optional.",
            role="renderer_policy", canvas_key="pop2piano_renderer",
            output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path",
                 "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Pop2Piano LoRA Trainer",
            description=(
                "Sequence cross-entropy over cover tokens. LoRA touches the T5 attention "
                "projections; the mel conditioner and the feature extractor are fixed."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "pairing", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "style", "label": "style", "kind": "style", "required": False,
                 "allowed_source_roles": ["style_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("pop2piano_"))
        for key in ("pop2piano_pairing", "pop2piano_style", "pop2piano_renderer")
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "trainer", "target_port": port}
        for source, port in _PORTS
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "inference", "target_port": port}
        for source, port in _PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    pairing = params(optional_inputs.get("data"))
    style = params(optional_inputs.get("style"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["pop2piano"] = {
        "source_audio": str(pairing.get("source_audio", "")),
        "audio_column": str(pairing.get("audio_column", "audio_path")),
        "midi_column": str(pairing.get("midi_column", "midi_path")),
        "composer_column": str(pairing.get("composer_column", "composer")),
        "max_chunks": int(pairing.get("max_chunks", 8)),
        "max_label_length": int(pairing.get("max_label_length", 256)),
        "composer": str(style.get("composer", "composer1")),
        "num_beams": int(style.get("num_beams", 1)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
