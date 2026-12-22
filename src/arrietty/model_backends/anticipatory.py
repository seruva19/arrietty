from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.anticipatory import EXAMPLE_SOURCE
from arrietty.configs.anticipatory import validate_anticipatory_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload
from arrietty.score_backends import resolve_score_source, score_field

BACKEND, GRAPH_NAME = "anticipatory", "Anticipatory Music Transformer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.anticipatory", "train_anticipatory_lora"),
    "generate": ("native", "arrietty.training.anticipatory", "generate_anticipatory"),
}
MODEL_NODE_TYPE = "model_anticipatory"
RUNTIME_NODE_TYPE = "runtime_anticipatory"
TRAINER_NODE_TYPE = "trainer_anticipatory"
OUTPUT_SUFFIX = "node-anticipatory"
# GPT-2 naming: these two reach 72 tensors. The projections are
# `Conv1D` modules rather than `nn.Linear`, and `q_proj` matches nothing here.
ADAPTER_TARGETS = "c_attn,c_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "anticipatory_data",
    "anticipatory_controls",
    "anticipatory_infill",
    "anticipatory_renderer",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Infilling and accompaniment generate music between a given past and future, or parts around fixed voices. "
        "The capability depends on anticipated controls in the training data; an adapter trained without them "
        "behaves as a plain language-model adapter. Existing context outside the requested span is preserved."
    ),
    "terms": "Apache-2.0 (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (
    ("data", "symbolic_data"),
    ("controls", "conditioning"),
    ("infill", "sampler"),
    ("renderer", "renderer"),
)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Anticipatory Model",
            description=(
                "A GPT-2 over the anticipation event vocabulary. Four released sizes; "
                "the small one has 128M parameters."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "music-small-800k",
                 "options": ["music-small-800k", "music-medium-800k", "music-large-800k",
                             "music-medium-100k"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["anticipatory_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Anticipatory Runtime",
            description="Epochs, batch size and device.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=2, grad_accum_default=4, auto_download_default=True
            ),
        ),
        "anticipatory_data": policy(
            node_type="anticipatory_data", title="Anticipatory Dataset",
            description=(
                "MIDI in, event triples out. The context is a multiple of three because "
                "one event is a (time, duration, note) triple - a window that cuts one "
                "in half shifts the role of every field after it."
            ),
            role="symbolic_data_policy", canvas_key="anticipatory_data",
            output_key="symbolic_data", output_label="symbolic data", output_kind="symbolic_data",
            summary_fields=["midi_column", "context_length"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "text",
                 "section": "Dataset", "default": "midi_path"},
                {"key": "context_length", "label": "Context Length", "kind": "integer",
                 "section": "Training", "default": 1023},
            ],
        ),
        "anticipatory_controls": policy(
            node_type="anticipatory_controls", title="Anticipatory Controls",
            description=(
                "Which events become controls during training, and how far ahead they "
                "are placed. Control events are required for infilling. "
                "Spans teach gap-filling, instruments teach accompaniment."
            ),
            role="conditioning_policy", canvas_key="anticipatory_controls",
            output_key="conditioning", output_label="controls", output_kind="conditioning",
            summary_fields=["train_control_mode", "control_ratio"],
            fields=[
                {"key": "train_control_mode", "label": "Control Extraction", "kind": "select",
                 "section": "Objective", "default": "spans",
                 "options": ["spans", "random", "instruments"]},
                {"key": "control_ratio", "label": "Control Ratio", "kind": "number",
                 "section": "Objective", "default": 0.5},
                {"key": "control_instruments", "label": "Control Instruments (programs)",
                 "kind": "text", "section": "Objective", "default": ""},
                {"key": "anticipation_delta", "label": "Anticipation Interval (cs)",
                 "kind": "integer", "section": "Objective", "default": 500},
            ],
        ),
        "anticipatory_infill": policy(
            node_type="anticipatory_infill", title="Anticipatory Infill",
            description=(
                "The span to rewrite, in seconds, and how much of the surrounding piece "
                "the model is allowed to see. `anticipate` hands it the whole piece, so "
                "the filled span is written to lead back into what follows."
            ),
            role="sampler_policy", canvas_key="anticipatory_infill",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["infill_start", "infill_end", "control_mode"],
            fields=[
                {"key": "infill_start", "label": "Fill From (s)", "kind": "number",
                 "section": "Infilling", "default": 4.0},
                {"key": "infill_end", "label": "Fill To (s)", "kind": "number",
                 "section": "Infilling", "default": 8.0},
                {"key": "control_mode", "label": "Surrounding Material", "kind": "select",
                 "section": "Infilling", "default": "anticipate",
                 "options": ["anticipate", "continue", "autoregress"]},
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.95},
                {"key": "source_midi_path", "label": "Source MIDI", "kind": "path",
                 "section": "Source", "default": "",
                 "help": "A MIDI piece to infill. A non-empty drawn score takes precedence."},
                score_field("anticipatory", section="Source", label="Source Score",
                            help="Draw the piece to infill here. It takes precedence over Source MIDI; when both are empty, the first manifest row is used."),
            ],
        ),
        "anticipatory_renderer": policy(
            node_type="anticipatory_renderer", title="Anticipatory Renderer",
            description="Writes the filled piece as MIDI and renders playback; a SoundFont is optional.",
            role="renderer_policy", canvas_key="anticipatory_renderer",
            output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path",
                 "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Anticipatory LoRA Trainer",
            description=(
                "Causal language modelling over event streams with controls interleaved "
                "ahead of the events they describe."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "symbolic data", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "conditioning", "label": "controls", "kind": "conditioning", "required": True,
                 "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("anticipatory_"))
        for key in ("anticipatory_data", "anticipatory_controls", "anticipatory_infill",
                    "anticipatory_renderer")
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "trainer", "target_port": port}
        for source, port in _PORTS
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    nodes = build_template_extra_nodes(defs, root)
    next(node for node in nodes if node["id"] == "infill")["params"]["source_midi_path"] = EXAMPLE_SOURCE
    return nodes


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "inference", "target_port": port}
        for source, port in _PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    controls = params(optional_inputs.get("conditioning"))
    infill = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS

    raw = str(controls.get("control_instruments", "") or "")
    instruments = [int(part) for part in raw.replace(";", ",").split(",") if part.strip()]
    payload["anticipatory"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "context_length": int(data.get("context_length", 1023)),
        "train_control_mode": str(controls.get("train_control_mode", "spans")),
        "control_ratio": float(controls.get("control_ratio", 0.5)),
        "control_instruments": instruments,
        "anticipation_delta": int(controls.get("anticipation_delta", 500)),
        "infill_start": float(infill.get("infill_start", 4.0)),
        "infill_end": float(infill.get("infill_end", 8.0)),
        "control_mode": str(infill.get("control_mode", "anticipate")),
        "top_p": float(infill.get("top_p", 0.95)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
        "source_midi_path": resolve_score_source(infill, target="anticipatory", output_dir=output_dir,
                                                 stem="anticipatory_infill",
                                                 fallback=infill.get("source_midi_path")),
    }
