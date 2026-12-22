from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.coconet import (  # noqa: F401
    EXAMPLE_SOURCE,
    validate_coconet_config as CONFIG_VALIDATOR,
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

BACKEND, GRAPH_NAME = "coconet", "Coconet"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.coconet", "train_coconet_lora"),
    "generate": ("native", "arrietty.training.coconet", "generate_coconet"),
}
MODEL_NODE_TYPE = "model_coconet"
RUNTIME_NODE_TYPE = "runtime_coconet"
TRAINER_NODE_TYPE = "trainer_coconet"
OUTPUT_SUFFIX = "node-coconet"
# There is no attention in this model at all - it is 64 convolutions - so the only
# adaptable module is the convolution itself. This is the one backend here whose
# adapter sits on `Conv2d`.
ADAPTER_TARGETS = "conv"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "coconet_data",
    "coconet_completion",
    "coconet_renderer",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Four-voice counterpoint completion takes a fixed soprano and writes alto, tenor, and bass. "
        "The released TensorFlow weights are converted once by `scripts/port_coconet.py` for the "
        "PyTorch runtime. Generation preserves fixed voices and rewrites only requested slots."
    ),
    "terms": "Apache-2.0 source; checkpoint rights remain unverified.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("data", "symbolic_data"), ("completion", "sampler"), ("renderer", "renderer"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Coconet Model",
            description=(
                "64 convolutions over a four-voice pianoroll, predicting one pitch per "
                "voice per sixteenth. The weights are a PyTorch conversion of Magenta's "
                "TensorFlow release; the conversion is a one-off step, not a runtime "
                "dependency."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "coconet-64layers-128filters",
                 "options": ["coconet-64layers-128filters"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["coconet_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Coconet Runtime",
            description="Epochs, batch size and device. One example is a four-bar crop.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=4, grad_accum_default=2, auto_download_default=True
            ),
        ),
        "coconet_data": policy(
            node_type="coconet_data", title="Coconet Chorales",
            description=(
                "Four-voice MIDI, one pitch per voice per sixteenth. The pitch range "
                "(MIDI 36-81) and the quantisation are the checkpoint's and cannot be "
                "changed; a file that will not fit is rejected by name rather than "
                "flattened, because collapsing two voices into one is the thing this "
                "representation cannot express."
            ),
            role="symbolic_data_policy", canvas_key="coconet_data",
            output_key="symbolic_data", output_label="chorales", output_kind="symbolic_data",
            summary_fields=["midi_column", "crop_steps", "corrupt_ratio"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "text",
                 "section": "Dataset", "default": "midi_path"},
                {"key": "crop_steps", "label": "Sixteenths per Example", "kind": "integer",
                 "section": "Dataset", "default": 64},
                {"key": "corrupt_ratio", "label": "Fraction Hidden", "kind": "number",
                 "section": "Training", "default": 0.5},
            ],
        ),
        "coconet_completion": policy(
            node_type="coconet_completion", title="Coconet Completion",
            description=(
                "What to hold fixed and what to write. `harmonize` keeps the soprano "
                "and rewrites the lower three voices; `inpaint` rewrites a span across "
                "all four. The Gibbs schedule anneals from pmax down to pmin, so early "
                "rounds redraw a lot and later ones settle."
            ),
            role="sampler_policy", canvas_key="coconet_completion",
            output_key="sampler", output_label="completion", output_kind="sampler",
            summary_fields=["completion_mode", "gibbs_steps"],
            fields=[
                {"key": "completion_mode", "label": "Mode", "kind": "select",
                 "section": "Completion", "default": "harmonize",
                 "options": ["harmonize", "inpaint", "unconditional"]},
                {"key": "midi_source", "label": "Score to Complete (optional)", "kind": "path",
                 "section": "Completion", "default": EXAMPLE_SOURCE},
                {"key": "inpaint_start", "label": "Rewrite From (sixteenths)", "kind": "integer",
                 "section": "Completion", "default": 16},
                {"key": "inpaint_end", "label": "Rewrite To (sixteenths)", "kind": "integer",
                 "section": "Completion", "default": 48},
                {"key": "gibbs_steps", "label": "Gibbs Steps (0 = one per slot)", "kind": "integer",
                 "section": "Sampling", "default": 0},
                {"key": "schedule_pmin", "label": "Schedule Minimum", "kind": "number",
                 "section": "Sampling", "default": 0.1},
                {"key": "schedule_pmax", "label": "Schedule Maximum", "kind": "number",
                 "section": "Sampling", "default": 0.9},
                {"key": "schedule_alpha", "label": "Schedule Alpha", "kind": "number",
                 "section": "Sampling", "default": 0.7},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.0},
            ],
        ),
        "coconet_renderer": policy(
            node_type="coconet_renderer", title="Coconet Renderer",
            description=(
                "Writes the four voices as four MIDI tracks so the voicing survives a "
                "round trip, and renders playback; a SoundFont is optional."
            ),
            role="renderer_policy", canvas_key="coconet_renderer",
            output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path",
                 "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Coconet LoRA Trainer",
            description=(
                "Upstream's loss_total: negative log-likelihood over every slot, "
                "rescaled by the masked fraction. Not restricted to the masked slots - "
                "that is a different objective upstream computes but does not optimise."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "chorales", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "completion", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("coconet_"))
        for key in ("coconet_data", "coconet_completion", "coconet_renderer")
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
    data = params(optional_inputs.get("symbolic_data"))
    completion = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["coconet"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "crop_steps": int(data.get("crop_steps", 64)),
        "corrupt_ratio": float(data.get("corrupt_ratio", 0.5)),
        "completion_mode": str(completion.get("completion_mode", "harmonize")),
        "midi_source": str(completion.get("midi_source", "")),
        "inpaint_start": int(completion.get("inpaint_start", 16)),
        "inpaint_end": int(completion.get("inpaint_end", 48)),
        "gibbs_steps": int(completion.get("gibbs_steps", 0)),
        "schedule_pmin": float(completion.get("schedule_pmin", 0.1)),
        "schedule_pmax": float(completion.get("schedule_pmax", 0.9)),
        "schedule_alpha": float(completion.get("schedule_alpha", 0.7)),
        "temperature": float(completion.get("temperature", 1.0)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
