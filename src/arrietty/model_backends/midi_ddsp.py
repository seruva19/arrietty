from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.midi_ddsp import INSTRUMENTS, SAMPLING, VARIANTS, validate_midi_ddsp_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "midi_ddsp", "MIDI-DDSP"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.midi_ddsp", "train_midi_ddsp"),
    "generate": ("native", "arrietty.training.midi_ddsp", "generate_midi_ddsp"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_midi_ddsp", "runtime_midi_ddsp", "trainer_midi_ddsp"
OUTPUT_SUFFIX = "node-midi-ddsp"
# DDSP Inference, the Synthesis Generator and the Expression Generator train whole, in upstream's order.
ADAPTER_TARGETS = "synth_coder,midi_decoder,expression_generator"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "midi_ddsp_data", "midi_ddsp_score", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Magenta's MIDI-DDSP (ICLR 2022): an Expression Generator turns MIDI notes into per-note volume, vibrato, "
        "brightness and attack controls, a Synthesis Generator turns those into f0, harmonic and noise parameters for a "
        "DDSP synthesiser with per-instrument reverb, at 16 kHz, for 13 orchestral instruments. Fine-tuning retrains all "
        "three levels on recordings with aligned MIDI with upstream's losses (spectral, f0 cross-entropy, GAN, MSE). "
        "TensorFlow is not used; the PyTorch runtime preserves the released tensor and signal contracts."
    ),
    "terms": (
        "Apache-2.0 (magenta/midi-ddsp). The release weights sit in that repository's `models` branch with no licence file "
        "of their own and were trained on URMP, whose page and documentation ask for a citation and state no licence."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MIDI-DDSP Model",
            description="Magenta MIDI-DDSP: notes -> expression controls -> synthesis parameters -> DDSP audio, 13 URMP instruments, 16 kHz.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Release", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["midi_ddsp_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["midi_ddsp_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MIDI-DDSP Runtime",
            description="CREPE pitch once per recording; each step synthesises a batch of 4 s windows (float32).",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=30, batch_size_default=16, grad_accum_default=1, auto_download_default=True),
        ),
        "midi_ddsp_data": policy(
            node_type="midi_ddsp_data", title="MIDI-DDSP Recordings + MIDI",
            description="Monophonic recordings of one URMP instrument with note-aligned MIDI files; windows of 4 s.",
            role="data_policy", canvas_key="midi_ddsp_data", output_key="data", output_label="recordings", output_kind="data",
            summary_fields=["instrument", "synth_coder_steps", "expression_steps"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "instrument_column", "label": "Instrument Column", "kind": "string", "section": "Manifest", "default": "instrument"},
                {"key": "instrument", "label": "Instrument (rows without one)", "kind": "select", "section": "Manifest",
                 "default": INSTRUMENTS[0], "options": list(INSTRUMENTS)},
                {"key": "hop_seconds", "label": "Window Hop (s)", "kind": "number", "section": "Training", "default": 1.0},
                {"key": "synth_coder_steps", "label": "DDSP Inference Steps", "kind": "number", "section": "Training", "default": 5000},
                {"key": "use_gan", "label": "GAN Loss", "kind": "boolean", "section": "Training", "default": True},
                {"key": "expression_steps", "label": "Expression Generator Steps", "kind": "number", "section": "Training", "default": 5000},
            ],
        ),
        "midi_ddsp_score": policy(
            node_type="midi_ddsp_score", title="MIDI-DDSP Score",
            description="A MIDI file whose (monophonic) track is rendered with generated expression.",
            role="prompt_policy", canvas_key="midi_ddsp_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["midi_path", "render_instrument"],
            fields=[
                {"key": "midi_path", "label": "MIDI File", "kind": "path", "section": "Score", "default": ""},
                {"key": "track", "label": "Track (-1: first)", "kind": "number", "section": "Score", "default": -1},
                {"key": "render_instrument", "label": "Instrument", "kind": "select", "section": "Score",
                 "default": INSTRUMENTS[0], "options": list(INSTRUMENTS)},
                {"key": "pitch_offset", "label": "Transpose (semitones)", "kind": "number", "section": "Score", "default": 0},
                {"key": "speed_rate", "label": "Speed", "kind": "number", "section": "Score", "default": 1.0},
                {"key": "sampling", "label": "f0 Sampling", "kind": "select", "section": "Score", "default": SAMPLING[0], "options": list(SAMPLING)},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MIDI-DDSP Trainer",
            description="Upstream's schedule: DDSP Inference (spectral), then the Synthesis Generator (f0 CE + spectral + GAN), then the Expression Generator (MSE).",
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
    return [node_payload(defs["midi_ddsp_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["midi_ddsp_score"], "score")]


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
    payload["midi_ddsp"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "midi_column": str(data.get("midi_column", "midi_path")),
        "instrument_column": str(data.get("instrument_column", "instrument")),
        "instrument": str(data.get("instrument", INSTRUMENTS[0])),
        "hop_seconds": float(data.get("hop_seconds", 1.0)),
        "synth_coder_steps": int(float(data.get("synth_coder_steps", 5000))),
        "use_gan": bool(data.get("use_gan", True)),
        "expression_steps": int(float(data.get("expression_steps", 5000))),
        "midi_path": str(score.get("midi_path", "") or "") or None,
        "track": int(float(score.get("track", -1))),
        "render_instrument": str(score.get("render_instrument", INSTRUMENTS[0])),
        "pitch_offset": int(float(score.get("pitch_offset", 0))),
        "speed_rate": float(score.get("speed_rate", 1.0)),
        "sampling": str(score.get("sampling", SAMPLING[0])),
    }
