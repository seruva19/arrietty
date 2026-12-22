from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.tcsinger import (  # noqa: F401
    EMOTIONS,
    F0_EXTRACTORS,
    MODES,
    PACES,
    RANGES,
    SINGING_METHODS,
    VARIANTS,
    validate_tcsinger_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "tcsinger", "TCSinger"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.tcsinger", "train_tcsinger"),
    "generate": ("native", "arrietty.training.tcsinger", "generate_tcsinger"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_tcsinger", "runtime_tcsinger", "trainer_tcsinger"
OUTPUT_SUFFIX = "node-tcsinger"
# Not LoRA: the cascade's three stages are fine-tuned whole, each on its own upstream objective.
ADAPTER_TARGETS = "acoustic_model,sad,sd_lm"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "tcsinger_data", "tcsinger_score", "tcsinger_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Zero-shot singing voice synthesis with style transfer and multi-level style control: an acoustic model with a "
        "quantised phone-level style code, a style adaptive diffusion decoder and a style-and-duration language model, "
        "rendered by a 48 kHz NSF-HiFiGAN. The released checkpoint sings Chinese and English; training needs phone "
        "durations and notes such as GTSinger's, and style labels for control. Pitch is tracked with harvest instead of "
        "upstream's GPL parselmouth; the style encoder stays frozen in fine-tuning so the style codes keep their meaning."
    ),
    "terms": "MIT code and weights (AaronZ345/TCSinger); the authors forbid synthesising anyone's singing without consent.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)
_SCORE_FIELDS = ("reference_phones", "reference_phone_durations", "reference_notes", "reference_note_durations", "reference_note_types",
                 "phones", "notes", "note_durations", "note_types")
_CONTROL_FIELDS = ("emotion", "singing_method", "pace", "range", "techniques")
_COLUMN_FIELDS = ("audio_column", "phones_column", "phone_durations_column", "notes_column", "note_durations_column", "note_types_column",
                  "singer_column", "emotion_column", "singing_method_column", "pace_column", "range_column", "techniques_column")


def _column_default(key: str) -> str:
    return "audio_path" if key == "audio_column" else key[: -len("_column")]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="TCSinger Model",
            description="TCSinger (EMNLP 2024) Chinese/English cascade: acoustic model, SAD decoder and S&D-LM, 48 kHz NSF-HiFiGAN.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["tcsinger_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["tcsinger_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="TCSinger Runtime",
            description="Mels and pitch are computed once per clip; each step pairs clips with same-singer prompts.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=8, grad_accum_default=1, auto_download_default=True),
        ),
        "tcsinger_data": policy(
            node_type="tcsinger_data", title="TCSinger Annotated Clips",
            description="48 kHz singing with phones, durations and notes per phone; singer and style labels optional.",
            role="data_policy", canvas_key="tcsinger_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["phones_column", "singer_column"],
            fields=[{"key": key, "label": key.replace("_", " ").title(), "kind": "string", "section": "Manifest",
                     "default": _column_default(key)} for key in _COLUMN_FIELDS]
            + [{"key": "f0_extractor", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest",
                "options": list(F0_EXTRACTORS)}],
        ),
        "tcsinger_score": policy(
            node_type="tcsinger_score", title="TCSinger Score, Reference and Style",
            description="Transfer: a reference recording with its annotation. Control: a reference for timbre plus style labels.",
            role="prompt_policy", canvas_key="tcsinger_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["mode", "reference_path"],
            fields=[{"key": "mode", "label": "Mode", "kind": "select", "section": "Mode", "default": "transfer", "options": list(MODES)},
                    {"key": "reference_path", "label": "Reference Recording", "kind": "path", "section": "Reference", "default": ""}]
            + [{"key": key, "label": key.replace("_", " ").title(), "kind": "string",
                "section": "Reference" if key.startswith("reference") else "Score", "default": ""} for key in _SCORE_FIELDS]
            + [{"key": "emotion", "label": "Emotion", "kind": "select", "section": "Control", "default": "", "options": ["", *EMOTIONS]},
               {"key": "singing_method", "label": "Singing Method", "kind": "select", "section": "Control", "default": "", "options": ["", *SINGING_METHODS]},
               {"key": "pace", "label": "Pace", "kind": "select", "section": "Control", "default": "", "options": ["", *PACES]},
               {"key": "range", "label": "Range", "kind": "select", "section": "Control", "default": "", "options": ["", *RANGES]},
               {"key": "techniques", "label": "Techniques per Phone (e.g. 3 3,6 0)", "kind": "string", "section": "Control", "default": ""}],
        ),
        "tcsinger_sampling": policy(
            node_type="tcsinger_sampling", title="TCSinger Sampler",
            description="Transposes the score's notes; style codes are decoded greedily and pitch and mel sampled as upstream samples them.",
            role="sampler_policy", canvas_key="tcsinger_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["pitch_shift"],
            fields=[{"key": "pitch_shift", "label": "Pitch Shift (semitones)", "kind": "integer", "section": "Sampling", "default": 0}],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="TCSinger Cascade Trainer",
            description="Acoustic, SAD and S&D-LM losses, each reaching only its own stage, as upstream's three trainings do.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "score", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["tcsinger_data"], "data"), node_payload(defs["tcsinger_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["tcsinger_score"], "score")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    score = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    section: dict[str, Any] = {key: str(data.get(key, _column_default(key)) or _column_default(key)) for key in _COLUMN_FIELDS}
    section["f0_extractor"] = str(data.get("f0_extractor", "harvest"))
    section["mode"] = str(score.get("mode", "transfer") or "transfer")
    section["reference_path"] = str(score.get("reference_path", "") or "") or None
    section.update({key: str(score.get(key, "") or "") for key in (*_SCORE_FIELDS, *_CONTROL_FIELDS)})
    section["pitch_shift"] = int(sampler.get("pitch_shift", 0))
    payload["tcsinger"] = section
