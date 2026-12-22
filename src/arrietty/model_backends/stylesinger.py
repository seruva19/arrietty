from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.stylesinger import F0_EXTRACTORS, VARIANTS, validate_stylesinger_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "stylesinger", "StyleSinger"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.stylesinger", "train_stylesinger"),
    "generate": ("native", "arrietty.training.stylesinger", "generate_stylesinger"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_stylesinger", "runtime_stylesinger", "trainer_stylesinger"
OUTPUT_SUFFIX = "node-stylesinger"
# The acoustic model is fine-tuned as a whole; LoRA settings are not used.
ADAPTER_TARGETS = "acoustic_model"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "stylesinger_data", "stylesinger_score", "stylesinger_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Singing voice synthesis in the timbre and style of a reference recording: a FastSpeech 2 acoustic model with a "
        "quantised style adaptor, pitch and mel diffusions, and a 48 kHz NSF-HiFiGAN. The released checkpoint sings "
        "Chinese only, and training needs phone-level durations and notes such as GTSinger's. Pitch is tracked with "
        "harvest instead of upstream's GPL parselmouth."
    ),
    "terms": "Upstream code is MIT; the checkpoint repository is tagged MIT, but explicit checkpoint-weight terms are not provided and remain unconfirmed. The checkpoint is Chinese-only; upstream requests consent for singing generation.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="StyleSinger Model",
            description="Chinese StyleSinger (AAAI 2024) at step 320,000 with its 48 kHz NSF-HiFiGAN and emotion encoder.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["stylesinger_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["stylesinger_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="StyleSinger Runtime",
            description="Mels, pitch and embeddings are computed once per clip; every epoch visits every clip.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=8, grad_accum_default=1, auto_download_default=True),
        ),
        "stylesinger_data": policy(
            node_type="stylesinger_data", title="StyleSinger Annotated Clips",
            description="48 kHz singing with space-separated phones, phone durations, notes, note durations and note types.",
            role="data_policy", canvas_key="stylesinger_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["phones_column", "f0_extractor"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "phones_column", "label": "Phones Column", "kind": "string", "section": "Manifest", "default": "phones"},
                {"key": "phone_durations_column", "label": "Phone Durations Column", "kind": "string", "section": "Manifest", "default": "phone_durations"},
                {"key": "notes_column", "label": "Notes Column", "kind": "string", "section": "Manifest", "default": "notes"},
                {"key": "note_durations_column", "label": "Note Durations Column", "kind": "string", "section": "Manifest", "default": "note_durations"},
                {"key": "note_types_column", "label": "Note Types Column", "kind": "string", "section": "Manifest", "default": "note_types"},
                {"key": "f0_extractor", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest", "options": list(F0_EXTRACTORS)},
            ],
        ),
        "stylesinger_score": policy(
            node_type="stylesinger_score", title="StyleSinger Score and Reference",
            description="What to sing (one entry per phone) and the recording whose timbre and style to sing it in.",
            role="prompt_policy", canvas_key="stylesinger_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["reference_path", "phones"],
            fields=[
                {"key": "reference_path", "label": "Reference Recording", "kind": "path", "section": "Reference", "default": ""},
                {"key": "phones", "label": "Phones", "kind": "string", "section": "Score", "default": ""},
                {"key": "notes", "label": "Notes (MIDI, 0 = rest)", "kind": "string", "section": "Score", "default": ""},
                {"key": "note_durations", "label": "Note Durations (s)", "kind": "string", "section": "Score", "default": ""},
                {"key": "note_types", "label": "Note Types (1 rest, 2 lyric, 3 slur)", "kind": "string", "section": "Score", "default": ""},
            ],
        ),
        "stylesinger_sampling": policy(
            node_type="stylesinger_sampling", title="StyleSinger Sampler",
            description="Transposes the score's notes; durations, pitch and mel are sampled as upstream samples them.",
            role="sampler_policy", canvas_key="stylesinger_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["pitch_shift"],
            fields=[{"key": "pitch_shift", "label": "Pitch Shift (semitones)", "kind": "integer", "section": "Sampling", "default": 0}],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="StyleSinger Acoustic Trainer",
            description="Upstream's mel, duration, diffusion, style and pitch-diffusion losses; the acoustic model is fine-tuned whole.",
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
    return [node_payload(defs["stylesinger_data"], "data"), node_payload(defs["stylesinger_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["stylesinger_score"], "score")]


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
    payload["stylesinger"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "phones_column": str(data.get("phones_column", "phones")),
        "phone_durations_column": str(data.get("phone_durations_column", "phone_durations")),
        "notes_column": str(data.get("notes_column", "notes")),
        "note_durations_column": str(data.get("note_durations_column", "note_durations")),
        "note_types_column": str(data.get("note_types_column", "note_types")),
        "f0_extractor": str(data.get("f0_extractor", "harvest")),
        "reference_path": str(score.get("reference_path", "") or "") or None,
        "phones": str(score.get("phones", "") or ""),
        "notes": str(score.get("notes", "") or ""),
        "note_durations": str(score.get("note_durations", "") or ""),
        "note_types": str(score.get("note_types", "") or ""),
        "pitch_shift": int(sampler.get("pitch_shift", 0)),
    }
