from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.prompt_singer import (  # noqa: F401
    F0_EXTRACTORS,
    GENDERS,
    PITCH_SOURCES,
    PITCHES,
    VARIANTS,
    VOLUMES,
    validate_prompt_singer_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "prompt_singer", "Prompt-Singer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.prompt_singer", "train_prompt_singer"),
    "generate": ("native", "arrietty.training.prompt_singer", "generate_prompt_singer"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_prompt_singer", "runtime_prompt_singer", "trainer_prompt_singer"
OUTPUT_SUFFIX = "node-prompt-singer"
# PEFT LoRA on the attention of both transformers (20 global blocks, 6 local, 1152 wide); names as `acoustic_lm.py` declares them.
ADAPTER_TARGETS = "c_attn,attn.c_proj"
_LINEARS = {"c_attn", "attn.c_proj", "c_proj", "c_fc", "mlp.c_fc", "mlp.c_proj"}
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "prompt_singer_data", "prompt_singer_score", "prompt_singer_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Mandarin singing voice synthesis controlled by an English text prompt - the singer's gender, volume and vocal range: "
        "a FLAN-T5-large prompt encoding, a relative pitch contour and frame-level phones condition a global/local "
        "transformer that writes SoundStream codec codes, rendered at 24 kHz by a BigVGAN unit vocoder. Scores are pinyin "
        "phones with durations and a MIDI note per phone (or a recording's pitch contour); training rows are recordings "
        "with phone durations and the singer's gender, and the transformers are adapted with LoRA. The register is one "
        "sampled token: gender words alone move it only on average, range words move it far, and `pitch_from: score` "
        "writes it from the notes. The codec encoder is rebuilt from the MIT encodec package in place of AcademiCodec's "
        "unlicensed wrapper."
    ),
    "terms": "MIT code and weights (Cyanbox/Prompt-Singer); the FLAN-T5 base is Apache-2.0; the authors forbid synthesising anyone's singing without consent.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)
_COLUMN_FIELDS = ("audio_column", "phones_column", "phone_durations_column", "gender_column", "pitch_column", "volume_column", "prompt_column")


def _column_default(key: str) -> str:
    return "audio_path" if key == "audio_column" else key[: -len("_column")]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Prompt-Singer Model",
            description="Prompt-Singer (NAACL 2024): FLAN-T5-large prompt encoder, global/local codec-token transformer, 24 kHz BigVGAN vocoder.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["prompt_singer_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["prompt_singer_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Prompt-Singer Runtime",
            description="Phones and pitch are prepared once per clip; codec codes and prompts are drawn again every step.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=4, grad_accum_default=1, auto_download_default=True),
        ),
        "prompt_singer_data": policy(
            node_type="prompt_singer_data", title="Prompt-Singer Annotated Clips",
            description="Mandarin singing with pinyin phones and durations and the singer's gender; range, volume and prompt optional.",
            role="data_policy", canvas_key="prompt_singer_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["phones_column", "gender_column"],
            fields=[{"key": key, "label": key.replace("_", " ").title(), "kind": "string", "section": "Manifest",
                     "default": _column_default(key)} for key in _COLUMN_FIELDS]
            + [{"key": "attribute_drop", "label": "Attribute Drop (upstream 0.05)", "kind": "number", "section": "Prompts", "default": 0.05},
               {"key": "f0_extractor", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest",
                "options": list(F0_EXTRACTORS)}],
        ),
        "prompt_singer_score": policy(
            node_type="prompt_singer_score", title="Prompt-Singer Score and Prompt",
            description="Pinyin phones with durations and MIDI notes (or a recording's contour), and the prompt or its labels.",
            role="prompt_policy", canvas_key="prompt_singer_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["prompt", "gender"],
            fields=[
                {"key": "phones", "label": "Phones", "kind": "string", "section": "Score", "default": "n_zh i_zh h_zh ao_zh"},
                {"key": "phone_durations", "label": "Phone Durations (s)", "kind": "string", "section": "Score", "default": "0.15 0.35 0.15 0.45"},
                {"key": "notes", "label": "Notes per Phone (MIDI, 0 unvoiced)", "kind": "string", "section": "Score", "default": "60 60 62 62"},
                {"key": "melody_path", "label": "Pitch Contour Recording (instead of notes)", "kind": "path", "section": "Score", "default": ""},
                {"key": "prompt", "label": "Prompt", "kind": "string", "section": "Prompt", "default": "a female singer with a clear voice"},
                {"key": "gender", "label": "Gender (composes a prompt)", "kind": "select", "section": "Prompt", "default": "", "options": ["", *GENDERS]},
                {"key": "pitch", "label": "Vocal Range", "kind": "select", "section": "Prompt", "default": "", "options": ["", *PITCHES]},
                {"key": "volume", "label": "Volume", "kind": "select", "section": "Prompt", "default": "", "options": ["", *VOLUMES]},
            ],
        ),
        "prompt_singer_sampling": policy(
            node_type="prompt_singer_sampling", title="Prompt-Singer Sampler",
            description="Upstream's sampling at temperature 0.8; the register comes from the prompt or is written from the score.",
            role="sampler_policy", canvas_key="prompt_singer_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["pitch_from", "pitch_shift"],
            fields=[
                {"key": "pitch_from", "label": "Average Pitch From", "kind": "select", "section": "Sampling", "default": "prompt", "options": list(PITCH_SOURCES)},
                {"key": "pitch_shift", "label": "Pitch Shift (semitones, score only)", "kind": "integer", "section": "Sampling", "default": 0},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 0.8},
                {"key": "top_k", "label": "Top-k (0 off)", "kind": "integer", "section": "Sampling", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Prompt-Singer LoRA Trainer",
            description="Upstream's next-token cross-entropy on the pitch and codec tokens, LoRA on both transformers' attention.",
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
    return [node_payload(defs["prompt_singer_data"], "data"), node_payload(defs["prompt_singer_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["prompt_singer_score"], "score")]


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
    targets = payload.get("lora", {}).get("target_modules")
    names = set(targets if isinstance(targets, list) else str(targets or "").split(","))
    if not names & _LINEARS:
        payload.setdefault("lora", {})["target_modules"] = ADAPTER_TARGETS
    section: dict[str, Any] = {key: str(data.get(key, _column_default(key)) or _column_default(key)) for key in _COLUMN_FIELDS}
    section["attribute_drop"] = float(data.get("attribute_drop", 0.05))
    section["f0_extractor"] = str(data.get("f0_extractor", "harvest"))
    section.update({key: str(score.get(key, "") or "") for key in ("phones", "phone_durations", "notes", "prompt", "gender", "pitch", "volume")})
    section["melody_path"] = str(score.get("melody_path", "") or "") or None
    section["pitch_from"] = str(sampler.get("pitch_from", "prompt") or "prompt")
    section["pitch_shift"] = int(sampler.get("pitch_shift", 0))
    section["temperature"] = float(sampler.get("temperature", 0.8))
    section["top_k"] = int(sampler.get("top_k", 0))
    payload["prompt_singer"] = section
