from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.espnet_svs import (  # noqa: F401
    SINGERS,
    VARIANTS,
    validate_espnet_svs_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "espnet_svs", "ESPnet SVS"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.espnet_svs", "train_espnet_svs"),
    "generate": ("native", "arrietty.training.espnet_svs", "generate_espnet_svs"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_espnet_svs", "runtime_espnet_svs", "trainer_espnet_svs"
OUTPUT_SUFFIX = "node-espnet-svs"
# Not LoRA: the recipe fine-tunes the whole GAN, generator and discriminator, each with its own optimiser.
ADAPTER_TARGETS = "generator,discriminator"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "espnet_svs_data", "espnet_svs_score", "espnet_svs_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "non_commercial": True,
    "note": (
        "Score-to-singing with ESPnet-Muskits' VISinger 2, released as the ACE-Opencpop 40-singer pretrain: Chinese phones "
        "with a MIDI note and a duration per note, rendered end to end at 44.1 kHz by the model's own DDSP-conditioned "
        "decoder, in one of the checkpoint's 30 singer voices. Phone durations optionally fix the timing; otherwise the model "
        "predicts it. Fine-tuning continues the recipe's GAN training (generator and discriminator) on annotated clips."
    ),
    "terms": ("Weights CC BY 4.0 (model card); trained on ACE-Opencpop, CC BY-NC 4.0, so use is non-commercial. "
              "ESPnet code Apache-2.0."),
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)
_SCORE_FIELDS = ("notes", "note_durations", "note_phones", "note_slurs", "phones", "phone_durations")
_COLUMN_FIELDS = ("audio_column", "phones_column", "phone_durations_column", "notes_column", "note_durations_column",
                  "note_phones_column", "note_slurs_column", "singer_column")
_SCORE_LABELS = {
    "notes": "Notes (MIDI, 0 = rest)", "note_durations": "Note Durations (s)", "note_phones": "Phones per Note (e.g. z_ou ou SP)",
    "note_slurs": "Slurs per Note (0/1)", "phones": "Phones (optional)", "phone_durations": "Phone Durations (s, optional)",
}


def _column_default(key: str) -> str:
    return "audio_path" if key == "audio_column" else key[: -len("_column")]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="ESPnet SVS Model",
            description="ESPnet-Muskits VISinger 2 (ACE-Opencpop, 40-singer pretrain): Chinese score to 44.1 kHz singing, end to end.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["espnet_svs_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["espnet_svs_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="ESPnet SVS Runtime",
            description="Each step is a generator turn then a discriminator turn on 20-frame random segments, as ESPnet's GAN trainer runs.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=8, grad_accum_default=1, auto_download_default=True),
        ),
        "espnet_svs_data": policy(
            node_type="espnet_svs_data", title="ESPnet SVS Annotated Clips",
            description="Chinese singing with phones and phone durations, and per note a MIDI number, duration, phones and slur.",
            role="data_policy", canvas_key="espnet_svs_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["phones_column", "singer_column"],
            fields=[{"key": key, "label": key.replace("_", " ").title(), "kind": "string", "section": "Manifest",
                     "default": _column_default(key)} for key in _COLUMN_FIELDS],
        ),
        "espnet_svs_score": policy(
            node_type="espnet_svs_score", title="ESPnet SVS Score and Singer",
            description="The score to sing, note by note, and which of the checkpoint's 30 singers sings it.",
            role="prompt_policy", canvas_key="espnet_svs_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["singer", "note_phones"],
            fields=[{"key": "singer", "label": "Singer", "kind": "select", "section": "Singer", "default": "9", "options": list(SINGERS)}]
            + [{"key": key, "label": _SCORE_LABELS[key], "kind": "string", "section": "Score", "default": ""} for key in _SCORE_FIELDS],
        ),
        "espnet_svs_sampling": policy(
            node_type="espnet_svs_sampling", title="ESPnet SVS Sampler",
            description="Transposes the score's notes; the noise scales are the prior's and the duration predictor's, as ESPnet decodes.",
            role="sampler_policy", canvas_key="espnet_svs_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["pitch_shift", "noise_scale"],
            fields=[{"key": "pitch_shift", "label": "Pitch Shift (semitones)", "kind": "integer", "section": "Sampling", "default": 0},
                    {"key": "noise_scale", "label": "Noise Scale", "kind": "number", "section": "Sampling", "default": 0.667, "step": 0.05},
                    {"key": "noise_scale_dur", "label": "Duration Noise Scale", "kind": "number", "section": "Sampling", "default": 0.8, "step": 0.05}],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="ESPnet SVS GAN Trainer",
            description="VISinger 2's generator losses (mel, DDSP mel, KL, pitch, durations, acoustic mel, adversarial, feature matching) and the discriminator's.",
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
    return [node_payload(defs["espnet_svs_data"], "data"), node_payload(defs["espnet_svs_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["espnet_svs_score"], "score")]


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
    section["singer"] = str(score.get("singer", "9") or "9")
    section.update({key: str(score.get(key, "") or "") for key in _SCORE_FIELDS})
    section["pitch_shift"] = int(sampler.get("pitch_shift", 0))
    section["noise_scale"] = float(sampler.get("noise_scale", 0.667))
    section["noise_scale_dur"] = float(sampler.get("noise_scale_dur", 0.8))
    payload["espnet_svs"] = section
