from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.nnsvs import VARIANTS, VUV_THRESHOLD, validate_nnsvs_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload
from arrietty.score_backends import resolve_score_source, score_field

BACKEND, GRAPH_NAME = "nnsvs", "NNSVS"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.nnsvs", "train_nnsvs"),
    "generate": ("native", "arrietty.training.nnsvs", "generate_nnsvs"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_nnsvs", "runtime_nnsvs", "trainer_nnsvs"
OUTPUT_SUFFIX = "node-nnsvs"
# The acoustic model (residual log-F0 decoder, MGC and BAP denoisers, V/UV network) trains
# whole from the base weights, as ENUNU Training Kit fine-tunes a base; LSTM layers have no LoRA form in PEFT.
ADAPTER_TARGETS = "lf0_model,mgc_model,bap_model,vuv_model"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "nnsvs_data", "nnsvs_score", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Japanese singing from a MusicXML score (Sinsy turns it into HTS full-context labels) or from labels directly: "
        "NNSVS's time-lag, duration and diffusion acoustic models predict WORLD parameters, vocoded by WORLD at 48 kHz. "
        "The base is Canon's premium NNSVS base (five voice databases, ENUNU Training Kit 2.0.0 recipe); a voice is learnt "
        "by fine-tuning the whole acoustic model with upstream's loss from recordings and phone-aligned labels."
    ),
    "terms": (
        "Code MIT (nnsvs/nnsvs). Base weights (Canon/nnsvs-wavehax-base, premium v1): the publisher states the five database "
        "rights holders permitted public distribution, commercial use including of fine-tuned results, and redistribution of "
        "the base and derived models; credit optional. Question set jp_etk_002.hed Modified BSD (HTS); Sinsy (pysinsy) "
        "Modified BSD; WORLD (pyworld) modified BSD / MIT."
    ),
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="NNSVS Model",
            description="Time-lag, duration and diffusion acoustic models over jp_etk_002 context features; WORLD vocoder at 48 kHz.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["nnsvs_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["nnsvs_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="NNSVS Runtime",
            description="Context and WORLD features are computed once; batches hold up to 80,000 frames; float32.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=50, batch_size_default=1, grad_accum_default=1, auto_download_default=True),
        ),
        "nnsvs_data": policy(
            node_type="nnsvs_data", title="NNSVS Songs",
            description="Per row: a sung recording (48 kHz preferred) and its phone-aligned HTS full-context labels in Sinsy's Japanese format.",
            role="data_policy", canvas_key="nnsvs_data", output_key="data", output_label="songs", output_kind="data",
            summary_fields=["audio_column", "label_column"],
            fields=[
                {"key": "audio_column", "label": "Recording Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "label_column", "label": "Aligned Labels Column", "kind": "string", "section": "Manifest", "default": "label_path"},
            ],
        ),
        "nnsvs_score": policy(
            node_type="nnsvs_score", title="NNSVS Score",
            description="A MusicXML score with Japanese kana lyrics (or full-context .lab labels), an optional transposition, and the V/UV threshold.",
            role="prompt_policy", canvas_key="nnsvs_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["score_path", "key_shift"],
            fields=[
                {"key": "score_path", "label": "Score (.musicxml / .lab)", "kind": "path", "section": "Score", "default": ""},
                score_field("nnsvs", section="Score"),
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0},
                {"key": "vuv_threshold", "label": "V/UV Threshold", "kind": "number", "section": "Synthesis", "default": VUV_THRESHOLD},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="NNSVS Acoustic Trainer",
            description="Upstream's multistream L1 (denoising noise for MGC and BAP, residual log-F0, V/UV); schedule-free RAdam, the whole acoustic model.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "songs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "score", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["nnsvs_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["nnsvs_score"], "score")]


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
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["nnsvs"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "label_column": str(data.get("label_column", "label_path")),
        "score_path": resolve_score_source(score, target="nnsvs", output_dir=output_dir, stem="nnsvs_score",
                                           fallback=score.get("score_path")),
        "key_shift": int(float(score.get("key_shift", 0) or 0)),
        "vuv_threshold": float(score.get("vuv_threshold", VUV_THRESHOLD)),
    }
