from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.mlp_singer import VARIANTS, validate_mlp_singer_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "mlp_singer", "MLP Singer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.mlp_singer", "train_mlp_singer_lora"),
    "generate": ("native", "arrietty.training.mlp_singer", "generate_mlp_singer"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_mlp_singer", "runtime_mlp_singer", "trainer_mlp_singer"
OUTPUT_SUFFIX = "node-mlp-singer"
# MLP-Mixer feed-forward layers: token mixers (over the 192-frame axis) and channel mixers alike.
ADAPTER_TARGETS = "fc1,fc2"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.0}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "mlp_singer_data", "mlp_singer_score", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Korean singing voice from a MIDI melody and lyrics: an attention-free MLP-Mixer predicts 80-bin mels for "
        "HiFi-GAN's universal vocoder, fetched from HiFi-GAN's own release. Upstream's front-end is vendored "
        "unmodified and runs on current librosa through keyword shims; the training checkpoint is converted once "
        "with a single pickled class allowed."
    ),
    "terms": "MIT source for MLP Singer and HiFi-GAN; terms for the acoustic and vocoder checkpoints must be verified separately.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("score", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MLP Singer Model",
            description="16 Mixer blocks over 192-frame windows, 80-bin mels, HiFi-GAN universal V1 at 22.05 kHz.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["mlp_singer_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["mlp_singer_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MLP Singer Runtime",
            description="Songs are preprocessed once; each step is one batch of 192-frame windows.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=32, grad_accum_default=1, auto_download_default=True),
        ),
        "mlp_singer_data": policy(
            node_type="mlp_singer_data", title="MLP Singer Songs",
            description="Per row: a MIDI melody, its Korean lyrics (one syllable per note), and the a cappella recording.",
            role="data_policy", canvas_key="mlp_singer_data", output_key="data", output_label="songs", output_kind="data",
            summary_fields=["midi_column", "lyrics_column"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Manifest", "default": "lyrics_path"},
                {"key": "audio_column", "label": "Recording Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
            ],
        ),
        "mlp_singer_score": policy(
            node_type="mlp_singer_score", title="MLP Singer Score",
            description="The melody to sing and its Korean lyrics, one syllable per MIDI note (MIDI 53-77).",
            role="prompt_policy", canvas_key="mlp_singer_score", output_key="prompt", output_label="score", output_kind="prompt",
            summary_fields=["midi_path", "lyrics_path"],
            fields=[
                {"key": "midi_path", "label": "MIDI Melody", "kind": "path", "section": "Score", "default": ""},
                {"key": "lyrics_path", "label": "Lyrics (.txt)", "kind": "path", "section": "Score", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MLP Singer LoRA Trainer",
            description="Upstream's L1 between predicted and recorded log-mel on every 192-frame window.",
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
    return [node_payload(defs["mlp_singer_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["mlp_singer_score"], "score")]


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
    payload["mlp_singer"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "lyrics_column": str(data.get("lyrics_column", "lyrics_path")),
        "audio_column": str(data.get("audio_column", "audio_path")),
        "midi_path": str(score.get("midi_path", "") or "") or None,
        "lyrics_path": str(score.get("lyrics_path", "") or "") or None,
    }
