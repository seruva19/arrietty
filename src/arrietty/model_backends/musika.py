from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.musika import (  # noqa: F401
    EMA_DECAY,
    GP_MAX_WEIGHT,
    MAX_LAT_LEN,
    TOTSAMPLES,
    TRUNCATION,
    VARIANTS,
    validate_musika_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "musika", "Musika"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.musika", "train_musika"),
    "generate": ("native", "arrietty.training.musika", "generate_musika"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_musika", "runtime_musika", "trainer_musika"
OUTPUT_SUFFIX = "node-musika"
# The generator and critic train whole, as upstream's `musika_train.py --load_path` fine-tunes them;
# the autoencoder stays frozen.
ADAPTER_TARGETS = "generator,critic"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musika_data", "musika_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Musika: unconditional 44.1 kHz stereo music from a GAN over a universal two-stage audio autoencoder, "
        "generating any length by continuing its latent coordinates. The released TensorFlow models run on a PyTorch "
        "implementation using the released tensor layout; fine-tuning is upstream's hinge GAN objective with its "
        "adaptive R1 penalty, continuing the released generator, critic and optimiser states. No prompt: a sample is "
        "steered only by its seed and truncation."
    ),
    "terms": (
        "MIT: the code (marcoppasini/musika LICENSE) and the four weight repositories (model card tags). The GANs were "
        "trained on the SXSW music collection and the autoencoder on SXSW and VCTK, whose own terms the cards do not state."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_PORTS = (("data", "data"), ("sampling", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Musika Model",
            description="Musika (ISMIR 2022): a GAN over autoencoder latents; 44.1 kHz stereo music of any length, no prompt.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["musika_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Musika Runtime",
            description="Audio is encoded once; each step updates the critic and the generator from one forward pass.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=32, grad_accum_default=1, auto_download_default=True),
        ),
        "musika_data": policy(
            node_type="musika_data", title="Musika Audio",
            description="Music, and nothing else; files need more than max_lat_len latent rows (47.5 s at the default 512).",
            role="data_policy", canvas_key="musika_data", output_key="data", output_label="audio", output_kind="data",
            summary_fields=["max_lat_len", "samples_per_epoch"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "max_lat_len", "label": "Latent Rows per Array", "kind": "integer", "section": "Encoding", "default": MAX_LAT_LEN},
                {"key": "samples_per_epoch", "label": "Samples per Epoch", "kind": "integer", "section": "Training", "default": TOTSAMPLES},
                {"key": "gp_max_weight", "label": "Max Gradient Penalty Weight", "kind": "number", "section": "Training", "default": GP_MAX_WEIGHT},
                {"key": "ema_decay", "label": "Generator EMA Decay", "kind": "number", "section": "Training", "default": EMA_DECAY},
                {"key": "restore_optimizer", "label": "Continue Released Optimiser", "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "musika_sampling": policy(
            node_type="musika_sampling", title="Musika Sampler",
            description="No prompt: the seed picks the piece, truncation how far its random vectors may stray; length is eval.duration_seconds.",
            role="sampler_policy", canvas_key="musika_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["truncation"],
            fields=[
                {"key": "truncation", "label": "Truncation (std bound)", "kind": "number", "section": "Sampling", "default": TRUNCATION},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Musika Trainer",
            description="Upstream's objective: hinge critic + adaptive R1 penalty, generator -D(fake), Keras Adam, generator EMA.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "audio", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[key], key.removeprefix("musika_")) for key in ("musika_data", "musika_sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _PORTS]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["musika"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "max_lat_len": int(data.get("max_lat_len", MAX_LAT_LEN)),
        "samples_per_epoch": int(data.get("samples_per_epoch", TOTSAMPLES)),
        "gp_max_weight": float(data.get("gp_max_weight", GP_MAX_WEIGHT)),
        "ema_decay": float(data.get("ema_decay", EMA_DECAY)),
        "restore_optimizer": bool(data.get("restore_optimizer", True)),
        "truncation": float(sampler.get("truncation", TRUNCATION)),
    }
