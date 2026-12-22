from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.rave import N_SIGNAL, PHASE_1_STEPS, VARIANTS, validate_rave_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "rave", "RAVE"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.rave", "train_rave"),
    "generate": ("native", "arrietty.training.rave", "generate_rave"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_rave", "runtime_rave", "trainer_rave"
OUTPUT_SUFFIX = "node-rave"
# Not LoRA: upstream's transfer learning trains the whole encoder, decoder and discriminator.
ADAPTER_TARGETS = "encoder,decoder,discriminator"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "rave_data", "rave_source", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "RAVE, the realtime audio variational autoencoder (acids-ircam), at 48 kHz: a recording is encoded through a PQMF "
        "filter bank into a low-rate latent and decoded by a model trained on another sound, which re-synthesises it in that "
        "timbre. The three complete IIL training checkpoints (two organ models, one voice model) are fine-tuned on "
        "recordings of a new sound with the IIL fork's transfer learning: spectral distances, KL, then hinge adversarial "
        "and feature-matching terms, encoder, decoder and discriminator all training."
    ),
    "terms": (
        "Non-commercial. RAVE's code (acids-ircam/RAVE and the IIL fork victor-shepardson/RAVE) and cached_conv are "
        "CC BY-NC 4.0; the checkpoints are the Intelligent-Instruments-Lab/rave-models collection, CC BY-NC 4.0, trained on "
        "archive.org organ recordings and public speech and singing corpora."
    ),
    "non_commercial": True,
}
# float32 only, as upstream trains: the compiler pins trainer.precision, so the control is not offered
RUNTIME_FLAGS = {"num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="RAVE Model",
            description="RAVE variational autoencoder (IIL fork, CC BY-NC 4.0): PQMF -> encoder -> latent -> decoder, 48 kHz mono.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["rave_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": str(Path(defaults["rave_vendor"]).parent / "RAVE")},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="RAVE Runtime",
            description="Encoder, decoder and discriminator train in float32; the discriminator steps on every fourth batch after phase 1.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=8, grad_accum_default=1, auto_download_default=True),
        ),
        "rave_data": policy(
            node_type="rave_data", title="RAVE Recordings",
            description="Recordings of the sound to learn (any audio; resampled to 48 kHz mono and cut into random crops).",
            role="data_policy", canvas_key="rave_data", output_key="data", output_label="recordings", output_kind="data",
            summary_fields=["n_signal", "phase_1_steps"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "n_signal", "label": "Crop (samples)", "kind": "integer", "section": "Training", "default": N_SIGNAL},
                {"key": "phase_1_steps", "label": "Reconstruction-only Steps", "kind": "integer", "section": "Training", "default": PHASE_1_STEPS},
                {"key": "allpass_p", "label": "All-pass Augmentation Probability", "kind": "number", "section": "Training", "default": 0.8},
                {"key": "discriminator_learning_rate", "label": "Discriminator Learning Rate", "kind": "number", "section": "Training", "default": 1e-4},
            ],
        ),
        "rave_source": policy(
            node_type="rave_source", title="RAVE Source",
            description="A recording re-synthesised through the model: encoded, then decoded in the model's timbre.",
            role="prompt_policy", canvas_key="rave_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "temperature"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "temperature", "label": "Latent Temperature (0 = mean)", "kind": "number", "section": "Latent", "default": 0.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="RAVE Trainer",
            description="The IIL fork's transfer learning: spectral distances and KL, then hinge GAN + 20 x feature matching; Adam (0.5, 0.9).",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "recordings", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "source", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["rave_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["rave_source"], "source")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    source = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["rave"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "n_signal": int(data.get("n_signal", N_SIGNAL)),
        "phase_1_steps": int(data.get("phase_1_steps", PHASE_1_STEPS)),
        "allpass_p": float(data.get("allpass_p", 0.8)),
        "discriminator_learning_rate": float(data.get("discriminator_learning_rate", 1e-4)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "temperature": float(source.get("temperature", 0.0)),
    }
