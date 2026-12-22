from __future__ import annotations
from pathlib import Path
from typing import Any

from arrietty.configs.gansynth import VARIANTS, validate_gansynth_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "gansynth", "GANSynth"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.gansynth", "train_gansynth"),
                    "generate": ("native", "arrietty.training.gansynth", "generate_gansynth")}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_gansynth", "runtime_gansynth", "trainer_gansynth"
OUTPUT_SUFFIX = "node-gansynth"
ADAPTER_TARGETS = "generator,discriminator"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "gansynth_data", "gansynth_sampling", TRAINER_NODE_TYPE]
READINESS = {"support": "implemented", "note": "The all-instruments Magenta release is converted to a TensorFlow-free PyTorch implementation with full-model training and EMA WAV generation.",
             "terms": "Apache-2.0 code. The checkpoint has no separate licence file and is conditional under Magenta's repository-wide Apache-2.0 terms.", "non_commercial": False}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}
_PORTS = (("data", "data"), ("sampling", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="GANSynth Model",
            description="Pitch-conditioned four-second instrument notes from Magenta GANSynth.", backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["gansynth_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths", "default": defaults["gansynth_vendor"]},
            ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="GANSynth Runtime",
            description="Full-model fp32 GAN training with TensorFlow Adam state and generator EMA.", backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=1, batch_size_default=8, grad_accum_default=1, auto_download_default=True)),
        "gansynth_data": policy(node_type="gansynth_data", title="GANSynth Notes", description="Mono instrument notes with MIDI pitch 24..84.",
            role="data_policy", canvas_key="gansynth_data", output_key="data", output_label="notes", output_kind="data",
            summary_fields=["audio_column", "pitch_column"], fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "pitch_column", "label": "Pitch Column", "kind": "string", "section": "Manifest", "default": "pitch"},
                {"key": "restore_optimizer", "label": "Continue Released Optimiser", "kind": "boolean", "section": "Training", "default": True},
                {"key": "ema_decay", "label": "Generator EMA Decay", "kind": "number", "section": "Training", "default": 0.999},
            ]),
        "gansynth_sampling": policy(node_type="gansynth_sampling", title="GANSynth Sampler", description="Requested MIDI pitches and output count.",
            role="sampler_policy", canvas_key="gansynth_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["pitches", "num_outputs"], fields=[
                {"key": "pitches", "label": "MIDI Pitches", "kind": "string", "section": "Sampling", "default": "36,48,60,72"},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Sampling", "default": 4},
            ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="GANSynth Trainer",
            description="Wasserstein GAN with gradient penalty, pitch auxiliary losses, TensorFlow Adam, and EMA.", backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "data", "label": "notes", "kind": "data", "required": True, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[key], key.removeprefix("gansynth_")) for key in ("gansynth_data", "gansynth_sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, sampler = params(optional_inputs.get("data")), params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor: payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"; payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["gansynth"] = {"audio_column": str(data.get("audio_column", "audio_path")), "pitch_column": str(data.get("pitch_column", "pitch")),
                           "restore_optimizer": bool(data.get("restore_optimizer", True)), "ema_decay": float(data.get("ema_decay", 0.999)),
                           "pitches": str(sampler.get("pitches", "36,48,60,72")), "num_outputs": int(sampler.get("num_outputs", 4))}
