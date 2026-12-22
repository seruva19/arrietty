from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.ddsp_timbre import EXAMPLE_SECONDS, HOP_SECONDS, VARIANTS, validate_ddsp_timbre_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "ddsp_timbre", "DDSP Timbre Transfer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.ddsp_timbre", "train_ddsp_timbre"),
    "generate": ("native", "arrietty.training.ddsp_timbre", "generate_ddsp_timbre"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_ddsp_timbre", "runtime_ddsp_timbre", "trainer_ddsp_timbre"
OUTPUT_SUFFIX = "node-ddsp-timbre"
# The decoder and the reverb impulse response train whole, as in upstream's trainer.
ADAPTER_TARGETS = "decoder,reverb_ir"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "ddsp_timbre_data", "ddsp_timbre_source", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Magenta's DDSP solo-instrument autoencoder (ICLR 2020), not DDSP-SVC: CREPE pitch and loudness drive a GRU decoder "
        "that plays a 60-harmonic synthesiser, filtered noise and a learned reverb at 16 kHz. The five released "
        "instruments are fine-tuned on recordings of a new sound with upstream's multi-scale spectral loss, and any "
        "monophonic recording is re-synthesised in that timbre. TensorFlow is not used; the PyTorch runtime preserves "
        "the released tensor and signal contracts."
    ),
    "terms": (
        "Apache-2.0 (magenta/ddsp). The checkpoints are the pretrained models Magenta publishes for that project's "
        "Apache-2.0 timbre-transfer colab, with no separate licence file; the paper describes the violin data as MusOpen's "
        "royalty-free recordings and does not document the others'. CREPE weights via torchcrepe (MIT)."
    ),
    "non_commercial": False,
}
# float32 only, as upstream trains: the compiler pins trainer.precision, so the control is not offered
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="DDSP Timbre Model",
            description="Magenta DDSP solo-instrument autoencoder: CREPE f0 + loudness -> GRU -> harmonic + noise synth + reverb, 16 kHz.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Instrument", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["ddsp_timbre_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["ddsp_timbre_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="DDSP Timbre Runtime",
            description="CREPE pitch is computed once per 20 s chunk; each step synthesises a batch of 4 s windows (float32).",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=30, batch_size_default=32, grad_accum_default=1, auto_download_default=True),
        ),
        "ddsp_timbre_data": policy(
            node_type="ddsp_timbre_data", title="DDSP Timbre Recordings",
            description="Monophonic recordings of the sound to learn (one instrument or voice, no accompaniment); longer is better.",
            role="data_policy", canvas_key="ddsp_timbre_data", output_key="data", output_label="recordings", output_kind="data",
            summary_fields=["example_seconds", "hop_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "example_seconds", "label": "Window (s)", "kind": "number", "section": "Training", "default": EXAMPLE_SECONDS},
                {"key": "hop_seconds", "label": "Window Hop (s)", "kind": "number", "section": "Training", "default": HOP_SECONDS},
                {"key": "resume_optimizer", "label": "Resume Adam State", "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "ddsp_timbre_source": policy(
            node_type="ddsp_timbre_source", title="DDSP Timbre Source",
            description="A monophonic recording whose pitch and loudness are re-synthesised in the model's timbre.",
            role="prompt_policy", canvas_key="ddsp_timbre_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "key_shift", "label": "Pitch Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="DDSP Timbre Trainer",
            description="Upstream's objective: multi-scale spectral loss, Adam 3e-4 with 0.98/10k decay, clip 3; the whole model resumes from the checkpoint.",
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
    return [node_payload(defs["ddsp_timbre_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["ddsp_timbre_source"], "source")]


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
    payload["ddsp_timbre"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "example_seconds": float(data.get("example_seconds", EXAMPLE_SECONDS)),
        "hop_seconds": float(data.get("hop_seconds", HOP_SECONDS)),
        "resume_optimizer": bool(data.get("resume_optimizer", True)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "key_shift": float(source.get("key_shift", 0.0)),
    }
