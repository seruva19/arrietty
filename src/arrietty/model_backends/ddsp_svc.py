from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.ddsp_svc import F0_EXTRACTORS, K_STEP_MAX, VARIANTS, validate_ddsp_svc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "ddsp_svc", "DDSP-SVC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.ddsp_svc", "train_ddsp_svc"),
    "generate": ("native", "arrietty.training.ddsp_svc", "generate_ddsp_svc"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_ddsp_svc", "runtime_ddsp_svc", "trainer_ddsp_svc"
OUTPUT_SUFFIX = "node-ddsp-svc"
# The cascade is fine-tuned whole, as upstream fine-tunes its pre-trained model.
ADAPTER_TARGETS = "ddsp_model,diff_model"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "ddsp_svc_data", "ddsp_svc_source", "ddsp_svc_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Singing voice conversion with release 5.0's DDSP cascade: ContentVec units, pitch and loudness drive a "
        "combtooth synthesiser whose mel a shallow diffusion refines for NSF-HiFiGAN. ContentVec comes from its MIT "
        "Transformers port and pitch from harvest or CREPE, replacing upstream's fairseq and unlicensed RMVPE; the "
        "published checkpoint fits only the release-5.0 code, which is what is vendored."
    ),
    "terms": "MIT code; OpenVPI NSF-HiFiGAN weights CC BY-NC-SA 4.0, so every run is non-commercial.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="DDSP-SVC Model",
            description="Release 5.0 fast cascade: combtooth DDSP + 6-layer shallow diffusion, 44.1 kHz NSF-HiFiGAN.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["ddsp_svc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["ddsp_svc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="DDSP-SVC Runtime",
            description="Units, pitch, loudness and mels are computed once per file; each step trains on random 2 s crops.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=20, batch_size_default=8, grad_accum_default=1, auto_download_default=True),
        ),
        "ddsp_svc_data": policy(
            node_type="ddsp_svc_data", title="DDSP-SVC Voice Clips",
            description="Clean recordings of the target voice, each longer than the training crop.",
            role="data_policy", canvas_key="ddsp_svc_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["f0_extractor", "clip_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "f0_extractor", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest", "options": list(F0_EXTRACTORS)},
                {"key": "clip_seconds", "label": "Training Crop (s)", "kind": "number", "section": "Training", "default": 2.0},
            ],
        ),
        "ddsp_svc_source": policy(
            node_type="ddsp_svc_source", title="DDSP-SVC Source Recording",
            description="The sung recording to convert into the trained voice.",
            role="prompt_policy", canvas_key="ddsp_svc_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Source", "default": 0.0},
            ],
        ),
        "ddsp_svc_sampling": policy(
            node_type="ddsp_svc_sampling", title="DDSP-SVC Sampler",
            description="How many final diffusion steps refine the DDSP mel, and how the solver skips them.",
            role="sampler_policy", canvas_key="ddsp_svc_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["k_step", "method"],
            fields=[
                {"key": "k_step", "label": "Shallow Diffusion Steps", "kind": "integer", "section": "Sampling", "default": K_STEP_MAX},
                {"key": "speedup", "label": "Speed-up", "kind": "integer", "section": "Sampling", "default": 10},
                {"key": "method", "label": "Solver", "kind": "select", "section": "Sampling", "default": "dpm-solver",
                 "options": ["dpm-solver", "ddim", "pndm", "unipc"]},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="DDSP-SVC Cascade Trainer",
            description="Upstream's summed DDSP mel MSE and diffusion noise MSE; the whole cascade is fine-tuned.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "source", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ddsp_svc_data"], "data"), node_payload(defs["ddsp_svc_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["ddsp_svc_source"], "source")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    source = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["ddsp_svc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "f0_extractor": str(data.get("f0_extractor", "harvest")),
        "clip_seconds": float(data.get("clip_seconds", 2.0)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "key_shift": float(source.get("key_shift", 0.0)),
        "k_step": int(sampler.get("k_step", K_STEP_MAX)),
        "speedup": int(sampler.get("speedup", 10)),
        "method": str(sampler.get("method", "dpm-solver")),
    }
