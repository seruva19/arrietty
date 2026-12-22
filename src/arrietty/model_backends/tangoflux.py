from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.tangoflux import MAX_SECONDS, VARIANTS, validate_tangoflux_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "tangoflux", "TangoFlux"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.tangoflux", "train_tangoflux_lora"),
    "generate": ("native", "arrietty.training.tangoflux", "generate_tangoflux"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_tangoflux", "runtime_tangoflux", "trainer_tangoflux"
OUTPUT_SUFFIX = "node-tangoflux"
ASSET_DOWNLOAD_DEFAULT = False
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
# diffusers FluxTransformer2DModel attention: the same four projections in joint and single blocks.
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "tangoflux_data", "tangoflux_prompt", "tangoflux_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Text to 44.1 kHz stereo audio up to 30 s: a Flux transformer over Stable Audio Open's VAE latents with "
        "FLAN-T5 conditioning and a duration token. LoRA on the attention projections under upstream's own flow "
        "loss; the checkpoint is loaded strictly where upstream loads it loosely, and guidance must exceed 1 "
        "because upstream's unguided branch does not run."
    ),
    "terms": "Non-commercial research use under the Stability AI Community License; WavCaps-derived data academic-only.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="TangoFlux Model",
            description="Flux transformer (6 joint + 18 single blocks) over Oobleck VAE latents, FLAN-T5-large text.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["tangoflux_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["tangoflux_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="TangoFlux Runtime",
            description="The VAE encodes each clip once; each step runs the text encoder and the transformer.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=4, auto_download_default=False),
        ),
        "tangoflux_data": policy(
            node_type="tangoflux_data", title="TangoFlux Clips",
            description="A recording and its caption per row; the first 30 s are used and the real length is the duration token.",
            role="data_policy", canvas_key="tangoflux_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["caption_dropout"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
                {"key": "caption_dropout", "label": "Caption Dropout (10%)", "kind": "boolean", "section": "Training", "default": False},
            ],
        ),
        "tangoflux_prompt": policy(
            node_type="tangoflux_prompt", title="TangoFlux Prompt",
            description="What to generate, and how long.",
            role="prompt_policy", canvas_key="tangoflux_prompt", output_key="prompt", output_label="prompt", output_kind="prompt",
            summary_fields=["prompt", "seconds"],
            fields=[
                {"key": "prompt", "label": "Prompt", "kind": "string", "section": "Prompt", "default": "Hammer slowly hitting the wooden table"},
                {"key": "seconds", "label": "Seconds", "kind": "number", "section": "Prompt", "default": 10.0},
            ],
        ),
        "tangoflux_sampling": policy(
            node_type="tangoflux_sampling", title="TangoFlux Sampler",
            description="Euler flow-matching steps and classifier-free guidance (must be above 1).",
            role="sampler_policy", canvas_key="tangoflux_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["steps", "guidance_scale"],
            fields=[
                {"key": "steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 25},
                {"key": "guidance_scale", "label": "CFG", "kind": "number", "section": "Guidance", "default": 4.5},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="TangoFlux LoRA Trainer",
            description="Upstream's flow-matching loss (noise minus latents, logit-normal timesteps).",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["tangoflux_data"], "data"), node_payload(defs["tangoflux_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["tangoflux_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    prompt = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["tangoflux"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "caption_column": str(data.get("caption_column", "caption")),
        "caption_dropout": bool(data.get("caption_dropout", False)),
        "prompt": str(prompt.get("prompt", "Hammer slowly hitting the wooden table")),
        "seconds": min(MAX_SECONDS, float(prompt.get("seconds", 10.0))),
        "steps": int(sampler.get("steps", 25)),
        "guidance_scale": float(sampler.get("guidance_scale", 4.5)),
    }
