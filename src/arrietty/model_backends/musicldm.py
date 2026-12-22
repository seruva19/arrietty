from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params, required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "musicldm", "MusicLDM"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.musicldm", "train_musicldm_lora"), "generate": ("native", "arrietty.training.musicldm", "generate_musicldm")}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_musicldm", "runtime_musicldm", "trainer_musicldm"
OUTPUT_SUFFIX, ADAPTER_TARGETS = "node-musicldm", "to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "dropout": 0.0}
CLIP_WINDOW_OVERRIDES, CHECKPOINT_OVERRIDES = {"max_duration": 10}, {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musicldm_conditioning", "musicldm_mixup", "musicldm_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="MusicLDM Model", description="Official 16 kHz MusicLDM Diffusers checkpoint.", backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
            {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": "ircam-reach/musicldm", "options": ["ircam-reach/musicldm"]},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["musicldm_checkpoints"]},
            {"key": "vendor_repo", "label": "MusicLDM Source", "kind": "path", "section": "Paths", "default": defaults["musicldm_vendor"]},
        ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="MusicLDM Runtime", description="DDPM objective over official components.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
        "musicldm_conditioning": policy(node_type="musicldm_conditioning", title="MusicLDM CLAP Conditioning", description="Caption mapping for the frozen CLAP encoder.", role="conditioning_policy", canvas_key="musicldm_conditioning", output_key="conditioning", output_label="conditioning", output_kind="conditioning", summary_fields=["caption_column"], fields=[
            {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
            {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Audio", "default": 10.0},
        ]),
        "musicldm_mixup": policy(node_type="musicldm_mixup", title="MusicLDM Latent Mixup", description="Beta-distributed latent mixing from the MusicLDM training design.", role="augmentation_policy", canvas_key="musicldm_mixup", output_key="augmentation", output_label="augmentation", output_kind="augmentation", summary_fields=["latent_mixup_probability", "mixup_beta"], fields=[
            {"key": "latent_mixup_probability", "label": "Mixup Probability", "kind": "number", "section": "Augmentation", "default": 0.25},
            {"key": "mixup_beta", "label": "Beta Shape", "kind": "number", "section": "Augmentation", "default": 5.0},
        ]),
        "musicldm_sampling": policy(node_type="musicldm_sampling", title="MusicLDM Sampler", description="DDIM steps, CFG, and negative prompt.", role="sampler_policy", canvas_key="musicldm_sampling", output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["inference_steps", "guidance_scale"], fields=[
            {"key": "inference_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 100},
            {"key": "guidance_scale", "label": "CFG", "kind": "number", "section": "Sampling", "default": 2.0},
            {"key": "negative_prompt", "label": "Negative Prompt", "kind": "string", "section": "Sampling", "default": "low quality, noisy"},
        ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="MusicLDM LoRA Trainer", description="Epsilon-prediction LoRA with frozen CLAP/VAE/vocoder.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
            {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": True, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "augmentation", "label": "augmentation", "kind": "augmentation", "required": False, "allowed_source_roles": ["augmentation_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
        ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[key], key.removeprefix("musicldm_")) for key in ("musicldm_conditioning", "musicldm_mixup", "musicldm_sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "trainer", "target_port": port} for source, port in (("conditioning", "conditioning"), ("mixup", "augmentation"), ("sampling", "sampler"))]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]: return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "inference", "target_port": port} for source, port in (("conditioning", "conditioning"), ("mixup", "augmentation"), ("sampling", "sampler"))]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    conditioning, mixup, sampler = params(optional_inputs.get("conditioning")), params(optional_inputs.get("augmentation")), params(optional_inputs.get("sampler"))
    payload["trainer"]["vendor_repo"] = str(required_param(model_node, "vendor_repo")); payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["musicldm"] = {
        "caption_column": str(conditioning.get("caption_column", "caption")), "duration_seconds": float(conditioning.get("duration_seconds", 10.0)),
        "latent_mixup_probability": float(mixup.get("latent_mixup_probability", 0.25)), "mixup_beta": float(mixup.get("mixup_beta", 5.0)),
        "inference_steps": int(sampler.get("inference_steps", 100)), "guidance_scale": float(sampler.get("guidance_scale", 2.0)),
        "negative_prompt": str(sampler.get("negative_prompt", "low quality, noisy")),
    }
