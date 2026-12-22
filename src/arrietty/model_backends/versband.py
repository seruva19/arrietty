from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.versband import validate_versband_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params, required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "versband"
GRAPH_NAME = "VersBand"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.versband", "train_versband_lora"),
    "generate": ("native", "arrietty.training.versband", "generate_versband"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_versband", "runtime_versband", "trainer_versband"
OUTPUT_SUFFIX = "node-versband"
CLIP_WINDOW_OVERRIDES = {"max_duration": 20}
ADAPTER_TARGETS = "wq,wk,wv,wk_y,wv_y,wo"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "dropout": 0.0}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "versband_stems", "versband_features", "versband_initialization", "versband_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="VersBand Model", description="Official AccompBand CFM and first-stage VAE.", backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
            {"key": "model_variant", "label": "Architecture", "kind": "select", "section": "Model", "default": "accompband", "options": ["accompband"]},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["versband_checkpoints"]},
            {"key": "vendor_repo", "label": "VersBand Source", "kind": "path", "section": "Paths", "default": defaults["versband_vendor"]},
        ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="VersBand Runtime", description="Staged VAE/base initialization and LoRA runtime.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
        "versband_stems": policy(node_type="versband_stems", title="VersBand Stem Mapping", description="Maps training stems and supplies the vocal reference used for inference.", role="conditioning_policy", canvas_key="versband_stems", output_key="conditioning", output_label="conditioning", output_kind="conditioning", summary_fields=["caption_column", "vocal_audio_column", "reference_audio_path"], fields=[
            {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
            {"key": "vocal_audio_column", "label": "Vocal Audio Column", "kind": "string", "section": "Manifest", "default": "vocal_audio_path"},
            {"key": "reference_audio_path", "label": "Reference Vocal Audio", "kind": "path", "section": "Inference", "default": "", "help": "Fallback vocal reference; eval.reference_audio takes precedence. Matching manifest feature arrays may be used."},
        ]),
        "versband_features": policy(node_type="versband_features", title="VersBand Feature Cache", description="Official-compatible mel, MIDI and beat conditioning.", role="precompute_policy", canvas_key="versband_features", output_key="precompute", output_label="precompute", output_kind="precompute", summary_fields=["midi_column", "beats_column"], fields=[
            {"key": "midi_column", "label": "MIDI Array Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
            {"key": "beats_column", "label": "Beat Array Column", "kind": "string", "section": "Manifest", "default": "beats_path"},
            {"key": "duration_seconds", "label": "Clip Duration", "kind": "number", "section": "Features", "default": 20.0},
        ]),
        "versband_initialization": policy(node_type="versband_initialization", title="VersBand Base Initialization", description="Loads or trains the first-stage VAE and base CFM before LoRA.", role="base_initialization", canvas_key="versband_initialization", output_key="initialization", output_label="initialization", output_kind="initialization", summary_fields=["ae_warmup_epochs", "base_warmup_epochs"], fields=[
            {"key": "ae_checkpoint_path", "label": "VAE Checkpoint (optional)", "kind": "path", "section": "Assets", "default": ""},
            {"key": "base_checkpoint_path", "label": "Base CFM Checkpoint (optional)", "kind": "path", "section": "Assets", "default": ""},
            {"key": "vocoder_path", "label": "HiFi-GAN Checkpoint", "kind": "path", "section": "Assets", "default": ""},
            {"key": "text_encoder", "label": "Text Encoder", "kind": "string", "section": "Assets", "default": "google/flan-t5-large"},
            {"key": "ae_warmup_epochs", "label": "VAE Epochs", "kind": "integer", "section": "Initialization", "default": 1},
            {"key": "base_warmup_epochs", "label": "Base CFM Epochs", "kind": "integer", "section": "Initialization", "default": 1},
        ]),
        "versband_sampling": policy(node_type="versband_sampling", title="VersBand Sampler", description="Flow steps and classifier-free guidance.", role="sampler_policy", canvas_key="versband_sampling", output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["inference_steps", "guidance_scale"], fields=[
            {"key": "inference_steps", "label": "Flow Steps", "kind": "integer", "section": "Sampling", "default": 25},
            {"key": "guidance_scale", "label": "CFG", "kind": "number", "section": "Sampling", "default": 3.0},
        ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="VersBand LoRA Trainer", description="AccompBand CFM LoRA after explicit base initialization.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
            {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": True, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "precompute", "label": "precompute", "kind": "precompute", "required": True, "allowed_source_roles": ["precompute_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "initialization", "label": "initialization", "kind": "initialization", "required": True, "allowed_source_roles": ["base_initialization"], "allowed_source_backends": [BACKEND]},
            {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
        ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[k], k.removeprefix("versband_")) for k in ("versband_stems", "versband_features", "versband_initialization", "versband_sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": key, "source_port": port, "target": "trainer", "target_port": port} for key, port in (("stems", "conditioning"), ("features", "precompute"), ("initialization", "initialization"), ("sampling", "sampler"))]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": key, "source_port": port, "target": "inference", "target_port": port} for key, port in (("stems", "conditioning"), ("features", "precompute"), ("initialization", "initialization"), ("sampling", "sampler"))]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    stems, features = params(optional_inputs.get("conditioning")), params(optional_inputs.get("precompute"))
    init, sampler = params(optional_inputs.get("initialization")), params(optional_inputs.get("sampler"))
    payload["trainer"]["vendor_repo"] = str(required_param(model_node, "vendor_repo"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["versband"] = {
        "caption_column": str(stems.get("caption_column", "caption")), "vocal_audio_column": str(stems.get("vocal_audio_column", "vocal_audio_path")),
        "reference_audio_path": str(stems.get("reference_audio_path", "")),
        "midi_column": str(features.get("midi_column", "midi_path")), "beats_column": str(features.get("beats_column", "beats_path")), "duration_seconds": float(features.get("duration_seconds", 20.0)),
        "ae_checkpoint_path": str(init.get("ae_checkpoint_path", "")), "base_checkpoint_path": str(init.get("base_checkpoint_path", "")), "vocoder_path": str(init.get("vocoder_path", "")),
        "text_encoder": str(init.get("text_encoder", "google/flan-t5-large")), "ae_warmup_epochs": int(init.get("ae_warmup_epochs", 1)), "base_warmup_epochs": int(init.get("base_warmup_epochs", 1)),
        "inference_steps": int(sampler.get("inference_steps", 25)), "guidance_scale": float(sampler.get("guidance_scale", 3.0)),
    }
