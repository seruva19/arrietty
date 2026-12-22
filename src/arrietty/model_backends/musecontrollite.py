from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params, required_param, split_list
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND = "musecontrollite"
GRAPH_NAME = "MuseControlLite"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.musecontrollite", "train_musecontrollite"), "generate": ("native", "arrietty.training.musecontrollite", "generate_musecontrollite")}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_musecontrollite", "runtime_musecontrollite", "trainer_musecontrollite"
OUTPUT_SUFFIX = "node-musecontrollite"
CLIP_WINDOW_OVERRIDES = {"max_duration": 47}
ADAPTER_TARGETS = "to_k_ip,to_v_ip,conv_out"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musecontrol_conditions", "musecontrol_precompute", "musecontrol_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="MuseControlLite Model", description="Trainable control adapters for Stable Audio Open 1.0.", backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant"], fields=[
            {"key": "model_variant", "label": "Base", "kind": "select", "section": "Model", "default": "musecontrollite-stable-audio-open-1.0", "options": ["musecontrollite-stable-audio-open-1.0"]},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["musecontrollite_checkpoints"]},
            {"key": "vendor_repo", "label": "MuseControlLite Source", "kind": "path", "section": "Paths", "default": defaults["musecontrollite_vendor"]},
        ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="MuseControlLite Runtime", description="Accelerate runtime for official control-adapter training.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE, fields=runtime_profile_fields(epochs_default=10, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
        "musecontrol_conditions": policy_node_spec(node_type="musecontrol_conditions", title="Musical Controls", description="Composable melody, rhythm, dynamics, and audio control channels.", backend=BACKEND, role="conditioning_policy", canvas_key="musecontrol_conditions", output_key="conditioning", output_label="controls", output_kind="conditioning", summary_fields=["condition_types", "stereo_melody"], fields=[
            {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
            {"key": "reference_audio_column", "label": "Control Audio Column", "kind": "string", "section": "Dataset", "default": "reference_audio_path", "help": "Inference uses this column in the first manifest row, or audio_path if empty. Suite cases share that control; their text is separate."},
            {"key": "condition_types", "label": "Controls", "kind": "string", "section": "Controls", "default": "melody"},
            {"key": "stereo_melody", "label": "Stereo Melody", "kind": "boolean", "section": "Controls", "default": False},
        ]),
        "musecontrol_precompute": policy_node_spec(node_type="musecontrol_precompute", title="Control Feature + VAE Cache", description="Extract control curves and Stable Audio VAE latents before training.", backend=BACKEND, role="preprocess_policy", canvas_key="musecontrol_precompute", output_key="precompute", output_label="precompute", output_kind="preprocess", summary_fields=[], fields=[]),
        "musecontrol_sampling": policy_node_spec(node_type="musecontrol_sampling", title="MuseControlLite Sampling", description="Independent text, control, and audio guidance plus edit masks.", backend=BACKEND, role="sampler_policy", canvas_key="musecontrol_sampling", output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["guidance_text", "guidance_control"], fields=[
            {"key": "guidance_text", "label": "Text CFG", "kind": "number", "section": "Guidance", "default": 7.0},
            {"key": "guidance_control", "label": "Control CFG", "kind": "number", "section": "Guidance", "default": 1.5},
            {"key": "guidance_audio", "label": "Audio CFG", "kind": "number", "section": "Guidance", "default": 1.0},
            {"key": "denoise_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 50},
            {"key": "audio_mask_start_seconds", "label": "Audio Mask Start", "kind": "number", "section": "Editing", "default": 0},
            {"key": "audio_mask_end_seconds", "label": "Audio Mask End", "kind": "number", "section": "Editing", "default": 47},
            {"key": "attribute_mask_start_seconds", "label": "Attribute Mask Start", "kind": "number", "section": "Editing", "default": 0},
            {"key": "attribute_mask_end_seconds", "label": "Attribute Mask End", "kind": "number", "section": "Editing", "default": 0},
        ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="MuseControlLite Trainer", description="Trains official attention processors and condition extractors while the base model stays frozen.", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
            {"key": "conditioning", "label": "controls", "kind": "conditioning", "required": False, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "precompute", "label": "precompute", "kind": "preprocess", "required": False, "allowed_source_roles": ["preprocess_policy"], "allowed_source_backends": [BACKEND]},
            {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
        ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["musecontrol_conditions"], "conditioning"), node_payload(defs["musecontrol_precompute"], "precompute"), node_payload(defs["musecontrol_sampling"], "sampler")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": key, "source_port": "conditioning" if key == "conditioning" else key, "target": "trainer", "target_port": key} for key in ("conditioning", "precompute", "sampler")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs["dataset_source"], "dataset-source", {"manifest_csv": ""}),
        node_payload(defs["musecontrol_conditions"], "conditioning"),
        node_payload(defs["musecontrol_sampling"], "sampler"),
    ]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "dataset-source", "source_port": "dataset_source", "target": "inference", "target_port": "dataset_source"},
        *[{"source": key, "source_port": "conditioning" if key == "conditioning" else key, "target": "inference", "target_port": key} for key in ("conditioning", "sampler")],
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    controls, sampler = params(optional_inputs.get("conditioning")), params(optional_inputs.get("sampler"))
    payload["trainer"]["vendor_repo"] = str(required_param(model_node, "vendor_repo"))
    payload["musecontrol"] = {
        "caption_column": str(controls.get("caption_column", "caption")), "reference_audio_column": str(controls.get("reference_audio_column", "reference_audio_path")),
        "condition_types": split_list(controls.get("condition_types", "melody")), "stereo_melody": bool(controls.get("stereo_melody", False)),
        **{key: float(sampler.get(key, default)) for key, default in (("guidance_text", 7), ("guidance_control", 1.5), ("guidance_audio", 1), ("audio_mask_start_seconds", 0), ("audio_mask_end_seconds", 47), ("attribute_mask_start_seconds", 0), ("attribute_mask_end_seconds", 0))},
        "denoise_steps": int(sampler.get("denoise_steps", 50)),
    }
