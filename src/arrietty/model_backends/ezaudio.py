"""Arrietty graph for EzAudio-S3 L/XL diffusion LoRA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.ezaudio import VARIANTS, validate_ezaudio_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "ezaudio", "EzAudio S3"
ASSET_DOWNLOAD_DEFAULT = True
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.ezaudio", "train_ezaudio_lora"),
    "generate": ("native", "arrietty.training.ezaudio", "generate_ezaudio"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_ezaudio", "runtime_ezaudio", "trainer_ezaudio"
OUTPUT_SUFFIX = "node-ezaudio"
# Exact projection names must be checked against provisioned state dictionaries before loading.
ADAPTER_TARGETS = "to_q,to_k,to_v,proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS: list[str] = []
INFERENCE_OMIT_INPUTS = {"data"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "ezaudio_data", "ezaudio_prompt", "ezaudio_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "S3 L and XL support LoRA training, base or adapter WAV generation, and inpainting with samples outside the edit interval preserved. The standard runtime provisions exact S3/VAE assets and pinned FLAN-T5 files. ControlNet is unsupported.",
    "terms": "OpenSound/EzAudio release declares MIT; FLAN-T5 declares Apache-2.0. Retain notices and verify asset provenance.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="EzAudio S3 Model", backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            description="Pair the S3 L/XL checkpoint with its configuration, the 24 kHz VAE and pinned FLAN-T5 snapshot.",
            summary_fields=["model_variant", "model_checkpoint"],
            fields=[
                {"key": "model_variant", "label": "S3 Variant", "kind": "select", "section": "Model", "default": "s3_l", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Assets Directory", "kind": "path", "section": "Paths", "default": defaults.get("ezaudio_checkpoints", "checkpoints/ezaudio")},
                {"key": "max_steps", "label": "Maximum Optimizer Steps", "kind": "integer", "section": "LoRA training", "default": 1000, "min": 1},
                {"key": "adapter_target_modules", "label": "Inference LoRA Targets", "kind": "string", "section": "Adapter inference", "default": ADAPTER_TARGETS},
                {"key": "adapter_rank", "label": "Inference Adapter Rank", "kind": "integer", "section": "Adapter inference", "default": 16, "min": 1},
                {"key": "adapter_alpha", "label": "Inference Adapter Alpha", "kind": "integer", "section": "Adapter inference", "default": 32, "min": 1},
                {"key": "source_dir", "label": "Pinned Upstream Source", "kind": "path", "section": "Local pinned assets", "default": ""},
                {"key": "asset_manifest", "label": "SHA-256 Asset Manifest", "kind": "path", "section": "Local pinned assets", "default": ""},
                *({"key": key, "label": label, "kind": "path", "section": "Local pinned assets", "default": str(Path(defaults.get("ezaudio_checkpoints", "checkpoints/ezaudio")) / filename)} for key, label, filename in (
                    ("model_checkpoint", "S3 Checkpoint", "ezaudio_s3_l.pt"), ("model_config", "S3 YAML", "ezaudio-l.yml"),
                    ("vae_checkpoint", "VAE 1m.pt", "vae/1m.pt"), ("vae_config", "VAE config.json", "vae/config.json"),
                    ("text_encoder_snapshot", "FLAN-T5 Snapshot", "flan-t5-large"))),
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="EzAudio Runtime", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            description="Native 24 kHz diffusion training with pinned automatic assets.",
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=1,
                                          grad_accum_default=1, auto_download_default=True),
        ),
        "ezaudio_data": policy(
            node_type="ezaudio_data", title="EzAudio CSV Clips", role="data_policy", canvas_key="ezaudio_data",
            description="Captioned 24 kHz audio; CSV requires audio_path, caption, split and audio_length.",
            output_key="data", output_label="clips", output_kind="data", summary_fields=["audio_column", "caption_column"],
            fields=[{"key": key, "label": label, "kind": "string", "section": "CSV", "default": default} for key, label, default in (
                ("audio_column", "Audio Path", "audio_path"), ("caption_column", "Caption", "caption"),
                ("split_column", "Split", "split"), ("audio_length_column", "Audio Length", "audio_length"))],
        ),
        "ezaudio_prompt": policy(
            node_type="ezaudio_prompt", title="EzAudio Prompt", role="prompt_policy", canvas_key="ezaudio_prompt",
            description="Text-to-audio prompt and optional inpainting of a mono 24 kHz WAV (up to 10 seconds).", output_key="prompt", output_label="prompt",
            output_kind="prompt", summary_fields=["prompt", "seconds"], fields=[
                {"key": "prompt", "label": "Prompt", "kind": "string", "section": "Generation", "default": "A gentle rain falling on leaves"},
                {"key": "seconds", "label": "Seconds", "kind": "number", "section": "Generation", "default": 10.0},
                {"key": "init_audio", "label": "Initial Audio WAV", "kind": "path", "section": "Inpainting", "default": ""},
                {"key": "edit_start", "label": "Edit Start (seconds)", "kind": "number", "section": "Inpainting", "default": None},
                {"key": "edit_end", "label": "Edit End (seconds)", "kind": "number", "section": "Inpainting", "default": None},
            ],
        ),
        "ezaudio_sampling": policy(
            node_type="ezaudio_sampling", title="EzAudio DDIM", role="sampler_policy", canvas_key="ezaudio_sampling",
            description="V-prediction DDIM sampling with classifier-free guidance.", output_key="sampler",
            output_label="sampler", output_kind="sampler", summary_fields=["steps", "guidance_scale"], fields=[
                {"key": "steps", "label": "DDIM Steps", "kind": "integer", "section": "Sampling", "default": 100},
                {"key": "guidance_scale", "label": "CFG", "kind": "number", "section": "Sampling", "default": 3.0},
                {"key": "seed", "label": "Seed", "kind": "integer", "section": "Sampling", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="EzAudio S3 LoRA Trainer", backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            description="LoRA on S3 diffusion projections; frozen VAE and FLAN-T5.",
            runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": key, "label": key, "kind": kind, "required": required,
                 "allowed_source_roles": [role], "allowed_source_backends": [BACKEND]}
                for key, kind, role, required in (("data", "data", "data_policy", True),
                                                   ("sampler", "sampler", "sampler_policy", False),
                                                   ("prompt", "prompt", "prompt_policy", False))
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ezaudio_data"], "data"), node_payload(defs["ezaudio_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ezaudio_sampling"], "sampling"),
            node_payload(defs["ezaudio_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "trainer", "target_port": port}
            for source, port in (("data", "data"), ("sampling", "sampler"))]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "inference", "target_port": port}
            for source, port in (("sampling", "sampler"), ("prompt", "prompt"))]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    model = params(model_node)
    # The Arrietty template starts at L; switching the variant updates only paths
    # that still name L defaults, leaving explicitly selected assets untouched.
    if model.get("model_variant") == "s3_xl":
        for key, old, new in (("model_checkpoint", "ezaudio_s3_l.pt", "ezaudio_s3_xl.pt"),
                              ("model_config", "ezaudio-l.yml", "ezaudio-xl.yml"),
                              ("text_encoder_snapshot", "flan-t5-large", "flan-t5-xl")):
            value = str(model.get(key, ""))
            if Path(value).name == old:
                model[key] = str(Path(value).with_name(new))
    data, prompt, sampler = (params(optional_inputs.get(key)) for key in ("data", "prompt", "sampler"))
    payload["trainer"].setdefault("auto_download_checkpoints", True)
    if payload.get("run_mode") == "generate":
        payload["lora"]["rank"] = int(model.get("adapter_rank", 16))
        payload["lora"]["alpha"] = int(model.get("adapter_alpha", 32))
        payload["lora"]["target_modules"] = [item.strip() for item in
                                               str(model.get("adapter_target_modules", ADAPTER_TARGETS)).split(",")
                                               if item.strip()]
    payload["ezaudio"] = {
        **{key: str(model.get(key, "")) for key in ("source_dir", "asset_manifest", "model_checkpoint", "model_config", "vae_checkpoint", "vae_config", "text_encoder_snapshot")},
        **{key: str(data.get(key, default)) for key, default in (("audio_column", "audio_path"),
             ("caption_column", "caption"), ("split_column", "split"), ("audio_length_column", "audio_length"))},
        "max_steps": int(model.get("max_steps", 1000)),
        "adapter_target_modules": str(model.get("adapter_target_modules", ADAPTER_TARGETS)),
        "adapter_rank": int(model.get("adapter_rank", 16)),
        "adapter_alpha": int(model.get("adapter_alpha", 32)),
        "prompt": str(prompt.get("prompt", "A gentle rain falling on leaves")),
        "seconds": float(prompt.get("seconds", 10.0)), "seed": int(sampler.get("seed", 0)),
        "init_audio": str(prompt.get("init_audio") or ""),
        "edit_start": prompt.get("edit_start"), "edit_end": prompt.get("edit_end"),
        "steps": int(sampler.get("steps", 100)), "guidance_scale": float(sampler.get("guidance_scale", 3.0)),
    }
