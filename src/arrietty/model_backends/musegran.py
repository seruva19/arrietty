from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.musegran import (
    DATA_MODES,
    MAX_SECONDS,
    SAMPLERS,
    VARIANTS,
    validate_musegran_config as CONFIG_VALIDATOR,  # noqa: F401 - discovered by graph compiler
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND, GRAPH_NAME = "musegran", "MuseGran"
ADAPTER_TARGETS = ("all-linear",)
LORA_OVERRIDES = {"target_modules": ["all-linear"]}
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.musegran", "train_musegran"),
    "generate": ("native", "arrietty.training.musegran", "generate_musegran"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_musegran", "runtime_musegran", "trainer_musegran"
OUTPUT_SUFFIX = "node-musegran"
CLIP_WINDOW_OVERRIDES = {"max_duration": MAX_SECONDS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musegran_data", "musegran_conditioning", "musegran_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Qo and Co support native LoRA training, adapter save/reload, and base or adapter WAV generation. Real-data quality and device fit depend on the selected data and hardware.",
    "terms": "Review upstream source and checkpoint terms before use.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}
ASSET_OVERRIDES = {"download_checkpoints": False}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    checkpoint_default = defaults.get("musegran_checkpoints", "checkpoints/musegran")
    vendor_default = defaults.get("musegran_vendor", "vendor/MuseGran")
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MuseGran Model", description="MuseGran Qo or Co model with caller-provisioned converted assets.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": "Qo", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Assets Root", "kind": "path", "section": "Paths", "default": checkpoint_default, "help": "Root containing raw assets, converted/<variant>/, and components/<name>/."},
                {"key": "vendor_repo", "label": "MuseGran Source", "kind": "path", "section": "Paths", "default": vendor_default},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MuseGran Runtime", description="Native Qo/Co training and generation runtime.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=4, include_memory=False, auto_download_default=False),
        ),
        "musegran_data": policy(
            node_type="musegran_data", title="MuseGran Data", description="Audio or precomputed latent manifest route with musical control columns.",
            role="data_policy", canvas_key="musegran_data", output_key="data", output_label="music data", output_kind="data",
            summary_fields=["data_mode", "caption_column"], fields=[
                {"key": "data_mode", "label": "Representation", "kind": "select", "section": "Route", "default": "audio", "options": list(DATA_MODES)},
                *[{"key": key, "label": label, "kind": "string", "section": "Manifest", "default": default} for key, label, default in (
                    ("audio_column", "Audio Column", "audio_path"), ("caption_column", "Caption Column", "caption"),
                    ("latent_column", "Latent Column", "latent_path"), ("key_column", "Key Column", "key"),
                    ("bpm_column", "BPM Column", "bpm"), ("beat_path_column", "Beat Path Column", "beat_path"),
                    ("structure_column", "Structure Column", "structure"),
                )],
            ],
        ),
        "musegran_conditioning": policy(
            node_type="musegran_conditioning", title="MuseGran Conditioning", description="Text, tempo, meter, key, duration, and structural controls.",
            role="prompt_policy", canvas_key="musegran_conditioning", output_key="prompt", output_label="conditioning", output_kind="prompt",
            summary_fields=["prompt", "bpm", "music_key"], fields=[
                {"key": "prompt", "label": "Prompt", "kind": "multiline", "section": "Text", "default": "A polished instrumental track with a clear verse and chorus"},
                {"key": "negative_prompt", "label": "Negative Prompt", "kind": "multiline", "section": "Text", "default": ""},
                {"key": "duration_seconds", "label": "Duration (seconds)", "kind": "number", "section": "Music", "default": 10.0, "min": 0.1, "max": MAX_SECONDS},
                {"key": "bpm", "label": "BPM", "kind": "number", "section": "Music", "default": 120.0, "min": 1},
                {"key": "meter", "label": "Meter", "kind": "string", "section": "Music", "default": "4/4"},
                {"key": "music_key", "label": "Music Key", "kind": "string", "section": "Music", "default": "C major"},
                {"key": "structure_segments_json", "label": "Structure Segments (JSON)", "kind": "multiline", "section": "Structure", "default": '[{"label":"intro","start":0.0,"end":2.0},{"label":"main","start":2.0,"end":10.0}]'},
            ],
        ),
        "musegran_sampling": policy(
            node_type="musegran_sampling", title="MuseGran Sampling", description="Diffusion sampler, guidance, noise schedule, and seed.",
            role="sampler_policy", canvas_key="musegran_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["steps", "cfg_scale", "sampler_type", "seed"], fields=[
                {"key": "steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 50, "min": 1},
                {"key": "cfg_scale", "label": "CFG", "kind": "number", "section": "Sampling", "default": 4.0, "min": 0.1},
                {"key": "sampler_type", "label": "Sampler", "kind": "select", "section": "Sampling", "default": "dpmpp-3m-sde", "options": list(SAMPLERS)},
                {"key": "sigma_min", "label": "Sigma Min", "kind": "number", "section": "Noise", "default": 0.002, "min": 0.000001},
                {"key": "sigma_max", "label": "Sigma Max", "kind": "number", "section": "Noise", "default": 80.0, "min": 0.000001},
                {"key": "seed", "label": "Seed", "kind": "integer", "section": "Sampling", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MuseGran Trainer", description="Native Qo/Co adapter trainer.", backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "data", "label": "music data", "kind": "data", "required": True, "training_only": True, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "conditioning", "kind": "prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["musegran_data"], "data"), node_payload(defs["musegran_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["musegran_conditioning"], "prompt"), node_payload(defs["musegran_sampling"], "sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}, {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"}, {"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, prompt, sampler = params(optional_inputs.get("data")), params(optional_inputs.get("prompt")), params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["auto_download_checkpoints"] = False
    payload["musegran"] = {
        **{key: str(data.get(key, default)) for key, default in (
            ("data_mode", "audio"), ("audio_column", "audio_path"), ("caption_column", "caption"), ("latent_column", "latent_path"),
            ("key_column", "key"), ("bpm_column", "bpm"), ("beat_path_column", "beat_path"), ("structure_column", "structure"),
        )},
        "prompt": str(prompt.get("prompt", "A polished instrumental track with a clear verse and chorus")),
        "negative_prompt": str(prompt.get("negative_prompt", "")), "duration_seconds": float(prompt.get("duration_seconds", 10.0)),
        "bpm": float(prompt.get("bpm", 120.0)), "meter": str(prompt.get("meter", "4/4")), "music_key": str(prompt.get("music_key", "C major")),
        "structure_segments_json": str(prompt.get("structure_segments_json", "[]")), "steps": int(sampler.get("steps", 50)),
        "cfg_scale": float(sampler.get("cfg_scale", 4.0)), "sampler_type": str(sampler.get("sampler_type", "dpmpp-3m-sde")),
        "sigma_min": float(sampler.get("sigma_min", 0.002)), "sigma_max": float(sampler.get("sigma_max", 80.0)), "seed": int(sampler.get("seed", 0)),
    }
