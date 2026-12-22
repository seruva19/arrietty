from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.lumina_t2music import (
    ADAPTER_TARGETS,
    DATA_MODES,
    MAX_SECONDS,
    VARIANTS,
    validate_lumina_t2music_config as CONFIG_VALIDATOR,  # noqa: F401 - discovered by graph compiler
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND, GRAPH_NAME = "lumina_t2music", "Lumina-T2Music"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.lumina_t2music", "train_lumina_t2music"),
    "generate": ("native", "arrietty.training.lumina_t2music", "generate_lumina_t2music"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = (
    "model_lumina_t2music", "runtime_lumina_t2music", "trainer_lumina_t2music",
)
OUTPUT_SUFFIX = "node-lumina-t2music"
CLIP_WINDOW_OVERRIDES = {"max_duration": MAX_SECONDS}
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": ",".join(ADAPTER_TARGETS)}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "lumina_t2music_data", "lumina_t2music_prompt",
    "lumina_t2music_sampling", TRAINER_NODE_TYPE,
]
READINESS = {
    "support": "implemented",
    "note": "Pinned 16 kHz FlagDiTv2 assets support LoRA training, adapter save/reload, and audio generation. The data contract is Arrietty-defined.",
    "terms": "Source MIT; published model Apache-2.0; component terms require review.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"num_workers": False}
OPTIMIZATION_CAPABILITIES = {
    "phase_cpu_offload_modes": ("train", "generate"),
}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    checkpoint_default = defaults.get("lumina_t2music_checkpoints", "checkpoints/lumina-t2music")
    vendor_default = defaults.get("lumina_t2music_vendor", "vendor/LuminaT2X")
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Lumina-T2Music Model",
            description="Pinned FlagDiTv2, Make-An-Audio-2 VAE, BigVGAN and FLAN-T5-large assets; 16 kHz output.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Pinned Assets Root", "kind": "path", "section": "Paths", "default": checkpoint_default},
                {"key": "vendor_repo", "label": "Pinned Lumina Source", "kind": "path", "section": "Paths", "default": vendor_default},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Lumina-T2Music Runtime",
            description="Native 16 kHz CFM LoRA runtime with optional CPU phase offload and training block swapping.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=4, include_memory=False),
        ),
        "lumina_t2music_data": policy(
            node_type="lumina_t2music_data", title="Lumina-T2Music Data",
            description="Arrietty manifest contract: decode 16 kHz audio, or load precomputed mel/20-channel latent tensors.",
            role="data_policy", canvas_key="lumina_t2music_data", output_key="data", output_label="music data", output_kind="data",
            summary_fields=["data_mode", "caption_column"], fields=[
                {"key": "data_mode", "label": "Representation", "kind": "select", "section": "Route", "default": "audio", "options": list(DATA_MODES)},
                {"key": "audio_column", "label": "16 kHz Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
                {"key": "mel_column", "label": "Precomputed Mel Column", "kind": "string", "section": "Manifest", "default": "mel_path"},
                {"key": "latent_column", "label": "Precomputed Latent Column", "kind": "string", "section": "Manifest", "default": "latent_path"},
            ],
        ),
        "lumina_t2music_prompt": policy(
            node_type="lumina_t2music_prompt", title="Lumina-T2Music Prompt",
            description="Positive and negative text conditioning.", role="prompt_policy", canvas_key="lumina_t2music_prompt",
            output_key="prompt", output_label="prompt", output_kind="prompt", summary_fields=["prompt", "duration_seconds"], fields=[
                {"key": "prompt", "label": "Prompt", "kind": "multiline", "section": "Prompt", "default": "A warm cinematic orchestral theme with strings and piano"},
                {"key": "negative_prompt", "label": "Negative Prompt", "kind": "multiline", "section": "Prompt", "default": ""},
                {"key": "duration_seconds", "label": "Duration (seconds)", "kind": "number", "section": "Prompt", "default": 10.0, "min": 0.1, "max": MAX_SECONDS},
            ],
        ),
        "lumina_t2music_sampling": policy(
            node_type="lumina_t2music_sampling", title="Lumina-T2Music Sampler",
            description="Euler conditional-flow-matching sampler.", role="sampler_policy", canvas_key="lumina_t2music_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["num_inference_steps", "cfg_scale", "seed"], fields=[
                {"key": "num_inference_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 32, "min": 1},
                {"key": "cfg_scale", "label": "CFG", "kind": "number", "section": "Guidance", "default": 4.0, "min": 0.1},
                {"key": "solver", "label": "Solver", "kind": "select", "section": "Sampling", "default": "euler", "options": ["euler"]},
                {"key": "seed", "label": "Seed", "kind": "integer", "section": "Sampling", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Lumina-T2Music LoRA Trainer",
            description="LoRA on FlagDiTv2 attention projections with native CFM loss.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "data", "label": "music data", "kind": "data", "required": True, "training_only": True, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["lumina_t2music_data"], "data"), node_payload(defs["lumina_t2music_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["lumina_t2music_sampling"], "sampling"), node_payload(defs["lumina_t2music_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}, {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "inference", "target_port": port} for source, port in (("sampling", "sampler"), ("prompt", "prompt"))]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, prompt, sampler = params(optional_inputs.get("data")), params(optional_inputs.get("prompt")), params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ",".join(ADAPTER_TARGETS)
    payload["lumina_t2music"] = {
        "data_mode": str(data.get("data_mode", "audio")),
        "audio_column": str(data.get("audio_column", "audio_path")),
        "caption_column": str(data.get("caption_column", "caption")),
        "mel_column": str(data.get("mel_column", "mel_path")),
        "latent_column": str(data.get("latent_column", "latent_path")),
        "prompt": str(prompt.get("prompt", "A warm cinematic orchestral theme with strings and piano")),
        "negative_prompt": str(prompt.get("negative_prompt", "")),
        "duration_seconds": min(MAX_SECONDS, float(prompt.get("duration_seconds", 10.0))),
        "num_inference_steps": int(sampler.get("num_inference_steps", 32)),
        "cfg_scale": float(sampler.get("cfg_scale", 4.0)),
        "solver": str(sampler.get("solver", "euler")),
        "seed": int(sampler.get("seed", 0)),
    }
