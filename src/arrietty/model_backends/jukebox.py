from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.jukebox import JUKEBOX_VARIANTS, validate_jukebox_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND, GRAPH_NAME = "jukebox", "OpenAI Jukebox 1B Lyrics"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.jukebox", "train_jukebox_lora"),
    "generate": ("native", "arrietty.training.jukebox", "generate_jukebox"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_jukebox", "runtime_jukebox", "trainer_jukebox"
OUTPUT_SUFFIX = "node-jukebox"
ADAPTER_TARGETS = "attn.c_attn.w,attn.c_proj.w,mlp.c_fc.w,mlp.c_proj.w"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "jukebox_cached_codes", "jukebox_preview", TRAINER_NODE_TYPE]
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False, "unsupported": {"precision"}}
READINESS = {
    "support": "implemented",
    "note": (
        "The released `1b_lyrics` level-2 prior uses exact cached VQ codes and rank-8 Conv1D.w parametrizations "
        "at layers 0, 4, ..., 68. Generation is limited to a direct coarse 44.1 kHz VQ preview; the two "
        "5B hierarchical upsamplers are not provisioned."
    ),
    "terms": (
        "OpenAI Noncommercial Use License covers source, weights, and generated content; attribution is requested."
    ),
    "non_commercial": True,
}
_PORTS = (("data", "data"), ("preview", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kwargs: policy_node_spec(backend=BACKEND, **kwargs)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="Jukebox 1B Lyrics Model",
            description="Pinned OpenAI 1b_lyrics top prior plus the released three-level VQ-VAE.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Checkpoint",
                    "kind": "select",
                    "section": "Model",
                    "default": JUKEBOX_VARIANTS[0],
                    "options": list(JUKEBOX_VARIANTS),
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["jukebox_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Pinned Source",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["jukebox_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="Jukebox Runtime",
            description="FP32 top-prior LoRA over precomputed exact level-2 codes.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8,
                batch_size_default=1,
                grad_accum_default=8,
                auto_download_default=False,
            ),
        ),
        "jukebox_cached_codes": policy(
            node_type="jukebox_cached_codes",
            title="Jukebox Cached Codes",
            description="Manifest column containing exact released-VQ-VAE level-2 code caches.",
            role="data_policy",
            canvas_key="jukebox_cached_codes",
            output_key="data",
            output_label="level-2 codes",
            output_kind="data",
            summary_fields=["cache_column"],
            fields=[
                {
                    "key": "cache_column",
                    "label": "Cache Column",
                    "kind": "string",
                    "section": "Manifest",
                    "default": "jukebox_cache",
                }
            ],
        ),
        "jukebox_preview": policy(
            node_type="jukebox_preview",
            title="Jukebox Preview",
            description=(
                "Direct level-2 VQ preview. Hierarchical generation needs both 5B upsamplers and is unsupported."
            ),
            role="sampler_policy",
            canvas_key="jukebox_preview",
            output_key="sampler",
            output_label="coarse preview",
            output_kind="sampler",
            summary_fields=["generation_mode", "preview_seconds", "temperature"],
            fields=[
                {
                    "key": "generation_mode",
                    "label": "Mode",
                    "kind": "select",
                    "section": "Generation",
                    "default": "coarse_preview",
                    "options": ["coarse_preview"],
                },
                {
                    "key": "preview_seconds",
                    "label": "Seconds",
                    "kind": "number",
                    "section": "Generation",
                    "default": 24.0,
                },
                {
                    "key": "temperature",
                    "label": "Temperature",
                    "kind": "number",
                    "section": "Sampling",
                    "default": 0.98,
                },
                {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 0},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="Jukebox Top-Prior LoRA Trainer",
            description="Rank-8 Conv1D.w adapters at every fourth layer of the released 72-layer prior.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {
                    "key": "data",
                    "label": "level-2 codes",
                    "kind": "data",
                    "required": True,
                    "allowed_source_roles": ["data_policy"],
                    "allowed_source_backends": [BACKEND],
                },
                {
                    "key": "sampler",
                    "label": "coarse preview",
                    "kind": "sampler",
                    "required": False,
                    "allowed_source_roles": ["sampler_policy"],
                    "allowed_source_backends": [BACKEND],
                },
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["jukebox_cached_codes"], "data"),
        node_payload(definitions["jukebox_preview"], "preview"),
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(definitions, root)


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "trainer", "target_port": port} for source, port in _PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "inference", "target_port": port}
        for source, port in _PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    del output_dir
    data, preview = params(optional_inputs.get("data")), params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"].update(LORA_OVERRIDES)
    payload["jukebox"] = {
        "cache_column": str(data.get("cache_column", "jukebox_cache")),
        "generation_mode": str(preview.get("generation_mode", "coarse_preview")),
        "preview_seconds": float(preview.get("preview_seconds", 24.0)),
        "temperature": float(preview.get("temperature", 0.98)),
        "top_k": int(preview.get("top_k", 0)),
        "top_p": float(preview.get("top_p", 0.0)),
    }
