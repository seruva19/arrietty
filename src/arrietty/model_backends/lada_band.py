from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.lada_band import VARIANTS, validate_lada_band_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "lada_band", "LaDA-Band"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.lada_band", "train_lada_band_lora"),
    "generate": ("native", "arrietty.training.lada_band", "generate_lada_band"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_lada_band", "runtime_lada_band", "trainer_lada_band"
OUTPUT_SUFFIX = "node-lada-band"
ADAPTER_TARGETS = "q_proj,v_proj,o_proj"
LORA_OVERRIDES = {"rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
OPTIMIZER_OVERRIDES = {"learning_rate": 1e-5, "weight_decay": 0.01}
SCHEDULER_OVERRIDES = {"scheduler_type": "cosine", "warmup_steps": 20}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
READINESS = {
    "support": "implemented",
    "note": (
        "Clean-room support for the released 1B discrete masked-diffusion contract: paired 48 kHz stereo vocal and "
        "accompaniment MuCodec tokens, bidirectional dual-track Llama embeddings, and masked CE plus RTD. "
        "Training supports legacy low-VRAM LoRA and a separate MoA adapter with the published q/v/o default. "
        "Checkpoint access is gated and the full official training recipe is unpublished, so exact upstream training parity is unavailable; "
        "Raw stem preparation and WAV generation require a separately attached, pinned MuCodec companion; explicit token export needs no decoder. "
        "Codec compatibility and predictor parity remain unverified. "
        "Text and reference conditioning require precomputed CLaMP3 embeddings; raw text/reference encoding is unsupported."
    ),
    "terms": "Gated non-commercial weights; upstream first-party source has no redistribution license and is not bundled.",
    "gated": True,
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "lada_band_data", "lada_band_condition", "lada_band_sampling", TRAINER_NODE_TYPE]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="LaDA-Band 1B Model",
            description="Gated 1B bidirectional Llama masked-diffusion release with MuCodec tokens.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["lada_band_checkpoints"]},
                {"key": "codec_component_root", "label": "Managed MuCodec Component", "kind": "path", "section": "Paths", "default": ""},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="LaDA-Band Runtime",
            description="Token training with selectable legacy low-VRAM LoRA or routed MoA adapters; checkpoint access is gated.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=2, grad_accum_default=2, auto_download_default=False),
        ),
        "lada_band_data": policy(
            node_type="lada_band_data", title="LaDA-Band Stem Pairs", role="data_policy", canvas_key="lada_band_data",
            description="Two real aligned stems are encoded before predictor loading, or both token columns select explicit precomputed data. Raw paths beside tokens are provenance.",
            output_key="data", output_label="paired stems", output_kind="data", summary_fields=["vocal_tokens_column", "accompaniment_tokens_column"],
            fields=[
                {"key": "vocal_column", "label": "Source Vocal Column", "kind": "string", "section": "Provenance", "default": "vocal_path"},
                {"key": "accompaniment_column", "label": "Source Accompaniment Column", "kind": "string", "section": "Provenance", "default": "accompaniment_path"},
                {"key": "vocal_tokens_column", "label": "Vocal Tokens Column", "kind": "string", "section": "Precomputed", "default": "vocal_tokens_path"},
                {"key": "accompaniment_tokens_column", "label": "Accompaniment Tokens Column", "kind": "string", "section": "Precomputed", "default": "accompaniment_tokens_path"},
                {"key": "text_embedding_column", "label": "Text Prefix Column", "kind": "string", "section": "Precomputed", "default": "text_embedding_path"},
                {"key": "reference_embedding_column", "label": "Reference Prefix Column", "kind": "string", "section": "Precomputed", "default": "reference_embedding_path"},
                {"key": "preprocess_preset", "label": "Raw Pair Preprocessing", "kind": "select", "section": "Audio", "default": "none", "options": ["none", "s1", "s2"]},
                {"key": "preprocess_seed", "label": "Raw Pair Crop Seed", "kind": "integer", "section": "Audio", "default": 0},
                {"key": "adapter_kind", "label": "Adapter Kind", "kind": "select", "section": "Adapter", "default": "legacy_lora", "options": ["legacy_lora", "moa"]},
                {"key": "moa_rank", "label": "MoA Rank", "kind": "integer", "section": "MoA", "default": 4},
                {"key": "moa_num_experts", "label": "MoA Experts", "kind": "integer", "section": "MoA", "default": 2},
                {"key": "moa_alpha", "label": "MoA Alpha", "kind": "number", "section": "MoA", "default": 8.0},
                {"key": "moa_dropout", "label": "MoA Dropout", "kind": "number", "section": "MoA", "default": 0.05},
                {"key": "moa_router_temperature", "label": "Router Temperature", "kind": "number", "section": "MoA", "default": 1.0},
                {"key": "moa_target_modules", "label": "MoA Target Modules", "kind": "string", "section": "MoA", "default": ADAPTER_TARGETS},
                {"key": "moa_last_n_layers", "label": "Last N Layers (0 = All)", "kind": "integer", "section": "MoA", "default": 0},
                {"key": "moa_layers", "label": "Layer Allowlist", "kind": "string", "section": "MoA", "default": ""},
                {"key": "objective_preset", "label": "Objective Preset", "kind": "select", "section": "Objective", "default": "legacy", "options": ["legacy", "official"]},
                {"key": "rtd_weight", "label": "RTD Weight", "kind": "number", "section": "Objective", "default": 0.2},
                {"key": "condition_dropout", "label": "Prefix Dropout", "kind": "number", "section": "Objective", "default": 0.5},
            ],
        ),
        "lada_band_condition": policy(
            node_type="lada_band_condition", title="LaDA-Band Vocal and Prefixes", role="prompt_policy", canvas_key="lada_band_condition",
            description="Exactly one dry vocal or token input. Optional conditioning requires real precomputed CLaMP3 embeddings.",
            output_key="prompt", output_label="vocal condition", output_kind="prompt", summary_fields=["vocal_tokens_path"],
            fields=[
                {"key": "vocal_path", "label": "Dry Vocal", "kind": "path", "section": "Input", "default": ""},
                {"key": "vocal_tokens_path", "label": "MuCodec Vocal Tokens", "kind": "path", "section": "Precomputed", "default": ""},
                {"key": "text_embedding_path", "label": "CLaMP3 Text Embedding", "kind": "path", "section": "Precomputed", "default": ""},
                {"key": "reference_embedding_path", "label": "CLaMP3 Reference Embedding", "kind": "path", "section": "Precomputed", "default": ""},
                {"key": "prefix_order", "label": "Prefix Compatibility", "kind": "select", "section": "Conditioning", "default": "release", "options": ["release", "training"]},
            ],
        ),
        "lada_band_sampling": policy(
            node_type="lada_band_sampling", title="LaDA-Band Sampler", role="sampler_policy", canvas_key="lada_band_sampling",
            description="Cosine confidence remasking with the released inference defaults.",
            output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["sampling_steps", "top_k", "top_p"],
            fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 30.0},
                {"key": "output_mode", "label": "Output", "kind": "select", "section": "Audio", "default": "audio", "options": ["audio", "tokens"]},
                {"key": "decoder_seed", "label": "Codec Decoder Seed", "kind": "integer", "section": "Audio", "default": 0},
                {"key": "decoder_steps", "label": "Codec Decoder Steps", "kind": "integer", "section": "Audio", "default": 25},
                {"key": "sampling_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 60},
                {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 100},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.9},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "mask_temperature", "label": "Mask Temperature", "kind": "number", "section": "Sampling", "default": 10.5},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="LaDA-Band Adapter Trainer",
            description="Legacy LoRA or official MoA adapters with masked-token training over paired vocal/accompaniment tokens.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "paired stems", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "vocal condition", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["lada_band_data"], "data"), node_payload(defs["lada_band_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["lada_band_condition"], "condition")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"},
            {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "inference", "target_port": "data"},
            {"source": "condition", "source_port": "prompt", "target": "inference", "target_port": "prompt"},
            {"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, condition, sampler = (params(optional_inputs.get(key)) for key in ("data", "prompt", "sampler"))
    payload["lora"].update({"rank": 4, "target_modules": ADAPTER_TARGETS})
    payload["lada_band"] = {
        "codec_component_root": str(params(model_node).get("codec_component_root", "") or "") or None,
        "preprocess_preset": str(data.get("preprocess_preset", "none")),
        "preprocess_seed": int(data.get("preprocess_seed", 0)),
        "output_mode": str(sampler.get("output_mode", "audio")),
        "decoder_seed": int(sampler.get("decoder_seed", 0)),
        "decoder_steps": int(sampler.get("decoder_steps", 25)),
        "adapter_kind": str(data.get("adapter_kind", "legacy_lora")),
        "moa_rank": int(data.get("moa_rank", 4)),
        "moa_num_experts": int(data.get("moa_num_experts", 2)),
        "moa_alpha": float(data.get("moa_alpha", 8.0)),
        "moa_dropout": float(data.get("moa_dropout", 0.05)),
        "moa_router_temperature": float(data.get("moa_router_temperature", 1.0)),
        "moa_target_modules": str(data.get("moa_target_modules", ADAPTER_TARGETS)),
        "moa_last_n_layers": int(data.get("moa_last_n_layers", 0)),
        "moa_layers": [int(item.strip()) for item in str(data.get("moa_layers", "")).split(",") if item.strip()],
        "vocal_column": str(data.get("vocal_column", "vocal_path")),
        "accompaniment_column": str(data.get("accompaniment_column", "accompaniment_path")),
        "vocal_tokens_column": str(data.get("vocal_tokens_column", "vocal_tokens_path")),
        "accompaniment_tokens_column": str(data.get("accompaniment_tokens_column", "accompaniment_tokens_path")),
        "text_embedding_column": str(data.get("text_embedding_column", "text_embedding_path")),
        "reference_embedding_column": str(data.get("reference_embedding_column", "reference_embedding_path")),
        "objective_preset": str(data.get("objective_preset", "legacy")),
        "rtd_weight": float(data.get("rtd_weight", 0.2)),
        "condition_dropout": float(data.get("condition_dropout", 0.5)),
        "vocal_path": str(condition.get("vocal_path", "") or "") or None,
        "vocal_tokens_path": str(condition.get("vocal_tokens_path", "") or "") or None,
        "text_embedding_path": str(condition.get("text_embedding_path", "") or "") or None,
        "reference_embedding_path": str(condition.get("reference_embedding_path", "") or "") or None,
        "prefix_order": str(condition.get("prefix_order", "release")),
        "duration_seconds": float(sampler.get("duration_seconds", 30.0)),
        "sampling_steps": int(sampler.get("sampling_steps", 60)),
        "top_k": int(sampler.get("top_k", 100)), "top_p": float(sampler.get("top_p", 0.9)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "mask_temperature": float(sampler.get("mask_temperature", 10.5)),
    }
