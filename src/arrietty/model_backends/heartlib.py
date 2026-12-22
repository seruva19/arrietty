from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import heartlib_sampling_fields, heartlib_tags_fields, runtime_profile_fields
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "heartlib"
GRAPH_NAME = "HeartMuLa"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.heartlib", "train_heartlib_lora"), "generate": ("native", "arrietty.training.heartlib", "generate_heartlib")}
MODEL_NODE_TYPE = "model_heartlib"
TRAINER_NODE_TYPE = "trainer_heartlib"
RUNTIME_NODE_TYPE = "runtime_heartlib"
OUTPUT_SUFFIX = "node-heartmula-3b"
CLIP_WINDOW_OVERRIDES = {"max_duration": 180}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 20}
LOG_OVERRIDES = {"scalar_every": 2, "log_heavy_every": 10}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "heartlib_tags",
    "heartlib_token_source",
    "heartlib_sampling",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="HeartMuLa Model",
            description="HeartMuLa / heartlib checkpoints and vendor workspace.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "heartmula_3b",
                    "options": ["heartmula_3b", "heartmula_rl_3b"],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["heartlib_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["heartlib_vendor"],
                },
                {
                    "key": "bridge_path",
                    "label": "Bridge Encoder",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["heartlib_bridge"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="HeartMuLa Runtime Profile",
            description="Execution policy for HeartMuLa generation and adapter training.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4),
        ),
        "heartlib_tags": policy_node_spec(
            node_type="heartlib_tags",
            title="HeartMuLa Tags",
            description="Tags and lyrics column mapping for HeartMuLa prompt construction.",
            backend=BACKEND,
            role="tags_policy",
            canvas_key="heartlib_tags",
            output_key="tags",
            output_label="tags",
            output_kind="tags",
            summary_fields=["tags_column", "lyrics_column", "version"],
            fields=heartlib_tags_fields(),
        ),
        "heartlib_sampling": policy_node_spec(
            node_type="heartlib_sampling",
            title="HeartMuLa Sampling",
            description="Sampling controls for HeartMuLa generation and evaluation renders.",
            backend=BACKEND,
            role="sampler_policy",
            canvas_key="heartlib_sampling",
            output_key="sampler",
            output_label="sampler",
            output_kind="sampler",
            summary_fields=["max_audio_length_ms", "temperature", "topk"],
            fields=heartlib_sampling_fields(),
        ),
        "heartlib_token_source": policy_node_spec(
            node_type="heartlib_token_source",
            title="HeartMuLa Token Source",
            description="Exact precomputed targets, the pinned official HeartCodec encoder, or the experimental bridge.",
            backend=BACKEND,
            role="token_source_policy",
            canvas_key="heartlib_token_source",
            output_key="token_source",
            output_label="token source",
            output_kind="token_source_policy",
            summary_fields=["token_source", "token_column", "scheduled_sampling_max_probability"],
            fields=[
                {"key": "token_source", "label": "Target Source", "kind": "select", "section": "Tokens", "default": "official_encoder", "options": ["official_encoder", "exact", "bridge_experimental"]},
                {"key": "token_column", "label": "Token Column", "kind": "string", "section": "Tokens", "default": "heartcodec_tokens"},
                {"key": "token_provenance", "label": "Tokenizer Provenance", "kind": "string", "section": "Tokens", "default": "HeartCodec-oss-encoder@92ca812778d7c4278f768de3ce06b7d62aa129dd"},
                {"key": "scheduled_sampling_max_probability", "label": "Scheduled Sampling Max", "kind": "number", "section": "Training", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
                {"key": "scheduled_sampling_start_epoch", "label": "Scheduled Sampling Start", "kind": "number", "section": "Training", "default": 1, "min": 1, "step": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="HeartMuLa Trainer",
            description="Arrietty-owned HeartMuLa backend sink for prompt and tag controlled generation workflows.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "tags", "label": "tags", "kind": "tags", "required": False, "allowed_source_roles": ["tags_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "token_source", "label": "token source", "kind": "token_source_policy", "required": False, "allowed_source_roles": ["token_source_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["heartlib_tags"], "tags"),
        node_payload(definitions["heartlib_token_source"], "token-source"),
        node_payload(definitions["heartlib_sampling"], "sampler"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "tags", "source_port": "tags", "target": "trainer", "target_port": "tags"},
        {"source": "token-source", "source_port": "token_source", "target": "trainer", "target_port": "token_source"},
        {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
    ]


def _param(optional_inputs: dict[str, dict[str, Any] | None], key: str, *ports: str, default: Any) -> Any:
    for port in ports:
        node = optional_inputs.get(port)
        params = _params(node)
        if key in params:
            return params[key]
    return default


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    trainer = payload.setdefault("trainer", {})
    trainer["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    bridge_path = _params(model_node).get("bridge_path")
    token_source = str(_param(optional_inputs, "token_source", "token_source", default="official_encoder") or "official_encoder")
    if token_source not in {"official_encoder", "exact", "bridge_experimental"}:
        raise ValueError(f"Unsupported HeartMuLa token_source: {token_source}")
    payload["heartlib"] = {
        **({"bridge_path": str(bridge_path)} if bridge_path else {}),
        "tags_column": str(_param(optional_inputs, "tags_column", "tags", default="tags") or "tags"),
        "lyrics_column": str(_param(optional_inputs, "lyrics_column", "tags", default="lyrics") or "lyrics"),
        "version": str(_param(optional_inputs, "version", "tags", default="3B") or "3B"),
        "max_audio_length_ms": int(_param(optional_inputs, "max_audio_length_ms", "sampler", default=120000)),
        "temperature": float(_param(optional_inputs, "temperature", "sampler", default=1.0)),
        "topk": int(_param(optional_inputs, "topk", "sampler", default=50)),
        "cfg_scale": float(_param(optional_inputs, "cfg_scale", "sampler", default=1.5)),
        "sample_dir": str(output_dir / "samples"),
        "token_source": token_source,
        "token_column": str(_param(optional_inputs, "token_column", "token_source", default="heartcodec_tokens")),
        "token_provenance": str(_param(optional_inputs, "token_provenance", "token_source", default="HeartCodec-oss-encoder@92ca812778d7c4278f768de3ce06b7d62aa129dd")),
        "scheduled_sampling_max_probability": float(_param(optional_inputs, "scheduled_sampling_max_probability", "token_source", default=0.0)),
        "scheduled_sampling_start_epoch": int(_param(optional_inputs, "scheduled_sampling_start_epoch", "token_source", default=1)),
    }
