from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.llambada import CLAP_SOURCES, STAGES, VARIANTS, validate_llambada_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "llambada", "Llambada"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.llambada", "train_llambada_lora"),
    "generate": ("native", "arrietty.training.llambada", "generate_llambada"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_llambada", "runtime_llambada", "trainer_llambada"
OUTPUT_SUFFIX = "node-llambada"
# audiolm-pytorch attention: a query projection, a joint key/value projection, and an output
# projection that is the first element of a Sequential.
ADAPTER_TARGETS = "to_q,to_kv,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "llambada_data", "llambada_prompt", "llambada_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Writes an accompaniment for a vocal track from a text prompt: MERT semantic tokens, "
        "then EnCodec tokens, one LoRA per stage. The weights saw clipped MERT input and a "
        "50 Hz semantic rate implied by its 320-sample hop rather than the stale rate in the shipped config."
    ),
    "terms": "Apache-2.0 code and weights; MERT-v0 is CC-BY-NC-4.0, so every run is non-commercial.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Llambada Model",
            description="Semantic (768/16/16) and coarse (1024/6/8) stages over MERT-v0, EnCodec 24 kHz and CLAP.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["llambada_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["llambada_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Llambada Runtime",
            description="Tokenizers run once per clip; each step trains only the chosen stage.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "llambada_data": policy(
            node_type="llambada_data", title="Llambada Pairs",
            description="A vocal and its accompaniment per row, plus a caption when CLAP reads text.",
            role="data_policy", canvas_key="llambada_data", output_key="data", output_label="pairs", output_kind="data",
            summary_fields=["stage", "clap_source"],
            fields=[
                {"key": "vocal_column", "label": "Vocal Column", "kind": "string", "section": "Manifest", "default": "vocal_path"},
                {"key": "accompaniment_column", "label": "Accompaniment Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
                {"key": "stage", "label": "Stage to Adapt", "kind": "select", "section": "Training", "default": "semantic", "options": list(STAGES)},
                {"key": "clap_source", "label": "CLAP Reads", "kind": "select", "section": "Training", "default": "text", "options": list(CLAP_SOURCES)},
                {"key": "window_seconds", "label": "Window (s)", "kind": "number", "section": "Training", "default": 10.0},
            ],
        ),
        "llambada_prompt": policy(
            node_type="llambada_prompt", title="Llambada Vocal and Prompt",
            description="The vocal to accompany and what the accompaniment should sound like.",
            role="prompt_policy", canvas_key="llambada_prompt", output_key="prompt", output_label="prompt", output_kind="prompt",
            summary_fields=["vocal_path", "caption"],
            fields=[
                {"key": "vocal_path", "label": "Vocal Track", "kind": "path", "section": "Prompt", "default": ""},
                {"key": "caption", "label": "Caption", "kind": "string", "section": "Prompt", "default": "This song is playing with drum and guitar"},
                {"key": "seconds", "label": "Seconds", "kind": "number", "section": "Prompt", "default": 10.0, "help": "1 to 10 seconds. A Prompt Suite duration_seconds overrides this per case."},
                {"key": "mix_vocal", "label": "Also Write a Mix", "kind": "boolean", "section": "Prompt", "default": True},
            ],
        ),
        "llambada_sampling": policy(
            node_type="llambada_sampling", title="Llambada Sampler",
            description="Per stage: the fraction of logits discarded (top-k), then Gumbel sampling at the temperature.",
            role="sampler_policy", canvas_key="llambada_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["semantic_temperature", "coarse_temperature"],
            fields=[
                {"key": "semantic_temperature", "label": "Semantic Temperature", "kind": "number", "section": "Sampling", "default": 0.95},
                {"key": "semantic_filter_thres", "label": "Semantic Discard Fraction", "kind": "number", "section": "Sampling", "default": 0.9},
                {"key": "coarse_temperature", "label": "Coarse Temperature", "kind": "number", "section": "Sampling", "default": 0.95},
                {"key": "coarse_filter_thres", "label": "Coarse Discard Fraction", "kind": "number", "section": "Sampling", "default": 0.9},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Llambada LoRA Trainer",
            description="Cross-entropy on the accompaniment tokens of one stage.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "pairs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def _nodes(defs: dict[str, dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [node_payload(defs[f"llambada_{key}"], key) for key in keys]


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return _nodes(defs, ("data", "sampling"))


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return _nodes(defs, ("data", "sampling", "prompt"))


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
    payload["llambada"] = {
        "vocal_column": str(data.get("vocal_column", "vocal_path")),
        "accompaniment_column": str(data.get("accompaniment_column", "audio_path")),
        "caption_column": str(data.get("caption_column", "caption")),
        "stage": str(data.get("stage", "semantic")),
        "clap_source": str(data.get("clap_source", "text")),
        "window_seconds": float(data.get("window_seconds", 10.0)),
        "vocal_path": str(prompt.get("vocal_path", "")),
        "caption": str(prompt.get("caption", "This song is playing with drum and guitar")),
        "seconds": float(prompt.get("seconds", 10.0)),
        "mix_vocal": bool(prompt.get("mix_vocal", True)),
        "semantic_temperature": float(sampler.get("semantic_temperature", 0.95)),
        "semantic_filter_thres": float(sampler.get("semantic_filter_thres", 0.9)),
        "coarse_temperature": float(sampler.get("coarse_temperature", 0.95)),
        "coarse_filter_thres": float(sampler.get("coarse_filter_thres", 0.9)),
    }
