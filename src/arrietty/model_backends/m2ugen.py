from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.m2ugen import VARIANTS, validate_m2ugen_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "m2ugen", "M2UGen"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.m2ugen", "train_m2ugen_lora"),
    "generate": ("native", "arrietty.training.m2ugen", "generate_m2ugen"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_m2ugen", "runtime_m2ugen", "trainer_m2ugen"
OUTPUT_SUFFIX = "node-m2ugen"
# PEFT LoRA on the seven projections upstream gives its own low-rank weights, in all 32 LLaMA layers
ADAPTER_TARGETS = "wq,wk,wv,wo,w1,w2,w3"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column", "caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "m2ugen_data", "m2ugen_instruction", "m2ugen_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Instruction to reply and music: LLaMA-2 7B (with upstream's adapters) answers an Alpaca-style instruction, and a "
        "reply that introduces music ([AUD0]..[AUD7]) is rendered by MusicGen-medium from the reply text. Text only: the "
        "release's MERT, ViT and ViViT inputs reach the LLM through attention gates that are all exactly zero, so music, "
        "image and video input are therefore unavailable. The default follows upstream's \"Generate a music of ...\" form. "
        "A reply without all eight audio tokens fails closed. Training LoRA-adapts the LLM with upstream's reply "
        "cross-entropy plus the output projector's MSE to MusicGen's caption encoding."
    ),
    "terms": (
        "Non-commercial. The checkpoint's card says MIT, but it contains LLaMA-2 7B (Llama 2 Community License and Acceptable "
        "Use Policy), MusicGen-medium and MERT-330M (both CC BY-NC 4.0). Code MIT, except upstream's LLaMA files (GPL-3 "
        "header), which are not vendored."
    ),
    "non_commercial": True,
}
# The frozen 7B always runs in bfloat16 under bf16 autocast, so a precision choice would have no effect.
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("instruction", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="M2UGen Model",
            description="M2UGen (MuMu-LLaMA): LLaMA-2 7B with upstream's adapters, an [AUD] output projector and MusicGen-medium.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["m2ugen_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="M2UGen Runtime",
            description="LoRA over the 7B LLM in bfloat16 with gradient checkpointing; MusicGen only encodes the captions once.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=2, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "m2ugen_data": policy(
            node_type="m2ugen_data", title="M2UGen Instructions",
            description="An instruction and a reply per row; a music caption makes the reply introduce music and trains the projector term.",
            role="data_policy", canvas_key="m2ugen_data", output_key="data", output_label="instructions", output_kind="data",
            summary_fields=["instruction_column", "response_column", "caption_column"],
            fields=[
                {"key": "instruction_column", "label": "Instruction Column", "kind": "string", "section": "Manifest", "default": "instruction"},
                {"key": "response_column", "label": "Reply Column", "kind": "string", "section": "Manifest", "default": "response"},
                {"key": "caption_column", "label": "Music Caption Column (optional)", "kind": "string", "section": "Manifest", "default": "music_caption"},
                {"key": "max_words", "label": "Maximum Tokens", "kind": "integer", "section": "Training", "default": 512},
            ],
        ),
        "m2ugen_instruction": policy(
            node_type="m2ugen_instruction", title="M2UGen Instruction",
            description="What to ask for - style, instruments, tempo, mood - best worded as upstream's \"Generate a music of ...\". The reply is what MusicGen renders.",
            role="prompt_policy", canvas_key="m2ugen_instruction", output_key="prompt", output_label="instruction", output_kind="prompt",
            summary_fields=["instruction"],
            fields=[
                {"key": "instruction", "label": "Instruction", "kind": "text", "section": "Instruction",
                 "default": "Generate a music of a slow, calm solo piano piece."},
                {"key": "audio_seconds", "label": "Seconds of Music", "kind": "number", "section": "Output", "default": 10.0},
            ],
        ),
        "m2ugen_sampling": policy(
            node_type="m2ugen_sampling", title="M2UGen Sampler",
            description="The demo's reply sampling (temperature 0.4, top-p 0.8, 200 tokens) and MusicGen's guidance 3.5.",
            role="sampler_policy", canvas_key="m2ugen_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["temperature", "top_p"],
            fields=[
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Reply", "default": 0.4},
                {"key": "top_p", "label": "Top-p", "kind": "number", "section": "Reply", "default": 0.8},
                {"key": "max_gen_len", "label": "Maximum Reply Tokens", "kind": "integer", "section": "Reply", "default": 200},
                {"key": "guidance_scale", "label": "MusicGen Guidance", "kind": "number", "section": "Music", "default": 3.5},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="M2UGen LoRA Trainer",
            description="Upstream's reply cross-entropy plus the projector's MSE to MusicGen's caption encoding.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "instructions", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "instruction", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["m2ugen_data"], "data"), node_payload(defs["m2ugen_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["m2ugen_instruction"], "instruction")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    instruction = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["m2ugen"] = {
        "instruction_column": str(data.get("instruction_column", "instruction") or "instruction"),
        "response_column": str(data.get("response_column", "response") or "response"),
        "caption_column": str(data.get("caption_column", "music_caption") or ""),
        "max_words": int(data.get("max_words", 512) or 512),
        "instruction": str(instruction.get("instruction", "") or "Generate a music of a slow, calm solo piano piece."),
        "audio_seconds": float(instruction.get("audio_seconds", 10.0) or 10.0),
        "temperature": float(sampler.get("temperature", 0.4)),
        "top_p": float(sampler.get("top_p", 0.8)),
        "max_gen_len": int(sampler.get("max_gen_len", 200)),
        "guidance_scale": float(sampler.get("guidance_scale", 3.5)),
    }
