from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.chatmusician import VARIANTS, validate_chatmusician_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "chatmusician", "ChatMusician"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.chatmusician", "train_chatmusician_lora"),
    "generate": ("native", "arrietty.training.chatmusician", "generate_chatmusician"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_chatmusician", "runtime_chatmusician", "trainer_chatmusician"
OUTPUT_SUFFIX = "node-chatmusician"
# Upstream's own LoRA targets (model/train/scripts/train.sh): every LLaMA projection.
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column", "caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "chatmusician_data", "chatmusician_instruction",
                   "chatmusician_sampling", "chatmusician_renderer", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "A LLaMA-2 7B that reads and writes ABC as plain text. The instruction-tuned checkpoint "
        "expects MusicPile-sft's literal 'Human: ... </s> Assistant: ' layout with the loss on "
        "the score; the base checkpoint continues plain ABC."
    ),
    "terms": "MIT weights; the code repository has no licence, so none of it is vendored.",
}
# A stock LLaMA supports gradient checkpointing; the dataset tokenises in-process.
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("instruction", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="ChatMusician Model",
            description="LLaMA-2 7B over ABC text. The variant fixes the text form: instruction pairs or plain scores.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "chatmusician", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["chatmusician_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="ChatMusician Runtime",
            description="Causal-LM LoRA over ABC text, with gradient checkpointing.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=2, batch_size_default=1, grad_accum_default=8, auto_download_default=True),
        ),
        "chatmusician_data": policy(
            node_type="chatmusician_data", title="ChatMusician Corpus",
            description="Instruction, optional input, and an ABC file per row. The base checkpoint reads only the ABC.",
            role="symbolic_data_policy", canvas_key="chatmusician_data",
            output_key="symbolic_data", output_label="corpus", output_kind="symbolic_data",
            summary_fields=["abc_column", "instruction_column"],
            fields=[
                {"key": "instruction_column", "label": "Instruction Column", "kind": "string", "section": "Manifest", "default": "instruction"},
                {"key": "input_column", "label": "Input Column", "kind": "string", "section": "Manifest", "default": "input"},
                {"key": "abc_column", "label": "ABC Path Column", "kind": "string", "section": "Manifest", "default": "abc_path"},
                {"key": "context_length", "label": "Context Length", "kind": "integer", "section": "Training", "default": 2048},
                {"key": "max_source_tokens", "label": "Maximum Instruction Tokens", "kind": "integer", "section": "Training", "default": 1536},
            ],
        ),
        "chatmusician_instruction": policy(
            node_type="chatmusician_instruction", title="ChatMusician Instruction",
            description="What to ask the instruction-tuned model for - a style, a chord progression, a form, a melody to harmonise.",
            role="prompt_policy", canvas_key="chatmusician_instruction",
            output_key="prompt", output_label="instruction", output_kind="prompt",
            summary_fields=["instruction"],
            fields=[
                {"key": "instruction", "label": "Instruction", "kind": "string", "section": "Prompt",
                 "default": "Develop a tune influenced by Bach's compositions."},
                {"key": "instruction_input", "label": "Input (chords, melody, form)", "kind": "string", "section": "Prompt", "default": ""},
            ],
        ),
        "chatmusician_sampling": policy(
            node_type="chatmusician_sampling", title="ChatMusician Sampler",
            description="Upstream's defaults: temperature 0.2, top-k 40, top-p 0.9, repetition penalty 1.1.",
            role="sampler_policy", canvas_key="chatmusician_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["max_new_tokens", "temperature"],
            fields=[
                {"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "Sampling", "default": 1536},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 0.2},
                {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 40},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.9},
                {"key": "repetition_penalty", "label": "Repetition Penalty", "kind": "number", "section": "Sampling", "default": 1.1},
            ],
        ),
        "chatmusician_renderer": policy(
            node_type="chatmusician_renderer", title="ChatMusician Score Renderer",
            description="Writes the reply, the ABC it contains, MIDI, and playback; a SoundFont is optional.",
            role="renderer_policy", canvas_key="chatmusician_renderer",
            output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[{"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""}],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="ChatMusician LoRA Trainer",
            description="Loss on the score only for the instruction-tuned checkpoint; on every token for the base.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "corpus", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "instruction", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def _nodes(defs: dict[str, dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [node_payload(defs[f"chatmusician_{key}"], key) for key in keys]


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return _nodes(defs, ("data", "sampling", "renderer"))


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return _nodes(defs, ("data", "sampling", "renderer", "instruction"))


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    prompt = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["chatmusician"] = {
        "instruction_column": str(data.get("instruction_column", "instruction")),
        "input_column": str(data.get("input_column", "input")),
        "abc_column": str(data.get("abc_column", "abc_path")),
        "context_length": int(data.get("context_length", 2048)),
        "max_source_tokens": int(data.get("max_source_tokens", 1536)),
        "instruction": str(prompt.get("instruction", "Develop a tune influenced by Bach's compositions.")),
        "instruction_input": str(prompt.get("instruction_input", "")),
        "max_new_tokens": int(sampler.get("max_new_tokens", 1536)),
        "temperature": float(sampler.get("temperature", 0.2)),
        "top_k": int(sampler.get("top_k", 40)),
        "top_p": float(sampler.get("top_p", 0.9)),
        "repetition_penalty": float(sampler.get("repetition_penalty", 1.1)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
