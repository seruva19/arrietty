from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "midi_llm", "MIDI-LLM"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.midi_llm", "train_midi_llm_lora"),
    "generate": ("native", "arrietty.training.midi_llm", "generate_midi_llm"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_midi_llm", "runtime_midi_llm", "trainer_midi_llm"
OUTPUT_SUFFIX = "node-midi-llm"
# Stock Llama projections: the checkpoint is a plain LlamaForCausalLM with a
# widened embedding table, so PEFT needs no custom module discovery.
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES, SAMPLE_OVERRIDES = {"save_every": 1}, {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "midi_llm_data",
    "midi_llm_sampling",
    "midi_llm_renderer",
    TRAINER_NODE_TYPE,
]


from arrietty.configs.midi_llm import validate_midi_llm_config as CONFIG_VALIDATOR  # noqa: F401

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": "Supports LoRA training on caption/MIDI pairs and text-prompted MIDI generation with built-in playback.",
    "terms": "Llama 3.2 Community License for both the adapted code and the released weights; the Anticipation tokenizer is Apache-2.0.",
    "non_commercial": False,
}
# A stock Llama decoder supports gradient checkpointing; workers are left off
# because the dataset tokenises in-process.
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="MIDI-LLM Model",
            description="Llama 3.2 1B with a MIDI-extended vocabulary for text-to-MIDI generation.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "midi-llm-1b", "options": ["midi-llm-1b"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["midi_llm_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="MIDI-LLM Runtime",
            description="Causal LM LoRA runtime over caption tokens and MIDI event tokens.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=8, auto_download_default=True
            ),
        ),
        "midi_llm_data": policy(
            node_type="midi_llm_data",
            title="MIDI-LLM Dataset",
            description="Maps the caption and MIDI columns, and sets the training context window.",
            role="symbolic_data_policy",
            canvas_key="midi_llm_data",
            output_key="symbolic_data",
            output_label="symbolic data",
            output_kind="symbolic_data",
            summary_fields=["caption_column", "midi_path_column", "context_length"],
            fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest",
                 "default": "caption"},
                {"key": "midi_path_column", "label": "MIDI Path Column", "kind": "string", "section": "Manifest",
                 "default": "midi_path"},
                {"key": "context_length", "label": "Context Length", "kind": "integer", "section": "Training",
                 "default": 2048},
                {"key": "loss_on_text", "label": "Train On Caption Tokens", "kind": "boolean", "section": "Training",
                 "default": False},
            ],
        ),
        "midi_llm_sampling": policy(
            node_type="midi_llm_sampling",
            title="MIDI-LLM Sampler",
            description="Generation length, nucleus sampling, and the simultaneous-note guard.",
            role="sampler_policy",
            canvas_key="midi_llm_sampling",
            output_key="sampler",
            output_label="sampler",
            output_kind="sampler",
            summary_fields=["max_new_tokens", "top_p", "temperature"],
            fields=[
                {"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "Sampling",
                 "default": 2046},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.98},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling",
                 "default": 1.0},
                {"key": "max_notes_per_time", "label": "Maximum Notes Per Onset", "kind": "integer",
                 "section": "Sampling", "default": 64},
            ],
        ),
        "midi_llm_renderer": policy(
            node_type="midi_llm_renderer",
            title="MIDI-LLM Renderer",
            description="Writes the MIDI file and renders playback; a SoundFont is optional.",
            role="renderer_policy",
            canvas_key="midi_llm_renderer",
            output_key="renderer",
            output_label="renderer",
            output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path",
                 "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="MIDI-LLM LoRA Trainer",
            description="Adapts text-to-MIDI generation on paired captions and MIDI files.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "symbolic data", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("midi_llm_"))
        for key in ("midi_llm_data", "midi_llm_sampling", "midi_llm_renderer")
    ]


_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "trainer", "target_port": port}
        for source, port in _PORTS
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root)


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
    data = params(optional_inputs.get("symbolic_data"))
    sampler = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["midi_llm"] = {
        "caption_column": str(data.get("caption_column", "caption")),
        "midi_path_column": str(data.get("midi_path_column", "midi_path")),
        "context_length": int(data.get("context_length", 2048)),
        "loss_on_text": bool(data.get("loss_on_text", False)),
        "max_new_tokens": int(sampler.get("max_new_tokens", 2046)),
        "top_p": float(sampler.get("top_p", 0.98)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "max_notes_per_time": int(sampler.get("max_notes_per_time", 64)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
