from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.songcomposer import DEFAULT_QUESTION, VARIANTS, validate_songcomposer_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "songcomposer", "SongComposer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.songcomposer", "train_songcomposer_lora"),
    "generate": ("native", "arrietty.training.songcomposer", "generate_songcomposer"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_songcomposer", "runtime_songcomposer", "trainer_songcomposer"
OUTPUT_SUFFIX = "node-songcomposer"
# InternLM2's own projection names. Upstream's LoRA arguments list Llama names that match nothing here.
ADAPTER_TARGETS = "wqkv,wo,w1,w2,w3"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column", "caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "songcomposer_data", "songcomposer_question",
                   "songcomposer_sampling", "songcomposer_renderer", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Writes lyrics and melodies as text tuples on an InternLM2 7B. On current transformers its "
        "rotary buffers load uninitialised and its tokenizer will not load; both are repaired as "
        "reconstructed, and generation runs without the legacy cache."
    ),
    "terms": "Apache-2.0 code and weights.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"), ("renderer", "renderer"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("question", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="SongComposer Model",
            description="InternLM2 7B over lyric and melody tuples; the instruction-tuned or the pretrained release.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["songcomposer_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="SongComposer Runtime",
            description="Causal-LM LoRA with gradient checkpointing on a 7B model.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=2, batch_size_default=1, grad_accum_default=8, auto_download_default=True),
        ),
        "songcomposer_data": policy(
            node_type="songcomposer_data", title="SongComposer Corpus",
            description="A question and an answer per row; the answer inline or in a UTF-8 text file.",
            role="symbolic_data_policy", canvas_key="songcomposer_data",
            output_key="symbolic_data", output_label="corpus", output_kind="symbolic_data",
            summary_fields=["question_column", "answer_column"],
            fields=[
                {"key": "question_column", "label": "Question Column", "kind": "string", "section": "Manifest", "default": "question"},
                {"key": "answer_column", "label": "Answer Column (or <name>_path)", "kind": "string", "section": "Manifest", "default": "answer"},
                {"key": "max_length", "label": "Maximum Tokens", "kind": "integer", "section": "Training", "default": 2048},
            ],
        ),
        "songcomposer_question": policy(
            node_type="songcomposer_question", title="SongComposer Question",
            description="What to ask for: a song on a theme, a melody for given lyrics, lyrics for a melody.",
            role="prompt_policy", canvas_key="songcomposer_question", output_key="prompt", output_label="question", output_kind="prompt",
            summary_fields=["question"],
            fields=[{"key": "question", "label": "Question", "kind": "string", "section": "Prompt", "default": DEFAULT_QUESTION}],
        ),
        "songcomposer_sampling": policy(
            node_type="songcomposer_sampling", title="SongComposer Sampler",
            description="Upstream's defaults: temperature 1.0, top-k 50, top-p 0.8, repetition penalty 1.005.",
            role="sampler_policy", canvas_key="songcomposer_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["max_new_tokens", "temperature"],
            fields=[
                {"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "Sampling", "default": 1000},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 50},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.8},
                {"key": "repetition_penalty", "label": "Repetition Penalty", "kind": "number", "section": "Sampling", "default": 1.005},
            ],
        ),
        "songcomposer_renderer": policy(
            node_type="songcomposer_renderer", title="SongComposer Renderer",
            description="Writes the reply, the melody as MIDI with its lyrics, and playback; a SoundFont is optional.",
            role="renderer_policy", canvas_key="songcomposer_renderer", output_key="renderer", output_label="renderer", output_kind="renderer",
            summary_fields=["soundfont_path"],
            fields=[{"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""}],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="SongComposer LoRA Trainer",
            description="Loss over the whole conversation, as upstream trains.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "corpus", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "question", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def _nodes(defs: dict[str, dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [node_payload(defs[f"songcomposer_{key}"], key) for key in keys]


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return _nodes(defs, ("data", "sampling", "renderer"))


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return _nodes(defs, ("data", "sampling", "renderer", "question"))


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    question = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    renderer = params(optional_inputs.get("renderer"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["songcomposer"] = {
        "question_column": str(data.get("question_column", "question")),
        "answer_column": str(data.get("answer_column", "answer")),
        "max_length": int(data.get("max_length", 2048)),
        "question": str(question.get("question", DEFAULT_QUESTION)),
        "max_new_tokens": int(sampler.get("max_new_tokens", 1000)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "top_k": int(sampler.get("top_k", 50)),
        "top_p": float(sampler.get("top_p", 0.8)),
        "repetition_penalty": float(sampler.get("repetition_penalty", 1.005)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
