from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.themetransformer import (
    XOR_PATTERN,
    validate_themetransformer_config as CONFIG_VALIDATOR,  # noqa: F401
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload
from arrietty.score_backends import resolve_score_source, score_field
from arrietty.score_model import Note, Score, Track, parse_score, score_is_set, serialize_score

BACKEND, GRAPH_NAME = "themetransformer", "Theme Transformer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.themetransformer", "train_themetransformer_lora"),
    "generate": ("native", "arrietty.training.themetransformer", "generate_themetransformer"),
}
MODEL_NODE_TYPE = "model_themetransformer"
RUNTIME_NODE_TYPE = "runtime_themetransformer"
TRAINER_NODE_TYPE = "trainer_themetransformer"
OUTPUT_SUFFIX = "node-themetransformer"
# The attention here is `nn.MultiheadAttention`, whose query, key and value live in one
# fused `in_proj_weight` Parameter - not three Linears - so there is no `q_proj` to
# target and naming `out_proj` alone would leave QKV frozen. PEFT 0.18 has a LoRA
# wrapper for `nn.MultiheadAttention` itself. Targeting `self_attn` adapts the fused
# projection and its nested `out_proj`; `linear1` / `linear2` are the feed-forward.
ADAPTER_TARGETS = "self_attn,multihead_attn,linear1,linear2"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column", "caption_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "themetransformer_data",
    "themetransformer_theme",
    "themetransformer_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Conditioned on a theme - a short melody the piece is meant to bring back, "
        "transformed, in some bars and not in others. No other backend here treats its "
        "input as material to restate rather than context to continue. The theme "
        "alignment is carried by a per-token running count inside each theme region, "
        "which drives both a dedicated positional encoding and a gate over three of the "
        "six decoder layers; generation masks REMI-invalid tokens before sampling. "
        "The theme label is a running count rather than a boolean mask, and the released checkpoint requires its "
        "published gate pattern. Upstream nucleus sampling retains nearly the full vocabulary at default `top_p`."
    ),
    "terms": "MIT (code, and the checkpoint committed inside the same repository)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

# The theme is a GENERATION control: during training the theme regions are annotated in
# the corpus MIDI itself, in a dedicated track. The port is declared on the trainer
# because that is the only route to the inference node, but the NODE is left out of the
# training template.
_TRAINING_PORTS = (("data", "symbolic_data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("theme", "prompt"),)

EXAMPLE_THEME_SCORE = serialize_score(Score(
    tempo=120, meter=(4, 4), key="C", bars=1, title="Original Theme Motif",
    tracks=(
        Track("MELODY", notes=tuple(
            Note(pitch, index * 240, 240, 88)
            for index, pitch in enumerate((60, 62, 64, 67, 69, 67, 64, 62))
        )),
        Track("BRIDGE", notes=(Note(48, 0, 480, 60),)),
        Track("PIANO", notes=(Note(48, 0, 960, 72), Note(55, 960, 960, 72))),
    ),
))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Theme Transformer Model",
            description=(
                "A 256-wide encoder-decoder whose decoder layers run self- and "
                "cross-attention in parallel and combine them through a gate driven by "
                f"the theme label. Three of the six layers use the exclusive gate "
                f"({''.join(str(flag) for flag in XOR_PATTERN)}), which is the released "
                "configuration and is not recorded anywhere upstream except as a "
                "positional argument. The legacy rejection_budget limits consecutive "
                "non-Bar tokens during generation."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "themetransformer-ep2311", "options": ["themetransformer-ep2311"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["themetransformer_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["themetransformer_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Theme Transformer Runtime",
            description=(
                "Epochs, batch size and device. Every sequence in the corpus is padded "
                "to the longest one in the whole corpus, as upstream does, so a single "
                "long piece makes every batch bigger."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=2, grad_accum_default=4,
                auto_download_default=True,
            ),
        ),
        "themetransformer_data": policy(
            node_type="themetransformer_data", title="Theme Transformer Corpus",
            description=(
                "Theme-annotated MIDI. Training needs POP909 structure: tracks named "
                "MELODY, BRIDGE and PIANO, plus exactly one named 'theme info track' "
                "whose notes mark where the theme recurs. Each file contributes one "
                "window per theme entry."
            ),
            role="symbolic_data_policy", canvas_key="themetransformer_data",
            output_key="symbolic_data", output_label="corpus", output_kind="symbolic_data",
            summary_fields=["midi_column", "max_length"],
            fields=[
                {"key": "midi_column", "label": "MIDI Path Column", "kind": "text",
                 "section": "Dataset", "default": "midi_path"},
                {"key": "max_length", "label": "Window Length", "kind": "integer",
                 "section": "Training", "default": 512},
            ],
        ),
        "themetransformer_theme": policy(
            node_type="themetransformer_theme", title="Theme Transformer Theme",
            description=(
                "Draw a theme or supply a MIDI file. The released reader expects three "
                "tracks named MELODY, BRIDGE, PIANO; the drawn score is checked and "
                "materialized to MIDI. Tempo 0 uses the drawn score's tempo, or looks "
                "up the filename only for upstream POP909 themes."
            ),
            role="prompt_policy", canvas_key="themetransformer_theme",
            output_key="prompt", output_label="theme", output_kind="prompt",
            summary_fields=["theme_midi", "tempo", "bars"],
            fields=[
                {"key": "theme_midi", "label": "Theme MIDI", "kind": "path",
                 "section": "Theme", "default": ""},
                {**score_field("themetransformer", section="Theme", label="Draw Theme"),
                 "default": EXAMPLE_THEME_SCORE},
                {"key": "tempo", "label": "Tempo (0 = look it up)", "kind": "integer",
                 "section": "Theme", "default": 0},
                {"key": "bars", "label": "Bars to Write", "kind": "integer",
                 "section": "Theme", "default": 32},
            ],
        ),
        "themetransformer_sampling": policy(
            node_type="themetransformer_sampling", title="Theme Transformer Sampler",
            description=(
                "Grammar-invalid tokens are masked before temperature and nucleus "
                "sampling. The budget limits consecutive non-Bar tokens; a Bar resets "
                "it and reaching the limit stops generation with an error."
            ),
            role="sampler_policy", canvas_key="themetransformer_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["temperature", "top_p", "rejection_budget"],
            fields=[
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.2},
                {"key": "top_p", "label": "Top P", "kind": "number",
                 "section": "Sampling", "default": 0.9},
                {"key": "rejection_budget", "label": "Tokens before next bar", "kind": "integer",
                 "section": "Sampling", "default": 1024,
                 "help": "Legacy rejection_budget: stop at this many consecutive non-Bar tokens; reset on Bar."},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Theme Transformer LoRA Trainer",
            description=(
                "Next-token cross-entropy over a theme-labelled window, with padding "
                "ignored. The label is a running count inside each theme region, not a "
                "flag: a boolean mask has the same shape and removes the alignment."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "corpus", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Optional, and only wired at inference - see `_INFERENCE_PORTS`.
                {"key": "prompt", "label": "theme", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("themetransformer_"))
        for key in ("themetransformer_data", "themetransformer_sampling")
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("themetransformer_"))
        for key in (
            "themetransformer_data", "themetransformer_sampling", "themetransformer_theme"
        )
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "trainer", "target_port": port}
        for source, port in _TRAINING_PORTS
    ]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": source, "source_port": port, "target": "inference", "target_port": port}
        for source, port in _INFERENCE_PORTS
    ]


def extend_compile_payload(
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    data = params(optional_inputs.get("symbolic_data"))
    theme = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["themetransformer"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "max_length": int(data.get("max_length", 512)),
        "theme_midi": resolve_score_source(
            theme, target="themetransformer", output_dir=output_dir,
            stem="themetransformer-theme", fallback=theme.get("theme_midi"),
        ),
        "tempo": (
            round(parse_score(theme["score"]).tempo)
            if score_is_set(theme.get("score")) and not int(theme.get("tempo", 0))
            else int(theme.get("tempo", 0))
        ),
        "bars": int(theme.get("bars", 32)),
        "temperature": float(sampler.get("temperature", 1.2)),
        "top_p": float(sampler.get("top_p", 0.9)),
        "rejection_budget": int(sampler.get("rejection_budget", 1024)),
    }
