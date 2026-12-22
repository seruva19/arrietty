from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.musemorphose import validate_musemorphose_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "musemorphose", "MuseMorphose"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.musemorphose", "train_musemorphose_lora"),
    "generate": ("native", "arrietty.training.musemorphose", "generate_musemorphose"),
}
MODEL_NODE_TYPE = "model_musemorphose"
RUNTIME_NODE_TYPE = "runtime_musemorphose"
TRAINER_NODE_TYPE = "trainer_musemorphose"
OUTPUT_SUFFIX = "node-musemorphose"

# The decoder is built from `nn.TransformerEncoderLayer`, whose
# attention is `nn.MultiheadAttention` with a FUSED `in_proj_weight`: q/k/v are one
# Parameter, not three Linear modules, so PEFT cannot reach them. What it can reach is
# attention-out and the feed-forward pair - 150 tensors, 1.23M parameters, 1.55% of the
# model. Adding q_proj/k_proj/v_proj here would match nothing and train nothing.
ADAPTER_TARGETS = "out_proj,linear1,linear2"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "musemorphose_data",
    "musemorphose_attributes",
    "musemorphose_objective",
    "musemorphose_renderer",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Attribute-controlled style transfer over REMI scores. LoRA targets `out_proj`, `linear1`, and `linear2`; "
        "attention q/k/v are fused into `in_proj_weight` and cannot be targeted separately."
    ),
    "terms": "MIT code; CC-BY-4.0 weights (Zenodo record 5119525).",
}
RUNTIME_FLAGS = {"num_workers": False}

_PORTS = (
    ("data", "symbolic_data"),
    ("attributes", "conditioning"),
    ("objective", "objective"),
    ("renderer", "renderer"),
)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="MuseMorphose Model",
            description="Transformer VAE that rewrites an existing piece under per-bar attribute control.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "musemorphose-base", "options": ["musemorphose-base"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["musemorphose_checkpoints"]},
                {"key": "vendor_repo", "label": "MuseMorphose Source", "kind": "path", "section": "Paths",
                 "default": defaults["MuseMorphose_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="MuseMorphose Runtime",
            description="Bar-segmented VAE runtime over REMI event streams.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=4, grad_accum_default=1, auto_download_default=True
            ),
        ),
        "musemorphose_data": policy(
            node_type="musemorphose_data",
            title="MuseMorphose REMI Dataset",
            description="Maps the REMI pickle column, the vocabulary, and the bar/sequence window.",
            role="symbolic_data_policy",
            canvas_key="musemorphose_data",
            output_key="symbolic_data",
            output_label="symbolic data",
            output_kind="symbolic_data",
            summary_fields=["remi_column", "max_bars"],
            fields=[
                {"key": "remi_column", "label": "REMI Path Column", "kind": "string", "section": "Manifest",
                 "default": "remi_path",
                 "help": "Each row points at a pickle holding (bar_positions, events)."},
                {"key": "vocab_path", "label": "REMI Vocabulary", "kind": "path", "section": "Manifest",
                 "default": "",
                 "help": "Defaults to pickles/remi_vocab.pkl inside the configured source checkout."},
                {"key": "max_bars", "label": "Bars Per Sample", "kind": "integer", "section": "Windowing",
                 "default": 16},
                {"key": "enc_seqlen", "label": "Encoder Length Per Bar", "kind": "integer",
                 "section": "Windowing", "default": 128},
                {"key": "dec_seqlen", "label": "Decoder Length", "kind": "integer", "section": "Windowing",
                 "default": 1280},
            ],
        ),
        "musemorphose_attributes": policy(
            node_type="musemorphose_attributes",
            title="MuseMorphose Attribute Control",
            description="The style knob: per-bar rhythmic intensity and polyphony, both 0-7.",
            role="conditioning_policy",
            canvas_key="musemorphose_attributes",
            output_key="conditioning",
            output_label="conditioning",
            output_kind="conditioning",
            summary_fields=["rhythm_class", "polyphony_class"],
            fields=[
                {"key": "rhythm_class", "label": "Rhythmic Intensity (-1 keeps source)", "kind": "integer",
                 "section": "Attributes", "default": -1,
                 "help": "Bar-level class 0-7 from onset density. -1 derives the value from the piece."},
                {"key": "polyphony_class", "label": "Polyphony (-1 keeps source)", "kind": "integer",
                 "section": "Attributes", "default": -1,
                 "help": "Bar-level class 0-7 from simultaneous-note count. -1 reuses the source value."},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling",
                 "default": 1.2},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.9},
            ],
        ),
        "musemorphose_objective": policy(
            node_type="musemorphose_objective",
            title="MuseMorphose VAE Objective",
            description="KL annealing and free bits. Without them the latent collapses while the loss still falls.",
            role="objective_policy",
            canvas_key="musemorphose_objective",
            output_key="objective",
            output_label="objective",
            output_kind="objective",
            summary_fields=["kl_max_beta", "free_bit_lambda"],
            fields=[
                {"key": "kl_max_beta", "label": "Maximum KL Beta", "kind": "number", "section": "Objective",
                 "default": 0.01},
                {"key": "kl_cycle_steps", "label": "KL Cycle Steps", "kind": "integer", "section": "Objective",
                 "default": 8000},
                {"key": "no_kl_steps", "label": "Steps Before KL", "kind": "integer", "section": "Objective",
                 "default": 2000},
                {"key": "free_bit_lambda", "label": "Free Bits", "kind": "number", "section": "Objective",
                 "default": 0.25},
                {"key": "constant_kl", "label": "Constant Beta (skip annealing)", "kind": "boolean",
                 "section": "Objective", "default": False},
            ],
        ),
        "musemorphose_renderer": policy(
            node_type="musemorphose_renderer",
            title="MuseMorphose Score Renderer",
            description="Writes the rewritten REMI as MIDI and renders playback; a SoundFont is optional.",
            role="renderer_policy",
            canvas_key="musemorphose_renderer",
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
            title="MuseMorphose LoRA Trainer",
            description="Adapts the VAE on REMI scores; attributes are derived from each bar.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "symbolic_data", "label": "symbolic data", "kind": "symbolic_data", "required": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False,
                 "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "objective", "label": "objective", "kind": "objective", "required": False,
                 "allowed_source_roles": ["objective_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "renderer", "label": "renderer", "kind": "renderer", "required": False,
                 "allowed_source_roles": ["renderer_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[f"musemorphose_{key}"], key)
        for key in ("data", "attributes", "objective", "renderer")
    ]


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
    attributes = params(optional_inputs.get("conditioning"))
    objective = params(optional_inputs.get("objective"))
    renderer = params(optional_inputs.get("renderer"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["musemorphose"] = {
        "remi_column": str(data.get("remi_column", "remi_path")),
        "vocab_path": str(data.get("vocab_path", "")),
        "max_bars": int(data.get("max_bars", 16)),
        "enc_seqlen": int(data.get("enc_seqlen", 128)),
        "dec_seqlen": int(data.get("dec_seqlen", 1280)),
        "rhythm_class": int(attributes.get("rhythm_class", -1)),
        "polyphony_class": int(attributes.get("polyphony_class", -1)),
        "temperature": float(attributes.get("temperature", 1.2)),
        "top_p": float(attributes.get("top_p", 0.9)),
        "kl_max_beta": float(objective.get("kl_max_beta", 0.01)),
        "kl_cycle_steps": int(objective.get("kl_cycle_steps", 8000)),
        "no_kl_steps": int(objective.get("no_kl_steps", 2000)),
        "free_bit_lambda": float(objective.get("free_bit_lambda", 0.25)),
        "constant_kl": bool(objective.get("constant_kl", False)),
        "soundfont_path": str(renderer.get("soundfont_path", "")),
    }
