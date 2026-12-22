from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.vampnet import validate_vampnet_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "vampnet", "VampNet"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.vampnet", "train_vampnet_lora"),
    "generate": ("native", "arrietty.training.vampnet", "generate_vampnet"),
}
MODEL_NODE_TYPE = "model_vampnet"
RUNTIME_NODE_TYPE = "runtime_vampnet"
TRAINER_NODE_TYPE = "trainer_vampnet"
OUTPUT_SUFFIX = "node-vampnet"
# VampNet's own naming: these four target every layer of the coarse stage. The released checkpoints
# carry plain `nn.Linear` despite upstream shipping loralib adapters, which is what
# lets PEFT adapt them like every other backend here.
ADAPTER_TARGETS = "w_qs,w_ks,w_vs,fc"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
# No text encoder, so the caption controls are hidden rather than left inert.
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "vampnet_data",
    "vampnet_mask",
    "vampnet_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Vamping: keep part of a recording's tokens and resample the rest, so the "
        "rhythm and harmony survive while the texture is rewritten. The mask is the "
        "control surface - there is no prompt. Training supervises only masked positions. Generation preserves "
        "unmasked structure while resampling the selected texture."
    ),
    "terms": "MIT code; CC BY-SA 4.0 weights",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("data", "data"), ("mask", "preprocess"), ("sampling", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="VampNet Model",
            description=(
                "Two masked transformer stages over Lyrebird Audio Codec tokens. `coarse` "
                "writes the first four codebooks; `coarse2fine` fills the remaining ten "
                "from them. Train one stage at a time."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "stage", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "vampnet-base", "options": ["vampnet-base"]},
                {"key": "stage", "label": "Stage", "kind": "select", "section": "Model",
                 "default": "coarse", "options": ["coarse", "coarse2fine", "both"],
                 "help": "Both runs coarse then coarse-to-fine for generation; train one stage at a time."},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["vampnet_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["vampnet_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="VampNet Runtime",
            description="Epochs, batch size and device. One example is a fixed-length clip.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=2, grad_accum_default=4, auto_download_default=True
            ),
        ),
        "vampnet_data": policy(
            node_type="vampnet_data", title="VampNet Audio",
            description=(
                "Audio, and nothing else - there is no text encoder. The clip is rounded "
                "down to a whole number of codec frames, because a partial frame would "
                "stand for less audio than every other token."
            ),
            role="data_policy", canvas_key="vampnet_data",
            output_key="data", output_label="audio", output_kind="data",
            summary_fields=["audio_column", "clip_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "clip_seconds", "label": "Clip Length (s)", "kind": "number",
                 "section": "Dataset", "default": 10.0},
            ],
        ),
        "vampnet_mask": policy(
            node_type="vampnet_mask", title="VampNet Mask",
            description=(
                "Which of the recording's tokens survive. This IS the control surface: "
                "the periodic grid keeps every Nth timestep so the rhythm holds while "
                "the texture is rewritten, and the codebook mask decides how deep the "
                "rewrite goes. Keeping all four coarse codebooks leaves the coarse stage "
                "unchanged; a coarse-to-fine stage can still rewrite the other codebooks."
            ),
            role="preprocess_policy", canvas_key="vampnet_mask",
            output_key="preprocess", output_label="mask", output_kind="preprocess",
            summary_fields=["periodic_prompt", "upper_codebook_mask"],
            fields=[
                {"key": "periodic_prompt", "label": "Keep Every Nth Step", "kind": "integer",
                 "section": "Mask", "default": 7},
                {"key": "upper_codebook_mask", "label": "Codebooks Held Fixed", "kind": "integer",
                 "section": "Mask", "default": 3},
                {"key": "prefix_seconds", "label": "Keep Opening (s)", "kind": "number",
                 "section": "Mask", "default": 0.0},
                {"key": "suffix_seconds", "label": "Keep Ending (s)", "kind": "number",
                 "section": "Mask", "default": 0.0},
                {"key": "mask_dropout", "label": "Loosen the Grid", "kind": "number",
                 "section": "Mask", "default": 0.0},
            ],
        ),
        "vampnet_sampling": policy(
            node_type="vampnet_sampling", title="VampNet Sampler",
            description=(
                "Iterative unmasking, as in MaskGIT: each step commits the tokens it is "
                "most confident about and leaves the rest for the next one."
            ),
            role="sampler_policy", canvas_key="vampnet_sampling",
            output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["sampling_steps", "temperature"],
            fields=[
                {"key": "variation_source", "label": "Recording to Vamp (optional)", "kind": "path",
                 "section": "Sampling", "default": ""},
                {"key": "sampling_steps", "label": "Unmasking Steps", "kind": "integer",
                 "section": "Sampling", "default": 12},
                {"key": "temperature", "label": "Temperature", "kind": "number",
                 "section": "Sampling", "default": 1.0},
                {"key": "typical_filtering", "label": "Typical Filtering", "kind": "boolean",
                 "section": "Sampling", "default": True},
                {"key": "typical_mass", "label": "Typical Mass", "kind": "number",
                 "section": "Sampling", "default": 0.15},
                {"key": "top_p", "label": "Top P (0 = off)", "kind": "number",
                 "section": "Sampling", "default": 0.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="VampNet LoRA Trainer",
            description=(
                "Cross-entropy over the MASKED tokens only. Supervising the unmasked "
                "ones too would let the model spend its capacity copying what it was "
                "already given - the loss falls faster and the vamping gets worse."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "audio", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "preprocess", "label": "mask", "kind": "preprocess", "required": True,
                 "allowed_source_roles": ["preprocess_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("vampnet_"))
        for key in ("vampnet_data", "vampnet_mask", "vampnet_sampling")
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
    payload: dict[str, Any], *, model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path,
) -> None:
    data = params(optional_inputs.get("data"))
    mask = params(optional_inputs.get("preprocess"))
    sampler = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    # Pass the selected vendor source path to the trainer.
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["vampnet"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "clip_seconds": float(data.get("clip_seconds", 10.0)),
        "stage": str(model_node.get("params", {}).get("stage", "coarse")),
        "periodic_prompt": int(mask.get("periodic_prompt", 7)),
        "upper_codebook_mask": int(mask.get("upper_codebook_mask", 3)),
        "prefix_seconds": float(mask.get("prefix_seconds", 0.0)),
        "suffix_seconds": float(mask.get("suffix_seconds", 0.0)),
        "mask_dropout": float(mask.get("mask_dropout", 0.0)),
        "variation_source": str(sampler.get("variation_source", "")),
        "sampling_steps": int(sampler.get("sampling_steps", 12)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "typical_filtering": bool(sampler.get("typical_filtering", True)),
        "typical_mass": float(sampler.get("typical_mass", 0.15)),
        "top_p": float(sampler.get("top_p", 0.0)),
    }
