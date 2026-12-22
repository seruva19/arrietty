from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.seedvc import validate_seedvc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "seedvc", "Seed-VC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.seedvc", "train_seedvc_lora"),
    "generate": ("native", "arrietty.training.seedvc", "generate_seedvc"),
}
MODEL_NODE_TYPE = "model_seedvc"
RUNTIME_NODE_TYPE = "runtime_seedvc"
TRAINER_NODE_TYPE = "trainer_seedvc"
OUTPUT_SUFFIX = "node-seedvc"
# The flow-matching decoder uses `wqkv`, a fused
# query/key/value projection - the same shape as MuseMorphose's problem - but here it
# is one `nn.Linear` rather than a raw parameter, so PEFT reaches it.
ADAPTER_TARGETS = "wqkv,wo,w1,w2,w3"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
# No captions, no transcripts, no speaker labels: training is reconstruction.
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "seedvc_data",
    "seedvc_objective",
    "seedvc_conversion",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Zero-shot voice conversion: a few seconds of a target voice is enough to "
        "re-voice other audio, with no per-speaker training. "
        "Assembled from five components across four repositories. The decoder is GPL-3.0, so a distributed adapter "
        "carries GPL-3.0 obligations recorded in the adapter metadata."
    ),
    "terms": "GPL-3.0 (code and weights)",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_PORTS = (("data", "data"), ("objective", "objective"), ("conversion", "sampler"))


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Seed-VC Model",
            description=(
                "Five components: an XLS-R content encoder, a CAMPPlus speaker encoder, "
                "a flow-matching decoder over mel, a HiFT vocoder, and - for training "
                "only - an OpenVoice timbre perturber. Arrietty uses the `xlsr_tiny` "
                "preset because the other four presets need NVIDIA's BigVGAN and its "
                "remote code."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "seedvc-xlsr-tiny", "options": ["seedvc-xlsr-tiny"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["seedvc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["seedvc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Seed-VC Runtime",
            description=(
                "Epochs, batch size and device. The batch size is also the decoder's "
                "cache size, so changing it reallocates the rotary tables."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8, batch_size_default=2, grad_accum_default=4, auto_download_default=True
            ),
        ),
        "seedvc_data": policy(
            node_type="seedvc_data", title="Seed-VC Audio",
            description=(
                "Audio, and nothing else - no transcripts and no speaker labels. "
                "Training is reconstruction: the model rebuilds each clip from its own "
                "content and its own speaker embedding."
            ),
            role="data_policy", canvas_key="seedvc_data",
            output_key="data", output_label="audio", output_kind="data",
            summary_fields=["audio_column", "clip_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "clip_seconds", "label": "Clip Length (s)", "kind": "number",
                 "section": "Dataset", "default": 6.0},
            ],
        ),
        "seedvc_objective": policy(
            node_type="seedvc_objective", title="Seed-VC Objective",
            description=(
                "Timbre perturbation is the objective, not a tuning knob. Upstream "
                "re-voices each clip with an OpenVoice converter and trains on the "
                "PERTURBED content while keeping the original speaker embedding, which "
                "encourages separation of content and voice. Turning it off lets the run "
                "reconstruct from unperturbed content and may increase timbre leakage "
                "or affect conversion quality."
            ),
            role="objective_policy", canvas_key="seedvc_objective",
            output_key="objective", output_label="objective", output_kind="objective",
            summary_fields=["timbre_perturbation", "no_prompt_probability"],
            fields=[
                {"key": "timbre_perturbation", "label": "Perturb Timbre", "kind": "boolean",
                 "section": "Objective", "default": True},
                {"key": "no_prompt_probability", "label": "Reference Dropout",
                 "kind": "number", "section": "Objective", "default": 0.1},
            ],
        ),
        "seedvc_conversion": policy(
            node_type="seedvc_conversion", title="Seed-VC Conversion",
            description=(
                "The reference voice is the whole conditioning - there is no prompt to "
                "substitute for it. The content encoder runs on each file separately "
                "and the two conditions are concatenated, so the source and the "
                "reference need no relationship in length or content."
            ),
            role="sampler_policy", canvas_key="seedvc_conversion",
            output_key="sampler", output_label="conversion", output_kind="sampler",
            summary_fields=["prompt_seconds", "inference_steps"],
            fields=[
                {"key": "reference_audio", "label": "Target Voice (required)", "kind": "path",
                 "section": "Conversion", "default": ""},
                {"key": "source_audio", "label": "Audio to Convert (optional)", "kind": "path",
                 "section": "Conversion", "default": ""},
                {"key": "prompt_seconds", "label": "Reference Length (s)", "kind": "number",
                 "section": "Conversion", "default": 3.0},
                {"key": "inference_steps", "label": "Solver Steps", "kind": "integer",
                 "section": "Sampling", "default": 25},
                {"key": "guidance_scale", "label": "Guidance Scale", "kind": "number",
                 "section": "Sampling", "default": 0.7},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Seed-VC LoRA Trainer",
            description=(
                "Conditional flow matching on mel, supervised outside the reference "
                "region. LoRA touches the decoder only; the content encoder, the "
                "speaker encoder and the vocoder stay frozen."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "audio", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "objective", "label": "objective", "kind": "objective", "required": True,
                 "allowed_source_roles": ["objective_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "conversion", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("seedvc_"))
        for key in ("seedvc_data", "seedvc_objective", "seedvc_conversion")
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
    objective = params(optional_inputs.get("objective"))
    conversion = params(optional_inputs.get("sampler"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["seedvc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "clip_seconds": float(data.get("clip_seconds", 6.0)),
        "timbre_perturbation": bool(objective.get("timbre_perturbation", True)),
        "no_prompt_probability": float(objective.get("no_prompt_probability", 0.1)),
        "reference_audio": str(conversion.get("reference_audio", "")),
        "source_audio": str(conversion.get("source_audio", "")),
        "prompt_seconds": float(conversion.get("prompt_seconds", 3.0)),
        "inference_steps": int(conversion.get("inference_steps", 25)),
        "guidance_scale": float(conversion.get("guidance_scale", 0.7)),
    }
