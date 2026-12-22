from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.sonicmaster import (
    CHUNK_SECONDS,
    EXAMPLE_SOURCE,
    OVERLAP_SECONDS,
    validate_sonicmaster_config as CONFIG_VALIDATOR,  # noqa: F401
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

BACKEND, GRAPH_NAME = "sonicmaster", "SonicMaster"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.sonicmaster", "train_sonicmaster_lora"),
    "generate": ("native", "arrietty.training.sonicmaster", "generate_sonicmaster"),
}
MODEL_NODE_TYPE = "model_sonicmaster"
RUNTIME_NODE_TYPE = "runtime_sonicmaster"
TRAINER_NODE_TYPE = "trainer_sonicmaster"
OUTPUT_SUFFIX = "node-sonicmaster"
# The backbone is a `FluxTransformer2DModel`, so the projections carry diffusers'
# attention naming - not GPT-2's `c_attn` and not BART's `q_proj`. The frozen
# flan-t5-large encoder calls its own `q`/`k`/`v`/`o`, which this list cannot reach; the
# trainer checks anyway.
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS: list[str] = []
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "sonicmaster_data",
    "sonicmaster_instruction",
    "sonicmaster_sampling",
    TRAINER_NODE_TYPE,
]

# Declared here rather than in the shared tables: a backend owns its own facts.
READINESS = {
    "support": "implemented",
    "note": (
        "Music restoration and mastering from a plain-language instruction - dereverb "
        "this, make the bass louder, open up the stereo image. The flow starts at "
        "the encoded input and "
        "integrates to the cleaned version, with no noise anywhere in training or "
        "inference. Audio is processed in 30-second chunks whose 10-second overlap is "
        "used twice - carried forward as conditioning so the next chunk continues the "
        "same decisions, and crossfaded when the chunks are stitched. The flow starts from the encoded input rather "
        "than Gaussian noise, preserving source structure, and returns audio with the original duration."
    ),
    "terms": (
        "SonicMaster and flan-t5-large are Apache-2.0. Its Oobleck VAE comes from the "
        "GATED stabilityai/stable-audio-open-1.0; Arrietty fetches a mirror whose file "
        "is byte-identical to a second, unrelated mirror's and verifies it by sha256, "
        "and the Stability AI Community License still governs those weights."
    ),
}
RUNTIME_FLAGS = {"num_workers": False}

# The instruction and the recording are GENERATION controls: during training both come
# from the manifest, one row at a time.
_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("instruction", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="SonicMaster Model",
            description=(
                "A TangoFlux backbone - 6 joint and 18 single Flux blocks over a "
                "64-channel latent - conditioned on an instruction through flan-t5-large "
                "and on a pooled embedding of the degraded audio itself. Decoding uses "
                "the Oobleck VAE from Stable Audio Open."
            ),
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "sonicmaster", "options": ["sonicmaster"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["sonicmaster_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["sonicmaster_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="SonicMaster Runtime",
            description=(
                "Epochs, batch size and device. Latents are encoded on the selected device inside "
                "the dataset, so dataloader workers are pinned to zero - a worker per "
                "item would copy the VAE into every process."
            ),
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=4, batch_size_default=1, grad_accum_default=4,
                auto_download_default=True,
            ),
        ),
        "sonicmaster_data": policy(
            node_type="sonicmaster_data", title="SonicMaster Pairing",
            description=(
                "A degraded recording, the clean one it should become, and the "
                "instruction that describes the difference. All three are required: "
                "this model learns a transformation, not a distribution."
            ),
            role="data_policy", canvas_key="sonicmaster_data",
            output_key="data", output_label="pairing", output_kind="data",
            summary_fields=["audio_column", "target_column", "prompt_column"],
            fields=[
                {"key": "audio_column", "label": "Degraded Audio Column", "kind": "text",
                 "section": "Dataset", "default": "audio_path"},
                {"key": "target_column", "label": "Clean Audio Column", "kind": "text",
                 "section": "Dataset", "default": "target_path"},
                {"key": "prompt_column", "label": "Instruction Column", "kind": "text",
                 "section": "Dataset", "default": "caption"},
            ],
        ),
        "sonicmaster_instruction": policy(
            node_type="sonicmaster_instruction", title="SonicMaster Instruction",
            description=(
                "The recording to work on, and what to do to it - in plain language. "
                "'Please, dereverb this audio.' 'Make this song sound more boomy by "
                "amplifying the low end bass frequencies.' 'Enhance the input audio' is "
                "the neutral, automatic mode."
            ),
            role="prompt_policy", canvas_key="sonicmaster_instruction",
            output_key="prompt", output_label="instruction", output_kind="prompt",
            summary_fields=["source_audio", "prompt"],
            fields=[
                {"key": "source_audio", "label": "Audio to Master", "kind": "path",
                 "section": "Instruction", "default": EXAMPLE_SOURCE},
                {"key": "prompt", "label": "Instruction", "kind": "text",
                 "section": "Instruction", "default": "Enhance the input audio"},
            ],
        ),
        "sonicmaster_sampling": policy(
            node_type="sonicmaster_sampling", title="SonicMaster Solver",
            description=(
                "Euler or rk4 over the flow, and the chunking. Guidance is OFF at its "
                "default of 1.0 - upstream tests `guidance_scale > 1.0` - so raising it "
                "above one is what turns the second branch on."
            ),
            role="sampler_policy", canvas_key="sonicmaster_sampling",
            output_key="sampler", output_label="solver", output_kind="sampler",
            summary_fields=["num_inference_steps", "guidance_scale", "solver"],
            fields=[
                {"key": "num_inference_steps", "label": "Steps", "kind": "integer",
                 "section": "Solver", "default": 10},
                {"key": "guidance_scale", "label": "Guidance (1.0 disables it)", "kind": "number",
                 "section": "Solver", "default": 1.0},
                {"key": "solver", "label": "Solver", "kind": "select",
                 "section": "Solver", "default": "Euler", "options": ["Euler", "rk4"]},
                {"key": "chunk_seconds", "label": "Chunk Seconds", "kind": "integer",
                 "section": "Chunking", "default": CHUNK_SECONDS},
                {"key": "overlap_seconds", "label": "Overlap Seconds", "kind": "integer",
                 "section": "Chunking", "default": OVERLAP_SECONDS},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="SonicMaster LoRA Trainer",
            description=(
                "Flow matching from the degraded latent to the clean one: the target is "
                "their difference and the interpolation runs between them, with no noise "
                "anywhere. Wiring it the usual way - noise to data - trains a good "
                "unconditional music model that ignores the recording it was given."
            ),
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "pairing", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "solver", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Optional, and only wired at inference - see `_INFERENCE_PORTS`.
                {"key": "prompt", "label": "instruction", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("sonicmaster_"))
        for key in ("sonicmaster_data", "sonicmaster_sampling")
    ]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(defs[key], key.removeprefix("sonicmaster_"))
        for key in ("sonicmaster_data", "sonicmaster_sampling", "sonicmaster_instruction")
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
    data = params(optional_inputs.get("data"))
    instruction = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["sonicmaster"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "target_column": str(data.get("target_column", "target_path")),
        "prompt_column": str(data.get("prompt_column", "caption")),
        "source_audio": str(instruction.get("source_audio", "")),
        "prompt": str(instruction.get("prompt", "Enhance the input audio")),
        "num_inference_steps": int(sampler.get("num_inference_steps", 10)),
        "guidance_scale": float(sampler.get("guidance_scale", 1.0)),
        "solver": str(sampler.get("solver", "Euler")),
        "chunk_seconds": int(sampler.get("chunk_seconds", CHUNK_SECONDS)),
        "overlap_seconds": int(sampler.get("overlap_seconds", OVERLAP_SECONDS)),
    }
