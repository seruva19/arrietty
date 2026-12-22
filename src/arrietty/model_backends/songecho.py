from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.songecho import INITS, VARIANTS, WINDOW_SECONDS, validate_songecho_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "songecho", "SongEcho"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.songecho", "train_songecho"),
    "generate": ("native", "arrietty.training.songecho", "generate_songecho"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_songecho", "runtime_songecho", "trainer_songecho"
OUTPUT_SUFFIX = "node-songecho"
CLIP_WINDOW_OVERRIDES = {"max_duration": 48}
# Not LoRA: SongEcho trains its own FiLM projections in every cross-attention processor, plus the
# melody encoder. These are the processor parameter names, recorded for the adapter summary.
ADAPTER_TARGETS = "con_proj,hidden_proj,proj_gamma,proj_beta"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "songecho_data", "songecho_melody", "songecho_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Covers a melody on Stable Audio Open 1.0: FiLM projections in every cross-attention, driven by a "
        "melody encoder over top-4 constant-Q bins. The processors read the residual stream stock diffusers "
        "never passes; with it threaded, the released adapter conditions covers on the reference melody. "
        "The gated base is fetched from Stability AI or placed locally, and checked "
        "against digests two unrelated mirrors corroborate."
    ),
    "terms": "SongEcho release: MIT. The Stable Audio Open 1.0 base stays under the Stability AI Community License.",
    "gated": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("melody", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="SongEcho Model",
            description="Stable Audio Open 1.0 with SongEcho's melody-modulated cross-attention (base 31M or large 198M trainable).",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Adapters", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["songecho_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["songecho_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="SongEcho Runtime",
            description="Latents and melody curves are computed once per clip; each step runs the prompt and melody encoders and transformer with trainable FiLM processors.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "songecho_data": policy(
            node_type="songecho_data", title="SongEcho Songs",
            description="A recording and its caption per row; the melody condition is read out of the recording itself.",
            role="data_policy", canvas_key="songecho_data", output_key="data", output_label="songs", output_kind="data",
            summary_fields=["init", "condition_dropout"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
                {"key": "init", "label": "Start From", "kind": "select", "section": "Training", "default": "release", "options": list(INITS)},
                {"key": "condition_dropout", "label": "Condition Dropout (for guidance)", "kind": "boolean", "section": "Training", "default": True},
            ],
        ),
        "songecho_melody": policy(
            node_type="songecho_melody", title="SongEcho Melody and Prompt",
            description="The recording whose melody to follow, and what the cover should sound like.",
            role="prompt_policy", canvas_key="songecho_melody", output_key="prompt", output_label="prompt", output_kind="prompt",
            summary_fields=["melody_path", "prompt"],
            fields=[
                {"key": "melody_path", "label": "Melody Reference", "kind": "path", "section": "Prompt", "default": ""},
                {"key": "prompt", "label": "Prompt", "kind": "string", "section": "Prompt",
                 "default": "A vibrant MIDI electronic composition with a hopeful and optimistic vibe."},
                {"key": "negative_prompt", "label": "Negative Prompt", "kind": "string", "section": "Prompt", "default": ""},
                {"key": "seconds", "label": "Seconds", "kind": "number", "section": "Prompt", "default": round(WINDOW_SECONDS, 2)},
            ],
        ),
        "songecho_sampling": policy(
            node_type="songecho_sampling", title="SongEcho Sampler",
            description="Three-way guidance: text over unconditional, and melody over text.",
            role="sampler_policy", canvas_key="songecho_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["guidance_text", "guidance_control"],
            fields=[
                {"key": "guidance_text", "label": "Text CFG", "kind": "number", "section": "Guidance", "default": 7.0},
                {"key": "guidance_control", "label": "Melody CFG", "kind": "number", "section": "Guidance", "default": 1.0},
                {"key": "denoise_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 50},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="SongEcho Adapter Trainer",
            description="v-prediction MSE on the frozen transformer; only the FiLM projections and the melody encoder train.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "songs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["songecho_data"], "data"), node_payload(defs["songecho_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["songecho_melody"], "melody")]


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
    melody = str(prompt.get("melody_path", "") or "")
    payload["songecho"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "caption_column": str(data.get("caption_column", "caption")),
        "init": str(data.get("init", "release")),
        "condition_dropout": bool(data.get("condition_dropout", True)),
        "melody_path": melody or None,
        "prompt": str(prompt.get("prompt", "A vibrant MIDI electronic composition with a hopeful and optimistic vibe.")),
        "negative_prompt": str(prompt.get("negative_prompt", "")),
        "seconds": float(prompt.get("seconds", WINDOW_SECONDS)),
        "guidance_text": float(sampler.get("guidance_text", 7.0)),
        "guidance_control": float(sampler.get("guidance_control", 1.0)),
        "denoise_steps": int(sampler.get("denoise_steps", 50)),
    }
