from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.magenta_rt import ENGINES, ROLES, VARIANTS
from arrietty.configs.magenta_rt import validate_magenta_rt_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.assets.magenta_rt import TERMS
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "magenta_rt", "Magenta RealTime"
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_magenta_rt", "runtime_magenta_rt", "trainer_magenta_rt"
CONDITION_NODE = "magenta_rt_condition"
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, CONDITION_NODE, TRAINER_NODE_TYPE]
OUTPUT_SUFFIX = "node-magenta-rt"
ASSET_DOWNLOAD_DEFAULT = False
ADAPTER_TARGETS = "caption_conditioning"
LORA_OVERRIDES = {"target_modules": ADAPTER_TARGETS}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}
RUNTIME_OVERRIDES = {"device": "cpu", "precision": "fp32"}
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.magenta_rt", "train_magenta_rt"),
    "generate": ("native", "arrietty.training.magenta_rt", "generate_magenta_rt"),
}
READINESS = {
    "support": "limited",
    "note": (
        "CPU caption conditioning fit writes a reusable JSON prompt preset. Upstream supervised fine-tuning and LoRA "
        "are unavailable. MRT2 accepts text and MIDI on MLX or JAX. MRT3 accepts text and audio accompaniment on MLX. "
        "The CPU WebSocket is synthetic. Cached-weight GPU inference awaits verification."
    ),
    "terms": TERMS,
}


def build_node_definitions(_root: Path, _defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Magenta RealTime Model", backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            description="MRT2 text and MIDI generation or MRT3 audio accompaniment.",
            summary_fields=["model_variant"],
            fields=[{"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                     "default": VARIANTS[0], "options": list(VARIANTS)},
                    {"key": "checkpoints_dir", "label": "Magenta Assets", "kind": "path", "section": "Paths",
                     "default": "checkpoints/magenta_rt/magenta-rt-v3"}],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Magenta RealTime Runtime", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            description="Fits a caption preset on CPU or runs the selected inference engine.",
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=1, grad_accum_default=1,
                                          auto_download_default=False),
        ),
        CONDITION_NODE: policy_node_spec(
            backend=BACKEND, node_type=CONDITION_NODE, title="Magenta RealTime Conditioning",
            description="Text and optional MIDI for MRT2, or text and an input track for MRT3 accompaniment.",
            role="prompt_policy", canvas_key=CONDITION_NODE, output_key="prompt", output_label="conditioning",
            output_kind="prompt", summary_fields=["prompt", "engine"],
            fields=[
                {"key": "prompt", "label": "Style Prompt", "kind": "string", "section": "Conditioning", "default": ""},
                {"key": "style_audio", "label": "Style Audio", "kind": "path", "section": "Conditioning", "default": ""},
                {"key": "midi_path", "label": "MIDI (MRT2)", "kind": "path", "section": "Conditioning", "default": ""},
                {"key": "input_audio", "label": "Audio Input (MRT3)", "kind": "path", "section": "Conditioning",
                 "default": ""},
                {"key": "role", "label": "Accompaniment Role", "kind": "select", "section": "Conditioning",
                 "default": "bass", "options": list(ROLES)},
                {"key": "engine", "label": "Engine", "kind": "select", "section": "Streaming",
                 "default": "auto", "options": list(ENGINES)},
                {"key": "frames", "label": "Frames (40 ms)", "kind": "integer", "section": "Streaming", "default": 100},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Magenta RealTime Conditioning Fit", backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE, description="Selects the most frequent manifest caption as a reusable preset.",
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[{"key": "prompt", "label": "conditioning", "kind": "prompt", "required": False,
                           "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]}],
        ),
    }


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs[CONDITION_NODE], "condition")]


def build_template_extra_nodes(_defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return []


def build_template_extra_edges() -> list[dict[str, str]]:
    return []


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "condition", "source_port": "prompt", "target": "inference", "target_port": "prompt"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    payload["magenta_rt"] = params(optional_inputs.get("prompt"))
