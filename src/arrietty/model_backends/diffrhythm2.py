from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import diffrhythm2_sampler_fields, diffrhythm2_style_fields, runtime_profile_fields
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "diffrhythm2"
GRAPH_NAME = "DiffRhythm2"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.diffrhythm2", "train_diffrhythm2_lora"), "generate": ("native", "arrietty.training.diffrhythm2", "generate_diffrhythm2")}
MODEL_NODE_TYPE = "model_diffrhythm2"
TRAINER_NODE_TYPE = "trainer_diffrhythm2"
RUNTIME_NODE_TYPE = "runtime_diffrhythm2"
OUTPUT_SUFFIX = "node-diffrhythm2"
CLIP_WINDOW_OVERRIDES = {"max_duration": 210}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 20}
LOG_OVERRIDES = {"scalar_every": 2, "log_heavy_every": 10}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "diffrhythm2_style_prompt",
    "diffrhythm2_sampler",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="DiffRhythm2 Model",
            description="DiffRhythm2 checkpoints and vendor workspace for arrietty-native adaptation.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "diffrhythm2",
                    "options": ["diffrhythm2"],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["diffrhythm2_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["diffrhythm2_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="DiffRhythm2 Runtime Profile",
            description="Execution policy for DiffRhythm2 adaptation and sampling.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=6, batch_size_default=1, grad_accum_default=4),
        ),
        "diffrhythm2_style_prompt": policy_node_spec(
            node_type="diffrhythm2_style_prompt",
            title="DiffRhythm2 Style Prompt",
            description="Style prompt and lyrics-path schema for DiffRhythm2 batch generation.",
            backend=BACKEND,
            role="style_policy",
            canvas_key="diffrhythm2_style_prompt",
            output_key="style",
            output_label="style",
            output_kind="style",
            summary_fields=["style_prompt_column", "lyrics_path_column"],
            fields=diffrhythm2_style_fields(),
        ),
        "diffrhythm2_sampler": policy_node_spec(
            node_type="diffrhythm2_sampler",
            title="DiffRhythm2 Sampler",
            description="CFG, sample step, and stereo policy for DiffRhythm2 rendering.",
            backend=BACKEND,
            role="sampler_policy",
            canvas_key="diffrhythm2_sampler",
            output_key="sampler",
            output_label="sampler",
            output_kind="sampler",
            summary_fields=["cfg_strength", "sample_steps"],
            fields=diffrhythm2_sampler_fields(),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="DiffRhythm2 Trainer",
            description="Arrietty-owned DiffRhythm2 backend sink for prompt-conditioned generation workflows.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "style", "label": "style", "kind": "style", "required": False, "allowed_source_roles": ["style_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    style = node_payload(definitions["diffrhythm2_style_prompt"], "style")
    # The shipped training example is deliberately an experimental mechanism
    # template; the prominent field makes that opt-in survive graph export.
    style["params"]["allow_experimental_logmel_targets"] = True
    return [
        style,
        node_payload(definitions["diffrhythm2_sampler"], "sampler"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "style", "source_port": "style", "target": "trainer", "target_port": "style"},
        {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
    ]


def _param(optional_inputs: dict[str, dict[str, Any] | None], key: str, *ports: str, default: Any) -> Any:
    for port in ports:
        node = optional_inputs.get(port)
        params = _params(node)
        if key in params:
            return params[key]
    return default


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    trainer = payload.setdefault("trainer", {})
    trainer["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    payload["diffrhythm2"] = {
        "style_prompt_column": str(_param(optional_inputs, "style_prompt_column", "style", default="style_prompt") or "style_prompt"),
        "lyrics_path_column": str(_param(optional_inputs, "lyrics_path_column", "style", default="lyrics") or "lyrics"),
        "max_secs": float(_param(optional_inputs, "max_secs", "style", default=210.0)),
        "music_vae_encoder_path": _param(optional_inputs, "music_vae_encoder_path", "style", default=None) or None,
        "allow_experimental_logmel_targets": bool(
            _param(optional_inputs, "allow_experimental_logmel_targets", "style", default=False)
        ),
        "cfg_strength": float(_param(optional_inputs, "cfg_strength", "sampler", default=2.0)),
        "sample_steps": int(_param(optional_inputs, "sample_steps", "sampler", default=16)),
        "fake_stereo": bool(_param(optional_inputs, "fake_stereo", "sampler", default=True)),
        "sample_dir": str(output_dir / "samples"),
    }
