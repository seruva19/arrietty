from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_node_fields import (
    runtime_profile_fields,
    songbloom_attribute_dropout_fields,
    songbloom_recipe_fields,
    songbloom_timestep_fields,
)
from arrietty.graph_backend_helpers import params as _params
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "songbloom"
GRAPH_NAME = "SongBloom"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.songbloom", "train_songbloom_lora"), "generate": ("native", "arrietty.training.songbloom", "generate_songbloom")}
MODEL_NODE_TYPE = "model_songbloom"
TRAINER_NODE_TYPE = "trainer_songbloom"
RUNTIME_NODE_TYPE = "runtime_songbloom"
OUTPUT_SUFFIX = "node-songbloom-150s"
CLIP_WINDOW_OVERRIDES = {"max_duration": 150}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj, to_q, to_kv, to_qkv, to_out"
LORA_OVERRIDES = {"rank": 32, "alpha": 64, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 50}
LOG_OVERRIDES = {"scalar_every": 5, "log_heavy_every": 25}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
OPTIMIZATION_OVERRIDES = {
    "quantization_mode": "int8",
    "quantize_frozen_only": True,
    "fail_if_unsupported": True,
}
PRECOMPUTE_OVERRIDES = {
    "vae_latents": True,
    "conditioning_embeddings": True,
    "cache_dir": "cache/precompute/songbloom",
    "reuse": True,
    "rebuild": False,
    "offload_after_precompute": True,
    "fail_if_unsupported": True,
}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "songbloom_recipe",
    "songbloom_prompt",
    "songbloom_lyrics",
    "songbloom_sketch",
    "songbloom_loss",
    "songbloom_condition_dropout",
    "songbloom_timestep",
    "songbloom_attribute_dropout",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="SongBloom Model",
            description="Native SongBloom checkpoint selection.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "songbloom_full_150s",
                    "options": ["songbloom_full_150s", "songbloom_full_150s_dpo", "songbloom_full_240s"],
                    "help": "150s assets use a pinned public duplicate. The 240s model files are manual-only because no authoritative immutable download source has been verified.",
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["songbloom_checkpoints"],
                },
                {
                    "key": "pos_model_path",
                    "label": "POS model (optional)",
                    "kind": "path",
                    "section": "Paths",
                    "default": "",
                    "help": "Reuse a local verified English POS model; leave empty for managed preparation.",
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="SongBloom Runtime Profile",
            description="Execution policy for SongBloom: device, precision, loop sizing, workers, and memory trade-offs.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=8, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        "songbloom_recipe": policy_node_spec(
            node_type="songbloom_recipe",
            title="SongBloom Recipe",
            description="SongBloom conditioning, lyrics, sketch, loss, and dropout policies bundled into one recipe node.",
            backend=BACKEND,
            role="backend_recipe",
            canvas_key="songbloom_recipe",
            output_key="recipe",
            output_label="recipe",
            output_kind="recipe",
            summary_fields=["prompt_seconds", "sketch_seed", "cfg_dropout"],
            fields=songbloom_recipe_fields(),
            ui_hidden=True,
        ),
        "songbloom_prompt": policy_node_spec(
            node_type="songbloom_prompt",
            title="SongBloom Prompt",
            description="Prompt extraction length and cropping policy for SongBloom.",
            backend=BACKEND,
            role="prompt_policy",
            canvas_key="songbloom_prompt",
            output_key="prompt",
            output_label="prompt",
            output_kind="prompt",
            summary_fields=["prompt_seconds", "random_crop"],
            fields=[
                {"key": "prompt_seconds", "label": "Prompt Seconds", "kind": "number", "section": "Prompt", "default": 10.0},
                {"key": "random_crop", "label": "Random Crop", "kind": "boolean", "section": "Prompt", "default": True},
            ],
        ),
        "songbloom_lyrics": policy_node_spec(
            node_type="songbloom_lyrics",
            title="SongBloom Lyrics",
            description="Lyric processor and caption fallback policy for SongBloom conditioning.",
            backend=BACKEND,
            role="lyrics_policy",
            canvas_key="songbloom_lyrics",
            output_key="lyrics",
            output_label="lyrics",
            output_kind="lyrics",
            summary_fields=["lyric_processor", "caption_fallback", "metadata_fallback"],
            fields=[
                {
                    "key": "lyric_processor",
                    "label": "Lyric Processor",
                    "kind": "select",
                    "section": "Lyrics",
                    "default": "checkpoint_default",
                    "options": ["checkpoint_default", "plain", "strip_timestamps"],
                },
                {"key": "caption_fallback", "label": "Caption Fallback", "kind": "boolean", "section": "Lyrics", "default": True},
                {"key": "metadata_fallback", "label": "Metadata Fallback", "kind": "boolean", "section": "Lyrics", "default": True},
            ],
        ),
        "songbloom_sketch": policy_node_spec(
            node_type="songbloom_sketch",
            title="SongBloom Sketch",
            description="Sketch construction method for SongBloom latent conditioning.",
            backend=BACKEND,
            role="sketch_policy",
            canvas_key="songbloom_sketch",
            output_key="sketch",
            output_label="sketch",
            output_kind="sketch",
            summary_fields=["sketch_method", "sketch_seed"],
            fields=[
                {
                    "key": "sketch_method",
                    "label": "Sketch Method",
                    "kind": "select",
                    "section": "Sketch",
                    "default": "latent_hash",
                    "options": ["latent_hash"],
                },
                {"key": "sketch_seed", "label": "Sketch Seed", "kind": "number", "section": "Sketch", "default": 17},
            ],
        ),
        "songbloom_loss": policy_node_spec(
            node_type="songbloom_loss",
            title="SongBloom Loss",
            description="Relative weighting between AR and NAR SongBloom objectives.",
            backend=BACKEND,
            role="loss_policy",
            canvas_key="songbloom_loss",
            output_key="loss",
            output_label="loss",
            output_kind="loss",
            summary_fields=["ar_loss_weight", "nar_loss_weight"],
            fields=[
                {"key": "ar_loss_weight", "label": "AR Loss", "kind": "number", "section": "Loss", "default": 1.0},
                {"key": "nar_loss_weight", "label": "NAR Loss", "kind": "number", "section": "Loss", "default": 1.0},
            ],
        ),
        "songbloom_condition_dropout": policy_node_spec(
            node_type="songbloom_condition_dropout",
            title="SongBloom Condition Dropout",
            description="Condition dropout policy for SongBloom text/audio guidance.",
            backend=BACKEND,
            role="dropout_policy",
            canvas_key="songbloom_condition_dropout",
            output_key="condition_dropout",
            output_label="condition dropout",
            output_kind="condition_dropout",
            summary_fields=["cfg_dropout", "h_dropout"],
            fields=[
                {"key": "cfg_dropout", "label": "CFG Dropout", "kind": "number", "section": "Dropout", "default": 0.0},
                {"key": "h_dropout", "label": "H Dropout", "kind": "number", "section": "Dropout", "default": 0.0},
            ],
        ),
        "songbloom_timestep": policy_node_spec(
            node_type="songbloom_timestep",
            title="SongBloom Timestep",
            description="Sampling timestep policy for SongBloom diffusion-style objectives.",
            backend=BACKEND,
            role="timestep_policy",
            canvas_key="songbloom_timestep",
            output_key="timestep",
            output_label="timestep",
            output_kind="timestep",
            summary_fields=["timestep_sampler"],
            fields=songbloom_timestep_fields(),
        ),
        "songbloom_attribute_dropout": policy_node_spec(
            node_type="songbloom_attribute_dropout",
            title="SongBloom Attribute Dropout",
            description="Fine-grained SongBloom attribute dropout for lyrics and prompt waveform inputs.",
            backend=BACKEND,
            role="attribute_policy",
            canvas_key="songbloom_attribute_dropout",
            output_key="attribute_dropout",
            output_label="attribute dropout",
            output_kind="attribute_dropout",
            summary_fields=["lyrics_dropout", "prompt_wav_dropout"],
            fields=songbloom_attribute_dropout_fields(),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="SongBloom Trainer",
            description="Final SongBloom trainer sink. Feed it the prepared dataset, optimizer schedule, runtime profile, and SongBloom recipe.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "recipe", "label": "recipe", "kind": "recipe", "required": False, "allowed_source_roles": ["backend_recipe"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "prompt", "kind": "prompt", "required": False, "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "lyrics", "label": "lyrics", "kind": "lyrics", "required": False, "allowed_source_roles": ["lyrics_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sketch", "label": "sketch", "kind": "sketch", "required": False, "allowed_source_roles": ["sketch_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "loss", "label": "loss", "kind": "loss", "required": False, "allowed_source_roles": ["loss_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "condition_dropout", "label": "condition dropout", "kind": "condition_dropout", "required": False, "allowed_source_roles": ["dropout_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "timestep", "label": "timestep", "kind": "timestep", "required": False, "allowed_source_roles": ["timestep_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "attribute_dropout", "label": "attribute dropout", "kind": "attribute_dropout", "required": False, "allowed_source_roles": ["attribute_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["songbloom_prompt"], "prompt", {"prompt_seconds": 10.0, "random_crop": True}),
        node_payload(
            definitions["songbloom_lyrics"],
            "lyrics",
            {"lyric_processor": "checkpoint_default", "caption_fallback": True, "metadata_fallback": True},
        ),
        node_payload(definitions["songbloom_sketch"], "sketch", {"sketch_method": "latent_hash", "sketch_seed": 17}),
        node_payload(definitions["songbloom_loss"], "loss", {"ar_loss_weight": 1.0, "nar_loss_weight": 1.0}),
        node_payload(definitions["songbloom_condition_dropout"], "condition-dropout", {"cfg_dropout": 0.0, "h_dropout": 0.0}),
        node_payload(definitions["songbloom_timestep"], "timestep", {"timestep_sampler": "uniform"}),
        node_payload(definitions["songbloom_attribute_dropout"], "attribute-dropout", {"lyrics_dropout": 0.0, "prompt_wav_dropout": 0.0}),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "prompt", "source_port": "prompt", "target": "trainer", "target_port": "prompt"},
        {"source": "lyrics", "source_port": "lyrics", "target": "trainer", "target_port": "lyrics"},
        {"source": "sketch", "source_port": "sketch", "target": "trainer", "target_port": "sketch"},
        {"source": "loss", "source_port": "loss", "target": "trainer", "target_port": "loss"},
        {"source": "condition-dropout", "source_port": "condition_dropout", "target": "trainer", "target_port": "condition_dropout"},
        {"source": "timestep", "source_port": "timestep", "target": "trainer", "target_port": "timestep"},
        {"source": "attribute-dropout", "source_port": "attribute_dropout", "target": "trainer", "target_port": "attribute_dropout"},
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
    del output_dir
    model_params = _params(model_node)
    payload["songbloom"] = {
        "pos_model_path": model_params.get("pos_model_path") or None,
        "prompt_seconds": float(_param(optional_inputs, "prompt_seconds", "prompt", "recipe", default=10.0)),
        "random_crop": bool(_param(optional_inputs, "random_crop", "prompt", "recipe", default=True)),
        "lyric_processor": str(_param(optional_inputs, "lyric_processor", "lyrics", "recipe", default="checkpoint_default") or "checkpoint_default"),
        "caption_fallback": bool(_param(optional_inputs, "caption_fallback", "lyrics", "recipe", default=True)),
        "metadata_fallback": bool(_param(optional_inputs, "metadata_fallback", "lyrics", "recipe", default=True)),
        "sketch_method": str(_param(optional_inputs, "sketch_method", "sketch", "recipe", default="latent_hash") or "latent_hash"),
        "sketch_seed": int(_param(optional_inputs, "sketch_seed", "sketch", "recipe", default=17)),
        "ar_loss_weight": float(_param(optional_inputs, "ar_loss_weight", "loss", "recipe", default=1.0)),
        "nar_loss_weight": float(_param(optional_inputs, "nar_loss_weight", "loss", "recipe", default=1.0)),
        "cfg_dropout": float(_param(optional_inputs, "cfg_dropout", "condition_dropout", "recipe", default=0.0)),
        "h_dropout": float(_param(optional_inputs, "h_dropout", "condition_dropout", "recipe", default=0.0)),
        "timestep_sampler": str(_param(optional_inputs, "timestep_sampler", "timestep", "recipe", default="uniform") or "uniform"),
        "lyrics_dropout": float(_param(optional_inputs, "lyrics_dropout", "attribute_dropout", "recipe", default=0.0)),
        "prompt_wav_dropout": float(_param(optional_inputs, "prompt_wav_dropout", "attribute_dropout", "recipe", default=0.0)),
    }
