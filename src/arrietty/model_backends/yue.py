from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.checkpoint_paths import yue_model_repo
from arrietty.graph_node_fields import runtime_profile_fields, yue_data_settings_fields, yue_manifest_schema_fields, yue_mmap_prep_fields, yue_recipe_fields, yue_tracking_fields
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param, split_list as _split_list
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "yue"
GRAPH_NAME = "YuE"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.yue_native", "train_yue_lora"), "generate": ("subprocess", "arrietty.yue_runner", "build_yue_generate_commands")}
MODEL_NODE_TYPE = "model_yue"
TRAINER_NODE_TYPE = "trainer_yue"
RUNTIME_NODE_TYPE = "runtime_yue"
OUTPUT_SUFFIX = "node-yue-en-cot"
CLIP_WINDOW_OVERRIDES = {"max_duration": 150}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj"
LORA_OVERRIDES = {"rank": 32, "alpha": 64, "target_modules": ADAPTER_TARGETS}
SCHEDULER_OVERRIDES = {"warmup_steps": 80}
LOG_OVERRIDES = {"scalar_every": 5, "log_heavy_every": 25}
CHECKPOINT_OVERRIDES = {"save_every": 2}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "yue_recipe",
    "yue_manifest_schema",
    "yue_mmap_prep",
    "yue_data_settings",
    "yue_tracking",
    TRAINER_NODE_TYPE,
]


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="YuE Model",
            description="YuE stage-1 checkpoint and finetune workspace selection.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "yue_base",
                    "options": ["yue_base", "en_cot", "en_icl", "jp_kr_cot", "jp_kr_icl", "zh_cot", "zh_icl"],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["yue_checkpoints"],
                },
                {
                    "key": "vendor_repo",
                    "label": "Vendor Repo",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["yue_vendor"],
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="YuE Runtime Profile",
            description="Execution policy for YuE: device, precision, loop sizing, workers, and memory trade-offs.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=8, batch_size_default=1, grad_accum_default=8, auto_download_default=True),
        ),
        "yue_recipe": policy_node_spec(
            node_type="yue_recipe",
            title="YuE Recipe",
            description="YuE-specific dataset prep and finetune settings for JSONL/MMAP/tokenizer-driven training.",
            backend=BACKEND,
            role="backend_recipe",
            canvas_key="yue_recipe",
            output_key="recipe",
            output_label="recipe",
            output_kind="recipe",
            summary_fields=["preprocess_mode", "sequence_length", "train_iters"],
            fields=yue_recipe_fields(
                tokenizer_model_default=defaults["yue_tokenizer"],
                mmap_dir_default=str((root / "output" / "node-yue-en-cot" / "yue" / "mmap").resolve()),
                data_cache_dir_default=str((root / "output" / "node-yue-en-cot" / "yue" / "cache").resolve()),
                model_cache_dir_default=str((root / "checkpoints" / "yue" / ".hf-cache").resolve()),
            ),
            ui_hidden=True,
        ),
        "yue_manifest_schema": policy_node_spec(
            node_type="yue_manifest_schema",
            title="YuE Manifest Schema",
            description="Manifest column aliases for YuE dataset conversion from CSV into JSONL.",
            backend=BACKEND,
            role="schema_policy",
            canvas_key="yue_manifest_schema",
            output_key="schema",
            output_label="schema",
            output_kind="schema",
            summary_fields=["id_columns", "codec_columns", "duration_columns"],
            fields=yue_manifest_schema_fields(),
        ),
        "yue_mmap_prep": policy_node_spec(
            node_type="yue_mmap_prep",
            title="YuE MMAP Prep",
            description="YuE preprocess args for JSONL to MMAP/tokenizer conversion.",
            backend=BACKEND,
            role="preprocess_policy",
            canvas_key="yue_mmap_prep",
            output_key="preprocess",
            output_label="preprocess",
            output_kind="preprocess",
            summary_fields=["preprocess_mode", "workers", "audio_prompt_len"],
            fields=yue_mmap_prep_fields(
                tokenizer_model_default=defaults["yue_tokenizer"],
                mmap_dir_default=str((root / "output" / "node-yue-en-cot" / "yue" / "mmap").resolve()),
            ),
        ),
        "yue_data_settings": policy_node_spec(
            node_type="yue_data_settings",
            title="YuE Data Settings",
            description="YuE train/val split, sequence length, and mask/reset policy.",
            backend=BACKEND,
            role="data_policy",
            canvas_key="yue_data_settings",
            output_key="data",
            output_label="data",
            output_kind="data",
            summary_fields=["data_split", "sequence_length", "train_iters"],
            fields=yue_data_settings_fields(
                data_cache_dir_default=str((root / "output" / "node-yue-en-cot" / "yue" / "cache").resolve()),
            ),
        ),
        "yue_tracking": policy_node_spec(
            node_type="yue_tracking",
            title="YuE Tracking",
            description="YuE model cache and experiment tracking policy.",
            backend=BACKEND,
            role="tracking_policy",
            canvas_key="yue_tracking",
            output_key="tracking",
            output_label="tracking",
            output_kind="tracking",
            summary_fields=["use_wandb", "wandb_project"],
            fields=yue_tracking_fields(
                model_cache_dir_default=str((root / "checkpoints" / "yue" / ".hf-cache").resolve()),
            ),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="YuE Trainer",
            description="Final YuE trainer sink. Feed it the prepared dataset, optimizer schedule, runtime profile, and run services.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "recipe", "label": "recipe", "kind": "recipe", "required": False, "allowed_source_roles": ["backend_recipe"], "allowed_source_backends": [BACKEND]},
                {"key": "schema", "label": "schema", "kind": "schema", "required": False, "allowed_source_roles": ["schema_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "preprocess", "label": "preprocess", "kind": "preprocess", "required": False, "allowed_source_roles": ["preprocess_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "data", "label": "data", "kind": "data", "required": False, "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "tracking", "label": "tracking", "kind": "tracking", "required": False, "allowed_source_roles": ["tracking_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["yue_manifest_schema"], "schema"),
        node_payload(definitions["yue_mmap_prep"], "preprocess"),
        node_payload(definitions["yue_data_settings"], "data"),
        node_payload(definitions["yue_tracking"], "tracking"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "schema", "source_port": "schema", "target": "trainer", "target_port": "schema"},
        {"source": "preprocess", "source_port": "preprocess", "target": "trainer", "target_port": "preprocess"},
        {"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"},
        {"source": "tracking", "source_port": "tracking", "target": "trainer", "target_port": "tracking"},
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
    dataset = payload.setdefault("dataset", {})
    if not dataset.get("yue_jsonl"):
        dataset["yue_jsonl"] = str(output_dir / "yue" / "jsonl" / "dataset.jsonl")

    trainer = payload.setdefault("trainer", {})
    trainer["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    trainer["base_model"] = yue_model_repo(str(trainer.get("model_variant", "")))

    payload["yue"] = {
        "tokenizer_model": str(_param(optional_inputs, "tokenizer_model", "preprocess", "recipe", default="") or ""),
        "mmap_dir": str(_param(optional_inputs, "mmap_dir", "preprocess", "recipe", default="") or ""),
        "data_cache_dir": str(_param(optional_inputs, "data_cache_dir", "data", "recipe", default="") or ""),
        "model_cache_dir": str(_param(optional_inputs, "model_cache_dir", "tracking", "recipe", default="") or ""),
        "preprocess_mode": str(_param(optional_inputs, "preprocess_mode", "preprocess", "recipe", default="cot") or "cot"),
        "audio_prompt_modes": _split_list(_param(optional_inputs, "audio_prompt_modes", "preprocess", "recipe", default="dual, inst, vocal, mixture")),
        "audio_prompt_path": str(_param(optional_inputs, "audio_prompt_path", "preprocess", "recipe", default="") or ""),
        "prompt_start_time": float(_param(optional_inputs, "prompt_start_time", "preprocess", "recipe", default=0.0)),
        "prompt_end_time": float(_param(optional_inputs, "prompt_end_time", "preprocess", "recipe", default=30.0)),
        "workers": int(_param(optional_inputs, "workers", "preprocess", "recipe", default=4)),
        "partitions": int(_param(optional_inputs, "partitions", "preprocess", "recipe", default=1)),
        "split_sentences": bool(_param(optional_inputs, "split_sentences", "preprocess", "recipe", default=False)),
        "keep_newlines": bool(_param(optional_inputs, "keep_newlines", "preprocess", "recipe", default=False)),
        "append_eod": bool(_param(optional_inputs, "append_eod", "preprocess", "recipe", default=True)),
        "instruction": str(
            _param(
                optional_inputs,
                "instruction",
                "preprocess",
                "recipe",
                default="Generate music from the given lyrics segment by segment.",
            )
            or "Generate music from the given lyrics segment by segment."
        ),
        "instruction_dropout_rate": float(_param(optional_inputs, "instruction_dropout_rate", "preprocess", "recipe", default=0.0)),
        "order": str(_param(optional_inputs, "order", "preprocess", "recipe", default="textfirst") or "textfirst"),
        "use_token_level_interleave": bool(_param(optional_inputs, "use_token_level_interleave", "preprocess", "recipe", default=True)),
        "keep_sequential_samples": bool(_param(optional_inputs, "keep_sequential_samples", "preprocess", "recipe", default=True)),
        "audio_prompt_len": int(_param(optional_inputs, "audio_prompt_len", "preprocess", "recipe", default=30)),
        "min_icl_song_duration_sec": float(_param(optional_inputs, "min_icl_song_duration_sec", "preprocess", "recipe", default=40.0)),
        "data_split": str(_param(optional_inputs, "data_split", "data", "recipe", default="900,50,50") or "900,50,50"),
        "sequence_length": int(_param(optional_inputs, "sequence_length", "data", "recipe", default=8192)),
        "train_iters": int(_param(optional_inputs, "train_iters", "data", "recipe", default=150)),
        "reset_position_ids": bool(_param(optional_inputs, "reset_position_ids", "data", "recipe", default=False)),
        "reset_attention_mask": bool(_param(optional_inputs, "reset_attention_mask", "data", "recipe", default=False)),
        "eod_mask_loss": bool(_param(optional_inputs, "eod_mask_loss", "data", "recipe", default=False)),
        "enable_shuffle": bool(_param(optional_inputs, "enable_shuffle", "data", "recipe", default=False)),
        "id_columns": _split_list(_param(optional_inputs, "id_columns", "schema", "recipe", default="id")),
        "codec_columns": _split_list(_param(optional_inputs, "codec_columns", "schema", "recipe", default="yue_codec_path, codec_path")),
        "vocals_codec_columns": _split_list(
            _param(optional_inputs, "vocals_codec_columns", "schema", "recipe", default="yue_vocals_codec_path, vocals_codec_path")
        ),
        "instrumental_codec_columns": _split_list(
            _param(
                optional_inputs,
                "instrumental_codec_columns",
                "schema",
                "recipe",
                default="yue_instrumental_codec_path, instrumental_codec_path",
            )
        ),
        "duration_columns": _split_list(
            _param(optional_inputs, "duration_columns", "schema", "recipe", default="yue_audio_length_sec, audio_length_in_sec, duration_sec")
        ),
        "msa_json_columns": _split_list(_param(optional_inputs, "msa_json_columns", "schema", "recipe", default="yue_msa_json")),
        "msa_path_columns": _split_list(_param(optional_inputs, "msa_path_columns", "schema", "recipe", default="yue_msa_path")),
        "segmented_lyrics_json_columns": _split_list(
            _param(optional_inputs, "segmented_lyrics_json_columns", "schema", "recipe", default="yue_segmented_lyrics_json")
        ),
        "segmented_lyrics_path_columns": _split_list(
            _param(optional_inputs, "segmented_lyrics_path_columns", "schema", "recipe", default="yue_segmented_lyrics_path")
        ),
        "genres_columns": _split_list(_param(optional_inputs, "genres_columns", "schema", "recipe", default="genres")),
        "tags_columns": _split_list(_param(optional_inputs, "tags_columns", "schema", "recipe", default="tags")),
        "language_columns": _split_list(_param(optional_inputs, "language_columns", "schema", "recipe", default="language")),
        "artist_columns": _split_list(_param(optional_inputs, "artist_columns", "schema", "recipe", default="artist")),
        "title_columns": _split_list(_param(optional_inputs, "title_columns", "schema", "recipe", default="title")),
        "caption_columns": _split_list(_param(optional_inputs, "caption_columns", "schema", "recipe", default="caption")),
        "use_wandb": bool(_param(optional_inputs, "use_wandb", "tracking", "recipe", default=False)),
        "wandb_project": str(_param(optional_inputs, "wandb_project", "tracking", "recipe", default="YuE-finetune") or "YuE-finetune"),
    }
