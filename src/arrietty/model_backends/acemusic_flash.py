from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.acemusic_flash import (
    ACEMUSIC_FLASH_DEFAULT_LM_BACKENDS,
    ACEMUSIC_FLASH_DIT_TIMESTEP_SAMPLINGS,
    ACEMUSIC_FLASH_TRAINING_TARGETS,
    PEFT_FIELDS, INFERENCE_FIELDS, OPTIONAL_FIELDS, EDIT_FIELDS, PREP_FIELDS, PREFERENCE_FIELDS,
)
from arrietty.graph_backend_helpers import params as _params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import (
    model_node_spec,
    policy_node_spec,
    runtime_node_spec,
    trainer_node_spec,
)
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "acemusic_flash"
GRAPH_NAME = "ACE Music V1 Flash"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.acemusic_flash", "train_acemusic_flash"),
    "generate": ("native", "arrietty.training.acemusic_flash", "generate_acemusic_flash"),
}
MODEL_NODE_TYPE = "model_acemusic_flash"
TRAINER_NODE_TYPE = "trainer_acemusic_flash"
RUNTIME_NODE_TYPE = "runtime_acemusic_flash"
POLICY_NODE_TYPE = "acemusic_flash_policy"
SAMPLER_NODE_TYPE = "acemusic_flash_sampler"
MULTILORA_NODE_TYPE = "acemusic_flash_multilora"
PEFT_NODE_TYPE = "acemusic_flash_peft"
EDIT_NODE_TYPE = "acemusic_flash_edit"
PREFERENCE_RL_NODE_TYPE = "acemusic_flash_preference_rl"
DATASET_PREP_NODE_TYPE = "acemusic_flash_dataset_prep"
OUTPUT_SUFFIX = "node-acemusic-flash"
CLIP_WINDOW_OVERRIDES = {"max_duration": 600}
GENERATION_PROMPT_OVERRIDES = {"style_prompt": "An instrumental electronic pop song", "lyrics": "[Instrumental]", "seed": -1, "duration_seconds": 10.0}
ADAPTER_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_OVERRIDES = {"rank": 32, "alpha": 64, "dropout": 0.05, "target_modules": list(ADAPTER_TARGETS)}
OPTIMIZER_OVERRIDES = {"learning_rate": 1.0e-5, "weight_decay": 0.01}
SCHEDULER_OVERRIDES = {"scheduler_type": "cosine", "warmup_steps": 100}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, POLICY_NODE_TYPE, PEFT_NODE_TYPE, SAMPLER_NODE_TYPE, MULTILORA_NODE_TYPE,
                   EDIT_NODE_TYPE, DATASET_PREP_NODE_TYPE, PREFERENCE_RL_NODE_TYPE, TRAINER_NODE_TYPE]
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}
READINESS = {
    "support": "implemented",
    "gated": False,
    "non_commercial": False,
    "note": (
        "Train LoRA adapters for the audio DiT, the BF16 language model, or both. "
        "Generate 48 kHz stereo audio with optional DiT and LM adapters. "
        "Quantized language models use nanovllm or vllm for inference."
    ),
    "terms": (
        "ACE Music v1 Flash Community License for the published weights: attribution and "
        "acceptable-use conditions apply, music-generation-as-a-service requires separate "
        "written permission, and annual revenue above USD 500,000 requires a written license. "
        "The upstream source code is Apache-2.0."
    ),
}


def _validate_config(config: Any) -> None:
    from arrietty.configs.acemusic_flash import validate_acemusic_flash_config

    validate_acemusic_flash_config(config)


CONFIG_VALIDATOR = _validate_config


def relocate_checkpoint_params(params: dict[str, Any], checkpoints_dir: Path) -> None:
    """Relocate managed ACE Music Flash asset fields on a model node."""
    from arrietty.assets.acemusic_flash import ACE_SPEC_ENCODER_V2_FILENAME, ACEMUSIC_FLASH_AUDIO_TOKENIZER_FILENAME

    variant = str(params.get("model_variant", "acemusic_flash_bf16") or "acemusic_flash_bf16")
    lm_names = {
        "acemusic_flash_bf16": "lm",
        "acemusic_flash_fp8": "lm-fp8",
        "acemusic_flash_int8": "lm-int8",
        "acemusic_flash_int4": "lm-int4",
    }
    root = checkpoints_dir / variant
    replacements = {
        "lm_dir": root / lm_names.get(variant, "lm"),
        "dit_dir": root / "dit",
        "decoder_dir": root / "decoder",
        "drafter_dir": root / "drafter",
    }
    managed_roots = {Path(params["checkpoints_dir"])} if params.get("checkpoints_dir") else set()
    for key, value in replacements.items():
        current = Path(params[key]) if params.get(key) else None
        if current and current.parts[-2:] == value.parts[-2:]:
            managed_roots.add(current.parent.parent)
    for key, filename in (("spec_encoder_path", ACE_SPEC_ENCODER_V2_FILENAME),
                          ("audio_tokenizer_path", ACEMUSIC_FLASH_AUDIO_TOKENIZER_FILENAME)):
        if key not in params:
            continue
        current = Path(params[key]) if params.get(key) else None
        # The graph runner may already have overwritten checkpoints_dir.
        if (current is None or current.parts[-3:] == ("checkpoints", "acemusic_flash", filename)
                or any(current == old / filename for old in managed_roots)):
            params[key] = str(checkpoints_dir / filename)
    for key, value in replacements.items():
        if key in params:
            params[key] = str(value)


def _peft_fields(schema=PEFT_FIELDS):
    kinds = {type(None): "path", bool: "boolean", int: "integer", float: "number", tuple: "string", str: "select"}
    for key, spec in schema.items():
        default = spec.default
        yield {
            "key": key, "kind": "string" if key == "blueprint_yaml" else kinds[type(default)], **spec.metadata,
            "default": ", ".join(default) if isinstance(default, tuple) else ("" if default is None else default),
        }


PREP_PORT = {"key": "acemusic_dataset_prep", "label": "ACE Music dataset preparation",
             "kind": "acemusic_dataset_prep", "required": False, "training_only": True,
             "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]}


PREFERENCE_PORT = {**PREP_PORT, "key": PREFERENCE_RL_NODE_TYPE, "kind": PREFERENCE_RL_NODE_TYPE,
                   "label": "ACE Music preference training", "backend": BACKEND}


INFERENCE_EXTRA_INPUTS = [
    {"key": key, "label": label, "kind": key, "required": False,
     "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [BACKEND]}
    for key, label in (("acemusic_sampler", "ACE Music sampler"), ("acemusic_multilora", "ACE Music Multi-LoRA"),
                       ("acemusic_edit", "ACE Music editing"))
]


def _option_policy(node_type, port, description, schema=None):
    multi = node_type == MULTILORA_NODE_TYPE
    fields = list(_peft_fields(schema or {k: f for k, f in INFERENCE_FIELDS.items() if k.startswith("multilora_") == multi}))
    if multi:
        from arrietty.configs.music_policies import MAX_MULTILORA_SLOTS

        for i in range(1, MAX_MULTILORA_SLOTS + 1):
            for key, label, default in (("adapter_path", "Adapter path", ""), ("lm_scale", "LM scale", 1.0),
                                        ("dit_scale", "DiT scale", 1.0), ("step_interval_start", "Start", 0.0),
                                        ("step_interval_end", "End", 1.0)):
                fields.append({"key": f"slot_{i}_{key}", "label": label, "section": f"Adapter {i}",
                               "kind": "path" if key == "adapter_path" else "number", "default": default,
                               **({"min": 0, "max": 1, "step": 0.05} if key.startswith("step_") else {})})
    return policy_node_spec(node_type=node_type, title=port["label"], description=description,
                            backend=BACKEND, role="conditioning_policy", canvas_key=node_type,
                            output_key=port["key"], output_label=port["label"], output_kind=port["kind"],
                            summary_fields=[fields[0]["key"]], fields=fields)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    checkpoints = Path(defaults["acemusic_flash_checkpoints"])
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="ACE Music V1 Flash Model",
            description="Flash language model, DiT, stereo decoder, spec encoder and optional audio tokenizer.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "acemusic_flash_bf16",
                    "options": ["acemusic_flash_bf16", "acemusic_flash_fp8", "acemusic_flash_int8", "acemusic_flash_int4"],
                },
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": str(checkpoints)},
                {"key": "lm_dir", "label": "Language Model", "kind": "path", "section": "Assets", "default": ""},
                {"key": "dit_dir", "label": "DiT", "kind": "path", "section": "Assets", "default": ""},
                {"key": "decoder_dir", "label": "Audio Decoder", "kind": "path", "section": "Assets", "default": ""},
                {"key": "drafter_dir", "label": "Drafter (optional)", "kind": "path", "section": "Assets", "default": ""},
                {"key": "spec_encoder_path", "label": "Spec Encoder V2", "kind": "path", "section": "Assets", "default": ""},
                {"key": "audio_tokenizer_path", "label": "Audio Tokenizer (opt-in)", "kind": "path", "section": "Assets", "default": ""},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="ACE Music Flash Runtime",
            description="Runtime settings for DiT and LM LoRA training and acemusic PyTorch generation.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=3, batch_size_default=1, grad_accum_default=4, auto_download_default=True),
        ),
        POLICY_NODE_TYPE: policy_node_spec(
            node_type=POLICY_NODE_TYPE,
            title="ACE Music Flash Policy",
            description="Map manifest columns, select DiT or LM training targets and configure generation adapters.",
            backend=BACKEND,
            role="conditioning_policy",
            canvas_key=POLICY_NODE_TYPE,
            output_key="acemusic_policy",
            output_label="ACE Music policy",
            output_kind="acemusic_policy",
            summary_fields=["training_target", "lm_backend", "dit_steps"],
            fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Dataset", "default": "lyrics"},
                {"key": "music_tokens_column", "label": "Music Tokens Column", "kind": "string", "section": "Dataset", "default": "music_tokens_path"},
                {"key": "training_target", "label": "Training Target", "kind": "select", "section": "Training", "default": "lm", "options": list(ACEMUSIC_FLASH_TRAINING_TARGETS)},
                {"key": "use_closed_loop_encoder", "label": "Closed-Loop Encoding", "kind": "boolean", "section": "Training", "default": True},
                {"key": "allow_non_commercial_tokenizer_download", "label": "Allow Non-Commercial Tokenizer Download", "kind": "boolean", "section": "Training", "default": False},
                {"key": "dit_timestep_sampling", "label": "DiT Timestep Sampling", "kind": "select", "section": "Training", "default": "logit_normal", "options": list(ACEMUSIC_FLASH_DIT_TIMESTEP_SAMPLINGS)},
                {"key": "dit_continuation_prob", "label": "DiT Continuation Probability", "kind": "number", "section": "Training", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
                {"key": "dit_max_audio_frames", "label": "DiT Max Audio Frames", "kind": "integer", "section": "Training", "default": 750, "min": 2, "max": 15000, "step": 2},
                {"key": "dit_cache_dir", "label": "DiT Cache Directory", "kind": "path", "section": "Training", "default": ""},
                {"key": "lm_use_loop", "label": "LM Loop", "kind": "boolean", "section": "Training", "default": True},
                {"key": "lm_mask_prompt_loss", "label": "Mask LM Prompt Loss", "kind": "boolean", "section": "Training", "default": True},
                {"key": "max_seq_length", "label": "Training Sequence", "kind": "integer", "section": "Training", "default": 512, "min": 2, "max": 24576, "step": 1},
                {"key": "lm_backend", "label": "LM Backend", "kind": "select", "section": "Generation", "default": "transformers", "options": ["transformers", "nanovllm", "vllm"]},
                {"key": "staged", "label": "Staged Execution", "kind": "boolean", "section": "Generation", "default": True},
                {"key": "whole_song", "label": "Whole-Song Render", "kind": "boolean", "section": "Generation", "default": False},
                {"key": "dit_steps", "label": "DiT Steps", "kind": "integer", "section": "Generation", "default": 15, "min": 1, "max": 100, "step": 1},
                {"key": "cfg_scale", "label": "DiT Guidance", "kind": "number", "section": "Generation", "default": 1.0, "min": 1.0, "max": 15.0, "step": 0.1},
                {"key": "abc_mode", "label": "Generate ABC Score", "kind": "boolean", "section": "Generation", "default": False},
                {"key": "score_path", "label": "ABC Score File", "kind": "path", "section": "Generation", "default": ""},
                {"key": "dit_adapter_path", "label": "DiT Adapter", "kind": "path", "section": "Generation", "default": ""},
            ],
        ),
        SAMPLER_NODE_TYPE: _option_policy(SAMPLER_NODE_TYPE, INFERENCE_EXTRA_INPUTS[0],
                                             "Choose the flow solver, guidance interval and music decoding controls."),
        MULTILORA_NODE_TYPE: _option_policy(MULTILORA_NODE_TYPE, INFERENCE_EXTRA_INPUTS[1],
                                               "Mix up to four adapters with separate language and audio scales."),
        EDIT_NODE_TYPE: _option_policy(EDIT_NODE_TYPE, INFERENCE_EXTRA_INPUTS[2],
            "Extend, repaint or cover a source recording with optional YAML or ABC conditioning.", EDIT_FIELDS),
        PREFERENCE_RL_NODE_TYPE: _option_policy(PREFERENCE_RL_NODE_TYPE, PREFERENCE_PORT,
            "Train on Studio review decisions, ranked audio candidates or both.", PREFERENCE_FIELDS),
        DATASET_PREP_NODE_TYPE: _option_policy(DATASET_PREP_NODE_TYPE, PREP_PORT,
            "Normalize and label audio, then write beat-aligned training chunks and a manifest.", PREP_FIELDS),
        PEFT_NODE_TYPE: policy_node_spec(
            node_type=PEFT_NODE_TYPE,
            title="ACE Music Flash PEFT",
            description="Choose an adapter, memory controls, loss settings and training previews.",
            backend=BACKEND,
            role="conditioning_policy",
            canvas_key=PEFT_NODE_TYPE,
            output_key="acemusic_peft",
            output_label="ACE Music PEFT",
            output_kind="acemusic_peft",
            summary_fields=["adapter_type", "quantize_base", "optimizer_type"],
            fields=list(_peft_fields()),
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="ACE Music Flash Trainer",
            description="Fine-tune the Flash DiT on audio, the language model on prompts and music tokens, or both.",
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                PREP_PORT, PREFERENCE_PORT,
                {
                    "key": "acemusic_policy",
                    "label": "ACE Music policy",
                    "kind": "acemusic_policy",
                    "required": False,
                    "allowed_source_roles": ["conditioning_policy"],
                    "allowed_source_backends": [BACKEND],
                },
                {
                    "key": "acemusic_peft",
                    "label": "ACE Music PEFT",
                    "kind": "acemusic_peft",
                    "required": False,
                    "training_only": True,
                    "allowed_source_roles": ["conditioning_policy"],
                    "allowed_source_backends": [BACKEND],
                },
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions[POLICY_NODE_TYPE], "acemusic-policy")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "acemusic-policy", "source_port": "acemusic_policy", "target": "trainer", "target_port": "acemusic_policy"},
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(definitions[POLICY_NODE_TYPE], "acemusic-policy")]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "acemusic-policy", "source_port": "acemusic_policy", "target": "inference", "target_port": "acemusic_policy"},
    ]


def _optional_path(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    del output_dir
    model = _params(model_node)
    policy = _params(optional_inputs.get("acemusic_policy"))
    requested_lm_backend = str(policy.get("lm_backend", "transformers") or "transformers")
    variant = str(model.get("model_variant", "acemusic_flash_bf16") or "acemusic_flash_bf16")
    # The policy field's portable default is the BF16 baseline. Quantized
    # variants use the only upstream runtime that can read their checkpoint;
    # direct YAML validation still rejects an incompatible explicit choice.
    if requested_lm_backend == "transformers":
        requested_lm_backend = ACEMUSIC_FLASH_DEFAULT_LM_BACKENDS.get(variant, requested_lm_backend)
    payload[BACKEND] = {
        "lm_dir": _optional_path(model.get("lm_dir")),
        "dit_dir": _optional_path(model.get("dit_dir")),
        "decoder_dir": _optional_path(model.get("decoder_dir")),
        "drafter_dir": _optional_path(model.get("drafter_dir")),
        "spec_encoder_path": _optional_path(model.get("spec_encoder_path")),
        "audio_tokenizer_path": _optional_path(model.get("audio_tokenizer_path")),
        "music_tokens_column": policy.get("music_tokens_column") or "music_tokens_path",
        "training_target": policy.get("training_target", "lm"),
        "use_closed_loop_encoder": policy.get("use_closed_loop_encoder", True),
        "allow_non_commercial_tokenizer_download": policy.get("allow_non_commercial_tokenizer_download", False),
        "dit_timestep_sampling": policy.get("dit_timestep_sampling", "logit_normal"),
        "dit_continuation_prob": policy.get("dit_continuation_prob", 0.0),
        "dit_max_audio_frames": policy.get("dit_max_audio_frames", 750),
        "dit_cache_dir": _optional_path(policy.get("dit_cache_dir")),
        "lm_use_loop": policy.get("lm_use_loop", True),
        "lm_mask_prompt_loss": policy.get("lm_mask_prompt_loss", True),
        "dit_adapter_path": _optional_path(policy.get("dit_adapter_path")),
        "caption_column": str(policy.get("caption_column", "caption") or "caption"),
        "lyrics_column": str(policy.get("lyrics_column", "lyrics") or "lyrics"),
        "max_seq_length": int(policy.get("max_seq_length", 512)),
        "lm_backend": requested_lm_backend,
        "staged": policy.get("staged", True),
        "whole_song": policy.get("whole_song", False),
        "dit_steps": policy.get("dit_steps", 15),
        "cfg_scale": float(policy.get("cfg_scale", 1.0)),
        "abc_mode": policy.get("abc_mode", False),
        "score_path": _optional_path(policy.get("score_path")),
    }
    if optional_inputs.get("acemusic_peft") is not None:
        params = _params(optional_inputs["acemusic_peft"])
        for field in _peft_fields():
            key = field["key"]
            value = params.get(key, field["default"])
            if key == "exclude_patterns" and isinstance(value, str):
                value = [item.strip() for item in value.split(",") if item.strip()]
            if key not in OPTIONAL_FIELDS or value != field["default"]:
                payload[BACKEND][key] = value
    for port in [*INFERENCE_EXTRA_INPUTS, PREP_PORT, PREFERENCE_PORT]:
        params = _params(optional_inputs.get(port["key"]))
        schema = {"acemusic_edit": EDIT_FIELDS, "acemusic_dataset_prep": PREP_FIELDS,
                  PREFERENCE_RL_NODE_TYPE: PREFERENCE_FIELDS}.get(port["key"], INFERENCE_FIELDS)
        for key, spec in schema.items():
            value = params.get(key, spec.default)
            if key in ("reward_components", "eval_reward_components") and isinstance(value, str):
                value = tuple(item.strip() for item in value.split(",") if item.strip())
            if value != spec.default and value != "":
                payload[BACKEND][key] = value
    params = _params(optional_inputs.get("acemusic_multilora"))
    from arrietty.configs.music_policies import MAX_MULTILORA_SLOTS

    slots = []
    for i in range(1, MAX_MULTILORA_SLOTS + 1):
        prefix = f"slot_{i}_"
        if _optional_path(params.get(prefix + "adapter_path")):
            slots.append({k.removeprefix(prefix): v for k, v in params.items() if k.startswith(prefix)})
    if slots:
        payload[BACKEND]["multilora_slots"] = slots
