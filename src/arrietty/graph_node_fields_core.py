from __future__ import annotations

from typing import Any


def loop_common_fields(*, epochs_default: int, batch_size_default: int, grad_accum_default: int) -> list[dict[str, Any]]:
    return [
        {"key": "batch_size", "label": "Batch Size", "kind": "number", "section": "Loop", "default": batch_size_default, "min": 1, "step": 1},
        {"key": "gradient_accumulation", "label": "Grad Accumulation", "kind": "number", "section": "Loop", "default": grad_accum_default, "min": 1, "step": 1},
        {"key": "epochs", "label": "Epochs", "kind": "number", "section": "Loop", "default": epochs_default, "min": 1, "step": 1},
        {"key": "max_grad_norm", "label": "Max Grad Norm", "kind": "number", "section": "Loop", "default": 1.0, "min": 0, "step": 0.1},
        {"key": "num_workers", "label": "Workers", "kind": "number", "section": "Loop", "default": 0, "min": 0, "step": 1},
    ]


def runtime_common_fields(*, auto_download_default: bool = True) -> list[dict[str, Any]]:
    return [
        {"key": "device", "label": "Device", "kind": "string", "section": "Runtime", "default": "cuda"},
        {"key": "precision", "label": "Precision", "kind": "select", "section": "Runtime", "default": "bf16", "options": ["bf16", "fp16", "fp32"]},
        {"key": "auto_download_checkpoints", "label": "Auto Download", "kind": "boolean", "section": "Runtime", "default": auto_download_default, "help": "Download missing model assets before launch when the backend supports managed checkpoints."},
    ]


def acestep_runtime_fields() -> list[dict[str, Any]]:
    return runtime_profile_fields(
        epochs_default=100,
        batch_size_default=1,
        grad_accum_default=4,
    )


def memory_policy_fields() -> list[dict[str, Any]]:
    return [
        {"key": "gradient_checkpointing", "label": "Grad Checkpointing", "kind": "boolean", "section": "Memory", "default": True},
        {"key": "offload_encoder", "label": "Offload Encoder", "kind": "boolean", "section": "Memory", "default": False},
    ]


def trainer_fields(
    *,
    epochs_default: int,
    batch_size_default: int,
    grad_accum_default: int,
    include_memory: bool = False,
    auto_download_default: bool = True,
) -> list[dict[str, Any]]:
    fields = runtime_common_fields(auto_download_default=auto_download_default) + loop_common_fields(
        epochs_default=epochs_default,
        batch_size_default=batch_size_default,
        grad_accum_default=grad_accum_default,
    )
    if include_memory:
        fields.extend(memory_policy_fields())
    return fields


def runtime_profile_fields(
    *,
    epochs_default: int,
    batch_size_default: int,
    grad_accum_default: int,
    include_memory: bool = True,
    auto_download_default: bool = True,
) -> list[dict[str, Any]]:
    fields = runtime_common_fields(auto_download_default=auto_download_default) + loop_common_fields(
        epochs_default=epochs_default,
        batch_size_default=batch_size_default,
        grad_accum_default=grad_accum_default,
    )
    if include_memory:
        fields.extend(memory_policy_fields())
    return fields


def adapter_targeting_fields(default_targets: str) -> list[dict[str, Any]]:
    return [
        {"key": "target_modules", "label": "Target Modules", "kind": "multiline", "section": "LoRA", "default": default_targets, "help": "Comma- or newline-separated module names. Keep the backend template defaults unless its architecture requires different targets."},
        {"key": "attention_type", "label": "Attention", "kind": "select", "section": "LoRA", "default": "both", "options": ["self", "cross", "both"]},
        {"key": "bias", "label": "Bias", "kind": "select", "section": "LoRA", "default": "none", "options": ["none", "all", "lora_only"]},
    ]


def logging_fields() -> list[dict[str, Any]]:
    return [
        {"key": "log_level", "label": "Log Level", "kind": "select", "section": "Logging", "default": "info", "options": ["debug", "info", "warning"]},
        {"key": "scalar_every", "label": "Log Every", "kind": "number", "section": "Logging", "default": 10, "min": 1, "step": 1},
        {"key": "log_heavy_every", "label": "Heavy Log Every", "kind": "number", "section": "Logging", "default": 50, "min": 1, "step": 1},
        {"key": "capture_system_stats", "label": "System Stats", "kind": "boolean", "section": "Logging", "default": True},
    ]


def checkpoint_fields() -> list[dict[str, Any]]:
    return [
        {"key": "save_every", "label": "Save Every", "kind": "number", "section": "Persistence", "default": 10, "min": 0, "step": 1, "help": "Backend checkpoint cadence. Zero disables periodic checkpoints where supported."},
        {"key": "resume_from", "label": "Resume From", "kind": "path", "section": "Persistence", "default": ""},
        {"key": "resume_mode", "label": "Resume Mode", "kind": "select", "section": "Persistence", "default": "native", "options": ["native", "weights", "full"], "help": "Native uses the backend's current loader. Explicit weights/full currently require Heartlib and Resume From."},
    ]


def sample_output_fields() -> list[dict[str, Any]]:
    return [
        {
            "key": "sample_every_n_epochs",
            "label": "Sample Cadence (epochs)",
            "kind": "number",
            "section": "Sampling",
            "default": 0,
            "help": "Backends with checkpoint sampling use this epoch cadence; other backends generate from the final adapter.",
            "min": 0,
            "step": 1,
        },
        {"key": "sample_subdir", "label": "Sample Subdir", "kind": "string", "section": "Sampling", "default": "samples"},
    ]


def acestep_recipe_fields() -> list[dict[str, Any]]:
    return [
        {"key": "cfg_ratio", "label": "CFG Ratio", "kind": "number", "section": "Recipe", "default": 0.15},
        {"key": "dataset_json", "label": "Dataset JSON Override", "kind": "path", "section": "Recipe", "default": ""},
    ]


def acestep_timestep_fields() -> list[dict[str, Any]]:
    return [
        {"key": "shift", "label": "Shift", "kind": "number", "section": "Timestep", "default": 3.0},
        {"key": "num_inference_steps", "label": "Inference Steps", "kind": "number", "section": "Timestep", "default": 8},
    ]
