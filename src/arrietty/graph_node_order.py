from __future__ import annotations

from arrietty.graph_execution import AUDIO_UTILITY_TYPES
from arrietty.model_backends.registry import iter_backend_modules


SHARED_NODE_TYPE_ORDER = [
    "custom_nodes",
    "hardware_guard",
    "python_environment",
    "weights_cache",
    "seed_recipe",
    "watch_folder",
    "monitor_loudness",
    "dataset_source",
    "video_source",
    *AUDIO_UTILITY_TYPES,
    "song_regions_editor",
    "dataset_profile",
    "dataset_validator",
    "dataset_filter",
    "captioner",
    "caption_policy",
    "audio_resample",
    "silence_trim",
    "preprocess_materialize",
    "clip_window",
    "lora_adapter",
    "music_flow",
    "music_preparation",
    "multilora_stack",
    "reward_scorer",
    "preference_rl",
    "adapter_targeting",
    "optimizer",
    "lr_scheduler",
    "training_log",
    "checkpointing",
    "adapter_quality_gate",
    "output_target",
    "sample_output",
    "model_optimization",
    "block_swap",
    "frozen_model_quantization",
    "precompute_cache",
    "distributed_runtime",
    "training_preflight",
    "adapter_source",
    "generation_prompt",
    "evaluation_run",
    "sample_plan",
    "prompt_suite",
    "parameter_sweep",
    "sequential_inference_search",
    "checkpoint_index",
    "metrics_timeline",
    "cross_run_comparison",
    "training_monitor",
    "evaluation_matrix",
    "evaluation_coverage_report",
    "audio_quality_gate",
    "epoch_sample_stack",
    "adapter_package",
]


def node_type_order() -> list[str]:
    ordered = list(SHARED_NODE_TYPE_ORDER)
    for module in iter_backend_modules():
        ordered.append(f"assets_{module.BACKEND}")
        ordered.extend(getattr(module, "NODE_TYPE_ORDER", []))
        ordered.append(f"inference_{module.BACKEND}")
    return ordered
