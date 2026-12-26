"""Canvas positions for every node type.

Per-backend nodes are placed by PREFIX rather than by name. Enumerating the
backends here would mean editing this file for every new one, and the positions
are identical within a prefix anyway - the name carries no information.

The rule lives in `__missing__` and `get`, so an explicit entry always wins: a
backend that wants a different spot simply declares one, and the rest that do
not need no entry at all. Deriving this from the backend registry instead would
close an import cycle - the registry imports the backend modules, which import
`node_specs`, which imports this module.
"""

from typing import Any

# Prefix -> position for any per-backend node type that has no explicit entry.
BACKEND_NODE_PREFIXES: dict[str, dict[str, int]] = {
    "model_": {"x": 320, "y": 340},
    "assets_": {"x": 620, "y": 340},
    "runtime_": {"x": 920, "y": 340},
    "trainer_": {"x": 1780, "y": 430},
    "inference_": {"x": 1240, "y": 430},
}

# Where a backend's own policy nodes start when it declares no position.
POLICY_FALLBACK = {"x": 1180, "y": 80}


def _derive(node_type: str) -> dict[str, int] | None:
    for prefix, position in BACKEND_NODE_PREFIXES.items():
        if node_type.startswith(prefix) and len(node_type) > len(prefix):
            return dict(position)
    return None


class _NodePositions(dict):
    """A dict whose misses fall back to the prefix rule.

    `dict.get` does not consult `__missing__`, and callers use both forms, so both
    are overridden.
    """

    def __missing__(self, node_type: str) -> dict[str, int]:
        derived = _derive(node_type)
        if derived is None:
            raise KeyError(node_type)
        return derived

    def get(self, node_type: str, default: Any = None) -> Any:  # type: ignore[override]
        if super().__contains__(node_type):
            return super().__getitem__(node_type)
        derived = _derive(node_type)
        return derived if derived is not None else default


DEFAULT_NODE_POSITIONS = _NodePositions({
    "custom_nodes": {"x": -120, "y": 80},
    "hardware_guard": {"x": -120, "y": 260},
    "python_environment": {"x": -120, "y": 440},
    "weights_cache": {"x": -120, "y": 620},
    "seed_recipe": {"x": -120, "y": 800},
    "watch_folder": {"x": -120, "y": 980},
    "monitor_loudness": {"x": -120, "y": 1160},
    "dataset_source": {"x": 320, "y": 80},
    "dataset_filter": {"x": 560, "y": 80}, "captioner": {"x": 820, "y": 80},
    "caption_policy": {"x": 1080, "y": 80}, "audio_resample": {"x": 1340, "y": 80},
    "dataset_profile": {"x": 560, "y": -160}, "silence_trim": {"x": 1600, "y": 80},
    "dataset_validator": {"x": 820, "y": -160},
    "preprocess_materialize": {"x": 1860, "y": 80}, "clip_window": {"x": 2120, "y": 80},
    "lora_adapter": {"x": 640, "y": 580},
    "adapter_targeting": {"x": 920, "y": 580}, "optimizer": {"x": 640, "y": 760},
    "lr_scheduler": {"x": 920, "y": 760},
    "frozen_model_quantization": {"x": 1460, "y": 900},
    "model_optimization": {"x": 1460, "y": 900},
    "block_swap": {"x": 1460, "y": 1060},
    "precompute_cache": {"x": 1460, "y": 1060},
    "distributed_runtime": {"x": 1460, "y": 1220},
    "training_log": {"x": 920, "y": 960}, "checkpointing": {"x": 1200, "y": 960},
    "adapter_quality_gate": {"x": 2080, "y": 350},
    "output_target": {"x": 2360, "y": 350}, "sample_output": {"x": 2080, "y": 560},
    "acestep_recipe": {"x": 1320, "y": 220}, "songbloom_recipe": {"x": 1320, "y": 220},
    "yue_recipe": {"x": 1320, "y": 220}, "acestep_dataloader": {"x": 1180, "y": 80},
    "acestep_guidance": {"x": 1180, "y": 180}, "acestep_timestep": {"x": 1460, "y": 180},
    **{name: {"x": 1180, "y": y} for name, y in (
        ("songbloom_prompt", 80), ("songbloom_lyrics", 190), ("songbloom_sketch", 300),
        ("songbloom_loss", 410), ("songbloom_condition_dropout", 520), ("songbloom_timestep", 630),
        ("songbloom_attribute_dropout", 740), ("yue_manifest_schema", 80), ("yue_mmap_prep", 240),
        ("yue_data_settings", 440), ("yue_tracking", 640), ("songgeneration_descriptions", 80),
        ("songgeneration_prompt_audio", 240), ("songgeneration_output_mode", 400),
        ("diffrhythm2_style_prompt", 80), ("diffrhythm2_sampler", 260), ("heartlib_tags", 80),
        ("heartlib_token_source", 260), ("heartlib_sampling", 440), ("shao_tags", 80), ("shao_sampling", 260),
        ("stable_audio3_prompt", 80), ("stable_audio3_lora", 240), ("stable_audio3_dataset", 420),
        ("funmusic_data", 80), ("muse_data", 80), ("muse_sampler", 260),
        ("musicgen_conditioning", 80), ("musicgen_sampling", 260),
        ("songgen_conditioning", 80), ("songgen_sampling", 300), ("openmusic_quality", 80), ("openmusic_sampling", 300),
        ("yue2_conditioning", 80), ("yue2_training", 260), ("yue2_adapter_pair", 440), ("yue2_sampling", 620),
        ("mustango_controls", 80), ("mustango_sampling", 300),
        ("fluxmusic_conditioning", 80), ("fluxmusic_sampling", 300),
        ("audioldm_conditioning", 80), ("audioldm_sampling", 300),
        ("audioldm2_conditioning", 80), ("audioldm2_sampling", 300),
        ("tango_conditioning", 80), ("tango_sampling", 300),
        ("tango2_conditioning", 80), ("tango2_sampling", 300),
        ("jasco_conditioning", 80), ("jasco_sampling", 300), ("magnet_conditioning", 80), ("magnet_sampling", 300),
        ("musicgen_style_conditioning", 80), ("musicgen_style_sampling", 300),
        ("diffrhythm_conditioning", 80), ("diffrhythm_sampling", 300),
        ("stable_audio_open_conditioning", 80), ("stable_audio_open_sampling", 300),
        ("musecontrol_conditions", 80), ("musecontrol_precompute", 260), ("musecontrol_sampling", 440),
        ("versband_stems", 80), ("versband_features", 240), ("versband_initialization", 400), ("versband_sampling", 620),
        ("notagen_abc_data", 80), ("notagen_sampling", 280), ("notagen_renderer", 480),
        ("midi_llm_data", 80), ("midi_llm_sampling", 280), ("midi_llm_renderer", 480),
        ("mupt_data", 80), ("mupt_sampling", 280), ("mupt_renderer", 480),
        ("musemorphose_data", 80), ("musemorphose_attributes", 260),
        ("musemorphose_objective", 440), ("musemorphose_renderer", 620),
        ("musicldm_conditioning", 80), ("musicldm_mixup", 260), ("musicldm_sampling", 440),
        ("minimax_music3_conditioning", 80), ("minimax_music3_training_target", 260), ("minimax_music3_rvq", 440),
    )},
    "adapter_source": {"x": 640, "y": 580},
    "generation_prompt": {"x": 920, "y": 580}, "evaluation_run": {"x": 1240, "y": 430},
    "sequential_inference_search": {"x": 920, "y": 820},
    "sample_plan": {"x": 2320, "y": 760}, "checkpoint_index": {"x": 2340, "y": 260},
    "metrics_timeline": {"x": 2620, "y": 260}, "cross_run_comparison": {"x": 2900, "y": 260},
    "evaluation_matrix": {"x": 2620, "y": 620},
    "evaluation_coverage_report": {"x": 2900, "y": 900},
    "audio_quality_gate": {"x": 2900, "y": 620},
    "epoch_sample_stack": {"x": 3180, "y": 620}, "adapter_package": {"x": 2620, "y": 80},
})
