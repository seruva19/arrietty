from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.config_lumina_t2music import ADAPTER_TARGETS, LATENT_CHANNELS, MEL_BINS, MEL_FRAMES, SAMPLE_RATE
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def test_training_graph_compiles_all_three_data_routes_and_roundtrips(tmp_path: Path) -> None:
    assert (SAMPLE_RATE, MEL_BINS, MEL_FRAMES, LATENT_CHANNELS) == (16_000, 80, 624, 20)
    for mode, column in (("audio", "audio_file"), ("mel", "mel_file"), ("latent", "latent_file")):
        graph = _template_graph(tmp_path, "lumina_t2music")
        _node(graph, "data")["params"].update(
            data_mode=mode, audio_column="audio_file", caption_column="text",
            mel_column="mel_file", latent_column="latent_file",
        )
        config = compile_graph_spec(graph, project_root=tmp_path).config
        section = config.lumina_t2music
        assert getattr(section, f"{mode}_column") == column
        assert config.trainer.backend == "lumina_t2music"
        assert config.trainer.model_variant == "lumina-t2music"
        assert tuple(config.lora.target_modules) == ADAPTER_TARGETS
        restored = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path)
        assert restored.to_dict() == config.to_dict()


def test_inference_graph_preserves_prompt_sampler_and_base_comparison(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "lumina_t2music")
    assert "data" not in {node["id"] for node in graph["nodes"]}
    _node(graph, "prompt")["params"].update(prompt="solo prepared piano", negative_prompt="speech", duration_seconds=12.5)
    _node(graph, "sampling")["params"].update(num_inference_steps=48, cfg_scale=5.5, solver="euler", seed=1234)
    _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    _node(graph, "inference")["params"]["compare_base"] = True
    config = compile_graph_spec(graph, project_root=tmp_path).config
    section = config.lumina_t2music
    assert config.run_mode == "generate"
    assert config.eval.compare_base is True
    assert (section.prompt, section.negative_prompt) == ("solo prepared piano", "speech")
    assert (section.duration_seconds, section.num_inference_steps, section.cfg_scale, section.seed) == (12.5, 48, 5.5, 1234)
    assert RunConfig.from_dict(config.to_dict(), base_dir=tmp_path).lumina_t2music == section


def test_base_only_inference_config_is_valid(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "lumina_t2music")
    _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = None
    _node(graph, "inference")["params"]["compare_base"] = False
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.eval.adapter_path is None


def test_invalid_solver_variant_and_adapter_targets_are_rejected(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "lumina_t2music")
    _node(graph, "sampling")["params"]["solver"] = "heun"
    with pytest.raises(ConfigError, match="solver"):
        compile_graph_spec(graph, project_root=tmp_path)

    payload = compile_graph_spec(_template_graph(tmp_path, "lumina_t2music"), project_root=tmp_path).config.to_dict()
    payload["trainer"]["model_variant"] = "other"
    with pytest.raises(ConfigError, match="variant"):
        RunConfig.from_dict(payload, base_dir=tmp_path)
    payload["trainer"]["model_variant"] = "lumina-t2music"
    payload["lora"]["target_modules"] = "wq,wk"
    with pytest.raises(ConfigError, match="target_modules"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_runtime_contract_uses_confirmed_native_entrypoints() -> None:
    from arrietty.model_backends.lumina_t2music import RUNTIME_CONTRACT

    assert RUNTIME_CONTRACT == {
        "train": ("native", "arrietty.training.lumina_t2music", "train_lumina_t2music"),
        "generate": ("native", "arrietty.training.lumina_t2music", "generate_lumina_t2music"),
    }


def test_phase_cpu_offload_roundtrips_for_train_and_generate(tmp_path: Path) -> None:
    from arrietty.training.optimization_capabilities import supports_phase_cpu_offload

    for mode, graph in (
        ("train", _template_graph(tmp_path, "lumina_t2music")),
        ("generate", _inference_template_graph(tmp_path, "lumina_t2music")),
    ):
        assert supports_phase_cpu_offload("lumina_t2music", mode)
        payload = compile_graph_spec(graph, project_root=tmp_path).config.to_dict()
        payload["trainer"]["phase_offload_mode"] = "cpu"
        restored = RunConfig.from_dict(payload, base_dir=tmp_path)
        assert restored.trainer.phase_offload_mode == "cpu"
        assert restored.run_mode == mode


def test_generic_block_swap_node_compiles_for_training_only(tmp_path: Path) -> None:
    training = _template_graph(tmp_path, "lumina_t2music")
    _node(training, "model-optimization")["params"].update(
        {"phase_offload_mode": "cpu", "block_swap_count": 8}
    )
    config = compile_graph_spec(training, project_root=tmp_path).config
    assert config.trainer.phase_offload_mode == "cpu"
    assert config.trainer.block_swap_count == 8

    inference = _inference_template_graph(tmp_path, "lumina_t2music")
    _node(inference, "model-optimization")["params"]["block_swap_count"] = 8
    with pytest.raises(ConfigError, match="does not implement transformer block swapping for generate runs"):
        compile_graph_spec(inference, project_root=tmp_path)
