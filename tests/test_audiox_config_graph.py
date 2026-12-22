from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph


def _node(graph: dict, name: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == name)


def test_audiox_training_graph_compiles_and_roundtrips(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "audiox")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.backend == "audiox"
    assert config.trainer.model_variant == "audiox-base"
    assert config.trainer.vendor_repo is None
    assert config.trainer.auto_download_checkpoints is True
    assert tuple(config.lora.target_modules) == ("self_attn.to_qkv",)
    assert RunConfig.from_dict(config.to_dict(), base_dir=tmp_path).to_dict() == config.to_dict()


def test_audiox_inference_graph_compiles_and_rejects_unimplemented_modes(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "audiox")
    _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.run_mode == "generate"
    assert config.audiox.steps == 250
    _node(graph, "prompt")["params"]["video_path"] = "video.mp4"
    with pytest.raises(ConfigError, match="text-only"):
        compile_graph_spec(graph, project_root=tmp_path)


def test_audiox_validates_variant_and_optimization_modes(tmp_path: Path) -> None:
    payload = compile_graph_spec(_template_graph(tmp_path, "audiox"), project_root=tmp_path).config.to_dict()
    payload["trainer"]["model_variant"] = "audiox-maf"
    with pytest.raises(ConfigError, match="audiox-base"):
        RunConfig.from_dict(payload, base_dir=tmp_path)
    payload["trainer"]["model_variant"] = "audiox-base"
    payload["trainer"].update(block_swap_count=4, gradient_checkpointing=True, quantization_mode="convrot8")
    trainer = RunConfig.from_dict(payload, base_dir=tmp_path).trainer
    assert trainer.block_swap_count == 4
    assert trainer.gradient_checkpointing
    assert trainer.quantization_mode == "convrot8"
    payload["trainer"]["phase_offload_mode"] = "cpu"
    with pytest.raises(ConfigError, match="low-memory"):
        RunConfig.from_dict(payload, base_dir=tmp_path)
