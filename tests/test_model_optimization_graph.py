from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from arrietty.config import ConfigError, RunConfig
from arrietty.config_training import TrainerConfig
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph


def node(graph: dict, node_id: str) -> dict:
    return next(item for item in graph["nodes"] if item["id"] == node_id)


def test_catalog_exposes_opt_in_memory_controls_and_nf4(project_root: Path) -> None:
    definitions = _node_type_map(project_root)
    fields = {field["key"]: field for field in definitions["model_optimization"]["fields"]}
    for key in ("gradient_checkpointing", "offload_encoder"):
        assert fields[key]["section"] == "Memory"
        assert fields[key]["default"] is False
    assert "nf4" in fields["quantization_mode"]["options"]
    legacy = {field["key"]: field for field in definitions["frozen_model_quantization"]["fields"]}
    assert "nf4" in legacy["mode"]["options"]


def test_graph_memory_controls_or_with_legacy_runtime_flags(project_root: Path) -> None:
    graph = _template_graph(project_root, "diffrhythm")
    runtime = node(graph, "runtime")["params"]
    optimization = node(graph, "model-optimization")["params"]
    runtime.update(gradient_checkpointing=False, offload_encoder=False)
    optimization.update(gradient_checkpointing=True, offload_encoder=True, fail_if_unsupported=False)
    result = compile_graph_spec(graph, project_root=project_root)
    compiled = result.config.trainer
    assert compiled.gradient_checkpointing and compiled.offload_encoder
    assert compiled.gradient_checkpointing_fail_if_unsupported is False
    assert compiled.offload_encoder_fail_if_unsupported is False
    reloaded = RunConfig.from_dict(yaml.safe_load(result.yaml_text), base_dir=project_root).trainer
    assert reloaded.gradient_checkpointing and reloaded.offload_encoder
    assert not reloaded.gradient_checkpointing_fail_if_unsupported
    assert not reloaded.offload_encoder_fail_if_unsupported

    optimization.update(gradient_checkpointing=False, offload_encoder=False)
    runtime.update(gradient_checkpointing=True, offload_encoder=True)
    compiled = compile_graph_spec(graph, project_root=project_root).config.trainer
    assert compiled.gradient_checkpointing and compiled.offload_encoder
    assert compiled.gradient_checkpointing_fail_if_unsupported is True
    assert compiled.offload_encoder_fail_if_unsupported is True


def test_nf4_compiles_from_current_and_legacy_nodes(project_root: Path) -> None:
    graph = _template_graph(project_root, "diffrhythm")
    node(graph, "model-optimization")["params"]["quantization_mode"] = "nf4"
    assert compile_graph_spec(graph, project_root=project_root).config.trainer.quantization_mode == "nf4"

    graph["nodes"] = [item for item in graph["nodes"] if item["id"] != "model-optimization"]
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] != "model-optimization"]
    graph["nodes"].append({
        "id": "legacy-quantization", "type": "frozen_model_quantization",
        "params": {"mode": "nf4", "frozen_only": True, "fail_if_unsupported": True},
        "position": {"x": 0, "y": 0},
    })
    graph["edges"].append({
        "source": "legacy-quantization", "source_port": "quantization",
        "target": "trainer", "target_port": "quantization",
    })
    assert compile_graph_spec(graph, project_root=project_root).config.trainer.quantization_mode == "nf4"


@pytest.mark.parametrize("field", ["gradient_checkpointing", "offload_encoder"])
def test_graph_rejects_strict_unsupported_memory_request(project_root: Path, field: str) -> None:
    graph = _template_graph(project_root, "fluidsynth")
    node(graph, "model-optimization")["params"][field] = True
    with pytest.raises(ConfigError, match="does not implement"):
        compile_graph_spec(graph, project_root=project_root)


def test_non_strict_unsupported_options_are_skipped_with_diagnostics(project_root: Path) -> None:
    graph = _template_graph(project_root, "fluidsynth")
    node(graph, "model-optimization")["params"].update(
        gradient_checkpointing=True, offload_encoder=True, quantization_mode="nf4",
        phase_offload_mode="cpu", block_swap_count=2, fail_if_unsupported=False,
    )
    with pytest.warns(UserWarning) as warnings:
        compiled = compile_graph_spec(graph, project_root=project_root)
    assert len(warnings) == 5
    trainer = compiled.config.trainer
    assert not trainer.gradient_checkpointing and not trainer.offload_encoder
    assert trainer.quantization_mode == trainer.phase_offload_mode == "none"
    assert trainer.block_swap_count == 0
    diagnostics = [item for item in compiled.diagnostics if item["code"] == "optimization_unsupported_skipped"]
    assert len(diagnostics) == 5
    assert all(item["severity"] == "warning" and item["node_id"] == "model-optimization" for item in diagnostics)


def test_non_strict_does_not_hide_invalid_quantization_configuration(project_root: Path) -> None:
    graph = _template_graph(project_root, "audiox")
    node(graph, "model-optimization")["params"].update(
        quantization_mode="nf4", quantize_frozen_only=False, fail_if_unsupported=False,
    )
    with pytest.raises(ConfigError):
        compile_graph_spec(graph, project_root=project_root)


def test_caption_cpu_engine_checks_explicit_checkpointing(project_root: Path) -> None:
    graph = _template_graph(project_root, "blap")
    optimization = node(graph, "model-optimization")["params"]
    assert compile_graph_spec(graph, project_root=project_root).config.trainer.gradient_checkpointing is False
    optimization["gradient_checkpointing"] = True
    with pytest.raises(ConfigError, match="CPU engine does not support gradient checkpointing"):
        compile_graph_spec(graph, project_root=project_root)
    optimization["fail_if_unsupported"] = False
    with pytest.warns(UserWarning, match="CPU engine"):
        compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.trainer.gradient_checkpointing is False
    assert any(item["code"] == "optimization_unsupported_skipped" for item in compiled.diagnostics)


def test_legacy_block_policy_and_explicit_override(project_root: Path) -> None:
    base = {"checkpoints_dir": "checkpoints", "phase_offload_fail_if_unsupported": False}
    trainer = TrainerConfig.from_dict(base, base_dir=project_root)
    assert trainer.block_swap_fail_if_unsupported is False
    trainer = TrainerConfig.from_dict({**base, "block_swap_fail_if_unsupported": True}, base_dir=project_root)
    assert trainer.block_swap_fail_if_unsupported is True
    assert TrainerConfig.from_dict({"checkpoints_dir": "checkpoints"}, base_dir=project_root).block_swap_fail_if_unsupported


@pytest.mark.parametrize("backend", [
    "blap", "music_flamingo", "diffrhythm", "fluxmusic", "audiogen", "jasco", "magnet", "musicgen_style",
])
def test_legacy_ignored_checkpointing_defaults_to_off_but_honors_explicit_values(
    project_root: Path, backend: str,
) -> None:
    payload = {"backend": backend, "checkpoints_dir": "checkpoints"}
    assert not TrainerConfig.from_dict(payload, base_dir=project_root).gradient_checkpointing
    assert TrainerConfig.from_dict({**payload, "gradient_checkpointing": True}, base_dir=project_root).gradient_checkpointing
    assert not TrainerConfig.from_dict({**payload, "gradient_checkpointing": False}, base_dir=project_root).gradient_checkpointing


@pytest.mark.parametrize("backend", ["musicgen", "mustango", "audioldm", "audioldm2", "tango", "tango2"])
def test_existing_checkpointing_defaults_remain_enabled(project_root: Path, backend: str) -> None:
    assert TrainerConfig.from_dict({"backend": backend, "checkpoints_dir": "checkpoints"}, base_dir=project_root).gradient_checkpointing


@pytest.mark.parametrize("backend", ["diffrhythm", "audiogen", "jasco", "magnet", "musicgen_style"])
def test_new_runtime_template_defaults_to_no_checkpointing(project_root: Path, backend: str) -> None:
    graph = _template_graph(project_root, backend)
    runtime = node(graph, "runtime")["params"]
    assert runtime["gradient_checkpointing"] is False
    assert not compile_graph_spec(graph, project_root=project_root).config.trainer.gradient_checkpointing
    runtime["gradient_checkpointing"] = True
    assert compile_graph_spec(graph, project_root=project_root).config.trainer.gradient_checkpointing


def test_inference_training_only_option_fails_or_warns(project_root: Path) -> None:
    graph = _inference_template_graph(project_root, "yue2")
    node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(project_root / "output" / "adapter")
    optimization = node(graph, "model-optimization")
    assert {"gradient_checkpointing", "offload_encoder"} <= set(optimization["hidden_fields"])
    optimization["params"]["gradient_checkpointing"] = True
    with pytest.raises(ConfigError, match="gradient checkpointing for generate"):
        compile_graph_spec(graph, project_root=project_root)
    optimization["params"]["fail_if_unsupported"] = False
    with pytest.warns(UserWarning, match="gradient checkpointing"):
        compiled = compile_graph_spec(graph, project_root=project_root)
    assert not compiled.config.trainer.gradient_checkpointing
    assert any(item["code"] == "optimization_unsupported_skipped" for item in compiled.diagnostics)


@pytest.mark.parametrize("backend", ["diffrhythm", "fluxmusic"])
def test_inference_encoder_offload_is_exposed_and_compiles(project_root: Path, backend: str) -> None:
    graph = _inference_template_graph(project_root, backend)
    node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(project_root / "output" / "adapter")
    optimization = node(graph, "model-optimization")
    assert "offload_encoder" not in optimization.get("hidden_fields", [])
    optimization["params"]["offload_encoder"] = True
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.trainer.offload_encoder is True


def test_inference_encoder_offload_fails_or_warns_when_unsupported(project_root: Path) -> None:
    graph = _inference_template_graph(project_root, "yue2")
    node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(project_root / "output" / "adapter")
    optimization = node(graph, "model-optimization")["params"]
    optimization["offload_encoder"] = True
    with pytest.raises(ConfigError, match="encoder offload for generate"):
        compile_graph_spec(graph, project_root=project_root)
    optimization["fail_if_unsupported"] = False
    with pytest.warns(UserWarning, match="encoder offload"):
        compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.trainer.offload_encoder is False
    assert any(item["code"] == "optimization_unsupported_skipped" for item in compiled.diagnostics)
