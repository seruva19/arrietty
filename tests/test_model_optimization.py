from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import copy

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training.optimization_capabilities import optimization_capabilities
from arrietty.training.model_optimization import apply_model_optimization, phase_cpu_offload_enabled
from arrietty.training.block_swap import (
    BlockSwapPlan,
    TransformerBlockSwap,
    block_swap_requested,
    resolve_block_swap_plan,
)


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def test_runtime_contract_is_noop_by_default_and_delegates_int8(monkeypatch) -> None:
    config = SimpleNamespace(trainer=SimpleNamespace(quantization_mode="none", phase_offload_mode="none"))
    assert apply_model_optimization(object(), config, device="cpu", log_event=lambda *args: None) == 0
    assert not phase_cpu_offload_enabled(config)

    calls = []
    monkeypatch.setattr(
        "arrietty.training.frozen_quantization.quantize_frozen_linears",
        lambda model, cfg, **kwargs: calls.append((model, cfg, kwargs)) or 7,
    )
    model = object()
    config.trainer.quantization_mode = "int8"
    config.trainer.phase_offload_mode = "cpu"
    assert apply_model_optimization(model, config, device="cuda", log_event=lambda *args: None) == 7
    assert calls[0][0] is model and calls[0][2]["device"] == "cuda"
    assert phase_cpu_offload_enabled(config)


def test_model_optimization_defaults_are_noop_and_capability_gated(project_root: Path) -> None:
    graph = _template_graph(project_root, "yue2")
    optimization = _node(graph, "model-optimization")

    assert optimization["params"] == {
        "quantization_mode": "none",
        "quantize_frozen_only": True,
        "gradient_checkpointing": False,
        "offload_encoder": False,
        "phase_offload_mode": "none",
        "block_swap_count": 0,
        "block_swap_resident_blocks": -1,
        "block_swap_resident_fraction": 1.0,
        "block_swap_pin_memory": True,
        "block_swap_async_prefetch": True,
        "block_swap_ring_size": 2,
        "block_swap_stream_encoder": False,
        "fail_if_unsupported": True,
    }
    assert "offload_encoder" in optimization.get("hidden_fields", [])
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.trainer.quantization_mode == "none"
    assert config.trainer.phase_offload_mode == "none"

    capabilities = optimization_capabilities("yue2")
    assert capabilities.frozen_int8
    assert not capabilities.offload_encoder
    assert capabilities.phase_cpu_offload_modes == ("generate",)
    assert capabilities.transformer_block_swap_modes == ("train",)


def test_block_swap_plan_precedence_and_defaults() -> None:
    trainer = SimpleNamespace(
        block_swap_count=0,
        block_swap_resident_blocks=-1,
        block_swap_resident_fraction=1.0,
    )
    config = SimpleNamespace(trainer=trainer)
    assert not block_swap_requested(config)
    assert resolve_block_swap_plan(config, 8) == BlockSwapPlan(8, 8, ())

    trainer.block_swap_resident_fraction = 0.5
    assert block_swap_requested(config)
    assert resolve_block_swap_plan(config, 8) == BlockSwapPlan(8, 4, (4, 5, 6, 7))
    trainer.block_swap_resident_blocks = 3
    assert resolve_block_swap_plan(config, 8) == BlockSwapPlan(8, 3, (3, 4, 5, 6, 7))
    trainer.block_swap_count = 2
    assert resolve_block_swap_plan(config, 8) == BlockSwapPlan(8, 6, (6, 7))


def test_block_swap_cpu_reference_preserves_values_gradients_and_state_keys() -> None:
    torch.manual_seed(4)
    model = nn.Sequential(nn.Linear(3, 5), nn.GELU(), nn.Linear(5, 2))
    reference = copy.deepcopy(model)
    keys = tuple(model.state_dict())
    controller = TransformerBlockSwap(
        tuple(model),
        BlockSwapPlan(total_blocks=3, resident_blocks=1, swapped_indices=(1, 2)),
        device="cpu",
        pin_memory=False,
    )
    actual_input = torch.randn(4, 3, requires_grad=True)
    expected_input = actual_input.detach().clone().requires_grad_(True)
    actual = model(actual_input).square().mean()
    expected = reference(expected_input).square().mean()
    actual.backward()
    expected.backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)
    assert tuple(model.state_dict()) == keys
    assert getattr(model[2], "_arrietty_block_swapped") is True

    controller.close(restore_device="cpu")
    controller.close(restore_device="cpu")
    assert controller.closed
    assert not hasattr(model[2], "_arrietty_block_swapped")


def test_block_swap_backward_restores_forward_autocast() -> None:
    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    reference = copy.deepcopy(model)
    controller = TransformerBlockSwap(
        tuple(model),
        BlockSwapPlan(total_blocks=2, resident_blocks=1, swapped_indices=(1,)),
        device="cpu",
        pin_memory=False,
    )
    actual_input = torch.randn(2, 4, requires_grad=True)
    expected_input = actual_input.detach().clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model(actual_input).float().square().mean()
        expected = reference(expected_input).float().square().mean()
    actual.backward()
    expected.backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)
    controller.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_block_swap_cuda_matches_resident_reference() -> None:
    torch.manual_seed(9)
    model = nn.Sequential(nn.Linear(4, 6), nn.SiLU(), nn.Linear(6, 3)).cuda()
    reference = copy.deepcopy(model)
    controller = TransformerBlockSwap(
        tuple(model),
        BlockSwapPlan(total_blocks=3, resident_blocks=1, swapped_indices=(1, 2)),
        device="cuda",
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=1.0e-3)
    actual_input = torch.randn(2, 4, device="cuda", requires_grad=True)
    expected_input = actual_input.detach().clone().requires_grad_(True)
    actual = model(actual_input).sum()
    expected = reference(expected_input).sum()
    actual.backward()
    expected.backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad.to(parameter.grad.device))
    assert next(model[2].parameters()).device.type == "cpu"
    optimizer.step()
    expected_optimizer.step()
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.detach().cpu(), expected_parameter.detach().cpu())
    controller.close(restore_device="cuda")
    assert next(model[2].parameters()).device.type == "cuda"


def test_yue2_training_compiles_frozen_int8_but_rejects_generation_only_offload(project_root: Path) -> None:
    graph = _template_graph(project_root, "yue2")
    optimization = _node(graph, "model-optimization")
    optimization["params"]["quantization_mode"] = "int8"

    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.trainer.quantization_mode == "int8"
    assert config.trainer.quantize_frozen_only is True

    optimization["params"]["block_swap_resident_fraction"] = 0.5
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.trainer.block_swap_resident_fraction == 0.5

    optimization["params"]["phase_offload_mode"] = "cpu"
    with pytest.raises(ConfigError, match="does not implement phase CPU offload for train runs"):
        compile_graph_spec(graph, project_root=project_root)


def test_convrot8_is_independently_capability_gated_and_compiles(project_root: Path) -> None:
    graph = _template_graph(project_root, "yue2")
    _node(graph, "model-optimization")["params"]["quantization_mode"] = "convrot8"

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.trainer.quantization_mode == "convrot8"
    assert optimization_capabilities("yue2").frozen_convrot8 is True

    unsupported = _template_graph(project_root, "magenta_rt")
    _node(unsupported, "model-optimization")["params"]["quantization_mode"] = "convrot8"
    assert optimization_capabilities("magenta_rt").frozen_convrot8 is False
    with pytest.raises(ConfigError, match="does not implement frozen-weight"):
        compile_graph_spec(unsupported, project_root=project_root)

    musegran = _template_graph(project_root, "musegran")
    _node(musegran, "model-optimization")["params"]["quantization_mode"] = "convrot8"
    assert optimization_capabilities("musegran").frozen_convrot8 is True
    assert compile_graph_spec(musegran, project_root=project_root).config.trainer.quantization_mode == "convrot8"


def test_convrot8_config_requires_frozen_only(project_root: Path) -> None:
    graph = _template_graph(project_root, "yue2")
    optimization = _node(graph, "model-optimization")
    optimization["params"].update({"quantization_mode": "convrot8", "quantize_frozen_only": False})

    with pytest.raises(ConfigError, match="requires quantize_frozen_only=true"):
        compile_graph_spec(graph, project_root=project_root)


def test_yue2_inference_compiles_int8_and_cpu_phase_offload(project_root: Path) -> None:
    graph = _inference_template_graph(project_root, "yue2")
    checkpoint = _node(graph, "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(project_root / "output" / "adapter")
    optimization = _node(graph, "model-optimization")
    optimization["params"].update({"quantization_mode": "int8", "phase_offload_mode": "cpu"})

    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.run_mode == "generate"
    assert config.trainer.quantization_mode == "int8"
    assert config.trainer.phase_offload_mode == "cpu"

    optimization["params"]["block_swap_count"] = 1
    with pytest.raises(ConfigError, match="does not implement transformer block swapping for generate runs"):
        compile_graph_spec(graph, project_root=project_root)


def test_mulacover_inference_compiles_cpu_phases_and_full_block_swap(project_root: Path) -> None:
    graph = _inference_template_graph(project_root, "mulacover")
    _node(graph, "model-optimization")["params"].update(
        {"quantization_mode": "convrot8", "block_swap_count": 31}
    )
    _node(graph, "runtime")["params"].update(
        {"codec_device": "cpu", "qwen_device": "cpu", "transcriptor_device": "cpu"}
    )

    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.run_mode == "generate"
    assert config.eval.adapter_path is None
    assert config.trainer.quantization_mode == "convrot8"
    assert config.trainer.block_swap_count == 31
    assert config.mulacover.codec_device == "cpu"
    assert config.mulacover.qwen_device == "cpu"

    _node(graph, "checkpoint-stack")["params"]["selected_checkpoint_path"] = str(
        project_root / "output" / "adapter"
    )
    adapted = compile_graph_spec(graph, project_root=project_root).config
    assert adapted.eval.adapter_path == project_root / "output" / "adapter"


def test_legacy_quantization_node_still_compiles(project_root: Path) -> None:
    graph = _template_graph(project_root, "yue2")
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != "model-optimization"]
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] != "model-optimization"]
    graph["nodes"].append({
        "id": "legacy-quantization",
        "type": "frozen_model_quantization",
        "params": {"mode": "int8", "frozen_only": True, "fail_if_unsupported": True},
        "position": {"x": 1460, "y": 900},
    })
    graph["edges"].append({
        "source": "legacy-quantization",
        "source_port": "quantization",
        "target": "trainer",
        "target_port": "quantization",
    })

    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.trainer.quantization_mode == "int8"
    assert config.trainer.phase_offload_mode == "none"


def test_move_unswapped_to_device_succeeds_inside_inference_mode() -> None:
    import torch

    from arrietty.training.model_optimization import move_unswapped_to_device

    class CustomQuantTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def to(self, *args, **kwargs):
            return CustomQuantTensor(super().to(*args, **kwargs))

    module = torch.nn.Linear(4, 4, bias=False)
    orig_param = torch.nn.Parameter(
        CustomQuantTensor(torch.zeros(4, 4)), requires_grad=True,
    )
    orig_param.grad = torch.ones(4, 4)
    module._parameters["weight"] = orig_param

    # Equivalent device specs (cpu vs cpu:0) must preserve parameter identity and grad.
    move_unswapped_to_device(module, "cpu:0")
    assert module.weight is orig_param
    assert module.weight.grad is not None and float(module.weight.grad.sum()) == 16.0

    with torch.inference_mode():
        # Force the device-mismatch branch via a meta target so detach().to() executes under inference_mode.
        move_unswapped_to_device(module, "meta")

    assert module.weight.device.type == "meta"
    assert module.weight.grad is not None and module.weight.grad.device.type == "meta"
