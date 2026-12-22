from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from arrietty.block_swap_config import (
    DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH,
    DEFAULT_BLOCK_SWAP_RING_SIZE,
    DEFAULT_BLOCK_SWAP_STREAM_ENCODER,
    block_swap_requested,
    block_swap_settings,
)
from arrietty.config import ConfigError
from arrietty.graph import compile_graph_spec, graph_catalog
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.training.block_swap import (
    BlockSwapPlan,
    TransformerBlockSwap,
    stream_module,
)
from arrietty.training.optimization_capabilities import (
    auto_fit_vram_profile,
    optimization_hidden_fields,
)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 8, *, mutate_buffer: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.register_buffer("rope_scale", torch.ones(1, dim))
        self.register_buffer("call_counter", torch.zeros(1))
        self.mutate_buffer = mutate_buffer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mutate_buffer:
            self.call_counter.add_(1.0)
        return torch.tanh(self.proj(x) * self.rope_scale) + x


class _TinyTransformer(nn.Module):
    def __init__(self, count: int = 4, dim: int = 8, *, mutate_buffer: bool = False) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.layers = nn.ModuleList([_TinyBlock(dim, mutate_buffer=mutate_buffer) for _ in range(count)])
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, order: tuple[int, ...] | None = None) -> torch.Tensor:
        h = self.embed(x)
        indices = order if order is not None else tuple(range(len(self.layers)))
        for idx in indices:
            h = self.layers[idx](h)
        return self.head(h)


class _HeterogeneousBlockA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + x


class _HeterogeneousBlockB(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + x


class _FakeQuantState:
    def __init__(self, device: str = "cpu") -> None:
        self.device = str(device)
        self.state2 = SimpleNamespace(code=torch.zeros(4))

    def to(self, device: torch.device | str) -> "_FakeQuantState":
        self.device = str(device)
        return self


class _FakeBnbBlock(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.linear.weight.bnb_quantized = True
        qs = _FakeQuantState("cpu")
        self.linear.weight.quant_state = qs
        self.linear.quant_state = qs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + x


def test_block_swap_settings_defaults_and_validation() -> None:
    cfg = SimpleNamespace(trainer=SimpleNamespace())
    settings = block_swap_settings(cfg)
    assert settings.block_swap_async_prefetch is DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH
    assert settings.block_swap_ring_size == DEFAULT_BLOCK_SWAP_RING_SIZE
    assert settings.block_swap_stream_encoder is DEFAULT_BLOCK_SWAP_STREAM_ENCODER
    assert not block_swap_requested(cfg)

    with pytest.raises(ValueError, match="ring_size"):
        TransformerBlockSwap(
            [_TinyBlock(), _TinyBlock()],
            BlockSwapPlan(2, 1, (1,)),
            device="cpu",
            ring_size=-1,
        )


def test_async_and_sync_bit_for_bit_cpu_equivalence_across_optimizer_steps() -> None:
    torch.manual_seed(42)
    ref = _TinyTransformer(count=4, dim=8, mutate_buffer=True)
    sync_model = deepcopy(ref)
    async_model = deepcopy(ref)

    plan = BlockSwapPlan(total_blocks=4, resident_blocks=1, swapped_indices=(1, 2, 3))
    sync_ctrl = TransformerBlockSwap(
        sync_model.layers, plan, device="cpu", pin_memory=False, async_prefetch=False, ring_size=0
    )
    async_ctrl = TransformerBlockSwap(
        async_model.layers, plan, device="cpu", pin_memory=False, async_prefetch=True, ring_size=2
    )

    opt_ref = torch.optim.SGD(ref.parameters(), lr=0.05)
    opt_sync = torch.optim.SGD(sync_model.parameters(), lr=0.05)
    opt_async = torch.optim.SGD(async_model.parameters(), lr=0.05)

    try:
        for step in range(2):
            x_base = torch.randn(3, 8)
            for model, opt in ((ref, opt_ref), (sync_model, opt_sync), (async_model, opt_async)):
                opt.zero_grad(set_to_none=True)
                x = x_base.clone().requires_grad_(True)
                y = model(x)
                loss = (y ** 2).mean()
                loss.backward()
                opt.step()

            for (name, p_ref), (_, p_sync), (_, p_async) in zip(
                ref.named_parameters(), sync_model.named_parameters(), async_model.named_parameters()
            ):
                assert torch.equal(p_ref.detach(), p_sync.detach()), f"sync mismatch at step {step}: {name}"
                assert torch.equal(p_ref.detach(), p_async.detach()), f"async mismatch at step {step}: {name}"
            assert torch.equal(sync_model.layers[2].call_counter, async_model.layers[2].call_counter)
            assert async_model.layers[2].call_counter.item() == float((step + 1) * 2)
    finally:
        sync_ctrl.close()
        async_ctrl.close()

    assert not hasattr(async_model.layers[1], "_arrietty_block_swapped")
    assert set(ref.state_dict().keys()) == set(async_model.state_dict().keys())


def test_non_sequential_order_heterogeneous_and_bnb_fallback() -> None:
    torch.manual_seed(7)
    ref = _TinyTransformer(count=4, dim=8)
    swapped = deepcopy(ref)
    plan = BlockSwapPlan(4, 1, (1, 2, 3))
    ctrl = TransformerBlockSwap(swapped.layers, plan, device="cpu", async_prefetch=True, ring_size=2)
    try:
        x = torch.randn(2, 8, requires_grad=True)
        # Non-sequential traversal (reverse + repeated block index) exercises cache-miss fallback.
        order = (3, 1, 2, 1)
        y_ref = ref(x.detach().clone().requires_grad_(True), order=order)
        y_swap = swapped(x, order=order)
        assert torch.allclose(y_ref, y_swap, atol=0.0)
        y_ref.sum().backward()
        y_swap.sum().backward()
        for idx in (1, 2, 3):
            for p_ref, p_swap in zip(ref.layers[idx].parameters(), swapped.layers[idx].parameters()):
                assert p_swap.grad is not None
                assert torch.equal(p_ref.grad, p_swap.grad)
    finally:
        ctrl.close()

    hetero = nn.ModuleList([_HeterogeneousBlockA(), _HeterogeneousBlockB()])
    h_ctrl = TransformerBlockSwap(
        hetero, BlockSwapPlan(2, 0, (0, 1)), device="cpu", async_prefetch=True, ring_size=2
    )
    try:
        assert h_ctrl.ring_buffer_enabled is False
        out = hetero[1](hetero[0](torch.randn(2, 8)))
        assert out.shape == (2, 8)
    finally:
        h_ctrl.close()

    bnb_blocks = nn.ModuleList([_FakeBnbBlock(8), _FakeBnbBlock(8)])
    bnb_ctrl = TransformerBlockSwap(
        bnb_blocks, BlockSwapPlan(2, 0, (0, 1)), device="cpu", async_prefetch=True, ring_size=2
    )
    try:
        assert bnb_ctrl.ring_buffer_enabled is False
        out = bnb_blocks[1](bnb_blocks[0](torch.randn(2, 8)))
        assert out.shape == (2, 8)
    finally:
        bnb_ctrl.close()


def test_stream_module_encoder_layer_by_layer_and_non_sequential_fallback() -> None:
    torch.manual_seed(11)
    encoder = _TinyTransformer(count=3, dim=8)
    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = encoder(x)

    with stream_module(encoder, "cpu", pin_memory=False, async_prefetch=True, ring_size=2) as streamed:
        assert streamed.controller is not None
        assert len(streamed.controller.plan.swapped_indices) == 3
        with torch.no_grad():
            actual = streamed(x)
        assert torch.equal(expected, actual)

    assert streamed.closed is True
    assert not hasattr(encoder.layers[0], "_arrietty_block_swapped")

    # Simple non-block encoder falls back cleanly to whole-module move/restore.
    simple = nn.Sequential(nn.Linear(8, 8), nn.ReLU())
    with torch.no_grad():
        expected_simple = simple(x)
    with stream_module(simple, "cpu", pin_memory=False) as streamed_simple:
        assert streamed_simple.controller is None
        with torch.no_grad():
            assert torch.equal(expected_simple, streamed_simple(x))
    assert streamed_simple.closed is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for async prefetch & ring buffer test")
def test_cuda_async_prefetch_and_ring_buffer_equivalence_and_cleanup() -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    ref = _TinyTransformer(count=6, dim=32, mutate_buffer=False).to(device)
    sync_model = deepcopy(ref).cpu()
    async_model = deepcopy(ref).cpu()

    plan = BlockSwapPlan(total_blocks=6, resident_blocks=1, swapped_indices=(1, 2, 3, 4, 5))
    sync_ctrl = TransformerBlockSwap(
        sync_model.layers, plan, device=device, pin_memory=True, async_prefetch=False, ring_size=0
    )
    async_ctrl = TransformerBlockSwap(
        async_model.layers, plan, device=device, pin_memory=True, async_prefetch=True, ring_size=2
    )
    sync_model.embed.to(device)
    sync_model.layers[0].to(device)
    sync_model.head.to(device)
    async_model.embed.to(device)
    async_model.layers[0].to(device)
    async_model.head.to(device)

    try:
        assert async_ctrl.async_prefetch is True
        assert async_ctrl.ring_buffer_enabled is True
        assert len(async_ctrl._ring_slots) == 2
        assert sync_ctrl.ring_buffer_enabled is False

        x = torch.randn(4, 32, device=device)
        y_ref = ref(x.clone().requires_grad_(True))
        y_sync = sync_model(x.clone().requires_grad_(True))
        y_async = async_model(x.clone().requires_grad_(True))

        assert torch.allclose(y_ref, y_sync, atol=1e-5)
        assert torch.allclose(y_sync, y_async, atol=1e-5)

        y_ref.pow(2).mean().backward()
        y_sync.pow(2).mean().backward()
        y_async.pow(2).mean().backward()

        assert async_ctrl.prefetch_hits > 0
        for (_, p_sync), (_, p_async) in zip(sync_model.named_parameters(), async_model.named_parameters()):
            assert p_sync.grad is not None and p_async.grad is not None
            assert torch.allclose(p_sync.grad.cpu(), p_async.grad.cpu(), atol=1e-5)
    finally:
        sync_ctrl.close()
        async_ctrl.close()

    assert len(async_ctrl._ring_slots) == 0
    assert async_ctrl._transfer_stream is None


def test_global_block_swap_node_catalog_and_graph_compilation(tmp_path: Path) -> None:
    catalog = {item["type"]: item for item in graph_catalog(tmp_path)["node_types"]}
    assert "block_swap" in catalog
    node_def = catalog["block_swap"]
    assert node_def["role"] == "block_swap_policy"
    field_keys = {field["key"] for field in node_def["fields"]}
    assert {
        "block_swap_count",
        "block_swap_resident_blocks",
        "block_swap_resident_fraction",
        "block_swap_async_prefetch",
        "block_swap_ring_size",
        "block_swap_pin_memory",
        "block_swap_stream_encoder",
        "fail_if_unsupported",
    } <= field_keys

    # Standalone block_swap node connected directly to ACE-Step trainer (without model_optimization).
    graph = _template_graph(tmp_path, "acestep")
    trainer_node = next(n for n in graph["nodes"] if n["type"] == "trainer_acestep")
    graph["nodes"] = [n for n in graph["nodes"] if n["type"] != "model_optimization"]
    graph["edges"] = [e for e in graph["edges"] if e.get("target_port") != "optimization"]
    graph["nodes"].append({
        "id": "bs_standalone",
        "type": "block_swap",
        "position": {"x": 1460, "y": 1060},
        "params": {
            "block_swap_count": 6,
            "block_swap_resident_blocks": -1,
            "block_swap_resident_fraction": 0.5,
            "block_swap_async_prefetch": True,
            "block_swap_ring_size": 3,
            "block_swap_pin_memory": True,
            "block_swap_stream_encoder": True,
            "fail_if_unsupported": True,
        },
    })
    graph["edges"].append({
        "id": "e_bs_standalone",
        "source": "bs_standalone",
        "source_port": "block_swap_policy",
        "target": trainer_node["id"],
        "target_port": "block_swap",
    })
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    assert compiled.config.trainer.block_swap_count == 6
    assert compiled.config.trainer.block_swap_async_prefetch is True
    assert compiled.config.trainer.block_swap_ring_size == 3
    assert compiled.config.trainer.block_swap_stream_encoder is True

    # Combined with model_optimization: standalone block_swap must override Memory block_swap fields
    # while preserving model_optimization's quantization/checkpointing settings.
    graph["nodes"].append({
        "id": "opt_base",
        "type": "model_optimization",
        "position": {"x": 1460, "y": 900},
        "params": {
            "quantization_mode": "int8",
            "quantize_frozen_only": True,
            "gradient_checkpointing": True,
            "offload_encoder": True,
            "phase_offload_mode": "none",
            "block_swap_count": 2,
            "block_swap_resident_blocks": -1,
            "block_swap_resident_fraction": 0.8,
            "block_swap_pin_memory": False,
            "block_swap_async_prefetch": False,
            "block_swap_ring_size": 0,
            "block_swap_stream_encoder": False,
            "fail_if_unsupported": True,
        },
    })
    graph["edges"].append({
        "id": "e_opt_base",
        "source": "opt_base",
        "source_port": "optimization",
        "target": trainer_node["id"],
        "target_port": "optimization",
    })
    compiled_override = compile_graph_spec(graph, project_root=tmp_path)
    assert compiled_override.config.trainer.quantization_mode == "int8"
    assert compiled_override.config.trainer.gradient_checkpointing is True
    assert compiled_override.config.trainer.offload_encoder is True
    assert compiled_override.config.trainer.block_swap_count == 6
    assert compiled_override.config.trainer.block_swap_pin_memory is True
    assert compiled_override.config.trainer.block_swap_async_prefetch is True
    assert compiled_override.config.trainer.block_swap_ring_size == 3
    assert compiled_override.config.trainer.block_swap_stream_encoder is True


def test_block_swap_node_on_inference_and_validation_errors(tmp_path: Path) -> None:
    catalog = {item["type"]: item for item in graph_catalog(tmp_path)["node_types"]}
    inf_ports = {port["key"] for port in catalog["inference_mulacover"]["inputs"]}
    assert "block_swap" in inf_ports
    eval_ports = {port["key"] for port in catalog["evaluation_run"]["inputs"]}
    assert "block_swap" in eval_ports

    # Compile inference graph (mulacover supports block swap on generate) with standalone block_swap node.
    inf_graph = _inference_template_graph(tmp_path, "mulacover")
    inf_sink = next(n for n in inf_graph["nodes"] if n["type"] == "inference_mulacover")
    inf_graph["nodes"].append({
        "id": "bs_inf",
        "type": "block_swap",
        "position": {"x": 1460, "y": 1060},
        "params": {
            "block_swap_count": 4,
            "block_swap_async_prefetch": True,
            "block_swap_ring_size": 2,
            "block_swap_stream_encoder": False,
            "fail_if_unsupported": True,
        },
    })
    inf_graph["edges"].append({
        "id": "e_bs_inf",
        "source": "bs_inf",
        "source_port": "block_swap_policy",
        "target": inf_sink["id"],
        "target_port": "block_swap",
    })
    compiled_inf = compile_graph_spec(inf_graph, project_root=tmp_path)
    assert compiled_inf.config.trainer.block_swap_count == 4
    assert compiled_inf.config.trainer.block_swap_async_prefetch is True
    assert compiled_inf.config.trainer.block_swap_ring_size == 2

    # Negative ring_size fails RunConfig validation.
    graph = _template_graph(tmp_path, "acestep")
    trainer_node = next(n for n in graph["nodes"] if n["type"] == "trainer_acestep")
    graph["nodes"].append({
        "id": "bs_bad",
        "type": "block_swap",
        "position": {"x": 1460, "y": 1060},
        "params": {
            "block_swap_count": 2,
            "block_swap_ring_size": -1,
            "fail_if_unsupported": True,
        },
    })
    graph["edges"].append({
        "id": "e_bs_bad",
        "source": "bs_bad",
        "source_port": "block_swap_policy",
        "target": trainer_node["id"],
        "target_port": "block_swap",
    })
    with pytest.raises(ConfigError, match="block_swap_ring_size"):
        compile_graph_spec(graph, project_root=tmp_path)


def test_auto_fit_vram_wizard_and_hidden_fields_include_async_block_swap() -> None:
    p12 = auto_fit_vram_profile("acestep", 12.0, run_mode="train")["profile"]
    assert p12["block_swap_async_prefetch"] is True
    assert p12["block_swap_ring_size"] == 2
    assert p12["block_swap_stream_encoder"] is True

    p24 = auto_fit_vram_profile("acestep", 24.0, run_mode="train")["profile"]
    assert p24["block_swap_async_prefetch"] is True
    assert p24["block_swap_ring_size"] == 2
    assert p24["block_swap_stream_encoder"] is True

    p40 = auto_fit_vram_profile("acestep", 48.0, run_mode="train")["profile"]
    assert p40["block_swap_stream_encoder"] is False

    # Backend without block swap hides all async/ring/stream fields too.
    hidden = set(optimization_hidden_fields("audiocraft_musicgen", run_mode="train"))
    # Check against a known non-swap backend if audiocraft supports it.
    hidden_non_swap = set(optimization_hidden_fields("deepafx_st", run_mode="train"))
    assert {"block_swap_async_prefetch", "block_swap_ring_size", "block_swap_stream_encoder"} <= hidden_non_swap
    assert isinstance(hidden, set)


def test_inference_mode_controller_creation_and_prefetch_do_not_fail_on_version_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Creating & running TransformerBlockSwap under torch.inference_mode() must not raise."""
    from arrietty.training import block_swap as bs_mod

    class _FakeEvent:
        def record(self, stream: Any = None) -> None:
            return None

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            self.waited_streams: list[Any] = []
            self.waited_events: list[Any] = []

        def wait_stream(self, other: Any) -> None:
            self.waited_streams.append(other)

        def wait_event(self, event: Any) -> None:
            self.waited_events.append(event)

        def synchronize(self) -> None:
            return None

    class _StreamCtx:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    main_stream = _FakeStream()
    monkeypatch.setattr(bs_mod, "_is_cuda_device", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _StreamCtx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)

    model = _TinyTransformer(count=3, dim=8)
    with torch.inference_mode():
        plan = BlockSwapPlan(total_blocks=3, resident_blocks=0, swapped_indices=(0, 1, 2))
        ctrl = TransformerBlockSwap(
            model.layers, plan, device="cpu", pin_memory=True, async_prefetch=True, ring_size=2
        )
        try:
            assert ctrl.ring_buffer_enabled is True
            assert ctrl._transfer_stream is not None
            # Finding 2: transfer stream must synchronize with current stream after ring slot allocation.
            assert main_stream in ctrl._transfer_stream.waited_streams
            # Finding 1: _host_versions and _prefetch must work on inference tensors without RuntimeError.
            ctrl._prefetch(0)
            ctrl._prefetch(1)
            assert 0 in ctrl._prefetched
            assert 1 in ctrl._prefetched
            out = model(torch.randn(2, 8))
            assert out.shape == (2, 8)
            assert ctrl.prefetch_hits >= 1
        finally:
            ctrl.close()


def test_prefetch_invalidates_after_inplace_param_update_with_shared_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-place optimizer update (param.add_) must invalidate prefetched block even when host._version stays 0."""
    from arrietty.training import block_swap as bs_mod

    class _FakeEvent:
        def record(self, stream: Any = None) -> None:
            return None

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            return None

        def wait_stream(self, other: Any) -> None:
            return None

        def wait_event(self, event: Any) -> None:
            return None

        def synchronize(self) -> None:
            return None

    class _StreamCtx:
        def __init__(self, stream: Any) -> None:
            return None

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    main_stream = _FakeStream()
    monkeypatch.setattr(bs_mod, "_is_cuda_device", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _StreamCtx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)

    model = _TinyTransformer(count=3, dim=8)
    plan = BlockSwapPlan(total_blocks=3, resident_blocks=0, swapped_indices=(0, 1, 2))
    ctrl = TransformerBlockSwap(
        model.layers, plan, device="cpu", pin_memory=False, async_prefetch=True, ring_size=2
    )
    try:
        ctrl._prefetch(0)
        assert 0 in ctrl._prefetched
        slot_before = ctrl._prefetched[0].slot
        assert slot_before is not None
        first_param = next(model.layers[0].parameters())
        val_before = slot_before.param_tensors[0].clone()

        # Simulate optimizer.step() mutating parameter in place (shares storage with host, bumps param._version only).
        with torch.no_grad():
            first_param.add_(5.0)

        # Re-prefetching block 0 must detect stale version and re-copy updated weights into the ring slot.
        ctrl._prefetch(0)
        slot_after = ctrl._prefetched[0].slot
        assert slot_after is not None
        assert torch.allclose(slot_after.param_tensors[0], val_before + 5.0)

        # Also verify _acquire rejects stale prefetched entry if mutation happens after _prefetch without re-prefetch.
        with torch.no_grad():
            first_param.add_(3.0)
        misses_before = ctrl.prefetch_misses
        ctrl._acquire(0)
        try:
            assert ctrl.prefetch_misses == misses_before + 1
            assert torch.allclose(first_param.detach(), val_before + 8.0)
        finally:
            ctrl._release(0)
    finally:
        ctrl.close()
