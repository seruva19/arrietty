from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError
from arrietty.training.lora_utils import (
    apply_lora_adapters,
    load_lora_metadata,
    load_lora_state,
    save_final_lora_adapter,
)


class TinyAdapterModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)


def _inject(model: nn.Module, targets: list[str]) -> None:
    apply_lora_adapters(
        model,
        target_modules=targets,
        rank=2,
        alpha=4,
        dropout=0.0,
        bias_mode="none",
    )


def test_final_adapter_round_trip_uses_metadata(tmp_path: Path) -> None:
    source = TinyAdapterModel()
    _inject(source, ["q_proj"])
    with torch.no_grad():
        source.q_proj.lora_B.fill_(1.0)  # type: ignore[attr-defined]

    adapter_dir = save_final_lora_adapter(
        run_dir=tmp_path,
        model=source,
        metadata={"rank": 2, "alpha": 4, "target_modules": ["q_proj"]},
    )
    target = TinyAdapterModel()
    _inject(target, load_lora_metadata(adapter_dir)["target_modules"])

    assert load_lora_state(target, adapter_dir) == ["q_proj"]
    assert torch.equal(target.q_proj.lora_B, source.q_proj.lora_B)  # type: ignore[attr-defined]


def test_adapter_load_rejects_partial_module_coverage(tmp_path: Path) -> None:
    source = TinyAdapterModel()
    _inject(source, ["q_proj"])
    adapter_dir = save_final_lora_adapter(run_dir=tmp_path, model=source, metadata={})
    target = TinyAdapterModel()
    _inject(target, ["q_proj", "v_proj"])

    with pytest.raises(ConfigError, match="exactly match"):
        load_lora_state(target, adapter_dir)


def test_adapter_parameters_follow_wrapped_weight_placement() -> None:
    model = TinyAdapterModel().to(dtype=torch.float64)
    _inject(model, ["q_proj"])

    assert model.q_proj.lora_A.device == model.q_proj.base.weight.device  # type: ignore[attr-defined]
    assert model.q_proj.lora_B.device == model.q_proj.base.weight.device  # type: ignore[attr-defined]
    assert model.q_proj.lora_A.dtype == torch.float64  # type: ignore[attr-defined]
    assert model.q_proj.lora_B.dtype == torch.float64  # type: ignore[attr-defined]


def test_fp16_scales_update_before_cast():
    from arrietty.training.lora_utils import LoRALinear

    layer = LoRALinear(nn.Linear(1, 1, bias=False).half(), rank=2, alpha=1, dropout=0, bias_mode="none")
    with torch.no_grad():
        layer.weight.zero_()
        layer.lora_A.fill_(200)
        layer.lora_B.fill_(200)
    result = layer(torch.ones(1, 1, dtype=torch.float16))
    assert result.dtype == torch.float16 and result.item() == 40000
