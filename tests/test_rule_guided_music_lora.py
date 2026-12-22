from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.rule_guided_music_lora import inject_lora, load_adapter, merged_base_state, save_adapter


class TinyDiT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].attn = nn.Module()
        self.blocks[0].attn.qkv = nn.Linear(4, 12)
        self.blocks[0].attn.proj = nn.Linear(4, 4)
        self.blocks[0].mlp = nn.Module()
        self.blocks[0].mlp.fc1 = nn.Linear(4, 8)
        self.blocks[0].mlp.fc2 = nn.Linear(8, 4)
        self.blocks[0].adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(4, 24))
        self.final_layer = nn.Module()
        self.final_layer.linear = nn.Linear(4, 4)
        self.final_layer.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(4, 8))
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_layer.linear(self.blocks[0].attn.proj(x))


def test_zero_initialization_preserves_base_and_final_lora_gets_gradient(tmp_path: Path) -> None:
    model = TinyDiT()
    x = torch.randn(3, 4)
    before = model(x).detach().clone()
    targets = inject_lora(model, rank=2, alpha=4, dropout=0)
    assert len(targets) == 7
    torch.testing.assert_close(model(x), before)
    model(x).square().mean().backward()  # zero target would yield zero; use nonzero target below
    model.zero_grad()
    ((model(x) - 1) ** 2).mean().backward()
    assert model.final_layer.linear.lora_B.grad.abs().sum() > 0
    assert all(not p.requires_grad for name, p in model.named_parameters() if ".base." in name)
    save_adapter(tmp_path, model, rank=2, alpha=4, dropout=0, base_sha256="a" * 64, step=1)
    other = TinyDiT()
    inject_lora(other, rank=2, alpha=4, dropout=0)
    load_adapter(tmp_path, other, base_sha256="a" * 64)
    for key, value in model.state_dict().items():
        if key.endswith(("lora_A", "lora_B")):
            torch.testing.assert_close(value, other.state_dict()[key])
    with pytest.raises(ConfigError, match="hash mismatch"):
        load_adapter(tmp_path, other, base_sha256="b" * 64)


def test_merged_state_is_plain_dit_and_numerically_equivalent() -> None:
    model = TinyDiT()
    inject_lora(model, rank=2, alpha=4, dropout=0)
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_B"):
                module.lora_B.normal_(0, 0.1)
    x = torch.randn(2, 4)
    expected = model(x)
    state = merged_base_state(model)
    assert not any(".base." in name or "lora_" in name for name in state)
    plain = TinyDiT()
    plain.load_state_dict(state, strict=True)
    torch.testing.assert_close(plain(x), expected, atol=1e-6, rtol=1e-6)
