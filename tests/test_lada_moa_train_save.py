from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn

from arrietty.training.lada_band import save_moa_adapter
from arrietty.training.lada_band_moa import inject_lada_band_moa, moa_state_dict


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(3, 3, bias=False)
        self.v_proj = nn.Linear(3, 3, bias=False)
        self.o_proj = nn.Linear(3, 3, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(inputs) + self.v_proj(inputs))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList((_Block(), _Block()))
        self.frozen_head = nn.Linear(3, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            inputs = layer.self_attn(inputs)
        return self.frozen_head(inputs)


def _section() -> SimpleNamespace:
    return SimpleNamespace(
        moa_rank=2, moa_num_experts=3, moa_alpha=6.0, moa_dropout=0.0,
        moa_router_temperature=0.75, moa_target_modules="q_proj, v_proj,o_proj",
        moa_layers=(1,), moa_last_n_layers=0,
    )


def test_moa_one_step_updates_only_adapter_parameters() -> None:
    model = _TinyModel()
    resolved = inject_lada_band_moa(
        model, rank=2, num_experts=3, alpha=6, dropout=0,
        target_modules=("q_proj", "v_proj", "o_proj"), layers=(1,),
    )
    assert resolved == [
        "layers.1.self_attn.q_proj", "layers.1.self_attn.v_proj", "layers.1.self_attn.o_proj",
    ]
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    trainable = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.1)
    model(torch.randn(2, 4, 3)).square().mean().backward()
    optimizer.step()

    assert all(name.endswith(("router.weight", "lora_A", "lora_B")) for name, value in model.named_parameters() if value.requires_grad)
    assert all(torch.equal(value, before[name]) for name, value in model.named_parameters() if not value.requires_grad)
    assert any(not torch.equal(value, before[name]) for name, value in model.named_parameters() if value.requires_grad)


def test_save_moa_adapter_is_adapter_only_and_records_exact_recipe(tmp_path) -> None:
    model = _TinyModel()
    section = _section()
    resolved = inject_lada_band_moa(
        model, rank=section.moa_rank, num_experts=section.moa_num_experts,
        alpha=section.moa_alpha, dropout=section.moa_dropout,
        router_temperature=section.moa_router_temperature,
        target_modules=("q_proj", "v_proj", "o_proj"), layers=section.moa_layers,
    )
    save_moa_adapter(model, tmp_path, section, resolved)

    saved = load_file(tmp_path / "adapter_model.safetensors")
    assert set(saved) == set(moa_state_dict(model))
    assert all(key.endswith(("router.weight", "lora_A", "lora_B")) for key in saved)
    metadata = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert metadata == {
        "format": "arrietty-lada-band-moa-v1", "variant": "lada-band-1b",
        "moa": {
            "rank": 2, "num_experts": 3, "alpha": 6.0, "dropout": 0.0,
            "router_temperature": 0.75, "target_modules": ["q_proj", "v_proj", "o_proj"],
            "layers": [1], "last_n_layers": 0, "resolved_modules": resolved,
        },
    }
