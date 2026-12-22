from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from arrietty.config import ConfigError
from arrietty.training.lada_band import save_moa_adapter
from arrietty.training.lada_band_moa import inject_lada_band_moa
from arrietty.training.lada_band_runtime import MOA_ADAPTER_FORMAT, load_lada_band_adapter


class TinyPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layer = nn.Module()
        layer.self_attn = nn.Module()
        for name in ("q_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, nn.Linear(4, 4, bias=False))
        self.lm = nn.Module()
        self.lm.layers = nn.ModuleList([layer])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.lm.layers[0].self_attn
        return attn.o_proj(attn.q_proj(x) + attn.v_proj(x))


def _write_adapter(model: TinyPredictor, path: Path) -> None:
    names = inject_lada_band_moa(
        model, rank=2, num_experts=2, alpha=4.0, dropout=0.0,
        target_modules=("q_proj", "v_proj", "o_proj"), layers=(0,), expected_count=3,
    )
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_B"):
                module.lora_B.fill_(0.1)
    path.mkdir()
    section = SimpleNamespace(
        moa_rank=2, moa_num_experts=2, moa_alpha=4.0, moa_dropout=0.0,
        moa_router_temperature=1.0, moa_target_modules="q_proj,v_proj,o_proj",
        moa_layers=(0,), moa_last_n_layers=0,
    )
    save_moa_adapter(model, path, section, names)


def test_moa_format_dispatch_roundtrips_without_inference_mode_switch(tmp_path: Path) -> None:
    torch.manual_seed(23)
    source = TinyPredictor()
    target = TinyPredictor()
    target.load_state_dict(source.state_dict())
    _write_adapter(source, tmp_path / "adapter")
    fmt = load_lada_band_adapter(target, tmp_path / "adapter", "lada-band-1b")
    x = torch.randn(2, 3, 4)
    assert fmt == MOA_ADAPTER_FORMAT
    torch.testing.assert_close(target(x), source(x))


@pytest.mark.parametrize("mutation,match", [
    (lambda p: p.update(variant="other"), "targets"),
    (lambda p: p["moa"].update(num_experts=0), "num_experts"),
    (lambda p: p["moa"].update(resolved_modules=["other"] * 3), "unique"),
    (lambda p: p["moa"].update(layers=[16]), "layers"),
    (lambda p: p["moa"].update(target_modules=["arbitrary"]), "target_modules"),
])
def test_moa_metadata_rejects_incompatible_contract(tmp_path: Path, mutation, match: str) -> None:
    model = TinyPredictor()
    directory = tmp_path / "adapter"
    _write_adapter(model, directory)
    payload_path = directory / "adapter_config.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    mutation(payload)
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_lada_band_adapter(TinyPredictor(), directory, "lada-band-1b")


def test_moa_loader_rejects_nonfinite_and_missing_state(tmp_path: Path) -> None:
    directory = tmp_path / "adapter"
    _write_adapter(TinyPredictor(), directory)
    from safetensors.torch import load_file

    state = load_file(directory / "adapter_model.safetensors")
    first = next(iter(state))
    nonfinite = tmp_path / "nonfinite"
    nonfinite.mkdir()
    (nonfinite / "adapter_config.json").write_bytes((directory / "adapter_config.json").read_bytes())
    bad_state = {**state, first: torch.full_like(state[first], float("nan"))}
    save_file(bad_state, nonfinite / "adapter_model.safetensors")
    with pytest.raises(ConfigError, match="non-finite"):
        load_lada_band_adapter(TinyPredictor(), nonfinite, "lada-band-1b")

    missing = tmp_path / "missing"
    missing.mkdir()
    (missing / "adapter_config.json").write_bytes((directory / "adapter_config.json").read_bytes())
    state.pop(first)
    save_file(state, missing / "adapter_model.safetensors")
    with pytest.raises(ConfigError, match="missing"):
        load_lada_band_adapter(TinyPredictor(), missing, "lada-band-1b")
