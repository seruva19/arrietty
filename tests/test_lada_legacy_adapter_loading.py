from __future__ import annotations

import torch
from peft import LoraConfig
from torch import nn

from arrietty.training.lada_band import save_adapter
from arrietty.training.lada_band_runtime import (
    ADAPTER_FORMAT, LORA_PATTERN, _inject_lora_without_optional_awq, load_lada_band_adapter,
)


class LegacyTiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm = nn.Module()
        self.lm.layers = nn.ModuleList()
        for _ in range(16):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            for projection in ("q_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, projection, nn.Linear(4, 4, bias=False))
            self.lm.layers.append(layer)
        self.rtd_head = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.lm.layers:
            attn = layer.self_attn
            x = attn.o_proj(attn.q_proj(x) + attn.v_proj(x))
        return x


def test_legacy_lora_v1_save_and_metadata_dispatch_still_roundtrip(tmp_path) -> None:
    torch.manual_seed(9)
    source = LegacyTiny()
    base_state = {key: value.detach().clone() for key, value in source.state_dict().items()}
    peft = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=LORA_PATTERN)
    _inject_lora_without_optional_awq(peft, source)
    with torch.no_grad():
        for name, parameter in source.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.1)
    save_adapter(source, peft, tmp_path)

    target = LegacyTiny()
    target.load_state_dict(base_state)
    assert load_lada_band_adapter(target, tmp_path, "lada-band-1b") == ADAPTER_FORMAT
    x = torch.randn(2, 3, 4)
    torch.testing.assert_close(source(x), target(x))
