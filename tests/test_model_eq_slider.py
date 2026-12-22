from __future__ import annotations

import pytest
import torch
from safetensors import safe_open
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import MultiLoraSlot, MultiLoraStack
from arrietty.training import multilora, peft_native, slider_training


def test_model_eq_layer_classification_and_parsing():
    names = [
        f"transformer.layers.{i}.{part}"
        for i in range(6)
        for part in ("self_attn.q_proj", "cross_attn.k_proj", "mlp.fc1")
    ]
    depth = peft_native.infer_layer_depth(names)
    assert depth == 6
    bands = peft_native.parse_block_eq_bands(peft_native.MODEL_EQ_PRESETS["bright_air"])
    early_self = peft_native.classify_layer_eq("transformer.layers.0.self_attn.q_proj", depth, bands)
    late_mlp = peft_native.classify_layer_eq("transformer.layers.5.mlp.fc1", depth, bands)
    assert late_mlp > early_self
    assert early_self == pytest.approx(0.85 * 0.95)
    assert late_mlp == pytest.approx(1.45 * 1.2)

    with pytest.raises(ConfigError):
        peft_native.parse_block_eq_bands({"unknown_band": 1.0})
    with pytest.raises(ConfigError):
        peft_native.parse_block_eq_bands({"air": 3.0})


def test_extract_model_eq_lora_full_rank_reconstruction(tmp_path):
    torch.manual_seed(42)
    deltas = {
        "transformer.layers.0.self_attn.q_proj": torch.randn(12, 8),
        "transformer.layers.5.mlp.fc1": torch.randn(8, 12),
    }
    bands = {
        "sub_structure": 1.2,
        "air": 0.6,
        "self_attn": 1.1,
        "mlp": 0.9,
    }
    out = tmp_path / "eq_lora.safetensors"
    result = multilora.extract_model_eq_lora(deltas, bands, rank=None, output_path=out, export_format="comfyui_acestep")
    assert result["max_reconstruction_error"] < 1e-4
    assert out.is_file()

    with safe_open(str(out), framework="pt") as f:
        meta = f.metadata() or {}
        assert meta["export_format"] == "comfyui_acestep"
        assert meta["ss_network_module"] == "networks.lora"
        up0 = f.get_tensor("diffusion_model.transformer.layers.0.self_attn.q_proj.lora_up.weight")
        down0 = f.get_tensor("diffusion_model.transformer.layers.0.self_attn.q_proj.lora_down.weight")
        expected0 = deltas["transformer.layers.0.self_attn.q_proj"] * (1.2 * 1.1)
        assert (up0 @ down0 - expected0).abs().max().item() < 1e-4


def test_signed_multilora_scales_for_sliders(tmp_path):
    adapter = tmp_path / "slider"
    adapter.mkdir()
    slot = MultiLoraSlot(adapter_path=adapter, lm_scale=-1.25, dit_scale=1.5)
    assert slot.lm_scale == -1.25 and slot.dit_scale == 1.5
    stack = MultiLoraStack((slot,), block_eq_bands='{"harmony": 1.3}')
    assert stack.controller().scales("dit") == [1.5]
    assert stack.controller().scales("lm") == [-1.25]

    with pytest.raises(ConfigError):
        MultiLoraSlot(adapter_path=adapter, dit_scale=2.5)
    with pytest.raises(ConfigError):
        MultiLoraSlot(adapter_path=adapter, lm_scale=-2.5)


def test_slider_training_reduces_directional_loss():
    torch.manual_seed(7)

    class TinyDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 4, bias=False)

        def forward(self, x_t, t, cond):
            return self.proj(torch.cat([x_t, cond.expand(x_t.shape[0], -1)], dim=-1))

    model = TinyDenoiser()
    pairs = [slider_training.SliderContrastPair(positive_prompt="bright", negative_prompt="dark", neutral_anchor="neutral")]
    mapping = {
        "bright": torch.tensor([[1.0, 0.5, -0.5, 0.0]]),
        "dark": torch.tensor([[-1.0, -0.5, 0.5, 0.0]]),
        "neutral": torch.tensor([[0.25, 0.25, 0.25, 0.25]]),
    }
    cfg = slider_training.SliderConfig(rank=4, alpha=4.0, adapter_kind="lora", target_scale=1.0, dop_weight=0.25, steps=50, learning_rate=0.05)
    res = slider_training.train_slider_adapter(
        model,
        lambda x, t, c: model(x, t, c),
        pairs,
        cfg,
        encode_prompt=lambda text: mapping[text],
        latent_shape=(1, 4),
        target_modules=["proj"],
    )
    assert res["matched_modules"] == ["proj"]
    assert res["metadata"]["slider_directional"] is True
    assert res["final_loss"] < res["initial_loss"] * 0.5
