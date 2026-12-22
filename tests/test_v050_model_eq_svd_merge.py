from __future__ import annotations

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.configs.acemusic_flash import AceMusicFlashConfig
from arrietty.configs.music_policies import MAX_MULTILORA_SLOTS, MultiLoraSlot, MultiLoraStack
from arrietty.training import multilora, peft_native


class _TwoAxisMusicToy(nn.Module):
    """Toy network where `blocks.0.self_attn.rhythm_proj` handles dims 0..3 and `blocks.1.mlp.timbre_proj` handles dims 4..7."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module(), nn.Module()])
        self.blocks[0].self_attn = nn.Module()
        self.blocks[0].self_attn.rhythm_proj = nn.Linear(8, 8, bias=False)
        self.blocks[1].mlp = nn.Module()
        self.blocks[1].mlp.timbre_proj = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            w_rhythm = torch.zeros(8, 8)
            w_rhythm[:4, :4] = torch.eye(4) * 2.0
            self.blocks[0].self_attn.rhythm_proj.weight.copy_(w_rhythm)

            w_timbre = torch.zeros(8, 8)
            w_timbre[4:, 4:] = torch.eye(4) * 2.0
            self.blocks[1].mlp.timbre_proj.weight.copy_(w_timbre)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[0].self_attn.rhythm_proj(x) + self.blocks[1].mlp.timbre_proj(x)


def test_measured_model_eq_v2_probe_json_and_classify(tmp_path):
    model = _TwoAxisMusicToy()
    rhythm_pos = torch.tensor([[1.0, 0.5, -0.5, 1.0, 0.0, 0.0, 0.0, 0.0]])
    rhythm_neg = torch.tensor([[-1.0, -0.5, 0.5, -1.0, 0.0, 0.0, 0.0, 0.0]])
    timbre_pos = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, -0.5, 0.5, 1.0]])
    timbre_neg = torch.tensor([[0.0, 0.0, 0.0, 0.0, -1.0, 0.5, -0.5, -1.0]])

    profile = peft_native.probe_layer_eq_profile(
        model,
        {
            "rhythm": [(rhythm_pos, rhythm_neg)],
            "timbre": [(timbre_pos, timbre_neg)],
        },
        model_id="toy-dit-v2",
    )
    rhythm_layer = "blocks.0.self_attn.rhythm_proj"
    timbre_layer = "blocks.1.mlp.timbre_proj"

    assert profile.dominant_axis(rhythm_layer) == "rhythm"
    assert profile.dominant_axis(timbre_layer) == "timbre"
    assert profile.layer_sensitivities[rhythm_layer]["rhythm"] > 0.9
    assert profile.layer_sensitivities[rhythm_layer]["timbre"] < 0.05
    assert profile.layer_sensitivities[timbre_layer]["timbre"] > 0.9
    assert profile.layer_sensitivities[timbre_layer]["rhythm"] < 0.05

    # JSON round-trip preserves exact sensitivities.
    saved = profile.save_json(tmp_path / "eq_profile.json")
    loaded = peft_native.MeasuredModelEqProfile.load_json(saved)
    assert loaded.model_id == "toy-dit-v2"
    assert loaded.dominant_axis(rhythm_layer) == "rhythm"
    assert loaded.dominant_axis(timbre_layer) == "timbre"

    # classify_layer_eq uses measured sensitivities when profile is provided, and falls back otherwise.
    weights = peft_native.parse_block_eq_bands({"rhythm": 1.6, "timbre": 0.4})
    assert peft_native.classify_layer_eq(rhythm_layer, 2, weights, measured_profile=loaded) == pytest.approx(1.6, abs=0.05)
    assert peft_native.classify_layer_eq(timbre_layer, 2, weights, measured_profile=loaded) == pytest.approx(0.4, abs=0.05)
    # Unprobed layer falls back to heuristic cleanly.
    assert peft_native.classify_layer_eq("blocks.0.mlp.other", 2, {"sub_structure": 1.3, "mlp": 1.0}, measured_profile=loaded) == pytest.approx(1.3)


def test_svd_orthogonal_merge_and_16_multilora_slots(tmp_path):
    assert MAX_MULTILORA_SLOTS == 16

    # Two rank-2 deltas in R^{8x8}: d1 overlaps d0's left subspace on rows 0..1 and adds novel signal on rows 2..3.
    d0 = torch.zeros(8, 8)
    d0[0, 0] = 2.0
    d0[1, 1] = 1.5
    d1 = torch.zeros(8, 8)
    d1[0, 0] = -1.8  # conflicting with d0 on left subspace!
    d1[2, 2] = 1.2   # orthogonal left subspace
    d1[3, 3] = 0.9

    merged = multilora.merge_multiple_adapters([d0, d1], method="svd_orthogonal")
    # d0's left subspace rows (0..1) are preserved conflict-free, while d1's orthogonal rows (2..3) survive intact.
    assert merged[0, 0].item() == pytest.approx(2.0, abs=1e-5)
    assert merged[1, 1].item() == pytest.approx(1.5, abs=1e-5)
    assert merged[2, 2].item() == pytest.approx(1.2, abs=1e-5)
    assert merged[3, 3].item() == pytest.approx(0.9, abs=1e-5)

    # Full-rank 4x4 deltas trigger Frobenius-orthogonal fallback instead of vanishing.
    f0 = torch.eye(4)
    f1 = torch.diag(torch.tensor([1.0, -1.0, 1.0, -1.0]))  # orthogonal in Frobenius inner product to I_4!
    merged_full = multilora.merge_multiple_adapters([f0, f1], method="svd_orthogonal")
    torch.testing.assert_close(merged_full, f0 + f1, atol=1e-5, rtol=1e-5)

    # 1D bias merge uses sequential Gram-Schmidt orthogonal projection.
    b0 = torch.tensor([1.0, 0.0, 0.0])
    b1 = torch.tensor([0.8, 0.6, 0.0])
    merged_b = multilora.merge_multiple_adapters([b0, b1], method="svd_orthogonal")
    torch.testing.assert_close(merged_b, torch.tensor([1.0, 0.6, 0.0]), atol=1e-5, rtol=1e-5)

    # Optional measured_profile scaling inside merge_multiple_adapters.
    profile = peft_native.MeasuredModelEqProfile(
        model_id="test",
        layer_sensitivities={"blocks.0.self_attn.q": {"rhythm": 1.0, "timbre": 0.0}},
        axes=("rhythm", "timbre"),
    )
    scaled = multilora.merge_multiple_adapters(
        [d0],
        method="svd_orthogonal",
        layer_name="blocks.0.self_attn.q",
        measured_profile=profile,
        eq_weights={"rhythm": 0.5, "timbre": 1.5},
    )
    torch.testing.assert_close(scaled, d0 * 0.5, atol=1e-5, rtol=1e-5)

    # 16 Multi-LoRA slots accepted; 17 rejected.
    slots_16 = tuple(MultiLoraSlot(tmp_path / f"a{i}") for i in range(16))
    stack_16 = MultiLoraStack(multilora_slots=slots_16, multilora_merge_method="svd_orthogonal")
    ctrl = stack_16.controller()
    assert len(ctrl.slots) == 16
    assert ctrl.method == "svd_orthogonal"

    slots_17 = tuple(MultiLoraSlot(tmp_path / f"a{i}") for i in range(17))
    with pytest.raises(ConfigError, match="Multi-LoRA"):
        MultiLoraStack(multilora_slots=slots_17, multilora_merge_method="svd_orthogonal")
    with pytest.raises(ConfigError, match="16"):
        multilora.MultiLoraController(slots_17, method="svd_orthogonal")

    cfg = AceMusicFlashConfig.from_dict(
        {"multilora_merge_method": "svd_orthogonal", "multilora_slots": [{"adapter_path": str(tmp_path / f"s{i}")} for i in range(16)]},
        base_dir=tmp_path,
    )
    assert len(cfg.multilora_slots) == 16
    assert cfg.multilora_merge_method == "svd_orthogonal"
