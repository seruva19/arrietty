from __future__ import annotations

import copy
import sys

import pytest
import torch
from safetensors import safe_open
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import FlowOptions, MultiLoraStack, VocalOptions
from arrietty.graph_catalog_training import _OPTIONS
from arrietty.training import flow_losses, lora_utils, multilora, music_flow, peft_native


def test_prodigy_in_catalog_options():
    assert "prodigy" in _OPTIONS["optimizer_type"]


def test_prodigy_converges_on_synthetic_quadratic():
    torch.manual_seed(0)
    target = torch.tensor([3.0, -2.5, 1.5, 4.0])
    param = nn.Parameter(torch.zeros_like(target))
    opt = peft_native.ProdigyOptimizer([param], lr=1.0, weight_decay=0.0, safeguard_warmup=True)
    initial_loss = float(((param - target) ** 2).mean().detach())
    for _ in range(80):
        opt.zero_grad()
        loss = ((param - target) ** 2).mean()
        loss.backward()
        opt.step()
    final_loss = float(((param - target) ** 2).mean().detach())
    assert final_loss < initial_loss * 0.05
    assert opt.param_groups[0]["d"] > opt.param_groups[0]["d0"]


def test_prodigy_loraplus_groups_and_resume():
    model = nn.Sequential(nn.Linear(4, 4, bias=False))
    peft_native.apply_adapters(
        model,
        type("L", (), {"rank": 2, "alpha": 2, "dropout": 0.0, "bias": "none", "adapter_kind": "lora", "use_rslora": False, "init_mode": "default", "block_scope": "all"})(),
        peft_native.AdapterPolicy(b_lora_preset="full"),
        ["0"],
    )
    opt = lora_utils.build_sota_optimizer(model, "prodigy", lr=1.0, weight_decay=0.01, loraplus_lr_ratio=4.0)
    assert isinstance(opt, peft_native.ProdigyOptimizer)
    assert len(opt.param_groups) == 2

    x = torch.randn(3, 4)
    for _ in range(3):
        opt.zero_grad()
        model(x).square().mean().backward()
        opt.step()

    saved_state = copy.deepcopy(opt.state_dict())
    saved_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Step once more from original
    opt.zero_grad()
    model(x).square().mean().backward()
    opt.step()
    expected_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Restore model + optimizer and replay the step
    model.load_state_dict(saved_weights)
    opt2 = lora_utils.build_sota_optimizer(model, "prodigy", lr=1.0, weight_decay=0.01, loraplus_lr_ratio=4.0)
    opt2.load_state_dict(saved_state)
    opt2.zero_grad()
    model(x).square().mean().backward()
    opt2.step()

    for key in expected_weights:
        assert torch.allclose(model.state_dict()[key], expected_weights[key], atol=1e-6)


def test_prodigy_bf16_master_weights_and_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "prodigyopt", None)
    p = nn.Parameter(torch.ones(4, 2, dtype=torch.bfloat16))
    opt = peft_native.ProdigyOptimizer([p], lr=1.0)
    p.grad = torch.ones_like(p)
    opt.step()
    assert "master" in opt.state[p]
    assert opt.state[p]["master"].dtype == torch.float32
    assert torch.isfinite(p.float()).all()


def test_min_snr_weight_and_flow_options():
    loss = torch.tensor(2.0)
    assert float(flow_losses.apply_min_snr_weight(loss, torch.tensor(0.2), 0.0)) == pytest.approx(2.0)
    # At t=0.2, SNR = (0.8 / 0.2)^2 = 16. With gamma=5, weight = 5 / 16.
    weighted = flow_losses.apply_min_snr_weight(loss, torch.tensor(0.2), 5.0)
    assert float(weighted) == pytest.approx(2.0 * 5.0 / 16.0, rel=1e-5)
    # At t=0.8, SNR = (0.2 / 0.8)^2 = 0.0625 < 5, weight = 1.0.
    weighted_hi = flow_losses.apply_min_snr_weight(loss, torch.tensor(0.8), 5.0)
    assert float(weighted_hi) == pytest.approx(2.0, rel=1e-5)

    opts = FlowOptions(timestep_mode="discrete", num_timestep_buckets=4, min_snr_gamma=5.0)
    t = flow_losses.sample_timestep(opts, index=2)
    assert 0.0 < float(t) < 1.0
    assert pytest.approx(round(float(t) * 1000) / 1000, abs=1e-6) == float(t)

    v_opts = VocalOptions(timestep_mode="discrete", num_timestep_buckets=4, min_snr_gamma=5.0)
    assert v_opts.min_snr_gamma == 5.0

    with pytest.raises(ConfigError):
        FlowOptions(num_timestep_buckets=1)
    with pytest.raises(ConfigError):
        FlowOptions(timestep_mode="bad")
    with pytest.raises(ConfigError):
        flow_losses.apply_min_snr_weight(loss, torch.tensor(0.5), -1.0)


def test_music_flow_applies_min_snr():
    model = nn.Linear(4, 4)
    cfg = type("C", (), {"lora": type("L", (), {"bias": "none", "ema_mode": "none", "anchor_alpha": 0.0, "dop_enabled": False})()})()
    section = FlowOptions(min_snr_gamma=2.0, timestep_mode="discrete", num_timestep_buckets=4)
    ft = music_flow.FlowTraining(cfg, model, section)
    assert ft.custom_time and ft.custom_loss
    pred = torch.ones(2, 4)
    truth = torch.zeros(2, 4)
    t = torch.tensor([0.2, 0.8])
    loss_w = ft.loss(lambda: pred, truth, t)
    expected = 0.5 * (1.0 * (2.0 / 16.0) + 1.0)
    assert float(loss_w) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    ("fmt", "prefix"),
    [
        ("arrietty", "lora_dit_q_proj"),
        ("comfyui_acestep", "diffusion_model.dit.q_proj"),
        ("kohya_lora", "lora_unet_dit_q_proj"),
    ],
)
def test_export_single_file_formats(tmp_path, fmt, prefix):
    out = tmp_path / f"adapter_{fmt}.safetensors"
    delta = torch.randn(6, 4)
    multilora.export_single_file_safetensors(out, {"dit.q_proj": delta}, {"backend": "acestep"}, export_format=fmt)
    with safe_open(str(out), framework="pt") as f:
        keys = set(f.keys())
        meta = f.metadata() or {}
        assert f"{prefix}.lora_up.weight" in keys
        assert f"{prefix}.lora_down.weight" in keys
        assert f"{prefix}.alpha" in keys
        if fmt != "arrietty":
            assert meta.get("ss_network_module") == "networks.lora"
            assert meta.get("ss_network_dim") == "4"
            assert meta.get("ss_network_alpha") == "4.0"
            assert meta.get("export_format") == fmt

    stack = MultiLoraStack(multilora_export_format=fmt)
    assert stack.multilora_export_format == fmt


def test_export_rejects_unknown_format(tmp_path):
    with pytest.raises(ConfigError, match="export_format"):
        multilora.export_single_file_safetensors(tmp_path / "x.safetensors", {"a": torch.eye(2)}, export_format="bad")
    with pytest.raises(ConfigError, match="multilora_export_format"):
        MultiLoraStack(multilora_export_format="bad")


def test_export_single_file_low_rank_svd_compact_and_exact(tmp_path):
    out = tmp_path / "compact_comfy.safetensors"
    b = torch.randn(32, 4)
    a = torch.randn(4, 24)
    delta = b @ a
    multilora.export_single_file_safetensors(
        out, {"dit.q_proj": delta}, {"backend": "ace_step_1_5"},
        export_format="comfyui_acestep", rank=4, alpha=8.0,
    )
    with safe_open(str(out), framework="pt") as f:
        up = f.get_tensor("diffusion_model.dit.q_proj.lora_up.weight")
        down = f.get_tensor("diffusion_model.dit.q_proj.lora_down.weight")
        alpha = float(f.get_tensor("diffusion_model.dit.q_proj.alpha").item())
        assert up.shape == (32, 4)
        assert down.shape == (4, 24)
        assert alpha == 8.0
        reconstructed = (alpha / 4.0) * (up @ down)
        assert torch.allclose(reconstructed, delta, atol=1e-4)


def test_export_single_file_identity_branch_preserves_alpha_scaling_and_validates_args(tmp_path):
    deltas = {
        "m33": torch.ones(3, 3),
        "m22": torch.ones(2, 2),
        "m11": torch.ones(1, 1),
        "m25": torch.arange(10, dtype=torch.float32).reshape(2, 5),
        "m52": torch.arange(10, dtype=torch.float32).reshape(5, 2),
    }
    for idx, req_rank in enumerate((2, None)):
        out = tmp_path / f"mixed_{idx}.safetensors"
        multilora.export_single_file_safetensors(
            out, deltas, export_format="comfyui_acestep", rank=req_rank, alpha=4.0,
        )
        with safe_open(str(out), framework="pt") as f:
            for key, expected in deltas.items():
                up = f.get_tensor(f"diffusion_model.{key}.lora_up.weight")
                down = f.get_tensor(f"diffusion_model.{key}.lora_down.weight")
                alpha = float(f.get_tensor(f"diffusion_model.{key}.alpha").item())
                eff_rank = down.shape[0]
                reconstructed = (alpha / eff_rank) * (up @ down)
                assert torch.allclose(reconstructed, expected, atol=1e-4), f"mismatch for {key} rank={req_rank}"

    for bad_rank in (0, -1, True):
        with pytest.raises(ConfigError, match="rank"):
            multilora.export_single_file_safetensors(tmp_path / "bad_r.safetensors", {"a": torch.ones(2, 2)}, rank=bad_rank)
    for bad_alpha in (0.0, -2.0, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="alpha"):
            multilora.export_single_file_safetensors(tmp_path / "bad_a.safetensors", {"a": torch.ones(2, 2)}, alpha=bad_alpha)
