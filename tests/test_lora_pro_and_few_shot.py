"""Small matrix oracles, optimizer interoperability and micro-dataset policies."""

import importlib
import json
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.config_run import RunConfig
from arrietty.configs.music_policies import MUSIC_POLICIES
from arrietty.configs.training import LoraConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import lora_utils, peft_native as native


def module(path="training.lora_pro"):
    name = "arrietty." + path
    assert importlib.util.find_spec(name), f"{name} missing"
    return importlib.import_module(name)


def layer(**kw):
    return native.LoRALinear(nn.Linear(4, 4, bias=False), rank=2, alpha=3, **kw)


def test_factor_oracle():
    api = module()
    a = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    b = torch.tensor([[1.0, 0.0], [1.0, 2.0], [0.0, 1.0], [2.0, 1.0]])
    ga = torch.arange(6.0).reshape_as(a)
    gb = torch.arange(8.0).reshape_as(b) - 2
    s, eps = 1.7, 1e-4
    eye = torch.eye(2)
    left = b.T @ b + eps * eye
    right = a @ a.T + eps * eye
    inv_l, inv_r = left.inverse(), right.inverse()
    rhs = -(inv_l @ ga @ a.T) / s**2
    # Row-major vectorization of L X + X R, independent of the eigenbasis solver.
    system = torch.kron(left, eye) + torch.kron(eye, right.T.contiguous())
    expected = torch.linalg.solve(system.double(), rhs.flatten().double()).float().reshape(2, 2)
    out_a, out_b, x = api.lora_pro_equivalent_gradients(a, b, ga, gb, scaling=s, eps=eps, return_sylvester=True)
    for result in (api.solve_sylvester_spd(left, right, rhs), x):
        assert (left @ result + result @ right - rhs).norm() < 1e-4
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_a, inv_l @ ga / s**2 + expected @ a)
    torch.testing.assert_close(out_b, gb @ inv_r / s**2 - b @ (expected + inv_l @ b.T @ gb @ inv_r / s**2))
    with pytest.raises(ConfigError):
        api.solve_sylvester_spd(-left, right, rhs)
    for kwargs in (dict(eps=0), dict(scaling=True), dict(scaling=float("inf"))):
        with pytest.raises(ConfigError):
            api.lora_pro_equivalent_gradients(a, b, ga, gb, **kwargs)
    for bad in (ga[:1], ga * float("nan")):
        with pytest.raises(ConfigError):
            api.lora_pro_equivalent_gradients(a, b, bad, gb)


def test_dense_network():
    api = module()
    torch.manual_seed(17)
    model = nn.Sequential(
        *(native.LoRALinear(nn.Linear(i, o, bias=False), rank=2, alpha=3, dropout=0.0) for i, o in [(3, 2), (2, 3)])
    )
    dense = []
    with torch.no_grad():
        for m in model:
            nn.init.orthogonal_(m.lora_A)
            nn.init.orthogonal_(m.lora_B)
            dense.append((m.base.weight + m.scaling * m.lora_B @ m.lora_A).requires_grad_())
    x = torch.randn(6, 3)
    y = torch.randn(6, 3)
    (model(x) - y).square().mean().backward()
    (x @ dense[0].T @ dense[1].T - y).square().mean().backward()
    api.apply_lora_pro_gradients(model)
    for m, w in zip(model, dense, strict=True):
        a, b = m.lora_A, m.lora_B
        torch.testing.assert_close(m.scaling * (b @ a.grad + b.grad @ a), w.grad, atol=1e-4, rtol=1e-3)


def test_zero_b():
    api = module()
    a = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    b = torch.zeros(4, 2)
    gb = torch.arange(8.0).reshape_as(b)
    ga, out, x = api.lora_pro_equivalent_gradients(a, b, a * 0, gb, scaling=2.0, eps=0.001, return_sylvester=True)
    assert not x.count_nonzero() and not ga.count_nonzero() and torch.isfinite(out).all()
    torch.testing.assert_close(out, gb @ (a @ a.T + 0.001 * torch.eye(2)).inverse() / 4)


def peft_shape():
    m = nn.Module()
    m.active_adapter = "default"
    m.active_adapters = ["default"]
    m.lora_A = nn.ModuleDict({"default": nn.Linear(4, 2, bias=False)})
    m.lora_B = nn.ModuleDict({"default": nn.Linear(2, 4, bias=False)})
    m.scaling = {"default": 2.5}
    return m


def test_discovery_and_overhead():
    api = module()
    torch.manual_seed(41)
    stub = peft_shape()
    model = nn.ModuleList([layer(), layer(use_rslora=True), stub, layer()])
    assert len(list(api.discover_lora_pro_pairs(model))) == 4
    factors = [(m.lora_A, m.lora_B, m.scaling) for m in model[:2]]
    factors.append((stub.lora_A["default"].weight, stub.lora_B["default"].weight, 2.5))
    expected = []
    for a, b, s in factors:
        a.grad, b.grad = torch.randn_like(a), torch.randn_like(b)
        expected.append(api.lora_pro_equivalent_gradients(a, b, a.grad, b.grad, scaling=s))
    stats = api.apply_lora_pro_gradients(model)
    for (a, b, _), pair in zip(factors, expected, strict=True):
        torch.testing.assert_close((a.grad, b.grad), pair)
    assert stats["paired_layers"] == 4 and stats["updated_layers"] == 3 and stats["max_rank"] == 2
    assert stats["sylvester_flops_estimate"] > 0 and stats["extra_state_bytes"] >= 0 and stats["eps"] == 1e-6
    model[0].lora_A.grad.fill_(float("nan"))
    with pytest.raises(ConfigError):
        api.apply_lora_pro_gradients(model)


def test_incompatible_pairs():
    api = module()
    dora, multi = peft_shape(), peft_shape()
    dora.lora_magnitude_vector = nn.ModuleDict({"default": nn.Linear(1, 1)})
    multi.active_adapters = ["default", "other"]
    bad = [layer(init_mode="pissa"), dora, multi]
    for cls in [native.DoRARowsLinear, native.LoKrLinear, native.LoHALinear, native.OFTLinear, native.LoRAXSLinear]:
        bad.append(cls(nn.Linear(4, 4), rank=2, alpha=4))
    for model in [nn.Linear(4, 4), *(nn.ModuleList([layer(), m]) for m in bad)]:
        with pytest.raises(ConfigError):
            list(api.discover_lora_pro_pairs(model))


def pro_config(**kw):
    missing = {"lora_pro_enabled", "lora_pro_eps", "lora_pro_allow_loraplus_compose"} - {
        f.name for f in fields(LoraConfig)
    }
    assert not missing, f"Missing LoRA-Pro settings {sorted(missing)}"
    return LoraConfig.from_dict({"lora_pro_enabled": True, **kw})


def test_config_validation():
    cfg = pro_config(loraplus_lr_ratio=2, lora_pro_allow_loraplus_compose=True, lora_pro_eps=0.001)
    assert cfg.lora_pro_enabled and cfg.lora_pro_eps == 0.001 and cfg.lora_pro_allow_loraplus_compose
    assert not cfg.adapter_options() and not LoraConfig().lora_pro_enabled
    for kind in ("dora", "dora_rows", "lokr", "loha", "oft", "lora_xs"):
        with pytest.raises(ConfigError):
            pro_config(adapter_kind=kind)
    for kw in [
        dict(init_mode="pissa"),
        dict(loraplus_lr_ratio=2),
        dict(lora_pro_eps=True),
        dict(lora_pro_eps=0),
        dict(lora_pro_enabled=1),
        dict(lora_pro_allow_loraplus_compose=1),
        dict(lora_pro_eps=float("nan")),
    ]:
        with pytest.raises(ConfigError):
            pro_config(**kw)


def test_accumulate_schedule_resume():
    api = module()
    torch.manual_seed(4)
    m = layer()
    cfg = SimpleNamespace(lora=pro_config(), trainer=SimpleNamespace(learning_rate=0.01))
    opt = lora_utils.configured_optimizer(m, cfg)
    assert isinstance(opt, api.LoRAProOptimizer)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.5)
    opt.zero_grad()
    x = torch.randn(2, 4)
    for row in x:
        m(row[None]).sum().backward()
    expected = m.scaling * (x @ m.lora_A.T).sum(0).expand_as(m.lora_B)
    torch.testing.assert_close(m.lora_B.grad, expected)
    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    _, gb = api.lora_pro_equivalent_gradients(m.lora_A, m.lora_B, m.lora_A.grad, m.lora_B.grad, scaling=m.scaling)
    opt.step()
    scheduler.step()
    assert m.lora_B.norm() > 0 and opt.param_groups[0]["lr"] == pytest.approx(0.005)
    torch.testing.assert_close(opt.state[m.lora_B]["exp_avg"], 0.1 * gb)
    clone = deepcopy(m)
    resumed = lora_utils.configured_optimizer(clone, cfg)
    resumed.load_state_dict(deepcopy(opt.state_dict()))
    assert resumed.param_groups[0]["lr"] == pytest.approx(0.005)
    for model, optimizer in ((m, opt), (clone, resumed)):
        optimizer.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        optimizer.step()
    torch.testing.assert_close(m.state_dict(), clone.state_dict())


def graph():
    return json.loads((Path(__file__).parents[1] / "configs/yue2/workflow-training.json").read_text(encoding="utf8"))


def test_legacy_config(tmp_path):
    payload = compile_graph_spec(graph(), tmp_path).config.to_dict()
    assert "few_shot" not in payload
    restored = RunConfig.from_dict(payload, validate=False)
    assert getattr(restored, "few_shot", None) is None and "few_shot" not in restored.to_dict()
    assert not getattr(restored.lora, "lora_pro_enabled", False)


def test_policy_graph_and_roundtrip(tmp_path):
    assert "few_shot" in {f.name for f in fields(RunConfig)}, "RunConfig.few_shot missing"
    policy = module("configs.few_shot").FewShotPolicy
    assert MUSIC_POLICIES["few_shot"] is policy
    g = graph()
    g["nodes"].append(
        dict(id="few", type="few_shot", params=dict(few_shot_preset="micro_5_15"), position=dict(x=0, y=0))
    )
    g["edges"].append(dict(source="few", source_port="few_shot", target="trainer", target_port="few_shot"))
    cfg = compile_graph_spec(g, tmp_path).config
    assert cfg.few_shot == policy(preset="micro_5_15")
    assert RunConfig.from_dict(cfg.to_dict(), validate=False).few_shot == cfg.few_shot
    for kw in [
        dict(preset="unknown"),
        dict(vram_budget_gb=True),
        dict(max_crop_seconds=-1),
        dict(freeze_ar_branch=1),
        dict(vocal_separation_prestep=1),
        dict(spectral_delta_w_diagnostics=1),
    ]:
        with pytest.raises(ConfigError):
            policy(**kw)


@pytest.mark.parametrize(
    "name,lo,hi,values",
    [
        ("micro_5_15", 5, 15, (8, 16, 0.15, 5e-5, 12, 0.05, 4, 30.0, 25)),
        ("small_16_50", 16, 50, (16, 32, 0.1, 1e-4, 20, 0.02, 2, 45.0, 50)),
    ],
)
def test_presets(name, lo, hi, values):
    api = module("configs.few_shot")
    resolve = getattr(api, "resolve_few_shot_preset", None) or module("training.few_shot").resolve_few_shot_preset
    assert resolve("none") == dict(preset="none", enabled=False)
    keys = "rank alpha dropout learning_rate max_epochs weight_decay multi_crop_k max_safe_crop_seconds spectral_diag_every"
    for count in (lo, hi):
        result = resolve(name, track_count=count)
        assert tuple(result[k] for k in keys.split()) == values
        assert result["lora_pro_recommended"] and result.get("epochs", values[4]) <= values[4]
    for count in (lo - 1, hi + 1):
        with pytest.raises(ConfigError):
            resolve(name, track_count=count)
    overrides = dict(epochs=33, rank=3, learning_rate=0.01)
    assert overrides.items() <= resolve(name, track_count=lo, overrides=overrides).items()


def test_peak_guard():
    guard = module("training.few_shot").validate_few_shot_vram_guard
    tracks = [5.0, 6.0, 90.0]
    guard(tracks, vram_budget_gb=0, max_crop_seconds=0)
    guard(tracks, vram_budget_gb=28.5, max_crop_seconds=90)
    for durations, budget, crop in [
        (tracks, 28.49, 0),
        (tracks, 0, 45),
        ([], 0, 0),
        ([0], 0, 0),
        ([-1], 0, 0),
        ([5, float("inf")], 0, 0),
        ([float("nan")], 0, 0),
    ]:
        with pytest.raises(ConfigError):
            guard(durations, vram_budget_gb=budget, max_crop_seconds=crop)


@pytest.mark.parametrize("backend,branch", [("yue2", "stage1"), ("heartlib", "backbone")])
def test_freeze(backend, branch):
    freeze = module("training.few_shot").apply_ar_branch_freeze
    model = nn.ModuleDict({branch: nn.Linear(2, 2), "decoder": nn.Linear(2, 1)})
    freeze(model, backend=backend, enabled=False)
    assert all(p.requires_grad for p in model.parameters())
    stats = freeze(model, backend=backend, enabled=True)
    assert stats["frozen_params"] > 0 and stats["remaining_trainable_params"] > 0
    assert not any(p.requires_grad for p in model[branch].parameters())
    assert all(p.requires_grad for p in model["decoder"].parameters())
    for name, key in [("other", branch), (backend, branch), (backend, "decoder")]:
        with pytest.raises(ConfigError):
            freeze(nn.ModuleDict({key: nn.Linear(2, 2)}), backend=name, enabled=True)


def test_separation(tmp_path):
    hook = module("training.few_shot").run_vocal_separation_prestep
    src, stem = tmp_path / "mix.wav", tmp_path / "stem.wav"
    src.touch()
    assert hook([src], separator_fn=None, enabled=False) == []
    for fn in (None, False, lambda _: tmp_path / "missing.wav", lambda _: tmp_path):
        with pytest.raises(ConfigError):
            hook([src], separator_fn=fn, enabled=True)
    stem.touch()
    assert hook([src], separator_fn=lambda _: stem, enabled=True) == [stem]


def test_spectral_metrics():
    diag = module("training.few_shot").compute_delta_w_spectral_diagnostics
    m = layer()
    keys = "max_spectral_norm mean_effective_rank total_frobenius_norm mean_top_k_energy_ratio".split()
    for active, expected in [(False, [0] * 4), (True, [3.0, 2.0, 18**0.5, 0.5])]:
        if active:
            with torch.no_grad():
                m.lora_A.copy_(torch.eye(2, 4))
                m.lora_B.copy_(2 * torch.eye(4, 2))
        result = diag(nn.Sequential(m), top_k=1)
        assert result["layer_count"] == 1
        assert [result[k] for k in keys] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("single", [True, False])
def test_gradient_update_is_atomic(single):
    first, second = layer(), layer()
    for factor in (first.lora_A, first.lora_B, second.lora_A, second.lora_B):
        factor.grad = torch.ones_like(factor)
    second.lora_A.grad[0, 0] = float("nan")
    if single:
        second.lora_B.grad = None
    with pytest.raises(ConfigError, match="Non-finite"):
        module().apply_lora_pro_gradients(nn.ModuleList([first, second]))
    for factor in (first.lora_A, first.lora_B):
        assert torch.equal(factor.grad, torch.ones_like(factor))


def test_shared_lora_parameters():
    first, second = layer(), layer()
    model = nn.ModuleList([first, second])
    second.lora_A = first.lora_A
    with pytest.raises(ConfigError):
        module().discover_lora_pro_pairs(model)
    second.lora_B = first.lora_B
    assert len(module().discover_lora_pro_pairs(model)) == 1
    second.scaling *= 2
    with pytest.raises(ConfigError):
        module().discover_lora_pro_pairs(model)


def test_rank_deficient_gram_preserves_ridge():
    a = torch.eye(2)
    b = torch.tensor([[8., 8.], [0., 0.]])
    ga = torch.tensor([[1., 0.], [-1., 0.]])
    out_a, out_b = module().lora_pro_equivalent_gradients(a, b, ga, torch.zeros_like(b), eps=1e-6)
    # Along the null direction, preconditioning scales by 1/eps and X cancels most of it.
    torch.testing.assert_close(out_a, ga * (2 / (1 + 2e-6)))
    assert torch.isfinite(out_b).all()


def test_native_lora_pro_optimizer_routes():
    from arrietty.training import music_ar, music_flow, music_vocal

    cfg = SimpleNamespace(lora=pro_config(), trainer=SimpleNamespace(backend="yue2", learning_rate=0.01, optimizer_type="adamw"))
    assert not cfg.lora.adapter_options()
    assert music_flow.native_requested(cfg)
    for create in (music_ar.adamw, music_vocal.optimizer):
        model = layer()
        assert isinstance(create(model, cfg, model.parameters()), module().LoRAProOptimizer)


def test_invalid_safe_crop_override():
    for crop in (0, 10):
        with pytest.raises(ConfigError):
            module("training.few_shot").resolve_few_shot_preset(
                "micro_5_15", overrides={"max_safe_crop_seconds": -1, "max_crop_seconds": crop},
            )
