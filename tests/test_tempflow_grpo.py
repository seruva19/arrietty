"""Temporal noise weighting, rollout replay and policy dispatch."""

import math
from contextlib import contextmanager
from dataclasses import asdict, fields
from types import SimpleNamespace as NS

import pytest
import torch

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import PreferencePolicy, music_policies
from arrietty.training import flow_grpo as grpo
from arrietty.training.music_flow import FlowTraining


@pytest.mark.parametrize("section", ["acemusic_flash", "preference_rl", "both", "lora"])
def test_flash_run_config_rejects_unsupported_training(section):
    from arrietty.config_run import RunConfig

    payload = dict(
        project_name="flash", output_dir="output", dataset=dict(manifest_csv="train.csv"),
        trainer=dict(backend="acemusic_flash", model_variant="acemusic_flash_bf16", checkpoints_dir="checkpoints"),
        acemusic_flash=dict(training_target="dit"),
    )
    if section == "lora":
        payload["lora"] = dict(lora_pro_enabled=True)
    else:
        if section == "both":
            payload["preference_rl"] = dict(preference_rl_enabled=True, dit_preference_algo="flow_grpo")
            section = "acemusic_flash"
        payload.setdefault(section, {}).update(
            preference_rl_enabled=True, dit_preference_algo="flow_grpo", grpo_mode="tempflow_grpo",
        )
    with pytest.raises(ConfigError, match="lora_pro_enabled" if section == "lora" else "tempflow_grpo"):
        RunConfig.from_dict(payload)


def test_temporal_weights():
    assert hasattr(grpo, "temporal_noise_weights"), "Missing temporal noise weights"
    fn = grpo.temporal_noise_weights
    t = torch.tensor([1.0, 0.75, 0.4, 0.1])
    raw = 0.2 + 0.8 * t**3
    w = fn(t, decay=3, min_weight=0.2)
    torch.testing.assert_close(w, raw / raw.mean())
    assert w.mean().item() == pytest.approx(1) and (w[:-1] > w[1:]).all() and w[-1] > 0
    assert fn(t[:1]).item() == 1
    torch.testing.assert_close(fn(torch.tensor([2.0, -1.0])), torch.tensor([1.0, 0.1]) / 0.55)
    for values in ([], [float("inf")], [float("nan")], [True]):
        with pytest.raises(ConfigError):
            fn(torch.tensor(values))
    with pytest.raises(ConfigError):
        fn(torch.zeros(3), min_weight=0)
    for key, invalid in dict(decay=[0, -1], min_weight=[-0.1, 1]).items():
        for v in invalid + [True, float("nan"), float("inf")]:
            with pytest.raises(ConfigError):
                fn(t, **{key: v})


DEFAULTS = dict(
    grpo_mode="legacy_single_step",
    grpo_temporal_decay=2.0,
    grpo_min_temporal_weight=0.1,
    grpo_branch_steps=4,
    grpo_diversity_penalty_weight=0.05,
    grpo_ode_solver="euler",
)


def require_policy():
    missing = DEFAULTS.keys() - {f.name for f in fields(PreferencePolicy)}
    assert not missing, f"Missing GRPO policy fields {sorted(missing)}"


def test_policy_validation(tmp_path):
    require_policy()
    assert DEFAULTS.items() <= asdict(PreferencePolicy()).items()
    for key, values in dict(
        grpo_mode=["other"],
        grpo_ode_solver=["rk4"],
        grpo_branch_steps=[0, 2.5, 2.0],
        grpo_temporal_decay=[0, -1],
        grpo_min_temporal_weight=[-0.1, 1],
        grpo_diversity_penalty_weight=[-0.1],
    ).items():
        for bad in values + [True, "2", float("nan"), float("inf")]:
            with pytest.raises(ConfigError):
                music_policies({"preference_rl": {key: bad}}, tmp_path)


@pytest.mark.parametrize("mode", ["mix_grpo", "tempflow_grpo"])
def test_dispatch(mode, tmp_path, monkeypatch):
    require_policy()
    raw = dict(
        preference_rl_enabled=True,
        dit_preference_algo="flow_grpo",
        grpo_mode=mode,
        grpo_temporal_decay=3.0,
        grpo_min_temporal_weight=0.2,
        grpo_branch_steps=2,
        grpo_diversity_penalty_weight=0.3,
        grpo_ode_solver="midpoint",
    )
    policy = music_policies({"preference_rl": raw}, tmp_path)["preference_rl"]
    expected = dict(
        mode=mode, ode_solver="midpoint", diversity_penalty_weight=0.3, group_size=4, clip=0.2, kl_weight=0.1
    )
    if mode == "mix_grpo":
        expected.update(sde_window_size=2)
    else:
        expected.update(branch_steps=2, temporal_decay=3.0, min_temporal_weight=0.2)
    monkeypatch.setattr(grpo, "generalized_flow_grpo_step", lambda *a, **kw: kw)
    assert expected.items() <= policy.objective("dit")().items()
    cfg = NS(preference_rl=policy, lora=NS(bias="none"), trainer=NS(backend="tangoflux"))
    flow = FlowTraining(cfg, None, NS())
    assert expected.items() <= flow.grpo_step(None, None, None, None, sampler=None).items()


def test_flash_rejects_unsupported_mode(monkeypatch):
    require_policy()
    from arrietty.training import acemusic_flash_preference as flash

    monkeypatch.setattr(flash, "flow_grpo_step", lambda *a, **k: pytest.fail("silent legacy fallback"))
    section = NS(
        dit_preference_algo="flow_grpo",
        grpo_mode="tempflow_grpo",
        dit_max_audio_frames=4,
        flow_grpo_max_seconds=1,
        flow_grpo_group_size=2,
        dit_steps=4,
        anchor_alpha=0.1,
    )
    x = torch.zeros(4, 2)
    sample = dict(latents=x, music_tokens=x, prompt_h=x, lyric_h=x)
    with pytest.raises(ConfigError):
        flash._PreferenceBatches.dit_loss(
            NS(scorer=None),
            None,
            x,
            (NS(weight=1, prompt="", lyrics=""), ["a"]),
            section,
            None,
            {},
            lambda _: sample,
            index=0,
        )


def run(monkeypatch, fn, rewards, *, collapse=False, reference=False, **kw):
    monkeypatch.setattr(grpo, "score_for_preference", lambda scorer, clips, **k: [NS(score=r) for r in rewards])
    p = torch.tensor(0.3, requires_grad=True)
    disabled = False

    @contextmanager
    def disable(_):
        nonlocal disabled
        disabled = reference
        try:
            yield
        finally:
            disabled = False

    def velocity(x, t):
        return torch.zeros_like(x) if disabled else p * (torch.ones_like(x) if collapse else x)

    loss, metrics = fn(
        None,
        velocity,
        torch.zeros(2, 8),
        lambda x: x,
        None,
        steps=5,
        group_size=len(rewards),
        generator=torch.Generator().manual_seed(43),
        disable_adapters_fn=disable,
        return_metrics=True,
        **kw,
    )
    assert torch.isfinite(loss) and all(math.isfinite(v) for v in metrics.values())
    loss.backward()
    assert torch.isfinite(p.grad)
    return loss.item(), p.grad.item(), metrics


@pytest.mark.parametrize("mode", ["legacy_single_step", "mix_grpo"])
def test_seeded_parity(monkeypatch, mode):
    def sampler(velocity, x, *, steps, solver, generator):
        for t in torch.linspace(1.0, 0.0, steps + 1)[:-1]:
            x = x - velocity(x, t) / steps + torch.randn(x.shape, generator=generator) * 0.2
        return x

    fn = grpo.generalized_flow_grpo_step
    if mode == "legacy_single_step":
        expected = run(monkeypatch, fn, [0, 1], sampler=sampler)
        actual = run(monkeypatch, fn, [0, 1], mode=mode, sampler=sampler)
        policy = PreferencePolicy(preference_rl_enabled=True, dit_preference_algo="flow_grpo", grpo_group_size=2)
        assert run(monkeypatch, policy.objective("dit"), [0, 1], sampler=sampler) == expected
    else:
        expected = run(monkeypatch, grpo.mix_grpo_step, [0, 1], sde_window_size=2, diversity_penalty_weight=0.0)
        actual = run(monkeypatch, fn, [0, 1], mode=mode, sde_window_size=2)
    assert actual == expected and actual[1] != 0


def step():
    assert hasattr(grpo, "tempflow_grpo_step"), "TempFlow-GRPO step missing"
    return grpo.tempflow_grpo_step


@pytest.mark.parametrize("group,branches,solver", [(2, 1, "euler"), (3, 2, "midpoint"), (4, 9, "euler")])
def test_trajectory(monkeypatch, group, branches, solver):
    fn = step()
    n = min(branches, 4)
    rewards = list(range(group))
    args = dict(branch_steps=branches, ode_solver=solver)
    actual = run(monkeypatch, fn, rewards, **args)
    assert actual == run(monkeypatch, grpo.generalized_flow_grpo_step, rewards, mode="tempflow_grpo", **args)
    value, grad, m = actual
    assert grad != 0 and m["tempflow_grpo_loss"] == pytest.approx(value)
    assert m["branch_steps"] == n and m["replayed_transitions"] == group * n
    assert abs(m["advantage_mean"]) < 1e-5 and abs(m["advantage_std"] - 1) < 1e-3
    assert -1.00001 <= m["mean_group_cosine"] <= 1.00001
    assert value == pytest.approx(
        m["policy_loss"] + m["effective_kl_weight"] * m["mean_kl"] + 0.05 * m["diversity_penalty"], abs=1e-6
    )
    ts = torch.linspace(1, 0, 6)[:n]
    weights = 0.1 + 0.9 * ts.square()
    weights /= weights.mean()
    assert m["early_step_weight"] == pytest.approx(weights[0].item())
    assert m["late_step_weight"] == pytest.approx(weights[-1].item())
    assert (m["early_step_weight"] > m["late_step_weight"]) == (n >= 2)
    # Instrument the actual rollout before the first replay. ODE steps never invoke SDE drift.
    drift_times = []
    terms = []

    def drift(x, t, v):
        drift_times.append(float(t))
        return x + (2 - t) * v

    def objective(ratios, advantages, clip):
        expected = torch.arange(group, dtype=torch.float)
        torch.testing.assert_close(advantages, (expected - expected.mean()) / expected.std(unbiased=False))
        terms.append(len(terms) + 1.0)
        return ratios.mean() + terms[-1]

    _, _, observed = run(monkeypatch, fn, rewards, drift_fn=drift, clipped_policy_loss_fn=objective, **args)
    assert drift_times[: group * n] == pytest.approx(ts.tolist() * group)
    assert len(terms) == n
    assert observed["policy_loss"] == pytest.approx((weights * torch.tensor(terms)).mean().item())


def test_ode_continuation_and_trace_validation(monkeypatch):
    fn = step()

    def sampler(velocity, x, *, steps, sde_window, step_trace, generator, **kwargs):
        assert sde_window == (0, 2)
        for i in range(steps):
            t = torch.tensor(1 - i / steps)
            v = velocity(x, t)
            nxt = x - v / steps
            if i < 2:
                nxt = x - (x + (2 - t) * v) / steps + (2 * t / steps).sqrt() * torch.randn(x.shape, generator=generator)
            step_trace.append((x, float(t), v, nxt, -1 / steps, i < 2))
            x = nxt
        if fault == "flag":
            step_trace[0] = (*step_trace[0][:5], False)
        elif fault == "arity":
            step_trace[0] = step_trace[0][:5]
        elif fault == "length":
            step_trace.pop()
        return x

    fault = None
    assert run(monkeypatch, fn, [1, 2], branch_steps=2, sampler=sampler)[2]["replayed_transitions"] == 4
    for fault in ("flag", "arity", "length"):
        with pytest.raises(ConfigError):
            run(monkeypatch, fn, [1, 2], branch_steps=2, sampler=sampler)
    with pytest.raises(ConfigError):
        run(monkeypatch, fn, [1])
    for solver in ("euler", "midpoint"):
        trace = []

        def velocity(x, t):
            trace.append((x.clone(), float(t)))
            return 0.3 * x

        def decode(x):
            expected = trace[2][0]
            for _ in range(3):
                expected = expected * (0.94 if solver == "euler" else 1 - 0.06 + 0.06**2 / 2)
            torch.testing.assert_close(x, expected)
            assert len(trace) == (5 if solver == "euler" else 8)
            trace.clear()
            return x

        monkeypatch.setattr(grpo, "score_for_preference", lambda *a, **kw: [NS(score=i) for i in range(2)])
        fn(
            None,
            velocity,
            torch.zeros(2, 8),
            decode,
            None,
            steps=5,
            branch_steps=2,
            group_size=2,
            generator=torch.Generator().manual_seed(42),
            ode_solver=solver,
        )


def test_reward_guard_and_regularizers(monkeypatch):
    fn = step()
    for rewards in ([1.0, 1.0], [1.0, 1.0 + 5e-7]):
        _, grad, m = run(monkeypatch, fn, rewards, diversity_penalty_weight=0.0)
        assert m["advantage_mean"] == m["advantage_std"] == grad == 0
    _, _, low = run(monkeypatch, fn, [0, 1], target_kl=0.1)
    _, _, high = run(monkeypatch, fn, [0, 1], target_kl=1e-8, reference=True)
    assert low["effective_kl_weight"] == pytest.approx(0.05)
    assert high["effective_kl_weight"] == pytest.approx(0.2)
    _, _, collapsed = run(monkeypatch, fn, [0, 1], collapse=True)
    assert collapsed["diversity_penalty"] > low["diversity_penalty"]
