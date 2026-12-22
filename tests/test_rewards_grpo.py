from __future__ import annotations

import json
import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from arrietty.artifact_contracts import AudioRef, Provenance
from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import PreferencePolicy, RewardPolicy
from arrietty.graph_catalog_audio import utility_node_definitions
from arrietty.training import audio_metrics, audio_utilities, flow_grpo, rewards


def test_fad_and_kid_metrics():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=(24, 8))
    assert audio_metrics.compute_fad(ref, ref) == 0.0
    shifted = ref + 2.0
    fad_diff = audio_metrics.compute_fad(ref, shifted)
    assert fad_diff > 10.0
    kid_same = audio_metrics.compute_kid(ref, ref)
    kid_diff = audio_metrics.compute_kid(ref, shifted)
    assert kid_diff > kid_same + 1.0

    waves = [rng.normal(0.0, 0.2, size=(2, 48000)).astype(np.float32) for _ in range(3)]
    emb = audio_metrics.extract_spectral_embeddings(waves)
    assert emb.shape == (3, 32)
    stats = audio_metrics.distribution_metrics(emb, emb)
    assert stats["fad"] == 0.0
    assert "kid" in stats


def test_tunejury_licensing_policy():
    pol_default = RewardPolicy(reward_components=("dsp_loudness", "tunejury"))
    assert "tunejury" in pol_default.reward_components
    with pytest.raises(ConfigError):
        RewardPolicy(reward_components=("dsp_loudness", "tunejury_full"), allow_non_commercial_rewards=False)
    pol_nc = RewardPolicy(reward_components=("dsp_loudness", "tunejury_full"), allow_non_commercial_rewards=True)
    assert "tunejury_full" in pol_nc.reward_components

    cfg = rewards.RewardConfig(reward_components=("dsp_loudness", "tunejury"))
    scorer = rewards.CompositeRewardScorer(cfg, hooks={"tunejury": lambda wave: 0.75})
    audio = torch.randn(2, 24000) * 0.1
    results = scorer.score([audio, audio * 0.5])
    assert len(results) == 2
    assert results[0].breakdown["tunejury"] == pytest.approx(0.75)


def test_generalized_flow_grpo_step_and_policy():
    pol = PreferencePolicy(preference_rl_enabled=True, dit_preference_algo="flow_grpo", grpo_group_size=3, grpo_clip=0.2, grpo_kl_weight=0.05)
    assert callable(pol.objective("dit"))

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

    model = TinyModel()

    def velocity(x, t):
        return -x + model.w

    def fake_sampler(rollout, noise, *, steps, solver, generator):
        x = noise
        ts = torch.linspace(1.0, 0.0, steps, device=noise.device)
        for i in range(steps - 1):
            t, u = ts[i], ts[i + 1]
            v = rollout(x, t)
            dt = u - t
            x = x + dt * (x + (2 - t) * v) + torch.sqrt(-2 * t * dt) * torch.randn_like(x)
        rollout(x, ts[-1])
        return x

    class FakeScorer:
        def score(self, clips, *, prompt="", lyrics=""):
            class _R:
                def __init__(self, s):
                    self.score = s
                    self.breakdown = {"a": s, "b": s * 0.5}
            return [_R(float(c.mean().item())) for c in clips]

    initial = torch.zeros(4, 2)
    loss = flow_grpo.generalized_flow_grpo_step(
        model,
        velocity,
        initial,
        lambda z: torch.randn(2, 4000) + z.mean(),
        FakeScorer(),
        sampler=fake_sampler,
        group_size=3,
        steps=4,
        max_seconds=2.0,
        sample_rate=4000,
        latent_fps=5.0,
        generator=torch.Generator().manual_seed(123),
        disable_adapters_fn=lambda _m: torch.enable_grad() if False else __import__("contextlib").nullcontext(),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.w.grad is not None and torch.isfinite(model.w.grad)


def test_reward_judge_and_best_of_n_utility_nodes(tmp_path):
    defs = utility_node_definitions()
    assert "audio_reward_judge" in defs
    assert "best_of_n_select" in defs

    rng = np.random.default_rng(1)
    loud = np.clip(rng.normal(0.0, 0.18, size=(48000, 2)), -0.9, 0.9).astype(np.float32)
    quiet = np.zeros((48000, 2), dtype=np.float32)
    quiet[:, :] = 1e-4
    p1 = tmp_path / "cand1.wav"
    p2 = tmp_path / "cand2.wav"
    sf.write(p1, loud, 48000)
    sf.write(p2, quiet, 48000)
    prov = Provenance(source="test")
    inputs = [
        (None, AudioRef(path=str(p1), sample_rate_hz=48000, channels=2, provenance=prov)),
        (None, AudioRef(path=str(p2), sample_rate_hz=48000, channels=2, provenance=prov)),
    ]

    judge_plan = audio_utilities.AudioUtilityPlan(
        node_type="audio_reward_judge",
        params={"reward_components": "dsp_loudness,dsp_stereo,dsp_structure", "emit_preference_pairs": True},
    )
    ann, audio, files = audio_utilities.execute_audio_utility(
        judge_plan, tmp_path / "judge_out", None, prov, lambda: None, upstream_inputs=inputs
    )
    assert ann.row_count == 2
    assert audio is not None
    report = json.loads((tmp_path / "judge_out" / "reward_report.json").read_text(encoding="utf-8"))
    assert report["winner"] == str(p1)
    assert (tmp_path / "judge_out" / "auto_preferences.jsonl").is_file()

    bon_plan = audio_utilities.AudioUtilityPlan(
        node_type="best_of_n_select",
        params={"reward_components": "dsp_loudness,dsp_stereo,dsp_structure", "emit_preference_pairs": True, "ranked_pairs": True},
    )
    ann2, audio2, _ = audio_utilities.execute_audio_utility(
        bon_plan, tmp_path / "bon_out", None, prov, lambda: None, upstream_inputs=inputs
    )
    assert ann2.row_count == 2
    assert audio2 is not None and audio2.path.endswith("best.wav")
    assert any(p.name == "selection_report.json" for p in (tmp_path / "bon_out").iterdir())


def test_tunejury_strict_allowlist_blocks_non_commercial_ckpt(monkeypatch):
    import sys
    import types
    import pytest
    from arrietty.config_base import ConfigError
    from arrietty.training import rewards

    fake_mod = types.SimpleNamespace(score=lambda x, **kw: 0.5)
    monkeypatch.setitem(sys.modules, "tunejury", fake_mod)
    monkeypatch.setattr(rewards, "find_spec", lambda pkg: object() if pkg == "tunejury" else None)
    monkeypatch.setenv("TUNEJURY_CHECKPOINT", "tunejury_muq_leave_MA.pt")
    with pytest.raises(ConfigError, match="not allowlisted as Apache-2.0"):
        rewards._load("tunejury", "cpu", allow_non_commercial=False)
    monkeypatch.setenv("TUNEJURY_CHECKPOINT", "A1_clap_audio_only.pt")
    fn = rewards._load("tunejury", "cpu", allow_non_commercial=False)
    assert fn(None) == 0.5
