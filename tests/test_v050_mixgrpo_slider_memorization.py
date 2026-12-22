from __future__ import annotations

import contextlib
import time

import numpy as np
import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.data import duplicate_audit
from arrietty.training import audio_metrics, flow_grpo, multilora, slider_training


def _stereo_signal(freqs: tuple[float, ...], seconds: float = 1.0, sr: int = 48000, amp: float = 0.2, stereo_diff: float = 0.0) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    left = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) * amp
    right = sum(np.sin(2.0 * np.pi * f * t + stereo_diff) for f in freqs) * amp
    return np.stack((left, right), axis=0).astype(np.float32)


def test_lufs_match_audio_and_audible_delta_gate():
    sr = 48000
    base = _stereo_signal((120.0, 600.0, 6000.0), seconds=1.5, sr=sr, amp=0.05)
    # Loudness-only gain (+9 dB) must be neutralized by LUFS matching -> fails audible delta gate.
    louder_same = base * (10.0 ** (9.0 / 20.0))
    matched_a = audio_metrics.lufs_match_audio(base, sample_rate=sr, target_lufs=-18.0)
    matched_b = audio_metrics.lufs_match_audio(louder_same, sample_rate=sr, target_lufs=-18.0)
    assert abs(audio_metrics.measure_lufs(matched_a, sample_rate=sr) + 18.0) <= 0.5
    assert abs(audio_metrics.measure_lufs(matched_b, sample_rate=sr) + 18.0) <= 0.5

    rep_gain_only = audio_metrics.audible_delta_report(base, louder_same, sr)
    assert rep_gain_only["audible_pass"] is False
    assert rep_gain_only["below_audible_threshold"] is True
    assert rep_gain_only["warning"] == "below_audible_threshold"
    assert rep_gain_only["max_abs_band_delta_db"] < 0.5

    # Genuine high-band boost (> 3 dB in High) must pass the >= 1.5 dB audible gate & raise centroid.
    bright = _stereo_signal((120.0, 600.0), seconds=1.5, sr=sr, amp=0.05) + _stereo_signal((7500.0,), seconds=1.5, sr=sr, amp=0.25)
    rep_bright = audio_metrics.audible_delta_report(base, bright, sr)
    assert rep_bright["audible_pass"] is True
    assert rep_bright["warning"] is None
    assert rep_bright["band_delta_db"]["high"] >= 1.5
    assert rep_bright["spectral_centroid_delta_hz"] > 500.0

    # Clipped candidate must be soft-limited to <= -1 dBTP after matching.
    clipped = np.clip(base * 50.0, -1.0, 1.0)
    rep_clip = audio_metrics.audible_delta_report(base, clipped, sr)
    assert rep_clip["cand_peak_after_db"] <= -0.95


def test_on_manifold_concept_slider_base_rollout_and_paired_latents():
    torch.manual_seed(11)

    class TinyFlowDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 4, bias=False)

        def forward(self, x_t, t, cond):
            return self.proj(torch.cat([x_t, cond.expand(x_t.shape[0], -1)], dim=-1))

    pairs = [slider_training.SliderContrastPair(positive_prompt="bright", negative_prompt="dark", neutral_anchor="neutral")]
    conds = {
        "bright": torch.tensor([[1.0, 0.5, -0.5, 0.2]]),
        "dark": torch.tensor([[-1.0, -0.5, 0.5, -0.2]]),
        "neutral": torch.tensor([[0.2, 0.1, 0.1, 0.2]]),
    }

    # 1) Base-rollout on-manifold mode with target_scale=3.5 and rsLoRA + Prodigy defaults.
    m1 = TinyFlowDenoiser()
    cfg1 = slider_training.SliderConfig(
        rank=4, alpha=4.0, target_scale=3.5, dop_weight=0.2, steps=40,
        learning_rate=0.5, optimizer_type="prodigy", use_rslora=True,
        latent_source="base_rollout", rollout_steps=3, min_delta_norm_check=0.05,
    )
    res1 = slider_training.train_slider_adapter(
        m1,
        lambda x, t, c: m1(x, t, c),
        pairs,
        cfg1,
        encode_prompt=lambda text: conds[text],
        latent_shape=(1, 4),
        target_modules=["proj"],
    )
    assert res1["latent_source"] == "base_rollout"
    assert res1["metadata"]["use_rslora"] is True
    assert res1["metadata"]["scale_range"] == [-4.0, 4.0]
    assert res1["final_loss"] < res1["initial_loss"] * 0.5
    assert res1["final_delta_norm"] > 0.05
    assert res1["amplitude_calibration_ok"] is True

    # 2) Paired real-audio latent mode.
    m2 = TinyFlowDenoiser()
    x_pos = torch.tensor([[0.8, 0.6, 0.4, 0.2]])
    x_neg = torch.tensor([[-0.6, -0.4, -0.2, 0.1]])
    cfg2 = slider_training.SliderConfig(
        rank=4, alpha=4.0, target_scale=2.5, dop_weight=0.1, steps=35,
        learning_rate=0.05, optimizer_type="adamw", latent_source="paired_latents",
    )
    res2 = slider_training.train_slider_adapter(
        m2,
        lambda x, t, c: m2(x, t, c),
        pairs,
        cfg2,
        encode_prompt=lambda text: conds[text],
        latent_shape=(1, 4),
        target_modules=["proj"],
        paired_latents=[(x_pos, x_neg)],
    )
    assert res2["latent_source"] == "paired_latents"
    assert res2["final_loss"] < res2["initial_loss"] * 0.6

    with pytest.raises(ConfigError, match="target_scale"):
        slider_training.SliderConfig(target_scale=4.5)


def test_mix_grpo_sliding_window_replay_and_diversity_penalty():
    class TinyVelocityModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, 2))

    model = TinyVelocityModel()

    def velocity(x, t):
        return -0.5 * x + model.w * (1.0 - 0.2 * t)

    class FakeScorer:
        def score(self, clips, *, prompt="", lyrics=""):
            class _R:
                def __init__(self, s):
                    self.score = s
                    self.breakdown = {"a": s, "b": s * 0.5}

            return [_R(float(c.mean().item())) for c in clips]

    initial = torch.zeros(4, 2)
    loss, metrics = flow_grpo.mix_grpo_step(
        model,
        velocity,
        initial,
        lambda z: torch.randn(2, 4000) + z.mean(),
        FakeScorer(),
        group_size=4,
        steps=15,
        sde_window_size=4,
        ode_solver="midpoint",
        diversity_penalty_weight=0.1,
        target_kl=0.5,
        max_seconds=2.0,
        sample_rate=4000,
        latent_fps=5.0,
        generator=torch.Generator().manual_seed(42),
        disable_adapters_fn=lambda _m: contextlib.nullcontext(),
        return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert metrics["sde_window_size"] == 4.0
    assert metrics["replayed_transitions"] == 16.0  # 4 clips * 4 window transitions (4x vs 1-step)
    assert metrics["sde_step_reduction_pct"] == pytest.approx(73.33, abs=0.1)
    assert metrics["diversity_penalty"] >= 0.0
    loss.backward()
    assert model.w.grad is not None and torch.isfinite(model.w.grad).all() and model.w.grad.norm() > 0


def test_memorization_vendi_radar_amg_constraint_and_chunked_dedup():
    sr = 16000
    train_a = _stereo_signal((261.63, 329.63, 392.0), seconds=1.0, sr=sr, amp=0.2)
    train_b = _stereo_signal((293.66, 369.99, 440.0), seconds=1.0, sr=sr, amp=0.2)
    novel = _stereo_signal((246.94, 311.13, 369.99, 587.33), seconds=1.0, sr=sr, amp=0.2)

    assert audio_metrics.compute_chromagram_similarity(train_a, train_a, sample_rate=sr) > 0.99
    assert audio_metrics.compute_chromagram_similarity(train_a, novel, sample_rate=sr) < 0.75

    # Vendi score: 1.0 on identical collapsed vectors, ~N on orthogonal basis.
    collapsed = np.ones((5, 8), dtype=np.float64)
    assert audio_metrics.compute_vendi_score(collapsed) == pytest.approx(1.0, abs=1e-4)
    ortho = np.eye(5, dtype=np.float64)
    assert audio_metrics.compute_vendi_score(ortho) == pytest.approx(5.0, abs=1e-4)

    probe_copy = audio_metrics.train_set_memorization_probe(
        [train_a, train_a, train_a], [train_a, train_b], sample_rate=sr, memorization_alert_threshold=0.90
    )
    assert probe_copy["memorization_alert"] is True
    assert probe_copy["diversity_collapse_alert"] is True
    assert probe_copy["max_memorization"] > 0.95

    tracker = audio_metrics.GeneralizationCheckpointTracker(memorization_lambda=0.8)
    tracker.record(100, style_fidelity=0.72, memorization_score=0.30, vendi_score=3.8, checkpoint_path="ckpt-100")
    tracker.record(200, style_fidelity=0.88, memorization_score=0.35, vendi_score=3.5, checkpoint_path="ckpt-200")
    tracker.record(400, style_fidelity=0.92, memorization_score=0.92, vendi_score=1.4, checkpoint_path="ckpt-400")
    assert tracker.best_generalization is not None
    assert tracker.best_generalization["step"] == 200

    # Inference-time AMG/RG constraint repels early-step latents close to training references.
    train_lat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    hook = multilora.make_anti_memorization_constraint(train_lat, strength=0.35, early_t_min=0.4, sim_threshold=0.85)
    near_copy = torch.tensor([[0.99, 0.1, 0.05, 0.0]])
    repelled = hook(near_copy, 0.7)
    sim_before = float(torch.nn.functional.cosine_similarity(near_copy, train_lat[:1]).item())
    sim_after = float(torch.nn.functional.cosine_similarity(repelled, train_lat[:1]).item())
    assert sim_after < sim_before
    assert repelled.norm().item() == pytest.approx(near_copy.norm().item(), rel=1e-4)
    # Late steps (t < early_t_min) must remain untouched.
    torch.testing.assert_close(hook(near_copy, 0.2), near_copy)

    # Works seamlessly inside sample_dit_flow(..., constraint=hook).
    flow_out = multilora.sample_dit_flow(lambda x, _t: -0.1 * x, near_copy.clone(), steps=5, solver="euler", constraint=hook)
    assert torch.isfinite(flow_out).all()

    # Duplicate audit supports max_rows >= 10000 and chunked_cosine_duplicate_search handles tiled search cleanly.
    validated = duplicate_audit.validate_duplicate_audit_params({"max_rows": 12000, "method": "perceptual_chroma_fp"})
    assert validated["max_rows"] == 12000

    rng = np.random.default_rng(7)
    vecs = rng.normal(0.0, 1.0, size=(1200, 64)).astype(np.float32)
    vecs[900] = vecs[12] + rng.normal(0.0, 0.01, size=64).astype(np.float32)
    vecs[1150] = vecs[600] + rng.normal(0.0, 0.01, size=64).astype(np.float32)
    t0 = time.perf_counter()
    hits = duplicate_audit.chunked_cosine_duplicate_search(vecs, threshold=0.95, chunk_size=512)
    assert time.perf_counter() - t0 < 2.0
    found = {(u, v) for u, v, _ in hits}
    assert (12, 900) in found and (600, 1150) in found


def test_mixgrpo_production_hybrid_sampler_and_legacy_parity():
    from arrietty.config_base import ConfigError
    from arrietty.training.acemusic_flash_preference import flow_grpo_step

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, 2))

    model = TinyModel()

    def velocity(x, t):
        return -0.25 * x + model.w * (1.0 - 0.1 * t)

    class FakeScorer:
        def score(self, clips, *, prompt="", lyrics=""):
            class _R:
                def __init__(self, s):
                    self.score = s
                    self.breakdown = {"a": s, "b": s * 0.5}
            return [_R(float(c.mean().item())) for c in clips]

    initial = torch.zeros(4, 2)
    # 1) Production sample_dit_flow with mode='mix_grpo' executes genuine hybrid SDE/ODE counts.
    loss, metrics = flow_grpo_step(
        model,
        velocity,
        initial,
        lambda z: torch.randn(2, 4000) + z.mean(),
        FakeScorer(),
        group_size=3,
        steps=15,
        mode="mix_grpo",
        sde_window_size=4,
        ode_solver="midpoint",
        return_metrics=True,
        generator=torch.Generator().manual_seed(17),
    )
    assert torch.isfinite(loss)
    assert metrics["sde_steps"] == 4.0
    assert metrics["ode_steps"] == 11.0
    assert metrics["sde_step_reduction_pct"] == pytest.approx(73.33, abs=0.1)

    # 2) Non-hybrid custom sampler (no sde_window param) must be rejected by mix_grpo_step.
    def legacy_only_sampler(rollout, noise, *, steps, solver, generator):
        return noise

    with pytest.raises(ConfigError, match="sde_window"):
        flow_grpo.mix_grpo_step(
            model,
            velocity,
            initial,
            lambda z: torch.randn(2, 4000),
            FakeScorer(),
            sampler=legacy_only_sampler,
            group_size=2,
            steps=4,
            sde_window_size=2,
            max_seconds=2.0,
            sample_rate=4000,
            latent_fps=5.0,
        )

    # 3) Legacy seeded replay parity: default generalized_flow_grpo_step matches explicit legacy_single_step.
    l_default = flow_grpo.generalized_flow_grpo_step(
        model,
        velocity,
        initial,
        lambda z: torch.zeros(2, 4000) + z.mean(),
        FakeScorer(),
        sampler=multilora.sample_dit_flow,
        group_size=3,
        steps=5,
        max_seconds=2.0,
        sample_rate=4000,
        latent_fps=5.0,
        generator=torch.Generator().manual_seed(99),
        disable_adapters_fn=lambda _m: contextlib.nullcontext(),
    )
    l_explicit = flow_grpo.generalized_flow_grpo_step(
        model,
        velocity,
        initial,
        lambda z: torch.zeros(2, 4000) + z.mean(),
        FakeScorer(),
        sampler=multilora.sample_dit_flow,
        mode="legacy_single_step",
        group_size=3,
        steps=5,
        max_seconds=2.0,
        sample_rate=4000,
        latent_fps=5.0,
        generator=torch.Generator().manual_seed(99),
        disable_adapters_fn=lambda _m: contextlib.nullcontext(),
    )
    torch.testing.assert_close(l_default, l_explicit)


def test_duplicate_audit_129_identical_and_exact_match_anti_memorization():
    # 129 identical fingerprints exceed the 128 LSH chunk boundary -> must still find all 129*128/2 = 8256 pairs!
    identical = np.tile(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), (129, 1))
    lsh_pairs = duplicate_audit.deduplicate_chroma_fingerprints(identical, threshold=0.95)
    tiled_pairs = duplicate_audit.chunked_cosine_duplicate_search(identical, threshold=0.95, chunk_size=64)
    assert len(lsh_pairs) == 129 * 128 // 2
    assert len(tiled_pairs) == 129 * 128 // 2

    # Exact-match anti-memorization at strength=0.5 must NOT collapse to zero and must preserve L2 norm.
    ref = torch.tensor([[3.0, 4.0, 0.0, 0.0]])  # norm = 5.0
    hook = multilora.make_anti_memorization_constraint(ref, strength=0.5, early_t_min=0.4, sim_threshold=0.85)
    exact_copy = ref.clone()
    repelled = hook(exact_copy, 0.8)
    assert torch.isfinite(repelled).all()
    assert repelled.norm().item() == pytest.approx(5.0, rel=1e-4)
    cos_after = float(torch.nn.functional.cosine_similarity(repelled, ref).item())
    assert cos_after < 0.85
