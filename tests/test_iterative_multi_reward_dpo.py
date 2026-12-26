"""Synthetic CPU verification suite for Iterative Multi-Reward DPO (0% GPU)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.training.iterative_dpo import (
    IterativeDpoConfig,
    IterativeDpoEngine,
    ar_preference_loss,
    flow_dpo_loss,
    mr_flow_dpo_loss,
    validate_anti_circularity,
    validate_commercial_license_firewall,
)


@pytest.mark.parametrize("algo", ["dpo", "simpo", "orpo"])
def test_ar_preference_loss_forward_backward_and_ref_detachment(algo: str) -> None:
    torch.manual_seed(7)
    policy_w = torch.full((3, 6), -0.4, dtype=torch.float32, requires_grad=True)
    policy_l = torch.full((3, 6), -1.1, dtype=torch.float32, requires_grad=True)
    ref_w = torch.full((3, 6), -0.5, dtype=torch.float32, requires_grad=True)
    ref_l = torch.full((3, 6), -1.0, dtype=torch.float32, requires_grad=True)
    mask_w = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    mask_l = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)

    loss, metrics = ar_preference_loss(
        policy_w,
        policy_l,
        ref_chosen_logps=ref_w,
        ref_rejected_logps=ref_l,
        chosen_mask=mask_w,
        rejected_mask=mask_l,
        algo=algo,
        beta=0.2,
        gamma=0.1,
        orpo_lambda=0.15,
        sft_weight=0.05,
        kl_anchor_weight=0.1,
        return_metrics=True,
    )
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    loss.backward()
    assert policy_w.grad is not None and torch.isfinite(policy_w.grad).all()
    assert policy_l.grad is not None and torch.isfinite(policy_l.grad).all()
    assert policy_w.grad.abs().sum() > 0 and policy_l.grad.abs().sum() > 0
    # Reference tensors must remain strictly detached from autograd updates.
    assert ref_w.grad is None and ref_l.grad is None
    assert metrics["kl_anchor"] >= 0.0
    assert 0.0 <= metrics["implicit_accuracy"] <= 1.0


def test_ar_dpo_requires_reference_and_kl_anchor_increases_with_drift() -> None:
    policy_w = torch.tensor([-1.5, -2.0], requires_grad=True)
    policy_l = torch.tensor([-2.5, -3.0], requires_grad=True)
    with pytest.raises(ConfigError, match="ref_chosen_logps"):
        ar_preference_loss(policy_w, policy_l, algo="dpo")
    with pytest.raises(ConfigError, match="ref_chosen_logps"):
        ar_preference_loss(policy_w, policy_l, algo="simpo", kl_anchor_weight=0.2)

    ref_w = torch.tensor([-1.5, -2.0])
    ref_l = torch.tensor([-2.5, -3.0])
    _, zero_drift = ar_preference_loss(
        policy_w, policy_l, ref_chosen_logps=ref_w, ref_rejected_logps=ref_l,
        algo="dpo", kl_anchor_weight=0.5, return_metrics=True,
    )
    assert zero_drift["kl_anchor"] == pytest.approx(0.0, abs=1e-7)

    drifted_w = torch.tensor([-0.3, -0.4], requires_grad=True)
    _, high_drift = ar_preference_loss(
        drifted_w, policy_l, ref_chosen_logps=ref_w, ref_rejected_logps=ref_l,
        algo="dpo", kl_anchor_weight=0.5, return_metrics=True,
    )
    assert high_drift["kl_anchor"] > 0.5


def test_flow_dpo_and_mr_flow_dpo_gradient_flow_and_cached_ref() -> None:
    torch.manual_seed(19)
    target_w = torch.randn(4, 12, 8)
    target_l = torch.randn(4, 12, 8)
    cached_ref_w = (target_w + 0.35 * torch.randn_like(target_w)).requires_grad_(True)
    cached_ref_l = (target_l + 0.35 * torch.randn_like(target_l)).requires_grad_(True)

    pred_w = (target_w + 0.10 * torch.randn_like(target_w)).detach().requires_grad_(True)
    pred_l = (target_l + 0.50 * torch.randn_like(target_l)).detach().requires_grad_(True)
    mask = torch.ones(4, 12, dtype=torch.bool)
    mask[:, -2:] = False

    loss, metrics = mr_flow_dpo_loss(
        pred_w,
        pred_l,
        target_w,
        target_l,
        v_ref_chosen=cached_ref_w,
        v_ref_rejected=cached_ref_l,
        chosen_rewards={
            "audiobox_pq": [7.5, 8.0, 6.8, 7.2],
            "dsp_loudness": [0.9, 0.85, 0.8, 0.88],
        },
        rejected_rewards={
            "audiobox_pq": [5.1, 7.99, 4.9, 5.5],
            "dsp_loudness": [0.4, 0.84, 0.35, 0.5],
        },
        reward_weights={"audiobox_pq": 2.0, "dsp_loudness": 1.0},
        min_reward_gap=0.1,
        mask_chosen=mask,
        mask_rejected=mask,
        beta=120.0,
        sft_weight=0.2,
        kl_anchor_weight=0.15,
        return_metrics=True,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert pred_w.grad is not None and torch.isfinite(pred_w.grad).all()
    assert pred_l.grad is not None and torch.isfinite(pred_l.grad).all()
    # Masked tail frames must receive zero gradient.
    assert float(pred_w.grad[:, -2:].abs().max()) == 0.0
    assert float(pred_l.grad[:, -2:].abs().max()) == 0.0
    # Cached reference predictions must receive zero gradient.
    assert cached_ref_w.grad is None and cached_ref_l.grad is None
    assert metrics["active_pair_fraction"] == pytest.approx(0.75)
    assert metrics["mean_reward_gap"] > 0.5

    with pytest.raises(ConfigError, match="v_ref_chosen"):
        flow_dpo_loss(pred_w, pred_l, target_w, target_l)


@pytest.mark.parametrize("nc_scorer", ["songeval", "muq_mulan", "openmuq", "tunejury_full", "musecritic"])
def test_commercial_license_firewall_hard_vetoes_nc_scorers(nc_scorer: str) -> None:
    # Even when allow_non_commercial_rewards=True, commercial_profile=True must hard-reject NC scorers.
    with pytest.raises(ConfigError, match="Commercial license firewall"):
        validate_commercial_license_firewall(
            ("dsp_loudness", nc_scorer),
            commercial_profile=True,
            allow_non_commercial_rewards=True,
        )
    # Research-only profile still requires explicit allow_non_commercial_rewards=True.
    with pytest.raises(ConfigError, match="allow_non_commercial_rewards=True"):
        validate_commercial_license_firewall(
            ("dsp_loudness", nc_scorer),
            commercial_profile=False,
            allow_non_commercial_rewards=False,
        )
    allowed = validate_commercial_license_firewall(
        ("dsp_loudness", nc_scorer),
        commercial_profile=False,
        allow_non_commercial_rewards=True,
    )
    assert nc_scorer in allowed

    # Custom callable carrying CC-BY-NC-4.0 SPDX tag is also blocked in commercial profile.
    def custom_nc_hook(_cand):
        return 1.0

    custom_nc_hook.license_spdx = "CC-BY-NC-4.0"  # type: ignore[attr-defined]
    with pytest.raises(ConfigError, match="Commercial license firewall"):
        validate_commercial_license_firewall(
            {"dsp_loudness": lambda _c: 1.0, "custom_judge": custom_nc_hook},
            commercial_profile=True,
        )


def test_anti_circularity_guard_blocks_exact_and_family_overlap() -> None:
    with pytest.raises(ConfigError, match="Anti-circularity guard"):
        validate_anti_circularity(("audiobox_pq", "dsp_loudness"), ("audiobox_pq",))

    # Family-level overlap (audiobox_pq vs audiobox_music) must also be blocked.
    with pytest.raises(ConfigError, match="audiobox"):
        validate_anti_circularity(("audiobox_pq", "dsp_loudness"), ("audiobox_music",))

    report = validate_anti_circularity(("audiobox_pq", "dsp_loudness"), ("clap", "whisper_wer"))
    assert report["disjoint"] is True
    assert report["family_overlap"] == []

    override = validate_anti_circularity(
        ("audiobox_pq", "dsp_loudness"),
        ("audiobox_ce",),
        allow_circular_eval=True,
    )
    assert override["allowed_override"] is True


def test_three_phase_decoupled_engine_isolation_and_convergence() -> None:
    torch.manual_seed(42)
    cfg = IterativeDpoConfig(
        train_scorers=("audiobox_pq", "dsp_loudness"),
        eval_scorers=("clap",),
        candidates_per_prompt=4,
        min_margin=0.05,
        commercial_profile=True,
    )
    engine = IterativeDpoEngine(cfg)

    # Out-of-order calls must fail closed.
    with pytest.raises(ConfigError, match="offline_score requires completed rollout"):
        engine.run_offline_score({"audiobox_pq": lambda _c: 1.0, "dsp_loudness": lambda _c: 1.0})
    with pytest.raises(ConfigError, match="dpo_update requires completed offline_score"):
        engine.run_dpo_update(lambda _pairs: None)

    target_vel = torch.ones(1, 8, 4)
    model = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.weight.copy_(0.5 * torch.eye(4))

    def rollout_fn(prompt: str, _lyrics: str, n: int):
        candidates = []
        for idx in range(n):
            scale = 0.25 * (idx + 1)
            x_noisy = torch.full((8, 4), scale, requires_grad=True)
            with torch.no_grad():
                ref_pred = 0.5 * x_noisy
            candidates.append({
                "candidate_id": f"{prompt}_{idx}",
                "x_noisy": x_noisy,
                "quality_proxy": scale,
                "cached_reference": {"v_ref": ref_pred},
            })
        return candidates

    # Active scorer passed during rollout violates phase isolation.
    with pytest.raises(ConfigError, match="Phase isolation violation"):
        engine.run_rollout(["warm synth pad"], rollout_fn, active_scorer=object())

    engine_clean = IterativeDpoEngine(cfg)
    rolled = engine_clean.run_rollout(["warm synth pad", "acoustic guitar"], rollout_fn)
    assert len(rolled) == 8
    assert all(not cand.payload["x_noisy"].requires_grad for cand in rolled)
    assert all(cand.payload["x_noisy"].device.type == "cpu" for cand in rolled)

    # Passing active generator during offline_score violates phase isolation.
    with pytest.raises(ConfigError, match="Phase isolation violation"):
        engine_clean.run_offline_score(
            {"audiobox_pq": lambda c: float(c.payload["quality_proxy"]),
             "dsp_loudness": lambda c: float(c.payload["quality_proxy"]) * 0.8},
            active_generator=model,
        )

    # Complete clean round via run_round and verify parameter update reduces Flow-DPO loss.
    round_engine = IterativeDpoEngine(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-2)
    losses: list[float] = []

    for _ in range(3):
        pairs, step_loss = round_engine.run_round(
            [{"prompt_id": "p0", "prompt": "warm synth pad"}, {"prompt_id": "p1", "prompt": "deep bass"}],
            rollout_fn=rollout_fn,
            scorer_factory=lambda: {
                "audiobox_pq": lambda c: float(c.payload["quality_proxy"]),
                "dsp_loudness": lambda c: 0.5 + 0.5 * float(c.payload["quality_proxy"]),
            },
            update_fn=lambda scored_pairs: _flow_step(model, opt, scored_pairs, target_vel),
        )
        assert len(pairs) == 2
        losses.append(step_loss)

    assert round_engine.round_index == 3
    assert round_engine.phase_trace == ["rollout", "offline_score", "dpo_update"] * 3
    assert all(math.isfinite(val) for val in losses)
    assert losses[-1] < losses[0]


def _flow_step(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    pairs,
    target_vel: torch.Tensor,
) -> float:
    opt.zero_grad()
    xw = torch.stack([p.chosen.payload["x_noisy"] for p in pairs])
    xl = torch.stack([p.rejected.payload["x_noisy"] for p in pairs])
    rw = torch.stack([p.chosen.cached_reference["v_ref"] for p in pairs])
    rl = torch.stack([p.rejected.cached_reference["v_ref"] for p in pairs])
    tw = target_vel.expand_as(xw)
    tl = (-target_vel).expand_as(xl)
    loss = mr_flow_dpo_loss(
        model(xw),
        model(xl),
        tw,
        tl,
        v_ref_chosen=rw,
        v_ref_rejected=rl,
        chosen_rewards={
            "audiobox_pq": [p.chosen_breakdown["audiobox_pq"] for p in pairs],
            "dsp_loudness": [p.chosen_breakdown["dsp_loudness"] for p in pairs],
        },
        rejected_rewards={
            "audiobox_pq": [p.rejected_breakdown["audiobox_pq"] for p in pairs],
            "dsp_loudness": [p.rejected_breakdown["dsp_loudness"] for p in pairs],
        },
        beta=10.0,
        sft_weight=0.1,
        kl_anchor_weight=0.05,
    )
    loss.backward()
    opt.step()
    return float(loss.detach())


def test_config_serialization_and_graph_compile_round_trip(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    graph = json.loads((root / "configs/diffrhythm2/workflow-training.json").read_text(encoding="utf-8"))
    graph["nodes"].extend([
        {
            "id": "reward_scorer",
            "type": "reward_scorer",
            "params": {
                "reward_components": "audiobox_pq, dsp_loudness",
                "eval_reward_components": "clap",
            },
        },
        {
            "id": "preference_rl",
            "type": "preference_rl",
            "params": {
                "preference_rl_enabled": True,
                "lm_preference_algo": "dpo",
                "dit_preference_algo": "mr_flow_dpo",
                "iterative_dpo_enabled": True,
                "iterative_dpo_rounds": 1,
                "iterative_dpo_candidates_per_prompt": 6,
                "iterative_dpo_min_margin": 0.08,
                "dpo_beta": 0.15,
                "kl_anchor_weight": 0.2,
                "commercial_profile": True,
                "cache_reference_predictions": True,
            },
        },
    ])
    graph["edges"].extend([
        {"source": "reward_scorer", "source_port": "reward_scorer", "target": "trainer", "target_port": "reward_scorer"},
        {"source": "preference_rl", "source_port": "preference_rl", "target": "trainer", "target_port": "preference_rl"},
    ])

    compiled = compile_graph_spec(graph, tmp_path)
    cfg = compiled.config
    assert cfg.preference_rl is not None
    assert cfg.preference_rl.iterative_dpo_enabled is True
    assert cfg.preference_rl.lm_preference_algo == "dpo"
    assert cfg.preference_rl.dit_preference_algo == "mr_flow_dpo"
    assert cfg.preference_rl.iterative_dpo_rounds == 1
    assert cfg.preference_rl.dpo_beta == pytest.approx(0.15)
    assert cfg.preference_rl.kl_anchor_weight == pytest.approx(0.2)
    assert cfg.preference_rl.objective("lm") is not None
    assert cfg.preference_rl.objective("dit") is not None

    # Round-trip through RunConfig.to_dict() / from_dict().
    cfg.trainer.iterative_dpo_cache_dir = tmp_path / "dpo_cache"
    serialized = cfg.to_dict()
    assert serialized["trainer"]["iterative_dpo_cache_dir"] == str(tmp_path / "dpo_cache")
    restored = RunConfig.from_dict(serialized, base_dir=tmp_path)
    assert restored.preference_rl == cfg.preference_rl
    assert restored.trainer.iterative_dpo_cache_dir == tmp_path / "dpo_cache"

    # Cross-policy anti-circularity & NC firewall checks during RunConfig validation.
    circular_payload = cfg.to_dict()
    circular_payload["reward_scorer"]["eval_reward_components"] = ["audiobox_music"]
    with pytest.raises(ConfigError, match="Anti-circularity guard"):
        RunConfig.from_dict(circular_payload, base_dir=tmp_path)

    nc_payload = cfg.to_dict()
    nc_payload["reward_scorer"]["reward_components"] = ["dsp_loudness", "songeval"]
    nc_payload["reward_scorer"]["allow_non_commercial_rewards"] = True
    with pytest.raises(ConfigError, match="Commercial license firewall"):
        RunConfig.from_dict(nc_payload, base_dir=tmp_path)


def test_stage1_offline_rounds_guard_ar_ref_cache_and_acemusic_multi_round_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    import soundfile as sf

    from arrietty.config import load_run_config
    from arrietty.configs.music_policies import PreferencePolicy
    from arrietty.training import acemusic_flash_preference, music_ar
    from arrietty.training.preference_io import PreferencePair

    # 1. Non-rollout offline preference backends reject iterative_dpo_rounds > 1 in RunConfig.validate().
    root = Path(__file__).parents[1]
    graph = json.loads((root / "configs/diffrhythm2/workflow-training.json").read_text(encoding="utf-8"))
    graph["nodes"].extend(
        [
            {
                "id": "reward_scorer",
                "type": "reward_scorer",
                "params": {"reward_components": "audiobox_pq, dsp_loudness", "eval_reward_components": "clap"},
            },
            {
                "id": "preference_rl",
                "type": "preference_rl",
                "params": {
                    "preference_rl_enabled": True,
                    "dit_preference_algo": "mr_flow_dpo",
                    "iterative_dpo_enabled": True,
                    "iterative_dpo_rounds": 2,
                },
            },
        ]
    )
    graph["edges"].extend(
        [
            {"source": "reward_scorer", "source_port": "reward_scorer", "target": "trainer", "target_port": "reward_scorer"},
            {"source": "preference_rl", "source_port": "preference_rl", "target": "trainer", "target_port": "preference_rl"},
        ]
    )
    with pytest.raises(ConfigError, match="iterative_dpo_rounds=1"):
        compile_graph_spec(graph, tmp_path)

    # 2. music_ar.Preferences caches frozen reference log-probabilities and persists to disk.
    model = torch.nn.Linear(4, 4, bias=False)
    cache_dir = tmp_path / "ar_ref_cache"
    ar_cfg = SimpleNamespace(
        preference_rl=PreferencePolicy(
            preference_rl_enabled=True,
            lm_preference_algo="dpo",
            cache_reference_predictions=True,
        ),
        trainer=SimpleNamespace(backend="musicgen", iterative_dpo_cache_dir=cache_dir),
    )
    prefs = music_ar.Preferences(ar_cfg, model)
    pair_rec = PreferencePair("warm pad", "", tmp_path / "w.wav", tmp_path / "l.wav")
    ref_eval_calls = 0

    def _predict(row_tensor: torch.Tensor) -> torch.Tensor:
        nonlocal ref_eval_calls
        if not torch.is_grad_enabled():
            ref_eval_calls += 1
        return (model(row_tensor)).sum(dim=-1)

    r_w = torch.ones((3, 4), dtype=torch.float32)
    r_l = torch.full((3, 4), 0.25, dtype=torch.float32)
    loss_1 = prefs.example((pair_rec, [r_w, r_l]), _predict)
    assert ref_eval_calls == 2
    assert (cache_dir / "ar_reference_logps.pt").is_file()

    # Second pass reuses cached reference tensors (0 new no_grad reference calls).
    loss_2 = prefs.example((pair_rec, [r_w, r_l]), _predict)
    assert ref_eval_calls == 2
    assert math.isfinite(float(loss_1.detach())) and math.isfinite(float(loss_2.detach()))

    # Reloaded instance restores persisted reference cache from disk.
    prefs_reloaded = music_ar.Preferences(ar_cfg, model)
    _ = prefs_reloaded.example((pair_rec, [r_w, r_l]), _predict)
    assert ref_eval_calls == 2

    # 3. train_acemusic_flash_preference executes multi-round IterativeDpoEngine loop.
    flash_cfg = load_run_config(root / "configs/acemusic_flash/example.yaml")
    flash_cfg.dataset.manifest_csv = None
    flash_cfg.acemusic_flash.preference_rl_enabled = True
    flash_cfg.acemusic_flash.iterative_dpo_enabled = True
    flash_cfg.acemusic_flash.iterative_dpo_rounds = 2
    flash_cfg.acemusic_flash.iterative_dpo_candidates_per_prompt = 3
    flash_cfg.acemusic_flash.iterative_dpo_min_margin = 0.01
    flash_cfg.acemusic_flash.reward_components = ("dsp_loudness", "dsp_clipping")
    flash_cfg.acemusic_flash.eval_reward_components = ()
    flash_cfg.acemusic_flash.training_target = "dit"
    flash_cfg.acemusic_flash.dit_preference_algo = "mr_flow_dpo"

    wav_paths: list[Path] = []
    t = torch.linspace(0.0, 1.0, 24000)
    for idx, amp in enumerate((0.02, 0.10, 0.25)):
        p = tmp_path / f"roll_{idx}.wav"
        wave = torch.stack([amp * torch.sin(2 * math.pi * 220.0 * t), amp * torch.sin(2 * math.pi * 221.0 * t)], dim=-1)
        sf.write(str(p), wave.numpy(), 24000)
        wav_paths.append(p)

    update_rounds: list[Path] = []

    def _fake_train_targets(_cfg, round_dir, *_args):
        update_rounds.append(Path(round_dir))
        return {"round_dir": str(round_dir)}

    monkeypatch.setattr(acemusic_flash_preference.flash, "_train_targets", _fake_train_targets)
    run_out = tmp_path / "flash_iter_run"
    acemusic_flash_preference.train_acemusic_flash_preference(
        flash_cfg,
        run_dir=run_out,
        log_event=lambda *_a, **_kw: None,
        update_metrics=lambda *_a, **_kw: None,
        rollout_callback=lambda _prompt, _lyrics, k, _r: [
            {"audio": wav_paths[i % len(wav_paths)], "audio_path": str(wav_paths[i % len(wav_paths)])}
            for i in range(k)
        ],
    )
    assert len(update_rounds) == 2
    rounds_meta = json.loads((run_out / "iterative_dpo_rounds.json").read_text(encoding="utf-8"))
    assert rounds_meta["rounds_completed"] == 2
    assert rounds_meta["phase_trace"] == ["rollout", "offline_score", "dpo_update"] * 2
