"""Synthetic CPU verification suite for Vocal PER & Graded Multi-Constraint MIR (0% GPU)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.music_policies import FlowOptions, PreferencePolicy, RewardPolicy
from arrietty.configs.reward_validation import (
    validate_anti_circularity,
    validate_iterative_dpo_policy_pair,
)
from arrietty.graph_compile import compile_graph_spec
from arrietty.training.ab_report import ABSamplePair, generate_base_vs_best_report
from arrietty.training.music_flow import FlowTraining
from arrietty.training.rewards import CompositeRewardScorer, RewardConfig
from arrietty.training.verifiable_rewards import (
    DETERMINISTIC_SIGNAL_KEYS,
    ESTIMATED_MIR_KEYS,
    PROVENANCE_ASR_TRANSCRIPT,
    PROVENANCE_FORCED_ALIGNMENT,
    MirTargetConstraints,
    compute_vocal_per,
    normalize_phoneme_sequence,
    parse_mir_constraints_from_prompt,
    score_graded_mir,
    score_graded_mir_batch,
)


def _synth_chord_progression(
    *,
    sr: int = 48000,
    duration_s: float = 4.0,
    bpm: float = 120.0,
    chord_freqs: list[tuple[float, ...]] | None = None,
    amplitude: float = 0.28,
    phase_invert_right: bool = False,
    hard_clip_gain: float = 1.0,
    stereo_detune_hz: float = 0.8,
) -> np.ndarray:
    """Synthesize a pure-CPU stereo pulsed chord progression with rhythmic attacks."""
    if chord_freqs is None:
        # C major -> A minor -> F major -> G major
        chord_freqs = [
            (261.63, 329.63, 392.00),
            (220.00, 261.63, 329.63),
            (174.61, 220.00, 261.63),
            (196.00, 246.94, 293.66),
        ]
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Beat envelope at target BPM (sharp attack + exponential decay per beat)
    beat_period = 60.0 / float(bpm)
    beat_phase = (t % beat_period) / beat_period
    envelope = (1.0 - np.exp(-beat_phase * 40.0)) * np.exp(-beat_phase * 3.2)

    seg_edges = np.linspace(0, n, num=len(chord_freqs) + 1, dtype=int)
    for idx, freqs in enumerate(chord_freqs):
        s0, s1 = seg_edges[idx], seg_edges[idx + 1]
        ts = t[s0:s1]
        sig_l = sum(np.sin(2.0 * math.pi * f * ts) + 0.3 * np.sin(4.0 * math.pi * f * ts) for f in freqs)
        sig_r = sum(
            np.sin(2.0 * math.pi * (f + stereo_detune_hz) * ts + 0.25)
            + 0.3 * np.sin(4.0 * math.pi * f * ts)
            for f in freqs
        )
        left[s0:s1] = sig_l / len(freqs)
        right[s0:s1] = sig_r / len(freqs)

    left = left * envelope * amplitude
    right = right * envelope * amplitude
    if phase_invert_right:
        right = -left
    stereo = np.stack([left, right], axis=0) * hard_clip_gain
    if hard_clip_gain > 1.0:
        stereo = np.clip(stereo, -1.0, 1.0)
    return stereo.astype(np.float32)


def test_vocal_per_edit_distance_and_provenance_firewall() -> None:
    exact = compute_vocal_per(
        "K AE1 T S IH1 N DH AH0 N AY1 T",
        "K AE0 T S IH2 N DH AH0 N AY1 T",
        provenance=PROVENANCE_ASR_TRANSCRIPT,
    )
    assert exact.per == 0.0
    assert exact.reward == 1.0
    assert exact.is_independent_transcript is True
    assert exact.token_mode_used == "phoneme_tokens"

    # 1 substitution + 1 deletion on 4-phoneme reference -> PER = 2/4 = 0.5
    edited = compute_vocal_per(
        ["K", "AE1", "T", "S"],
        ["K", "AA1", "S"],
        provenance=PROVENANCE_ASR_TRANSCRIPT,
    )
    assert edited.substitutions == 1
    assert edited.deletions == 1
    assert edited.insertions == 0
    assert edited.per == pytest.approx(0.5)
    assert edited.reward == pytest.approx(0.5)

    # Prose lyric normalization strips LRC timestamps and section headers
    prose = compute_vocal_per(
        "[Verse 1]\n[00:12.40] Shine bright tonight!",
        "shine bright tonight",
        provenance=PROVENANCE_ASR_TRANSCRIPT,
    )
    assert prose.per == 0.0
    assert prose.reward == 1.0

    # Forced-alignment provenance never conflates alignment_confidence with PER
    fa_high = compute_vocal_per(
        ["SH", "AY1", "N", "B", "R", "AY1", "T"],
        ["SH", "AY1", "N", "P", "R", "AY1", "T"],
        provenance=PROVENANCE_FORCED_ALIGNMENT,
        alignment_confidence=0.98,
    )
    fa_low = compute_vocal_per(
        ["SH", "AY1", "N", "B", "R", "AY1", "T"],
        ["SH", "AY1", "N", "P", "R", "AY1", "T"],
        provenance=PROVENANCE_FORCED_ALIGNMENT,
        alignment_confidence=0.12,
    )
    assert fa_high.is_independent_transcript is False
    assert fa_high.provenance == PROVENANCE_FORCED_ALIGNMENT
    assert fa_high.per == pytest.approx(1.0 / 7.0)
    assert fa_high.per == fa_low.per
    assert fa_high.reward == fa_low.reward
    assert fa_high.alignment_confidence == pytest.approx(0.98)

    # Reject numeric forced-alignment confidence passed in place of decoded hypothesis
    with pytest.raises(ConfigError, match="cannot substitute"):
        compute_vocal_per("shine bright", 0.94, provenance=PROVENANCE_FORCED_ALIGNMENT)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="hypothesis"):
        compute_vocal_per(
            "shine bright",
            {"alignment_confidence": 0.94, "provenance": PROVENANCE_FORCED_ALIGNMENT},
        )
    with pytest.raises(ConfigError, match="Independent ASR transcript required"):
        compute_vocal_per(
            "shine bright",
            "shine bright",
            provenance=PROVENANCE_FORCED_ALIGNMENT,
            require_independent_asr=True,
        )
    tokens, mode = normalize_phoneme_sequence("/ʃ aɪ n/")
    assert mode == "phoneme_tokens"
    assert len(tokens) == 3


def test_graded_mir_separates_deterministic_dsp_from_estimated_mir() -> None:
    constraints = MirTargetConstraints(
        target_lufs=-16.0,
        lufs_tolerance_db=3.5,
        max_true_peak_dbtp=-1.0,
        min_stereo_phase_corr=0.0,
        max_clip_ratio=0.001,
        target_bpm=120.0,
        bpm_tolerance=4.0,
        target_key="C major",
        target_chords=("C", "Am", "F", "G"),
    )
    good = _synth_chord_progression(bpm=120.0, amplitude=0.30)
    clipped = _synth_chord_progression(bpm=120.0, amplitude=0.55, hard_clip_gain=12.0)
    out_of_phase = _synth_chord_progression(bpm=120.0, amplitude=0.30, phase_invert_right=True)
    # Wrong key & tempo (F# minor chords at 84 BPM), but clean DSP loudness/peak/phase
    fsharp_minor = [
        (185.00, 220.00, 277.18),
        (246.94, 293.66, 369.99),
        (164.81, 207.65, 246.94),
        (185.00, 220.00, 277.18),
    ]
    wrong_mir = _synth_chord_progression(bpm=84.0, chord_freqs=fsharp_minor, amplitude=0.30)

    res_good = score_graded_mir(good, constraints=constraints)
    res_clip = score_graded_mir(clipped, constraints=constraints)
    res_phase = score_graded_mir(out_of_phase, constraints=constraints)
    res_wrong_mir = score_graded_mir(wrong_mir, constraints=constraints)

    assert set(res_good.deterministic_metrics.keys()) == set(DETERMINISTIC_SIGNAL_KEYS)
    assert set(ESTIMATED_MIR_KEYS).issubset(set(res_good.estimated_metrics.keys()))
    payload = res_good.to_dict()
    assert payload["deterministic_signal"]["tier"] == "deterministic_dsp"
    assert payload["estimated_mir"]["tier"] == "estimated_mir"

    # Clipped and out-of-phase degrade deterministic DSP tier sharply
    assert res_clip.deterministic_metrics["clip_ratio"] > 0.05
    assert res_clip.deterministic_score < res_good.deterministic_score - 0.35
    assert res_phase.deterministic_metrics["stereo_phase_corr"] < -0.95
    assert res_phase.deterministic_score < res_good.deterministic_score - 0.50

    # Wrong key & BPM degrades estimated MIR tier WITHOUT corrupting deterministic DSP tier
    assert res_wrong_mir.deterministic_score == pytest.approx(res_good.deterministic_score, abs=0.08)
    assert res_wrong_mir.estimated_score < res_good.estimated_score - 0.35
    assert res_good.total_score > res_wrong_mir.total_score


def test_graded_mir_entropy_and_batch_diversity_penalize_proxy_gaming() -> None:
    sr = 48000
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    # Static pure 261.63 Hz sine tone trying to cheat LUFS/peak/key
    static_sine = np.stack(
        [0.25 * np.sin(2.0 * math.pi * 261.63 * t), 0.25 * np.sin(2.0 * math.pi * 261.63 * t)],
        axis=0,
    ).astype(np.float32)
    dynamic_music = _synth_chord_progression(duration_s=3.0, bpm=120.0, amplitude=0.28)

    res_static = score_graded_mir(static_sine)
    res_dynamic = score_graded_mir(dynamic_music)
    assert res_static.diversity_penalty > res_dynamic.diversity_penalty
    assert res_static.anti_gaming_diagnostics["intra_entropy_deficit"] > 0.25

    # Batch collapse: 4 identical clones vs 4 diverse clips
    cloned_batch = score_graded_mir_batch([dynamic_music, dynamic_music, dynamic_music, dynamic_music])
    alt_b = _synth_chord_progression(
        duration_s=3.0,
        bpm=92.0,
        chord_freqs=[(196.0, 246.94, 293.66), (293.66, 369.99, 440.0)],
        amplitude=0.18,
    )
    alt_c = _synth_chord_progression(
        duration_s=3.0,
        bpm=144.0,
        chord_freqs=[(185.0, 220.0, 277.18), (164.81, 207.65, 246.94), (220.0, 277.18, 329.63)],
        amplitude=0.35,
    )
    noise_rng = np.random.default_rng(11)
    percussive = (noise_rng.normal(0.0, 0.08, size=dynamic_music.shape) * (np.sin(2.0 * math.pi * 2.5 * t) > 0)).astype(
        np.float32
    )
    diverse_batch = score_graded_mir_batch([dynamic_music, alt_b, alt_c, percussive])
    assert cloned_batch[0].diversity_penalty > diverse_batch[0].diversity_penalty


def test_prompt_parser_composite_scorer_and_ab_report_integration(tmp_path: Path) -> None:
    parsed = parse_mir_constraints_from_prompt(
        "Upbeat synthwave in C major at 120 BPM, chords: C - Am - F - G."
    )
    assert parsed.target_bpm == pytest.approx(120.0)
    assert parsed.target_key == "C major"
    assert parsed.target_chords == ("C", "Am", "F", "G")

    good = _synth_chord_progression(duration_s=3.0, bpm=120.0, amplitude=0.30)
    bad = _synth_chord_progression(duration_s=3.0, bpm=84.0, amplitude=0.45, hard_clip_gain=5.0)

    policy = RewardPolicy(reward_components=("graded_mir", "vocal_per"))
    transcripts = iter(["shine bright tonight", "wrong words"])
    scorer = CompositeRewardScorer(
        policy,
        hooks={"vocal_per": lambda _wave, _lyrics: (next(transcripts), PROVENANCE_ASR_TRANSCRIPT)},
    )
    results = scorer.score(
        [torch.from_numpy(good), torch.from_numpy(bad)],
        prompt="Pop song in C major at 120 BPM, chords: C - Am - F - G",
        lyrics="Shine bright tonight",
    )
    assert len(results) == 2
    assert results[0].score > results[1].score
    assert all(isinstance(v, float) and math.isfinite(v) for v in results[0].diagnostics.values())

    # Instrumental lyrics automatically drop vocal_per without crashing
    inst_cfg = RewardConfig(reward_components=("graded_mir", "dsp_loudness", "vocal_per"))
    inst_res = CompositeRewardScorer(inst_cfg).score([torch.from_numpy(good)], lyrics="[Instrumental]")
    assert "vocal_per" not in inst_res[0].breakdown
    assert "graded_mir" in inst_res[0].breakdown

    # Family-level anti-circularity catches graded_mir vs mir_estimated overlap
    with pytest.raises(ConfigError, match="graded_mir"):
        validate_anti_circularity(("graded_mir", "vocal_per"), ("mir_estimated",))

    # A/B report embeds verifiable_mir tiers and vocal_per provenance cleanly
    base_wav = tmp_path / "base.wav"
    cand_wav = tmp_path / "cand.wav"
    sf.write(str(base_wav), bad.T, 48000)
    sf.write(str(cand_wav), good.T, 48000)
    ab_res = generate_base_vs_best_report(
        [
            ABSamplePair(
                prompt="Synthpop in C major at 120 BPM",
                seed=7,
                base_audio=base_wav,
                candidate_audio=cand_wav,
                lyrics="shine bright",
                candidate_transcript="shine bright",
                transcript_provenance=PROVENANCE_ASR_TRANSCRIPT,
            )
        ],
        tmp_path / "report",
        embed_audio=False,
    )
    report_json = json.loads(ab_res.json_path.read_text(encoding="utf-8"))
    pair_info = report_json["pairs"][0]
    assert pair_info["verifiable_mir"]["candidate"]["deterministic_signal"]["tier"] == "deterministic_dsp"
    assert pair_info["verifiable_mir"]["candidate"]["estimated_mir"]["tier"] == "estimated_mir"
    assert pair_info["vocal_per"]["provenance"] == PROVENANCE_ASR_TRANSCRIPT
    assert pair_info["vocal_per"]["per"] == 0.0


def test_audio_quality_gate_graph_controls_and_policy_regressions(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    graph = json.loads((root / "configs/diffrhythm2/workflow-training.json").read_text(encoding="utf-8"))
    gate = next(node for node in graph["nodes"] if node["type"] == "audio_quality_gate")
    gate["params"].update(
        verifiable_mir_enabled=True,
        target_lufs=-16.0,
        max_true_peak_dbtp=-1.5,
        min_phase_corr=0.1,
        max_vocal_per=0.25,
        vocal_per_provenance="forced_alignment",
    )
    compiled = compile_graph_spec(graph, project_root=root)
    assert compiled.config.quality.audio_verifiable_mir_enabled is True
    assert compiled.config.quality.audio_target_lufs == pytest.approx(-16.0)
    assert compiled.config.quality.audio_vocal_per_provenance == "forced_alignment"
    dumped = compiled.config.to_dict()
    assert dumped["quality"]["audio_verifiable_mir_enabled"] is True
    assert RunConfig.from_dict(dumped, base_dir=root).quality.audio_max_vocal_per == pytest.approx(0.25)

    # Policy check runs cleanly in a torch-blocked subprocess
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from arrietty.configs.music_policies import PreferencePolicy, RewardPolicy; "
        "from arrietty.configs.reward_validation import validate_iterative_dpo_policy_pair; "
        "assert validate_iterative_dpo_policy_pair(PreferencePolicy(preference_rl_enabled=False), None) is None; "
        "res = validate_iterative_dpo_policy_pair("
        "PreferencePolicy(preference_rl_enabled=True, iterative_dpo_enabled=True), "
        "RewardPolicy(reward_components=('graded_mir', 'vocal_per'), eval_reward_components=('clap', 'dsp_loudness'))); "
        "assert res['disjoint'] is True"
    )
    cp = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stderr

    # Verify in-process helper as well
    assert validate_iterative_dpo_policy_pair(PreferencePolicy(preference_rl_enabled=False), None) is None

    # FlowTraining.loss dispatches mr_flow_dpo with multi-reward gaps & min_margin
    model = torch.nn.Linear(4, 4, bias=False)
    policy = PreferencePolicy(
        preference_rl_enabled=True,
        dit_preference_algo="mr_flow_dpo",
        iterative_dpo_min_margin=0.12,
        crpo_beta=10.0,
    )

    class _Cfg:
        preference_rl = policy
        music_flow = None
        lora = type("L", (), {"anchor_alpha": 0.05, "bias": "none", "dop_enabled": False, "ema_mode": "none"})()
        trainer = type("T", (), {"backend": "diffrhythm2"})()

    ft = FlowTraining(_Cfg(), model, FlowOptions())
    x_in = torch.randn(2, 4)
    target = torch.randn(2, 4)
    t_vec = torch.tensor([0.4, 0.4])
    loss_mr = ft.loss(
        lambda: model(x_in),
        target,
        t_vec,
        weights=[1.0],
        reward_pairs=[
            {
                "chosen_rewards": {"graded_mir": 0.9, "vocal_per": 0.85},
                "rejected_rewards": {"graded_mir": 0.3, "vocal_per": 0.25},
            }
        ],
    )
    loss_mr.backward()
    assert math.isfinite(float(loss_mr.detach()))
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad).all()

    # QualityConfig positional compatibility, strict bool/float guards, and trimmed scorer keys
    from arrietty.configs.quality import QualityConfig
    from arrietty.configs.reward_validation import validate_commercial_license_firewall

    pos_qc = QualityConfig(0.25, 1e-5, 1.0, True, 4096)
    assert pos_qc.adapter_minimum_bytes == 4096
    assert pos_qc.audio_verifiable_mir_enabled is False
    with pytest.raises(ConfigError, match="audio_verifiable_mir_enabled"):
        QualityConfig.from_dict({"audio_verifiable_mir_enabled": "false"})
    with pytest.raises(ConfigError, match="audio_max_vocal_per"):
        QualityConfig.from_dict({"audio_max_vocal_per": True})

    def _custom_nc(_x):
        return 1.0

    _custom_nc.is_non_commercial = True  # type: ignore[attr-defined]
    with pytest.raises(ConfigError, match="Commercial license firewall"):
        validate_commercial_license_firewall({" custom_nc ": _custom_nc}, commercial_profile=True)


def test_stage1_vocal_per_predictor_instrumental_eval_and_flow_nc_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from arrietty.training import reward_predictors, rewards

    # 1. load_predictor("vocal_per") transcribes stereo waveform to decoded transcript string.
    class _FakeWhisperModel:
        def __init__(self, size: str, *, device: str, compute_type: str) -> None:
            self.size = size
            self.device = device
            self.compute_type = compute_type

        def transcribe(self, mono_np):
            assert mono_np.ndim == 1 and mono_np.size > 0
            return [SimpleNamespace(text="shine"), SimpleNamespace(text="bright")], None

    fake_fw = SimpleNamespace(WhisperModel=_FakeWhisperModel)
    monkeypatch.setattr(reward_predictors.importlib, "import_module", lambda _pkg: fake_fw)
    per_fn = reward_predictors.load_predictor("vocal_per", "faster_whisper", "cpu")
    decoded = per_fn(torch.zeros((2, 4800), dtype=torch.float32), "shine bright")
    assert decoded == "shine bright"

    # 2. _active_eval drops vocal_per on instrumental lyrics so held-out eval does not invoke ASR.
    rcfg = RewardConfig(
        reward_components=("dsp_loudness", "dsp_clipping"),
        eval_reward_components=("graded_mir", "vocal_per"),
    )
    wave = torch.from_numpy(_synth_chord_progression(duration_s=1.5, bpm=120.0, amplitude=0.25))
    eval_scores, indep = rewards.score_eval_audio_candidates(
        [wave], rcfg, prompt="Synth pad in C major at 120 BPM", lyrics="[Instrumental]"
    )
    assert indep["status"] == "independent"
    assert indep["circular_automated_eval"] is False
    assert len(eval_scores) == 1
    assert "graded_mir" in eval_scores[0].breakdown
    assert "vocal_per" not in eval_scores[0].breakdown

    # 3. FlowTraining propagates allow_non_commercial_rewards into mr_flow_dpo_loss.
    model = torch.nn.Linear(4, 4, bias=False)
    nc_policy = PreferencePolicy(
        preference_rl_enabled=True,
        dit_preference_algo="mr_flow_dpo",
        commercial_profile=False,
    )
    nc_cfg = SimpleNamespace(
        preference_rl=nc_policy,
        reward_scorer=RewardPolicy(
            reward_components=("dsp_loudness", "songeval"),
            allow_non_commercial_rewards=True,
        ),
        music_flow=None,
        lora=SimpleNamespace(anchor_alpha=0.05, bias="none", dop_enabled=False, ema_mode="none"),
        trainer=SimpleNamespace(backend="diffrhythm2"),
    )
    ft = FlowTraining(nc_cfg, model, FlowOptions())
    assert ft.allow_non_commercial_rewards is True
    loss_nc = ft.loss(
        lambda: model(torch.randn(2, 4)),
        torch.randn(2, 4),
        torch.tensor([0.5, 0.5]),
        weights=[1.0],
        reward_pairs=[
            {
                "chosen_rewards": {"dsp_loudness": 0.8, "songeval": 0.9},
                "rejected_rewards": {"dsp_loudness": 0.2, "songeval": 0.3},
            }
        ],
    )
    assert math.isfinite(float(loss_nc.detach()))
