from pathlib import Path

import pytest
import torch

from arrietty.config_acemusic_flash import AceMusicFlashConfig
from arrietty.config_base import ConfigError
from arrietty.training import acemusic_flash_rewards as rewards


def tone():
    t = torch.arange(48000) * 2 * torch.pi * 440 / 48000
    return torch.stack((t.sin(), (t + 1).sin())) * 0.15


def test_dsp_quality_axes():
    good = tone()
    muted = good.clone()
    muted[:, :24000] = 0
    normal, hot, quiet, inverted, partial, silent = rewards.score_audio_candidates(
        [good, good * 10, good / 10, torch.stack((good[0], -good[0])), muted, good * 0]
    )
    assert normal.breakdown["dsp_loudness"] > max(hot.breakdown["dsp_loudness"], quiet.breakdown["dsp_loudness"])
    assert hot.diagnostics["peak_safety"] < 0.1
    assert normal.breakdown["dsp_stereo"] > inverted.breakdown["dsp_stereo"]
    assert partial.diagnostics["silence_ratio"] == pytest.approx(0.5)
    assert silent.breakdown["dsp_structure"] == 0
    assert normal.score > silent.score


def test_staged_hooks_normalization_clipping_and_wer():
    calls = []
    hooks = {
        "audiobox": lambda x: dict.fromkeys(("PQ", "PC", "CE", "CU"), x[0, 0].item()),
        "clap": lambda x, text: calls.append(text) or 1.0,
        "whisper_wer": lambda x, text: calls.append(text) or 0.25,
    }
    config = rewards.RewardConfig(("audiobox", "clap", "whisper_wer"), reward_clip_value=2.0, weights={"clap": 2})
    scorer = rewards.CompositeRewardScorer(config, hooks=hooks)
    waves = [torch.full((2, 100), i) for i in [1, 2, 3, 4, 500]]
    results = scorer.score(waves, prompt="pop", lyrics="[Instrumental]")
    assert calls == ["pop"] * 5
    assert results[-1].normalized == {"clap": 0.0, "audiobox": 2.0}
    assert results[-1].score == pytest.approx(2 / 3)
    assert scorer.score(waves, lyrics="hi")[0].breakdown["whisper_wer"] == -0.25
    assert calls.count("hi") == 5


@pytest.mark.parametrize("name", ["songeval", "muq_mulan"])
def test_license_gate(name, tmp_path):
    opts = dict(reward_components=("dsp_loudness", name))
    with pytest.raises(ConfigError, match="allow_non_commercial_rewards"):
        AceMusicFlashConfig.from_dict(opts, base_dir=tmp_path)
    with pytest.raises(ConfigError, match="allow_non_commercial_rewards"):
        rewards.CompositeRewardScorer(AceMusicFlashConfig(**opts), hooks={name: lambda *a: 1})
    cfg = rewards.RewardConfig(**opts, allow_non_commercial_rewards=True)
    assert rewards.score_audio_candidates([tone()], cfg, hooks={name: lambda *a: 1})[0].breakdown[name] == 1


def test_active_guard_and_optional_dependencies(monkeypatch):
    with pytest.raises(ConfigError, match="unsafe_single_reward"):
        AceMusicFlashConfig.from_dict({"reward_components": ["clap"]}, base_dir=Path.cwd())
    cfg = rewards.RewardConfig(("dsp_loudness", "whisper_wer"))
    with pytest.raises(ConfigError, match="reward hacking"):
        rewards.score_audio_candidates([tone()], cfg, lyrics="")
    with pytest.raises(ConfigError, match="allow_non_commercial_rewards"):
        rewards.RewardConfig(("dsp_stereo", "songeval"), allow_non_commercial_rewards="false")
    with pytest.raises(ConfigError, match="unsafe_single_reward"):
        rewards.RewardConfig(("dsp_stereo",), unsafe_single_reward="false")
    monkeypatch.setattr(rewards, "find_spec", lambda _: None)
    for name in rewards.PACKAGES:
        cfg = rewards.RewardConfig((name,), unsafe_single_reward=True, allow_non_commercial_rewards=True)
        with pytest.raises(ConfigError, match=name):
            rewards.score_audio_candidates([tone()], cfg, lyrics="hello")
    result = rewards.score_audio_candidates(
        [tone()], rewards.RewardConfig(reward_auto_neural=True), hooks={"clap": lambda x, prompt: 0.7}
    )
    assert result[0].breakdown["clap"] == 0.7


def test_identical_candidates_and_nonfinite_hook():
    audio = tone()
    results = rewards.score_audio_candidates([audio, audio])
    assert all(r.score == 0 and not any(r.normalized.values()) for r in results)
    config = rewards.RewardConfig(("dsp_loudness", "clap"))
    for value in (float("nan"), float("inf")):
        with pytest.raises(ConfigError, match="Non-finite"):
            rewards.score_audio_candidates([audio], config, hooks={"clap": lambda x, text: value})
