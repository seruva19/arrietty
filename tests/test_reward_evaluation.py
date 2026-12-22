"""Offline checks for reward configuration, windowing and evaluation metadata."""

import pytest
import torch

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.music_policies import RewardPolicy
from arrietty.graph_compile_inputs import connected_music_policies
from arrietty.training import rewards
from arrietty.training.checkpoint_evaluation import _evaluation_metadata


@pytest.mark.parametrize("seconds", [-1, float("inf"), float("nan"), True])
@pytest.mark.parametrize("config", [RewardPolicy, rewards.RewardConfig])
def test_invalid_window(config, seconds):
    with pytest.raises(ConfigError, match="audiobox_chunk_seconds"):
        config(audiobox_chunk_seconds=seconds)


@pytest.mark.parametrize("names", [("unknown",), ("tunejury_full",), ("clap", "clap")])
def test_held_out_component_validation(names):
    with pytest.raises(ConfigError):
        RewardPolicy(eval_reward_components=names)


@pytest.mark.parametrize("seconds,lengths", [(0, [45]), (2, [20, 25]), (5, [45])])
def test_short_tail_and_disabled_window(seconds, lengths):
    seen = []

    def score(wave):
        seen.append(wave.shape[-1])
        return dict.fromkeys(("PQ", "PC", "CE", "CU"), wave.float().mean())

    result = rewards._score_audiobox_chunked(score, torch.arange(45), chunk_seconds=seconds, sample_rate=10)
    assert seen == lengths
    assert result == pytest.approx(dict.fromkeys(("PQ", "PC", "CE", "CU"), 22))


@pytest.mark.parametrize("value", [{"PQ": 1}, dict(PQ=1, PC=2, CE=float("nan"), CU=4)])
def test_missing_or_nonfinite_axis(value):
    with pytest.raises(ConfigError):
        rewards._score_audiobox_chunked(lambda wave: value, torch.ones(10), chunk_seconds=0)


def test_reward_graph_round_trip_and_checkpoint_metadata(tmp_path):
    params = dict(reward_components="audiobox_pq, clap", eval_reward_components="audiobox_music, audiobox_ce",
                  audiobox_chunk_seconds=0, allow_circular_eval=True)
    policy = connected_music_policies({"reward_scorer": {"params": params}})["reward_scorer"]
    payload = RunConfig("music", tmp_path).to_dict()
    payload["reward_scorer"] = policy
    payload["acemusic_flash"].update(policy)
    config = RunConfig.from_dict(payload, validate=False)
    restored = RunConfig.from_dict(config.to_dict(), validate=False)
    for section in (restored.reward_scorer, restored.acemusic_flash):
        assert section.eval_reward_components == ("audiobox_music", "audiobox_ce")
        assert section.audiobox_chunk_seconds == 0 and section.allow_circular_eval
    report = _evaluation_metadata(restored)["eval_independence"]
    assert report["status"] == "circular_proxy_warning" and report["allowed_override"]


def test_auto_neural_counts_as_training_family(monkeypatch):
    monkeypatch.setattr(rewards, "find_spec", lambda package: None)
    cfg = rewards.RewardConfig(reward_auto_neural=True, eval_reward_components=("audiobox_music",))
    results, report = rewards.score_eval_audio_candidates(
        [torch.ones(10)], cfg, hooks={"audiobox": lambda wave: dict(PQ=2, PC=4, CE=3, CU=4)},
    )
    assert report["status"] == "circular_proxy_warning"
    assert results[0].breakdown == {"audiobox_music": 3}


@pytest.mark.parametrize("kind", ["audio_reward_judge", "best_of_n_select"])
def test_pair_export_reuses_candidate_scores(tmp_path, monkeypatch, kind):
    import json
    from unittest.mock import Mock

    import soundfile as sf

    from arrietty.artifact_contracts import AudioRef, Provenance
    from arrietty.training import audio_utilities

    predictor = Mock(return_value=dict(PQ=2, PC=4, CE=3, CU=4))
    load = Mock(return_value=predictor)
    monkeypatch.setattr(rewards, "_load", load)
    provenance = Provenance(source="test")
    inputs = []
    for i in range(2):
        path = tmp_path / f"{i}.wav"
        sf.write(path, torch.full((48000, 2), 0.1 * i).numpy(), 48000)
        inputs.append((None, AudioRef(path=str(path), sample_rate_hz=48000, channels=2, provenance=provenance)))
    plan = audio_utilities.AudioUtilityPlan(node_type=kind, params={
        "reward_components": "audiobox_pq,audiobox_music,dsp_clipping",
        "eval_reward_components": "dsp_f0", "emit_preference_pairs": True,
    })
    output = tmp_path / kind
    audio_utilities.execute_audio_utility(plan, output, None, provenance, lambda: None, upstream_inputs=inputs)
    load.assert_called_once()
    assert predictor.call_count == len(inputs)
    report = json.loads(next(output.glob("*_report.json")).read_text(encoding="utf-8"))
    assert report["eval_independence"]["status"] == "independent"
    assert (output / "auto_preferences.jsonl").exists()


@pytest.mark.parametrize("lyrics", ["", "[Instrumental]"])
def test_instrumental_skips_whisper_evaluation(monkeypatch, tmp_path, lyrics):
    from unittest.mock import Mock

    config = RunConfig("music", tmp_path)
    config.eval.lyrics = lyrics
    config.reward_scorer = RewardPolicy(eval_reward_components=("whisper_wer",))
    scorer = Mock()
    scorer.score.return_value = [rewards.RewardResult(1, {}, {}, {})] * 2
    monkeypatch.setattr(RewardPolicy, "scorer", lambda self: scorer)
    monkeypatch.setattr(rewards, "CompositeRewardScorer", Mock(side_effect=AssertionError))
    outputs = [dict(status="generated", path=f"{i}.wav") for i in range(2)]
    rewards.score_generated_audio(config, outputs)
    for entry in outputs:
        assert entry["eval_independence"]["status"] == "not_evaluated"
        assert "eval_reward" not in entry


def test_grid_reports_case_and_worst_suite_independence(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from arrietty.training import evaluation_grid_runtime as runtime

    config = RunConfig("music", tmp_path)
    config.eval.lyrics = "global lyrics"
    config.reward_scorer = RewardPolicy(eval_reward_components=("whisper_wer",))
    cases = [SimpleNamespace(id="song", lyrics="hello"), SimpleNamespace(id="music", lyrics="[Instrumental]")]
    emit = Mock()
    monkeypatch.setattr(runtime, "emit_run_event", emit)
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=tmp_path))
    relay = runtime._relay_events(managed, Mock(), [], runtime._grid_metadata(config, cases))
    for key, status in [("song", "independent"), ("music", "not_evaluated"), (None, "not_evaluated")]:
        relay(SimpleNamespace(kind="case" if key else "execution", status="running", render_id=None,
                              source_case_id=key, checkpoint_identity=None, to_dict=dict))
        assert emit.call_args.kwargs["payload"]["eval_independence"]["status"] == status
    assert runtime._grid_metadata(config, [])[None] == _evaluation_metadata(config)
