import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training import rewards


def tone():
    return (0.2 * (torch.arange(24000) * (2 * torch.pi * 220 / 48000)).sin()).repeat(2, 1)


def test_default_and_optional_commercial_hooks(monkeypatch):
    monkeypatch.setattr(rewards, "_load", lambda *args: pytest.fail("unrequested model"))
    monkeypatch.setattr(rewards, "find_spec", lambda package: None)
    hooks = {"audiobox": lambda x: 1, "clap": lambda x, text: 0.3, "whisper_wer": lambda x, text: 0.1,
             "tunejury": lambda x: 0.5, "songeval": lambda x: pytest.fail("noncommercial hook")}
    waves = [tone(), tone() * 0]
    best, worst = rewards.CompositeRewardScorer().score(waves)
    assert best.score > worst.score and set(best.breakdown) == set(rewards.DEFAULT_REWARDS)
    results = rewards.score_audio_candidates(waves, rewards.RewardConfig(reward_auto_neural=True),
                                            hooks=hooks, lyrics="hello")
    assert set(results[0].breakdown) == set(rewards.DEFAULT_REWARDS + rewards.NEURAL_REWARDS)


@pytest.mark.parametrize("name", ["songeval", "muq_mulan"])
def test_license_and_active_component_guard(name):
    with pytest.raises(ConfigError, match="allow_non_commercial_rewards"):
        rewards.RewardConfig(("dsp_loudness", name))
    cfg = rewards.RewardConfig(("dsp_loudness", name), allow_non_commercial_rewards=True)
    assert rewards.score_audio_candidates([tone()], cfg, hooks={name: lambda *a: 1})[0].breakdown[name] == 1
    with pytest.raises(ConfigError, match="reward hacking"):
        rewards.RewardConfig(("clap",))
    with pytest.raises(ConfigError, match="reward hacking"):
        rewards.score_audio_candidates([tone()], rewards.RewardConfig(("clap", "whisper_wer")), lyrics="")


def test_vocal_pitch_and_clipping():
    cfg = rewards.vocal_reward_config()
    assert not cfg.allow_non_commercial_rewards
    scores = rewards.score_audio_candidates([tone(), tone() * 10], cfg, lyrics="hello",
                                             hooks={"whisper_wer": lambda x, text: 0.25})
    assert scores[0].diagnostics["f0_hz"] == pytest.approx(220, abs=1)
    assert scores[0].breakdown["whisper_wer"] == -0.25
    assert scores[0].breakdown["dsp_clipping"] > scores[1].breakdown["dsp_clipping"]
    assert scores[0].score > scores[1].score


def test_managed_audio_scoring(tmp_path):
    import soundfile as sf
    from arrietty.config import RunConfig
    from arrietty.config_music_policies import RewardPolicy

    config = RunConfig(project_name="test", output_dir=tmp_path, reward_scorer=RewardPolicy())
    outputs = []
    for name, wave in (("normal", tone()), ("silent", tone() * 0)):
        path = tmp_path / (name + ".wav")
        sf.write(path, wave.numpy().T, 48000)
        outputs.append(dict(path=str(path), status="generated"))
    rewards.score_generated_audio(config, outputs)
    assert outputs[0]["reward"]["score"] > outputs[1]["reward"]["score"]

    from arrietty.training.preference_io import build_auto_preference_pairs

    diagnostic = rewards.CompositeRewardScorer(rewards.RewardConfig(("dsp_loudness",), unsafe_single_reward=True))
    with pytest.raises(ConfigError, match="Single-reward optimization"):
        build_auto_preference_pairs([entry["path"] for entry in outputs], prompt="tone", scorer=diagnostic)


def test_voiced_contour_and_whisper_reranking():
    clean = tone().repeat(1, 2)
    unstable = clean.clone()
    unstable[:, 12000:24000] = clean[:, ::2][:, :12000]
    unstable[:, 36000:] = clean[:, ::2][:, :12000]
    good, bad, silent = rewards.score_audio_candidates(
        [clean, unstable, clean * 0], rewards.vocal_reward_config(), lyrics="sing along",
        hooks={"whisper_wer": lambda x, text: rewards._wer(text, text if torch.equal(x, clean) else "sing")},
    )
    assert good.diagnostics["f0_stability"] > bad.diagnostics["f0_stability"]
    assert good.breakdown["dsp_f0"] > bad.breakdown["dsp_f0"] > silent.breakdown["dsp_f0"]
    assert good.score > bad.score and bad.breakdown["whisper_wer"] == -0.5


def test_missing_style_and_raw_error_orientation(tmp_path):
    from arrietty.config import RunConfig
    from arrietty.training.preference_io import raw_preference_scores

    config = RunConfig("music", tmp_path)
    config.trainer.backend = "stable_audio3"
    config.eval.style_prompt = None
    assert rewards.reward_prompt(config) == "generated audio"
    good, bad = rewards.score_audio_candidates(
        [tone(), tone() * 0], rewards.RewardConfig(("clap", "whisper_wer")), prompt="folk", lyrics="hello",
        hooks={"clap": lambda x, text: float(x.any()), "whisper_wer": lambda x, text: float(not x.any())},
    )
    assert raw_preference_scores(good, bad) == (0.5, -0.5)


def test_load_laion_clap_ckpt_uses_safe_globals_strips_position_ids_and_is_thread_safe():
    import io
    import threading
    import numpy as np
    import torch

    orig_torch_load = torch.load

    buf = io.BytesIO()
    torch.save(
        {
            "audio_branch.weight": torch.ones(1),
            "text_branch.embeddings.position_ids": torch.arange(4),
            "epoch": np.int64(3),
            "score": np.float64(0.91),
        },
        buf,
    )
    payload_bytes = buf.getvalue()

    class FakeInner:
        def __init__(self):
            self.loaded = None

        def state_dict(self):
            return {"audio_branch.weight": torch.zeros(1)}

        def load_state_dict(self, sd, *args, **kwargs):
            if "text_branch.embeddings.position_ids" in sd:
                raise RuntimeError('Unexpected key(s) in state_dict: "text_branch.embeddings.position_ids".')
            self.loaded = dict(sd)

    class FakeClap:
        def __init__(self, on_enter=None, wait_event=None, fail=False):
            self.model = FakeInner()
            self._on_enter = on_enter
            self._wait_event = wait_event
            self._fail = fail

        def load_ckpt(self):
            assert torch.load is orig_torch_load
            if self._on_enter is not None:
                self._on_enter.set()
            if self._wait_event is not None:
                self._wait_event.wait(5.0)
            sd = torch.load(io.BytesIO(payload_bytes), weights_only=True)
            if self._fail:
                raise RuntimeError("boom")
            self.model.load_state_dict(sd)

    # Overlapping concurrent threads must serialize safe_globals enter/exit so thread B's exit
    # cannot strip numpy globals from torch.serialization._marked_safe_globals_set while thread A
    # is still unpickling under weights_only=True.
    import time

    a_entered = threading.Event()
    a_release = threading.Event()
    b_done = threading.Event()
    fake_a = FakeClap(on_enter=a_entered, wait_event=a_release)
    fake_b = FakeClap()
    fakes = [fake_a, fake_b]
    orig_inner_loads = [f.model.load_state_dict for f in fakes]
    errors: list[BaseException] = []

    def _run(fake_obj, done_ev=None):
        try:
            rewards._load_laion_clap_ckpt(fake_obj)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            if done_ev is not None:
                done_ev.set()

    t_a = threading.Thread(target=_run, args=(fake_a,))
    t_b = threading.Thread(target=_run, args=(fake_b, b_done))
    t_a.start()
    assert a_entered.wait(5.0)
    t_b.start()
    # Give thread B a moment to contend on the CLAP load lock; it must NOT finish and tear down safe_globals yet.
    time.sleep(0.05)
    assert not b_done.is_set()
    a_release.set()
    t_a.join(5.0)
    t_b.join(5.0)
    assert not t_a.is_alive() and not t_b.is_alive()

    assert not errors
    assert torch.load is orig_torch_load
    for fake_obj, orig_load in zip(fakes, orig_inner_loads):
        assert fake_obj.model.load_state_dict == orig_load
        assert fake_obj.model.loaded is not None
        assert "audio_branch.weight" in fake_obj.model.loaded
        assert "text_branch.embeddings.position_ids" not in fake_obj.model.loaded

    # Exception during load_ckpt must restore inner.load_state_dict and leave torch.load untouched.
    failing = FakeClap(fail=True)
    orig_fail_load = failing.model.load_state_dict
    with pytest.raises(RuntimeError, match="boom"):
        rewards._load_laion_clap_ckpt(failing)
    assert torch.load is orig_torch_load
    assert failing.model.load_state_dict == orig_fail_load

    # Same-model concurrent calls (even when one raises) must never capture another thread's wrapper.
    shared_entered = threading.Event()
    shared_release = threading.Event()
    shared_calls = 0

    class SharedFakeClap:
        def __init__(self):
            self.model = FakeInner()

        def load_ckpt(self):
            nonlocal shared_calls
            shared_calls += 1
            if shared_calls == 1:
                shared_entered.set()
                shared_release.wait(5.0)
                raise RuntimeError("first failed")
            sd = torch.load(io.BytesIO(payload_bytes), weights_only=True)
            self.model.load_state_dict(sd)

    shared = SharedFakeClap()
    orig_shared_load = shared.model.load_state_dict
    shared_errors: list[BaseException] = []

    def _run_shared():
        try:
            rewards._load_laion_clap_ckpt(shared)
        except BaseException as exc:
            shared_errors.append(exc)

    s1 = threading.Thread(target=_run_shared)
    s2 = threading.Thread(target=_run_shared)
    s1.start()
    assert shared_entered.wait(5.0)
    s2.start()
    time.sleep(0.05)
    shared_release.set()
    s1.join(5.0)
    s2.join(5.0)
    assert not s1.is_alive() and not s2.is_alive()
    assert len(shared_errors) == 1 and "first failed" in str(shared_errors[0])
    assert shared.model.load_state_dict == orig_shared_load
    assert shared.model.loaded is not None
    assert "text_branch.embeddings.position_ids" not in shared.model.loaded

    # Pre-existing caller-registered safe globals (e.g., np.dtype) must be preserved after CLAP loads.
    if hasattr(torch.serialization, "add_safe_globals") and hasattr(torch.serialization, "get_safe_globals"):
        prev_globals = list(torch.serialization.get_safe_globals())
        try:
            torch.serialization.add_safe_globals([np.dtype])
            before_set = set(torch.serialization.get_safe_globals())
            rewards._load_laion_clap_ckpt(FakeClap())
            assert set(torch.serialization.get_safe_globals()) == before_set
            assert np.dtype in torch.serialization.get_safe_globals()
        finally:
            if hasattr(torch.serialization, "clear_safe_globals"):
                torch.serialization.clear_safe_globals()
                if prev_globals:
                    torch.serialization.add_safe_globals(prev_globals)


def test_laion_clap_reward_loader_avoids_single_prompt_squeeze(monkeypatch):
    import sys
    import types
    import numpy as np

    seen_prompts: list[list[str]] = []

    class FakeCLAPModule:
        def __init__(self, enable_fusion=False, device="cpu"):
            self.device = device

        def load_ckpt(self):
            pass

        def get_audio_embedding_from_data(self, arr):
            return np.ones((1, 4), dtype=np.float32)

        def get_text_embedding(self, texts):
            if len(texts) < 2:
                raise ValueError("not enough values to unpack (expected 2, got 1)")
            seen_prompts.append(list(texts))
            return np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    fake_mod = types.SimpleNamespace(CLAP_Module=FakeCLAPModule)
    monkeypatch.setitem(sys.modules, "laion_clap", fake_mod)
    monkeypatch.setattr(rewards, "find_spec", lambda name: object() if name == "laion_clap" else None)

    fn = rewards._load("clap", "cpu")
    score = fn(tone(), "warm analog synth jazz")
    assert seen_prompts == [["warm analog synth jazz", ""]]
    assert score > 0.99
