"""CPU checks for music token training, generation and review round trips."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from safetensors.torch import load_file
from starlette.testclient import TestClient
import yaml

import test_review_pairs as studio
from arrietty.config import ConfigError, RunConfig
from arrietty.config_music_policies import (
    AR_BACKENDS, MultiLoraSlot, MultiLoraStack, PreferencePolicy, RewardPolicy,
)
from arrietty.config_training import LoraConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.training import music_ar as ar
from arrietty.training.preference_io import BinaryFeedbackRecord, PreferencePair

paired_environment = studio.paired_environment


def config(backend, **options):
    return NS(trainer=NS(backend=backend, model_variant="tiny", learning_rate=0.01,
                         weight_decay=0.0, optimizer_type="adamw"),
              lora=LoraConfig(rank=2, alpha=4, dropout=0, target_modules=["q_proj"], **options),
              preference_rl=None, reward_scorer=None, multilora_stack=None)


def tiny():
    torch.manual_seed(7)
    return nn.Sequential(nn.ModuleDict({"q_proj": nn.Linear(8, 8, bias=False)}))


@pytest.mark.parametrize("backend", sorted(AR_BACKENDS))
@pytest.mark.parametrize("kind", ["dora", "lokr", "loha", "oft", "lora_xs", "lora"])
def test_adapter_optimizer_average_and_resume(tmp_path, backend, kind):
    cfg = config(backend, adapter_kind=kind, ema_mode="power", loraplus_lr_ratio=1 if kind == "oft" else 2,
                 loraplus_scope="all_b_factors" if kind in {"lokr", "loha", "lora_xs"} else "lora_ab",
                 use_rslora=kind == "lora", init_mode="pissa" if kind == "lora" else "default")
    assert not ar.enabled(config(backend))
    cfg.trainer.optimizer_type = "muon" if kind in {"lora", "lokr", "oft"} else "came"
    model = tiny()
    base = deepcopy(model)
    ar.inject(model, cfg)
    optimizer = ar.optimizer(model, cfg)
    if kind == "lora":
        assert [group["lr"] for group in optimizer.param_groups] == [0.01, 0.02]
    average = ar.Average(model, cfg, optimizer)
    x = torch.randn(4, 8)
    for _ in range(2):
        optimizer.zero_grad()
        loss = model[0].q_proj(x).square().mean()
        assert loss.isfinite()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        optimizer.step()
    assert average.ema.step == 2
    live = model[0].q_proj(x).detach().clone()
    average.checkpoint(tmp_path, final=True)
    ar.save(model, tmp_path)
    assert ar.load(base, cfg, tmp_path)
    torch.testing.assert_close(base[0].q_proj(x), model[0].q_proj(x))
    restored = tiny()
    ar.inject(restored, cfg)
    ar.resume(restored, tmp_path)
    resumed = ar.Average(restored, cfg, ar.optimizer(restored, cfg), tmp_path)
    assert resumed.ema.step == 2
    torch.testing.assert_close(restored[0].q_proj(x), live)


def test_scoped_fisher_ranks():
    cfg = config("heartlib", block_scope="style", fisher_ppx_enabled=True,
                 fisher_rank_map={"layers.0.q_proj": 1})
    model = nn.Module()
    model.layers = nn.ModuleList([tiny()[0] for _ in range(3)])
    ar.inject(model, cfg)
    assert model.layers[0].q_proj.lora_A.shape == (1, 8)
    assert isinstance(model.layers[2].q_proj, nn.Linear)


@pytest.mark.parametrize("backend", sorted(AR_BACKENDS))
@pytest.mark.parametrize("method", ["linear", "slerp", "ties", "dare"])
def test_stack_materialization_and_export(tmp_path, backend, method):
    cfg = config(backend, use_rslora=True)
    model = tiny()
    x = torch.eye(8)
    initial = model[0].q_proj(x).detach()
    slots = []
    for i, scale in enumerate((0.3, 0.7)):
        adapted = deepcopy(model)
        ar.inject(adapted, cfg)
        with torch.no_grad():
            adapted[0].q_proj.lora_B.normal_()
        path = tmp_path / str(i)
        ar.save(adapted, path)
        slots.append(MultiLoraSlot(path, lm_scale=scale, dit_scale=0))
    path = tmp_path / "mix.safetensors"
    cfg.multilora_stack = MultiLoraStack(tuple(slots), method, path)
    with ar.stack(model, cfg):
        mixed = model[0].q_proj(x)
        assert not torch.allclose(mixed, initial)
    torch.testing.assert_close(model[0].q_proj(x), initial)
    state = load_file(path)
    delta = state["lora_lm_0_q_proj.lora_up.weight"] @ state["lora_lm_0_q_proj.lora_down.weight"]
    torch.testing.assert_close(mixed, initial + delta.T)
    ar.merge(model, backend, MultiLoraStack(tuple(slots), method))
    torch.testing.assert_close(model[0].q_proj(x), mixed)


def test_studio_decisions_train_all_objectives(paired_environment, tmp_path):
    app, refs, paths, _, _ = paired_environment
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assignment = studio._create(client, [refs["a"], refs["b"]]).json()
        route = "/api/reviews/blind/" + assignment["assignment_id"] + "/"
        choice = assignment["labels"][0]["label"]
        assert client.post(route + "decision", json=dict(label=choice, expected_version=1)).status_code == 200
        assert client.post(route + "reveal", json=dict(expected_version=2)).status_code == 200
    for algo in ("simpo", "orpo", "kto", "tkto"):
        cfg = config("musicgen")
        cfg.preference_rl = PreferencePolicy(True, "reviews", reviews_dir=tmp_path, lm_preference_algo=algo)
        records = ar.records(cfg)
        assert len(records) == 1
        assert set(ar.paths(records[0])) == {paths["a"], paths["b"]}
        for backend in sorted(AR_BACKENDS):
            cfg.trainer.backend = backend
            model = tiny()
            ar.inject(model, cfg)
            inputs = ar.candidates(records, lambda *_: torch.randn(3, 8))
            item, = ar.grouped(records, inputs)
            prefs = ar.Preferences(cfg, model)
            loss = prefs.example(item, lambda x: ar.token_logps(model[0].q_proj(x), torch.arange(3)))
            assert loss.isfinite()
            loss.backward()
            assert model[0].q_proj.lora_B.grad.abs().sum() > 0
            ar.optimizer(model, cfg).step()


def test_binary_feedback_mask_and_reward_guards(tmp_path):
    cfg = config("yue")
    cfg.preference_rl = PreferencePolicy(True, lm_preference_algo="tkto")
    model = tiny()
    ar.inject(model, cfg)
    rec = BinaryFeedbackRecord("folk", "", tmp_path, False, token_mask=[0.0, 1.0])
    x = torch.randn(2, 8, requires_grad=True)
    prefs = ar.Preferences(cfg, model)
    prefs.example((rec, [x]), lambda x: model[0].q_proj(x)[:, 1]).backward()
    assert not x.grad[0].any()
    assert model[0].q_proj.lora_B.grad.abs().sum() > 0
    assert set(RewardPolicy().scorer().config.reward_components) <= {
        "dsp_loudness", "dsp_stereo", "dsp_structure", "audiobox", "whisper_wer", "clap",
    }
    for name in ("songeval", "muq_mulan"):
        with pytest.raises(ConfigError, match="allow_non_commercial"):
            RewardPolicy(("dsp_loudness", name))
        RewardPolicy(("dsp_loudness", name), allow_non_commercial_rewards=True)
    with pytest.raises(ConfigError, match="Single-reward"):
        RewardPolicy(("dsp_loudness",))


def test_joint_review_preserves_base_kl_and_acoustic_gradients(tmp_path):
    from test_yue2_objective import MUSIC_START, tiny as tiny_yue2
    from arrietty.training import yue2, yue2_objective, yue2_runtime

    model = tiny_yue2()
    cfg = config("yue2", adapter_kind="dora")
    cfg.yue2 = NS(objective="joint", ar_kl_weight=0.2, gradient_checkpointing=True)
    cfg.preference_rl = PreferencePolicy(True, lm_preference_algo="simpo")
    model = yue2_runtime.attach_adapter(model, cfg)
    model.train()
    rows = [dict(input_ids=[4, 5, i], labels=[-100, 5, i], prefix_ids=[MUSIC_START],
                 semantic_tokens=[1, 2], latents=torch.randn(2, 64)) for i in [6, 8]]
    rec = PreferencePair("folk", "", tmp_path / "a", tmp_path / "b")
    loss = yue2._review_loss(model, (rec, rows), cfg, ar.Preferences(cfg, model))
    assert loss.isfinite()
    loss.backward()
    layer = model.model.layers[0]
    assert layer.self_attn.q_proj.lora_B.grad.abs().sum() > 0
    assert layer.nar_self_attn.q_proj.lora_B.grad.abs().sum() > 0
    with torch.no_grad():
        layer.self_attn.q_proj.lora_B.normal_()
    _, kl = yue2_objective.joint_semantic_loss(model, torch.tensor([[4, 5, 6]]),
                                               torch.tensor([[-100, 5, 6]]), False)
    assert kl.item() > 0


@pytest.mark.parametrize("backend,algo", [
    ("diffrhythm", "crpo"), ("tangoflux", "crpo"), ("yue2", "simpo"), ("musicgen", "orpo"),
])
def test_reference_workflows(tmp_path, backend, algo):
    path = Path("configs") / backend / "workflow-training-preferences.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    cfg = compiled.config
    restored = RunConfig.from_dict(yaml.safe_load(compiled.yaml_text), base_dir=tmp_path)
    assert restored.to_dict() == cfg.to_dict()
    assert cfg.trainer.backend == backend
    assert cfg.trainer.optimizer_type in ("muon", "came")
    assert cfg.preference_rl.preference_rl_enabled
    assert cfg.lora.ema_mode == "power"
    assert len(cfg.multilora_stack.multilora_slots) == 2
    assert cfg.reward_scorer.allow_non_commercial_rewards is False
    if algo == "crpo":
        assert cfg.preference_rl.dit_preference_algo == algo
        assert getattr(cfg, backend).apg_enabled
    else:
        assert cfg.preference_rl.lm_preference_algo == algo
    if backend == "yue2":
        assert cfg.yue2.objective == "joint" and cfg.yue2.ar_kl_weight > 0


@pytest.mark.parametrize("backend", ["musicgen_style", "audiogen", "magnet"])
def test_audiocraft_cached_review_epoch(tmp_path, backend):
    from arrietty.training import audiocraft as ac
    from arrietty.training.audiocraft_runtime import inject_lora, load_adapter

    class LM(nn.Module):
        special_token_id = 8

        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.condition_provider = nn.Identity()

        def compute_predictions(self, codes, *args, **kwargs):
            features = nn.functional.one_hot(codes.clamp_max(7), 8).float()
            return NS(logits=self.q_proj(features), mask=torch.ones_like(codes, dtype=torch.bool))

    cfg = config(backend, adapter_kind="dora", ema_mode="power")
    cfg.preference_rl = PreferencePolicy(True, lm_preference_algo="kto")
    cfg.trainer.__dict__.update(epochs=1, batch_size=1, gradient_accumulation=1, max_grad_norm=1,
                                save_every=1, warmup_steps=0, scheduler_type="constant",
                                precompute_conditioning_embeddings=False, precompute_vae_latents=True,
                                offload_after_precompute=False, optimizer_type="came")
    rec = PreferencePair("folk", "", tmp_path / "a", tmp_path / "b")
    model = NS(lm=LM())
    base = deepcopy(model.lm)
    adapter = inject_lora(cfg, model.lm)
    rows = [dict(codes=torch.full((1, 2, 8), i), conditions={}) for i in [1, 2]]
    metrics = []
    from unittest.mock import patch

    with patch.object(ac, "build_audiocraft_cache", return_value=rows):
        ac._train_loaded_audiocraft(cfg, model, adapter, torch.device("cpu"), rows, tmp_path,
                                    lambda *_: None, lambda *args: metrics.append(args), [rec])
    assert len(metrics) == 1 and metrics[0][0:2] == (1, 1)
    assert (tmp_path / "checkpoints/epoch-0001/power_ema.pt").is_file()
    load_adapter(cfg, base, tmp_path / "final_adapter")
    assert base.q_proj.lora_B.abs().sum() > 0
    torch.testing.assert_close(base.q_proj.lora_B, model.lm.q_proj.lora_B)


def test_automatic_candidate_scoring(tmp_path):
    import soundfile as sf

    cfg = config("musicgen")
    signals = []
    for i, amplitude in enumerate((0.002, 0.02, 0.1, 0.5)):
        path = tmp_path / f"{i}.wav"
        wave = torch.sin(torch.arange(48000) * 0.05) * amplitude
        sf.write(path, torch.stack((wave, wave.roll(i * 3)), dim=1).numpy(), 48000)
        signals.append(path.name)
    source = tmp_path / "pool.jsonl"
    source.write_text(json.dumps(dict(prompt="guitar", candidates=signals)), encoding="utf-8")
    cfg.preference_rl = PreferencePolicy(True, "auto", preference_dataset_path=source)
    pair, = ar.records(cfg)
    assert pair.source == "auto" and pair.chosen_score > pair.rejected_score
    assert len(pair.metadata["chosen_rewards"]) >= 2


def test_songgeneration_legacy_pair_in_one_slot(tmp_path):
    from safetensors.torch import save_file

    model = nn.Module()
    for name in ("transformer", "transformer2"):
        setattr(model, name, tiny()[0])
        path = tmp_path / name
        path.mkdir()
        (path / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "r": 1, "lora_alpha": 1, "target_modules": ["q_proj"],
        }), encoding="utf-8")
        save_file({"base_model.model.q_proj.lora_A.weight": torch.ones(1, 8),
                   "base_model.model.q_proj.lora_B.weight": torch.ones(8, 1)},
                  path / "adapter_model.safetensors")
    cfg = config("songgeneration")
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(tmp_path, lm_scale=0.25),))
    x = torch.eye(8)
    original = model.transformer.q_proj(x)
    with ar.stack(model, cfg):
        torch.testing.assert_close(model.transformer.q_proj(x), original + 0.25)
        torch.testing.assert_close(model.transformer2.q_proj(x), original + 0.25)


def test_musicgen_decoder_review_epoch(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from transformers import MusicgenDecoderConfig, MusicgenForCausalLM
    from arrietty.training import musicgen

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_encoder = nn.Identity()
            self.audio_encoder = nn.Identity()
            self.audio_encoder.config = NS(sampling_rate=8000)
            self.decoder = MusicgenForCausalLM(MusicgenDecoderConfig(
                vocab_size=32, max_position_embeddings=32, num_hidden_layers=1,
                ffn_dim=32, num_attention_heads=2, hidden_size=16, num_codebooks=2,
                audio_channels=1, pad_token_id=32, bos_token_id=32, decoder_start_token_id=32,
            ))

        def forward(self, labels, encoder_outputs, attention_mask):
            ids = torch.full((len(labels) * 2, 6), 32, dtype=torch.long)
            ids[:, 1:] = labels[:, :-1].transpose(1, 2).reshape(-1, 5)
            return self.decoder(input_ids=ids, labels=labels, encoder_hidden_states=encoder_outputs[0],
                                encoder_attention_mask=attention_mask)

    torch.manual_seed(4)
    cfg = config("musicgen", use_rslora=True, ema_mode="power")
    source = tmp_path / "reviews.jsonl"
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).touch()
    source.write_text(json.dumps(dict(prompt="guitar", chosen_audio="a.wav", rejected_audio="b.wav")),
                      encoding="utf-8")
    cfg.preference_rl = PreferencePolicy(True, preference_dataset_path=source, lm_preference_algo="orpo")
    cfg.musicgen = NS(caption_column="caption", melody_audio_column="melody")
    cfg.trainer.__dict__.update(epochs=1, batch_size=1, gradient_accumulation=1, max_grad_norm=1,
                                save_every=1, warmup_steps=0, scheduler_type="constant", device="cpu",
                                offload_after_precompute=False, optimizer_type="muon")
    model = Model()
    cache = {f"0-{i}": dict(labels=torch.randint(0, 32, (1, 6, 2)),
                             encoder_hidden_states=torch.ones(1, 3, 16), attention_mask=torch.ones(1, 3))
             for i in range(2)}
    monkeypatch.setattr(musicgen, "_load_base", lambda _: (model, None, False))
    monkeypatch.setattr(musicgen, "materialize_musicgen_cache", lambda *a, **k: cache)
    monkeypatch.setattr(musicgen, "optimize_loaded_model", lambda *a, **k: nullcontext())
    metrics = []
    musicgen.train_musicgen_lora(cfg, run_dir=tmp_path, log_event=lambda *_: None,
                                 update_metrics=lambda *args: metrics.append(args))
    assert len(metrics) == 1 and metrics[0][0:2] == (1, 1)
    assert (tmp_path / "final_adapter/power_ema.pt").is_file()
    assert any(p.abs().sum() > 0 for name, p in model.named_parameters() if name.endswith("lora_B"))


@pytest.mark.parametrize("backend", ["heartlib", "mulacover"])
def test_codebook_preferences_match_supervised_reduction(tmp_path, backend):
    torch.manual_seed(9)
    if backend == "heartlib":
        from test_heartlib_tokens import _TinyHeartModel
        from arrietty.training.heartlib_objective import teacher_forcing_loss

        model = _TinyHeartModel()
        inputs = dict(prompt_tokens=torch.zeros(3, 3, dtype=torch.long),
                      prompt_mask=torch.ones(3, 3, dtype=torch.bool), muq_embed=torch.zeros(512),
                      muq_idx=0, codes=torch.arange(6).reshape(3, 2))
    else:
        from test_mulacover_objective import _Model, _inputs
        from arrietty.training.mulacover_objective import teacher_forcing_loss

        model = _Model()
        inputs = _inputs()
    cfg = config(backend, adapter_kind="loha")
    cfg.lora.target_modules = ["codebook0_head"]
    cfg.preference_rl = PreferencePolicy(True, lm_preference_algo="tkto")
    ar.inject(model, cfg)
    tokens = teacher_forcing_loss(model, **inputs, tokens=True)
    assert tokens.numel() == inputs["codes"].numel()
    torch.testing.assert_close(-tokens.mean(), teacher_forcing_loss(model, **inputs))
    x = inputs["codes"]
    rec = PreferencePair("folk", "", tmp_path / "a", tmp_path / "b", token_mask=[1.] * x.numel())
    loss = ar.Preferences(cfg, model).example(
        (rec, [inputs, dict(inputs, codes=x.flip(0))]), lambda row: teacher_forcing_loss(model, **row, tokens=True)
    )
    loss.backward()
    assert model.codebook0_head.hada_B2.grad.abs().sum() > 0


def test_oft_rejects_loraplus():
    from arrietty.training.peft_native import OFTLinear

    cfg = config("yue", adapter_kind="oft", loraplus_lr_ratio=2, loraplus_fail_if_unsupported=True)
    model = OFTLinear(nn.Linear(8, 8), rank=2, alpha=2)
    with pytest.raises(ConfigError, match="LoRA"):
        ar.optimizer(model, cfg)
