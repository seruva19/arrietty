"""Policy integration checks with tiny CPU models and local audio."""

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from arrietty import songgeneration_assets
from arrietty.config import ConfigError, RunConfig
from arrietty.config_music_policies import MultiLoraSlot, MultiLoraStack, PreferencePolicy, RewardPolicy, VocalOptions
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph
from arrietty.training import (
    auffusion_flow, evaluation_grid_runtime, flow_losses, music_flow, music_host, music_vocal,
    open_generation, preference_io, rewards, runtime_execute,
)
from test_base_comparison_audiox import _run
from test_evaluation_grid_runtime import _config, _managed, _scalar, _wav
from test_music_host import _clips


def test_reward_switch_round_trip(tmp_path):
    cfg = RunConfig("music", tmp_path, reward_scorer=RewardPolicy(("clap",), unsafe_single_reward=True))
    assert RunConfig.from_dict(cfg.to_dict(), validate=False).reward_scorer == cfg.reward_scorer
    bad = cfg.to_dict()
    bad["reward_scorer"]["unsafe_single_reward"] = "false"
    with pytest.raises(ConfigError, match="boolean"):
        RunConfig.from_dict(bad, validate=False)


@pytest.mark.parametrize("zero", [True, False])
def test_seed_prompt_frames(tmp_path, zero):
    cfg = RunConfig("music", tmp_path, vocal_options=VocalOptions())
    cfm = NS(sigma_min=0.1, zero_prompt_speech_token=zero, criterion=nn.MSELoss(),
             estimator=lambda mixed, *args: mixed)
    condition = torch.ones(1, 5, 3)
    music_vocal.VocalFlow(cfg).seed_loss(cfm, torch.ones(1, 2, 5), [5], [2], condition, None)
    assert (condition[0, :2] == int(not zero)).all()
    assert (condition[0, 2:] == 1).all()


def test_vocal_limits_and_score(tmp_path):
    cfg = RunConfig("music", tmp_path, vocal_options=VocalOptions(audio_loss_weight=0.1))
    with pytest.raises(ConfigError, match="decoder"):
        music_vocal.VocalFlow(cfg)
    fields = music_vocal._slice_score(["a b", "C4 E4", "2 4", "1 2", "0 0"], 3, 0.5, 2)
    assert fields[2:4] == ["1.0 2.0", "0.5 1.0"]
    cfg.trainer.backend = "seedvc"
    with pytest.raises(ConfigError, match="Invalid Multi-LoRA count"):
        MultiLoraStack((MultiLoraSlot(tmp_path),) * 17, multilora_export_path=tmp_path / "out.safetensors")


def test_reference_and_mask_intersections(tmp_path):
    cfg = RunConfig("music", tmp_path)
    cfg.lora.anchor_alpha = 1
    model = nn.Linear(1, 1)
    flow = music_flow.FlowTraining(cfg, model, cfg.audiox)
    grad = []

    def predict():
        grad.append(torch.is_grad_enabled())
        return model(torch.ones(2, 1))

    flow.loss(predict, torch.zeros(2, 1), torch.ones(2)).backward()
    assert grad == [False, True]
    mask = torch.tensor([[True, True, False], [False, True, False], [False, False, True]])
    x = torch.tensor([[1., 2., 3.], [8., 4., 5.], [0., 0., 0.]], requires_grad=True)
    loss = flow_losses.contrastive_fm_loss(x, torch.zeros_like(x), mask)
    torch.testing.assert_close(loss, torch.exp(torch.tensor(-16.)))
    loss.backward()
    assert x.grad.nonzero().tolist() == [[1, 1]]


@pytest.mark.parametrize("backend,option", [
    ("tango2", "dpo"), ("audioldm", "apg_enabled"), ("musicgen", "dop_enabled"),
    ("seedvc", "anchor_alpha"), ("acestep", "anchor_alpha"), ("diffsinger", "preference_rl"),
    ("songbloom", "manifest_csv"),
])
def test_unsupported_policy(tmp_path, backend, option):
    cfg = RunConfig("music", tmp_path)
    cfg.trainer.backend = backend
    if option in ("dop_enabled", "anchor_alpha"):
        setattr(cfg.lora, option, True)
    elif option == "apg_enabled":
        cfg.audio_diffusion.apg_enabled = True
    else:
        cfg.preference_rl = PreferencePolicy(True)
        if option == "dpo":
            cfg.audio_diffusion.objective = option
    with pytest.raises(ConfigError, match=option):
        cfg.validate()


def test_auffusion_real_minibatch(tmp_path, monkeypatch):
    cfg = RunConfig("music", tmp_path)
    cfg.trainer.backend = "auffusion"
    cfg.trainer.batch_size, cfg.trainer.epochs = 2, 1
    cfg.audio_diffusion.contrastive_fm_weight = cfg.audio_diffusion.dispersive_weight = 0.5
    cfg.lora.rank = 2
    width = auffusion_flow._projection()[0].in_features
    rows = [(torch.ones(n, width), torch.zeros(n)) for n in (3, 5, 2)]
    monkeypatch.setattr(open_generation, "_training_pairs", lambda *_: rows)
    masks = []
    original = flow_losses.contrastive_fm_loss

    def contrastive(pred, target, mask):
        masks.append(mask.sum(1).tolist())
        result = original(pred, target, mask)
        if len(mask) > 1:
            assert result.item() > 0
        return result

    monkeypatch.setattr(flow_losses, "contrastive_fm_loss", contrastive)
    auffusion_flow.train(cfg, tmp_path, lambda *_: None, lambda *_: None)
    assert masks == [[3, 5], [2]]


@pytest.mark.parametrize("backend", ["audiox", "acestep"])
def test_connected_stack_without_checkpoint(tmp_path, backend):
    graph = _inference_template_graph(tmp_path, backend)
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["checkpoint-stack"]["params"]["selected_checkpoint_path"] = ""
    nodes["inference"]["params"]["compare_base"] = True
    graph["nodes"].append(dict(id="stack", type="multilora_stack", params={"slot_1_adapter_path": str(tmp_path)}))
    graph["edges"].append(dict(source="stack", source_port="multilora_stack", target="inference",
                               target_port="multilora_stack"))
    cfg = compile_graph_spec(graph, project_root=tmp_path).config
    assert cfg.eval.compare_base and not cfg.eval.adapter_path
    assert runtime_execute._generic_selected_adapter(cfg) == tmp_path


@pytest.mark.parametrize("backend", ["audiox", "ezaudio"])
def test_stack_only_comparison(tmp_path, backend, monkeypatch):
    managed, cfg = _run(tmp_path, backend)
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(tmp_path),))
    seen = []
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *a, **k: None)
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda managed, config: seen.append(config))
    runtime_execute._execute_generate(managed, cfg)
    assert [item.multilora_stack for item in seen] == [None, cfg.multilora_stack]
    assert all(item.eval.adapter_path is None for item in seen)


def test_grid_stack_export_once(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    path = tmp_path / "adapter"
    path.mkdir()
    torch.save({"p.lora_A": torch.ones(1)}, path / "lora.pt")
    cfg.eval.adapter_path = None
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(path),), multilora_export_path=tmp_path / "blend.safetensors")
    seen = []
    monkeypatch.setattr(runtime_execute, "_execute_single_generate_impl", _scalar(seen))
    runtime_execute.execute_backend_run(_managed(cfg, "grid"), cfg)
    trained = [c for c, *_ in seen if c.multilora_stack]
    assert len(trained) == 4 < len(seen)
    assert all(c.eval.adapter_path is None for c in trained)
    assert sum(bool(c.multilora_stack.multilora_export_path) for c in trained) == 1
    cfg.trainer.backend = "yue2"
    assert evaluation_grid_runtime._branch(cfg, NS(variant="base")).multilora_stack is None


def test_legacy_rewards_and_effective_prompt(tmp_path, monkeypatch):
    managed, cfg = _run(tmp_path, "audiox")
    cfg.eval.compare_base = False
    cfg.eval.output_policy = "legacy_explicit"
    cfg.eval.style_prompt, cfg.audiox.prompt = "wrong", "piano"
    cfg.reward_scorer = RewardPolicy()
    output = tmp_path / "external.wav"
    cfg.eval.audio_output = output
    prompts = []

    def score(self, files, *, prompt, lyrics):
        prompts.append(prompt)
        return [rewards.RewardResult(1, {"a": 1, "b": 1}, {}, {}) for _ in files]

    monkeypatch.setattr(rewards.CompositeRewardScorer, "score", score)
    monkeypatch.setattr(runtime_execute, "_execute_generate", lambda *_: _wav(output))
    runtime_execute.execute_backend_run(managed, cfg)
    record, = json.loads((managed.record.output_dir / "generated_rewards.json").read_text())
    assert record["reward"]["score"] == 1 and Path(record["path"]) == output
    music_host.rank_candidates(cfg, tmp_path, [record, dict(record)])
    assert prompts == ["piano", "piano"]
    assert rewards._wer("[Verse 2] [00:01.20] Hello, WORLD!", "hello world") == 0


def test_host_conditioning_duration_and_paths(tmp_path):
    cfg = RunConfig("music", tmp_path)
    cfg.trainer.backend = "stable_audio3"
    cfg.stable_audio3.dataset_prep_enabled = True
    cfg.stable_audio3.min_chunk_seconds = 1
    cfg.stable_audio3.normalize_case = False
    cfg.dataset.max_duration = None
    _clips(tmp_path)
    manifest = cfg.dataset.manifest_csv = tmp_path / "input.csv"
    manifest.write_text("audio_path,split,title,tags\ntone.wav,train,Night,piano\nsilence.wav,test,Sky,drums\n")
    prepared = music_host.prepare_dataset(cfg, tmp_path)
    with prepared.dataset.manifest_csv.open(encoding="utf-8") as stream:
        train, test = csv.DictReader(stream)
    assert train["caption"] == "piano, Night"
    assert test["title"] == "Sky" and test["tags"] == "drums" and test["split"] == "test"
    assert Path(test["audio_path"]) == tmp_path / "silence.wav"
    cfg.dataset.max_duration = 0.5
    with pytest.raises(ConfigError, match="min_chunk"):
        music_host.prepare_dataset(cfg, tmp_path)


def test_small_pool_margin_append_and_review_source(tmp_path, monkeypatch):
    cfg = RunConfig("music", tmp_path)
    cfg.trainer.backend = "stable_audio3"
    cfg.eval.style_prompt = "folk"
    run = tmp_path / "run"
    run.mkdir()
    files = _clips(tmp_path)
    outputs = [dict(path=str(p), status="generated") for p in files]
    margin = 1e-6

    def score(*args, **kwargs):
        return [rewards.RewardResult(z, {"a": value, "b": value}, {}, {}) for z, value in [(1, margin), (-1, 0)]]

    monkeypatch.setattr(rewards.CompositeRewardScorer, "score", score)
    music_host.rank_candidates(cfg, run, outputs)
    path = run / "candidate_preferences.jsonl"
    assert not path.exists()
    margin = 0.25
    for prompt in ("first", "second", "first"):
        cfg.eval.style_prompt = prompt
        music_host.rank_candidates(cfg, run, outputs)
    rows = preference_io.load_preference_dataset(path)
    assert [r.prompt for r in rows] == ["first", "second"]
    assert all(r.weight == 0.25 and r.chosen_audio.is_relative_to(run) for r in rows)
    cfg.preference_rl = PreferencePolicy(True, "auto", path)
    music_host.export_reviews(cfg, run)
    assert len(preference_io.load_preference_dataset(run / "review_preferences.jsonl")) == 2


@pytest.mark.skipif(os.name != "nt", reason="Windows stage paths")
@pytest.mark.parametrize("relative", ["../x", "./x", "a/./b", "a\\b", "c:/x", "CON", "prn.txt", "Aux", "nul.wav",
                                      "dir/COM1.bin", "LPT9", "file. ", "a//b"])
def test_windows_stage_names(tmp_path, relative):
    info = tmp_path.stat()
    with pytest.raises(RuntimeError, match="Unsafe"):
        songgeneration_assets._open_stage_file(tmp_path, relative, (info.st_dev, info.st_ino))
    assert songgeneration_assets._secure_publication_supported()



def test_ezaudio_overflow_preserves_budget_and_ema(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from arrietty.training import ezaudio

    torch.manual_seed(7)
    cfg = RunConfig("music", tmp_path)
    cfg.trainer.backend, cfg.trainer.precision = "ezaudio", "fp32"
    cfg.trainer.epochs = cfg.trainer.gradient_accumulation = cfg.trainer.batch_size = 1
    cfg.ezaudio.max_steps = 1
    cfg.lora.ema_mode = "exp"

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = NS(in_blocks=[], mid_block=None, out_blocks=[])
            self.q = nn.Linear(1, 1)

        def forward(self, noisy, *args, **kwargs):
            return self.q(noisy.unsqueeze(-1)).squeeze(-1), torch.ones_like(noisy)

    class Overflow:
        attempts = 0

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return 8 if not self.attempts else 4

        def step(self, optimizer):
            if self.attempts:
                optimizer.step()

        def update(self):
            self.attempts += 1

    scaler = Overflow()
    net = Net()
    vae = NS(encoder=lambda x: x, bottleneck=NS(encode=lambda x: x))
    noise = NS(add_noise=lambda z, *_: z, get_velocity=lambda z, *_: z)
    params = {"autoencoder": {"shift": 0, "scale": 1}, "text_encoder": {"cfg": 0, "max_length": 4}}
    components = net, vae, None, None, noise, params, torch.device("cpu")
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *a, **k: scaler)
    monkeypatch.setattr(ezaudio, "_training_controls", lambda *_: None)
    monkeypatch.setattr(ezaudio, "_assets", lambda *_: {})
    monkeypatch.setattr(ezaudio, "_rows", lambda *_: [(None, "song")] * 2)
    monkeypatch.setattr(ezaudio, "_audio", lambda *a, **k: torch.ones(ezaudio.LATENT_CHANNELS, 500))
    monkeypatch.setattr(ezaudio, "_caption", lambda *_: (None, None))
    monkeypatch.setattr(ezaudio, "_load_components", lambda *_: components)
    monkeypatch.setattr(ezaudio, "optimize_loaded_model", lambda *a, **k: nullcontext())
    monkeypatch.setattr(ezaudio, "_adapter_metadata", lambda *_: {})
    monkeypatch.setattr(ezaudio, "_inject_lora", lambda m, c: (m, music_flow.inject_native(c, m, ["q"])))
    progress, averages = [], []
    update = flow_losses.PowerEMA.update

    def observe(ema):
        update(ema)
        averages.append((ema.mode, ema.step))

    monkeypatch.setattr(flow_losses.PowerEMA, "update", observe)
    ezaudio.train_ezaudio_lora(cfg, run_dir=tmp_path, log_event=lambda *_: None,
                               update_metrics=lambda step, *_: progress.append(step))
    assert scaler.attempts == 2 and progress == [1] and averages == [("exp", 1)]


@pytest.mark.parametrize("branch", ["ar", "nar"])
def test_yue2_branch_only_comparison(tmp_path, monkeypatch, branch):
    cfg = RunConfig("music", tmp_path, run_mode="generate")
    cfg.trainer.backend = "yue2"
    cfg.eval.compare_base = True
    cfg.yue2.nar_companion = "mothersuperior-v4"
    setattr(cfg.eval, branch + "_adapter_path", tmp_path / branch)
    assert runtime_execute._generic_selected_adapter(cfg) == tmp_path / branch
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(tmp_path / "extra"),))
    seen = []
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda managed, config: seen.append(config))
    runtime_execute._execute_generate(_managed(cfg, "pair"), cfg)
    base, trained = seen
    assert base.yue2.generation_mode == "base" and base.yue2.nar_companion == "none"
    assert base.eval.adapter_path is base.eval.ar_adapter_path is base.eval.nar_adapter_path is None
    assert base.multilora_stack is None
    assert trained.eval.adapter_path is None and trained.multilora_stack == cfg.multilora_stack
    assert getattr(trained.eval, branch + "_adapter_path") == tmp_path / branch
    assert trained.yue2.generation_mode == "adapter"


@pytest.mark.parametrize("filename", ["adapter_model.safetensors", "custom.safetensors", "lora.pt"])
def test_grid_rejects_fixed_slot_payload_alias(tmp_path, filename):
    cfg = _config(tmp_path)
    cfg.eval.adapter_path = None
    cfg.eval.evaluate_saved_checkpoints = True
    a, b = tmp_path / "step-000001", tmp_path / "step-000002"
    b.mkdir()
    (b / filename).touch()
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(a), MultiLoraSlot(b / filename)))
    with pytest.raises(ConfigError, match="overlaps"):
        evaluation_grid_runtime.execute_checkpoint_grid(_managed(cfg, "sweep"), cfg, [a, b], pytest.fail)
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(b), MultiLoraSlot(b / filename)))
    with pytest.raises(ConfigError, match="overlaps"):
        evaluation_grid_runtime.preflight_grid(cfg)


def test_grid_rewards_by_prompt_and_stack_sweep(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    cfg.eval.compare_base = False
    cfg.eval.adapter_path = None
    cfg.eval.evaluate_saved_checkpoints = True
    fixed = MultiLoraSlot(tmp_path / "fixed")
    cfg.multilora_stack = MultiLoraStack((MultiLoraSlot(tmp_path / "stack", lm_scale=0.25), fixed))
    cfg.reward_scorer = RewardPolicy()
    managed = _managed(cfg, "rewards")
    calls = []

    def score(self, files, *, prompt, lyrics):
        calls.append((prompt, len(files)))
        return [rewards.RewardResult(1, {prompt: 1}, {}, {}) for _ in files]

    monkeypatch.setattr(rewards.CompositeRewardScorer, "score", score)
    seen = []
    paths = [tmp_path / "stack", tmp_path / "step-000002"]
    def render(managed, mapped, *, run_dir):
        _scalar(seen)(managed, mapped, run_dir=run_dir)
        (mapped.eval.audio_output / "details.analysis.json").write_text("{}")
        (mapped.eval.audio_output / "notes.txt").write_text("notes")

    evaluation_grid_runtime.execute_checkpoint_grid(managed, cfg, paths, render)
    assert len(seen) == 8
    assert sorted(calls) == [("bright piano", 4), ("warm strings", 4)]
    journal = json.loads((managed.record.output_dir / "eval.outputs.json").read_text())
    assert len(journal["outputs"]) == 16
    for (mapped, *_), attempt in zip(seen, journal["attempts"], strict=True):
        assert mapped.eval.adapter_path is None
        checkpoint = Path(attempt["grid"]["checkpoint_path"])
        assert mapped.multilora_stack.multilora_slots == (MultiLoraSlot(checkpoint, lm_scale=0.25), fixed)
    assert {m.multilora_stack.multilora_slots[0].adapter_path for m, *_ in seen} == set(paths)
    for item in journal["outputs"]:
        if item["path"].endswith(".json"):
            assert "reward" not in item
            continue
        prompt = {"a": "warm strings", "b": "bright piano"}[item["lineage"]["grid"]["prompt_id"]]
        assert item["reward"]["breakdown"] == {prompt: 1}

    with pytest.raises(ConfigError, match="overlaps"):
        evaluation_grid_runtime.execute_checkpoint_grid(managed, cfg, [*paths, fixed.adapter_path], pytest.fail)
