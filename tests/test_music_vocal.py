"""Offline vocal adapter, flow and preparation integration checks."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import soundfile as sf
import torch
from safetensors.torch import load_file
from torch import nn

from arrietty.config import RunConfig
from arrietty.config_music_policies import MultiLoraSlot, MultiLoraStack, VOCAL_BACKENDS, VocalOptions
from arrietty.config_training import LoraConfig
from arrietty.training import diffsinger, music_ar, music_vocal as vocal


def config(backend, **options):
    cfg = RunConfig(project_name="voice", output_dir=None)
    return replace(cfg, trainer=replace(cfg.trainer, backend=backend, learning_rate=0.01),
                   lora=LoraConfig(rank=2, alpha=4, target_modules=["0"], dropout=0, **options))


@pytest.mark.parametrize("backend", sorted(VOCAL_BACKENDS))
def test_defaults_and_round_trip(backend, tmp_path):
    cfg = config(backend)
    assert not vocal.enabled(cfg) and vocal.prepare(cfg, tmp_path) is cfg
    model = nn.Linear(4, 4)
    assert type(vocal.optimizer(model, cfg, model.parameters())) is torch.optim.AdamW
    assert "vocal_options" not in cfg.to_dict()
    opts = VocalOptions(trim_silence=True, normalize_loudness=True, align_lrc=True, silence_margin_seconds=0.1,
                        timestep_sampling="mode", timestep_metrics=True, audio_loss_weight=0.1)
    payload = replace(cfg, vocal_options=opts, output_dir=tmp_path).to_dict()
    assert RunConfig.from_dict(payload, validate=False).vocal_options == opts


@pytest.mark.parametrize("backend", sorted(VOCAL_BACKENDS))
@pytest.mark.parametrize("kind", ["oft", "dora_rows", "lokr", "lora", "loha", "lora_xs"])
def test_train_save_reload(backend, kind, tmp_path):
    torch.manual_seed(8)
    cfg = config(backend, adapter_kind=kind, ema_mode="power", loraplus_lr_ratio=1 if kind == "oft" else 2,
                 loraplus_scope="all_b_factors" if kind in {"lokr", "loha", "lora_xs"} else "lora_ab",
                 use_rslora=kind == "lora", init_mode="pissa" if kind == "lora" else "default")
    cfg = replace(cfg, trainer=replace(cfg.trainer, optimizer_type="came" if kind in ("lokr", "loha") else "muon"))
    model = nn.Module()
    model.fs2 = nn.Sequential(nn.Linear(8, 8))
    model.denoise_fn = nn.Sequential(nn.Linear(8, 8))
    base = deepcopy(model)
    if backend == "diffsinger":
        diffsinger._inject(model, cfg)
    else:
        music_ar.inject(model, cfg)
    opt = vocal.optimizer(model, cfg, model.parameters())
    if kind == "lora":
        assert [g["lr"] for g in opt.param_groups] == [0.01, 0.02]
    avg = music_ar.Average(model, cfg, opt)
    x = torch.randn(4, 8)
    for _ in range(2):
        opt.zero_grad()
        model.fs2(model.denoise_fn(x)).square().mean().backward()
        opt.step()
    assert avg.ema.step == 2
    assert vocal.save(model, cfg, tmp_path, avg, pytest.fail, base_sha256="hash")
    cfg = replace(cfg, eval=replace(cfg.eval, adapter_path=tmp_path))
    vocal.load(base, cfg, pytest.fail, "hash")
    torch.testing.assert_close(base.fs2(x), model.fs2(x))


@pytest.mark.parametrize("backend", sorted(VOCAL_BACKENDS))
@pytest.mark.parametrize("method", ["linear", "slerp", "ties", "dare"])
def test_blend_export_and_restore(tmp_path, backend, method):
    torch.manual_seed(71)
    cfg = config(backend, use_rslora=True)
    model = nn.Sequential(nn.Linear(8, 8))
    slots = []
    for i, scale in enumerate((0.3, 0.7)):
        adapted = deepcopy(model)
        music_ar.inject(adapted, cfg)
        with torch.no_grad():
            adapted[0].lora_B.normal_()
        path = tmp_path / str(i)
        music_ar.save(adapted, path)
        slots.append(MultiLoraSlot(path, lm_scale=scale, dit_scale=scale))
    export = tmp_path / "voice.safetensors"
    cfg = replace(cfg, multilora_stack=MultiLoraStack(tuple(slots), method, export))
    x = torch.eye(8)
    clean = model(x).detach()
    with vocal.stack(model, cfg):
        mixed = model(x)
        assert not torch.allclose(mixed, clean)
    torch.testing.assert_close(model(x), clean)
    state = load_file(export)
    key = "lora_lm_0" if backend == "prompt_singer" else "lora_dit_0"
    delta = state[key + ".lora_up.weight"] @ state[key + ".lora_down.weight"]
    torch.testing.assert_close(mixed, clean + delta.T)


@pytest.mark.parametrize("backend", ["seedvc", "yingmusic_singer", "yingmusic_singer_v1"])
@pytest.mark.parametrize("sampling", ["logit_normal", "mode"])
def test_masked_objectives(backend, sampling, monkeypatch):
    from arrietty.training import yingmusic_singer_runtime as plus, yingmusic_singer_v1_runtime as v1

    torch.manual_seed(1)
    opts = VocalOptions(timestep_sampling=sampling, flow_shift=1.5, timestep_metrics=True,
                        dispersive_weight=0.2, audio_loss_weight=0.1)
    flow = vocal.VocalFlow(NS(vocal_options=opts), lambda x: x[:, :2].repeat_interleave(8, dim=-1))
    v = torch.randn(1, 32, 4, requires_grad=True)
    if backend == "seedvc":
        cfm = NS(estimator=lambda *args: v.transpose(1, 2), sigma_min=1e-6,
                 zero_prompt_speech_token=False, criterion=nn.L1Loss())
        loss = flow.seed_loss(cfm, torch.randn(1, 4, 32), [32], [8], None, None)
    else:
        mask = NS(mask_from_frac_lengths=lambda *args: torch.arange(32)[None] >= 8)
        runtime = NS(vocal_flow=flow, upstream=NS(utils=mask, common=mask), device=torch.device("cpu"),
                     decoder=lambda **kw: v, singer=NS(transformer=lambda **kw: (v, None)))
        clip = dict(x1=torch.randn(32, 4), tokens=torch.ones(32), notes=torch.ones(32), midi=torch.ones(32, 4))
        monkeypatch.setattr(v1, "activated", lambda *args: nullcontext())
        terms = (plus.flow_matching_terms(runtime, clip, dropout=False, cka_weight=0)
                 if backend == "yingmusic_singer" else v1.flow_matching_terms(runtime, clip, dropout=False))
        loss = terms["loss"]
    loss.backward()
    assert v.grad.isfinite().all() and v.grad.abs().sum() and not v.grad[:, :8].any()
    assert len(flow.values()) == 4 and sum(flow.metrics.counts) == 1


@pytest.mark.parametrize("backend", sorted(VOCAL_BACKENDS))
@pytest.mark.parametrize("use_audio_dir", [False, True])
def test_prepared_inputs(tmp_path, backend, use_audio_dir):
    from arrietty.training.music_dataset_prep import integrated_lufs

    cfg = config(backend)
    wave = torch.zeros(144000)
    wave[24000:120000] = 0.1 * torch.cos(torch.arange(96000) * (440 * torch.pi / 48000))
    audio = tmp_path / "wavs"
    audio.mkdir()
    sf.write(audio / "voice.wav", wave.numpy(), 48000)
    (audio / "voice.lrc").write_text("[00:00.50]first\n[00:01.50]second")
    manifest = tmp_path / "clips.csv"
    manifest.write_text("audio_path,phones,phone_durations,gender\nwavs/voice.wav,a b,1.5 1.5,female\n")
    (tmp_path / "transcriptions.txt").write_text("voice|song|a b|C4 D4|1.5 1.5|1.5 1.5|0 0")
    cfg = replace(cfg, dataset=replace(cfg.dataset, manifest_csv=manifest),
                  diffsinger=replace(cfg.diffsinger, raw_data_dir=tmp_path),
                  vocal_options=VocalOptions(trim_silence=True, silence_margin_seconds=0, normalize_loudness=True,
                                             align_lrc=True, chunk_duration_seconds=1.2))
    if use_audio_dir:
        manifest.write_text(manifest.read_text().replace("wavs/voice.wav", "voice.wav"))
        cfg = replace(cfg, dataset=replace(cfg.dataset, audio_dir=audio))
    new = vocal.prepare(cfg, tmp_path)
    root = tmp_path / "prepared_vocals"
    paths = sorted((root / "wavs").glob("*.wav"))
    assert len(paths) == 2
    for path in paths:
        samples, rate = sf.read(path, always_2d=True)
        assert len(samples) == rate == 48000
        assert integrated_lufs(samples.T) == pytest.approx(-14, abs=0.1)
    if backend == "diffsinger":
        assert "first|a|C4" in (new.diffsinger.raw_data_dir / "transcriptions.txt").read_text()
    elif backend.startswith("yingmusic"):
        assert "second" in new.dataset.manifest_csv.read_text()


@pytest.mark.parametrize("backend", sorted(VOCAL_BACKENDS))
def test_training_export_includes_current_voice(tmp_path, backend):
    torch.manual_seed(4)
    cfg = config(backend, adapter_kind="dora")
    model = nn.Sequential(nn.Linear(8, 8, bias=False))
    base = deepcopy(model)
    music_ar.inject(model, cfg)
    with torch.no_grad():
        model[0].lora_B.normal_()
    opt = vocal.optimizer(model, cfg, model.parameters())
    output = tmp_path / "voice.safetensors"
    policy = MultiLoraStack(multilora_export_path=output)
    cfg = replace(cfg, multilora_stack=policy)
    vocal.save(model, cfg, tmp_path / "final_adapter", music_ar.Average(model, cfg, opt), pytest.fail)
    state = load_file(output)
    prefix = "lora_lm_0" if backend == "prompt_singer" else "lora_dit_0"
    delta = state[prefix + ".lora_up.weight"] @ state[prefix + ".lora_down.weight"]
    x = torch.eye(8)
    torch.testing.assert_close(model(x), base(x) + delta.T)


@pytest.mark.parametrize("backend", sorted(VOCAL_BACKENDS))
def test_studio_vocal_policy(backend, tmp_path):
    import json
    from pathlib import Path
    from arrietty.graph_compile import compile_graph_spec

    path = Path(__file__).parents[1] / "configs" / backend / "workflow-training.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    options = dict(trim_silence=True, normalize_loudness=True, align_lrc=True, silence_threshold_db=-39.0)
    if backend not in ("diffsinger", "prompt_singer"):
        options.update(timestep_sampling="logit_normal", audio_loss_weight=0.25)
    graph["nodes"].append(dict(id="voice", type="vocal_options", params=options))
    graph["edges"].append(dict(source="voice", source_port="vocal_options", target="trainer", target_port="vocal_options"))
    payload = compile_graph_spec(graph, tmp_path).config_payload
    cfg = RunConfig.from_dict(payload, base_dir=tmp_path)
    assert options.items() <= cfg.to_dict()["vocal_options"].items()


def test_oft_rejects_loraplus():
    from arrietty.config import ConfigError
    from arrietty.training.peft_native import OFTLinear

    cfg = config("seedvc", adapter_kind="oft", loraplus_lr_ratio=2, loraplus_fail_if_unsupported=True)
    model = OFTLinear(nn.Linear(8, 8), rank=2, alpha=2)
    with pytest.raises(ConfigError, match="LoRA"):
        vocal.optimizer(model, cfg, model.parameters())
