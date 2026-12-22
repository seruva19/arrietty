"""Exercise native base generation up to the sampler without downloading weights."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from arrietty.config import RunConfig


@pytest.fixture
def config(tmp_path):
    cfg = RunConfig(project_name="base", output_dir=tmp_path)
    cfg.run_mode = "generate"
    cfg.trainer.vendor_repo = tmp_path
    cfg.trainer.checkpoints_dir = tmp_path
    cfg.trainer.device = "cpu"
    cfg.trainer.precision = "fp32"
    cfg.eval.adapter_path = None
    cfg.eval.lyrics = "[verse]\nHello"
    return cfg


@pytest.mark.parametrize("backend,variant,flag", [
    ("acestep", "turbo", "--lora-path"),
    ("stable_audio3", "small-music-base", "--lora-ckpt-path"),
    ("funmusic", "InspireMusic-Base", "--adapter-path"),
    ("muse", "Muse-0.6b", "--adapter"),
    ("yue", "en_cot", "--adapter-path"),
])
def test_base_commands(config, tmp_path, monkeypatch, backend, variant, flag):
    from arrietty import acestep_runner, yue_runner
    from arrietty.training import acestep_infer, funmusic, muse, stable_audio3, yue_infer

    config.trainer.backend = backend
    config.trainer.model_variant = variant
    config.muse.validation_jsonl = tmp_path / "input.jsonl"
    config.muse.mucodec_repo = tmp_path
    monkeypatch.setattr(funmusic, "_prepare_funmusic_prompt_list", Mock(return_value=tmp_path / "list"))
    monkeypatch.setattr(funmusic, "prepare_funmusic_config", Mock(return_value=tmp_path / "config"))
    module = dict(acestep=acestep_runner, yue=yue_runner, funmusic=funmusic, muse=muse, stable_audio3=stable_audio3)[backend]
    build = getattr(module, f"build_{backend}_generate_commands")
    command = build(config, run_dir=tmp_path)[0]
    assert flag not in command and "--lora-strength" not in command and "None" not in command
    if backend == "acestep":
        assert acestep_infer._build_parser().parse_args(command[3:]).lora_path is None
    if backend == "yue":
        vendor = tmp_path / "inference"
        (vendor / "xcodec_mini_infer").mkdir(parents=True)
        (vendor / "infer.py").write_text("pass", encoding="utf-8")
        monkeypatch.setattr(yue_infer, "_bootstrap_vendor", Mock())
        monkeypatch.setattr(yue_infer, "_portable_vendor_source", lambda source, **kw: source)
        monkeypatch.setattr(yue_infer, "_merge_adapter", Mock(side_effect=AssertionError))
        monkeypatch.setattr(sys, "argv", command[2:])
        yue_infer.main()
        assert sys.argv[sys.argv.index("--stage1_model") + 1] == command[command.index("--stage1-model") + 1]
    config.eval.adapter_path = tmp_path / "adapter"
    adapted = build(config, run_dir=tmp_path)[0]
    assert adapted[adapted.index(flag) + 1] == str(config.eval.adapter_path)


class SamplerReached(Exception):
    pass


def run_until_sampler(generate, config, tmp_path):
    with pytest.raises(SamplerReached):
        generate(config, run_dir=tmp_path, log_event=Mock(), update_metrics=Mock())


def test_stable_audio_open(config, tmp_path, monkeypatch):
    from arrietty.training import stable_audio_open as runner

    model = MagicMock()
    monkeypatch.setattr(runner, "load_base_model", lambda cfg: (model, {"sample_size": 10, "sample_rate": 10}))
    monkeypatch.setattr(runner, "source_context", lambda path: nullcontext())
    monkeypatch.setattr(runner, "optimize_loaded_model", lambda *a, **kw: nullcontext())
    sampler = Mock(side_effect=SamplerReached)
    monkeypatch.setitem(sys.modules, "stable_audio_tools.inference.generation",
                        SimpleNamespace(generate_diffusion_cond=sampler))
    run_until_sampler(runner.generate_stable_audio_open, config, tmp_path)
    assert sampler.call_args.args[0] is model


def test_heartlib(config, tmp_path, monkeypatch):
    from arrietty.training import heartlib_generate as runner

    monkeypatch.setattr(sys, "path", sys.path.copy())
    for module, symbol in [("heartlib.heartcodec.modeling_heartcodec", "HeartCodec"),
                           ("heartlib.heartmula.modeling_heartmula", "HeartMuLa"), ("tokenizers", "Tokenizer")]:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{symbol: MagicMock()}))
    (tmp_path / "gen_config.json").write_text("{}", encoding="utf-8")
    for name in ("expected_variant_dir", "heartmula_model_directory"):
        monkeypatch.setattr(runner, name, Mock(return_value=tmp_path))
    monkeypatch.setattr(runner, "load_heartcodec_compatible", MagicMock())
    monkeypatch.setattr(runner, "_resolve_adapter_path", Mock(side_effect=AssertionError))
    monkeypatch.setattr(runner, "initialize_heartlib_rope_caches", Mock(side_effect=SamplerReached))
    run_until_sampler(runner.generate_heartlib, config, tmp_path)


def test_rule_guided_music(config, tmp_path, monkeypatch):
    from arrietty.training import rule_guided_music as runner

    monkeypatch.setattr(runner, "_load_components", lambda *a: (MagicMock(), Mock(), Mock()))
    monkeypatch.setattr(runner, "_upstream_imports", lambda path: nullcontext())
    monkeypatch.setattr(runner, "optimize_loaded_model", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(runner, "sample_scg", Mock(side_effect=SamplerReached))
    run_until_sampler(runner.generate_rule_guided_music, config, tmp_path)


def test_vidmuse(config, tmp_path, monkeypatch):
    from arrietty.training import vidmuse as runner

    config.vidmuse.video_path = tmp_path / "video.mp4"
    monkeypatch.setattr(runner, "read_video_conditions", Mock(return_value=(Mock(), Mock())))
    monkeypatch.setattr(runner, "load_vidmuse", Mock(side_effect=SamplerReached))
    run_until_sampler(runner.generate_vidmuse, config, tmp_path)
    runner.load_vidmuse.assert_called_once_with(config, None)


def test_versband(config, tmp_path, monkeypatch):
    import torch
    from arrietty.training import versband as runner

    config.versband.ae_checkpoint_path = tmp_path / "vae"
    config.versband.base_checkpoint_path = tmp_path / "base"
    config.versband.vocoder_path = tmp_path / "vocoder"
    monkeypatch.setattr(runner, "resolve_versband_asset_paths", Mock())
    monkeypatch.setattr(runner, "build_versband_inference_batch", Mock(return_value={"caption": {}}))
    monkeypatch.setattr(runner, "source_context", lambda path: nullcontext())
    monkeypatch.setattr(torch, "load", Mock(return_value={"state_dict": {}}))
    model = MagicMock()
    model.get_learned_conditioning.side_effect = SamplerReached
    monkeypatch.setattr(runner, "instantiate_cfm", Mock(return_value=model))
    run_until_sampler(runner.generate_versband, config, tmp_path)
    runner.instantiate_cfm.assert_called_once_with(config, tmp_path / "vae")
    torch.load.assert_called_once_with(tmp_path / "base", map_location="cpu", weights_only=True)


@pytest.mark.parametrize("stage", ["coarse", "coarse2fine", "both"])
def test_vampnet(config, tmp_path, monkeypatch, stage):
    from arrietty.training import vampnet as runner

    config.vampnet.stage = stage
    config.vampnet.variation_source = tmp_path / "input.wav"
    config.vampnet.variation_source.touch()
    monkeypatch.setattr(runner, "_base_dir", Mock(return_value=tmp_path))
    monkeypatch.setattr(runner, "_stage_path", lambda base, name: base / name)
    monkeypatch.setattr(runner, "upstream_context", lambda cfg: nullcontext(MagicMock()))
    monkeypatch.setattr(runner, "load_vampnet_checkpoint", MagicMock())
    monkeypatch.setattr(runner, "optimize_loaded_model", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(runner, "load_clip", Mock(side_effect=SamplerReached))
    run_until_sampler(runner.generate_vampnet, config, tmp_path)
    assert runner.load_vampnet_checkpoint.call_count == (2 if stage == "both" else 1)


def test_yue2_base_override_validates_shipped_example():
    from pathlib import Path

    from arrietty.cli import _apply_generate_overrides, load_run_config

    config = load_run_config(Path(__file__).resolve().parents[1] / "configs/yue2/example.yaml",
                             run_mode="generate", validate=False)
    _apply_generate_overrides(config, base_model=True, adapter=None, output=None)
    assert config.yue2.generation_mode == "base"
    assert config.yue2.nar_companion == "none"
    assert config.eval.adapter_path is None
    config.validate()
