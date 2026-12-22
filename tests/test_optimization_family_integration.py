from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from arrietty.config import ConfigError, RunConfig
from arrietty.config_model_optimization import validate_native_model_engine
from arrietty.training import audiocraft, audio_diffusion, music_analysis_native, text2midi_native
from arrietty.training.optimization_capabilities import optimization_hidden_fields, supports_frozen_quantization


def _session_spy(events):
    @contextmanager
    def session(model, config, **kwargs):
        events.append(("enter", model, kwargs))
        try:
            yield
        finally:
            events.append(("close", model, kwargs))

    return session


def test_audiocraft_training_closes_optimization_on_failure(monkeypatch, tmp_path):
    lm = nn.Linear(2, 2)
    model = SimpleNamespace(lm=lm)
    trainer = SimpleNamespace(backend="jasco", device="cpu")
    config = SimpleNamespace(trainer=trainer)
    events = []
    monkeypatch.setattr(audiocraft, "read_audiocraft_rows", lambda _config: [{}])
    monkeypatch.setattr(audiocraft, "load_audiocraft", lambda _config: model)
    monkeypatch.setattr(audiocraft, "inject_lora", lambda *_args: object())
    monkeypatch.setattr(audiocraft, "_move_audiocraft_model", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(audiocraft, "move_condition_provider", lambda *_args: None)
    monkeypatch.setattr(audiocraft, "optimize_loaded_model", _session_spy(events))

    def fail(*_args):
        assert events[-1][0] == "enter"
        raise RuntimeError("training failed")

    monkeypatch.setattr(audiocraft, "_train_loaded_audiocraft", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        audiocraft.train_audiocraft_lora(config, run_dir=tmp_path, log_event=lambda *_: None,
                                         update_metrics=lambda *_: None)
    assert [event[0] for event in events] == ["enter", "close"]
    assert events[0][1] is lm and events[0][2]["mode"] == "train"


def test_diffusion_spatial_stacks_include_single_block():
    class Spatial(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([nn.Linear(2, 2)])

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = Spatial()
            self.up = Spatial()

    from arrietty.training.block_swap import find_spatial_transformer_blocks

    unet = UNet()
    assert find_spatial_transformer_blocks(unet) == (unet.down.transformer_blocks[0], unet.up.transformer_blocks[0])


def test_audio_diffusion_uses_optimization_for_train_and_generation(monkeypatch, tmp_path):
    unet = nn.Linear(2, 2)
    bundle = SimpleNamespace(unet=unet)
    trainer = SimpleNamespace(backend="audioldm", device="cpu", gradient_checkpointing=False,
                              quantization_mode="none")
    config = SimpleNamespace(trainer=trainer, eval=SimpleNamespace(adapter_path=tmp_path),
                             audio_diffusion=SimpleNamespace(objective="sft"))
    events = []
    monkeypatch.setattr(audio_diffusion, "AudioDiffusionDataset", lambda _config: [])
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(audio_diffusion, "load_bundle", lambda *_args: (bundle, "diffusers"))
    monkeypatch.setattr(audio_diffusion, "inject_lora", lambda *_args: object())
    monkeypatch.setattr(audio_diffusion, "_move_bundle", lambda *_args: None)
    monkeypatch.setattr(audio_diffusion, "_freeze_fixed_components", lambda *_args: None)
    monkeypatch.setattr(audio_diffusion, "_fixed_components", lambda *_args: ())
    monkeypatch.setattr(audio_diffusion, "optimize_loaded_model", _session_spy(events))

    def run(*_args):
        assert events[-1][0] == "enter"

    monkeypatch.setattr(audio_diffusion, "_train_loaded_diffusion", run)
    monkeypatch.setattr(audio_diffusion, "_generate_loaded_diffusion", run)
    hooks = dict(run_dir=tmp_path, log_event=lambda *_args: None, update_metrics=lambda *_args: None)
    trainer.batch_size = 1
    audio_diffusion.train_audio_diffusion_lora(config, **hooks)
    audio_diffusion.generate_audio_diffusion(config, **hooks)
    assert [event[0] for event in events] == ["enter", "close", "enter", "close"]
    assert events[0][2]["mode"] == "train" and events[2][2]["mode"] == "infer"


def test_music_transcription_runs_inside_optimization_session(monkeypatch, tmp_path):
    class Transcriber(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(1, 1)

        def transcribe(self, _source):
            assert events[-1][0] == "enter"
            assert not self.projection.weight.requires_grad
            return {"midi": b"midi", "abc": "C", "events": []}

    events = []
    model = Transcriber()
    config = SimpleNamespace(trainer=SimpleNamespace(backend="sheetsage2", device="cpu", quantization_mode="int8"))
    monkeypatch.setattr(music_analysis_native, "_transformer", lambda _config: model)
    monkeypatch.setattr(music_analysis_native, "optimize_loaded_model", _session_spy(events))
    output = tmp_path / "result.mid"
    assert music_analysis_native.transcribe(config, tmp_path / "input.wav", output) == {"abc": "C", "events": []}
    assert output.read_bytes() == b"midi"
    assert [event[0] for event in events] == ["enter", "close"]
    assert events[0][2]["mode"] == "infer"


def test_text2midi_fits_saves_and_reloads_inside_sessions(monkeypatch, tmp_path):
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.projection.weight.copy_(torch.eye(4))

        def forward(self, _ids, _mask, tokens):
            return self.projection(torch.nn.functional.one_hot(tokens % 4, 4).float())

        def generate(self, _ids, _mask, **_kwargs):
            assert events[-1][0] == "enter"
            assert not self.projection.weight.requires_grad
            return torch.tensor([[1, 2]])

    class Batch:
        input_ids = torch.tensor([[1]])
        attention_mask = torch.tensor([[1]])

        def to(self, _device):
            return self

    class Remi:
        def encode(self, _path):
            return SimpleNamespace(ids=[1, 2, 3])

        def decode(self, _tokens):
            return SimpleNamespace(dump_midi=lambda path: open(path, "wb").close())

    events = []
    trainer = SimpleNamespace(device="cpu", learning_rate=0.1, epochs=1)
    config = SimpleNamespace(trainer=trainer, lora=SimpleNamespace(rank=2, alpha=2),
                             audio_midi=SimpleNamespace(prompt="piano"), eval=SimpleNamespace(adapter_path=tmp_path))
    monkeypatch.setattr(text2midi_native, "_load", lambda _config: (TinyModel(), lambda *_args, **_kwargs: Batch(),
                                                                   Remi(), torch.device("cpu")))
    monkeypatch.setattr(text2midi_native, "optimize_loaded_model", _session_spy(events))
    (tmp_path / "input.mid").touch()
    text2midi_native.fit(config, [{"caption": "piano", "midi_path": "input.mid"}], tmp_path / "data.csv",
                         tmp_path, lambda *_args: None)
    assert (tmp_path / text2midi_native.ADAPTER_FILE).is_file()
    text2midi_native.generate(config, tmp_path / "generated.mid", {"projection_lora": True})
    assert (tmp_path / "generated.mid").is_file()
    assert [event[0] for event in events] == ["enter", "close", "enter", "close"]


@pytest.mark.parametrize("control", ["quantization", "block_swap"])
def test_cpu_engine_rejects_or_explicitly_skips_native_controls(control):
    trainer = SimpleNamespace(quantization_mode="none", quantization_fail_if_unsupported=True,
                              block_swap_count=0, block_swap_resident_blocks=-1,
                              block_swap_resident_fraction=1.0, block_swap_fail_if_unsupported=True)
    config = SimpleNamespace(trainer=trainer)
    if control == "quantization":
        trainer.quantization_mode = "nf4"
    else:
        trainer.block_swap_count = 1
    with pytest.raises(ConfigError, match="requires the native engine"):
        validate_native_model_engine(config, "cpu")
    trainer.quantization_fail_if_unsupported = trainer.block_swap_fail_if_unsupported = False
    with pytest.warns(UserWarning, match="Skipping"):
        validate_native_model_engine(config, "cpu")
    assert trainer.quantization_mode == "none" and trainer.block_swap_count == 0


@pytest.mark.parametrize("backend", [
    "musicgen", "mustango", "diffrhythm", "fluxmusic", "m2ugen", "mulacover", "yue2", "jasco", "audioldm2",
    "text2midi", "mert_v2", "muq", "sheetsage2", "music_flamingo", "songformer",
    "songgen", "musicldm", "openmusic", "stable_audio_open", "shao",
    "songbloom", "songgeneration", "diffrhythm2", "heartlib", "minimax_music3",
])
def test_frozen_quantization_declares_both_wired_run_modes(backend):
    for mode in ("int8", "nf4", "convrot8"):
        assert supports_frozen_quantization(backend, mode, "train")
        assert supports_frozen_quantization(backend, mode, "generate")
    assert "quantization_mode" not in optimization_hidden_fields(backend, "generate")


@pytest.mark.parametrize("backend", ["acestep", "funmusic", "muse", "musecontrollite", "stable_audio3", "yue"])
def test_frozen_quantization_hides_train_only_backends_during_generation(backend):
    assert supports_frozen_quantization(backend, "nf4", "train")
    assert not supports_frozen_quantization(backend, "nf4", "generate")
    assert "quantization_mode" in optimization_hidden_fields(backend, "generate")


def test_generation_rejects_or_skips_train_only_quantization(tmp_path):
    config = RunConfig(project_name="test", output_dir=tmp_path, run_mode="generate")
    config.trainer.backend = "yue"
    config.trainer.quantization_mode = "nf4"
    with pytest.raises(ConfigError, match="does not implement frozen-weight nf4 quantization for generate runs"):
        config._validate_frozen_quantization("yue")
    config.trainer.quantization_fail_if_unsupported = False
    with pytest.warns(UserWarning, match="skipping"):
        config._skip_unsupported_optimizations()
    assert config.trainer.quantization_mode == "none"
