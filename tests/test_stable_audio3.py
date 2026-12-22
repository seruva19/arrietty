from pathlib import Path

from arrietty.config import RunConfig
from arrietty.training.stable_audio3 import (
    _stable_audio_output_path,
    build_stable_audio3_generate_commands,
    build_stable_audio3_preencode_command,
    build_stable_audio3_train_command,
)


def test_stable_audio3_worker_opens_session_after_device_placement(monkeypatch) -> None:
    import sys
    import types
    import torch
    from arrietty.training import model_optimization, stable_audio3_train

    events = []

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion = torch.nn.Module()
            self.diffusion.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.diffusion.model = torch.nn.Module()
            self.diffusion.model.model = torch.nn.Module()
            self.diffusion.model.model.transformer = torch.nn.Module()
            self.diffusion.model.model.transformer.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.trainer = types.SimpleNamespace(world_size=1)

        def on_fit_start(self):
            events.append("fit-start")

    diffusion = types.SimpleNamespace(DiffusionCondTrainingWrapper=Wrapper)
    monkeypatch.setitem(sys.modules, "stable_audio_3", types.ModuleType("stable_audio_3"))
    monkeypatch.setitem(sys.modules, "stable_audio_3.training", types.SimpleNamespace(diffusion=diffusion))

    def optimize(model, config, **kwargs):
        assert kwargs["mode"] == "train" and kwargs["device"].type == "cpu"
        if config.trainer.quantization_mode == "convrot8":
            assert events == [] and config.trainer.quantize_frozen_only
            events.append("quant-open")
            return types.SimpleNamespace(close=lambda: events.append("quant-close"))
        assert events == ["quant-open", "fit-start"]
        assert tuple(kwargs["blocks"]) == tuple(model.model.model.transformer.layers)
        assert config.trainer.block_swap_count == 1 and not config.trainer.gradient_checkpointing
        events.append("swap-open")
        return types.SimpleNamespace(close=lambda: events.append("swap-close"))

    monkeypatch.setattr(model_optimization, "optimize_loaded_model", optimize)
    cleanup = stable_audio3_train.install_wrapper_quantization("convrot8", True, True,
        types.SimpleNamespace(block_swap_count=1))
    wrapper = diffusion.DiffusionCondTrainingWrapper()
    assert events == ["quant-open"]
    wrapper.on_fit_start()
    cleanup()
    assert events == ["quant-open", "fit-start", "swap-open", "swap-close", "quant-close"]
from arrietty.training.stable_audio3_cache import (
    reusable_stable_audio3_cache,
    stable_audio3_cache_dir,
)


def test_stable_audio_output_honors_explicit_file() -> None:
    output = Path("/runs/sample.wav")

    assert _stable_audio_output_path(output, Path("/run")) == output


def test_stable_audio_output_defaults_inside_run() -> None:
    assert _stable_audio_output_path(None, Path("/run")) == Path("/run/eval/generated.wav")


def _config(tmp_path: Path) -> RunConfig:
    config = RunConfig(project_name="arrietty_test", output_dir=tmp_path / "runs")
    config.trainer.backend = "stable_audio3"
    config.trainer.model_variant = "medium-base"
    config.trainer.vendor_repo = tmp_path / "vendor"
    config.trainer.checkpoints_dir = tmp_path / "checkpoints"
    config.trainer.asset_offline_mode = True
    config.trainer.precompute_cache_dir = tmp_path / "cache"
    config.dataset.max_duration = 8.0
    return config


def test_preencode_command_uses_same_l_and_encoded_training(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.trainer.block_swap_count = 2
    config.trainer.block_swap_pin_memory = False
    encoded_dir = tmp_path / "encoded"

    preencode = build_stable_audio3_preencode_command(
        config, data_dir=tmp_path / "data", encoded_dir=encoded_dir,
    )
    train = build_stable_audio3_train_command(
        config, run_dir=tmp_path / "run", data_dir=encoded_dir, encoded=True,
    )

    assert preencode[preencode.index("--model") + 1] == "same-l"
    assert preencode[preencode.index("--output_path") + 1] == str(encoded_dir)
    assert "--encoded_dir" in train
    assert "--data_dir" not in train
    assert train[1:3] == ["-m", "arrietty.assets.stable_audio3"]
    assert train[train.index("--entry") + 1] == "train"
    assert train[train.index("--checkpoints-dir") + 1] == str(config.trainer.checkpoints_dir)
    assert "--asset-offline-mode" in train and "--asset-offline-mode" in preencode
    assert train[train.index("--quantization-mode") + 1] == "none"
    from arrietty.training.stable_audio3_train import _parser
    args, _vendor = _parser().parse_known_args(train[train.index("--") + 1:])
    assert args.block_swap_count == 2 and args.no_block_swap_pin_memory


def test_preencode_cache_is_content_addressed_and_validated(tmp_path: Path) -> None:
    config = _config(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    audio = data_dir / "clip.wav"
    caption = data_dir / "clip.txt"
    audio.write_bytes(b"first")
    caption.write_text("clean piano", encoding="utf-8")
    first = stable_audio3_cache_dir(config, data_dir)
    audio.write_bytes(b"second")
    second = stable_audio3_cache_dir(config, data_dir)
    assert first != second

    second.mkdir(parents=True)
    (second / "silence.npy").write_bytes(b"npy")
    (second / "clip.npy").write_bytes(b"npy")
    assert not reusable_stable_audio3_cache(second, config)
    (second / "clip.json").write_text("{}", encoding="utf-8")
    assert reusable_stable_audio3_cache(second, config)


def test_explicit_samples_off_disables_vendor_demos(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.stable_audio3.demo_every = 2000
    for samples_every, expected in ((0, "0"), (1, "2000")):
        config.trainer.sample_every_n_epochs = samples_every
        command = build_stable_audio3_train_command(
            config, run_dir=tmp_path / "run", data_dir=tmp_path / "data",
        )
        assert command[command.index("--demo_every") + 1] == expected


def test_generate_command_keeps_selected_offline_assets_and_saved_checkpoint(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.eval.adapter_path = tmp_path / "epoch=0-step=1.ckpt"
    config.eval.duration_seconds = 30.0
    config.eval.steps = 16
    config.eval.cfg_strength = 2.0
    command, = build_stable_audio3_generate_commands(config, run_dir=tmp_path / "generate")
    assert command[1:3] == ["-m", "arrietty.assets.stable_audio3"]
    assert command[command.index("--entry") + 1] == "generate"
    assert command[command.index("--model-variant") + 1] == "medium-base"
    assert command[command.index("--checkpoints-dir") + 1] == str(config.trainer.checkpoints_dir)
    assert "--asset-offline-mode" in command
    assert command[command.index("--model") + 1] == "medium-base"
    assert command[command.index("--lora-ckpt-path") + 1] == str(config.eval.adapter_path)
    assert command[command.index("--duration") + 1] == "30.0"
    assert command[command.index("--steps") + 1] == "16"
    assert command[command.index("--cfg-scale") + 1] == "2.0"
