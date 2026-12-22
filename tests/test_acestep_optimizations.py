from pathlib import Path

from arrietty.acestep_runner import build_preprocess_command, build_train_command
from arrietty.config import RunConfig
from arrietty.data.acestep_dataset import build_acestep_dataset_json
from arrietty.training.acestep_cache import acestep_cache_requested
from arrietty.training.acestep_train import _wrapper_parser
from arrietty import checkpoints
from arrietty.checkpoint_catalog import CORE_PATTERNS, CORE_REVISION, VARIANT_REVISIONS


def test_acestep_worker_starts_session_after_fabric_setup_and_closes_on_error(monkeypatch) -> None:
    import sys
    import types
    import torch
    import pytest
    from arrietty.training import acestep_train, model_optimization

    events = []
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    class Fabric:
        device = torch.device("cpu")
        world_size = 1

        def setup(self, model, optimizer):
            events.append("placed")
            return model, optimizer

    class Trainer:
        module = types.SimpleNamespace(model=types.SimpleNamespace(decoder=decoder), device=torch.device("cpu"))

        def train(self):
            Fabric().setup(decoder, object())
            events.append("train")
            yield 1
            raise RuntimeError("train failed")

    fixed = types.SimpleNamespace(FixedLoRATrainer=Trainer, Fabric=Fabric,
                                  run_basic_training_loop=lambda *_args: iter(()))
    monkeypatch.setitem(sys.modules, "acestep", types.ModuleType("acestep"))
    monkeypatch.setitem(sys.modules, "acestep.training_v2", types.SimpleNamespace(trainer_fixed=fixed))

    def optimize(model, config, **kwargs):
        assert model is decoder and events == ["placed"] and kwargs["mode"] == "train"
        assert tuple(kwargs["blocks"]) == tuple(decoder.layers)
        assert config.trainer.block_swap_count == 1
        events.append("open")
        return types.SimpleNamespace(close=lambda: events.append("close"))

    monkeypatch.setattr(model_optimization, "optimize_loaded_model", optimize)
    options = types.SimpleNamespace(block_swap_count=1, block_swap_resident_blocks=-1,
        block_swap_resident_fraction=1.0, no_block_swap_pin_memory=True, block_swap_warn_if_unsupported=False)
    cleanup = acestep_train._install_trainer_optimization(options)
    try:
        with pytest.raises(RuntimeError, match="train failed"):
            list(Trainer().train())
        assert events == ["placed", "open", "train", "close"]
    finally:
        cleanup()


def test_acestep_worker_uses_shared_session_for_frozen_quantization(monkeypatch) -> None:
    import sys
    import types
    import torch
    from arrietty.training import acestep_train

    events = []
    decoder = torch.nn.Linear(2, 2)

    class Module:
        def __init__(self):
            self.model = types.SimpleNamespace(decoder=decoder)
            self.device = torch.device("cpu")

    fixed = types.SimpleNamespace(FixedLoRAModule=Module)
    monkeypatch.setitem(sys.modules, "acestep", types.ModuleType("acestep"))
    monkeypatch.setitem(sys.modules, "acestep.training_v2", types.SimpleNamespace(trainer_fixed=fixed))

    def optimize(model, config, **kwargs):
        assert model is decoder and config.trainer.quantization_mode == "convrot8"
        assert config.trainer.quantize_frozen_only and kwargs["mode"] == "train"
        events.append("open")
        return types.SimpleNamespace(close=lambda: events.append("close"))

    monkeypatch.setattr(acestep_train, "optimize_loaded_model", optimize)
    cleanup = acestep_train._install_quantized_module("convrot8", True, True)
    fixed.FixedLoRAModule()
    cleanup()
    assert events == ["open", "close"]


def _config(tmp_path: Path) -> RunConfig:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"audio-content")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,audio_path,caption\nclip,clip.wav,test music\n", encoding="utf-8")
    return RunConfig.from_dict({
        "project_name": "ace-optimization-test", "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {
            "backend": "acestep", "vendor_repo": str(tmp_path / "ACE-Step-1.5"),
            "checkpoints_dir": str(tmp_path / "checkpoints"), "model_variant": "base",
            "quantization_mode": "int8", "precompute_vae_latents": True,
            "precompute_conditioning_embeddings": True,
            "precompute_cache_dir": str(tmp_path / "cache"),
            "num_workers": 0,
        },
        "lora": {"target_modules": ["q_proj", "v_proj"]},
        "acestep": {"pin_memory": False, "prefetch_factor": 3, "persistent_workers": False},
    })


def test_acestep_train_command_uses_first_party_optimization_wrapper(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.trainer.block_swap_count = 2
    config.trainer.block_swap_pin_memory = False
    command = build_train_command(config, run_dir=tmp_path / "run", tensor_dir=tmp_path / "tensors")

    assert Path(command[1]).name == "runtime_entry.py"
    assert command[2] == "ace-train"
    assert command[command.index("--quantization-mode") + 1] == "int8"
    assert "--quantize-frozen-only" in command
    assert "--quantization-fail-if-unsupported" in command
    assert "--no-pin-memory" in command
    assert command[command.index("--prefetch-factor") + 1] == "3"
    assert command[command.index("--num-workers") + 1] == "0"
    assert "--no-persistent-workers" in command
    wrapper, vendor = _wrapper_parser().parse_known_args(command[3:])
    assert wrapper.quantization_mode == "int8"
    assert wrapper.block_swap_count == 2 and wrapper.no_block_swap_pin_memory
    assert vendor[:3] == ["--plain", "--yes", "fixed"]


def test_acestep_preprocess_uses_neutral_compatibility_wrapper(tmp_path: Path) -> None:
    command = build_preprocess_command(
        _config(tmp_path),
        run_dir=tmp_path / "run",
        dataset_json=tmp_path / "dataset.json",
        tensor_dir=tmp_path / "tensors",
    )

    assert Path(command[1]).name == "runtime_entry.py"
    assert command[2:7] == [
        "ace-train", "--vendor-repo", str(tmp_path / "ACE-Step-1.5"),
        "--quantization-mode", "none",
    ]
    wrapper, vendor = _wrapper_parser().parse_known_args(command[3:])
    assert wrapper.arrietty_preprocess_seed == 0
    assert wrapper.arrietty_vae_chunk_samples == 720000
    assert wrapper.arrietty_vae_overlap_samples == 96000
    assert "--preprocess" in vendor


def test_uncached_preprocess_has_no_sampling_or_handoff_flags(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert acestep_cache_requested(config)
    config.trainer.precompute_vae_latents = False
    config.trainer.precompute_conditioning_embeddings = False
    command = build_preprocess_command(config, run_dir=tmp_path / 'run', dataset_json=tmp_path / 'dataset.json', tensor_dir=tmp_path / 'tensors')
    assert not acestep_cache_requested(config)
    assert not any(arg.startswith('--arrietty-') for arg in command)


def test_acestep_dataset_aliases_duplicate_basenames(tmp_path: Path) -> None:
    first = tmp_path / "first" / "clip.wav"
    second = tmp_path / "second" / "clip.wav"
    first.parent.mkdir(); second.parent.mkdir()
    first.write_bytes(b"first"); second.write_bytes(b"second")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption\nfirst,first/clip.wav,one\nsecond,second/clip.wav,two\n",
        encoding="utf-8",
    )

    payload = build_acestep_dataset_json(manifest, tmp_path / "run" / "dataset.json", dataset_name="test")
    paths = [(tmp_path / "run" / str(sample["audio_path"])).resolve() for sample in payload["samples"]]

    assert len({path.name for path in paths}) == 2
    assert [path.read_bytes() for path in paths] == [b"first", b"second"]


def test_acestep_checkpoint_downloads_are_revision_pinned(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(checkpoints, "snapshot_download", fake_snapshot_download)
    checkpoints.download_required_checkpoints(tmp_path, "base", backend="acestep")

    assert [call["revision"] for call in calls] == [CORE_REVISION, VARIANT_REVISIONS["base"]]
    assert all(len(str(call["revision"])) == 40 for call in calls)
    assert calls[0]["allow_patterns"] == CORE_PATTERNS
    assert "acestep-5Hz-lm-1.7B/*" in CORE_PATTERNS
    assert "acestep-v15-turbo/*" in CORE_PATTERNS
