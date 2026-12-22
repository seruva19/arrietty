from __future__ import annotations

import json
import importlib
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.training.audiox import (
    AUDIO_CHANNELS,
    DEPTH,
    SAMPLE_RATE,
    SAMPLE_SIZE,
    _adapter_metadata,
    _assets,
    _optimizer_steps,
    _target_names,
    _upstream,
    _validate_base_config,
    _verify_adapter_metadata,
    empty_conditioning,
    sobol_timesteps,
    velocity_objective,
)


def _bundled_audiox_copy(tmp_path: Path) -> Path:
    from arrietty.vendor_assets import bundled_vendor_source

    source_checkout = Path(__file__).resolve().parents[1] / "vendor" / "AudioX"
    source = source_checkout if source_checkout.is_dir() else bundled_vendor_source("audiox")
    assert source is not None
    destination = tmp_path / "AudioX"
    shutil.copytree(source, destination)
    return destination


def test_upstream_direct_import_rejects_tampered_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _bundled_audiox_copy(tmp_path)
    original_verify = importlib.import_module(
        "arrietty.training.runtime_prepare"
    )._verify_audiox_source

    def verify_then_tamper(root: Path) -> Path:
        verified = original_verify(root)
        package = verified / "audiox/__init__.py"
        package.write_bytes(package.read_bytes() + b"\n# changed after verification\n")
        return verified

    monkeypatch.setattr(
        "arrietty.training.runtime_prepare._verify_audiox_source", verify_then_tamper,
    )
    with pytest.raises(ImportError, match="changed after verification"):
        with _upstream(source):
            importlib.import_module("audiox")


def test_upstream_rejects_unexpected_executable_symlink(tmp_path: Path) -> None:
    source = _bundled_audiox_copy(tmp_path)
    target = source / "audiox/__init__.py"
    link = source / "audiox/unreviewed.py"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ConfigError, match="unexpected symlink"):
        with _upstream(source):
            pass


def test_supported_base_import_does_not_require_optional_video_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _bundled_audiox_copy(tmp_path)
    real_import = __import__

    def without_decord(name: str, *args: object, **kwargs: object) -> object:
        if name == "decord" or name.startswith("decord."):
            raise ImportError("decord is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", without_decord)
    with _upstream(source):
        utils = importlib.import_module("audiox.data.utils")
        with pytest.raises(RuntimeError, match="optional decord"):
            utils.read_video(tmp_path / "conditioning.mp4")


def _base_config() -> dict:
    return {
        "model_type": "diffusion_cond", "sample_size": SAMPLE_SIZE,
        "sample_rate": SAMPLE_RATE, "video_fps": 5, "audio_channels": 2,
        "model": {
            "pretransform": {"config": {"latent_dim": 64,
                                          "downsampling_ratio": 2048, "io_channels": 2}},
            "conditioning": {"cond_dim": 768, "configs": [
                {"id": "video_prompt", "type": "clip"},
                {"id": "text_prompt", "type": "t5"},
                {"id": "audio_prompt", "type": "audio_autoencoder"},
            ]},
            "diffusion": {
                "type": "dit", "cross_attention_cond_ids":
                    ["video_prompt", "text_prompt", "audio_prompt"],
                "global_cond_ids": [], "config": {
                    "io_channels": 64, "embed_dim": 1536, "depth": 24,
                    "num_heads": 24, "cond_token_dim": 768,
                    "transformer_type": "continuous_transformer",
                },
            },
        },
    }


def test_base_config_contract_is_strict() -> None:
    payload = _base_config()
    _validate_base_config(payload)
    payload["sample_rate"] = 48_000
    with pytest.raises(ConfigError, match="44.1 kHz Base"):
        _validate_base_config(payload)


def test_asset_verifier_contract_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty.training import audiox
    from arrietty import audiox_assets

    files = {name: tmp_path / name for name in ("config", "model", "manifest")}
    monkeypatch.setattr(audiox, "_asset_verifier", lambda: lambda _root: files)
    monkeypatch.setattr(audiox_assets, "verify_audiox_components", lambda _root: {})
    config = SimpleNamespace(trainer=SimpleNamespace(checkpoints_dir=tmp_path))
    assert _assets(config) == files
    monkeypatch.setattr(audiox, "_asset_verifier",
                        lambda: lambda _root: {**files, "checkpoint": tmp_path / "unsafe.ckpt"})
    with pytest.raises(ConfigError, match="exactly config, model and manifest"):
        _assets(config)


def test_velocity_objective_cosine_endpoints_and_midpoint() -> None:
    torch = pytest.importorskip("torch")
    clean = torch.tensor([[[2.0]], [[2.0]], [[2.0]]])
    noise = torch.tensor([[[3.0]], [[3.0]], [[3.0]]])
    noised, target = velocity_objective(clean, noise, torch.tensor([0.0, 0.5, 1.0]))
    assert noised[:, 0, 0].tolist() == pytest.approx([2.0, 5 / 2**0.5, 3.0])
    assert target[:, 0, 0].tolist() == pytest.approx([3.0, 1 / 2**0.5, -2.0])


def test_sobol_timesteps_are_reproducible_and_in_unit_interval() -> None:
    torch = pytest.importorskip("torch")
    one = torch.quasirandom.SobolEngine(1, scramble=True, seed=19)
    two = torch.quasirandom.SobolEngine(1, scramble=True, seed=19)
    first = sobol_timesteps(8, engine=one, device="cpu", dtype=torch.float32)
    second = sobol_timesteps(8, engine=two, device="cpu", dtype=torch.float32)
    assert torch.equal(first, second)
    assert bool(torch.all((first >= 0) & (first < 1)))


def test_optimizer_steps_count_accumulated_updates_not_microbatches() -> None:
    # 10 rows / batch 3 => 4 microbatches; accumulation 3 => 2 updates per epoch.
    assert _optimizer_steps(10, batch_size=3, accumulation=3, epochs=2) == 4
    assert _optimizer_steps(0, batch_size=3, accumulation=3, epochs=2) == 0


def test_text_only_conditioning_keeps_all_required_modalities() -> None:
    torch = pytest.importorskip("torch")
    result = empty_conditioning("rain", batch=2, device="cpu", dtype=torch.float32)
    assert len(result) == 2
    assert set(result[0]) >= {"video_prompt", "text_prompt", "audio_prompt"}
    assert result[0]["audio_prompt"].shape == (1, AUDIO_CHANNELS, SAMPLE_RATE * 10)
    assert result[0]["video_prompt"]["video_tensors"].shape == (1, 50, 3, 224, 224)
    assert torch.count_nonzero(result[0]["audio_prompt"]) == 0


def test_exact_24_fused_attention_targets() -> None:
    torch = pytest.importorskip("torch")

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.to_qkv = torch.nn.Linear(2, 6)

    inner = torch.nn.Module()
    inner.transformer = torch.nn.Module()
    inner.transformer.layers = torch.nn.ModuleList([Block() for _ in range(DEPTH)])
    wrapper = torch.nn.Module()
    wrapper.model = torch.nn.Module()
    wrapper.model.model = inner
    names = _target_names(wrapper)
    assert len(names) == len(set(names)) == DEPTH
    assert names[0] == "model.model.transformer.layers.0.self_attn.to_qkv"
    assert names[-1] == "model.model.transformer.layers.23.self_attn.to_qkv"
    inner.transformer.layers = torch.nn.ModuleList([Block() for _ in range(23)])
    with pytest.raises(ConfigError, match="exactly 24"):
        _target_names(wrapper)


def test_adapter_identity_binds_manifest_and_targets(tmp_path: Path) -> None:
    manifest = tmp_path / "model.metadata.json"
    manifest.write_text(json.dumps({"sha256": "abc", "source_commit": "3bdfb708"}))
    assets = {"config": tmp_path / "config.json", "model": tmp_path / "model.safetensors",
              "manifest": manifest}
    config = SimpleNamespace(lora=SimpleNamespace(rank=8, alpha=16))
    targets = ["model.model.transformer.layers.0.self_attn.to_qkv"]
    metadata = _adapter_metadata(assets, targets, config)
    _verify_adapter_metadata(metadata, assets, targets, config)
    metadata["targets"] = []
    with pytest.raises(ConfigError, match="identity"):
        _verify_adapter_metadata(metadata, assets, targets, config)
