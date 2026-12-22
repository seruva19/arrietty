from __future__ import annotations

import hashlib
import importlib
import os
import py_compile
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.training.ezaudio import (
    _adapter_metadata, _audio, _cosine_multiplier, _digest,
    _target_names, _training_controls, _upstream, _verify_adapter_metadata, masked_velocity_loss,
)


def test_masked_velocity_loss_upstream_channel_sum() -> None:
    torch = pytest.importorskip("torch")
    pred = torch.tensor([[[1., 9.], [2., 9.]], [[2., 99.], [3., 99.]]])
    target = torch.zeros_like(pred)
    mask = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]]])
    # Per item: (1ВІ+2ВІ)/2 and (2ВІ+3ВІ)/2, then batch mean.
    assert masked_velocity_loss(pred, target, mask).item() == pytest.approx(4.5)


def test_missing_source_fails_before_loading_weights(tmp_path: Path) -> None:
    from arrietty import ezaudio_assets

    with pytest.raises(RuntimeError, match="source manifest"):
        ezaudio_assets.verify_source_dir(tmp_path)


def test_upstream_import_compiles_verified_source_instead_of_installed_cache(tmp_path: Path) -> None:
    source_root = tmp_path / "vendor"
    package = source_root / "src/models"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    module = package / "probe.py"
    module.write_text("VALUE = 'cached'\n", encoding="utf-8")
    timestamp = int(module.stat().st_mtime)
    py_compile.compile(str(module), doraise=True)
    module.write_text("VALUE = 'source'\n", encoding="utf-8")
    os.utime(module, (timestamp, timestamp))

    with _upstream(source_root):
        imported = importlib.import_module("models.probe")
        assert imported.VALUE == "source"


def test_digest_byte_length_and_sha256(tmp_path: Path) -> None:
    path = tmp_path / "weight.pt"
    path.write_bytes(b"example")
    assert _digest(path) == (7, hashlib.sha256(b"example").hexdigest())


def test_asset_manifest_rejects_digest_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty import ezaudio_assets

    pin = (7, hashlib.sha256(b"fixture").hexdigest())
    path = tmp_path / "asset"
    path.write_bytes(b"changed")
    assert not ezaudio_assets._valid(path, pin)


def test_release_digest_and_encoder_revision_are_fixed() -> None:
    from arrietty.training.ezaudio import RELEASE_ASSETS, SHARED_ASSETS, TEXT_REVISIONS

    assert RELEASE_ASSETS["s3_l"]["model_checkpoint"] == (
        2387669060, "eef9eb97ac411574c44ce3f34ce6ca034f65111923f3fdb4f75dc835db43d563")
    assert SHARED_ASSETS["vae_checkpoint"][0] == 183037614
    assert TEXT_REVISIONS["s3_xl"] == "7d6315df2c2fb742f0f5b556879d730926ca9001"


def test_release_yaml_conditioning_aliases_are_narrow(tmp_path: Path) -> None:
    import yaml

    from arrietty.training.ezaudio import _read_model_params

    path = tmp_path / "ezaudio-l.yml"
    payload = {"model": {"embed_dim": 1024, "depth": 24, "out_chans": 128,
                         "in_chans": 257, "mae": True, "context_dim": 1024,
                         "ada_lora_rank": 32, "ada_lora_alpha": 32},
               "autoencoder": {"name": "stable_vae", "dim": 128, "sr": 24000,
                               "latent_sr": 50, "q_first": True},
               "diff": {"num_train_timesteps": 1000, "prediction_type": "v_prediction"},
               "text_encoder": {"max_length": 100}}
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    model = _read_model_params({"model_config": path}, "s3_l")["model"]
    assert model["ada_sola_rank"] == model["ada_sola_alpha"] == 32
    assert "ada_lora_rank" not in model
    payload["model"]["ada_lora_rank"] = 16
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="incompatible ada_lora_rank"):
        _read_model_params({"model_config": path}, "s3_l")


def test_text_snapshot_manifest_detects_modified_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty import ezaudio_assets

    pin = (7, hashlib.sha256(b"fixture").hexdigest())
    path = tmp_path / "tokenizer_config.json"
    path.write_bytes(b"fixture")
    assert ezaudio_assets._valid(path, pin)
    path.write_bytes(b"changed")
    assert not ezaudio_assets._valid(path, pin)


def test_adapter_metadata_rejects_base_mismatch() -> None:
    config = SimpleNamespace(trainer=SimpleNamespace(model_variant="s3_l"),
                             lora=SimpleNamespace(rank=16, alpha=32))
    asset = {"manifest": {"files": {"ckpts/s3/ezaudio_s3_l.pt": {"sha256": "a"}},
                          "text_revision": "b" * 40}}
    modules = ["block.attn.to_q"]
    saved = _adapter_metadata(config, asset, modules)
    _verify_adapter_metadata(saved, config, asset, modules)
    saved["assets"] = {"model_checkpoint": {"sha256": "other"}}
    with pytest.raises(ConfigError, match="metadata mismatch"):
        _verify_adapter_metadata(saved, config, asset, modules)


def test_lora_target_override_rejected() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.attn = torch.nn.Module()
    model.attn.to_q = torch.nn.Linear(2, 2)
    config = SimpleNamespace(lora=SimpleNamespace(target_modules=["q_proj"]))
    with pytest.raises(ConfigError, match="target_modules"):
        _target_names(model, config)
    config.lora.target_modules = ["to_q"]
    assert _target_names(model, config) == ["attn.to_q"]


def test_cosine_warmup_and_unsupported_controls() -> None:
    assert _cosine_multiplier(0, warmup=2, total=6) == pytest.approx(.5)
    assert _cosine_multiplier(1, warmup=2, total=6) == pytest.approx(1)
    assert _cosine_multiplier(6, warmup=2, total=6) == pytest.approx(0)
    trainer = SimpleNamespace(optimizer_type="adamw", scheduler_type="cosine", precision="bf16",
                              device="cuda", warmup_steps=2, max_grad_norm=1.0,
                              sample_every_n_epochs=1, num_workers=0, save_every=1,
                              gradient_checkpointing=True)
    _training_controls(SimpleNamespace(trainer=trainer))
    trainer.scheduler_type = "constant"
    with pytest.raises(ConfigError, match="cosine"):
        _training_controls(SimpleNamespace(trainer=trainer))


def test_audio_requires_24khz_and_peak_normalizes(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    import random

    path = tmp_path / "clip.wav"
    torchaudio.save(str(path), torch.tensor([[0., .5, -1.]]), 24_000)
    result = _audio(path, rng=random.Random(0))
    assert result.shape == (1, 240_000)
    assert result[0, 2].item() == pytest.approx(-1)
    torchaudio.save(str(path), torch.zeros(1, 100), 16_000)
    with pytest.raises(ConfigError, match="24 kHz"):
        _audio(path, rng=random.Random(0))


def test_inpaint_reference_vae_frame_mask_and_input_contract(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    from arrietty.training.ezaudio import _inpaint_reference

    class Encoder:
        def __call__(self, wave):
            return torch.ones((1, 128, 100), device=wave.device)

    vae = SimpleNamespace(encoder=Encoder(), bottleneck=SimpleNamespace(encode=lambda z: z))
    path = tmp_path / "source.wav"
    torchaudio.save(str(path), torch.ones(1, 48_000), 24_000)
    section = SimpleNamespace(init_audio=path, seconds=2, edit_start=.5, edit_end=1.5)
    wave, z, mask, start, end = _inpaint_reference(
        section, vae, {"autoencoder": {"shift": 1, "scale": 2}}, torch.device("cpu"), 100)
    assert wave.shape == (1, 48_000)
    assert torch.all(z == 4)
    assert (start, end) == (12_000, 36_000)
    assert not mask[:, :, :25].any() and mask[:, :, 25:75].all() and not mask[:, :, 75:].any()
    torchaudio.save(str(path), torch.ones(2, 48_000), 24_000)
    with pytest.raises(ConfigError, match="mono 24 kHz"):
        _inpaint_reference(section, vae, {"autoencoder": {"shift": 1, "scale": 2}}, torch.device("cpu"), 100)


def test_runtime_prepare_binds_verified_bundled_source_by_default() -> None:
    from arrietty.ezaudio_assets import bundled_source_dir
    from arrietty.training.runtime_prepare import validate_vendor_repo

    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="ezaudio", vendor_repo=None),
        ezaudio=SimpleNamespace(source_dir=None),
    )
    validate_vendor_repo(config)
    expected = bundled_source_dir()
    assert config.trainer.vendor_repo == expected
    assert config.ezaudio.source_dir == expected


def test_runtime_prepare_accepts_verified_section_source_override() -> None:
    from arrietty.ezaudio_assets import bundled_source_dir
    from arrietty.training.runtime_prepare import validate_vendor_repo

    expected = bundled_source_dir()
    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="ezaudio", vendor_repo=None),
        ezaudio=SimpleNamespace(source_dir=expected),
    )
    validate_vendor_repo(config)
    assert config.trainer.vendor_repo == expected
    assert config.ezaudio.source_dir == expected


def test_runtime_prepare_rejects_tampered_ezaudio_source_override(tmp_path: Path) -> None:
    from arrietty.training.runtime_prepare import validate_vendor_repo

    (tmp_path / "src/models").mkdir(parents=True)
    (tmp_path / "src/models/conditioners.py").write_text("tampered\n", encoding="utf-8")
    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="ezaudio", vendor_repo=None),
        ezaudio=SimpleNamespace(source_dir=tmp_path),
    )
    with pytest.raises(ConfigError, match="exact verified source inventory"):
        validate_vendor_repo(config)


def test_runtime_prepare_rejects_conflicting_ezaudio_source_fields(tmp_path: Path) -> None:
    from arrietty.ezaudio_assets import bundled_source_dir
    from arrietty.training.runtime_prepare import validate_vendor_repo

    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="ezaudio", vendor_repo=bundled_source_dir()),
        ezaudio=SimpleNamespace(source_dir=tmp_path),
    )
    with pytest.raises(ConfigError, match="must refer to the same verified source"):
        validate_vendor_repo(config)
