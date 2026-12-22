"""Deterministic CPU contracts for the Magenta GANSynth backend."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "GANSynth"


def _config(run_mode="generate", variant="all_instruments", **section):
    from arrietty.config_gansynth import GANSynthConfig
    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant, gradient_accumulation=1, precision="fp32"),
                           dataset=SimpleNamespace(manifest_csv=None), gansynth=GANSynthConfig(**section))


def test_config_and_checkpoint_scope() -> None:
    from arrietty.config_gansynth import GANSynthConfig, validate_gansynth_config
    validate_gansynth_config(_config())
    assert GANSynthConfig.from_dict({"pitches": "24, 84", "num_outputs": "2"}, base_dir=ROOT).parsed_pitches() == [24, 84]
    with pytest.raises(ConfigError, match="all_instruments"): validate_gansynth_config(_config(variant="acoustic_only"))
    with pytest.raises(ConfigError, match="24..84"): validate_gansynth_config(_config(pitches="23"))
    with pytest.raises(ConfigError, match="manifest_csv"): validate_gansynth_config(_config(run_mode="train"))


def test_release_pin_and_checkpoint_routing(tmp_path: Path) -> None:
    from arrietty.gansynth_assets import ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_SHA256, GENERATION, missing_gansynth_checkpoints
    from arrietty.checkpoints import missing_checkpoints
    assert ARCHIVE_BYTES == 182_534_204 and ARCHIVE_MD5 == "khCXD0wR3gRdGGLAPlsS1w==" and GENERATION == "1547676646264045"
    assert ARCHIVE_SHA256 == "cd54f49fb753f4b188edd15351a535501c30122b417e9fd0c51d26a879e70985"
    expected = ["generator.safetensors", "generator_ema.safetensors", "discriminator.safetensors", "optimizer.safetensors", "PROVENANCE.json"]
    assert missing_gansynth_checkpoints(tmp_path, "all_instruments") == expected
    assert missing_checkpoints(tmp_path, "all_instruments", backend="gansynth") == expected


def test_archive_verifier_rejects_same_size_corruption(tmp_path: Path, monkeypatch) -> None:
    import base64
    from arrietty import gansynth_assets

    expected = b"official archive bytes"
    corrupted = b"official archive byte!"
    assert len(corrupted) == len(expected)
    archive = tmp_path / "all_instruments.zip"
    archive.write_bytes(corrupted)
    monkeypatch.setattr(gansynth_assets, "ARCHIVE_BYTES", len(expected))
    monkeypatch.setattr(
        gansynth_assets, "ARCHIVE_MD5",
        base64.b64encode(hashlib.md5(corrupted, usedforsecurity=False).digest()).decode(),
    )
    monkeypatch.setattr(gansynth_assets, "ARCHIVE_SHA256", hashlib.sha256(expected).hexdigest())

    with pytest.raises(RuntimeError, match="SHA-256"):
        gansynth_assets._verify(archive)
    assert not archive.exists()


def test_vendored_subset_matches_notice_hashes() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    for path in VENDOR.rglob("*"):
        if path.is_file() and path.name != "UPSTREAM_NOTICE.md":
            rel = path.relative_to(VENDOR).as_posix()
            assert f"`{rel}` | `{hashlib.sha256(path.read_bytes()).hexdigest()}`" in notice
    assert "mean.detach()" in notice and "Apache-2.0" in notice


def test_pitch_labels_sampling_and_network_mapping() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.gansynth_runtime import NUM_PITCHES, pitch_one_hot, sample_generator_pitches, tf_names
    labels = pitch_one_hot([24, 60, 84])
    assert labels.shape == (3, NUM_PITCHES) and labels.argmax(-1).tolist() == [0, 36, 60]
    draws = sample_generator_pitches(32, torch.Generator().manual_seed(4))
    assert draws == sample_generator_pitches(32, torch.Generator().manual_seed(4))
    assert all(24 <= pitch <= 84 for pitch in draws)
    names = tf_names()
    assert len(names["generator"]) == 42 and len(names["discriminator"]) == 46


def test_tf_moments_detached_mean_hessian_regression() -> None:
    """The value and Jacobian match while WGAN-GP exercises the differing Hessian."""
    torch = pytest.importorskip("torch")
    from arrietty.training.gansynth_runtime import minibatch_stddev

    x = torch.tensor([[[[0.2]]], [[[1.1]]], [[[-0.7]]]], dtype=torch.float64, requires_grad=True)
    def tf_semantics(value):
        mean = value.mean(0, keepdim=True)
        return ((value - mean.detach()).square().mean(0) + 1e-6).sqrt().mean()
    def ordinary(value):
        return ((value - value.mean(0, keepdim=True)).square().mean(0) + 1e-6).sqrt().mean()
    assert torch.allclose(minibatch_stddev(x), ordinary(x))
    grad_tf = torch.autograd.grad(tf_semantics(x), x, create_graph=True)[0]
    grad_ordinary = torch.autograd.grad(ordinary(x), x, create_graph=True)[0]
    assert torch.allclose(grad_tf, grad_ordinary, atol=1e-12)
    got = torch.autograd.functional.hessian(minibatch_stddev, x)
    expected = torch.autograd.functional.hessian(tf_semantics, x)
    wrong = torch.autograd.functional.hessian(ordinary, x)
    assert torch.allclose(got, expected, atol=1e-12)
    assert not torch.allclose(got, wrong, atol=1e-5)


def test_spectral_primitives_and_crop_are_deterministic() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.gansynth_runtime import AUDIO_LENGTH, crop_or_pad, linear_to_mel_weight_matrix, waves_to_stfts
    short = crop_or_pad(np.arange(10, dtype=np.float32))
    assert short.shape == (AUDIO_LENGTH,) and np.array_equal(short[(AUDIO_LENGTH - 10 + 1) // 2:][:10], np.arange(10))
    matrix = linear_to_mel_weight_matrix()
    assert matrix.shape == (1024, 1024) and np.all(matrix >= 0)
    assert waves_to_stfts(torch.zeros(1, AUDIO_LENGTH)).shape == (1, 128, 1024)


def test_graph_facts_and_runtime_contract() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends import gansynth as backend
    definitions = backend.build_node_definitions(ROOT, _default_paths(ROOT))
    assert backend_attribute("gansynth", "READINESS") is backend.READINESS
    assert backend.RUNTIME_CONTRACT["train"][2] == "train_gansynth"
    assert definitions[backend.MODEL_NODE_TYPE]["backend"] == "gansynth"
    assert definitions["gansynth_data"]["fields"][1]["key"] == "pitch_column"


def test_vendor_validation_contract_covers_reviewed_snapshot() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    contract = VENDOR_CONTRACTS["gansynth"]
    assert contract.required
    assert all((VENDOR / relative).is_file() for relative in contract.required_files)


def test_no_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/gansynth.py", "src/arrietty/configs/gansynth.py", "src/arrietty/assets/gansynth.py",
                 "src/arrietty/training/gansynth.py", "src/arrietty/training/gansynth_data.py", "src/arrietty/training/gansynth_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8")


def test_multi_note_generation_keeps_requested_primary_artifact() -> None:
    source = (ROOT / "src/arrietty/training/gansynth.py").read_text(encoding="utf-8")
    assert "output = base if index == 0" in source
