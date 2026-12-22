"""Deterministic CPU contracts for Magenta's NSynth spectral baseline."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "NSynth"


def _config(run_mode="train", variant="baseline_nfft_1024", **section):
    from arrietty.config_nsynth import NSynthConfig

    return SimpleNamespace(
        run_mode=run_mode,
        trainer=SimpleNamespace(model_variant=variant, precision="fp32"),
        dataset=SimpleNamespace(manifest_csv=ROOT / "datasets" / "example-manifest.csv"),
        nsynth=NSynthConfig(**section),
    )


def test_config_is_baseline_only_and_generation_needs_reference(tmp_path: Path) -> None:
    from arrietty.config_nsynth import NSynthConfig, validate_nsynth_config

    validate_nsynth_config(_config())
    assert NSynthConfig.from_dict({"restore_optimizer": "false", "target_pitch": "72"}, base_dir=ROOT).restore_optimizer is False
    with pytest.raises(ConfigError, match="supports only the released baseline_nfft_1024 spectral autoencoder"):
        validate_nsynth_config(_config(variant="wavenet"))
    with pytest.raises(ConfigError, match="source_audio"):
        validate_nsynth_config(_config(run_mode="generate"))
    source = tmp_path / "note.wav"
    source.write_bytes(b"fixture")
    validate_nsynth_config(_config(run_mode="generate", source_audio=source, target_pitch=127))
    with pytest.raises(ConfigError, match="target_pitch"):
        validate_nsynth_config(_config(target_pitch=128))


def test_release_pin_and_checkpoint_routing(tmp_path: Path) -> None:
    from arrietty.checkpoints import missing_checkpoints
    from arrietty.nsynth_assets import (
        ARCHIVE_BYTES, ARCHIVE_CRC32C, ARCHIVE_MD5, ARCHIVE_SHA256, CHECKPOINT, FILES, GENERATION,
        missing_nsynth_checkpoints,
    )

    assert (ARCHIVE_BYTES, GENERATION) == (317_559_647, "1491474019725000")
    assert ARCHIVE_MD5 == "QJQvsf0yPHSAOEX7gDZ3EQ==" and ARCHIVE_CRC32C == "iBLh4w=="
    assert ARCHIVE_SHA256 == "7544ca0a374f710e098d3972b1ca8c5c9322e7005ce1525da4afa2c015a50a3e"
    assert CHECKPOINT == "baseline-ckpt/model.ckpt-351648"
    assert missing_nsynth_checkpoints(tmp_path, "baseline_nfft_1024") == list(FILES)
    assert missing_checkpoints(tmp_path, "baseline_nfft_1024", backend="nsynth") == list(FILES)


def test_archive_identity_rejects_same_size_corruption(monkeypatch) -> None:
    import base64
    from arrietty import nsynth_assets

    expected = b"official archive bytes"
    corrupted = b"official archive byte!"
    assert len(corrupted) == len(expected)
    monkeypatch.setattr(nsynth_assets, "ARCHIVE_BYTES", len(expected))
    monkeypatch.setattr(
        nsynth_assets, "ARCHIVE_MD5",
        base64.b64encode(hashlib.md5(corrupted, usedforsecurity=False).digest()).decode(),
    )
    monkeypatch.setattr(nsynth_assets, "ARCHIVE_SHA256", hashlib.sha256(expected).hexdigest())

    with pytest.raises(RuntimeError, match="SHA-256"):
        nsynth_assets._verify_archive_identity(
            len(corrupted),
            base64.b64encode(hashlib.md5(corrupted, usedforsecurity=False).digest()).decode(),
            hashlib.sha256(corrupted).hexdigest(),
        )


def test_vendored_subset_matches_notice_hashes() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    for path in VENDOR.rglob("*"):
        if path.is_file() and path.name != "UPSTREAM_NOTICE.md" and "example" not in path.parts:
            relative = path.relative_to(VENDOR).as_posix()
            assert f"`{relative}` | `{hashlib.sha256(path.read_bytes()).hexdigest()}`" in notice
    assert "model.ckpt-351648" in notice and "WaveNet is not integrated" in notice


def test_saved_inference_workflow_uses_official_attributed_note() -> None:
    import json
    import soundfile as sf

    from arrietty.graph_compile import compile_graph_spec

    note = VENDOR / "example/bass_synthetic_033-022-050.wav"
    assert hashlib.sha256(note.read_bytes()).hexdigest() == (
        "63fed9066731b7044240c8ab98222b12dbadda0520556f5934422e9a51055f28"
    )
    info = sf.info(note)
    assert (info.samplerate, info.channels, info.frames) == (16_000, 1, 64_000)
    graph = json.loads((ROOT / "configs/nsynth/workflow-inference.json").read_text(encoding="utf-8"))
    prompt = next(node for node in graph["nodes"] if node["type"] == "nsynth_reconstruction")
    assert prompt["params"]["source_audio"] == "vendor/NSynth/example/bass_synthetic_033-022-050.wav"
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.nsynth.source_audio == str(note.resolve())
    assert config.nsynth.target_pitch == 22


def test_example_note_resolves_from_installed_bundle_when_checkout_is_absent(tmp_path: Path, monkeypatch) -> None:
    from arrietty import config_nsynth

    bundled = tmp_path / "site-packages/arrietty/_vendor/NSynth"
    sample = bundled / "example/bass_synthetic_033-022-050.wav"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"packaged note")
    monkeypatch.setattr(config_nsynth, "bundled_auxiliary_source", lambda _directory: bundled)
    root = tmp_path / "other-project"
    root.mkdir()
    config = config_nsynth.NSynthConfig.from_dict({"source_audio": config_nsynth.EXAMPLE_SOURCE}, base_dir=root)
    assert config.source_audio == str(sample)
    custom = config_nsynth.NSynthConfig.from_dict({"source_audio": "my-note.wav"}, base_dir=root)
    assert custom.source_audio == str(root / "my-note.wav")


def test_example_note_resolves_from_source_checkout_for_another_project(tmp_path: Path, monkeypatch) -> None:
    from arrietty import config_nsynth

    monkeypatch.setattr(config_nsynth, "__file__", str(ROOT / "src/arrietty/configs/nsynth.py"))

    monkeypatch.setattr(
        config_nsynth,
        "bundled_auxiliary_source",
        lambda _directory: tmp_path / "missing-installed-vendor",
    )
    config = config_nsynth.NSynthConfig.from_dict(
        {"source_audio": config_nsynth.EXAMPLE_SOURCE}, base_dir=tmp_path
    )
    assert config.source_audio == str(ROOT / config_nsynth.EXAMPLE_SOURCE)


def test_spectral_preprocessing_and_loss_mask(monkeypatch) -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.nsynth_data import AUDIO_LENGTH, SAMPLE_RATE, spectrogram
    from arrietty.training.nsynth_runtime import frequency_weighted_mask

    calls = {}
    def stft(wave, **kwargs):
        calls.update(kwargs)
        return np.ones((513, 251), dtype=np.complex64)

    fake_librosa = SimpleNamespace(
        stft=stft,
        power_to_db=lambda value, **kwargs: np.zeros_like(value, dtype=np.float32),
    )
    monkeypatch.setitem(sys.modules, "librosa", fake_librosa)
    time = np.arange(AUDIO_LENGTH, dtype=np.float32) / SAMPLE_RATE
    wave = (0.25 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    spec = spectrogram(wave)
    assert spec.shape == (1, 512, 256) and spec.dtype == np.float32
    assert np.isfinite(spec).all() and 0.0 <= float(spec.min()) <= float(spec.max()) <= 1.0
    assert calls == {"n_fft": 1024, "win_length": 1024, "hop_length": 256, "center": True}
    mask = frequency_weighted_mask().numpy().reshape(-1)
    assert mask.shape == (512,) and mask[0] == 10.0 and mask[256] == 1.0 and mask[-1] == 1.0


def test_model_shapes_pitch_conditioning_and_tf_batchnorm_contract() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.nsynth_runtime import ENCODER, build_model

    with torch.device("meta"):
        model = build_model().eval()
    assert ENCODER[-1][2] == 1984
    assert "encoder.0.norm.gamma" not in model.state_dict()  # tf_slim batch_norm(scale=False)
    assert model.pitch_embedding.weight.shape == (128, 128)
    with torch.no_grad():
        latent = model.encode(torch.empty(1, 1, 512, 256, device="meta"))
        low = model.decode(latent, torch.tensor([48], device="meta"))
    assert latent.shape == (1, 1984, 1, 1)
    assert low.shape == (1, 1, 512, 256)


def test_tf_same_transpose_crop_uses_the_tf_offset() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.nsynth_runtime import _match_size

    # For kernel=5/stride=2 TensorFlow SAME removes one leading and two trailing
    # samples. A centered size-only assertion would not detect the offset.
    raw = torch.arange(25).reshape(1, 1, 5, 5)
    assert torch.equal(_match_size(raw, 2, 2), raw[..., 1:3, 1:3])


def test_checkpoint_conversion_includes_every_optimizer_tensor(monkeypatch) -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training import nsynth_runtime as runtime

    monkeypatch.setattr(runtime, "ENCODER", (("e", 1, 2, (1, 1), (1, 1)),))
    monkeypatch.setattr(runtime, "DECODER", (("d", 130, 1, (1, 1), (1, 1)),))
    weights = {}
    trainable = {
        "encoder/e_Layer/e/weights": np.arange(2, dtype=np.float32).reshape(1, 1, 1, 2),
        "encoder/e_Layer/e/BatchNorm/beta": np.zeros(2, dtype=np.float32),
        "decoder/PitchEmbedding/embedding_weights": np.zeros((128, 128), dtype=np.float32),
        "decoder/d_Layer/d/weights": np.arange(130, dtype=np.float32).reshape(1, 1, 1, 130),
        "decoder/d_Layer/d/BatchNorm/beta": np.zeros(1, dtype=np.float32),
        "decoder/mag_Layer/mag/weights": np.ones((1, 1, 1, 1), dtype=np.float32),
        "decoder/mag_Layer/mag/biases": np.zeros(1, dtype=np.float32),
    }
    weights.update(trainable)
    for prefix, channels in (("encoder/e_Layer/e/BatchNorm", 2), ("decoder/d_Layer/d/BatchNorm", 1)):
        weights[f"{prefix}/moving_mean"] = np.zeros(channels, dtype=np.float32)
        weights[f"{prefix}/moving_variance"] = np.ones(channels, dtype=np.float32)
    for name, value in trainable.items():
        weights[f"{name}/Adam"] = np.full_like(value, 0.25)
        weights[f"{name}/Adam_1"] = np.full_like(value, 0.5)
    weights.update({"Optimizer/beta1_power": np.array(0.125, np.float32),
                    "Optimizer/beta2_power": np.array(0.997003, np.float32),
                    "global_step": np.array(3, np.int64)})

    model, optimizer = runtime.convert_checkpoint(weights)
    assert model["encoder.0.conv.weight"].shape == (2, 1, 1, 1)
    assert optimizer["m.decoder.0.conv.weight"].shape == (130, 1, 1, 1)
    assert float(optimizer["v.magnitude.conv.bias"][0]) == pytest.approx(0.5)
    assert int(optimizer["global_step"][0]) == 3


def test_tf_adam_restores_slots_and_beta_powers() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.nsynth_runtime import TFAdam

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    state = {"m.weight": torch.tensor([0.2]), "v.weight": torch.tensor([0.3]),
             "beta1_power": torch.tensor([0.25]), "beta2_power": torch.tensor([0.998001]),
             "global_step": torch.tensor([2])}
    optimizer = TFAdam([("weight", parameter)], 1e-4, state=state)
    parameter.grad = torch.tensor([0.5])
    optimizer.step()
    saved = optimizer.state()
    assert int(saved["global_step"][0]) == 3
    assert float(saved["beta1_power"][0]) == pytest.approx(0.125)
    assert parameter.item() < 1.0


def test_released_checkpoint_uses_optimizer_scoped_beta_powers() -> None:
    source = (ROOT / "src/arrietty/training/nsynth_runtime.py").read_text(encoding="utf-8")
    assert 'take("Optimizer/beta1_power")' in source
    assert 'take("Optimizer/beta2_power")' in source


def test_graph_facts_runtime_and_vendor_contract() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends import nsynth as backend
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    definitions = backend.build_node_definitions(ROOT, _default_paths(ROOT))
    assert backend_attribute("nsynth", "READINESS") is backend.READINESS
    assert backend.READINESS["support"] == "implemented"
    assert backend.RUNTIME_CONTRACT["generate"][2] == "generate_nsynth"
    assert definitions[backend.MODEL_NODE_TYPE]["backend"] == "nsynth"
    assert definitions["nsynth_reconstruction"]["fields"][2]["key"] == "target_pitch"
    contract = VENDOR_CONTRACTS["nsynth"]
    assert all((VENDOR / relative).is_file() for relative in contract.required_files)


def test_no_wavenet_or_placeholder_survives() -> None:
    backend = (ROOT / "src/arrietty/model_backends/nsynth.py").read_text(encoding="utf-8")
    config = (ROOT / "src/arrietty/configs/nsynth.py").read_text(encoding="utf-8")
    assert 'VARIANTS = ("baseline_nfft_1024",)' in config
    assert '"support": "implemented"' in backend
    for name in ("src/arrietty/model_backends/nsynth.py", "src/arrietty/configs/nsynth.py", "src/arrietty/assets/nsynth.py",
                 "src/arrietty/training/nsynth.py", "src/arrietty/training/nsynth_data.py", "src/arrietty/training/nsynth_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8")


def test_generation_reconstructs_padded_grid_before_exact_length_crop() -> None:
    source = (ROOT / "src/arrietty/training/nsynth.py").read_text(encoding="utf-8")
    griffin_call = source[source.index("wave = librosa.griffinlim"):source.index("peak =", source.index("wave = librosa.griffinlim"))]
    assert "length=AUDIO_LENGTH" not in griffin_call
    assert "wave[:AUDIO_LENGTH]" in griffin_call


@pytest.mark.parametrize("bad_source", ["source_audio", "source_audio_end"])
def test_generation_rejects_bad_reference_before_checkpoint_load(
    tmp_path: Path, monkeypatch, bad_source: str,
) -> None:
    import numpy as np
    import soundfile as sf
    from arrietty.training import nsynth
    from arrietty.training import nsynth_data

    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"not an audio file")
    good = tmp_path / "note.wav"
    sf.write(good, np.zeros(16000, dtype=np.float32), 16000)
    loaded = []
    monkeypatch.setattr(nsynth, "load_nsynth", lambda *_args, **_kwargs: loaded.append(True))
    monkeypatch.setattr(nsynth_data, "spectrogram", lambda _wave: np.empty((1, 512, 256), dtype=np.float32))
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", model_variant="baseline_nfft_1024",
                                checkpoints_dir=tmp_path),
        eval=SimpleNamespace(adapter_path=None),
        nsynth=SimpleNamespace(
            source_audio=bad if bad_source == "source_audio" else good,
            source_audio_end=bad if bad_source == "source_audio_end" else None,
        ),
    )
    with pytest.raises(sf.LibsndfileError):
        nsynth.generate_nsynth(config, run_dir=tmp_path,
                               log_event=lambda *_args: None, update_metrics=lambda *_args: None)
    assert not loaded
