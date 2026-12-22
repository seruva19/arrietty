"""Tests for the DDSP timbre-transfer backend (magenta/ddsp's solo-instrument autoencoder in PyTorch).

Pinned here without the checkpoints: every release file's size and digest and the vendored copies; the TensorFlow
checkpoint reader (snappy blocks, protobuf entries) and the Keras -> PyTorch name and gate mapping; the signal processing
conventions that differ from PyTorch's defaults (legacy linear resize, windowed upsampling, angular cumsum, FFT
convolution delay, loudness range, the spectral loss); Keras Adam; CREPE's Viterbi decoding; upstream's data windows.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "DDSP"


@pytest.mark.parametrize("variant", (
    "solo-violin", "solo-flute", "solo-flute2", "solo-trumpet", "solo-tenor-saxophone",
))
def test_full_generation_config_accepts_release_weights_without_adapter(tmp_path: Path, variant: str) -> None:
    import wave

    from arrietty.config import RunConfig

    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    config = RunConfig.from_dict({
        "project_name": "ddsp-release-generation",
        "output_dir": str(tmp_path / "runs"),
        "run_mode": "generate",
        "trainer": {
            "backend": "ddsp_timbre", "model_variant": variant,
            "checkpoints_dir": str(tmp_path / "checkpoints"), "precision": "fp32",
        },
        "ddsp_timbre": {"source_path": str(source)},
        "eval": {"adapter_path": None},
    }, base_dir=tmp_path)
    assert config.run_mode == "generate" and config.eval.adapter_path is None
    assert config.trainer.model_variant == variant


def test_every_release_file_is_pinned() -> None:
    from arrietty.config_ddsp_timbre import VARIANTS
    from arrietty.ddsp_timbre_assets import CODE, CREPE_PIN, RELEASES

    assert len(CODE[1]) == 40
    assert tuple(RELEASES) == VARIANTS
    for folder, step, files in RELEASES.values():
        assert folder.endswith("_ckpt") and step in (20000, 40000)
        assert set(files) == {f"ckpt-{step}.index", f"ckpt-{step}.data-00000-of-00001", "operative_config-0.gin"}
        for size, sha in files.values():
            assert size > 1000 and len(sha) == 64
    assert len(CREPE_PIN[2]) == 64


def test_vendored_files_match_documented_redistributed_bytes() -> None:
    expected = {
        "LICENSE": "e841bcaa1b323bed2869e23f9832dc64c761d48987c4532ccbe0528d17186757",
        "ddsp/core.py": "65619a8a0f45b5891158154800a3107962e51b5cf7c047a3f498d2a48a720a1b",
        "ddsp/synths.py": "76116e7805d00d7a628e4521908821e9dae305434587ea4f5594fd1cc5d793f3",
        "ddsp/spectral_ops.py": "db21012fbb744cf10864e775d5566b65af0078aa5b2f615d0a3fe4ae75d64a21",
        "ddsp/losses.py": "fd362512242d7f43371b2e3b1d8fe3ebc999669a591d5f2ac2a8a2108d8560b2",
        "ddsp/training/decoders.py": "53870a198420bf893c40a614e4d093b95a1a48f2767257781a40013932a8856b",
        "ddsp/training/data_preparation/prepare_tfrecord_lib.py": "2c6b0bddfd78a0d5c7b8617bb9ebde53bad87381e4dd412267cac886e5cc2526",
        "crepe/core.py": "94740209c0f1638686e7562cd35fd44968600d3f6cfcec8c649c874c6cb2b4db",
        "operative_config-solo_violin.gin": "62fe6179837f58f65a87e3e5b2b3b615d0ae571330cc9489ee33154e7148fcc8",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()
    assert not list(VENDOR.rglob("*.pkl")) and not list(VENDOR.rglob("*.data-*"))


def _config(variant="solo-violin", precision="fp32", **section):
    from arrietty.config_ddsp_timbre import DDSPTimbreConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant, precision=precision),
                           dataset=SimpleNamespace(manifest_csv=None), ddsp_timbre=DDSPTimbreConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_ddsp_timbre import validate_ddsp_timbre_config

    validate_ddsp_timbre_config(_config())
    with pytest.raises(ConfigError, match="variant"):
        validate_ddsp_timbre_config(_config(variant="violin"))
    with pytest.raises(ConfigError, match="example_seconds"):
        validate_ddsp_timbre_config(_config(example_seconds=4.001))
    with pytest.raises(ConfigError, match="hop_seconds"):
        validate_ddsp_timbre_config(_config(hop_seconds=5.0))
    with pytest.raises(ConfigError, match="key_shift"):
        validate_ddsp_timbre_config(_config(key_shift=48))
    with pytest.raises(ConfigError, match="fp32"):
        validate_ddsp_timbre_config(_config(precision="bf16"))


def test_snappy_literals_and_copies() -> None:
    from arrietty.ddsp_timbre_assets import snappy_decompress

    # length 10; literal "abcd"; copy-1 (length 6, offset 4) -> "abcdabcdab"
    stream = bytes([10, (4 - 1) << 2, *b"abcd", ((6 - 4) << 2) | 1, 4])
    assert snappy_decompress(stream) == b"abcdabcdab"
    with pytest.raises(ValueError):
        snappy_decompress(bytes([3, (4 - 1) << 2, *b"abcd"]))


def _synthetic_checkpoint():
    np = pytest.importorskip("numpy")
    from arrietty.ddsp_timbre_assets import SLOT, VALUE

    rng = np.random.default_rng(0)
    shapes = {"rnn/rnn/cell/kernel": (1024, 1536), "rnn/rnn/cell/recurrent_kernel": (512, 1536), "rnn/rnn/cell/bias": (2, 1536),
              "dense_out/kernel": (512, 126), "dense_out/bias": (126,)}
    for stack, n_in in (("input_stacks/0", 1), ("input_stacks/1", 1), ("out_stack", 1536)):
        for layer in range(3):
            base = f"{stack}/layer_with_weights-{layer}"
            shapes[f"{base}/layer_with_weights-0/kernel"] = (n_in if layer == 0 else 512, 512)
            shapes[f"{base}/layer_with_weights-0/bias"] = (512,)
            shapes[f"{base}/layer_with_weights-1/gamma"] = (512,)
            shapes[f"{base}/layer_with_weights-1/beta"] = (512,)
    tensors = {}
    for suffix in (VALUE, SLOT.format("m"), SLOT.format("v")):
        for name, shape in shapes.items():
            tensors[f"model/decoder/{name}{suffix}"] = rng.standard_normal(shape).astype("float32")
        tensors[f"model/processor_group/reverb/ir{suffix}"] = rng.standard_normal(48000).astype("float32")
    tensors["optimizer/iter" + VALUE] = np.array(40000, dtype=np.int64)
    for name in ("beta_1", "beta_2", "decay"):
        tensors[f"optimizer/{name}" + VALUE] = np.array(0.9, dtype=np.float32)
    return tensors


def test_checkpoint_mapping_reorders_gru_gates_and_builds_strictly() -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from arrietty.ddsp_timbre_assets import convert_checkpoint
    from arrietty.training.ddsp_timbre_runtime import build_autoencoder

    tensors = _synthetic_checkpoint()
    model_state, slots, facts = convert_checkpoint(tensors)
    assert facts["iterations"] == 40000 and facts["parameters"] == 4_849_150
    kernel = tensors["model/decoder/rnn/rnn/cell/kernel/.ATTRIBUTES/VARIABLE_VALUE"]
    z, r, h = np.split(kernel, 3, axis=1)
    assert np.array_equal(model_state["decoder.rnn.weight_ih_l0"][:512], r.T)
    assert np.array_equal(model_state["decoder.rnn.weight_ih_l0"][512:1024], z.T)
    bias = tensors["model/decoder/rnn/rnn/cell/bias/.ATTRIBUTES/VARIABLE_VALUE"]
    assert np.array_equal(model_state["decoder.rnn.bias_hh_l0"][1024:], bias[1, 1024:])
    model = build_autoencoder(model_state)
    assert sum(p.numel() for p in model.parameters()) == facts["parameters"]
    assert set(slots) == {f"exp_avg.{k}" for k in model_state} | {f"exp_avg_sq.{k}" for k in model_state}
    assert isinstance(model.decoder.input_stacks[0][0].norm, torch.nn.LayerNorm) and model.decoder.input_stacks[0][0].norm.eps == 1e-3
    del tensors["model/processor_group/reverb/ir/.ATTRIBUTES/VARIABLE_VALUE"]
    with pytest.raises(KeyError):
        convert_checkpoint(tensors)


def test_converted_kernels_survive_a_safetensors_round_trip(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("safetensors")
    from safetensors.numpy import load_file, save_file

    from arrietty.ddsp_timbre_assets import contiguous_float32, convert_checkpoint

    model_state, _, _ = convert_checkpoint(_synthetic_checkpoint())
    assert not model_state["decoder.dense_out.weight"].flags["C_CONTIGUOUS"]  # a transposed view, as mapped
    save_file(contiguous_float32(model_state), str(tmp_path / "model.safetensors"))
    loaded = load_file(str(tmp_path / "model.safetensors"))
    for name, value in model_state.items():
        assert np.array_equal(loaded[name], value), name


def test_legacy_linear_resize_and_windowed_upsampling() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_timbre_runtime import resample_linear, upsample_with_windows

    x = torch.tensor([[[0.0], [10.0], [20.0], [30.0]]])
    y = resample_linear(x, 8)[0, :, 0]
    # position i * 4 / 8 with no half-pixel offset, the last interval held
    assert torch.allclose(y, torch.tensor([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 30.0]))
    assert resample_linear(x, 4) is x
    constant = upsample_with_windows(torch.full((1, 5, 2), 3.0), 320)
    assert constant.shape == (1, 320, 2) and torch.allclose(constant, torch.full_like(constant, 3.0), atol=1e-6)


def test_angular_cumsum_wraps_the_plain_cumsum() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_timbre_runtime import angular_cumsum

    omega = torch.rand(2, 2500, 3, dtype=torch.float64) * 0.5
    expected = torch.remainder(torch.cumsum(omega, dim=1), 2 * math.pi)
    assert torch.allclose(angular_cumsum(omega), expected, atol=1e-9)


def test_fft_convolve_delay_and_reverb_dry_path() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_timbre_runtime import fft_convolve, reverb

    audio = torch.randn(2, 640, dtype=torch.float64)
    ir = torch.zeros(2, 10, 128, dtype=torch.float64)
    ir[..., 62] = 1.0  # a delta at the compensated delay (128 - 1) // 2 - 1 = 62 passes the audio unshifted
    out = fft_convolve(audio, ir)
    assert out.shape == audio.shape
    assert torch.allclose(out, audio, atol=1e-9)
    ir[..., 62], ir[..., 63] = 0.0, 1.0
    assert torch.allclose(fft_convolve(audio, ir)[:, 1:], audio[:, :-1], atol=1e-9)
    assert torch.allclose(reverb(audio.float(), torch.zeros(48000)), audio.float())


def test_harmonic_synthesis_frequency_and_nyquist() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_timbre_runtime import harmonic_controls, harmonic_synthesis

    frames, samples = 250, 16000
    f0 = torch.full((1, frames, 1), 440.0)
    amps, dist = harmonic_controls(torch.full((1, frames, 1), 5.0), torch.full((1, frames, 60), -20.0).index_fill(2, torch.tensor([0]), 20.0), f0)
    assert torch.allclose(dist.sum(-1), torch.ones(1, frames))
    wave = harmonic_synthesis(f0, amps, dist, samples)
    spectrum = torch.fft.rfft(wave[0]).abs()
    assert int(spectrum.argmax()) == 440
    _, high = harmonic_controls(torch.zeros(1, 1, 1), torch.zeros(1, 1, 60), torch.full((1, 1, 1), 1000.0))
    assert float(high[0, 0, 8:].abs().max()) == 0.0 and float(high[0, 0, :7].min()) > 0  # 8 kHz and above removed


def test_loudness_range_and_spectral_loss() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    from arrietty.training.ddsp_timbre_runtime import compute_loudness, spectral_loss

    silence = compute_loudness(torch.zeros(1, 16000))
    assert silence.shape == (1, 251) and torch.all(silence == -80.0)
    tone = torch.sin(torch.arange(16000) * 2 * math.pi * 1000 / 16000)[None]
    assert 15.0 < float(compute_loudness(tone)[0, 5:-5].mean()) < 25.0  # only the floor is clipped: a full-scale tone is ~ +20 dB
    x = torch.randn(2, 16000)
    assert float(spectral_loss(x, x)) == 0.0 and float(spectral_loss(x, 0.5 * x)) > 0.5


def test_keras_adam_update_and_decay() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_timbre_runtime import KerasAdam, clip_by_global_norm

    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    p.grad = torch.tensor([3.0, 4.0])
    assert clip_by_global_norm([p], 2.5) == pytest.approx(5.0)
    assert torch.allclose(p.grad, torch.tensor([1.5, 2.0]))
    opt = KerasAdam({"p": p}, 3e-4)
    opt.load_slots({"exp_avg.p": torch.zeros(2), "exp_avg_sq.p": torch.zeros(2)}, 20000)
    assert opt.learning_rate() == pytest.approx(3e-4 * 0.98 ** 2)
    g = p.grad.clone()
    lr = opt.learning_rate()
    t = 20001
    m, v = 0.1 * g, 0.001 * g * g
    expected = torch.tensor([1.0, -2.0]) - lr * math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t) * m / (v.sqrt() + 1e-7)
    opt.step()
    assert torch.allclose(p.detach(), expected) and opt.iterations == 20001


def test_crepe_viterbi_follows_a_continuous_path() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_timbre_runtime import Crepe

    decoder = Crepe.__new__(Crepe)
    decoder._transition = None
    activation = np.full((6, 360), 0.01, dtype=np.float32)
    for t, b in enumerate([100, 101, 102, 300, 103, 104]):  # one outlier jump the transition prior removes
        activation[t, b] = 0.9
    path = decoder.viterbi_path(activation)
    assert list(path) == [100, 101, 102, 102, 103, 104]
    cents = Crepe.local_average_cents(activation, path)
    mapping = np.linspace(0, 7180, 360) + 1997.3794084376191
    assert abs(cents[0] - mapping[100]) < 1.0


def test_upstream_chunks_windows_and_batches() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_timbre_data import batch_order, chunks, windows

    audio = np.ones(16000 * 28, dtype=np.float32)
    parts = chunks(audio)
    assert [len(c) for c in parts] == [320000, 320000] and float(parts[1][-1]) == 0.0
    assert len(windows(parts[0], 16000, 4.0, 1.0)) == 17 and len(windows(np.zeros(5000), 250, 4.0, 1.0)) == 17
    assert windows(np.zeros(999), 250, 4.0, 1.0) == []
    batches = batch_order(10, 4, 5, random.Random(0))
    assert len(batches) == 5 and all(len(b) == 4 for b in batches)
    assert sorted(batches[0] + batches[1] + batches[2][:2]) == list(range(10))


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import ddsp_timbre as backend

    assert backend.READINESS["non_commercial"] is False
    assert backend.BACKEND != "ddsp_svc"
    assert backend_attribute("ddsp_timbre", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/ddsp_timbre.py", "src/arrietty/configs/ddsp_timbre.py", "src/arrietty/assets/ddsp_timbre.py",
                 "src/arrietty/training/ddsp_timbre.py", "src/arrietty/training/ddsp_timbre_data.py", "src/arrietty/training/ddsp_timbre_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
