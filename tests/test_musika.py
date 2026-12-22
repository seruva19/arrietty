"""Tests for the Musika backend.

Pinned here: every downloaded file's digest and the vendored copies; the Keras-to-PyTorch layout (padding, transposed
cropping, NHWC flattening, pixel shuffle, per-class creation order of auto-named layers); the optimiser-state reader
refusing anything but arrays; the inverse STFT against its definition; the restated update rules (Keras Adam, switch,
EMA, hinge + R1 terms) on toy networks; the coordinate and data bookkeeping of upstream's scripts. None of it needs the
checkpoints.
"""

from __future__ import annotations

import hashlib
import io
import math
import pickle
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "Musika"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.musika_assets import AE_PINS, AE_REPO, CODE, GAN_REPOS

    assert len(CODE[1]) == 40 and len(AE_REPO[1]) == 40
    assert set(AE_PINS) == {"enc.h5", "enc2.h5", "dec.h5", "dec2.h5"}
    for variant, (repo, revision, pins) in GAN_REPOS.items():
        assert repo.startswith("marcop/musika_") and len(revision) == 40, variant
        assert set(pins) == {"gen.h5", "gen_ema.h5", "critic.h5", "opt_dec.npy", "opt_disc.npy", "switch.npy"}
    for size, sha in [*AE_PINS.values(), *(p for _, _, pins in GAN_REPOS.values() for p in pins.values())]:
        assert size > 100 and len(sha) == 64


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "LICENSE": "cdb44dd7d30764f6d3b55729d2865b7ab556fe1a162ace231fe4838975415efb",
        "models.py": "b2454fe900af66e6b7db644c9021fd0d2623b2bd22ccdba47c8b601824e98651",
        "layers.py": "0e64e6e7363c9b2dffa6bf31269d379244edae4a0d8de142201422701e2d8b0d",
        "losses.py": "b9df9756d8329ec7f4c53f1d31d536ebbf8126d7561ea8b62dc92a14c1f43198",
        "train.py": "54434751ba02660ba5e723eb4073137215bd47fae6322b2d96f49d04c35a3684",
        "utils.py": "cbfa000c2a783b79ad42df3047b0f7c245a675769c64c77e0d0824b9772615e6",
        "utils_encode.py": "4e77e905701cfebe62ae744312ff753164cd7a3c69a14698080222177df2ee25",
        "data.py": "8f4009c46ecb899c992eb3144f6689472bb0edb96f71f6af1723e5d0843196e0",
        "parse/parse_train.py": "cbafad0dd45922c83b6f798d7ff057dda8def9887106a8e2d07cb8cc173d799e",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()


def _config(variant="misc", run_mode="generate", manifest=None, **section):
    from arrietty.config_musika import MusikaConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant, batch_size=32),
                           dataset=SimpleNamespace(manifest_csv=manifest), eval=SimpleNamespace(duration_seconds=30.0),
                           musika=MusikaConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_musika import validate_musika_config

    validate_musika_config(_config())
    validate_musika_config(_config("misc-small", max_lat_len=129))
    with pytest.raises(ConfigError, match="max_lat_len"):
        validate_musika_config(_config(max_lat_len=256))
    with pytest.raises(ConfigError, match="variant"):
        validate_musika_config(_config("misc_small"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_musika_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="truncation"):
        validate_musika_config(_config(truncation=0.0))
    with pytest.raises(ConfigError, match="ema_decay"):
        validate_musika_config(_config(ema_decay=1.0))


def test_keras_same_padding_and_transposed_crop() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika_runtime import Conv, ConvT, same_padding

    assert same_padding(16, 4, 1) == (1, 2)  # the extra tap goes after the signal
    assert same_padding(16, 3, 2) == (0, 1)
    assert same_padding(16, 4, 2) == (1, 1)
    conv = Conv(1, 1, 4, 1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 0, 0] = 1.0  # picks x[t - 1] under (1, 2) padding
    x = torch.arange(1.0, 9.0).reshape(1, 1, 1, 8)
    assert conv(x).flatten().tolist() == [0.0, 1, 2, 3, 4, 5, 6, 7]
    up = ConvT(1, 1, 4, 2)
    with torch.no_grad():
        up.weight.zero_()
        up.bias.zero_()
        up.weight[0, 0, 0, 1] = 1.0
    assert up(x).shape[-1] == 16
    assert up(x).flatten().tolist() == [1.0, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0]  # tap 1 of full output starts the kept range


def test_pixel_shuffle_and_nhwc_flatten() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika_runtime import _flatten_nhwc, pixel_shuffle

    x = torch.arange(8.0).reshape(1, 4, 1, 2)  # channels 0..3 at 2 positions
    y = pixel_shuffle(x)
    # position w splits into (w, 0) with channels [0, 2] and (w, 1) with channels [1, 3]
    assert y[0, :, 0, 0].tolist() == [0.0, 4.0] and y[0, :, 0, 1].tolist() == [2.0, 6.0]
    assert _flatten_nhwc(x).tolist() == [[0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]]  # position by position, channels last


def test_auto_named_layers_map_in_creation_order() -> None:
    pytest.importorskip("torch")
    from arrietty.training.musika_runtime import Decoder, Decoder2, Encoder2, keras_mapping

    # dec.h5 as released: the unused `g` / `g33` branch (conv2d_10, conv2d_transpose, add_noise_4/5) was never saved
    names = [f"conv2d_{i}" for i in (6, 7, 8, 9, 11, 12)] + [f"conv2d_transpose_{i}" for i in range(1, 6)] + ["add_noise"] + [
        f"add_noise_{i}" for i in (1, 2, 3, 6, 7, 8, 9, 10)]
    mapping = keras_mapping(Decoder(), names)
    assert mapping["conv2d_11"] == "spec_out" and mapping["conv2d_12"] == "phase_out"
    assert mapping["conv2d_transpose_4"] == "p1.conv" and mapping["add_noise_6"] == "g22.noise" and mapping["add_noise"] == "g0.noise"
    dec2 = keras_mapping(Decoder2(), ["conv2d_59", "conv2d_60", "conv2d_61", "cout"] + [f"conv2d_transpose_{i}" for i in range(28, 32)]
                         + [f"add_noise_{i}" for i in range(50, 57)])
    assert dec2["conv2d_transpose_31"] == "units.6.conv" and dec2["cout"] == "out" and dec2["add_noise_56"] == "units.6.noise"
    enc2 = keras_mapping(Encoder2(), [f"conv2d_{i}" for i in range(13, 20)] + ["cbottle"])
    assert enc2["conv2d_19"] == "units.6.conv" and enc2["cbottle"] == "bottle"
    with pytest.raises(ValueError, match="modules"):
        keras_mapping(Decoder(), names[:-1])


def test_network_shapes_and_sizes() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika_runtime import Critic, Decoder, Decoder2, Encoder, Encoder2, Generator

    for small, latlen in ((False, 256), (True, 128)):
        gen, critic = Generator(small), Critic(small)
        with torch.no_grad():
            out = gen(torch.randn(2, latlen, 128))
            assert out.shape == (2, latlen, 128)
            assert critic(out).shape == (2, 1)
    with torch.no_grad():
        assert Encoder()(torch.randn(1, 32, 513)).shape == (1, 32, 64)
        assert Encoder2()(torch.randn(1, 32, 64)).shape == (1, 2, 64)
        assert Decoder2()(torch.randn(3, 4, 64)).shape == (3, 64, 64)
        spec, phase = Decoder()(torch.randn(3, 64, 64))
        assert spec.shape == phase.shape == (3, 64, 513) and float(spec.abs().max()) <= 1.0


def test_object_npy_reader_accepts_arrays_and_refuses_code(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.musika_assets import load_object_npy, optimizer_state

    arrays = np.empty(5, dtype=object)
    arrays[:] = [np.int64(7), np.ones((1, 4, 2, 3), np.float32), np.ones(3, np.float32), np.zeros((1, 4, 2, 3), np.float32), np.zeros(3, np.float32)]
    np.save(tmp_path / "opt.npy", arrays, allow_pickle=True)
    items = load_object_npy(tmp_path / "opt.npy")
    state = optimizer_state(items, ["layers.c.weight", "layers.c.bias"], "generator")
    assert int(state["generator.iterations"][0]) == 7
    assert state["generator.m.layers.c.weight"].shape == (3, 2, 1, 4) and torch.all(state["generator.v.layers.c.bias"] == 0)

    class Evil:
        def __reduce__(self):
            return (print, ("ran",))

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "|O", "fortran_order": False, "shape": (1,)})
    (tmp_path / "evil.npy").write_bytes(b"\x93NUMPY\x01\x00" + header.getvalue()[8:] + pickle.dumps([Evil()], protocol=3))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_object_npy(tmp_path / "evil.npy")


def test_inverse_stft_reconstructs_the_forward_transform() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika_runtime import spec_to_wave, wave_to_spec

    torch.manual_seed(0)
    wave = torch.randn(32 * 256 + 768) * 0.1
    window = torch.hann_window(1024)
    stft = torch.stft(wave, 1024, 256, 1024, window=window, center=False, return_complex=True).t()
    spec = wave_to_spec(wave)
    assert torch.allclose(spec, (10 * torch.log10(stft.abs().square().clamp(min=1e-10)) + 25) / 75, atol=1e-5)
    back = spec_to_wave(spec, stft.angle() / math.pi)
    inner = slice(768, len(wave) - 768)  # the first and last frames are not fully overlapped
    assert float((back[inner] - wave[inner]).abs().max()) < 1e-3


def test_keras_adam_matches_its_closed_form() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika import KerasAdam

    w = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    state = {"g.iterations": torch.tensor([9]), "g.m.w": torch.tensor([0.1, 0.2]), "g.v.w": torch.tensor([0.04, 0.01])}
    opt = KerasAdam([("w", w)], 1e-3, state=state, prefix="g")
    grad = torch.tensor([0.5, -0.5])
    opt.step([grad])
    m = torch.tensor([0.1, 0.2]) + (grad - torch.tensor([0.1, 0.2])) * 0.5
    v = torch.tensor([0.04, 0.01]) + (grad.square() - torch.tensor([0.04, 0.01])) * 0.001
    alpha = 1e-3 * math.sqrt(1 - 0.999 ** 10) / (1 - 0.5 ** 10)
    assert torch.allclose(w.detach(), torch.tensor([1.0, -2.0]) - alpha * m / (v.sqrt() + 1e-7))
    assert opt.iterations == 10 and int(opt.state("g")["g.iterations"][0]) == 10


def test_gradient_norm_is_global_and_does_not_modify_gradients() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika import gradient_norm

    grads = [torch.tensor([3.0, 4.0]), torch.tensor([12.0])]
    before = [grad.clone() for grad in grads]
    assert gradient_norm(grads, network="generator") == pytest.approx(13.0)
    assert all(torch.equal(actual, expected) for actual, expected in zip(grads, before, strict=True))


def test_nonfinite_gradient_is_rejected_before_keras_adam_step() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika import KerasAdam, gradient_norm

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = KerasAdam([("weight", parameter)], 1e-3)
    with pytest.raises(ConfigError, match="critic gradient norm is not finite"):
        gradient_norm([torch.tensor([float("inf")])], network="critic")
    assert optimizer.iterations == 0 and float(parameter) == 1.0


def test_switch_and_training_terms() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika import GeneratorEMA, train_step, update_switch

    assert update_switch(-0.5, torch.tensor([2.0]), torch.tensor([0.0])) == pytest.approx(-0.5001, abs=1e-6)  # margin 1 > 0.9
    assert update_switch(-0.5, torch.tensor([1.0]), torch.tensor([0.5])) == pytest.approx(-0.4999, abs=1e-6)
    assert update_switch(0.0, torch.tensor([0.0]), torch.tensor([0.0])) == 0.0 and update_switch(-1.0, torch.tensor([5.0]), torch.tensor([0.0])) == -1.0

    torch.manual_seed(0)
    gen = torch.nn.Linear(3, 3, bias=False)
    critic = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 1))
    real, coords = torch.randn(2, 2, 3), torch.randn(2, 2, 3)
    grads_d, grads_g, switch, terms = train_step(gen, critic, real, coords, -0.25, 10.0)
    real_score, fake_score = critic(real), critic(gen(coords))
    assert float(terms["loss_d_real"]) == pytest.approx(float(torch.relu(1 - real_score).mean()))
    assert float(terms["loss_g"]) == pytest.approx(float(-fake_score.mean()))
    weight = critic[1].weight.detach()
    assert float(terms["gradient_penalty"]) == pytest.approx(float(weight.square().sum()), rel=1e-5)  # linear critic: |w|^2 per item
    expected = (terms["loss_d_real"] + terms["loss_d_fake"]) / 2 + 10.0 * -switch * terms["gradient_penalty"]
    assert float(terms["loss_d"]) == pytest.approx(float(expected), rel=1e-5)
    assert len(grads_d) == 2 and len(grads_g) == 1

    ema = GeneratorEMA(gen, 0.9)
    with torch.no_grad():
        gen.weight.add_(1.0)
    before = ema.shadow["weight"].clone()
    ema.update(gen)
    assert torch.allclose(ema.shadow["weight"], before + 0.1)


def test_coordinates_follow_upstream() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musika_runtime import center_coordinate, generation_coordinates, training_coordinates

    draws = {k: torch.full((1, 64), float(i)) for i, k in enumerate(("style", "left", "centre", "right"))}
    coords = training_coordinates(1, 256, None, "cpu", draws=draws, fac=0)
    assert coords.shape == (1, 256, 128) and torch.all(coords[..., 64:] == 0.0)
    # left anchor 1 -> centre 2 over 384 steps, centred, first kept step is index 64
    assert float(coords[0, 0, 0]) == pytest.approx(1 + (64.5 / 384), abs=1e-5)
    x = torch.arange(5.0).reshape(1, 5, 1)
    assert center_coordinate(x).flatten().tolist() == [0.5, 1.5, 2.5, 3.5]
    windows = generation_coordinates(3, 128, 2.0, torch.Generator().manual_seed(0))
    assert windows.shape == (3, 128, 128) and float(windows.abs().max()) <= 2.0
    assert torch.all(windows[..., 64:] == windows[0, 0, 64:])  # one style vector for the whole piece
    # consecutive windows continue each other
    step = (windows[0, 1] - windows[0, 0]).abs().max()
    assert float((windows[1, 0] - windows[0, -1]).abs().max()) <= float(step) * 1.01 + 1e-6


def test_chunk_count_covers_the_requested_length() -> None:
    from arrietty.training.musika import chunk_count

    per = 256 * 4096
    assert chunk_count(per + 768, 256) == 1 and chunk_count(per + 769, 256) == 2
    assert chunk_count(30 * 44100, 128) == 3


def test_data_bookkeeping_follows_utils_encode() -> None:
    from arrietty.training.musika_data import crop_length, epoch_order, parts, split_rows

    assert crop_length(3 * 32768 + 768 + 1000) == 3 * 32768 + 768
    assert parts(66_304) == [] and parts(66_305) == [(0, 66_305)]
    long = 5 * 60 * 44100 + 70_000
    assert parts(long) == [(0, 5 * 60 * 44100), (5 * 60 * 44100, long)]
    assert split_rows(512, 512) == [] and split_rows(1100, 512) == [(0, 512), (512, 1024), (588, 1100)]
    batches = epoch_order(3, 20, 8, random.Random(0))
    flat = sum(batches, [])
    assert [len(b) for b in batches] == [8, 8] and set(flat) == {0, 1, 2}  # 21 repeats, 20 taken, the last 4 dropped
    assert max(flat.count(i) for i in range(3)) <= 7


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import musika as backend

    assert backend.READINESS["non_commercial"] is False
    assert backend_attribute("musika", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/musika.py", "src/arrietty/configs/musika.py", "src/arrietty/assets/musika.py",
                 "src/arrietty/training/musika.py", "src/arrietty/training/musika_data.py", "src/arrietty/training/musika_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
