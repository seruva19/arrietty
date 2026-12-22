"""Tests for the RAVE backend (the IIL fork of acids-ircam/RAVE, vendored and imported).

Pinned here without the checkpoints: every release file's size and digest and the vendored copies; the config's limits;
upstream's preprocessing (one concatenated stream, full chunks, int16 quantisation), its seeded 98 % split, the data
loader's drop_last batches and the transform chain; the KL warm-up; and, when the vendored tree's dependencies are
installed, that importing it leaves `sys.modules`, `sys.path` and `scipy.signal` as they were, and PQMF construction
accepts the scalar-shaped cutoff produced by SciPy's optimiser.
"""

from __future__ import annotations

import hashlib
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "RAVE"


def test_every_release_file_is_pinned() -> None:
    from arrietty.config_rave import BLOCK_SIZES, VARIANTS
    from arrietty.rave_assets import CACHED_CONV, CODE, MODEL_REPO, RELEASES, UPSTREAM

    for _, sha in (CODE, UPSTREAM, CACHED_CONV, MODEL_REPO):
        assert len(sha) == 40
    assert tuple(RELEASES) == VARIANTS and set(BLOCK_SIZES) == set(VARIANTS)
    for version, (ckpt_size, ckpt_sha), (gin_size, gin_sha), (epoch, step), tensors in RELEASES.values():
        assert version.startswith("version_") and ckpt_size > 600_000_000 and gin_size > 7_000
        assert len(ckpt_sha) == 64 and len(gin_sha) == 64 and step > epoch >= 2 and tensors in (644, 651)


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    upstream_expected = {
        "LICENSE": "9cefc9f3ffacfa54318cd6b1e768f58985d28f8bb4d3ac10766a3980a91a25cf",
        "rave/model.py": "fb144d98740e556e12b00dfde5a1bd9054e1a876c4dd0ca8736c99950e411d62",
        "rave/blocks.py": "b24d55f1b0a92a6a2603dfeffe5e094bd99fd845c68d5a25acbc2435b788a043",
        "rave/core.py": "44388cb6b7284981c05d7d0d36b26910b4cd53d8093f1e231d68618b59a12bff",
        "rave/pqmf.py": "b7886cc8a06a50f3ffcad83ebdcd2b1abeb06635b112450939fe12e2ac72035f",
        "rave/descript_discriminator.py": "bc6aa4ba38d3112001398f6da222e26369dc53c838a9e682020d1c0596fd61d7",
        "rave/dataset.py": "c03eeb923f99d3ed9370b03efdf25a1b69aa4ee66620f43b9245b73b6500aa8d",
        "rave/configs/transfer.gin": "6ba9f976971f0990aa3c725291a266e2f2f4765edc8b1f37c18275a101111d7a",
        "scripts/train.py": "5c2c1e5fe96d8c89bdafa9be99275a279d4210f5883e2f42cccf8462023582fb",
        "cached_conv/convs.py": "7f9abdc7d140e23e784aceb62bd3f4f040035326c7f88183d88d93ab127ba20f",
        "cached_conv/LICENSE": "9cefc9f3ffacfa54318cd6b1e768f58985d28f8bb4d3ac10766a3980a91a25cf",
        "acids-ircam/rave/model.py": "ec2d196f7ec645df99989438601dce50bcda77c0603623639a7537a29a856fbc",
        "acids-ircam/LICENSE": "9cefc9f3ffacfa54318cd6b1e768f58985d28f8bb4d3ac10766a3980a91a25cf",
    }
    modified_expected = {
        "rave/pqmf.py": "0e4057add74337ce0aacab59c0fe9892b39f199c736cef89ef23236a0cab5ac8",
    }
    assert upstream_expected["rave/pqmf.py"] == "b7886cc8a06a50f3ffcad83ebdcd2b1abeb06635b112450939fe12e2ac72035f"
    assert modified_expected["rave/pqmf.py"] != upstream_expected["rave/pqmf.py"]
    for name, upstream_sha in upstream_expected.items():
        expected_sha = modified_expected.get(name, upstream_sha)
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == expected_sha, name
    assert (VENDOR / "LICENSE").read_text(encoding="utf-8").startswith("Creative Commons Attribution-NonCommercial 4.0 International")
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()
    for pattern in ("*.ckpt", "*.ts", "*.pth", "*.safetensors"):
        assert not list(VENDOR.rglob(pattern)), pattern


def _config(variant="organ_archive_b512_r48000", precision="fp32", run_mode="generate", **section):
    from arrietty.config_rave import RAVEConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant, precision=precision),
                           dataset=SimpleNamespace(manifest_csv=None), rave=RAVEConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_rave import N_SIGNAL, validate_rave_config

    validate_rave_config(_config())
    validate_rave_config(_config(variant="voice_multi_b2048_r48000"))
    assert N_SIGNAL % 2048 == 0
    with pytest.raises(ConfigError, match="variant"):
        validate_rave_config(_config(variant="vintage"))
    with pytest.raises(ConfigError, match="n_signal"):
        validate_rave_config(_config(variant="organ_archive_b2048_r48000", n_signal=126976 + 512))
    with pytest.raises(ConfigError, match="n_signal"):
        validate_rave_config(_config(n_signal=512 * 8))
    with pytest.raises(ConfigError, match="phase_1_steps"):
        validate_rave_config(_config(phase_1_steps=-1))
    with pytest.raises(ConfigError, match="allpass_p"):
        validate_rave_config(_config(allpass_p=1.5))
    with pytest.raises(ConfigError, match="temperature"):
        validate_rave_config(_config(temperature=2.0))
    with pytest.raises(ConfigError, match="fp32"):
        validate_rave_config(_config(precision="bf16"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_rave_config(_config(run_mode="train"))


def test_preprocessing_joins_files_and_keeps_full_chunks() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.rave_data import chunk_stream, quantise

    a, b = np.full(300, 0.5, dtype=np.float32), np.full(500, -0.25, dtype=np.float32)
    chunks = chunk_stream([a, b], chunk=256)
    assert chunks.shape == (3, 256)  # 800 samples in one stream: three full chunks, the 32-sample remainder dropped
    assert chunks[1, 43] == pytest.approx(np.floor(0.5 * 32767) / 32767) and chunks[1, 44] == pytest.approx(np.floor(-0.25 * 32767) / 32767)
    assert quantise(np.array([1.0, -1.0, 0.0], dtype=np.float32)).tolist() == pytest.approx([1.0, -1.0, 0.0])


def test_split_matches_upstream_formula_and_seed() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.rave_data import split_indices

    for count, sizes in ((5, (4, 1)), (100, (98, 2)), (2, (1, 1)), (100_000, (99_000, 1000))):
        train, validation = split_indices(count)
        assert (len(train), len(validation)) == sizes
        assert sorted(train + validation) == list(range(count))
    reference = torch.utils.data.random_split(range(5), [4, 1], generator=torch.Generator().manual_seed(42))
    assert split_indices(5) == (list(reference[0].indices), list(reference[1].indices))


def test_batches_drop_the_remainder_and_examples_are_cropped() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from arrietty.training.rave_data import draw_example, epoch_batches, random_phase_mangle

    batches = epoch_batches(list(range(10)), 4, random.Random(0))
    assert len(batches) == 2 and all(len(b) == 4 for b in batches) and len(set(batches[0] + batches[1])) == 8
    chunk = np.zeros(4096, dtype=np.float32)
    x = draw_example(chunk, 1024, 48000, 1.0, random.Random(0), np.random.default_rng(0))
    assert x.shape == (1, 1024) and x.dtype == np.float32 and 0.0 <= float(x.min()) and float(x.max()) < 2**-16
    impulse = np.zeros(8192)
    impulse[0] = 1.0
    response = np.abs(np.fft.rfft(random_phase_mangle(impulse, 48000, random.Random(3))))
    assert np.allclose(response[1:-1], 1.0, atol=1e-2)  # an all-pass: phase changes, magnitude does not


def test_kl_warmup_interpolates_in_log_space() -> None:
    from arrietty.training.rave import beta_for_step

    assert beta_for_step(10_000, 1e-6, 5e-3, 20_000) == pytest.approx(math.sqrt(1e-6 * 5e-3))
    assert beta_for_step(20_000, 1e-6, 5e-3, 20_000) == 5e-3 and beta_for_step(1, 1e-6, 5e-3, 1) == 5e-3
    assert beta_for_step(1, 1e-6, 5e-3, 20_000) == pytest.approx(math.exp(math.log(1e-6) * (1 - 1 / 20_000) + math.log(5e-3) / 20_000))
    assert beta_for_step(10, 0.0, 1.0, 20, log=False) == pytest.approx(0.5)


def test_importing_the_vendored_tree_leaves_the_process_as_it_was() -> None:
    for name in ("torch", "torchaudio", "gin", "pytorch_lightning", "sklearn", "lmdb", "einops", "librosa", "scipy", "resampy", "yaml", "requests"):
        pytest.importorskip(name)
    import scipy.signal

    from arrietty.training.rave_runtime import activated, load_vendor

    firwin, path = scipy.signal.firwin, list(sys.path)
    upstream = load_vendor(VENDOR)
    assert scipy.signal.firwin is firwin and sys.path == path
    assert "rave" not in sys.modules and "cached_conv" not in sys.modules and "GPUtil" not in sys.modules
    with activated(upstream):
        assert sys.modules["rave"] is upstream.rave
        pqmf = upstream.modules["rave.pqmf"]
        assert len(pqmf.kaiser_filter(math.pi / 32, 100, 63)) == 63  # firwin(..., nyq=pi) through the bridge
        scalar = pqmf.kaiser_filter(math.pi / 32, 100, 63)
        shaped = pqmf.kaiser_filter(pqmf.np.asarray([math.pi / 32]), 100, 63)
        assert pqmf.np.array_equal(scalar, shaped)
        with pytest.raises(ValueError):
            pqmf.kaiser_filter(pqmf.np.asarray([math.pi / 32, math.pi / 16]), 100, 63)
        built = pqmf.PQMF(100, 4)
        assert built.n_band == 4 and built.hk.shape[0] == 4
    assert "rave" not in sys.modules


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import rave as backend

    assert backend.READINESS["non_commercial"] is True
    assert backend.RUNTIME_FLAGS["unsupported"] == {"precision"}
    assert backend_attribute("rave", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/rave.py", "src/arrietty/configs/rave.py", "src/arrietty/assets/rave.py",
                 "src/arrietty/training/rave.py", "src/arrietty/training/rave_data.py", "src/arrietty/training/rave_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
