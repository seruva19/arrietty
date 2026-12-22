"""Tests for the RVC backend.

Pinned here: every downloaded file's digest and the vendored copies (byte-identical to the pinned commit's blobs); the
tree imports under its own names without leaking `infer`, `train` or `sys.path` entries and builds the 40 kHz v2 model;
and the data path restated from upstream (piece bounds, normalisation, pitch post-processing, bucket sampler, collate,
retrieval index, conversion cuts and output scaling). None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "RVC"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.ddsp_svc_assets import CONTENTVEC, CONTENTVEC_WEIGHTS
    from arrietty.rvc_assets import CODE, CONTENTVEC_CONFIG_PIN, DISCRIMINATOR_PIN, GENERATOR_PIN, TERMS_PIN, WEIGHTS_REPO

    for repo in (CODE, WEIGHTS_REPO, CONTENTVEC):
        assert len(repo[1]) == 40
    for _, size, sha in (GENERATOR_PIN, DISCRIMINATOR_PIN, CONTENTVEC_WEIGHTS):
        assert size > 10_000_000 and len(sha) == 64
    for _, size, sha in (TERMS_PIN, CONTENTVEC_CONFIG_PIN):
        assert size > 1_000 and len(sha) == 64


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "LICENSE": "bec61ed1eb9a3748644ddbc50303aa6978e14eeaba46822e59a006c722b52585",
        "MIT协议暨相关引用库协议": "480d4287b2433f9fbe6f31d468bd7f5ed49bb626e27b537e51e2d29b01c16f9f",
        "configs/v1/40k.json": "da8c508eef404263cedfe6a85fd5a0b7d631a0a29766b392df145e8ea0412fb8",
        "infer/module/attentions.py": "8820e6047353d99344fc73fbb6c69d85e4f61066fc498982cc895e9577d4519f",
        "infer/module/commons.py": "132a907eff444907861e63684c04c88ae631d03707470858f7c53f857b0cc5c8",
        "infer/module/models.py": "769615b8dbed4775c8083881663a79c0e5ec0b662dd5f0c0a1bc3ccdd9827e99",
        "infer/module/modules.py": "b1aa77b0921468a61492fa89ed1f1212cd22fee3caa551befe44d8ab359fd2f1",
        "infer/module/transforms.py": "fb0d3320adf32ca0eaa44dd56e8922927f77ec3dd45c775e10c3da1704072c6a",
        "train/losses.py": "6eb912eb073b44cf624bac90cced3ff8fa21a3ed1eb5022d0c7d8fefbe1cd075",
        "train/mel_processing.py": "de0d14c7ddd111334e152363e584c66538de881bf9164d9551e6198f9a3575f9",
        "train/dataset/slicer2.py": "bbf4f77126cf5cf9891fc9382b8e48f7fdbff1cfe6ad09ac190cdec64f216fa8",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert not (VENDOR / "infer" / "rmvpe.py").exists()
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()


def _config(variant="rvc-v2-40k", **section):
    from arrietty.config_rvc import RVCConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), rvc=RVCConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_rvc import validate_rvc_config

    validate_rvc_config(_config())
    with pytest.raises(ConfigError, match="f0_method"):
        validate_rvc_config(_config(f0_method="rmvpe"))
    with pytest.raises(ConfigError, match="key_shift"):
        validate_rvc_config(_config(key_shift=30))
    with pytest.raises(ConfigError, match="protect"):
        validate_rvc_config(_config(protect=0.6))
    with pytest.raises(ConfigError, match="index_rate"):
        validate_rvc_config(_config(index_rate=1.5))
    with pytest.raises(ConfigError, match="variant"):
        validate_rvc_config(_config(variant="rvc-v1-40k"))


def test_the_tree_imports_in_isolation_and_builds_the_40k_model() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("librosa")
    from arrietty.training import rvc_runtime as runtime

    path_before = list(sys.path)
    runtime._LOADED.clear()
    upstream = runtime.load_vendor(VENDOR)
    assert sys.path == path_before
    for name in ("infer", "infer.module", "infer.module.models", "train", "train.losses"):
        assert name not in sys.modules, name
    hp = runtime.hparams(upstream)
    generator = runtime.build_generator(upstream, hp, None, torch.device("cpu"))
    assert sum(p.numel() for p in generator.parameters()) == 36_458_818
    assert sum(p.numel() for n, p in generator.named_parameters() if n.startswith("enc_q.")) == 8_921_472
    assert len(generator.state_dict()) == 560
    discriminator = runtime.build_discriminator(upstream, hp, None, torch.device("cpu"))
    assert sum(p.numel() for p in discriminator.parameters()) == 71_410_594
    assert len(discriminator.state_dict()) == 165


def test_pieces_and_normalisation_follow_preprocess() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.rvc_data import normalise_piece, piece_bounds

    # 6 s at 40 kHz: one 3.7 s piece, then the rest from 3.4 s
    assert piece_bounds(240_000, 40_000, 3.7) == [(0, 148_000), (136_000, 240_000)]
    # exactly 4.0 s is not more than 3.7 + 0.3: a single piece
    assert piece_bounds(160_000, 40_000, 3.7) == [(0, 160_000)]
    assert len(piece_bounds(40_000 * 24, 40_000, 3.7)) == 7
    piece = normalise_piece(np.array([0.0, -0.5, 0.25], dtype=np.float32))
    assert piece.dtype == np.float32 and abs(float(piece[1]) - (-0.675 - 0.125)) < 1e-6
    assert normalise_piece(np.zeros(4, dtype=np.float32)) is None
    assert normalise_piece(np.array([0.0, 3.0], dtype=np.float32)) is None


def test_pitch_post_processing() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.rvc_runtime import coarse_f0, interpolate_unvoiced

    filled = interpolate_unvoiced(np.array([0.0, 100.0, 0.0, 200.0, 0.0]))
    assert filled.tolist() == [100.0, 100.0, 150.0, 200.0, 200.0]
    assert interpolate_unvoiced(np.zeros(3)) is None
    assert coarse_f0(np.array([0.0, 50.0, 1100.0, 2000.0])).tolist() == [1, 1, 255, 255]
    assert 1 < int(coarse_f0(np.array([440.0]))[0]) < 255


def test_bucket_sampler_and_collate() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.rvc_data import bucket_batches, collate

    batches = bucket_batches([493, 346, 493, 400, 90, 950, 346], 2, epoch=1)
    # (300, 400] holds 1, 3, 6 (padded to 4 by repetition), (400, 500] holds 0, 2; 90 and 950 are outside (100, 900]
    assert len(batches) == 3 and all(len(b) == 2 for b in batches)
    assert {i for b in batches for i in b} == {0, 1, 2, 3, 6}
    assert sorted(b for b in batches if set(b) <= {0, 2}) == [[0, 2]] or sorted(sorted(b) for b in batches if set(b) <= {0, 2}) == [[0, 2]]
    assert bucket_batches([493, 346, 493, 400, 90, 950, 346], 2, epoch=1) == batches

    def item(frames, sid):
        return {"phone": torch.ones(frames, 768), "pitch": torch.ones(frames, dtype=torch.long), "pitchf": torch.full((frames,), 220.0),
                "spec": torch.ones(1025, frames), "wav": torch.ones(1, frames * 400), "sid": sid}

    batch = collate([item(30, 0), item(50, 1)], torch.device("cpu"))
    assert batch["spec_l"].tolist() == [50, 30] and batch["sid"].tolist() == [1, 0]
    assert batch["phone"].shape == (2, 50, 768) and batch["wav"].shape == (2, 1, 20_000) and batch["pitch"].dtype == torch.long


def test_index_follows_train_index() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    import faiss

    from arrietty.training.rvc import build_index

    features = np.random.RandomState(0).rand(4000, 768).astype(np.float32)
    index = build_index(features)
    assert index.ntotal == 4000
    assert faiss.extract_index_ivf(index).nlist == min(int(16 * np.sqrt(4000)), 4000 // 39)
    assert faiss.extract_index_ivf(index).nprobe == 1


def test_cuts_and_output_scaling() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.rvc import cut_points, to_int16

    assert cut_points(np.ones(16_000 * 40, dtype=np.float64)) == []
    audio = np.ones(16_000 * 80, dtype=np.float64)
    audio[16_000 * 38 + 500] = 0.0
    points = cut_points(audio)
    assert len(points) == 2 and 16_000 * 32 <= points[0] <= 16_000 * 44
    assert to_int16(np.array([0.5, -0.5])).tolist() == [16384, -16384]
    assert int(np.abs(to_int16(np.array([2.0, -1.0]))).max()) == int(32768 * 0.99)


def test_voice_choice() -> None:
    from arrietty.training.rvc import choose_voice

    settings = {"speakers": {"voice": 0}, "indexes": {"voice": {"file": "index_0.faiss"}}}
    assert choose_voice(settings, "") == (0, "index_0.faiss")
    with pytest.raises(ConfigError, match="not one of"):
        choose_voice(settings, "other")
    with pytest.raises(ConfigError, match="required"):
        choose_voice({"speakers": {"a": 0, "b": 1}}, "")


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import rvc as backend

    assert backend.READINESS["non_commercial"] is True
    assert backend.RUNTIME_FLAGS["unsupported"] == {"precision"}
    assert backend_attribute("rvc", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/rvc.py", "src/arrietty/configs/rvc.py", "src/arrietty/assets/rvc.py",
                 "src/arrietty/training/rvc.py", "src/arrietty/training/rvc_data.py", "src/arrietty/training/rvc_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
