"""Tests for the Llambada backend.

Llambada's failure modes are in the plumbing around its model - a directory whose case
only matters on Linux, generic top-level module names that collide with other packages, a
pickle, and audio preparation that deliberately clips - so those are what is pinned here.
"""

from __future__ import annotations

import os
import sys
import types
import wave
from pathlib import Path

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "Llambada"


def _payload(tmp_path: Path, **llambada) -> dict:
    manifest = tmp_path / "pairs.csv"
    if not manifest.exists():
        manifest.write_text("id,vocal_path,audio_path,caption\n", encoding="utf-8")
    return {
        "project_name": "llambada", "output_dir": str(tmp_path / "out"),
        "dataset": {"manifest_csv": str(manifest)},
        "trainer": {"backend": "llambada", "model_variant": "llambada-v0.1", "device": "cpu",
                    "checkpoints_dir": str(tmp_path / "models"), "vendor_repo": str(VENDOR)},
        "llambada": llambada,
    }


def _wav(path: Path, samples, rate: int = 24_000) -> Path:
    import numpy as np

    data = (np.clip(np.asarray(samples, dtype=np.float64), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(data.tobytes())
    return path


def test_the_example_settings_validate(tmp_path: Path) -> None:
    from arrietty.config import RunConfig

    config = RunConfig.from_dict(_payload(tmp_path))
    assert (config.llambada.stage, config.llambada.clap_source, config.llambada.window_seconds) == ("semantic", "text", 10.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"stage": "fine"}, "stage"), ({"clap_source": "lyrics"}, "clap_source"),
     ({"window_seconds": 12}, "window_seconds"), ({"seconds": 0.5}, "seconds"),
     ({"semantic_filter_thres": 1.0}, "semantic_filter_thres"), ({"coarse_temperature": 0}, "temperatures")],
)
def test_invalid_settings_are_refused(tmp_path: Path, overrides, message) -> None:
    from arrietty.config import RunConfig

    with pytest.raises(ConfigError, match=message):
        RunConfig.from_dict(_payload(tmp_path, **overrides))


def test_the_semantic_rate_is_the_measured_fifty_hertz_not_the_configs_seventy_five() -> None:
    from arrietty.config_llambada import COARSE_HZ, MERT_HOP, MERT_SAMPLE_RATE, SEMANTIC_HZ

    assert MERT_SAMPLE_RATE // MERT_HOP == SEMANTIC_HZ == 50
    assert COARSE_HZ == 75


def test_the_clap_package_directory_is_lowercase_on_disk() -> None:
    """`CLAP_Module` is a class; the directory is `clap_module`. Only Linux tells them apart."""
    laion = VENDOR / "models" / "base" / "tokenizers" / "laion_clap"
    assert "clap_module" in os.listdir(laion)
    assert "CLAP_Module" not in os.listdir(laion)
    assert (laion / "clap_module" / "model_configs" / "HTSAT-tiny.json").is_file()


def test_the_clip_bpe_vocabulary_the_clap_tokenizer_loads_at_import_is_present() -> None:
    """Not in upstream's git tree; published with the weights. Without it nothing imports."""
    import hashlib

    vocab = VENDOR / "models" / "base" / "tokenizers" / "laion_clap" / "clap_module" / "bpe_simple_vocab_16e6.txt.gz"
    assert vocab.is_file()
    assert hashlib.sha256(vocab.read_bytes()).hexdigest() == "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"


def test_the_vendored_tree_carries_its_notices() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "34675ca36747f914c64acc9f0394a7a3d0d965f8" in notice and "CC-BY-NC-4.0" in notice
    assert "MIT License" in (VENDOR / "LICENSE-audiolm-pytorch").read_text(encoding="utf-8")
    assert "CC0 1.0" in (VENDOR / "LICENSE-laion-clap").read_text(encoding="utf-8")


def test_every_large_file_is_pinned_by_digest() -> None:
    from arrietty.llambada_assets import LLAMBADA, LLAMBADA_FILES, MERT, MERT_FILES, ROBERTA, ROBERTA_FILES

    for repo, files in ((LLAMBADA, LLAMBADA_FILES), (MERT, MERT_FILES), (ROBERTA, ROBERTA_FILES)):
        assert len(repo[1]) == 40
        for name, pin in files.items():
            if name.endswith((".pt", ".bin", ".safetensors", ".joblib")):
                assert pin is not None and len(pin[1]) == 64, name


def test_centroid_kmeans_matches_sklearn_predict() -> None:
    np = pytest.importorskip("numpy")
    sklearn_cluster = pytest.importorskip("sklearn.cluster")
    pytest.importorskip("torch")
    from arrietty.training.llambada_runtime import CentroidKMeans

    rng = np.random.default_rng(0)
    data = rng.standard_normal((600, 16)).astype("float32")
    fitted = sklearn_cluster.MiniBatchKMeans(n_clusters=32, random_state=0, n_init=3).fit(data)
    probe = rng.standard_normal((200, 16)).astype("float32")
    ours = CentroidKMeans(fitted.cluster_centers_)
    assert ours.n_clusters == 32
    assert (ours.predict(probe) == fitted.predict(probe)).all()


def test_clip_preparation_normalises_the_whole_file_then_clips_the_mert_input(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("torchaudio")
    from arrietty.training.llambada_data import clipped_fraction, prepare_clip

    rate = 24_000
    t = np.arange(rate * 3) / rate
    path = _wav(tmp_path / "tone.wav", 0.2 * np.sin(2 * np.pi * 220 * t), rate)
    clip = prepare_clip(path, window_seconds=2.0)
    assert clip["mert"].shape[-1] == 32_000 and clip["encodec"].shape[-1] == 48_000 and clip["clap"].shape[-1] == 96_000
    # a unit-variance sine peaks at sqrt(2), so the clamp at 1.0 flattens its crests
    assert float(clip["mert"].abs().max()) <= 1.0
    assert clipped_fraction(clip["mert"]) > 0.2
    # the raw EnCodec input keeps its level
    assert float(clip["encodec"].abs().max()) == pytest.approx(0.2, abs=0.01)


def test_short_clips_are_padded_to_the_window(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("torchaudio")
    from arrietty.training.llambada_data import prepare_clip

    path = _wav(tmp_path / "short.wav", 0.1 * np.ones(24_000), 24_000)
    clip = prepare_clip(path, window_seconds=4.0)
    assert clip["encodec"].shape[-1] == 96_000 and float(clip["encodec"][-100:].abs().max()) == 0.0


def test_clip_preparation_does_not_use_the_optional_torchcodec_decoder(tmp_path: Path, monkeypatch) -> None:
    np = pytest.importorskip("numpy")
    torchaudio = pytest.importorskip("torchaudio")
    from arrietty.training.llambada_data import prepare_clip

    monkeypatch.setattr(
        torchaudio,
        "load",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ImportError("TorchCodec is not installed")),
    )
    path = _wav(tmp_path / "ordinary-install.wav", 0.1 * np.ones(2_400), 24_000)

    clip = prepare_clip(path, window_seconds=0.1)

    assert clip["mert"].shape[-1] == 1_600
    assert clip["encodec"].shape[-1] == 2_400
    assert clip["clap"].shape[-1] == 4_800


def test_pairs_come_from_one_row_and_missing_columns_are_named(tmp_path: Path) -> None:
    from arrietty.config import RunConfig
    from arrietty.training.llambada_data import read_pairs

    (tmp_path / "v.wav").write_bytes(b"x")
    (tmp_path / "a.wav").write_bytes(b"x")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("id,vocal_path,audio_path,caption\np1,v.wav,a.wav,drums and guitar\n", encoding="utf-8")
    config = RunConfig.from_dict(_payload(tmp_path))
    pairs = read_pairs(config)
    assert pairs[0]["vocal"].name == "v.wav" and pairs[0]["accompaniment"].name == "a.wav"

    manifest.write_text("id,vocal_path,caption\np1,v.wav,drums\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="audio_path"):
        read_pairs(RunConfig.from_dict(_payload(tmp_path)))


def test_an_empty_caption_is_refused_only_when_clap_reads_text(tmp_path: Path) -> None:
    from arrietty.config import RunConfig
    from arrietty.training.llambada_data import read_pairs

    (tmp_path / "v.wav").write_bytes(b"x")
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "pairs.csv").write_text("id,vocal_path,audio_path,caption\np1,v.wav,a.wav,\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="caption is empty"):
        read_pairs(RunConfig.from_dict(_payload(tmp_path)))
    assert len(read_pairs(RunConfig.from_dict(_payload(tmp_path, clap_source="accompaniment_audio")))) == 1


def test_the_vendor_context_restores_modules_it_displaces() -> None:
    for name in ("einops", "beartype", "sklearn", "joblib", "encodec", "vector_quantize_pytorch", "transformers",
                 "torchlibrosa", "h5py", "ftfy", "regex", "wget", "librosa", "accelerate", "torchvision"):
        pytest.importorskip(name)
    from arrietty.training.llambada_runtime import vendor_context

    sentinel = types.ModuleType("utils")
    previous = sys.modules.get("utils")
    sys.modules["utils"] = sentinel
    try:
        with vendor_context(VENDOR) as upstream:
            assert sys.modules["utils"] is not sentinel
            assert upstream.clap_module_file.is_relative_to(VENDOR.resolve())
        assert sys.modules["utils"] is sentinel
        assert "models" not in sys.modules and "hook" not in sys.modules
    finally:
        if previous is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous


def test_the_encodec_port_keeps_the_wrappers_code_layout(tmp_path: Path) -> None:
    """(batch, time, quantizers) out, the same layout back in, 8 quantizers at 6 kbps."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from arrietty.training.llambada_runtime import TransformersEncodec

    def tiny(directory: Path, codebook_size: int) -> Path:
        config = transformers.EncodecConfig(sampling_rate=24_000, codebook_size=codebook_size, codebook_dim=16,
                                            hidden_size=16, num_filters=4, upsampling_ratios=[8, 5, 4, 2], num_lstm_layers=1)
        transformers.EncodecModel(config).save_pretrained(str(directory))
        return directory

    # The quantizer count follows the codebook's bits, exactly as in the released model:
    # 6 kbps / (75 Hz x log2(1024) = 10 bits) = 8, the number Llambada's stages were built on.
    released_shape = TransformersEncodec(tiny(tmp_path / "bits10", 1024))
    assert (released_shape.sample_rate, released_shape.output_hz, released_shape.num_quantizers) == (24_000, 75, 8)

    codec = TransformersEncodec(tiny(tmp_path / "bits6", 64))
    _, codes, _ = codec(torch.randn(2, 24_000))
    assert codes.shape == (2, 75, codec.num_quantizers)
    audio = codec.decode_from_codebook_indices(codes[..., :3])
    assert audio.shape[0] == 2 and audio.shape[-1] == 24_000


@pytest.mark.parametrize("legacy_global", [False, True])
def test_numpy_scalars_load_for_the_pinned_checkpoint_only(tmp_path: Path, legacy_global: bool) -> None:
    """The CLAP checkpoint carries numpy scalars; widening torch.load must stay scoped to it."""
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    import pickletools
    import zipfile
    from arrietty.training.llambada_runtime import numpy_scalar_safe_load

    pinned, other = tmp_path / "clap.pt", tmp_path / "other.pt"
    for path in (pinned, other):
        torch.save({"state_dict": {"w": torch.ones(2)}, "epoch": np.float64(3.0)}, str(path))
        if legacy_global:
            with zipfile.ZipFile(path) as archive:
                entries = [(info, archive.read(info)) for info in archive.infolist()]
            with zipfile.ZipFile(path, "w") as archive:
                for info, payload in entries:
                    if info.filename.endswith("/data.pkl"):
                        payload = payload.replace(b"cnumpy._core.multiarray\nscalar\n", b"cnumpy.core.multiarray\nscalar\n")
                        assert any(op.name == "GLOBAL" and arg == "numpy.core.multiarray scalar"
                                   for op, arg, _ in pickletools.genops(payload))
                    archive.writestr(info, payload)
    original_load = torch.load
    original_globals = set(torch.serialization.get_safe_globals())
    with pytest.raises(Exception):
        torch.load(str(pinned), weights_only=True)

    with numpy_scalar_safe_load(pinned):
        loaded = torch.load(str(pinned), map_location="cpu")
        assert float(loaded["epoch"]) == 3.0
        with pytest.raises(Exception):
            torch.load(str(other), map_location="cpu", weights_only=True)
    assert torch.load is original_load
    assert set(torch.serialization.get_safe_globals()) == original_globals
    with pytest.raises(Exception):
        torch.load(str(pinned), weights_only=True)
    with pytest.raises(RuntimeError, match="leave scope"):
        with numpy_scalar_safe_load(pinned):
            raise RuntimeError("leave scope")
    assert torch.load is original_load
    assert set(torch.serialization.get_safe_globals()) == original_globals


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import llambada as backend

    assert backend.ADAPTER_TARGETS == "to_q,to_kv,to_out.0"
    readiness = backend_attribute("llambada", "READINESS")
    assert readiness is backend.READINESS and readiness["non_commercial"] is True


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/llambada.py", "src/arrietty/configs/llambada.py",
                 "src/arrietty/assets/llambada.py", "src/arrietty/training/llambada.py",
                 "src/arrietty/training/llambada_data.py", "src/arrietty/training/llambada_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
