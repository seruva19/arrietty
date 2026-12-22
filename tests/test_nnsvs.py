"""Tests for the NNSVS backend.

Pinned here: every downloaded file's digest and the vendored copies (from the pinned commit with documented local changes and
upstream's research-only example scores and pretrained-model downloader left out); the scaler unpickler's allow-list;
the vendored tree importing without leaking its mel stand-in or `sys.path`, and building the release's acoustic model
at its measured size; and the pieces restated from upstream (the multistream loss, `batch_by_size`, collate) or written
here (MusicXML transposition and writing, note spans of full-context labels). None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "NNSVS"

ACOUSTIC_NETG = """
_target_: nnsvs.acoustic_models.NPSSMDNMultistreamParametricModel
in_dim: 282
out_dim: 67
stream_sizes: [60, 1, 1, 5]
reduction_factor: 4
in_rest_idx: 0
in_lf0_idx: 264
out_lf0_idx: 60
in_lf0_min: 4.238382339477539
in_lf0_max: 7.184257984161377
out_lf0_mean: 5.780349029213599
out_lf0_scale: 0.3679776738351625
vuv_model_bap_conditioning: false
vuv_model_bap0_conditioning: false
vuv_model_lf0_conditioning: true
vuv_model_mgc_conditioning: true
lf0_model: {_target_: nnsvs.acoustic_models.BiLSTMResF0NonAttentiveDecoder, in_dim: 282, out_dim: 1, in_ph_start_idx: 55,
  in_ph_end_idx: 106, embed_dim: null, ff_hidden_dim: 256, conv_hidden_dim: 128, lstm_hidden_dim: 64, num_lstm_layers: 2,
  decoder_layers: 1, decoder_hidden_dim: 256, prenet_layers: 0, prenet_hidden_dim: 16, prenet_dropout: 0.5, scaled_tanh: true,
  zoneout: 0.0, reduction_factor: 4, downsample_by_conv: true, in_lf0_idx: 264, out_lf0_idx: 0, in_lf0_min: null,
  in_lf0_max: null, out_lf0_mean: null, out_lf0_scale: null}
mgc_model: {_target_: nnsvs.diffsinger.GaussianDiffusion, in_dim: 283, out_dim: 60, K_step: 100, betas: null, schedule_type: linear,
  scheduler_params: {max_beta: 0.06},
  encoder: {_target_: nnsvs.model.FFConvLSTM, in_dim: 283, in_ph_start_idx: 55, in_ph_end_idx: 106, embed_dim: null,
    ff_hidden_dim: 512, conv_hidden_dim: 256, lstm_hidden_dim: 128, num_lstm_layers: 2, bidirectional: true, dropout: 0.0, out_dim: 256},
  denoise_fn: {_target_: nnsvs.diffsinger.DiffNet, in_dim: 60, encoder_hidden_dim: 256, residual_layers: 20, residual_channels: 256,
    dilation_cycle_length: 4}}
bap_model: {_target_: nnsvs.diffsinger.GaussianDiffusion, in_dim: 283, out_dim: 5, norm_scale: 10, K_step: 100, betas: null,
  schedule_type: linear, scheduler_params: {max_beta: 0.06},
  encoder: {_target_: nnsvs.model.FFConvLSTM, in_dim: 283, in_ph_start_idx: 55, in_ph_end_idx: 106, embed_dim: null,
    ff_hidden_dim: 256, conv_hidden_dim: 128, lstm_hidden_dim: 64, num_lstm_layers: 2, bidirectional: true, dropout: 0.0, out_dim: 128},
  denoise_fn: {_target_: nnsvs.diffsinger.DiffNet, in_dim: 5, encoder_hidden_dim: 128, residual_layers: 10, residual_channels: 128,
    dilation_cycle_length: 4}}
vuv_model: {_target_: nnsvs.model.FFConvLSTM, in_dim: 343, in_ph_start_idx: 55, in_ph_end_idx: 106, embed_dim: null,
  ff_hidden_dim: 256, conv_hidden_dim: 128, lstm_hidden_dim: 64, num_lstm_layers: 2, bidirectional: true, out_dim: 1,
  dropout: 0.1, init_type: kaiming_normal}
"""


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.nnsvs_assets import CODE, MODEL_PINS, QUESTIONS, SCALER_PINS, TERMS_PINS, WEIGHTS_REPO, YAML_PINS

    assert len(WEIGHTS_REPO[1]) == 40 and len(CODE[1]) == 40 and len(QUESTIONS[1]) == 40
    assert set(MODEL_PINS) == set(YAML_PINS) == {"timelag", "duration", "acoustic"}
    assert MODEL_PINS["acoustic"][0] > 90_000_000
    assert len(SCALER_PINS) == 6 and set(TERMS_PINS) == {"README.md", "THIRD_PARTY_LICENSES.md"}
    for size, sha in [*MODEL_PINS.values(), *YAML_PINS.values(), *SCALER_PINS.values(), *TERMS_PINS.values(), QUESTIONS[3:]]:
        assert size > 200 and len(sha) == 64


def test_vendored_files_match_documented_redistributed_bytes() -> None:
    expected = {
        "nnsvs/dsp.py": "c1cfa19681359c26b60442c21c886e3d72fd29bf0d7ab635ee2ecb55517970b6",
        "LICENSE": "d0eb21735841293ea0244c9ef2f986646d383f1c4026726437f7875829428e6f",
        "nnsvs/svs.py": "ca4776a9b67658bd620541340b3d3dc49100dde21d643abc471af2aeeb69250a",
        "nnsvs/gen.py": "bb5c12b9ea475e6ae528dc0e7fdc1af252fcb0078a2aeae667ca69f74054d0b5",
        "nnsvs/acoustic_models/multistream.py": "35bae759e1602c6501cd2a69599814715fffad9dfa8a1d2a73108261e08c770a",
        "nnsvs/acoustic_models/tacotron_f0.py": "2b9028ba087e319757da7f10675e2c55973452a1072196326600bb09d8d44253",
        "nnsvs/diffsinger/diffusion.py": "e1ede1109cafcbb21084f15b91803f1c916354799d0f968c3257dd844f23bf0c",
        "nnsvs/diffsinger/denoiser.py": "cec486ade36dfdd36ff0f4f323bc69989b73b7bf4c549fc21bd49158406a0c29",
        "nnsvs/diffsinger/LICENSE": "e6a03425e2e17c52d7ed74f789e9b6a076d73106ad93aa3a02ed821b671d0d4d",
        "nnsvs/data/data_source.py": "2d82412750ef2234b1e3109c06db11986684a8ad8e03cbc2b4d3540f28672af9",
        "nnsvs/model.py": "84d4e137cc87bb21c1dff2bfb02d8c5db461f029b382ccf7822644ed3d96fe97",
        "nnsvs/util.py": "841a36bfea96468084734bd18c41ab2756c46f40da682b473ead04f40ad922e5",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    for absent in ("nnsvs/bin", "nnsvs/pretrained", "nnsvs/_example_data"):
        assert not (VENDOR / absent).exists(), absent
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()


def _config(variant="nnsvs-canon-premium-v1", run_mode="generate", **section):
    from arrietty.config_nnsvs import NNSVSConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), nnsvs=NNSVSConfig(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_nnsvs import validate_nnsvs_config

    score, labels = tmp_path / "song.musicxml", tmp_path / "song.lab"
    score.write_text("<score-partwise/>", encoding="utf-8")
    labels.write_text("", encoding="utf-8")
    validate_nnsvs_config(_config(score_path=score, key_shift=3))
    with pytest.raises(ConfigError, match="variant"):
        validate_nnsvs_config(_config(variant="r9y9/yoko_latest"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_nnsvs_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="does not exist"):
        validate_nnsvs_config(_config(score_path=tmp_path / "absent.musicxml"))
    with pytest.raises(ConfigError, match="transposes a MusicXML"):
        validate_nnsvs_config(_config(score_path=labels, key_shift=2))
    with pytest.raises(ConfigError, match="key_shift"):
        validate_nnsvs_config(_config(key_shift=13))
    with pytest.raises(ConfigError, match="vuv_threshold"):
        validate_nnsvs_config(_config(vuv_threshold=1.0))


def test_scores_are_written_and_transposed() -> None:
    import re

    from arrietty.training.nnsvs_data import score_musicxml, transpose_musicxml

    # bar 1: rest, quarter, half; bar 2: quarter, dotted half - both exactly full
    text = score_musicxml([(None, 4, ""), (60, 4, "ら"), (61, 8, "ら"), (71, 4, "ら"), (72, 12, "ら")])
    assert text.count("<measure ") == 2 and text.count("<rest/>") == 1
    moved = transpose_musicxml(text, 3)

    def pitches(xml):
        names = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
        out = []
        for block in re.findall(r"<pitch>(.*?)</pitch>", xml):
            step = re.search(r"<step>(\w)</step>", block).group(1)
            alter = re.search(r"<alter>(-?\d)</alter>", block)
            octave = int(re.search(r"<octave>(-?\d+)</octave>", block).group(1))
            out.append(12 * (octave + 1) + names[step] + (int(alter.group(1)) if alter else 0))
        return out

    assert pitches(text) == [60, 61, 71, 72] and pitches(moved) == [63, 64, 74, 75]
    assert transpose_musicxml(text, 0) == text and "<lyric><text>ら</text></lyric>" in moved
    with pytest.raises(ConfigError, match="bar line"):
        score_musicxml([(60, 12, "ら"), (60, 8, "ら")])


def test_note_spans_merge_the_phonemes_of_a_note() -> None:
    from arrietty.training.nnsvs_data import note_spans

    def ctx(phone, note, ident):
        return f"xx@xx^xx-{phone}+xx=xx/A:xx/E:{note}]{ident}^0=4/4~100!1@30#12+xx/F:xx"

    labels = [(0, 10, ctx("pau", "xx", "xx")), (10, 20, ctx("s", "G4", "4")), (20, 40, ctx("a", "G4", "4")),
              (40, 60, ctx("k", "C#5", "4")), (60, 90, ctx("u", "C#5", "4")), (90, 99, ctx("pau", "xx", "xx"))]
    assert note_spans(labels) == [(10, 40, 67), (40, 90, 73)]


def test_batches_follow_batch_by_size() -> None:
    from arrietty.training.nnsvs_data import batch_by_frames

    lengths = [40, 10, 30, 20, 50]
    batches = batch_by_frames(lengths, 60, random.Random(0))
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3, 4]
    for batch in batches:
        assert len(batch) * max(lengths[i] for i in batch) <= 60
    # ordered by length, so the groups are the length-sorted runs: (10, 20), (30), (40), (50)
    assert [sorted(lengths[i] for i in b) for b in batches] == [[10, 20], [30], [40], [50]]
    with pytest.raises(ConfigError, match="exceeds"):
        batch_by_frames([70], 60, random.Random(0))


def test_scaler_unpickler_allows_only_scalers(tmp_path: Path) -> None:
    joblib = pytest.importorskip("joblib")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    np = pytest.importorskip("numpy")
    import collections
    import pickle

    from arrietty import nnsvs_assets as assets

    data = np.random.default_rng(0).normal(size=(50, 4))
    # fitted as the release's were: MinMax on float32 features, Standard on float64 targets
    joblib.dump(preprocessing.MinMaxScaler().fit(data.astype(np.float32)), tmp_path / "in.joblib")
    joblib.dump(preprocessing.StandardScaler().fit(data), tmp_path / "out.joblib")
    kind, arrays = assets.load_scaler_arrays(tmp_path / "in.joblib")
    assert kind == "MinMaxScaler" and set(arrays) == {"min_", "scale_", "data_min_", "data_max_", "feature_range"}
    # stored dtypes survive: upstream's time-lag path does not cast the scaled features
    assert arrays["min_"].dtype == np.float32 and arrays["scale_"].dtype == np.float32
    kind, arrays = assets.load_scaler_arrays(tmp_path / "out.joblib")
    assert kind == "StandardScaler" and np.allclose(arrays["mean_"], data.mean(0)) and arrays["mean_"].dtype == np.float64
    assets.convert_scalers({"in_x": tmp_path / "in.joblib", "out_x": tmp_path / "out.joblib"}, tmp_path / "scalers.safetensors")
    from safetensors import safe_open

    with safe_open(str(tmp_path / "scalers.safetensors"), framework="np") as handle:
        assert handle.get_tensor("in_x.min_").dtype == np.float32 and handle.get_tensor("out_x.var_").dtype == np.float64
    joblib.dump(collections.OrderedDict(a=1), tmp_path / "other.joblib")
    with pytest.raises(pickle.UnpicklingError):
        assets.load_scaler_arrays(tmp_path / "other.joblib")


def test_objective_restates_the_multistream_loss() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.nnsvs import objective

    x = torch.zeros(2, 4, 282)
    y = torch.zeros(2, 4, 67)
    lengths = torch.tensor([4, 2])

    def model(_x, _lengths, _y):
        mgc = (torch.zeros(2, 4, 60), torch.ones(2, 4, 60))  # DDPM: |noise - estimate| = 1
        bap = (torch.zeros(2, 4, 5), torch.full((2, 4, 5), 2.0))  # = 2
        lf0 = torch.full((2, 4, 1), 3.0)  # |3 - 0|
        vuv = torch.full((2, 4, 1), 4.0)
        return (mgc, lf0, vuv, bap), None

    loss, parts = objective(model, x, y, lengths)
    frames = 6  # 4 + 2 unpadded
    expected = (60 * 1 + 1 * 3 + 1 * 4 + 5 * 2) * frames / (67 * frames)
    assert abs(float(loss) - expected) < 1e-6
    assert {k: round(float(v), 4) for k, v in parts.items()} == {"mgc": 1.0, "lf0": 3.0, "vuv": 4.0, "bap": 2.0}


def _vendored_lowpass_filter():
    import importlib.util

    pytest.importorskip("torch")
    pytest.importorskip("scipy.signal")
    spec = importlib.util.spec_from_file_location("_nnsvs_dsp_regression", VENDOR / "nnsvs" / "dsp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.lowpass_filter


def test_vendored_lowpass_filter_preserves_shape_and_attenuates_high_frequency() -> None:
    np = pytest.importorskip("numpy")
    lowpass = _vendored_lowpass_filter()
    time = np.arange(4096, dtype=np.float64) / 200
    slow = np.sin(2 * np.pi * time)
    signal = slow + .5 * np.sin(2 * np.pi * 40 * time)
    filtered = lowpass(signal, fs=200, cutoff=5)
    assert filtered.shape == signal.shape and filtered.dtype == signal.dtype
    assert np.isfinite(filtered).all()
    middle = slice(400, -400)
    assert np.mean((filtered[middle] - slow[middle]) ** 2) < 1e-4
    assert np.mean((signal[middle] - slow[middle]) ** 2) > .1


def test_vendored_lowpass_filter_keeps_short_signal_unchanged() -> None:
    np = pytest.importorskip("numpy")
    lowpass = _vendored_lowpass_filter()
    signal = np.linspace(100, 120, 16, dtype=np.float64)
    before = signal.copy()
    filtered = lowpass(signal, fs=200, cutoff=5)
    assert filtered is signal
    assert np.array_equal(filtered, before)


def test_the_vendored_tree_imports_in_isolation_and_builds_the_acoustic_model() -> None:
    torch = pytest.importorskip("torch")
    for name in ("nnmnkwii", "pysptk", "pyworld", "hydra", "librosa", "h5py", "pyloudnorm", "sklearn"):
        pytest.importorskip(name)
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from arrietty.training import nnsvs_runtime as runtime

    path_before = list(sys.path)
    runtime._LOADED.clear()
    upstream = runtime.load_vendor(VENDOR)
    assert sys.path == path_before
    assert not any(name.startswith("parallel_wavegan") for name in sys.modules)
    assert upstream.SPSVS.__module__ == "nnsvs.svs"
    model = instantiate(OmegaConf.create(ACOUSTIC_NETG))
    assert sum(p.numel() for p in model.parameters()) == 23_422_027
    assert isinstance(model, torch.nn.Module)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import nnsvs as backend

    assert backend.RUNTIME_FLAGS["unsupported"] == {"precision"}
    assert "non_commercial" not in backend.READINESS
    assert backend_attribute("nnsvs", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/nnsvs.py", "src/arrietty/configs/nnsvs.py", "src/arrietty/assets/nnsvs.py",
                 "src/arrietty/training/nnsvs.py", "src/arrietty/training/nnsvs_data.py", "src/arrietty/training/nnsvs_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
