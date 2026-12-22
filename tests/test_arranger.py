"""Tests for the Arranger backend.

Pinned here: the checkpoint digests and vendored copies; the Keras -> PyTorch weight mapping (gate order, recurrent bias,
dense transpose) against a NumPy statement of Keras' LSTM cell; padding semantics (a padded row equals the unpadded
one); the MIDI reading upstream's collect scripts define; the loader's crop, transposition clip and padding; the
objective's reduction over padding; and the arrangement writer keeping every note. None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "Arranger"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.arranger_assets import CODE, VARIANT_FILES

    assert len(CODE[1]) == 40
    assert set(VARIANT_FILES) == {"arranger-lmd-bilstm", "arranger-bach-bilstm"}
    for path, size, sha, n_tracks in VARIANT_FILES.values():
        assert path.endswith("lstm/bidirectional_embedding/best_model.hdf5") and size > 1_000_000 and len(sha) == 64 and n_tracks in (4, 5)


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    for name in ("LICENSE", "arranger/lstm/model.py", "arranger/lstm/train.py", "arranger/lstm/infer.py", "arranger/config.yaml",
                 "arranger/data/collect_lmd.py"):
        digest = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        assert f"| `{name}` | `{digest}` |" in notice, name


def _config(variant="arranger-lmd-bilstm", run_mode="generate", **section):
    from arrietty.config_arranger import ArrangerConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), arranger=ArrangerConfig(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_arranger import ArrangerConfig, validate_arranger_config

    validate_arranger_config(_config())
    with pytest.raises(ConfigError, match="variant"):
        validate_arranger_config(_config(variant="arranger-nes"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_arranger_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="seq_len"):
        validate_arranger_config(_config(seq_len=4))
    with pytest.raises(ConfigError, match="max_notes"):
        validate_arranger_config(_config(max_notes=5000))
    parsed = ArrangerConfig.from_dict({"pitch_augmentation": "false", "midi_path": ""}, base_dir=tmp_path)
    assert parsed.pitch_augmentation is False and parsed.midi_path is None


def _keras_weights(model, n_tracks, rng):
    """Random weights under upstream's Keras names and shapes."""
    import numpy as np

    prefix = "lstm_arranger/lstm_arranger/"
    w = {
        prefix + "input_layer/pitch_embedding/embeddings:0": rng.standard_normal((129, 16)),
        prefix + "input_layer/time_embedding_position/embeddings:0": rng.standard_normal((24, 16)),
        prefix + "input_layer/time_embedding_beat/embeddings:0": model.beat_embedding.weight.detach().numpy(),
        prefix + "input_layer/frequency_mapping/embeddings:0": model.frequency.weight.detach().numpy(),
        prefix + "dense/kernel:0": rng.standard_normal((128, n_tracks + 1)) * 0.1,
        prefix + "dense/bias:0": rng.standard_normal(n_tracks + 1),
    }
    cells = iter(range(4, 40))
    for layer in range(3):
        suffix = "" if layer == 0 else f"_{layer}"
        size = 49 if layer == 0 else 128
        for direction in ("forward", "backward"):
            base = f"{prefix}lstm/bidirectional{suffix}/{direction}_lstm_{layer + 4}/lstm_cell_{next(cells)}/"
            w[base + "kernel:0"] = rng.standard_normal((size, 256)) * 0.2
            w[base + "recurrent_kernel:0"] = rng.standard_normal((64, 256)) * 0.2
            w[base + "bias:0"] = rng.standard_normal(256) * 0.2
        norm = "" if layer == 0 else f"_{layer}"
        w[f"{prefix}lstm/layer_normalization{norm}/gamma:0"] = 1 + 0.1 * rng.standard_normal(128)
        w[f"{prefix}lstm/layer_normalization{norm}/beta:0"] = 0.1 * rng.standard_normal(128)
    return {k: np.asarray(v, dtype=np.float32) for k, v in w.items()}


def _keras_lstm(x, kernel, recurrent, bias):
    """Keras LSTMCell: z = x K + h R + b, split i, f, c, o; sigmoid gates, tanh candidate and output."""
    import numpy as np

    sigmoid = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    h = np.zeros(recurrent.shape[0], dtype=np.float64)
    c = np.zeros_like(h)
    out = []
    for step in x:
        z = step @ kernel + h @ recurrent + bias
        i, f, g, o = np.split(z, 4)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
        out.append(h)
    return np.stack(out)


def test_keras_weights_map_onto_the_torch_model_gate_for_gate() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.arranger_runtime import build_model, keras_to_torch, load_state

    rng = np.random.default_rng(0)
    model = build_model(5)
    weights = _keras_weights(model, 5, rng)
    load_state(model, keras_to_torch(weights))
    model.eval()
    time = torch.tensor([[0, 6, 24, 30, 96, 100, 123]])
    pitch = torch.tensor([[61, 65, 68, 37, 70, 72, 1]])
    x = model.features(time, pitch)[0].detach().double().numpy()
    base = "lstm_arranger/lstm_arranger/lstm/bidirectional/"
    fwd = _keras_lstm(x, weights[base + "forward_lstm_4/lstm_cell_4/kernel:0"], weights[base + "forward_lstm_4/lstm_cell_4/recurrent_kernel:0"],
                      weights[base + "forward_lstm_4/lstm_cell_4/bias:0"])
    bwd = _keras_lstm(x[::-1], weights[base + "backward_lstm_4/lstm_cell_5/kernel:0"], weights[base + "backward_lstm_4/lstm_cell_5/recurrent_kernel:0"],
                      weights[base + "backward_lstm_4/lstm_cell_5/bias:0"])[::-1]
    with torch.no_grad():
        out, _ = model.lstms[0](model.features(time, pitch))
    assert np.allclose(out[0].double().numpy(), np.concatenate([fwd, bwd], axis=-1), atol=1e-5)
    assert torch.allclose(model.dense.weight, torch.from_numpy(weights["lstm_arranger/lstm_arranger/dense/kernel:0"].T))
    assert model.lstms[0].bias_hh_l0.abs().sum() == 0 and not model.beat_embedding.weight.requires_grad
    # upstream's trainable count: every Keras weight but the beat and frequency tables; PyTorch's bias_hh is frozen at zero
    keras_trainable = sum(v.size for k, v in weights.items() if "time_embedding_beat" not in k and "frequency_mapping" not in k)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == keras_trainable == 259_990
    assert not any(p.requires_grad for name, p in model.named_parameters() if "bias_hh" in name)


def test_a_padded_row_matches_the_unpadded_sequence_and_padding_must_trail() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.arranger_runtime import build_model

    torch.manual_seed(0)
    model = build_model(4).eval()
    time = torch.tensor([[0, 12, 24, 48, 50]])
    pitch = torch.tensor([[61, 65, 68, 37, 70]])
    with torch.no_grad():
        alone = model(time, pitch)
        batch = model(torch.tensor([[0, 12, 24, 48, 50, 0, 0], [0, 5, 9, 0, 0, 0, 0]]), torch.tensor([[61, 65, 68, 37, 70, 0, 0], [40, 44, 47, 0, 0, 0, 0]]))
    assert torch.allclose(alone[0], batch[0, :5], atol=1e-5)
    with pytest.raises(ValueError, match="end"):
        model(torch.tensor([[0, 1, 2]]), torch.tensor([[60, 0, 61]]))


def _midi(tmp_path: Path, tracks) -> Path:
    import miditoolkit

    midi = miditoolkit.MidiFile(ticks_per_beat=480)
    for name, program, is_drum, notes in tracks:
        inst = miditoolkit.Instrument(program=program, is_drum=is_drum, name=name)
        inst.notes = [miditoolkit.Note(velocity=v, pitch=p, start=s, end=e) for s, e, p, v in notes]
        midi.instruments.append(inst)
    path = tmp_path / "song.mid"
    midi.dump(str(path))
    return path


def test_midi_reading_follows_the_collect_scripts(tmp_path: Path) -> None:
    pytest.importorskip("miditoolkit")
    from arrietty.training.arranger_runtime import mixture_from_midi, song_from_midi

    path = _midi(tmp_path, [
        ("keys", 4, False, [(0, 480, 60, 80), (0, 480, 60, 81), (240, 240, 62, 80)]),  # a duplicate and a zero-length note
        ("bass", 33, False, [(0, 960, 36, 90)]),
        ("sax", 66, False, [(20, 480, 70, 70)]),  # no Lakh instrument: dropped
        ("drums", 0, True, [(0, 120, 36, 100)]),
        ("pad", 49, False, [(24, 504, 64, 60)]),  # 1.2 and 25.2 ticks at 24 per beat: rounded to 1 and 25
    ])
    song = song_from_midi(path, "lmd")
    assert list(zip(song.time, song.pitch, song.duration, song.label)) == [(0, 36, 48, 2), (0, 60, 24, 0), (1, 64, 24, 3)]
    assert song.velocity[1] == 81 and song.drums == [(0, 36, 6, 100)]
    mixture = mixture_from_midi(path)
    assert len(mixture.time) == 4 and set(mixture.label) == {-1}

    chorale = _midi(tmp_path, [("Bass", 0, False, [(0, 480, 48, 64)]), ("Soprano", 0, False, [(0, 480, 72, 64)])])
    assert song_from_midi(chorale, "bach").label == [3, 0]


def test_loader_crop_transposition_and_padding() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.arranger_data import collate, crop
    from arrietty.training.arranger_runtime import Song

    song = Song(time=list(range(10)), pitch=[0, 1, 126, 127, 60, 60, 60, 60, 60, 60], duration=[1] * 10, velocity=[64] * 10, label=[0, 1, 2, 3] + [0] * 6)
    first = crop(song, 6, None, True)
    assert first["pitch"][:4] == [1, 2, 127, 128] and first["label"][:4] == [1, 2, 3, 4]
    rng = random.Random(3)
    item = crop(song, 20, rng, True)
    assert len(item["pitch"]) == 10 and all(0 <= p <= 127 for p in item["pitch"])
    batch = collate([item, crop(song, 4, None, False)], 20, torch.device("cpu"))
    assert batch["pitch"].shape == (2, 20) and batch["label"][1, 4:].sum() == 0 and batch["pitch"][1, 4:].sum() == 0


def test_the_objective_averages_over_every_position_padding_included() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.arranger import keras_loss
    from arrietty.training.arranger_runtime import build_model

    torch.manual_seed(0)
    model = build_model(4).eval()
    batch = {"time": torch.tensor([[0, 12, 24, 0], [0, 6, 0, 0]]), "pitch": torch.tensor([[61, 65, 68, 0], [40, 44, 0, 0]]),
             "label": torch.tensor([[1, 2, 3, 0], [4, 1, 0, 0]])}
    logits = model(batch["time"], batch["pitch"])
    manual = -torch.log_softmax(logits, -1).gather(-1, batch["label"][..., None]).mean()
    assert torch.allclose(keras_loss(model, batch), manual, atol=1e-6)


def test_gradient_norm_is_preclip_finite_and_zero_limit_does_not_clip() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.arranger import _finite_gradient_norm

    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])
    assert _finite_gradient_norm([parameter], 0.0) == pytest.approx(5.0)
    assert torch.equal(parameter.grad, torch.tensor([3.0, 4.0]))

    parameter.grad = torch.tensor([3.0, 4.0])
    assert _finite_gradient_norm([parameter], 1.0) == pytest.approx(5.0)
    assert float(parameter.grad.norm()) == pytest.approx(1.0)


def test_nonfinite_gradient_is_rejected_before_an_optimizer_step() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.arranger import _finite_gradient_norm

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    parameter.grad = torch.tensor([float("inf")])
    with pytest.raises(RuntimeError, match="non-finite"):
        _finite_gradient_norm([parameter], 1.0)


def test_the_arrangement_keeps_every_note_and_windows_match_one_pass(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    miditoolkit = pytest.importorskip("miditoolkit")
    from arrietty.training.arranger import label_notes
    from arrietty.training.arranger_runtime import TRACKS, Song, build_model, predict, write_arrangement

    song = Song(time=[0, 0, 24, 30], pitch=[40, 64, 67, 71], duration=[48, 24, 12, 6], velocity=[90, 70, 71, 72], label=[-1] * 4,
                drums=[(0, 36, 6, 100)])
    counts = write_arrangement(song, [2, 0, 0, 4], "lmd", tmp_path / "out.mid")
    midi = miditoolkit.MidiFile(str(tmp_path / "out.mid"))
    assert counts == {"Piano": 2, "Guitar": 0, "Bass": 1, "Strings": 0, "Brass": 1}
    programs = {inst.name: inst.program for inst in midi.instruments}
    assert programs == {"Piano": 0, "Bass": 32, "Brass": 61, "Drums": 0} and dict(TRACKS["lmd"])["Brass"] == 61
    notes = sorted((n.start, n.pitch, n.end - n.start, n.velocity) for inst in midi.instruments if not inst.is_drum for n in inst.notes)
    assert notes == sorted(zip(song.time, song.pitch, song.duration, song.velocity))
    torch.manual_seed(0)
    model = build_model(5).eval()
    assert label_notes(model, song, 2000, torch.device("cpu")) == predict(model, song, torch.device("cpu"))
    assert len(label_notes(model, song, 3, torch.device("cpu"))) == 4


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import arranger as backend

    assert backend_attribute("arranger", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is False


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/arranger.py", "src/arrietty/configs/arranger.py", "src/arrietty/assets/arranger.py",
                 "src/arrietty/training/arranger.py", "src/arrietty/training/arranger_data.py", "src/arrietty/training/arranger_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
