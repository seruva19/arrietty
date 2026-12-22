"""Tests for the Magenta RNN backend (Performance RNN, Melody RNN).

Pinned here: the bundle digests and vendored copies; the GeneratorBundle and TensorFlow V1 checkpoint readers (against
files written by hand in the documented formats); the BasicLSTMCell -> nn.LSTM mapping (gate order, forget bias, kernel
split) against a NumPy statement of the cell, for both variable-name generations; the objective's masking, TF1 Adam and
global-norm clipping; and, when note_seq is present, the encodings, the pipeline restatements and event sampling. None of
it needs the bundles or a GPU.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "MagentaRNN"


def test_every_downloaded_bundle_is_pinned() -> None:
    from arrietty.magenta_rnn_assets import BUNDLE_URL, SOURCE_REPO, VARIANT_FILES
    from arrietty.training.magenta_rnn_runtime import SPECS

    assert len(SOURCE_REPO[1]) == 40 and "{name}" in BUNDLE_URL
    assert set(VARIANT_FILES) == set(SPECS)
    for variant, (name, size, sha, md5) in VARIANT_FILES.items():
        assert name == f"{SPECS[variant].bundle_id}.mag" and size > 10_000_000 and len(sha) == 64 and len(md5) == 24


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    for name in ("LICENSE", "magenta/models/shared/events_rnn_graph.py", "magenta/models/performance_rnn/performance_model.py",
                 "magenta/models/melody_rnn/melody_rnn_model.py", "magenta/pipelines/performance_pipeline.py",
                 "magenta/pipelines/melody_pipelines.py"):
        digest = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        assert f"| `{name}` | `{digest}` |" in notice, name


def _config(variant="performance-rnn-dynamics", run_mode="generate", **section):
    from arrietty.config_magenta_rnn import MagentaRNNConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), magenta_rnn=MagentaRNNConfig(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_magenta_rnn import MagentaRNNConfig, validate_magenta_rnn_config

    validate_magenta_rnn_config(_config())
    validate_magenta_rnn_config(_config(variant="melody-rnn-lookback"))
    with pytest.raises(ConfigError, match="variant"):
        validate_magenta_rnn_config(_config(variant="attention_rnn"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_magenta_rnn_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="generate_seconds"):
        validate_magenta_rnn_config(_config(generate_seconds=0.0))
    with pytest.raises(ConfigError, match="temperature"):
        validate_magenta_rnn_config(_config(temperature=0.0))
    with pytest.raises(ConfigError, match="num_outputs"):
        validate_magenta_rnn_config(_config(num_outputs=0))
    with pytest.raises(ConfigError, match="primer_midi"):
        validate_magenta_rnn_config(_config(primer_midi=tmp_path / "missing.mid"))
    parsed = MagentaRNNConfig.from_dict({"augmentation": "false", "primer_midi": "", "generate_seconds": "6"}, base_dir=tmp_path)
    assert parsed.augmentation is False and parsed.primer_midi is None and parsed.generate_seconds == 6.0


# --- the bundle and checkpoint readers ----------------------------------------------------------------------------------


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _block(entries: list[tuple[bytes, bytes]]) -> bytes:
    body = b"".join(_varint(0) + _varint(len(k)) + _varint(len(v)) + k + v for k, v in entries)
    return body + struct.pack("<I", 0) + struct.pack("<I", 1)


def _v1_checkpoint(tensors: dict[str, "object"], split: str | None = None) -> bytes:
    """A TensorFlow V1 tensor-slice checkpoint: key "" -> SavedTensorSlices{meta}, then one SavedSlice per tensor
    (the tensor named `split` is stored as two row slices)."""
    import numpy as np

    def shape(dims):
        return b"".join(_field(2, _varint(1 << 3) + _varint(n)) for n in dims)

    meta = b"".join(_field(1, _field(1, name.encode()) + _field(2, shape(t.shape)) + _varint(3 << 3) + _varint(1))
                    for name, t in sorted(tensors.items()))
    entries = [(b"", _field(1, meta))]
    for name, array in sorted(tensors.items()):
        array = np.asarray(array, np.float32)
        pieces = [((0, array.shape[0]), array)]
        if name == split:
            half = array.shape[0] // 2
            pieces = [((0, half), array[:half]), ((half, array.shape[0] - half), array[half:])]
        for index, ((start, length), part) in enumerate(pieces):
            extent = (_varint(1 << 3) + _varint(start) if start else b"") + _varint(2 << 3) + _varint(length)
            slice_proto = _field(1, extent) + b"".join(_field(1, b"") for _ in array.shape[1:])
            tensor = _varint(1 << 3) + _varint(1) + _field(2, shape(part.shape)) + _field(5, part.astype("<f4").tobytes())
            entries.append((name.encode() + bytes([index]), _field(2, _field(1, name.encode()) + _field(2, slice_proto) + _field(3, tensor))))
    data_block = _block(entries)
    table = bytearray(data_block + b"\x00\x00\x00\x00\x00")
    index_offset = len(table)
    index_block = _block([(entries[-1][0], _varint(0) + _varint(len(data_block)))])
    table += index_block + b"\x00\x00\x00\x00\x00"
    footer = _varint(0) + _varint(0) + _varint(index_offset) + _varint(len(index_block))
    table += footer + b"\x00" * (40 - len(footer)) + struct.pack("<Q", 0xDB4775248B80FB57)
    return bytes(table)


def test_v1_checkpoint_reader_round_trips_including_split_slices() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.magenta_rnn_runtime import read_v1_checkpoint

    rng = np.random.default_rng(0)
    tensors = {"fully_connected/weights": rng.standard_normal((6, 4)).astype(np.float32),
               "fully_connected/biases": rng.standard_normal(4).astype(np.float32)}
    loaded = read_v1_checkpoint(_v1_checkpoint(tensors, split="fully_connected/weights"))
    assert set(loaded) == set(tensors) and all(np.array_equal(loaded[k], tensors[k]) for k in tensors)


def test_generator_bundle_is_parsed() -> None:
    from arrietty.training.magenta_rnn_runtime import parse_bundle

    data = (_field(1, _field(1, b"basic_rnn") + _field(2, b"Melody RNN with one-hot encoding.")) + _field(2, b"CKPT")
            + _field(3, b"META-GRAPH") + _field(4, _field(1, b"A one-hot encoded melody LSTM")))
    bundle = parse_bundle(data)
    assert bundle["id"] == "basic_rnn" and bundle["checkpoint_files"] == [b"CKPT"] and bundle["metagraph_bytes"] == 10
    assert bundle["description"].startswith("Melody RNN") and bundle["bundle_description"].startswith("A one-hot")


# --- the model ----------------------------------------------------------------------------------------------------------


def _small_spec(names="modern", encoding="one_hot"):
    from arrietty.training.magenta_rnn_runtime import VariantSpec

    return VariantSpec("test", "test", "performance", encoding, 5, 5, (4, 3), names, 1.0, 3.0, 2)


def _tf_weights(spec, rng):
    import numpy as np

    from arrietty.training.magenta_rnn_runtime import _variable_names

    weights, size = {}, spec.input_size
    for layer, units in enumerate(spec.layers):
        kernel, bias = _variable_names(spec, layer)
        weights[kernel] = rng.standard_normal((size + units, 4 * units)).astype(np.float32) * 0.5
        weights[bias] = rng.standard_normal(4 * units).astype(np.float32) * 0.5
        size = units
    weights["fully_connected/weights"] = rng.standard_normal((size, spec.num_classes)).astype(np.float32)
    weights["fully_connected/biases"] = rng.standard_normal(spec.num_classes).astype(np.float32)
    weights["global_step"] = np.zeros((), np.float32)
    return weights


def _numpy_basic_lstm(spec, weights, inputs):
    """BasicLSTMCell stack + tf_slim linear, statement from `rnn_cell_impl.BasicLSTMCell.call`."""
    import numpy as np

    from arrietty.training.magenta_rnn_runtime import _variable_names

    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    x = inputs
    for layer, units in enumerate(spec.layers):
        kernel, bias = (weights[n] for n in _variable_names(spec, layer))
        h, c, out = np.zeros(units), np.zeros(units), []
        for t in range(x.shape[0]):
            i, j, f, o = np.split(np.concatenate([x[t], h]) @ kernel + bias, 4)
            c = c * sig(f + 1.0) + sig(i) * np.tanh(j)
            h = np.tanh(c) * sig(o)
            out.append(h)
        x = np.stack(out)
    return x @ weights["fully_connected/weights"] + weights["fully_connected/biases"]


@pytest.mark.parametrize("names", ["modern", "legacy"])
def test_basic_lstm_weights_map_onto_the_torch_model_gate_for_gate(names: str) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.magenta_rnn_runtime import build_model, load_state, tf_to_torch

    spec = _small_spec(names)
    rng = np.random.default_rng(1)
    weights = _tf_weights(spec, rng)
    model = build_model(spec).eval()
    load_state(model, tf_to_torch(spec, weights))
    inputs = rng.standard_normal((7, spec.input_size)).astype(np.float32)
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(inputs)[None])
        stepped, state = model(torch.from_numpy(inputs[:3])[None])
        rest, _ = model(torch.from_numpy(inputs[3:])[None], state)
    expected = _numpy_basic_lstm(spec, weights, inputs)
    assert np.allclose(logits[0].numpy(), expected, atol=1e-5)
    assert np.allclose(torch.cat([stepped, rest], 1)[0].numpy(), expected, atol=1e-5)
    assert not model.lstms[0].bias_hh_l0.requires_grad
    with pytest.raises(KeyError, match="unmapped"):
        tf_to_torch(spec, {**weights, "RNN/extra/Matrix": np.zeros(2, np.float32)})


def test_objective_averages_unpadded_positions_and_padding_does_not_leak() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.magenta_rnn_data import Example, collate
    from arrietty.training.magenta_rnn_runtime import build_model, masked_cross_entropy

    spec = _small_spec()
    torch.manual_seed(0)
    model = build_model(spec).eval()
    long = Example(np.array([0, 1, 2, 3, 4, 0]), np.array([1, 2, 3, 4, 0, 1]), "a")
    short = Example(np.array([4, 3]), np.array([3, 2]), "b")
    inputs, labels, lengths = collate([long, short], spec, "cpu")
    assert inputs.shape == (2, 6, 5) and float(inputs[1, 2:].abs().sum()) == 0.0
    with torch.no_grad():
        logits, _ = model(inputs)
        loss, mask = masked_cross_entropy(logits, labels, lengths)
        alone, _ = model(inputs[1:, :2])
    per = torch.nn.functional.cross_entropy(logits[0], labels[0], reduction="none").tolist() + \
        torch.nn.functional.cross_entropy(logits[1, :2], labels[1, :2], reduction="none").tolist()
    assert int(mask.sum()) == 8 and float(loss) == pytest.approx(sum(per) / 8, rel=1e-6)
    assert torch.allclose(alone, logits[1:, :2], atol=1e-6)


def test_windows_cpu_forward_temporarily_disables_mkldnn_and_restores_it(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import arrietty.training.magenta_rnn_runtime as runtime

    model = runtime.build_model(_small_spec()).eval()
    calls = []
    original_flags = torch.backends.mkldnn.flags

    def recording_flags(*, enabled=False, deterministic=False):
        calls.append(enabled)
        return original_flags(enabled=enabled, deterministic=deterministic)

    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(torch.backends.mkldnn, "flags", recording_flags)
    previous = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = True
    try:
        with torch.no_grad():
            logits, _ = model(torch.zeros(1, 3, model.spec.input_size))
        assert logits.shape == (1, 3, model.spec.num_classes)
        assert calls == [False]
        assert torch.backends.mkldnn.enabled is True
    finally:
        torch.backends.mkldnn.enabled = previous


def test_tf_adam_and_global_norm_clipping() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.magenta_rnn_runtime import TFAdam, clip_by_global_norm

    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    q = torch.nn.Parameter(torch.tensor([0.5]))
    p.grad, q.grad = torch.tensor([3.0, 0.0]), torch.tensor([4.0])
    assert clip_by_global_norm([p, q], 1.0) == pytest.approx(5.0)
    assert p.grad.tolist() == pytest.approx([0.6, 0.0]) and q.grad.tolist() == pytest.approx([0.8])
    assert clip_by_global_norm([p, q], 3.0) == pytest.approx(1.0) and q.grad.tolist() == pytest.approx([0.8])
    optimizer = TFAdam([p])
    optimizer.step(0.1)  # first step moves each coordinate by lr * g / (|g| + eps * sqrt(1 - b2)) ~ lr
    assert p.tolist() == pytest.approx([0.9, -2.0], abs=1e-6)


# --- encodings, pipelines, sampling (note_seq) --------------------------------------------------------------------------


def _performance_sequence():
    import note_seq

    sequence = note_seq.NoteSequence()
    sequence.tempos.add(qpm=120)
    for i, pitch in enumerate([60, 64, 67, 72] * 6):
        sequence.notes.add(pitch=pitch, velocity=40 + 3 * i, start_time=i * 0.25, end_time=i * 0.25 + 0.5, program=0)
    sequence.total_time = 6.5
    return sequence


def test_performance_pipeline_and_one_hot_indices() -> None:
    np = pytest.importorskip("numpy")
    note_seq = pytest.importorskip("note_seq")
    from arrietty.training.magenta_rnn_data import encoder_decoder, examples_from_sequence, performance_event_lists
    from arrietty.training.magenta_rnn_runtime import SPECS

    spec = SPECS["performance-rnn-dynamics"]
    codec = encoder_decoder(spec)
    assert codec.input_size == spec.input_size == 388 and codec.num_classes == 388
    assert encoder_decoder(SPECS["performance-rnn"]).num_classes == 356
    plain = performance_event_lists(_performance_sequence(), spec, augment=False)
    assert len(plain) == 1 and 32 <= len(plain[0]) <= 512
    assert len(performance_event_lists(_performance_sequence(), spec, augment=True)) == 35
    example = examples_from_sequence(_performance_sequence(), spec, augment=False)[0]
    inputs, labels = codec.encode(plain[0])
    assert np.array_equal(np.asarray(inputs).argmax(-1), example.inputs) and list(labels) == example.labels.tolist()
    two_programs = _performance_sequence()
    two_programs.notes[0].program = 5
    assert performance_event_lists(two_programs, spec, augment=False) == []
    high = _performance_sequence()
    high.notes[0].pitch = 126
    assert len(performance_event_lists(high, spec, augment=True)) == 5 * 5  # +2 and +3 push 126 past 127: dropped
    del note_seq


def test_melody_pipeline_squash_and_lookback_encoding() -> None:
    np = pytest.importorskip("numpy")
    note_seq = pytest.importorskip("note_seq")
    from arrietty.training.magenta_rnn_data import MAX_NOTE, MIN_NOTE, encoder_decoder, examples_from_sequence, melody_event_lists
    from arrietty.training.magenta_rnn_runtime import SPECS

    sequence = note_seq.NoteSequence()
    sequence.tempos.add(qpm=120)
    sequence.time_signatures.add(numerator=4, denominator=4)
    pitches = [72, 74, 76, 77, 79, 81, 83, 84]
    for i in range(64):
        sequence.notes.add(pitch=pitches[i % 8] + 12, velocity=80, start_time=i * 0.25, end_time=i * 0.25 + 0.25)
    sequence.total_time = 16.0
    melodies = melody_event_lists(sequence)
    assert len(melodies) == 1 and len(melodies[0]) == 128
    notes = [e for e in melodies[0] if e >= 0]
    assert notes and MIN_NOTE <= min(notes) and max(notes) < MAX_NOTE
    lookback = SPECS["melody-rnn-lookback"]
    codec = encoder_decoder(lookback)
    assert codec.input_size == 121 and codec.num_classes == 40
    example = examples_from_sequence(sequence, lookback, augment=True)[0]
    assert example.inputs.shape == (127, 121) and example.labels.max() < 40
    basic = examples_from_sequence(sequence, SPECS["melody-rnn-basic"], augment=True)[0]
    assert basic.inputs.shape == (127,) and basic.labels.max() < 38
    chord = note_seq.NoteSequence()
    chord.CopyFrom(sequence)
    chord.notes.add(pitch=60, velocity=80, start_time=0.0, end_time=0.25)
    assert melody_event_lists(chord) == []  # simultaneous onsets: upstream's training extractor skips the track
    del np


def test_event_sampling_extends_to_the_requested_length() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    note_seq = pytest.importorskip("note_seq")
    from arrietty.training.magenta_rnn import generate_melody, generate_performance
    from arrietty.training.magenta_rnn_runtime import SPECS, build_model

    torch.manual_seed(0)
    perf = build_model(SPECS["performance-rnn"]).eval()
    primer = note_seq.trim_note_sequence(_performance_sequence(), 0.0, 1.0)
    sequence, kept = generate_performance(perf, primer, 1.0, 0.5, 1.0, np.random.RandomState(0), "cpu")
    assert sequence.total_time == pytest.approx(1.5) and len(kept.notes) >= 3
    assert sorted((round(n.start_time, 2), n.pitch) for n in sequence.notes if n.start_time < 1.0) == \
        sorted((round(n.start_time, 2), n.pitch) for n in kept.notes)
    mel = build_model(SPECS["melody-rnn-lookback"]).eval()
    sequence, kept = generate_melody(mel, None, 0.0, 2.0, 1.0, np.random.RandomState(0), "cpu")
    assert sequence.total_time <= kept.total_time + 2.0 + 1e-6 and all(0 <= n.pitch <= 127 for n in sequence.notes)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import magenta_rnn as backend

    assert backend_attribute("magenta_rnn", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is False and backend.RUNTIME_FLAGS["unsupported"] == {"precision"}


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/magenta_rnn.py", "src/arrietty/configs/magenta_rnn.py", "src/arrietty/assets/magenta_rnn.py",
                 "src/arrietty/training/magenta_rnn.py", "src/arrietty/training/magenta_rnn_data.py",
                 "src/arrietty/training/magenta_rnn_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
    assert math.isfinite(1.0)
