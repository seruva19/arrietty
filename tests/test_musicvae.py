"""Tests for the MusicVAE / GrooVAE backend.

Pinned here: the archive digests and vendored copies; the TensorFlow tensor-bundle reader (against a bundle written by
hand in the documented format); the LSTMBlockCell -> nn.LSTM mapping (gate order, forget bias, kernel split) against a
NumPy statement of the cell; the decoder's initial-state split; padding in the bidirectional encoder; the losses, KL,
schedules, TF1 Adam and clipping rules; the converters' event codes and groove decoding (when note_seq is present). None of
it needs the checkpoints or a GPU.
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
VENDOR = ROOT / "vendor" / "MusicVAE"


def test_every_downloaded_archive_is_pinned() -> None:
    from arrietty.musicvae_assets import SOURCE_REPO, VARIANT_FILES

    assert len(SOURCE_REPO[1]) == 40
    assert set(VARIANT_FILES) == {"musicvae-cat-mel-2bar-big", "groovae-2bar-humanize"}
    for archive, size, sha, md5, prefix in VARIANT_FILES.values():
        assert archive.endswith(".tar") and size > 10_000_000 and len(sha) == 64 and len(md5) == 24 and ".ckpt" in prefix


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    for name in ("LICENSE", "magenta/models/music_vae/lstm_models.py", "magenta/models/music_vae/base_model.py",
                 "magenta/models/music_vae/configs.py", "magenta/models/music_vae/data.py", "magenta/contrib/rnn.py"):
        digest = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        assert f"| `{name}` | `{digest}` |" in notice, name


def _config(variant="musicvae-cat-mel-2bar-big", run_mode="generate", **section):
    from arrietty.config_musicvae import MusicVAEConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), musicvae=MusicVAEConfig(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_musicvae import MusicVAEConfig, validate_musicvae_config

    validate_musicvae_config(_config())
    with pytest.raises(ConfigError, match="variant"):
        validate_musicvae_config(_config(variant="hierdec-trio_16bar"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_musicvae_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="input_midi"):
        validate_musicvae_config(_config(mode="reconstruct"))
    with pytest.raises(ConfigError, match="mode"):
        validate_musicvae_config(_config(mode="continue"))
    with pytest.raises(ConfigError, match="schedule_start_step"):
        validate_musicvae_config(_config(schedule_start_step=-2))
    with pytest.raises(ConfigError, match="dropout_placement"):
        validate_musicvae_config(_config(dropout_placement="cudnn"))
    parsed = MusicVAEConfig.from_dict({"transpose_augmentation": "false", "input_midi": "", "mode": "Interpolate"}, base_dir=tmp_path)
    assert parsed.transpose_augmentation is False and parsed.input_midi is None and parsed.mode == "interpolate"
    assert parsed.schedule_start_step == -1


# --- the checkpoint reader ----------------------------------------------------------------------------------------------


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _block(entries: list[tuple[bytes, bytes]]) -> bytes:
    body = b"".join(_varint(0) + _varint(len(k)) + _varint(len(v)) + k + v for k, v in entries)
    return body + struct.pack("<I", 0) + struct.pack("<I", 1)


def _write_bundle(prefix: Path, tensors: dict[str, "object"]) -> None:
    import numpy as np

    data, entries = bytearray(), [(b"", b"\x08\x01")]
    for name in sorted(tensors):
        array = np.asarray(tensors[name])  # not ascontiguousarray: it turns a scalar into shape (1,)
        dtype = {np.dtype("float32"): 1, np.dtype("int64"): 9}[array.dtype]
        dims = b"".join(b"\x12" + _varint(len(d)) + d for d in (b"\x08" + _varint(n) for n in array.shape))
        entry = b"\x08" + _varint(dtype) + b"\x12" + _varint(len(dims)) + dims + b"\x20" + _varint(len(data)) + b"\x28" + _varint(array.nbytes)
        entries.append((name.encode(), entry))
        data += array.tobytes()
    Path(f"{prefix}.data-00000-of-00001").write_bytes(bytes(data))
    data_block = _block(entries)
    index = bytearray(data_block + b"\x00\x00\x00\x00\x00")
    index_offset = len(index)
    index_block = _block([(entries[-1][0], _varint(0) + _varint(len(data_block)))])
    index += index_block + b"\x00\x00\x00\x00\x00"
    footer = _varint(0) + _varint(0) + _varint(index_offset) + _varint(len(index_block))
    index += footer + b"\x00" * (40 - len(footer)) + struct.pack("<Q", 0xDB4775248B80FB57)
    Path(f"{prefix}.index").write_bytes(bytes(index))


def test_tensor_bundle_reader_round_trips(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.musicvae_runtime import read_checkpoint, read_checkpoint_index

    rng = np.random.default_rng(0)
    tensors = {"decoder/output_projection/kernel": rng.standard_normal((5, 3)).astype(np.float32),
               "encoder/mu/bias": rng.standard_normal(4).astype(np.float32), "global_step": np.array(3061, dtype=np.int64),
               "encoder/mu/bias/Adam": np.zeros(4, np.float32)}
    _write_bundle(tmp_path / "model.ckpt", tensors)
    index = read_checkpoint_index(tmp_path / "model.ckpt")
    assert index["decoder/output_projection/kernel"]["shape"] == [5, 3]
    loaded = read_checkpoint(tmp_path / "model.ckpt", lambda n: "Adam" not in n)
    assert set(loaded) == {"decoder/output_projection/kernel", "encoder/mu/bias", "global_step"}
    assert all(np.array_equal(loaded[k], tensors[k]) for k in loaded) and int(loaded["global_step"]) == 3061


# --- the model ----------------------------------------------------------------------------------------------------------


def _small_spec(kind="melody", **overrides):
    from arrietty.training.musicvae_runtime import VariantSpec

    depth = 6 if kind == "melody" else 9
    return VariantSpec("test", kind, depth, (5,), (4, 3), 2, **overrides)


def _tf_weights(spec, rng):
    """Random weights under upstream's variable names and shapes."""
    import numpy as np

    w = {}
    size = spec.depth
    for layer, units in enumerate(spec.enc_rnn_size):
        for direction in ("fw", "bw"):
            base = f"encoder/cell_{layer}/bidirectional_rnn/{direction}/multi_rnn_cell/cell_0/lstm_cell/"
            w[base + "kernel"] = rng.standard_normal((size + units, 4 * units)) * 0.5
            w[base + "bias"] = rng.standard_normal(4 * units) * 0.5
        size = 2 * units
    for name, shape in (("encoder/mu", (size, spec.z_size)), ("encoder/sigma", (size, spec.z_size)),
                        ("decoder/z_to_initial_state", (spec.z_size, 2 * sum(spec.dec_rnn_size))),
                        ("decoder/output_projection", (spec.dec_rnn_size[-1], spec.depth))):
        w[name + "/kernel"] = rng.standard_normal(shape) * 0.5
        w[name + "/bias"] = rng.standard_normal(shape[1]) * 0.5
    size = spec.depth + spec.z_size
    for layer, units in enumerate(spec.dec_rnn_size):
        w[f"decoder/multi_rnn_cell/cell_{layer}/lstm_cell/kernel"] = rng.standard_normal((size + units, 4 * units)) * 0.5
        w[f"decoder/multi_rnn_cell/cell_{layer}/lstm_cell/bias"] = rng.standard_normal(4 * units) * 0.5
        size = units
    w["decoder/opaque_kernel"] = np.zeros(7)
    w["global_step"] = np.array(5)
    return {k: np.asarray(v, dtype=np.float32 if k != "global_step" else np.int64) for k, v in w.items()}


def _block_cell(x, kernel, bias, c, h):
    """magenta.contrib.rnn.LSTMBlockCell: [i, j, f, o] = concat(x, h) K + b; f += 1."""
    import numpy as np

    sigmoid = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    i, j, f, o = np.split(np.concatenate([x, h], -1) @ kernel + bias, 4, axis=-1)
    c = sigmoid(f + 1.0) * c + sigmoid(i) * np.tanh(j)
    return c, sigmoid(o) * np.tanh(c)


def test_tensorflow_weights_map_gate_for_gate_and_the_state_splits_c_then_h() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae_runtime import build_model, load_state, model_variable, tf_to_torch

    spec = _small_spec()
    weights = _tf_weights(spec, np.random.default_rng(1))
    model = build_model(spec).eval()
    load_state(model, tf_to_torch(spec, weights))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == sum(v.size for k, v in weights.items() if model_variable(k))
    z = np.array([[0.3, -0.7]], np.float32)
    targets = np.eye(spec.depth, dtype=np.float32)[[1, 3, 0, 5]][None]
    # the NumPy statement of the decoder under teacher forcing
    flat = np.tanh(z @ weights["decoder/z_to_initial_state/kernel"] + weights["decoder/z_to_initial_state/bias"])
    states = [(flat[:, 0:4], flat[:, 4:8]), (flat[:, 8:11], flat[:, 11:14])]  # (c, h) per layer
    prev = np.zeros((1, spec.depth), np.float32)
    expected = []
    for t in range(targets.shape[1]):
        x = np.concatenate([prev, z], -1)
        new = []
        for layer, (c, h) in enumerate(states):
            c, h = _block_cell(x, weights[f"decoder/multi_rnn_cell/cell_{layer}/lstm_cell/kernel"],
                               weights[f"decoder/multi_rnn_cell/cell_{layer}/lstm_cell/bias"], c, h)
            new.append((c, h))
            x = h
        states = new
        expected.append(x @ weights["decoder/output_projection/kernel"] + weights["decoder/output_projection/bias"])
        prev = targets[:, t]
    with torch.no_grad():
        logits = model.teacher_forced(torch.from_numpy(targets), torch.from_numpy(z))
    assert np.allclose(logits[0].numpy(), np.concatenate(expected), atol=1e-5)
    # the encoder: final forward h after the sequence, final backward h after reading it reversed
    x = targets[0]
    kf, bf = weights["encoder/cell_0/bidirectional_rnn/fw/multi_rnn_cell/cell_0/lstm_cell/kernel"], weights["encoder/cell_0/bidirectional_rnn/fw/multi_rnn_cell/cell_0/lstm_cell/bias"]
    kb, bb = weights["encoder/cell_0/bidirectional_rnn/bw/multi_rnn_cell/cell_0/lstm_cell/kernel"], weights["encoder/cell_0/bidirectional_rnn/bw/multi_rnn_cell/cell_0/lstm_cell/bias"]
    c = h = np.zeros((1, 5), np.float32)
    for step in x:
        c, h = _block_cell(step[None], kf, bf, c, h)
    c2 = h2 = np.zeros((1, 5), np.float32)
    for step in x[::-1]:
        c2, h2 = _block_cell(step[None], kb, bb, c2, h2)
    embedding = np.concatenate([h, h2], -1)
    with torch.no_grad():
        mu, sigma = model.encode(torch.from_numpy(targets))
    assert np.allclose(mu.numpy(), embedding @ weights["encoder/mu/kernel"] + weights["encoder/mu/bias"], atol=1e-5)
    assert np.allclose(sigma.numpy(), np.log1p(np.exp(embedding @ weights["encoder/sigma/kernel"] + weights["encoder/sigma/bias"])), atol=1e-5)
    with pytest.raises(KeyError, match="unmapped"):
        tf_to_torch(spec, {**weights, "decoder/extra/kernel": np.zeros(2, np.float32)})


def test_a_padded_row_encodes_like_the_unpadded_sequence() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae_runtime import build_model

    torch.manual_seed(0)
    model = build_model(_small_spec()).eval()
    seq = torch.nn.functional.one_hot(torch.tensor([[2, 3, 1, 4, 0]]), 6).float()
    padded = torch.cat([seq, torch.zeros(1, 3, 6)], dim=1)
    batch = torch.cat([padded, torch.nn.functional.one_hot(torch.tensor([[5, 5, 1, 0, 2, 3, 4, 1]]), 6).float()])
    with torch.no_grad():
        alone = model.encode(seq)
        together = model.encode(batch, torch.tensor([5, 8]))
    assert torch.allclose(alone[0][0], together[0][0], atol=1e-5) and torch.allclose(alone[1][0], together[1][0], atol=1e-5)


def test_losses_kl_and_schedules_follow_upstream() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae_runtime import SPECS, kl_beta, kl_divergence, learning_rate, sampling_probability, step_losses

    torch.manual_seed(0)
    groove = _small_spec("groove")
    logits, targets = torch.randn(2, 4, 9), torch.rand(2, 4, 9)
    targets[..., :3] = (targets[..., :3] > 0.5).float()
    p = torch.sigmoid(logits[..., :3])
    expected = (-(targets[..., :3] * torch.log(p + 1e-7) + (1 - targets[..., :3]) * torch.log(1 - p + 1e-7)).sum(-1)
                + ((torch.sigmoid(logits[..., 3:6]) - targets[..., 3:6]) ** 2).sum(-1) + ((torch.tanh(logits[..., 6:]) - targets[..., 6:]) ** 2).sum(-1))
    assert torch.allclose(step_losses(groove, logits, targets), expected, atol=1e-6)
    melody = _small_spec()
    one_hot = torch.nn.functional.one_hot(torch.tensor([[1, 2, 0]]), 6).float()
    mel_logits = torch.randn(1, 3, 6)
    assert torch.allclose(step_losses(melody, mel_logits, one_hot), -(torch.log_softmax(mel_logits, -1) * one_hot).sum(-1), atol=1e-6)
    mu, sigma = torch.randn(3, 5), torch.rand(3, 5) + 0.1
    reference = torch.distributions.kl_divergence(torch.distributions.Normal(mu, sigma), torch.distributions.Normal(0.0, 1.0)).sum(-1)
    assert torch.allclose(kl_divergence(mu, sigma), reference, atol=1e-5)
    mel, gro = SPECS["musicvae-cat-mel-2bar-big"], SPECS["groovae-2bar-humanize"]
    assert sampling_probability(mel, 0, True) == pytest.approx(1 - 1000 / 1001)
    assert sampling_probability(mel, 200_000, True) == pytest.approx(1.0) and sampling_probability(mel, 5, False) == 1.0
    assert sampling_probability(gro, 10, True) == 0.0 and sampling_probability(gro, 10, False) == 0.0
    assert kl_beta(gro, 0) == 0.0 and kl_beta(gro, 1) == pytest.approx(0.2)
    assert kl_beta(mel, 200_000) == pytest.approx(0.5 * (1 - 0.99999 ** 200_000))
    assert learning_rate(mel, 1e-3, 0) == pytest.approx(1e-3) and learning_rate(mel, 1e-3, 200_000) == pytest.approx(1e-5, rel=1e-3)
    assert (mel.enc_rnn_size, mel.dec_rnn_size, mel.z_size, mel.depth) == ((2048,), (2048, 2048, 2048), 512, 90)
    assert (gro.enc_rnn_size, gro.dec_rnn_size, gro.z_size, gro.depth, gro.free_bits, gro.dropout_keep_prob) == ((512,), (256, 256), 256, 27, 48.0, 0.3)


def test_tf_adam_and_the_clipping_rules() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae_runtime import TFAdam, clip_gradients

    param = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    param.grad = torch.tensor([0.5, 0.1])
    optimizer = TFAdam([param])
    optimizer.step(0.01)
    m, v = 0.1 * param.grad, 0.001 * param.grad ** 2
    lr_t = 0.01 * math.sqrt(1 - 0.999) / (1 - 0.9)
    assert torch.allclose(param.detach(), torch.tensor([1.0, -2.0]) - lr_t * m / (v.sqrt() + 1e-8))
    spec = _small_spec()
    param.grad = torch.tensor([3.0, 4.0])
    assert clip_gradients([param], spec) == pytest.approx(5.0) and torch.allclose(param.grad, torch.tensor([0.6, 0.8]))
    param.grad = torch.tensor([30_000.0, 0.0])
    clip_gradients([param], spec)
    assert float(param.grad.abs().sum()) == 0.0


def test_dropout_placements() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae_runtime import SPECS, build_model

    torch.manual_seed(0)
    targets = torch.nn.functional.one_hot(torch.tensor([[1, 2, 3, 0], [5, 4, 1, 1]]), 9).float()
    z = torch.randn(2, 2)
    release = build_model(_small_spec("groove", dropout_keep_prob=0.3, dropout_placement="between_decoder_layers"))
    code = build_model(_small_spec("groove", dropout_keep_prob=0.3))
    code.load_state_dict(release.state_dict())
    release.train()
    code.train()
    # the cuDNN placement leaves the encoder deterministic in training; the pinned code's does not
    assert torch.equal(release.encode(targets)[0], release.encode(targets)[0])
    assert not torch.equal(code.encode(targets)[0], code.encode(targets)[0])
    release.eval()
    code.eval()
    with torch.no_grad():
        assert torch.allclose(release.teacher_forced(targets, z), code.teacher_forced(targets, z))
    assert SPECS["groovae-2bar-humanize"].dropout_placement == "between_decoder_layers"


def test_scheduled_sampling_at_probability_zero_is_teacher_forcing() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae_runtime import build_model

    torch.manual_seed(0)
    model = build_model(_small_spec()).eval()
    targets = torch.nn.functional.one_hot(torch.tensor([[1, 2, 3, 0], [5, 4, 1, 1]]), 6).float()
    z = torch.randn(2, 2)
    with torch.no_grad():
        stepped = model.scheduled(targets, z, 1e-12)
        assert torch.allclose(stepped, model.teacher_forced(targets, z), atol=1e-5)
        samples, logits = model.decode(z, 4, temperature=0.0)
    assert samples.shape == (2, 4, 6) and torch.equal(samples.argmax(-1), logits.argmax(-1))


def test_slerp_endpoints_are_the_inputs() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.musicvae import slerp

    a, b = np.array([1.0, 0.0, 2.0]), np.array([0.5, 1.5, -1.0])
    assert np.allclose(slerp(a, b, 0.0), a) and np.allclose(slerp(a, b, 1.0), b)


@pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_slerp_equal_and_near_parallel_vectors_are_finite(t: float) -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.musicvae import slerp

    equal = np.array([3.0, -4.0], dtype=np.float32)
    equal_result = slerp(equal, equal, t)
    assert np.isfinite(equal_result).all()
    assert np.array_equal(equal_result, equal)

    start = np.array([1.0, 0.0], dtype=np.float32)
    near_parallel = np.array([1.0, 5e-8], dtype=np.float32)
    result = slerp(start, near_parallel, t)
    expected = (1.0 - t) * start + t * near_parallel
    assert np.isfinite(result).all()
    assert np.allclose(result, expected, atol=1e-7)


@pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_slerp_zero_vectors_use_finite_linear_fallback(t: float) -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.musicvae import slerp

    zero = np.zeros(2, dtype=np.float32)
    other = np.array([2.0, -4.0], dtype=np.float32)
    one_zero = slerp(zero, other, t)
    both_zero = slerp(zero, zero, t)

    assert np.isfinite(one_zero).all()
    assert np.allclose(one_zero, t * other)
    assert np.array_equal(both_zero, zero)


@pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_slerp_antiparallel_vectors_are_finite(t: float) -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.musicvae import slerp

    start = np.array([1.0, 0.0], dtype=np.float32)
    end = np.array([-1.0, 0.0], dtype=np.float32)
    result = slerp(start, end, t)

    assert np.isfinite(result).all()
    assert np.allclose(result, (1.0 - t) * start + t * end)


def test_slerp_non_degenerate_pair_matches_spherical_arc() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.musicvae import slerp

    start = np.array([1.0, 0.0], dtype=np.float32)
    end = np.array([0.0, 1.0], dtype=np.float32)
    for t in (0.25, 0.5, 0.75):
        expected = np.array([math.cos(math.pi * t / 2), math.sin(math.pi * t / 2)])
        assert np.allclose(slerp(start, end, t), expected, rtol=1e-6, atol=1e-7)


def test_windows_cpu_runtime_scopes_mkldnn_lstm_path(monkeypatch) -> None:
    import sys

    torch = pytest.importorskip("torch")
    from arrietty.training.musicvae import _runtime_context

    original = torch.backends.mkldnn.enabled
    try:
        torch.backends.mkldnn.enabled = True
        with _runtime_context(SimpleNamespace(type="cuda")):
            assert torch.backends.mkldnn.enabled
        monkeypatch.setattr(sys, "platform", "linux")
        with _runtime_context(SimpleNamespace(type="cpu")):
            assert torch.backends.mkldnn.enabled
        monkeypatch.setattr(sys, "platform", "win32")
        with _runtime_context(SimpleNamespace(type="cpu")):
            assert not torch.backends.mkldnn.enabled
        assert torch.backends.mkldnn.enabled
    finally:
        torch.backends.mkldnn.enabled = original


def test_melody_events_and_groove_decoding(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("note_seq")
    from arrietty.training.musicvae_data import (MELODY_DEPTH, _decode_melody_event, _encode_melody_event, groove_from_tensors,
                                                 groove_tensors, melody_from_tensors, melody_tensors)

    assert MELODY_DEPTH == 90 and [_encode_melody_event(e) for e in (-2, -1, 21, 108)] == [0, 1, 2, 89]
    assert all(_decode_melody_event(_encode_melody_event(e)) == e for e in (-2, -1, 21, 60, 108))
    import note_seq

    melody = note_seq.NoteSequence()
    melody.tempos.add(qpm=120)
    for i, pitch in enumerate([60, 62, 64, 65, 67, 69, 71, 72]):
        melody.notes.add(pitch=pitch, velocity=90, start_time=i * 0.5, end_time=i * 0.5 + 0.5, program=0)
    melody.total_time = 4.0
    tensors = melody_tensors(melody)
    assert len(tensors) == 1 and tensors[0].shape == (32, 90) and tensors[0][0, 60 - 21 + 2]
    decoded = melody_from_tensors([tensors[0].astype(np.float32)])[0]
    assert [n.pitch for n in decoded.notes] == [60, 62, 64, 65, 67, 69, 71, 72] and decoded.notes[0].velocity == 80

    drums = note_seq.NoteSequence()
    drums.tempos.add(qpm=120)
    drums.notes.add(pitch=36, velocity=127, start_time=0.0, end_time=0.1, is_drum=True, instrument=9)
    drums.notes.add(pitch=38, velocity=64, start_time=0.25 - 0.0625, end_time=0.35, is_drum=True, instrument=9)  # half a step early
    drums.notes.add(pitch=42, velocity=50, start_time=3.875, end_time=3.9, is_drum=True, instrument=9)
    drums.total_time = 4.0
    inputs, targets, skipped = groove_tensors(drums, inferring=True)
    assert skipped == 0 and len(targets) == 1 and targets[0].shape == (32, 27)
    assert targets[0][0, 0] == 1 and targets[0][0, 9] == pytest.approx(1.0) and targets[0][2, 1] == 1
    assert targets[0][2, 19] == pytest.approx(1.0)  # offset = (quantised - true) / step * 2 = 0.5 * 2
    assert inputs[0][:, 9:].sum() == 0 and (inputs[0][:, :9] == targets[0][:, :9]).all()
    back = groove_from_tensors([targets[0]])[0]
    assert sorted((n.pitch, n.velocity) for n in back.notes) == [(36, 127), (38, 64), (42, 50)]
    snare = next(n for n in back.notes if n.pitch == 38)
    assert snare.start_time == pytest.approx(0.1875)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import musicvae as backend

    assert backend_attribute("musicvae", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is False and backend.RUNTIME_FLAGS["unsupported"] == {"precision"}


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/musicvae.py", "src/arrietty/configs/musicvae.py", "src/arrietty/assets/musicvae.py",
                 "src/arrietty/training/musicvae.py", "src/arrietty/training/musicvae_data.py", "src/arrietty/training/musicvae_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
