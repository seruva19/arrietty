"""Tests for the MIDI-DDSP backend (magenta/midi-ddsp restated in PyTorch).

Pinned here without the checkpoints: the release archive and every member's size and digest, the vendored upstream
copies; the Keras -> PyTorch mapping (GRU gate order, LSTM bias, dilated convolutions, Normalize shapes) with a strict
load; MIDI-DDSP's own conventions that differ from obvious defaults (whole-sequence Normalize, onset note regions and
their pooled controls, the vibrato bin frequencies, f0 bins, top-p filtering, TF 'same' padding and average pooling);
note sequences and their frames, URMP records read without TensorFlow, per-note Expression Generator features.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "MIDIDDSP"


def test_release_archive_and_members_are_pinned() -> None:
    from arrietty.midi_ddsp_assets import ARCHIVE_PIN, ARCHIVE_URL, CODE, MEMBERS, WEIGHTS_COMMIT

    assert len(CODE[1]) == 40 and len(WEIGHTS_COMMIT) == 40 and WEIGHTS_COMMIT in ARCHIVE_URL
    assert ARCHIVE_PIN == (48_429_473, "46bae44c16c3399c24f8f0ba2557fc0432bc12aa23088606d465b22fec2cd05e")
    assert set(MEMBERS) == {f"{g}/{f}" for g, s in (("synthesis_generator", 50000), ("expression_generator", 5000))
                            for f in (f"{s}.index", f"{s}.data-00000-of-00001", "train.log")}
    assert all(size > 1000 and len(sha) == 64 for size, sha in MEMBERS.values())


def test_release_identity_binds_converted_files_and_provenance(tmp_path: Path) -> None:
    import json
    from arrietty.midi_ddsp_assets import (
        ARCHIVE_PIN, ARCHIVE_URL, CODE, EXPRESSION_FILE, HPARAMS_FILE, MEMBERS, SYNTHESIS_FILE,
    )
    from arrietty.training.midi_ddsp import _file_identity, _release_identity

    target = tmp_path / "urmp"; target.mkdir()
    for name, payload in ((SYNTHESIS_FILE, b"synthesis"), (EXPRESSION_FILE, b"expression"), (HPARAMS_FILE, b"{}")):
        (target / name).write_bytes(payload)
    converted = {name: {k: v for k, v in _file_identity(target / name).items() if k != "path"}
                 for name in (SYNTHESIS_FILE, EXPRESSION_FILE, HPARAMS_FILE)}
    provenance = {
        "variant": "urmp", "archive": {"url": ARCHIVE_URL, "size": ARCHIVE_PIN[0], "sha256": ARCHIVE_PIN[1]},
        "members": {name: {"size": size, "sha256": sha} for name, (size, sha) in MEMBERS.items()},
        "code": {"repo": CODE[0], "commit": CODE[1]}, "read_without_tensorflow": True,
        "converted_files": converted,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance))
    identity = _release_identity(tmp_path, "urmp")
    assert identity["files"][SYNTHESIS_FILE]["sha256"] == converted[SYNTHESIS_FILE]["sha256"]
    (target / SYNTHESIS_FILE).write_bytes(b"mutated")
    with pytest.raises(ConfigError, match="converted release"):
        _release_identity(tmp_path, "urmp")


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "train_synthesis_generator.py": "1854eeef5db07792527102c507bb32670083583d2865aa7646da954caf030b9f",
        "train_expression_generator.py": "c4a3d1dac392b8f74ca1a0403f5b5e3ef61730c5c4697aed13b832b5de4717cf",
        "midi_ddsp/modules/model.py": "ac57d424c5fe6a64da14ef58ed65707a5178f84c5fba5a37717dbbafecdcfc9c",
        "midi_ddsp/modules/synth_params_decoder.py": "4ed9f0032bdcea8617c441aca4e120901d393a7084c43fe48046821ef07ca418",
        "midi_ddsp/modules/interpretable_conditioning.py": "adbc9424f12c9a17bb8a6defdb1c91a5d4b6a81984ac51811839e04ba7adc296",
        "midi_ddsp/modules/recon_loss.py": "c480413a28bd34d4471e045bb65e87938baa80742a880a3e80c59e2cd329fbf3",
        "midi_ddsp/utils/inference_utils.py": "82e75fbcbcd61db9c473a91bbb5022683fe3f08ff21c1be2f5e76b91d906edbd",
        "midi_example/ode_to_joy.mid": "d462f85db338179b6a426dc3097bafabdde991c82553ded49a0a0ee344ea82e0",
        "ddsp-3.2.0/ddsp/training/nn.py": "eb81db142ee777ec557fccd08b9d9fa7de771dca5bd8eaa6632a354a245862ea",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()
    assert not list(VENDOR.rglob("*.data-*")) and not list(VENDOR.rglob("*.zip"))


def _config(**section):
    from arrietty.config_midi_ddsp import MidiDDSPConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant=section.pop("variant", "urmp"), precision=section.pop("precision", "fp32")),
                           dataset=SimpleNamespace(manifest_csv=None), midi_ddsp=MidiDDSPConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_midi_ddsp import validate_midi_ddsp_config

    validate_midi_ddsp_config(_config())
    for kwargs, match in (({"variant": "urmp2"}, "variant"), ({"instrument": "guitar"}, "instrument"),
                          ({"render_instrument": "piano"}, "render_instrument"), ({"hop_seconds": 0.005}, "hop_seconds"),
                          ({"pitch_offset": 30}, "pitch_offset"), ({"speed_rate": 8.0}, "speed_rate"),
                          ({"sampling": "greedy"}, "sampling"), ({"precision": "bf16"}, "fp32")):
        with pytest.raises(ConfigError, match=match):
            validate_midi_ddsp_config(_config(**kwargs))


def test_backend_worker_sets_cublas_policy_only_for_midi_ddsp(monkeypatch) -> None:
    from arrietty.backend_worker import MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG, _configure_backend_process_environment

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "inherited-non-midi-value")
    _configure_backend_process_environment({"record": {"backend": "aria"}})
    assert __import__("os").environ["CUBLAS_WORKSPACE_CONFIG"] == "inherited-non-midi-value"
    _configure_backend_process_environment({"record": {"backend": "midi_ddsp"}})
    assert __import__("os").environ["CUBLAS_WORKSPACE_CONFIG"] == MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG


def test_midi_ddsp_strict_determinism_requires_worker_policy(monkeypatch) -> None:
    from arrietty.training.midi_ddsp import _enable_strict_determinism

    fake_torch = SimpleNamespace(
        use_deterministic_algorithms=lambda *args, **kwargs: pytest.fail("enabled without the process policy"),
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)),
    )
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(ConfigError, match="before CUDA initialization"):
        _enable_strict_determinism(fake_torch, SimpleNamespace(type="cuda"))


def test_midi_ddsp_strict_determinism_disables_warn_only_and_cudnn_benchmark(monkeypatch) -> None:
    from arrietty.training.midi_ddsp import MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG, _enable_strict_determinism

    calls = []
    fake_torch = SimpleNamespace(
        use_deterministic_algorithms=lambda enabled, *, warn_only: calls.append((enabled, warn_only)),
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)),
    )
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG)
    _enable_strict_determinism(fake_torch, SimpleNamespace(type="cuda"))
    assert calls == [(True, False)]
    assert fake_torch.backends.cudnn.deterministic is True
    assert fake_torch.backends.cudnn.benchmark is False


def test_midi_ddsp_strict_determinism_propagates_unsupported_operation(monkeypatch) -> None:
    from arrietty.training.midi_ddsp import MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG, _enable_strict_determinism

    def unsupported(enabled, *, warn_only):
        raise RuntimeError("deterministic implementation is unavailable")

    fake_torch = SimpleNamespace(
        use_deterministic_algorithms=unsupported,
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)),
    )
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG)
    with pytest.raises(RuntimeError, match="deterministic implementation is unavailable"):
        _enable_strict_determinism(fake_torch, SimpleNamespace(type="cuda"))


def test_midi_ddsp_cpu_does_not_change_determinism_policy(monkeypatch) -> None:
    from arrietty.training.midi_ddsp import _enable_strict_determinism

    fake_torch = SimpleNamespace(
        use_deterministic_algorithms=lambda *args, **kwargs: pytest.fail("CPU policy was changed"),
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)),
    )
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    _enable_strict_determinism(fake_torch, SimpleNamespace(type="cpu"))
    assert fake_torch.backends.cudnn.deterministic is False
    assert fake_torch.backends.cudnn.benchmark is True


def _expression_checkpoint():
    np = pytest.importorskip("numpy")
    from arrietty.midi_ddsp_assets import V

    rng = np.random.default_rng(0)
    shapes = {"birnn/forward_layer/cell/kernel": (192, 384), "birnn/forward_layer/cell/recurrent_kernel": (128, 384),
              "birnn/forward_layer/cell/bias": (2, 384), "dense_out/dense_out/dense_out/kernel": (128, 6),
              "dense_out/dense_out/dense_out/bias": (6,), "duration_emb/kernel": (1, 64), "duration_emb/bias": (64,),
              "instrument_emb/embeddings": (20, 64), "pitch_emb/embeddings": (128, 64), "norm/scale": (1, 1, 1, 128),
              "norm/shift": (1, 1, 1, 128)}
    for side in ("backward_layer",):
        for suffix in ("kernel", "recurrent_kernel", "bias"):
            shapes[f"birnn/{side}/cell/{suffix}"] = shapes[f"birnn/forward_layer/cell/{suffix}"]
    for layer in range(2):
        base = f"dense_out/dense_out/stack/layer_with_weights-{layer}"
        shapes.update({f"{base}/layer_with_weights-0/kernel": (128, 128), f"{base}/layer_with_weights-0/bias": (128,),
                       f"{base}/layer_with_weights-1/gamma": (128,), f"{base}/layer_with_weights-1/beta": (128,)})
    shapes.update({"rnn1/cell/kernel": (262, 384), "rnn1/cell/recurrent_kernel": (128, 384), "rnn1/cell/bias": (2, 384),
                   "rnn2/cell/kernel": (128, 384), "rnn2/cell/recurrent_kernel": (128, 384), "rnn2/cell/bias": (2, 384)})
    return {name + V: rng.standard_normal(shape).astype("float32") for name, shape in shapes.items()}


def test_expression_generator_mapping_reorders_gru_gates_and_loads_strictly() -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from arrietty.midi_ddsp_assets import V, convert_expression_generator
    from arrietty.training.midi_ddsp_runtime import ExpressionGenerator

    tensors = _expression_checkpoint()
    state = convert_expression_generator(tensors)
    z, r, h = np.split(tensors["rnn1/cell/kernel" + V], 3, axis=1)
    assert np.array_equal(state["rnn1.gru.weight_ih_l0"][:128], r.T) and np.array_equal(state["rnn1.gru.weight_ih_l0"][128:256], z.T)
    bias = tensors["rnn2/cell/bias" + V]
    assert np.array_equal(state["rnn2.gru.bias_hh_l0"][256:], bias[1, 256:])
    assert state["norm.scale"].shape == (128,)
    model = ExpressionGenerator()
    model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items()}, strict=True)
    tensors["extra/kernel" + V] = np.zeros(1, dtype="float32")
    with pytest.raises(ValueError, match="unmapped"):
        convert_expression_generator(tensors)


def test_lstm_and_dilated_conv_mapping() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.midi_ddsp_assets import V, _Recorder, _conv1d_from_2d, _lstm

    kernel = np.arange(3 * 1 * 5 * 7, dtype="float32").reshape(3, 1, 5, 7)
    state: dict = {}
    t = _Recorder({"c/kernel" + V: kernel, "c/bias" + V: np.ones(7, "float32"),
                   "l/cell/kernel" + V: np.ones((4, 8), "float32"), "l/cell/recurrent_kernel" + V: np.ones((2, 8), "float32"),
                   "l/cell/bias" + V: np.arange(8, dtype="float32")})
    _conv1d_from_2d(state, t, "c", "conv")
    assert state["conv.weight"].shape == (7, 5, 3) and state["conv.weight"][2, 4, 1] == kernel[1, 0, 4, 2]
    _lstm(state, t, "l", "rnn")
    assert state["rnn.lstm.weight_ih_l0"].shape == (8, 4) and not state["rnn.lstm.bias_hh_l0"].any()
    assert not t.unused()


def test_normalize_uses_whole_sequence_moments() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.midi_ddsp_runtime import Normalize

    norm = Normalize(4)
    x = torch.randn(2, 10, 4) * 3 + 1
    y = norm(x)
    assert torch.allclose(y.mean(dim=(1, 2)), torch.zeros(2), atol=1e-5)
    assert not torch.allclose(y.mean(dim=2), torch.zeros(2, 10), atol=1e-3)  # not per frame


def test_note_regions_and_pooled_controls() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.midi_ddsp_runtime import amplitudes_max_position, note_mask_from_onset, pool_over_notes, relative_position

    q = torch.tensor([[60, 60, 60, 0, 62, 62, 62, 62]], dtype=torch.float32)[..., None]
    onsets = torch.tensor([[1, 0, 0, 0, 1, 0, 0, 0]])
    mask = note_mask_from_onset(q, onsets)
    assert mask.shape == (1, 8, 100) and mask[0, :, 0].tolist() == [1, 1, 1, 0, 0, 0, 0, 0] and mask[0, 4:, 1].sum() == 4
    amp = torch.tensor([[1.0, 3.0, 2.0, 9.0, 4.0, 4.0, 8.0, 4.0]])[..., None]
    mean, std = pool_over_notes(amp, mask)
    assert mean[0, :, 0].tolist() == [2.0, 2.0, 2.0, 0.0, 5.0, 5.0, 5.0, 5.0]
    assert float(std[0, 0, 0]) == pytest.approx((2 / 3) ** 0.5, abs=1e-6)
    assert amplitudes_max_position(amp, mask)[0, :, 0].tolist() == pytest.approx([1 / 3] * 3 + [0.0] + [0.5] * 4)
    assert relative_position(q, onsets)[0, :, 0].tolist() == pytest.approx([1 / 3, 2 / 3, 1, 0, 0.25, 0.5, 0.75, 1])


def test_vibrato_uses_upstreams_bin_frequencies() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.midi_ddsp_runtime import vibrato_feature

    frames = 1000
    t = torch.arange(frames) * 0.004
    # 6 Hz vibrato: rfft bin 24 of 1000 frames; upstream maps bin k to 250 k / 999 Hz = 6.006 Hz, inside [3, 9]
    deviation = (0.3 * torch.sin(2 * torch.pi * 6.0 * t))[None, :, None]
    mask = torch.ones(1, frames, 1)
    extent = vibrato_feature(deviation, mask)
    assert float(extent[0, 500, 0]) > 0.05
    slow = (0.3 * torch.sin(2 * torch.pi * 1.0 * t))[None, :, None]
    assert float(vibrato_feature(slow, mask)[0, 500, 0]) == 0.0


def test_f0_bins_top_p_and_same_padding() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.midi_ddsp_runtime import (
        Conv1dSame, avg_pool_same, f0_bins_onehot, f0_midi_from_bins, midi_to_hz, top_p_logits)

    q = torch.tensor([[[60.0], [60.0], [60.0]]])
    f0 = midi_to_hz(torch.tensor([[[60.0], [59.0], [62.5]]]))
    index = f0_bins_onehot(f0, q).argmax(-1)
    assert index[0].tolist()[1:] == [0, 200] and index[0, 0] in (99, 100)
    assert f0_midi_from_bins(torch.tensor([[150]]), torch.tensor([[[60.0]]]))[0, 0, 0] == pytest.approx(60.5)
    logits = torch.tensor([[10.0, 9.0, 0.0, -5.0]])
    kept = top_p_logits(logits, p=0.95)
    assert kept[0, :2].tolist() == [10.0, 9.0] and kept[0, 3] == -1e10
    assert Conv1dSame(1, 1, 3, 2)(torch.zeros(1, 1, 125)).shape[-1] == 63
    pooled = avg_pool_same(torch.ones(1, 1, 7))
    assert pooled.shape[-1] == 4 and torch.allclose(pooled, torch.ones_like(pooled))  # padding excluded from the mean


def test_spectral_loss_exports_canonical_multiscale_objective_with_gradients() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_timbre_runtime import spectral_loss as canonical_spectral_loss
    from arrietty.training.midi_ddsp_runtime import spectral_loss

    assert spectral_loss is canonical_spectral_loss
    target = torch.zeros(1, 4096)
    phase = torch.linspace(0.0, 32.0 * torch.pi, 4096)
    value = torch.sin(phase).unsqueeze(0).requires_grad_()
    loss = spectral_loss(target, value)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss > 0
    loss.backward()
    assert value.grad is not None and torch.isfinite(value.grad).all() and torch.count_nonzero(value.grad) > 0


def test_note_sequence_and_frames_follow_upstream() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.midi_ddsp_data import notes_to_frames, notes_to_sequence, sequence_to_frames

    pitches, lengths = notes_to_sequence([(0.1, 0.6, 60), (0.6, 1.0, 62), (1.2, 1.5, 64)])
    assert pitches == [0, 60, 62, 0, 64, 0] and lengths == [25, 125, 100, 50, 75, 250]
    seq = sequence_to_frames(pitches, lengths, np.arange(6, dtype="float32")[:, None].repeat(6, 1))
    assert seq["frames"] == 625 and seq["onsets"][[0, 25, 150, 250, 300, 375]].all() and seq["onsets"].sum() == 6
    assert seq["q_pitch"][150] == 62 and seq["q_pitch"][149] == 60 and seq["offsets"][149] == 1
    frames = notes_to_frames([(0.1, 0.6, 60), (0.6, 1.0, 62)], 300)
    assert frames["onsets"][[25, 150]].all() and frames["offsets"][[149, 249]].all() and frames["midi"][150] == 62


def _record(features: dict) -> bytes:
    def varint(n):
        out = b""
        while True:
            byte, n = n & 0x7F, n >> 7
            out += bytes([byte | (0x80 if n else 0)])
            if not n:
                return out

    def field(number, payload):
        return varint((number << 3) | 2) + varint(len(payload)) + payload

    entries = b""
    for key, value in features.items():
        if isinstance(value, bytes):
            body = field(1, field(1, value))
        else:
            body = field(2, field(1, struct.pack(f"<{len(value)}f", *value)))
        entries += field(1, field(1, key.encode()) + field(2, body))
    example = field(1, entries)
    return struct.pack("<Q", len(example)) + b"\0\0\0\0" + example + b"\0\0\0\0"


def test_urmp_records_read_without_tensorflow(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from arrietty.training.midi_ddsp_data import read_tfrecord, urmp_example

    roll = [0.0] * (4 * 128)
    onsets = [0.0] * (4 * 128)
    roll[1 * 128 + 60] = roll[2 * 128 + 60] = 1.0
    onsets[1 * 128 + 60] = 1.0
    record = _record({"audio": [0.1] * 256, "f0_hz": [261.6] * 4, "loudness_db": [-40.0] * 4, "note_active_frame_indices": roll,
                      "note_onsets": onsets, "note_offsets": [0.0] * (4 * 128), "instrument_id": b"fl", "recording_id": b"x"})
    path = tmp_path / "head.tfrecord"
    path.write_bytes(record + record[:20])  # a truncated trailing record is ignored
    rows = read_tfrecord(path)
    assert len(rows) == 1
    example = urmp_example(rows[0])
    assert example["midi"].tolist() == [0, 60, 60, 0] and example["onsets"].tolist() == [0, 1, 0, 0] and example["instrument_id"] == 4


def test_piece_note_features_cover_every_frame() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from arrietty.training.midi_ddsp_data import notes_to_frames, piece_note_features, segment_notes

    frames = 400
    arrays = notes_to_frames([(0.2, 0.6, 60), (0.6, 1.2, 64)], frames)
    conditioning = {"amplitude": np.full((frames, 1), -30.0, "float32"), "brightness": np.full((frames, 1), 0.05, "float32"),
                    "noise_level": np.full((frames, 1), -60.0, "float32"), "pitch_deviation": np.zeros((frames, 1), "float32")}
    notes = piece_note_features(conditioning, arrays["midi"], arrays["onsets"], arrays["offsets"], 0)
    assert [n["note_pitch"] for n in notes] == [0, 60, 64, 0] and sum(n["note_length"] for n in notes) == frames
    assert notes[1]["volume"] == pytest.approx(-30 / 60 + 1.5) and notes[1]["attack"] == pytest.approx(-60 / 40 + 2.625)
    assert segment_notes(notes) == [notes] and len(segment_notes(notes * 20)) == 80 - 64 + 1


def _resume_config(tmp_path: Path, *, seed: int = 7):
    from arrietty.config_midi_ddsp import MidiDDSPConfig

    return SimpleNamespace(
        trainer=SimpleNamespace(model_variant="urmp", batch_size=1, learning_rate=3e-4, max_grad_norm=2.5),
        midi_ddsp=MidiDDSPConfig(expression_steps=0, use_gan=False, expression_batch_size=1),
        dataset=SimpleNamespace(manifest_csv=tmp_path / "manifest.csv"), eval=SimpleNamespace(seed=seed),
    )


def _resume_identity(tmp_path: Path, config):
    from arrietty.training.midi_ddsp import _checkpoint_identity, _dataset_identity

    audio, midi = tmp_path / "audio.wav", tmp_path / "notes.mid"
    audio.write_bytes(b"audio") if not audio.exists() else None
    midi.write_bytes(b"midi") if not midi.exists() else None
    config.dataset.manifest_csv.write_text("audio_path,midi_path,instrument\naudio.wav,notes.mid,violin\n")
    rows = [{"audio": audio, "midi": midi, "instrument_id": 0}]
    release = {"provenance": {"path": "release", "size": 1, "sha256": "a" * 64}, "files": {}}
    return _checkpoint_identity(config, steps=2, coder_steps=2, dataset=_dataset_identity(config, rows),
                                release=release, device_type="cpu")


def test_midi_ddsp_training_checkpoint_roundtrip_resumes_optimizer_and_rng(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import _load_training_checkpoint, _save_training_checkpoint

    config = _resume_config(tmp_path)
    identity = _resume_identity(tmp_path, config)
    original = [torch.nn.Linear(3, 2), torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)]
    main = KerasAdam(dict(original[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(original[2].named_parameters()), 1e-4, 1, 1.0)
    original[0](torch.ones(1, 3)).sum().backward(); main.step()
    checkpoint = tmp_path / "checkpoint"
    _save_training_checkpoint(checkpoint, identity=identity, main_step=1, expression_step=0,
                              sg=original[0], eg=original[1], disc=original[2], optimizer=main,
                              disc_optimizer=disc, expression_optimizer=None, phase="synth_coder")
    expected_rng = torch.rand(4)

    restored = [torch.nn.Linear(3, 2), torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)]
    restored_main = KerasAdam(dict(restored[0].named_parameters()), 3e-4, 1000, .99)
    restored_disc = KerasAdam(dict(restored[2].named_parameters()), 1e-4, 1, 1.0)
    state = _load_training_checkpoint(checkpoint, identity=identity, steps=2, coder_steps=2, sg=restored[0], eg=restored[1],
                                      disc=restored[2], optimizer=restored_main, disc_optimizer=restored_disc,
                                      expression_optimizer=None, device=torch.device("cpu"))
    assert state["main_step"] == restored_main.iterations == 1
    assert torch.equal(torch.rand(4), expected_rng)
    for left, right in zip(original, restored):
        assert all(torch.equal(a, b) for a, b in zip(left.state_dict().values(), right.state_dict().values()))

    # The next identical gradient produces the same uninterrupted and resumed model/slot state.
    for model, optimizer in ((original[0], main), (restored[0], restored_main)):
        model.zero_grad(set_to_none=True); model(torch.full((1, 3), 2.0)).sum().backward(); optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(original[0].state_dict().values(), restored[0].state_dict().values()))
    assert all(torch.equal(main.slots()[k], restored_main.slots()[k]) for k in main.slots())


def test_midi_ddsp_resume_rejects_identity_and_progress_mismatch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import _load_training_checkpoint, _save_training_checkpoint

    config = _resume_config(tmp_path)
    identity = _resume_identity(tmp_path, config)
    models = [torch.nn.Linear(1, 1) for _ in range(3)]
    main = KerasAdam(dict(models[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(models[2].named_parameters()), 1e-4, 1, 1.0)
    checkpoint = tmp_path / "checkpoint"
    identity["steps"] = identity["synth_coder_steps"] = 1
    _save_training_checkpoint(checkpoint, identity=identity, main_step=0, expression_step=0,
                              sg=models[0], eg=models[1], disc=models[2], optimizer=main,
                              disc_optimizer=disc, expression_optimizer=None, phase="synth_coder")
    _resume_config(tmp_path, seed=8)
    bad_identity = dict(identity); bad_identity["seed"] = 8
    with pytest.raises(ConfigError, match="does not match"):
        _load_training_checkpoint(checkpoint, identity=bad_identity, steps=1, coder_steps=1, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc, expression_optimizer=None, device=torch.device("cpu"))
    for key, value in (("seed", float(identity["seed"])), ("use_gan", int(identity["use_gan"]))):
        typed_bad = dict(identity); typed_bad[key] = value
        with pytest.raises(ConfigError, match="does not match"):
            _load_training_checkpoint(checkpoint, identity=typed_bad, steps=1, coder_steps=1,
                                      sg=models[0], eg=models[1], disc=models[2], optimizer=main,
                                      disc_optimizer=disc, expression_optimizer=None, device=torch.device("cpu"))
    metadata = checkpoint / "training_state.json"
    payload = __import__("json").loads(metadata.read_text())
    payload["main_step"] = 2
    metadata.write_text(__import__("json").dumps(payload))
    with pytest.raises(ConfigError, match="phase progress"):
        _load_training_checkpoint(checkpoint, identity=identity, steps=1, coder_steps=1, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc, expression_optimizer=None, device=torch.device("cpu"))


def test_midi_ddsp_resume_identity_rejects_in_place_training_data_mutation(tmp_path: Path) -> None:
    config = _resume_config(tmp_path)
    before = _resume_identity(tmp_path, config)
    (tmp_path / "audio.wav").write_bytes(b"different audio bytes")
    after = _resume_identity(tmp_path, config)
    assert before != after
    assert before["rows"][0]["audio"]["sha256"] != after["rows"][0]["audio"]["sha256"]


def test_midi_ddsp_identity_ignores_only_transient_resolved_manifest_path(tmp_path: Path) -> None:
    from arrietty.training import midi_ddsp_data
    from arrietty.training.midi_ddsp import _checkpoint_identity, _dataset_identity

    config = _resume_config(tmp_path)
    audio, midi = tmp_path / "audio.wav", tmp_path / "notes.mid"
    audio.write_bytes(b"audio"); midi.write_bytes(b"midi")
    resolved = f"audio_path,midi_path,instrument\n{audio.resolve()},{midi.resolve()},violin\n"
    config.dataset.manifest_csv.write_text(resolved)
    release = {"provenance": {"path": "release", "size": 1, "sha256": "a" * 64}, "files": {}}
    rows = midi_ddsp_data.read_manifest(config)
    first = _checkpoint_identity(config, steps=2, coder_steps=2, dataset=_dataset_identity(config, rows),
                                 release=release, device_type="cpu")
    second_dir = tmp_path / "second-run"; second_dir.mkdir()
    second_manifest = second_dir / "dataset.resolved.csv"
    second_manifest.write_bytes(config.dataset.manifest_csv.read_bytes())
    config.dataset.manifest_csv = second_manifest
    rows = midi_ddsp_data.read_manifest(config)
    second = _checkpoint_identity(config, steps=2, coder_steps=2, dataset=_dataset_identity(config, rows),
                                  release=release, device_type="cpu")
    assert first == second
    second_manifest.write_text(resolved + resolved.splitlines()[1] + "\n")
    rows = midi_ddsp_data.read_manifest(config)
    changed = _checkpoint_identity(config, steps=2, coder_steps=2, dataset=_dataset_identity(config, rows),
                                   release=release, device_type="cpu")
    assert changed != first


def test_midi_ddsp_resume_rejects_mixed_json_and_tensor_pair(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import _load_training_checkpoint, _save_training_checkpoint

    config = _resume_config(tmp_path); identity = _resume_identity(tmp_path, config)
    models = [torch.nn.Linear(1, 1) for _ in range(3)]
    main = KerasAdam(dict(models[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(models[2].named_parameters()), 1e-4, 1, 1.0)
    first, second = tmp_path / "first", tmp_path / "second"
    for path in (first, second):
        _save_training_checkpoint(path, identity=identity, main_step=0, expression_step=0, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc,
                                  expression_optimizer=None, phase="synth_coder")
    (first / "training_state.json").write_bytes((second / "training_state.json").read_bytes())
    with pytest.raises(ConfigError, match="digest|identifiers"):
        _load_training_checkpoint(first, identity=identity, steps=2, coder_steps=2, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc, expression_optimizer=None, device=torch.device("cpu"))


def test_midi_ddsp_resume_rejects_noncanonical_metadata_and_tensor_dtype(tmp_path: Path) -> None:
    import json
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load, save_file
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import _file_identity, _load_training_checkpoint, _save_training_checkpoint

    config = _resume_config(tmp_path); identity = _resume_identity(tmp_path, config)
    models = [torch.nn.Linear(1, 1) for _ in range(3)]
    main = KerasAdam(dict(models[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(models[2].named_parameters()), 1e-4, 1, 1.0)
    checkpoint = tmp_path / "checkpoint"
    _save_training_checkpoint(checkpoint, identity=identity, main_step=0, expression_step=0, sg=models[0], eg=models[1],
                              disc=models[2], optimizer=main, disc_optimizer=disc,
                              expression_optimizer=None, phase="synth_coder")
    metadata_path, tensors_path = checkpoint / "training_state.json", checkpoint / "training_state.safetensors"
    metadata = json.loads(metadata_path.read_text())
    metadata["optimizer_iterations"] = False
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ConfigError, match="nonnegative integers"):
        _load_training_checkpoint(checkpoint, identity=identity, steps=2, coder_steps=2, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc, expression_optimizer=None, device=torch.device("cpu"))
    metadata["optimizer_iterations"] = 0
    tensors = load(tensors_path.read_bytes())
    key = next(key for key in tensors if key.startswith("synthesis.") and tensors[key].dtype == torch.float32)
    tensors[key] = tensors[key].to(torch.float64)
    save_file(tensors, str(tensors_path), metadata={"format": "midi-ddsp-training-state-v1", "state_id": metadata["state_id"]})
    metadata["tensor_sha256"] = _file_identity(tensors_path)["sha256"]
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ConfigError, match="dtypes"):
        _load_training_checkpoint(checkpoint, identity=identity, steps=2, coder_steps=2, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc,
                                  expression_optimizer=None, device=torch.device("cpu"))


def test_midi_ddsp_complete_adapter_is_one_atomic_artifact_set(tmp_path: Path) -> None:
    import json
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import (
        ADAPTER_CONFIG, ADAPTER_FILE, EXPRESSION_FILE, TRAINING_STATE_FILE, TRAINING_TENSORS_FILE,
        _save_training_checkpoint,
    )

    config = _resume_config(tmp_path); identity = _resume_identity(tmp_path, config)
    models = [torch.nn.Linear(1, 1) for _ in range(3)]
    main = KerasAdam(dict(models[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(models[2].named_parameters()), 1e-4, 1, 1.0)
    final = tmp_path / "final_adapter"
    adapter_config = {"backend": "midi_ddsp", "variant": "urmp", "steps": 0}
    _save_training_checkpoint(final, identity=identity, main_step=0, expression_step=0, sg=models[0], eg=models[1],
                              disc=models[2], optimizer=main, disc_optimizer=disc, expression_optimizer=None,
                              phase="synth_coder", adapter_config=adapter_config)
    assert {path.name for path in final.iterdir()} == {
        ADAPTER_FILE, EXPRESSION_FILE, ADAPTER_CONFIG, TRAINING_STATE_FILE, TRAINING_TENSORS_FILE,
    }
    assert json.loads((final / ADAPTER_CONFIG).read_text()) == adapter_config


def test_late_invalid_rng_rejection_leaves_live_state_unchanged(tmp_path: Path) -> None:
    import json
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load, save_file
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import _file_identity, _load_training_checkpoint, _save_training_checkpoint

    config = _resume_config(tmp_path); identity = _resume_identity(tmp_path, config)
    models = [torch.nn.Linear(1, 1) for _ in range(3)]
    main = KerasAdam(dict(models[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(models[2].named_parameters()), 1e-4, 1, 1.0)
    checkpoint = tmp_path / "checkpoint"
    _save_training_checkpoint(checkpoint, identity=identity, main_step=0, expression_step=0, sg=models[0], eg=models[1],
                              disc=models[2], optimizer=main, disc_optimizer=disc,
                              expression_optimizer=None, phase="synth_coder")
    tensors_path, metadata_path = checkpoint / "training_state.safetensors", checkpoint / "training_state.json"
    metadata = json.loads(metadata_path.read_text()); tensors = load(tensors_path.read_bytes())
    tensors["rng.cpu"] = tensors["rng.cpu"].to(torch.int16)
    save_file(tensors, str(tensors_path), metadata={"format": "midi-ddsp-training-state-v1", "state_id": metadata["state_id"]})
    metadata["tensor_sha256"] = _file_identity(tensors_path)["sha256"]; metadata_path.write_text(json.dumps(metadata))
    before_models = [{key: value.clone() for key, value in model.state_dict().items()} for model in models]
    before_main, before_disc, before_rng = main.slots(), disc.slots(), torch.random.get_rng_state().clone()
    with pytest.raises(ConfigError, match="RNG"):
        _load_training_checkpoint(checkpoint, identity=identity, steps=2, coder_steps=2, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc,
                                  expression_optimizer=None, device=torch.device("cpu"))
    assert all(torch.equal(before_models[i][key], value) for i, model in enumerate(models)
               for key, value in model.state_dict().items())
    assert all(torch.equal(before_main[key], value) for key, value in main.slots().items())
    assert all(torch.equal(before_disc[key], value) for key, value in disc.slots().items())
    assert torch.equal(before_rng, torch.random.get_rng_state())


def test_invalid_expression_optimizer_rejection_precedes_live_mutation(tmp_path: Path) -> None:
    import json
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load, save_file
    from arrietty.training.ddsp_timbre_runtime import KerasAdam
    from arrietty.training.midi_ddsp import _file_identity, _load_training_checkpoint, _save_training_checkpoint

    config = _resume_config(tmp_path); identity = _resume_identity(tmp_path, config); identity["expression_steps"] = 1
    models = [torch.nn.Linear(1, 1) for _ in range(3)]
    main = KerasAdam(dict(models[0].named_parameters()), 3e-4, 1000, .99)
    disc = KerasAdam(dict(models[2].named_parameters()), 1e-4, 1, 1.0)
    expression = KerasAdam(dict(models[1].named_parameters()), 1e-4, 1000, .99)
    for optimizer, model, count in ((main, models[0], 2), (expression, models[1], 1)):
        for _ in range(count):
            model.zero_grad(set_to_none=True); model(torch.ones(1, 1)).sum().backward(); optimizer.step()
    checkpoint = tmp_path / "checkpoint"
    _save_training_checkpoint(checkpoint, identity=identity, main_step=2, expression_step=1, sg=models[0], eg=models[1],
                              disc=models[2], optimizer=main, disc_optimizer=disc,
                              expression_optimizer=expression, phase="expression_generator")
    tensors_path, metadata_path = checkpoint / "training_state.safetensors", checkpoint / "training_state.json"
    metadata = json.loads(metadata_path.read_text()); tensors = load(tensors_path.read_bytes())
    key = next(key for key in tensors if key.startswith("expression_optimizer."))
    tensors[key] = tensors[key].to(torch.float64)
    save_file(tensors, str(tensors_path), metadata={"format": "midi-ddsp-training-state-v1", "state_id": metadata["state_id"]})
    metadata["tensor_sha256"] = _file_identity(tensors_path)["sha256"]; metadata_path.write_text(json.dumps(metadata))
    before_models = [{key: value.clone() for key, value in model.state_dict().items()} for model in models]
    before_slots = [{key: value.clone() for key, value in optimizer.slots().items()}
                    for optimizer in (main, disc, expression)]
    before_rng = torch.random.get_rng_state().clone()
    with pytest.raises(ConfigError, match="expression optimizer"):
        _load_training_checkpoint(checkpoint, identity=identity, steps=2, coder_steps=2, sg=models[0], eg=models[1],
                                  disc=models[2], optimizer=main, disc_optimizer=disc,
                                  expression_optimizer=expression, device=torch.device("cpu"))
    assert all(torch.equal(before_models[i][key], value) for i, model in enumerate(models)
               for key, value in model.state_dict().items())
    assert all(torch.equal(before_slots[i][key], value) for i, optimizer in enumerate((main, disc, expression))
               for key, value in optimizer.slots().items())
    assert torch.equal(before_rng, torch.random.get_rng_state())


def test_midi_ddsp_phase_gradient_metrics_use_preclip_norm_and_reject_nonfinite() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.midi_ddsp import _finite_grad_norm

    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])
    assert _finite_grad_norm([parameter], clip_norm=1.0, label="test") == pytest.approx(5.0)
    assert torch.linalg.vector_norm(parameter.grad) == pytest.approx(1.0)
    parameter.grad = torch.zeros(2)
    assert _finite_grad_norm([parameter], clip_norm=None, label="test") == 0.0
    parameter.grad = torch.tensor([float("inf"), 0.0])
    with pytest.raises(ConfigError, match="not finite"):
        _finite_grad_norm([parameter], clip_norm=None, label="test")


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import midi_ddsp as backend

    assert backend.READINESS["non_commercial"] is False
    assert "precision" in backend.RUNTIME_FLAGS["unsupported"]
    assert backend_attribute("midi_ddsp", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/midi_ddsp.py", "src/arrietty/configs/midi_ddsp.py", "src/arrietty/assets/midi_ddsp.py",
                 "src/arrietty/training/midi_ddsp.py", "src/arrietty/training/midi_ddsp_data.py", "src/arrietty/training/midi_ddsp_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
