"""Tests for the DDSP-Piano backend (lrenault/ddsp-piano v2 restated in PyTorch).

Pinned here without the checkpoint: the release files' sizes and digests and the vendored copies; the checkpoint name map
(every variable and Adam slot, GRU gate order); upstream's MIDI reading (sustain, pianoroll onset window, pedal values,
voice assignment) and audio loading; the note release; the inharmonic synthesiser's Nyquist and silence rules; the FDN
reverb and dry path; segments and batches.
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
VENDOR = ROOT / "vendor" / "DDSPPiano"


def test_release_and_code_are_pinned() -> None:
    from arrietty.config_ddsp_piano import VARIANTS
    from arrietty.ddsp_piano_assets import CODE, RELEASES

    assert len(CODE[1]) == 40
    assert tuple(RELEASES) == VARIANTS
    prefix, step, files = RELEASES["v2"]
    assert step == 225000 and prefix.endswith("ckpt-225000")
    assert set(files) == {f"{prefix}.index", f"{prefix}.data-00000-of-00001", "ddsp_piano/configs/maestro-v2.gin"}
    for size, sha in files.values():
        assert size > 1000 and len(sha) == 64 and int(sha, 16) >= 0


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    expected = {
        "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "ddsp_piano/configs/maestro-v2.gin": "5e7451ce02ef7f03f3c504a4ed50a5bbe04432381a46021f97b34d044a39e1ce",
        "ddsp_piano/modules/sub_modules.py": "c6ed86c176538e3b3296b595cee6b7268cef49c08f5e86819ffcdcdecbdfc656",
        "ddsp_piano/modules/inharm_synth.py": "2b125a740dc504319a353dec45f57ea40b194d74986cec9bc5f115aadab9817f",
        "ddsp_piano/modules/fdn_reverb.py": "3649e723133ff3c8d4ca4cb7026cbd953f1965d9ea33eb0446ac273129aa92b2",
        "ddsp_piano/utils/io_utils.py": "0b6ebcaebd3fbb5b269da4a3b2c357ed6bf8b8a26fa65d7b155d64bcff3cba58",
        "ddsp_piano/utils/midi_encoders.py": "fc8da1caf9b4402fa0ae368921995019e3dd1f0e363836fc62bb3e6fb4f172fc",
        "train_single_phase.py": "3f295cd06ce901597f664a890db750413a08ff34a84a24453f90809867670af0",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert (VENDOR / "UPSTREAM_NOTICE.md").is_file()
    assert not list(VENDOR.rglob("*.index")) and not list(VENDOR.rglob("*.data-*"))


def _config(variant="v2", precision="fp32", run_mode="generate", **section):
    from arrietty.config_ddsp_piano import DDSPPianoConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant, precision=precision),
                           dataset=SimpleNamespace(manifest_csv=None), ddsp_piano=DDSPPianoConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_ddsp_piano import validate_ddsp_piano_config

    validate_ddsp_piano_config(_config())
    cases = [({"variant": "dafx22"}, "variant"), ({"piano_model": 10}, "piano_model"), ({"segment_seconds": 3.001}, "segment_seconds"),
             ({"segment_overlap": 1.0}, "segment_overlap"), ({"warm_up_seconds": -1.0}, "warm_up_seconds"), ({"max_seconds": -2.0}, "max_seconds"),
             ({"precision": "bf16"}, "fp32"), ({"run_mode": "train"}, "manifest_csv")]
    for kwargs, message in cases:
        with pytest.raises(ConfigError, match=message):
            validate_ddsp_piano_config(_config(**kwargs))


def test_config_from_dict_reads_zero_max_seconds_as_whole_file(tmp_path: Path) -> None:
    from arrietty.config_ddsp_piano import DDSPPianoConfig

    section = DDSPPianoConfig.from_dict({"piano_model": "3", "max_seconds": 0, "midi_path": ""}, base_dir=tmp_path)
    assert section.piano_model == 3 and section.max_seconds is None and section.midi_path is None


def _synthetic_checkpoint():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from arrietty.ddsp_piano_assets import tensor_map
    from arrietty.ddsp_timbre_assets import SLOT, VALUE
    from arrietty.training.ddsp_piano_runtime import build_piano_model

    shapes = {k: tuple(v.shape) for k, v in build_piano_model().state_dict().items()}
    trainable, frozen = tensor_map()
    rng = np.random.default_rng(0)
    variables = {}
    for name, path, kind in trainable + frozen:
        shape = shapes[name]
        if kind == "kernel" or kind in ("gru_ih", "gru_hh"):
            tf_shape = shape[::-1]
        elif kind in ("gru_b0", "gru_b1"):
            tf_shape = (2, shape[0])
        else:
            tf_shape = shape
        variables[path] = tf_shape
    tensors = {}
    trainable_paths = {path for _, path, _ in trainable}
    for path, shape in variables.items():
        suffixes = (VALUE, SLOT.format("m"), SLOT.format("v")) if path in trainable_paths else (VALUE,)
        for suffix in suffixes:
            tensors[path + suffix] = rng.standard_normal(shape).astype("float32")
    tensors["optimizer/iter" + VALUE] = np.array(225000, dtype=np.int64)
    for name in ("beta_1", "beta_2", "decay"):
        tensors[f"optimizer/{name}" + VALUE] = np.array(0.9, dtype=np.float32)
    return tensors


def test_checkpoint_map_is_complete_reorders_gru_gates_and_builds_strictly() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.ddsp_piano_assets import convert_checkpoint
    from arrietty.ddsp_timbre_assets import contiguous_float32
    from arrietty.training.ddsp_piano_runtime import build_piano_model

    tensors = _synthetic_checkpoint()
    state, slots, facts = convert_checkpoint(tensors)
    assert facts["trainable_variables"] == 96 and facts["trainable_parameters"] == 344_517 and facts["frozen_values"] == 71
    kernel = tensors["model/monophonic_network/model/layer_with_weights-0/rnn/cell/kernel/.ATTRIBUTES/VARIABLE_VALUE"]
    z, r, h = np.split(kernel, 3, axis=1)
    assert np.array_equal(state["monophonic_network.gru.weight_ih_l0"][:192], r.T)
    assert np.array_equal(state["monophonic_network.gru.weight_ih_l0"][192:384], z.T)
    bias = tensors["model/context_network/main_model/layer_with_weights-1/cell/bias/.ATTRIBUTES/VARIABLE_VALUE"]
    assert np.array_equal(state["context_network.main_gru.bias_hh_l0"][128:], bias[1, 128:])
    model = build_piano_model(contiguous_float32(state))
    trainable = model.trainable_named_parameters()
    assert sum(p.numel() for p in trainable.values()) == facts["trainable_parameters"]
    assert set(slots) == {f"exp_avg.{k}" for k in trainable} | {f"exp_avg_sq.{k}" for k in trainable}
    assert not any(name.startswith("tuning.") for name in trainable) and isinstance(model.release_duration, torch.Tensor)
    del tensors["model/reverb_model/_early_ir/embeddings/.ATTRIBUTES/VARIABLE_VALUE"]
    with pytest.raises(KeyError):
        convert_checkpoint(tensors)


def _note(pitch, start, end, velocity=100):
    from arrietty.training.ddsp_piano_data import Note

    return Note(0, 0, start, end, pitch, velocity, False)


def test_sustain_holds_notes_until_the_pedal_lifts_or_the_pitch_repeats() -> None:
    from arrietty.training.ddsp_piano_data import ControlChange, NoteSequence, apply_sustain

    sequence = NoteSequence([_note(60, 0.0, 0.5), _note(64, 0.1, 0.3), _note(60, 0.6, 0.7), _note(67, 1.2, 1.4)],
                            [ControlChange(0.2, 64, 127, 0), ControlChange(1.0, 64, 0, 0)], 1.4)
    out = apply_sustain(sequence)
    ends = {(n.pitch, n.start_time): n.end_time for n in out.notes}
    assert ends == {(60, 0.0): 0.6, (64, 0.1): 1.0, (60, 0.6): 1.0, (67, 1.2): 1.4}
    assert sequence.notes[0].end_time == 0.5  # the input is not modified


def test_pianoroll_onset_window_velocities_and_pedals() -> None:
    pytest.importorskip("numpy")
    from arrietty.training.ddsp_piano_data import ControlChange, NoteSequence, midi_conditioning, pianoroll

    sequence = NoteSequence([_note(60, 0.1, 0.2, 127), _note(20, 0.0, 0.5)], [ControlChange(0.5, 64, 127, 0), ControlChange(0.6, 67, 63, 0)], 1.0)
    active, onset, controls = pianoroll(sequence)
    assert active.shape == (251, 88) and active[25:50, 60 - 21].all() and active[:25, 39].sum() == 0 and active[50, 39] == 0
    assert onset[25, 39] == onset[26, 39] == 1.0 and onset[24, 39] == 0.0 and onset[27, 39] == 0.0
    assert controls[125, 64] == 128 and controls[150, 67] == 64
    conditioning, pedal, polyphony = midi_conditioning(sequence)
    assert conditioning.shape == (251, 16, 2) and pedal.shape == (251, 4) and pedal[125, 0] == 1.0 and pedal[150, 3] == 0.5
    assert conditioning[30, :, 0].max() == 60 and polyphony.max() == 1


def test_voice_assignment_keeps_sustained_notes_on_their_voice() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_piano_data import MIDIRoll2Conditioning

    roll = np.zeros((4, 88, 2), dtype=np.float32)
    roll[0:4, 60 - 21, 0] = 1
    roll[1:3, 64 - 21, 0] = 1
    roll[2:4, 67 - 21, 0] = 1
    conditioning, polyphony = MIDIRoll2Conditioning(4)(roll)
    voice_of = lambda t, p: int(np.where(conditioning[t, :, 0] == p)[0][0])  # noqa: E731
    assert voice_of(0, 60) == voice_of(3, 60) and voice_of(1, 64) == voice_of(2, 64)
    assert list(polyphony) == [1, 2, 3, 2]


def test_note_release_holds_a_pitch_for_the_release_time() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_piano_runtime import note_release

    pitch = np.zeros((2, 400, 1), dtype=np.float32)
    pitch[0, :10, 0] = 60
    pitch[1, :10, 0] = 60
    pitch[1, 50:60, 0] = 64
    out = note_release(pitch, 1.1)[..., 0]
    assert (out[0, :286] == 60).all() and (out[0, 286:] == 0).all()  # 276 frames past the last one, 1.1 s * 250 + 1
    assert (out[1, 10:50] == 60).all() and (out[1, 50:336] == 64).all() and out[1, 336] == 0


def test_inharmonic_controls_remove_partials_above_nyquist_and_silence_low_f0() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_piano_runtime import inharmonic_controls, inharmonic_signal

    amps, dist, shifts = inharmonic_controls(torch.zeros(1, 1, 1), torch.zeros(1, 1, 128), torch.zeros(1, 1, 1), torch.full((1, 1, 1), 5000.0))
    assert float(dist[0, 0, 2:].abs().max()) == 0.0 and torch.allclose(dist.sum(-1), torch.ones(1, 1)) and float(shifts.abs().max()) == 0.0
    amps, _, _ = inharmonic_controls(torch.zeros(1, 1, 1), torch.zeros(1, 1, 128), torch.zeros(1, 1, 1), torch.full((1, 1, 1), 15.0))
    assert float(amps.abs().max()) == 0.0
    _, _, shifts = inharmonic_controls(torch.zeros(1, 1, 1), torch.zeros(1, 1, 128), torch.full((1, 1, 1), 1e-4), torch.full((1, 1, 1), 100.0))
    assert abs(float(shifts[0, 0, 9]) - (math.sqrt(1 + 1e-4 * 100) - 1)) < 1e-6
    frames = 250
    f0 = torch.full((1, frames, 1), 440.0)
    one_partial = torch.zeros(1, frames, 128)
    one_partial[..., 0] = 1.0
    wave = inharmonic_signal(torch.ones(1, frames, 1), one_partial, torch.zeros(1, frames, 128), f0, frames * 96)
    assert wave.shape == (1, 24000) and int(torch.fft.rfft(wave[0]).abs().argmax()) == 440
    assert abs(float(wave[0, 0]) - math.cos(2 * math.pi * 440 / 24000)) < 1e-4  # cosines, phase accumulated from the first sample


def test_fdn_impulse_response_and_reverb_dry_path() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_piano_runtime import fdn_impulse_response, reverb

    ir = fdn_impulse_response(torch.full((2, 8), 0.25), torch.full((2, 8), 0.25), torch.full((2, 8, 4), 0.25), torch.full((2, 8, 4), 400.0),
                              torch.full((2, 1), 1.5), torch.full((2, 1), 0.5), torch.zeros(2, 200))
    assert ir.shape == (2, 48000) and bool(torch.isfinite(ir).all()) and float(ir.abs().max()) > 0
    early = torch.zeros(1, 200)
    early[0, 5] = 1.0
    with_early = fdn_impulse_response(torch.zeros(1, 8), torch.zeros(1, 8), torch.full((1, 8, 4), 0.25), torch.full((1, 8, 4), 400.0),
                                      torch.full((1, 1), 1.5), torch.full((1, 1), 0.5), early)
    assert float(with_early[0, 5]) == 1.0 and float(with_early[0, 6:].abs().max()) == 0.0
    audio = torch.randn(2, 9600)
    assert torch.allclose(reverb(audio, torch.zeros(2, 48000)), audio)
    delta = torch.zeros(2, 48000)
    delta[:, 0] = 5.0  # the first tap is masked: no doubled dry signal
    assert torch.allclose(reverb(audio, delta), audio)


def test_untrained_model_renders_the_right_length() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ddsp_piano_runtime import build_piano_model

    model = build_piano_model().eval()
    # Random weights, but the frozen tuning and the reverb need physical values (a zero tuning slope divides by zero).
    with torch.no_grad():
        for name, value in {"alpha_b": -0.11, "beta_b": -6.87, "alpha_t": 0.094, "beta_t": -13.7, "pitch_ref": 64.0, "K": 4.5, "alpha": 24.0}.items():
            getattr(model.tuning, name).fill_(value)
        reverb = model.reverb_model
        for embedding, value in ((reverb.input_gain, 0.25), (reverb.output_gain, 0.25), (reverb.gain_allpass, 0.25),
                                 (reverb.delays_allpass, 400.0), (reverb.time_rev_0_sec, 1.5), (reverb.alpha_tone, 0.0), (reverb.early_ir, 0.0)):
            embedding.weight.fill_(value)
    conditioning = torch.zeros(1, 50, 16, 2)
    conditioning[0, 5:40, 3, 0] = 69.0
    conditioning[0, 5:7, 3, 1] = 0.8
    with torch.no_grad():
        out = model(conditioning, torch.zeros(1, 50, 4), torch.tensor([[9]]), generator=torch.Generator().manual_seed(0), angular=True)
    assert out["audio_synth"].shape == (1, 4800) and bool(torch.isfinite(out["audio_synth"]).all())
    assert out["f0_hz"].shape == (16, 1, 50, 1) and float(out["extended_pitch"][3, 0, 45, 0]) == 69.0


def test_audio_loading_mixes_to_mono_and_resamples_to_24k(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("audioop")
    from arrietty.training.ddsp_piano_data import load_audio

    t = np.arange(44100) / 44100
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    sf.write(str(tmp_path / "s.wav"), np.stack([left, np.zeros_like(left)], axis=1), 44100, subtype="PCM_16")
    audio = load_audio(tmp_path / "s.wav")
    assert audio.dtype == np.float32 and audio.shape == (24000,)
    assert 0.2 < float(np.abs(audio).max()) < 0.26  # (left + silence) / 2
    assert int(np.abs(np.fft.rfft(audio)).argmax()) == 440


def test_segments_windows_and_batches() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.ddsp_piano_data import batch_order, ensure_sequence_length, split_sequence

    assert len(split_sequence(np.zeros(24000 * 10), 3.0, 24000, 0.5)) == 5 and len(split_sequence(np.zeros(2000), 3.0, 250, 0.5)) == 4
    assert split_sequence(np.zeros(700), 3.0, 250, 0.5) == []
    assert ensure_sequence_length(np.ones((3, 2)), 5).shape == (5, 2) and ensure_sequence_length(np.ones((3, 2)), 5, right=False)[0].sum() == 0
    batches = batch_order(10, 4, 5, random.Random(0))
    assert len(batches) == 5 and all(len(b) == 4 for b in batches) and sorted(batches[0] + batches[1] + batches[2][:2]) == list(range(10))


def test_midi_file_round_trip(tmp_path: Path) -> None:
    pretty_midi = pytest.importorskip("pretty_midi")
    from arrietty.training.ddsp_piano_data import load_midi_for_synthesis

    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    piano.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.5, end=1.2))
    piano.control_changes.append(pretty_midi.ControlChange(64, 127, 0.4))
    piano.control_changes.append(pretty_midi.ControlChange(64, 0, 1.7))
    midi.instruments.append(piano)
    midi.write(str(tmp_path / "a.mid"))
    inputs = load_midi_for_synthesis(tmp_path / "a.mid", warm_up_seconds=0.5)
    assert inputs["sequence"].notes[0].end_time == pytest.approx(1.7) and inputs["target_frames"] == 500
    assert inputs["conditioning"].shape == (1, 625, 16, 2) and inputs["conditioning"][0, 125 + 125:125 + 425, :, 0].max() == 60


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import ddsp_piano as backend

    assert backend.READINESS["non_commercial"] is False
    assert "Apache-2.0 source" in backend.READINESS["terms"]
    assert "no separate stated weight licence" in backend.READINESS["terms"]
    assert "precision" in backend.RUNTIME_FLAGS["unsupported"]
    assert backend_attribute("ddsp_piano", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/ddsp_piano.py", "src/arrietty/configs/ddsp_piano.py", "src/arrietty/assets/ddsp_piano.py",
                 "src/arrietty/training/ddsp_piano.py", "src/arrietty/training/ddsp_piano_data.py", "src/arrietty/training/ddsp_piano_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
