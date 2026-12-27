"""CPU alignment and paired flow objectives."""

import importlib
import struct
from dataclasses import asdict, fields
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import FlowOptions, VocalOptions, flow_options
from arrietty.training import flow_losses as losses
from arrietty.training.music_flow import FlowTraining


def midi():
    name = "arrietty.data.midi_repa"
    assert importlib.util.find_spec(name), "MIDI-REPA frame encoder missing"
    return importlib.import_module(name)


def smf(*tracks):
    header = struct.pack(">4sIHHH", b"MThd", 6, len(tracks) - 1, len(tracks), 96)
    return header + b"".join(struct.pack(">4sI", b"MTrk", len(t) + 4) + t + b"\0\xff\x2f\0" for t in tracks)


NOTES = b"\0\x90\x3c\x7f\x60\x3c\0\0\x40\x40\x60\x80\x40\0"
TEMPO = b"\0\xff\x51\x03\x07\xa1\x20\x60\xff\x51\x03\x0f\x42\x40"


@pytest.mark.parametrize("tracks,end", [((NOTES,), 1.0), ((TEMPO, NOTES), 1.5)])
def test_midi_tempo_and_running_status(tmp_path, tracks, end):
    api = midi()
    path = tmp_path / "piece.mid"
    path.write_bytes(smf(*tracks))
    a, b = api.parse_midi_notes(path)
    assert (a.pitch, a.start_sec, a.end_sec, a.velocity) == pytest.approx((60, 0, 0.5, 1))
    assert (b.pitch, b.start_sec, b.end_sec, b.velocity) == pytest.approx((64, 0.5, end, 64 / 127))
    encode = api.encode_midi_to_frame_targets
    kwargs = dict(num_frames=6, duration_seconds=end)
    torch.testing.assert_close(encode(path, **kwargs), encode([a, b], **kwargs))


def test_invalid_midi(tmp_path):
    api = midi()
    path = tmp_path / "bad.mid"
    for data in (b"", b"bad!" + smf(NOTES)[4:], smf(NOTES)[:-5], smf(b"\0\x3c\x40"), smf(b"\0\x90")):
        path.write_bytes(data)
        with pytest.raises(ConfigError):
            api.parse_midi_notes(path)
    for args in [(0, 0, 60, 1), (-1, 1, 60, 1), (0, 1, 128, 1), (0, 1, 60, 1.1)]:
        with pytest.raises(ConfigError):
            api.MidiNoteEvent(*args)


@pytest.mark.parametrize("limit", [None, 1])
def test_exact_roll(limit):
    api = midi()
    note = api.MidiNoteEvent
    notes = [note(0, 0.75, 60, 0.5), note(0.25, 0.5, 60, 1.0), note(0.25, 0.5, 64, 1.0), note(0.25, 0.5, 70, 0.25)]
    expected = torch.zeros(4, 3, 128)
    expected[:3, 0, 60] = 1
    expected[:2, 1, 60] = 1
    expected[:3, 2, 60] = torch.tensor([0.5, 1, 0.5])
    expected[1, :, 64] = 1
    if limit:
        expected[1, :, 60] = 0
    else:
        expected[1, :, 70] = torch.tensor([1, 1, 0.25])
    counts = torch.tensor([1, 1 if limit else 3, 1, 0], dtype=torch.int32)
    for seq in (notes, notes[::-1]):
        result = api.encode_midi_to_frame_targets(seq, num_frames=4, duration_seconds=1.0, max_polyphony=limit)
        for key, oracle in dict(
            piano_roll=expected, features=expected.reshape(4, 384), polyphony=counts, valid_mask=counts.bool()
        ).items():
            torch.testing.assert_close(result[key], oracle, atol=0, rtol=0)


@pytest.mark.parametrize("batch,roll", [(False, True), (True, False), (False, False), (True, True)])
def test_alignment(batch, roll):
    assert hasattr(losses, "MidiRepaProjector") and hasattr(losses, "midi_repa_loss"), (
        "Missing MIDI-REPA projector or loss"
    )
    torch.manual_seed(11)
    projector = losses.MidiRepaProjector(5)
    assert [type(m) for m in projector.modules() if not list(m.children())] == [
        torch.nn.Linear,
        torch.nn.SiLU,
        torch.nn.Linear,
    ]
    n = 2 if batch else 1
    h = torch.randn(n, 5, 5, requires_grad=True)
    y = torch.rand(n, 3, 384)
    mask = torch.tensor([[True, False, True], [False, True, False]])[:n]
    aligned = F.interpolate(y.transpose(1, 2), size=5, mode="linear", align_corners=False).transpose(1, 2)
    active = F.interpolate(mask[:, None].float(), size=5, mode="nearest")[:, 0].bool()
    oracle = (1 - F.cosine_similarity(projector(h), aligned, dim=-1))[active].mean()
    target = y.reshape(n, 3, 3, 128) if roll else y
    hidden, target, mask = (h, target, mask) if batch else (h[0], target[0], mask[0])
    schedule = losses.RepaSchedule(total_steps=10, mode="haste_stop", max_weight=1.0, stop_fraction=0.5)

    def loss(step, mask):
        return losses.midi_repa_loss(projector, hidden, target, mask=mask, schedule=schedule, step=step)

    value = loss(4, mask)
    torch.testing.assert_close(value, oracle)
    value.backward()
    for p in (h, *projector.parameters()):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    for zero in (loss(5, mask), loss(9, mask), loss(0, torch.zeros_like(mask))):
        assert zero.item() == 0 and torch.autograd.grad(zero, h)[0].count_nonzero() == 0
    for bad in (torch.zeros(n, 3, 383), torch.zeros(n + 1, 3, 384), y * float("nan")):
        with pytest.raises(ConfigError):
            losses.midi_repa_loss(projector, h, bad)


def test_timestep_pair():
    assert hasattr(losses, "sample_self_flow_timestep_pair"), "Missing Self-Flow timestep pairing"
    pair = losses.sample_self_flow_timestep_pair
    t = torch.tensor([-1.0, 0.0, 0.6, 1.0, 2.0])
    hi, lo = pair(t, t_gap=0.25, min_t=0.125)
    torch.testing.assert_close(hi, t.clamp(0.375, 0.875))
    torch.testing.assert_close(lo, hi - 0.25)
    assert ((lo >= 0.125) & (lo < hi) & (hi <= 0.875)).all()
    for gap, minimum in [(0, 0.1), (-1, 0.1), (0.75, 0.125), (0.2, 0), (0.1, 0.5), (True, 0.1), (float("nan"), 0.1)]:
        with pytest.raises(ConfigError):
            pair(t, t_gap=gap, min_t=minimum)
    with pytest.raises(ConfigError):
        pair(t * float("inf"))


@pytest.mark.parametrize("mode", ["cosine", "mse"])
def test_detached_target(mode):
    assert hasattr(losses, "self_flow_consistency_loss"), "Missing Self-Flow consistency loss"
    fn = losses.self_flow_consistency_loss
    a = torch.tensor([[[1.0, 2.0], [3.0, 1.0]]], requires_grad=True)
    b = torch.tensor([[[2.0, 1.0], [1.0, 4.0]]], requires_grad=True)
    hi, lo = torch.tensor([0.75]), torch.tensor([0.5])
    loss, metrics = fn(a, b, hi, lo, mode=mode, mask=torch.tensor([[True, False]]), return_metrics=True)
    assert loss.item() == pytest.approx(0.2 if mode == "cosine" else 1.0)
    assert metrics["extra_forward_pass"] is True and metrics["mode"] == mode
    assert metrics["t_gap_mean"] == pytest.approx(0.25)
    assert metrics["self_flow_loss"] == pytest.approx(loss.item())
    loss.backward()
    assert b.grad is None and torch.isfinite(a.grad).all() and a.grad.norm() > 0
    assert not a.grad[:, 1].count_nonzero()
    for high, low in [(lo, hi), (lo, lo), (hi, lo * 0), (hi + 1, lo)]:
        with pytest.raises(ConfigError):
            fn(a, b, high, low, mode=mode)


DEFAULTS = dict(
    midi_repa_weight=0.0,
    self_flow_weight=0.0,
    self_flow_t_gap=0.15,
    self_flow_loss_mode="cosine",
    self_flow_allow_extra_forward=False,
)


def test_original_defaults():
    vocal = VocalOptions()
    assert (vocal.trim_silence, vocal.audio_loss_weight, vocal.chunk_duration_seconds) == (False, 0, 30)
    for options in (vocal, FlowOptions()):
        assert (options.flow_shift, options.timestep_sampling, options.timestep_mode) == (1, "uniform", "continuous")
        flow = FlowTraining(SimpleNamespace(), None, options)
        assert not flow.custom_loss and not flow.custom_time
        assert flow.loss(lambda: torch.ones(1, 2), torch.zeros(1, 2), torch.tensor([0.5])).item() == 1


def options(**kwargs):
    missing = DEFAULTS.keys() - {f.name for f in fields(FlowOptions)}
    assert not missing, f"Missing flow options {sorted(missing)}"
    return FlowOptions(**kwargs)


def test_loader_and_extra_forward_consent():
    assert DEFAULTS.items() <= asdict(options()).items()
    from arrietty.configs.tangoflux import TangoFluxConfig

    opts = options(
        self_flow_weight=0.3,
        self_flow_allow_extra_forward=True,
        self_flow_loss_mode="mse",
        midi_repa_weight=0.4,
        self_flow_t_gap=0.25,
    )
    assert FlowOptions(**flow_options(asdict(opts))) == opts
    assert flow_options(asdict(TangoFluxConfig.from_dict(asdict(opts)))) == asdict(opts)
    for key, bad in {
        "self_flow_weight": [1.0, True, -1],
        "self_flow_allow_extra_forward": [1],
        "self_flow_loss_mode": ["bad"],
        "self_flow_t_gap": [0, 0.9998, 1, True],
        "midi_repa_weight": [True, -1, float("inf")],
    }.items():
        for value in bad:
            with pytest.raises(ConfigError):
                options(**{key: value})


@pytest.mark.parametrize("self_flow", [False, True])
def test_flow_integration(self_flow):
    opts = (
        options(
            self_flow_weight=0.5, self_flow_allow_extra_forward=True, self_flow_t_gap=0.25, self_flow_loss_mode="mse"
        )
        if self_flow
        else options(midi_repa_weight=0.5)
    )
    flow = FlowTraining(SimpleNamespace(), None, opts)
    assert flow.custom_loss
    torch.manual_seed(29)
    clean = torch.randn(1, 3, 4)
    noise = torch.arange(12.0).reshape_as(clean)
    time = torch.tensor([0.75])
    target = noise - clean
    base = (clean + 0.75 * target - target).square().mean()
    with pytest.raises(ConfigError):
        flow.loss(lambda: target, target, time)
    calls = []

    def predict(x, t):
        calls.append((x, t, torch.is_grad_enabled()))
        return x

    def main():
        return predict(clean + 0.75 * target, time)

    if self_flow:
        loss = flow.loss(main, target, time, clean=clean, noise=noise, self_flow_predict_fn=predict)
        assert len(calls) == 2
        for (x, t, grad), expected in zip(calls, (0.75, 0.5), strict=True):
            assert t.item() == pytest.approx(expected) and grad == (expected == 0.75)
            torch.testing.assert_close(x, clean + expected * target)
        torch.testing.assert_close(loss, base + 0.5 * (0.25 * target).square().mean())
    else:
        projector = losses.MidiRepaProjector(4)
        midi_targets = torch.ones(1, 3, 384)
        hidden = target.clone().requires_grad_()
        loss = flow.loss(main, target, time, hidden=hidden, midi_targets=midi_targets, midi_projector=projector)
        assert len(calls) == 1
        torch.testing.assert_close(loss, base + 0.5 * losses.midi_repa_loss(projector, hidden, midi_targets))
        loss.backward()
        assert hidden.grad.norm() > 0


@pytest.mark.parametrize("weight", ["midi_repa_weight", "self_flow_weight"])
def test_auffusion_rejects_missing_alignment_inputs(weight, tmp_path):
    from arrietty.training.open_generation import train_open_generation

    config = SimpleNamespace(
        trainer=SimpleNamespace(backend="auffusion", optimizer_type="adamw"),
        lora=SimpleNamespace(),
        audio_diffusion=options(**{weight: 1}, self_flow_allow_extra_forward=weight == "self_flow_weight"),
    )
    with pytest.raises(ConfigError, match="Auffusion"):
        train_open_generation(config, run_dir=tmp_path, log_event=None, update_metrics=None)


def test_last_fractional_midi_frame():
    note = midi().MidiNoteEvent(0.6999999999999998, 0.7, 60, 1.0)
    result = midi().encode_midi_to_frame_targets([note], duration_seconds=0.7, num_frames=3)
    assert result["piano_roll"][:, :2, 60].tolist() == [[0, 0], [0, 0], [1, 1]]


def test_masked_midi_pooling_and_half_precision_silence():
    hidden = torch.full((1, 384), 512.0, dtype=torch.float16, requires_grad=True)
    target = torch.eye(3, 384)
    zero = losses.midi_repa_loss(torch.nn.Identity(), hidden, target, mask=torch.zeros(3, dtype=torch.bool))
    assert zero.item() == 0 and not torch.autograd.grad(zero, hidden)[0].any()
    loss = losses.midi_repa_loss(torch.nn.Identity(), target[:1], target, mask=torch.tensor([True, False, False]))
    assert loss.item() == pytest.approx(0)
    assert losses.midi_repa_loss(torch.nn.Identity(), hidden, target * 0).item() == 0


@pytest.mark.parametrize("source", ["original", "paired", "explicit"])
def test_clamped_reverse_flow_mask_and_direction(source):
    flow = FlowTraining(SimpleNamespace(), None, options(
        self_flow_weight=1, self_flow_allow_extra_forward=True, self_flow_loss_mode="mse", self_flow_t_gap=0.25,
    ))
    clean = torch.zeros(1, 1, 2)
    noise = torch.tensor([[[1., 100.]]])
    mask = torch.tensor([[[True, False]]])
    calls = []
    observed = []
    flow.metrics = SimpleNamespace(add=lambda t, error: observed.append(t.item()))

    def original():
        assert source == "original" and not torch.is_grad_enabled()
        torch.rand(1)
        return clean, mask

    def paired(x, t):
        calls.append((t.item(), torch.is_grad_enabled()))
        torch.testing.assert_close(x, (1 - t) * noise)
        return (x, mask) if source == "paired" else x

    rng = torch.get_rng_state()
    loss = flow.loss(original, clean, torch.ones(1), noise_to_clean=True, clean=clean, noise=noise,
                     mask=mask if source == "explicit" else None, self_flow_predict_fn=paired)
    assert torch.equal(rng, torch.get_rng_state())
    assert [grad for _, grad in calls] == [True, False]
    assert [t for t, _ in calls] == pytest.approx([0.7499, 0.9999])
    assert observed == pytest.approx([0.7499])
    assert loss.item() == pytest.approx(0.2501**2 + 0.25**2)
