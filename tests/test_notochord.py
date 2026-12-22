from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError


def _config(run_mode: str = "generate", **section):
    from arrietty.config_notochord import NotochordConfig

    return SimpleNamespace(
        run_mode=run_mode,
        trainer=SimpleNamespace(model_variant="lakh"),
        dataset=SimpleNamespace(manifest_csv=None),
        notochord=NotochordConfig(**section),
    )


def test_release_and_source_are_immutable_pins() -> None:
    from arrietty.notochord_assets import CHECKPOINT_BYTES, CHECKPOINT_SHA256, CHECKPOINT_URL, SOURCE_REPO

    assert SOURCE_REPO == ("Intelligent-Instruments-Lab/notochord", "ffa22b9f1eb48d8086ee4f25a37afd577d3e03de")
    assert CHECKPOINT_BYTES == 213_035_415
    assert CHECKPOINT_SHA256 == "3959a4ce6a7f47038e98f1d2a6653a4c23b817f69cec407cb78c1f9ccde16c85"
    assert CHECKPOINT_URL.endswith("notochord_lakh_50G_deep.pt")


def test_pickle_is_rejected_by_digest_boundary(tmp_path: Path) -> None:
    from arrietty.notochord_assets import validate_pickle_asset

    candidate = tmp_path / "checkpoint.pt"
    candidate.write_bytes(b"not a pinned checkpoint")
    with pytest.raises(RuntimeError, match="Refusing to unpickle"):
        validate_pickle_asset(candidate)


def test_config_validation_and_path_parsing(tmp_path: Path) -> None:
    from arrietty.config_notochord import NotochordConfig, validate_notochord_config

    validate_notochord_config(_config())
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_notochord_config(_config("train"))
    with pytest.raises(ConfigError, match="pitch range"):
        validate_notochord_config(_config(min_pitch=80, max_pitch=40))
    with pytest.raises(ConfigError, match="factorization"):
        validate_notochord_config(_config(factorization_order="bad"))
    parsed = NotochordConfig.from_dict({"freeze_rnn": "false", "primer_midi": "", "max_events": "12"}, base_dir=tmp_path)
    assert parsed.freeze_rnn is False and parsed.primer_midi is None and parsed.max_events == 12


def test_five_nll_masks_and_sums_exactly() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.notochord import five_nll

    mask = torch.tensor([[True, False, True]])
    result = {name: torch.tensor([[-1.0, -99.0, -3.0]]) for name in (
        "instrument_log_probs", "pitch_log_probs", "time_log_probs", "velocity_log_probs", "end_log_probs")}
    losses = five_nll(result, mask)
    assert set(losses) == {"instrument_nll", "pitch_nll", "time_nll", "velocity_nll", "end_nll"}
    assert all(float(value) == 2.0 for value in losses.values())
    assert float(sum(losses.values())) == 10.0


def test_instrument_ranges_are_strict() -> None:
    from arrietty.training.notochord import parse_instruments

    assert parse_instruments("1,3-5,320") == {1, 3, 4, 5, 320}
    with pytest.raises(ConfigError, match="1..320"):
        parse_instruments("0-5")


@pytest.mark.parametrize(
    ("instrument", "drum"),
    [(1, False), (129, True), (256, True), (257, False), (288, False), (289, True), (320, True)],
)
def test_generated_midi_preserves_instrument_kind(tmp_path: Path, instrument: int, drum: bool) -> None:
    mido = pytest.importorskip("mido")

    from arrietty.training.notochord import _events_to_midi

    output = tmp_path / "generated.mid"
    events = [
        {"inst": instrument, "pitch": 60, "time": 0.125, "vel": 96},
        {"inst": instrument, "pitch": 60, "time": 0.25, "vel": 0},
    ]
    _events_to_midi(events, output)
    track = mido.MidiFile(output).tracks[0]
    notes = [message for message in track if message.type in {"note_on", "note_off"}]
    programs = [message for message in track if message.type == "program_change"]
    assert [message.type for message in notes] == ["note_on", "note_off"]
    assert [(message.note, message.velocity, message.time) for message in notes] == [(60, 96, 120), (60, 0, 240)]
    assert all((message.channel == 9) == drum for message in notes)
    assert len(programs) == (0 if drum else 1)
    assert all(message.channel != 9 for message in programs)


def test_midi_data_path_emits_notochord_modalities(tmp_path: Path) -> None:
    mido = pytest.importorskip("mido")
    from arrietty.training.notochord_data import midi_to_events

    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("program_change", program=40, channel=0, time=0))
    track.append(mido.Message("note_on", note=60, velocity=90, channel=0, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, channel=0, time=480))
    path = tmp_path / "tiny.mid"
    midi.save(path)
    events = midi_to_events(path)
    assert events.instrument == [41, 41]
    assert events.pitch == [60, 60] and events.velocity == [90.0, 0.0]
    assert events.time[0] == 0 and events.time[1] == pytest.approx(0.5)


def test_backend_contract_and_product_files(project_root: Path) -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import notochord as backend

    assert backend_attribute("notochord", "READINESS") is backend.READINESS
    assert backend.RUNTIME_CONTRACT["train"][2] == "train_notochord"
    assert backend.RUNTIME_CONTRACT["generate"][2] == "generate_notochord"
    for relative in (
        "configs/notochord/example.yaml", "configs/notochord/workflow-training.json",
        "configs/notochord/workflow-inference.json", "docs/backends/notochord/README.md",
    ):
        assert (project_root / relative).is_file(), relative
